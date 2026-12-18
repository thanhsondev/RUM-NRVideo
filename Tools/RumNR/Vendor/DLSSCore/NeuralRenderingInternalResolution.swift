import Accelerate
import Foundation

/// Running the network below the frame's resolution and carrying its result
/// back to the full frame, the way DLSS itself reaches 4K: the network costs
/// a quarter at half the width and height (1088 x 1920 instead of
/// 2176 x 3840), and no kernel work can bring native 4K near that.
///
/// The frame is box-averaged to the internal resolution
/// (`NeuralRenderingDetailComposition.resample`), the network runs there, and
/// one of the transfers below returns to the frame's resolution. All work on
/// `[1, height, width, channels]` float32 NHWC tensors in display values
/// `[0, 1]`; the results are clamped to that range like the display output.
public enum NeuralRenderingInternalResolution {
  public enum Transfer: String, CaseIterable, Sendable {
    /// The network's output resampled (Lanczos) to the frame's resolution.
    /// The frame's own detail finer than the internal resolution is lost:
    /// the baseline the others are measured against.
    case resample
    /// The network's change, output minus the input it saw (both at the
    /// internal resolution), resampled to the frame's resolution and added
    /// to the full-resolution frame. Every pixel of the frame's own detail
    /// stays; the change itself is as soft as the internal resolution.
    case delta
    /// The same change upsampled with a joint bilateral filter guided by the
    /// full-resolution frame (Kopf et al. 2007): where the frame has an edge
    /// inside a low-resolution pixel, each side takes the change of the
    /// low-resolution pixels it resembles, so the change does not bleed
    /// across edges.
    case guided
  }

  public enum Error: Swift.Error, Equatable {
    case unsupportedTensor(String)
  }

  /// The full-resolution result for the frame `source`, the internal-resolution
  /// frame `processing` the network saw and its output `composed` there.
  public static func transfer(
    source: HostTensor,
    processing: HostTensor,
    composed: HostTensor,
    mode: Transfer,
    spatialSigma: Float = 0.6,
    rangeSigma: Float = 0.08
  ) throws -> HostTensor {
    let (height, width, channels) = try shape(of: source)
    let (lowHeight, lowWidth, lowChannels) = try shape(of: processing)
    guard composed.descriptor.shape == processing.descriptor.shape, lowChannels == channels else {
      throw Error.unsupportedTensor(
        "the network output \(composed.descriptor.shape) must match its input \(processing.descriptor.shape)")
    }
    let sourceValues = values(of: source)
    switch mode {
    case .resample:
      let upsampled = try NeuralRenderingDetailComposition.resample(composed, width: width, height: height)
      return try tensor(values(of: upsampled).map { min(max($0, 0), 1) }, like: source)
    case .delta:
      let change = zip(values(of: composed), values(of: processing)).map { $0 - $1 }
      let changeTensor = try tensor(change, height: lowHeight, width: lowWidth, channels: channels, name: "change")
      let upsampled = values(of: try NeuralRenderingDetailComposition.resample(changeTensor, width: width, height: height))
      return try tensor(zip(sourceValues, upsampled).map { min(max($0 + $1, 0), 1) }, like: source)
    case .guided:
      let lowValues = values(of: processing)
      let change = zip(values(of: composed), lowValues).map { $0 - $1 }
      let result = guidedUpsample(
        change: change, lowGuide: lowValues, lowHeight: lowHeight, lowWidth: lowWidth,
        highGuide: sourceValues, height: height, width: width, channels: channels,
        spatialSigma: spatialSigma, rangeSigma: rangeSigma)
      return try tensor(zip(sourceValues, result).map { min(max($0 + $1, 0), 1) }, like: source)
    }
  }

  /// Joint bilateral upsampling of `change` (`lowHeight x lowWidth x channels`,
  /// interleaved) to `height x width`: every output pixel averages the 4 x 4
  /// low-resolution pixels around its position, weighted by distance
  /// (`spatialSigma`, in low-resolution pixels) and by how close the
  /// low-resolution frame there is to the full-resolution frame at the pixel
  /// (`rangeSigma`, RGB distance in display values). Falls back to the
  /// distance weights alone where no neighbour resembles the pixel.
  static func guidedUpsample(
    change: [Float], lowGuide: [Float], lowHeight: Int, lowWidth: Int,
    highGuide: [Float], height: Int, width: Int, channels: Int,
    spatialSigma: Float, rangeSigma: Float
  ) -> [Float] {
    var result = [Float](repeating: 0, count: height * width * channels)
    let scaleX = Float(lowWidth) / Float(width)
    let scaleY = Float(lowHeight) / Float(height)
    let spatialFactor = -1 / (2 * spatialSigma * spatialSigma)
    let rangeFactor = -1 / (2 * rangeSigma * rangeSigma)
    result.withUnsafeMutableBufferPointer { output in
      let outputBase = output.baseAddress!
      DispatchQueue.concurrentPerform(iterations: height) { y in
        let v = (Float(y) + 0.5) * scaleY - 0.5
        let j0 = Int(v.rounded(.down)) - 1
        var accumulated = [Float](repeating: 0, count: channels)
        var fallback = [Float](repeating: 0, count: channels)
        for x in 0..<width {
          let u = (Float(x) + 0.5) * scaleX - 0.5
          let i0 = Int(u.rounded(.down)) - 1
          let pixel = (y * width + x) * channels
          for c in 0..<channels {
            accumulated[c] = 0
            fallback[c] = 0
          }
          var total: Float = 0
          var spatialTotal: Float = 0
          for dj in 0..<4 {
            let j = min(max(j0 + dj, 0), lowHeight - 1)
            let dy = Float(j0 + dj) - v
            for di in 0..<4 {
              let i = min(max(i0 + di, 0), lowWidth - 1)
              let dx = Float(i0 + di) - u
              let spatial = exp((dx * dx + dy * dy) * spatialFactor)
              let low = (j * lowWidth + i) * channels
              var distance: Float = 0
              for c in 0..<channels {
                let d = highGuide[pixel + c] - lowGuide[low + c]
                distance += d * d
              }
              let weight = spatial * exp(distance * rangeFactor)
              total += weight
              spatialTotal += spatial
              for c in 0..<channels {
                accumulated[c] += weight * change[low + c]
                fallback[c] += spatial * change[low + c]
              }
            }
          }
          if total > 1e-6 {
            for c in 0..<channels { outputBase[pixel + c] = accumulated[c] / total }
          } else {
            for c in 0..<channels { outputBase[pixel + c] = fallback[c] / spatialTotal }
          }
        }
      }
    }
    return result
  }

  // MARK: tensors

  private static func shape(of tensor: HostTensor) throws -> (Int, Int, Int) {
    let descriptor = tensor.descriptor
    guard descriptor.dataType == .float32, descriptor.layout == .nhwc, descriptor.shape.count == 4,
      descriptor.shape[0] == 1
    else {
      throw Error.unsupportedTensor(
        "expected a [1, height, width, channels] float32 NHWC tensor, got \(descriptor.shape) \(descriptor.dataType)")
    }
    return (descriptor.shape[1], descriptor.shape[2], descriptor.shape[3])
  }

  private static func values(of tensor: HostTensor) -> [Float] {
    tensor.bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
  }

  private static func tensor(_ values: [Float], like reference: HostTensor) throws -> HostTensor {
    let shape = reference.descriptor.shape
    return try tensor(values, height: shape[1], width: shape[2], channels: shape[3], name: reference.descriptor.name)
  }

  private static func tensor(_ values: [Float], height: Int, width: Int, channels: Int, name: String) throws
    -> HostTensor
  {
    let descriptor = try TensorDescriptor(
      name: name, shape: [1, height, width, channels], dataType: .float32, layout: .nhwc)
    return try HostTensor(descriptor: descriptor, bytes: values.withUnsafeBufferPointer { Data(buffer: $0) })
  }
}
