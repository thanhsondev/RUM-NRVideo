import DLSSCore
import Foundation
import MLX

/// The GPU side of `NeuralRenderingInternalResolution`: the area downscale of
/// the full-resolution frame to the internal resolution and the transfer of
/// the network's change back to the full frame, one Metal kernel each, for
/// `[1, height, width, channels]` frames (up to four channels, half or float,
/// display values `[0, 1]`).
///
/// They frame the network as DLSS frames a render: a 4K frame at a 1080p
/// internal resolution costs the network at 1088 x 1920 plus these two passes
/// over the 4K frame.
public enum NeuralRenderingInternalResolutionMetal {
  public typealias Transfer = NeuralRenderingInternalResolution.Transfer

  private static let downscaleKernel = MLXFast.metalKernel(
    name: "dlss5_internal_resolution_downscale",
    inputNames: ["frame", "params"],
    outputNames: ["output"],
    source: #"""
      // One thread per internal-resolution pixel: the area average of the
      // full-resolution pixels it covers (an exact box average for whole
      // factors, like `NeuralRenderingDetailComposition.resample`).
      // `channels` is a template constant: the per-channel loops unroll.
      const uint lowWidth = params[0], lowHeight = params[1], width = params[2], height = params[3];
      const uint index = thread_position_in_grid.x;
      if (index >= lowWidth * lowHeight) { return; }
      const uint i = index % lowWidth, j = index / lowWidth;
      const float fx = float(width) / float(lowWidth), fy = float(height) / float(lowHeight);
      const float x0 = float(i) * fx, x1 = x0 + fx, y0 = float(j) * fy, y1 = y0 + fy;
      float4 total = float4(0.0f);
      for (uint y = uint(y0); y < min(uint(ceil(y1)), height); ++y) {
        const float wy = min(float(y + 1), y1) - max(float(y), y0);
        for (uint x = uint(x0); x < min(uint(ceil(x1)), width); ++x) {
          const float w = wy * (min(float(x + 1), x1) - max(float(x), x0));
          const uint p = (y * width + x) * channels;
          float4 value = float4(0.0f);
          _Pragma("clang loop unroll(full)")
          for (uint c = 0; c < uint(channels); ++c) { value[c] = float(frame[p + c]); }
          total += w * value;
        }
      }
      total /= fx * fy;
      _Pragma("clang loop unroll(full)")
      for (uint c = 0; c < uint(channels); ++c) { output[index * channels + c] = total[c]; }
      """#
  )

  private static let transferKernel = MLXFast.metalKernel(
    name: "dlss5_internal_resolution_transfer",
    inputNames: ["source", "processing", "composed", "params", "sigmas"],
    outputNames: ["output"],
    source: #"""
      // One thread per full-resolution pixel: the 4 x 4 internal-resolution
      // pixels around its position, weighted by distance and, for the guided
      // transfer, by how close the internal frame there is to this pixel of
      // the full frame (joint bilateral upsampling); the weighted change
      // (network output minus its input) is added to the full frame.
      // `channels` is a template constant: the per-channel loops unroll.
      const uint width = params[0], height = params[1], lowWidth = params[2], lowHeight = params[3];
      const bool guided = params[5] != 0u;
      const float spatialFactor = -1.0f / (2.0f * sigmas[0] * sigmas[0]);
      const float rangeFactor = -1.0f / (2.0f * sigmas[1] * sigmas[1]);
      const uint index = thread_position_in_grid.x;
      if (index >= width * height) { return; }
      const uint x = index % width, y = index / width;
      const float u = (float(x) + 0.5f) * float(lowWidth) / float(width) - 0.5f;
      const float v = (float(y) + 0.5f) * float(lowHeight) / float(height) - 0.5f;
      const int i0 = int(floor(u)) - 1, j0 = int(floor(v)) - 1;
      float4 pixel = float4(0.0f);
      _Pragma("clang loop unroll(full)")
      for (uint c = 0; c < uint(channels); ++c) { pixel[c] = float(source[index * channels + c]); }
      float4 accumulated = float4(0.0f), fallback = float4(0.0f);
      float total = 0.0f, spatialTotal = 0.0f;
      // The distance weight is separable: four exponentials per axis, not
      // sixteen. The colour weight only ranks neighbours, so the fast
      // exponential serves it.
      float wx[4], wy[4];
      for (int k = 0; k < 4; ++k) {
        const float dx = float(i0 + k) - u, dy = float(j0 + k) - v;
        wx[k] = exp(dx * dx * spatialFactor);
        wy[k] = exp(dy * dy * spatialFactor);
      }
      for (int dj = 0; dj < 4; ++dj) {
        const int j = clamp(j0 + dj, 0, int(lowHeight) - 1);
        for (int di = 0; di < 4; ++di) {
          const int i = clamp(i0 + di, 0, int(lowWidth) - 1);
          const float spatial = wx[di] * wy[dj];
          const uint low = (uint(j) * lowWidth + uint(i)) * channels;
          float4 guide = float4(0.0f), change = float4(0.0f);
          _Pragma("clang loop unroll(full)")
          for (uint c = 0; c < uint(channels); ++c) {
            guide[c] = float(processing[low + c]);
            change[c] = float(composed[low + c]) - guide[c];
          }
          const float4 d = pixel - guide;
          const float weight = guided ? spatial * metal::fast::exp(dot(d, d) * rangeFactor) : spatial;
          total += weight;
          spatialTotal += spatial;
          accumulated += weight * change;
          fallback += spatial * change;
        }
      }
      const float4 change = total > 1e-6f ? accumulated / total : fallback / spatialTotal;
      _Pragma("clang loop unroll(full)")
      for (uint c = 0; c < uint(channels); ++c) {
        output[index * channels + c] = clamp(pixel[c] + change[c], 0.0f, 1.0f);
      }
      """#
  )

  /// The area average of `frame` at `height x width`.
  public static func downscale(_ frame: MLXArray, height: Int, width: Int) -> MLXArray {
    precondition(frame.ndim == 4 && frame.shape[0] == 1 && frame.shape[3] <= 4)
    precondition(height <= frame.shape[1] && width <= frame.shape[2])
    let channels = frame.shape[3]
    let count = height * width
    return downscaleKernel(
      [frame, NeuralRenderingKernelParameters.array([
        UInt32(width), UInt32(height), UInt32(frame.shape[2]), UInt32(frame.shape[1]), UInt32(channels),
      ])],
      template: [("channels", channels)],
      grid: (count, 1, 1), threadGroup: (min(count, 256), 1, 1),
      outputShapes: [[1, height, width, channels]], outputDTypes: [frame.dtype])[0]
  }

  /// The full-resolution result for the frame `source`, the internal frame
  /// `processing` the network saw and its output `composed` there. `.delta`
  /// here upsamples the change with distance weights alone (not Lanczos as
  /// on the CPU); `.resample` is not offered on the GPU.
  public static func transfer(
    source: MLXArray, processing: MLXArray, composed: MLXArray, mode: Transfer,
    spatialSigma: Float = 0.6, rangeSigma: Float = 0.08
  ) -> MLXArray {
    precondition(mode != .resample, "the GPU transfer carries the change; resample on the CPU")
    precondition(source.ndim == 4 && source.shape[0] == 1 && source.shape[3] <= 4)
    precondition(processing.shape == composed.shape && processing.shape[3] == source.shape[3])
    let channels = source.shape[3], height = source.shape[1], width = source.shape[2]
    let count = height * width
    return transferKernel(
      [
        source, processing, composed,
        NeuralRenderingKernelParameters.array([
          UInt32(width), UInt32(height), UInt32(processing.shape[2]), UInt32(processing.shape[1]), UInt32(channels),
          mode == .guided ? 1 : 0,
        ]),
        MLXArray([spatialSigma, rangeSigma]),
      ],
      template: [("channels", channels)],
      grid: (count, 1, 1), threadGroup: (min(count, 256), 1, 1),
      outputShapes: [source.shape], outputDTypes: [source.dtype])[0]
  }
}
