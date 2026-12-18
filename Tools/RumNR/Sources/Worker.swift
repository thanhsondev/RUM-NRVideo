import CoreVideo
import DLSSCore
import DLSSMLX
import DLSSMedia
import Foundation
import MLX

// Private, local SDR worker. The parent sends one tightly packed BGRA image
// at a time. The protocol never accepts a path or executable from a frame.
@main struct Worker {
    static let width = 640
    static let height = 360
    static let row = width * 4

    static func main() async throws {
        guard CommandLine.arguments.count == 2 else { return }
        let resources = URL(filePath: CommandLine.arguments[0]).deletingLastPathComponent()
            .deletingLastPathComponent().appending(path: "Resources/mlx.metallib")
        if FileManager.default.fileExists(atPath: resources.path) { GPU.metallib = resources }
        let model = URL(filePath: CommandLine.arguments[1])
        let renderer = try MLXNeuralRenderingDeviceTemporalBackend(
            packageURL: model, executionMode: .metalFused, computePrecision: .float16,
            videoOutput: MLXVideoOutputOptions(width: width, height: height))
        let writer = try MLXPixelBufferWriter(width: width, height: height)
        let count = row * height
        let input = FileHandle.standardInput
        let output = FileHandle.standardOutput
        var flow: NativeOpticalFlow?
        var index = 0
        var stream: UInt64 = 0
        while true {
            // A header plus one BGRA frame. A discontinuity cannot borrow the
            // motion or latent state of an earlier session, scene or profile.
            guard let header = try input.read(upToCount: 1)?.first, header <= 5 else { return }
            let profile = header >> 1
            if header & 1 != 0 {
                await flow?.reset()
                index = 0
                stream &+= 1
            }
            let temporal = profile > 0
            if temporal && flow == nil { flow = try NativeOpticalFlow(width: width, height: height) }
            var bytes = Data()
            while bytes.count < count {
                guard let chunk = try input.read(upToCount: count - bytes.count), !chunk.isEmpty else { return }
                bytes.append(chunk)
            }
            var raw: CVPixelBuffer?
            let attributes = [kCVPixelBufferIOSurfacePropertiesKey: [:] as NSDictionary] as CFDictionary
            guard CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, attributes, &raw) == 0,
                let buffer = raw, CVPixelBufferLockBaseAddress(buffer, []) == 0
            else { return }
            let stride = CVPixelBufferGetBytesPerRow(buffer)
            if let target = CVPixelBufferGetBaseAddress(buffer) {
                bytes.withUnsafeBytes { ptr in
                    for y in 0..<height {
                        memcpy(target + y * stride, ptr.baseAddress! + y * row, row)
                    }
                }
            }
            CVPixelBufferUnlockBaseAddress(buffer, [])
            let source = try MLXVideoFrame(pixelBuffer: MLXPixelBuffer(buffer))
            let motion = temporal ? try await flow?.prepare(source, index: index, sceneCutThreshold: 0.30) : nil
            let style: NeuralRenderingControlProfile = profile == 2 ? .cinematic : .standard
            let enhanced = try await renderer.renderVideoFrame(
                source, motion: motion,
                context: .init(streamID: stream, frameIndex: UInt64(index)), temporal: temporal,
                featureControls: style.featureControls)
            index += 1
            let result = try await writer.write(enhanced)
            guard CVPixelBufferLockBaseAddress(result.buffer, .readOnly) == 0 else { return }
            defer { CVPixelBufferUnlockBaseAddress(result.buffer, .readOnly) }
            guard let base = CVPixelBufferGetBaseAddress(result.buffer) else { return }
            let pitch = CVPixelBufferGetBytesPerRow(result.buffer)
            bytes.withUnsafeMutableBytes { ptr in
                for y in 0..<height {
                    memcpy(ptr.baseAddress! + y * row, base + y * pitch, row)
                }
            }
            try output.write(contentsOf: bytes)
        }
    }
}
