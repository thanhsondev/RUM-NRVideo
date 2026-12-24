import CoreMedia
import CoreVideo
import Foundation
import Metal
import Testing

@testable import Rum

struct BridgeAndDetailTests {
    @Test func bridgePreferencesAreOptionalAndHotSwappable() throws {
        let empty = try JSONDecoder().decode(SessionPreferences.self, from: Data("{}".utf8))
        #expect(!empty.bridge.enabled)
        var a = SessionDraft()
        a.interpolation = .double
        var b = a
        b.bridge = BridgeSettings(enabled: true, mode: .quality, protectHUD: false, fastFallback: true)
        #expect(a.canHotReconfigure(to: b))
        #expect(b.usesBridge)
        let prefs = SessionPreferences(draft: b, audioControls: AudioPlaybackControls())
        let roundTrip = try JSONDecoder().decode(SessionPreferences.self, from: JSONEncoder().encode(prefs))
        roundTrip.apply(to: &a)
        #expect(a.bridge == b.bridge)
        a.source = .window
        #expect(!a.usesBridge)
        b.interpolation = .off
        #expect(!b.usesBridge)
    }

    @Test func temporalBlendNeverPullsInAnUnrelatedFutureFrame() throws {
        typealias Blend = NeuralPreview.Blend
        #expect(Blend(at: 0.9, previous: 1, next: 1.1) == nil)
        #expect(Blend(at: 1.2, previous: 1, next: 1.3) == nil)
        let half = try #require(Blend(at: 1.015, previous: 1, next: 1.03))
        #expect(abs(half.fraction - 0.5) < 0.001)
        #expect(half.strength == 1)
        let missed = try #require(Blend(at: 1.067, previous: 1, next: 1.3))
        #expect(missed.fraction == 0)
        #expect(abs(missed.strength - 0.5) < 0.001)
    }

    @Test func neuralDetailPreservesSplitBlackAndWhite() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let queue = try #require(device.makeCommandQueue())
        let library = try MetalLibraryLoader.loadLibrary(
            device: device, requiredFunctions: ["rumNeuralDetail"], shaderFile: "PreviewShaders.metal"
        ).library
        let pipeline = MTLRenderPipelineDescriptor()
        pipeline.vertexFunction = library.makeFunction(name: "previewVertex")
        pipeline.fragmentFunction = library.makeFunction(name: "rumNeuralDetail")
        pipeline.colorAttachments[0].pixelFormat = .bgra8Unorm
        let state = try device.makeRenderPipelineState(descriptor: pipeline)
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 64, height: 8, mipmapped: false)
        desc.storageMode = .shared
        desc.usage = .renderTarget
        let target = try #require(device.makeTexture(descriptor: desc))
        let region = MTLRegionMake2D(0, 0, 64, 8)
        // A map that shifts every color by the same amount, in both directions.
        func map(_ change: Int) throws -> any MTLTexture {
            let source = Data(repeating: 0x80, count: 64 * 64 * 4)
            let enhanced = Data(repeating: UInt8(0x80 + change), count: 64 * 64 * 4)
            let transfer = try #require(
                NeuralTransfer(source: source, enhanced: enhanced, width: 64, height: 64, previous: nil))
            return try #require(transfer.texture(device: device))
        }
        let a = try map(32)
        let b = try map(-32)
        // The correction must not weaken under the user's own brightness, which goes on after it.
        for (fraction, brightness) in [(Float(0), Float(0)), (0.5, 0), (1, 0), (0, 0.2), (1, 0.2)] {
            var pixels = [UInt32](repeating: 0xff80_8080, count: 512)
            pixels[44] = 0xffff_ffff
            pixels[45] = 0xff00_0000
            pixels.withUnsafeBytes {
                target.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: 256)
            }
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = target
            pass.colorAttachments[0].loadAction = .load
            pass.colorAttachments[0].storeAction = .store
            let command = try #require(queue.makeCommandBuffer())
            let encoder = try #require(command.makeRenderCommandEncoder(descriptor: pass))
            encoder.setRenderPipelineState(state)
            encoder.setFragmentTexture(a, index: 0)
            encoder.setFragmentTexture(b, index: 1)
            var fit = SIMD4<Float>(0, 0, 1.0 / 64, 1.0 / 8)
            var options = SIMD2<Float>(0, 1)
            var strength = SIMD4<Float>(fraction, 1, 1, 0)
            encoder.setFragmentBytes(&fit, length: 16, index: 0)
            encoder.setFragmentBytes(&options, length: 8, index: 1)
            NeuralLighting().values.withUnsafeBytes {
                encoder.setFragmentBytes($0.baseAddress!, length: $0.count, index: 2)
            }
            encoder.setFragmentBytes(&strength, length: 16, index: 3)
            var grade = [ColorAdjustments(brightness: brightness).shaderVector, SIMD4<Float>.zero]
            encoder.setFragmentBytes(&grade, length: 32, index: 4)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            try #require(command.status == .completed)
            pixels.withUnsafeMutableBytes {
                target.getBytes($0.baseAddress!, bytesPerRow: 256, from: region, mipmapLevel: 0)
            }
            let lift = Int(brightness * 255)
            #expect(abs(Int(pixels[40] & 255) - (160 - Int(fraction * 64)) - lift) <= 2)
            #expect(abs(Int(pixels[12] & 255) - 128 - lift) <= 1)
            guard brightness == 0 else { continue }
            #expect(pixels[12] == 0xff80_8080)
            // The map is smooth, so every gray pixel on this side changes alike.
            #expect(pixels[55] == pixels[40])
            #expect(pixels[44] == 0xffff_ffff)
            #expect(pixels[45] == 0xff00_0000)
            #expect(abs(Int(pixels[40] & 255) - (160 - Int(fraction * 64))) <= 1)
        }
    }

    @Test func bridgeGeneratesTwoDistinctMidpointsAndKeepsHUD() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let size = VideoSize(width: 640, height: 360)
        let pool = try PixelBufferPool(size: size, format: kCVPixelFormatType_32BGRA)
        func sample(_ frame: Int) throws -> VideoFrame {
            let pixels = try pool.makeMutable()
            pixels.withUnsafeBuffer { raw in
                CVPixelBufferLockBaseAddress(raw, [])
                defer { CVPixelBufferUnlockBaseAddress(raw, []) }
                let stride = CVPixelBufferGetBytesPerRow(raw)
                for y in 0..<size.height {
                    let row = (CVPixelBufferGetBaseAddress(raw)! + y * stride).assumingMemoryBound(to: UInt32.self)
                    for x in 0..<size.width {
                        let pattern = (x + 9 * frame) / 33 + y / 47
                        row[x] =
                            y < 20 && x < 120 ? 0xffdd_dddd : (pattern.isMultiple(of: 2) ? 0xff40_4040 : 0xffb0_b0b0)
                    }
                }
            }
            return VideoFrame(
                pixelBuffer: CVReadOnlyPixelBuffer(pixels),
                presentationTime: CMTime(value: Int64(frame), timescale: 30),
                duration: CMTime(value: 1, timescale: 30), sequence: Int64(frame), arrivalTime: 1)
        }
        let engine = try #require(
            BridgeInterpolator(size: size, settings: BridgeSettings(enabled: true, fastFallback: false), multiplier: 3))
        let frames = try engine.interpolate(previous: sample(0), current: sample(1), phases: [1.0 / 3, 2.0 / 3])
        try #require(frames.count == 2)
        let pixels = frames.map { frame in
            frame.withUnsafeBuffer { raw -> [UInt32] in
                CVPixelBufferLockBaseAddress(raw, .readOnly)
                defer { CVPixelBufferUnlockBaseAddress(raw, .readOnly) }
                let ptr = CVPixelBufferGetBaseAddress(raw)!.assumingMemoryBound(to: UInt32.self)
                return Array(UnsafeBufferPointer(start: ptr, count: 640 * 360))
            }
        }
        #expect(pixels[0][18] == 0xffdd_dddd)
        #expect(pixels[1][18] == 0xffdd_dddd)
        #expect(pixels[0] != pixels[1])
    }
}
