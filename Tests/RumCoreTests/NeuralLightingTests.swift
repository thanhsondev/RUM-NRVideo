import Foundation
import Metal
import Testing

@testable import Rum

struct NeuralLightingTests {
    private func fixture(_ value: UInt8) -> NeuralLighting {
        let count = 576 * 320 * 4
        return NeuralLighting(
            source: Data(repeating: 128, count: count), enhanced: Data(repeating: value, count: count),
            width: 576, height: 320)
    }

    @Test func repeatedFrameIsIdenticalAndStalledInferenceFades() throws {
        var filter = NeuralLightingFilter()
        let bright = fixture(176)
        for i in 0..<60 {
            let pts = Double(i) / 60
            _ = filter.advance(at: pts, resultPTS: pts, lighting: bright)
        }
        let stableReading = filter.advance(at: 1, resultPTS: 1, lighting: bright)
        let stable = try #require(stableReading)
        #expect(stable.values[8].x > 0.1)
        let redraw = filter.advance(at: 1, resultPTS: 1, lighting: fixture(64))
        #expect(redraw?.values == stable.values)
        let outOfOrder = filter.advance(at: 0.983, resultPTS: nil, lighting: nil)
        #expect(outOfOrder?.values == stable.values)
        let missedReading = filter.advance(at: 1.07, resultPTS: nil, lighting: nil)
        let missed = try #require(missedReading)
        #expect(abs(missed.values[8].x - stable.values[8].x) < 0.001)
        var last = missed.values[8].x
        for i in 5...120 {
            let fade = filter.advance(at: 1 + Double(i) / 60, resultPTS: nil, lighting: nil)
            let value = fade?.values[8].x ?? 0
            #expect(abs(last - value) <= 0.0041)
            last = value
        }
        #expect(last == 0)
        #expect(filter.advance(at: 4, resultPTS: 1, lighting: bright) == nil)
    }

    @Test func staleOrFutureResultNeverReplacesCurrentLight() {
        var filter = NeuralLightingFilter()
        let bright = fixture(176)
        #expect(filter.advance(at: 10, resultPTS: 9, lighting: bright) == nil)
        #expect(filter.advance(at: 10, resultPTS: 10.01, lighting: bright) == nil)
        #expect(filter.advance(at: 10, resultPTS: 9.98, lighting: bright) != nil)
        filter.invalidate()
        #expect(filter.advance(at: 1, resultPTS: nil, lighting: nil) == nil)
    }

    @Test func metalStaysStableAcrossDroppedInferenceAndMovingEdges() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let queue = try #require(device.makeCommandQueue())
        let library = try MetalLibraryLoader.loadLibrary(
            device: device, requiredFunctions: ["rumNeuralBlend"], shaderFile: "PreviewShaders.metal"
        ).library
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = library.makeFunction(name: "previewVertex")
        desc.fragmentFunction = library.makeFunction(name: "rumNeuralBlend")
        desc.colorAttachments[0].pixelFormat = .bgra8Unorm
        let pipeline = try device.makeRenderPipelineState(descriptor: desc)
        let tex = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 64, height: 8, mipmapped: false)
        tex.usage = .renderTarget
        tex.storageMode = .shared
        let target = try #require(device.makeTexture(descriptor: tex))
        var filter = NeuralLightingFilter()
        let bright = fixture(176)
        let dark = fixture(80)
        var peak = 0
        var previous = 128
        var strongest = 128
        for i in 0..<104 {
            let pts = Double(i) / 60
            // Alternate original/midpoint, drop every other update, then
            // alternate extreme model predictions. The live HUD edge moves.
            let fresh = i.isMultiple(of: 4)
            let prediction = i < 60 || i.isMultiple(of: 8) ? bright : dark
            let mapReading = filter.advance(at: pts, resultPTS: fresh ? pts : nil, lighting: fresh ? prediction : nil)
            let map = try #require(mapReading)
            var pixels = [UInt32](repeating: 0xff80_8080, count: 64 * 8)
            let edge = 42 + i % 14
            pixels[edge] = 0xffff_ffff
            pixels[edge + 1] = 0xff00_0000
            let region = MTLRegionMake2D(0, 0, 64, 8)
            pixels.withUnsafeBytes {
                target.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: 256)
            }
            let command = try #require(queue.makeCommandBuffer())
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = target
            pass.colorAttachments[0].loadAction = .load
            pass.colorAttachments[0].storeAction = .store
            let encoder = try #require(command.makeRenderCommandEncoder(descriptor: pass))
            encoder.setRenderPipelineState(pipeline)
            var bounds = SIMD4<Float>(0, 0, 1.0 / 64, 1.0 / 8)
            var options = SIMD2<Float>(0, 1)
            var grade = [ColorAdjustments.neutral.shaderVector, SIMD4<Float>.zero]
            encoder.setFragmentBytes(&grade, length: 32, index: 4)
            encoder.setFragmentBytes(&bounds, length: 16, index: 0)
            encoder.setFragmentBytes(&options, length: 8, index: 1)
            map.values.withUnsafeBytes { encoder.setFragmentBytes($0.baseAddress!, length: $0.count, index: 2) }
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            try #require(command.status == .completed)
            pixels.withUnsafeMutableBytes {
                target.getBytes($0.baseAddress!, bytesPerRow: 256, from: region, mipmapLevel: 0)
            }
            #expect(pixels[3] == 0xff80_8080)
            #expect(pixels[edge] == 0xffff_ffff && pixels[edge + 1] == 0xff00_0000)
            let value = Int(pixels[36] & 255)
            strongest = max(strongest, value)
            peak = max(peak, abs(value - previous))
            previous = value
        }
        print("Metal NR, peak consecutive change = \(peak)/255, brightest adjusted gray = \(strongest)/255")
        #expect(strongest >= 144)
        #expect(peak <= 1)
    }
}
