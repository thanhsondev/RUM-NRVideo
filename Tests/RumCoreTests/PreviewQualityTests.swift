import CoreImage
import CoreMedia
import CoreVideo
import Metal
import Testing

@testable import Rum

/// Exercise the actual NV12 preview shader with a known eight-pixel translation.
/// The first band is a blurred edge, the next is occluded, the third has a
/// single low-amplitude impulse, and the last contains a stationary HUD stroke.
struct PreviewQualityTests {
    @Test func nativeMotionRestoresOnlySupportedDetail() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let size = VideoSize(width: 128, height: 96)
        let queue = try #require(device.makeCommandQueue())
        let renderer = PreviewImageRenderer(device: device, context: CIContext(mtlCommandQueue: queue))
        renderer.globalRCASOverride = 0
        let pool = try PixelBufferPool(size: size, format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
        func image(_ offset: Int) throws -> CVReadOnlyPixelBuffer {
            let buffer = try pool.makeMutable()
            try buffer.withUnsafeBuffer { raw in
                PixelConverter.attach709(to: raw)
                CVPixelBufferLockBaseAddress(raw, [])
                defer { CVPixelBufferUnlockBaseAddress(raw, []) }
                let y = try #require(CVPixelBufferGetBaseAddressOfPlane(raw, 0))
                let uv = try #require(CVPixelBufferGetBaseAddressOfPlane(raw, 1))
                memset(uv, 128, CVPixelBufferGetBytesPerRowOfPlane(raw, 1) * size.height / 2)
                for row in 0..<size.height {
                    let pixels = y.advanced(by: row * CVPixelBufferGetBytesPerRowOfPlane(raw, 0))
                        .assumingMemoryBound(to: UInt8.self)
                    for x in 0..<size.width {
                        switch row / 24 {
                        case 0:
                            pixels[x] = x < 64 + offset ? 65 : 185
                            if offset == 0 && x == 63 { pixels[x] = 104 }
                            if offset == 0 && x == 64 { pixels[x] = 146 }
                        case 1: pixels[x] = offset == 0 ? 125 : (offset < 0 ? 55 : 220)
                        case 2: pixels[x] = offset == 0 ? (x == 63 ? 130 : 125) : (offset < 0 ? 114 : 136)
                        default: pixels[x] = offset == 0 ? 125 : (x == 63 ? 220 : 55)
                        }
                    }
                }
            }
            return CVReadOnlyPixelBuffer(buffer)
        }
        let a = try image(-4)
        let b = try image(4)
        let mid = try image(0)
        let slots = try #require(MotionDetailSlotPool(device: device, selectSize: size))
        let motion = try #require(slots.acquire(hasForward: true))
        let field = (0..<size.height).flatMap { row in
            let value: SIMD4<Float16>
            switch row / 24 {
            case 0, 1: value = SIMD4(-8.0 / 128, 0, 1, 5)  // packed bilateral rescue
            case 2: value = .zero
            default: value = SIMD4(0, 0, 2, 0)  // static
            }
            return Array(repeating: value, count: size.width)
        }
        let stride = size.width * MemoryLayout<SIMD4<Float16>>.stride
        let staging = try #require(device.makeBuffer(bytes: field, length: stride * size.height))
        let command = try #require(queue.makeCommandBuffer())
        let blit = try #require(command.makeBlitCommandEncoder())
        blit.copy(
            from: staging, sourceOffset: 0, sourceBytesPerRow: stride, sourceBytesPerImage: stride * size.height,
            sourceSize: MTLSize(width: size.width, height: size.height, depth: 1), to: motion.texture,
            destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        blit.endEncoding()
        command.encodeSignalEvent(motion.event, value: motion.signalValue)
        command.commit()
        let recipe = HybridPreviewRecipe(
            previous: a, current: b, previousLow: a, currentLow: b, midpoint: mid,
            motionBackward: nil, motionForward: nil, phase: 0.5, sharpenStrength: 0.1, restoresStaticPixels: true,
            inputSize: size, lowSize: size, motionSize: size, forwardMotionSize: size, selectSize: size,
            isHDR10PQ: false, precomputedMotionDetail: motion)
        let frame = VideoFrame(
            pixelBuffer: mid, presentationTime: .zero, duration: CMTime(value: 1, timescale: 60),
            sequence: 1, arrivalTime: mediaHostTime())
        let packet = PresentationFrame(
            generation: UUID(), video: frame, original: frame, generated: true, outputSize: size,
            spatial: false, presentationDelay: 0, hybridRecipe: recipe)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: size.width, height: size.height, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = .renderTarget
        let target = try #require(device.makeTexture(descriptor: descriptor))
        let render = try #require(queue.makeCommandBuffer())
        try renderer.encode(packet, compare: false, to: target, command: render)
        render.commit()
        render.waitUntilCompleted()
        try #require(render.status == .completed)
        #expect(renderer.precomputedMotionUses == 1)
        func sample(_ x: Int, _ y: Int) -> Int {
            var color: UInt32 = 0
            target.getBytes(&color, bytesPerRow: 4, from: MTLRegionMake2D(x, y, 1, 1), mipmapLevel: 0)
            return Int((color >> 8) & 255)
        }
        let contrast = sample(64, 12) - sample(63, 12)
        let originalContrast = sample(78, 12) - sample(49, 12)
        let noise = abs(sample(63, 60) - sample(52, 60))
        print("Metal contrast=\(contrast)/\(originalContrast) impulse=\(noise)")
        #expect(originalContrast > 100)
        #expect(contrast > originalContrast * 8 / 10)
        #expect(abs(sample(63, 36) - sample(52, 60)) <= 2)
        #expect(noise <= 4)
        #expect(sample(63, 84) - sample(62, 84) > 140)
    }
}
