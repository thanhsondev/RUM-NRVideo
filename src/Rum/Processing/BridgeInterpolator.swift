import CoreVideo
import Foundation
import Metal

#if SWIFT_PACKAGE
    import RumBridge
#endif

/// An actor-owned pair of real frames feeds the standalone Bridgeplay GPU
/// engine. It does not look up a window, CAMetalLayer or another process.
final class BridgeInterpolator {
    let usesMetalFX: Bool
    private let engine: OpaquePointer
    private let queue: any MTLCommandQueue
    private let cache: CVMetalTextureCache
    private let pool: PixelBufferPool
    private let converter = PixelConverter()
    private var last: VideoFrame?

    init?(size: VideoSize, settings: BridgeSettings, multiplier: Int) {
        var cache: CVMetalTextureCache?
        let fx = settings.mode == .metalFX
        let quality = fx ? BridgeSettings.Mode.balanced.rawValue : settings.mode.rawValue
        guard (2...3).contains(multiplier), !fx || multiplier == 2,
            let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
            CVMetalTextureCacheCreate(nil, nil, device, nil, &cache) == kCVReturnSuccess, let cache,
            let pool = try? PixelBufferPool(size: size, format: kCVPixelFormatType_32BGRA),
            let engine = RumFGCreate(
                device, UInt(size.width), UInt(size.height), quality, fx, settings.protectHUD, settings.fastFallback)
        else { return nil }
        self.engine = engine
        self.cache = cache
        self.queue = queue
        self.pool = pool
        usesMetalFX = RumFGUsesMetalFX(engine)
    }

    deinit { RumFGDestroy(engine) }

    func reset() {
        last = nil
        RumFGReset(engine)
    }

    // A read-only Metal view retained until the command finishes on this same actor.
    private struct TextureView: @unchecked Sendable { let reference: CVMetalTexture }
    private func view(_ raw: CVPixelBuffer) throws -> TextureView {
        var result: CVMetalTexture?
        guard
            CVMetalTextureCacheCreateTextureFromImage(
                nil, cache, raw, nil, .bgra8Unorm, pool.size.width,
                pool.size.height, 0, &result) == kCVReturnSuccess, let result
        else { throw Failure.buffer }
        return TextureView(reference: result)
    }

    private enum Failure: Error { case buffer, processing }

    private func bgra(_ frame: VideoFrame) throws -> VideoFrame {
        if frame.pixelBuffer.withUnsafeBuffer({
            CVPixelBufferGetPixelFormatType($0) == kCVPixelFormatType_32BGRA && CVPixelBufferGetIOSurface($0) != nil
        }) {
            return frame
        }
        return try converter.convert(frame, pool: pool)
    }

    func interpolate(previous: VideoFrame, current: VideoFrame, phases: [Float]) throws -> [CVReadOnlyPixelBuffer] {
        guard previous.size == pool.size, current.size == pool.size, !phases.isEmpty,
            phases.allSatisfy({ $0 > 0 && $0 < 1 }), !usesMetalFX || phases == [0.5],
            let command = queue.makeCommandBuffer()
        else {
            reset()
            return []
        }
        let a: VideoFrame
        if let last, last.sequence == previous.sequence && last.presentationTime == previous.presentationTime {
            a = last
        } else {
            reset()
            a = try bgra(previous)
        }
        let b = try bgra(current)
        let first = try a.pixelBuffer.withUnsafeBuffer { try view($0) }
        let second = try b.pixelBuffer.withUnsafeBuffer { try view($0) }
        guard let source = CVMetalTextureGetTexture(first.reference),
            let target = CVMetalTextureGetTexture(second.reference)
        else {
            throw Failure.buffer
        }
        RumFGBegin(engine, command, source, target)
        var views = [first, second]
        var outputs = [CVReadOnlyPixelBuffer]()
        for phase in phases {
            let output = try pool.makeMutable()
            let wrapped = try output.withUnsafeBuffer { raw in
                CVBufferRemoveAllAttachments(raw)
                PixelConverter.attach709(to: raw)
                return try view(raw)
            }
            views.append(wrapped)
            guard let destination = CVMetalTextureGetTexture(wrapped.reference) else { throw Failure.buffer }
            RumFGGenerate(
                engine, command, source, target, destination, phase,
                Float(current.presentationTime.seconds - previous.presentationTime.seconds))
            outputs.append(CVReadOnlyPixelBuffer(output))
        }
        withExtendedLifetime((a, b, views, outputs)) {
            command.commit()
            command.waitUntilCompleted()
        }
        guard command.status == .completed else {
            reset()
            throw Failure.processing
        }
        last = b
        // Warmup and rejected fast pans are not generated frames.
        return RumFGValid(engine) ? outputs : []
    }
}
