import AVFoundation
import CoreMedia
import CoreVideo
import Foundation

/// Plays a local movie as if it came from a capture card: one buffer per transport frame, in real time and looped.
/// Pictures only. Rum's audio path belongs to the HDMI device.
actor VideoFileSource: VideoCaptureSource {
    private let url: URL
    private let mailbox: FrameMailbox?
    private let generation: UUID
    private var task: Task<Void, Never>?
    private var continuation: AsyncThrowingStream<VideoFrame, Error>.Continuation?

    init(url: URL, mailbox: FrameMailbox? = nil, generation: UUID = UUID()) {
        self.url = url
        self.mailbox = mailbox
        self.generation = generation
    }

    private static var unreadable: PipelineError {
        PipelineError(AppText("无法播放此视频文件", "This video file could not be played."))
    }

    func start() async throws -> AsyncThrowingStream<VideoFrame, Error> {
        guard task == nil else { throw PipelineError(AppText("视频已经在播放", "The video is already playing.")) }
        let pair = AsyncThrowingStream<VideoFrame, Error>.makeStream(bufferingPolicy: .bufferingNewest(1))
        continuation = pair.continuation
        task = Task { await produce(pair.continuation) }
        return pair.stream
    }

    func stop() async {
        task?.cancel()
        continuation?.finish()
        let running = task
        task = nil
        continuation = nil
        await running?.value
    }

    private static func reader(for asset: AVURLAsset, track: AVAssetTrack) throws -> (
        AVAssetReader, AVAssetReaderTrackOutput
    ) {
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                kCVPixelBufferIOSurfacePropertiesKey as String: [String: String](),
                kCVPixelBufferMetalCompatibilityKey as String: true,
            ])
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw unreadable }
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? unreadable }
        return (reader, output)
    }

    /// Mean luma change on a coarse grid, in 8-bit steps.
    private static func change(_ a: [UInt8], _ b: [UInt8]) -> Double {
        guard a.count == b.count, !a.isEmpty else { return 255 }
        var sum = 0
        for i in a.indices { sum += abs(Int(a[i]) - Int(b[i])) }
        return Double(sum) / Double(a.count)
    }

    private static func thumbnail(_ image: CVPixelBuffer) -> [UInt8] {
        guard CVPixelBufferLockBaseAddress(image, .readOnly) == kCVReturnSuccess else { return [] }
        defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(image, 0) else { return [] }
        let width = CVPixelBufferGetWidthOfPlane(image, 0)
        let height = CVPixelBufferGetHeightOfPlane(image, 0)
        let stride = CVPixelBufferGetBytesPerRowOfPlane(image, 0)
        let step = max(1, height / 90)
        var result = [UInt8]()
        for y in Swift.stride(from: step / 2, to: height, by: step) {
            let row = (base + y * stride).assumingMemoryBound(to: UInt8.self)
            for x in Swift.stride(from: step / 2, to: width, by: step) { result.append(row[x]) }
        }
        return result
    }

    /// HDMI repeats a game's picture exactly. Video compression alters each copy a little, far less than real motion
    /// changes the frames next to it.
    static func isRepeat(change: Double, before: Double, after: Double) -> Bool {
        change < 0.1 || (change < 1.2 && change < 0.35 * max(before, after))
    }

    private struct Decoded {
        let image: CVPixelBuffer
        let pts: CMTime
        let thumbnail: [UInt8]
        let change: Double
    }

    private func produce(_ continuation: AsyncThrowingStream<VideoFrame, Error>.Continuation) async {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        do {
            let asset = AVURLAsset(url: url)
            guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw Self.unreadable }
            let rate = Double(try await track.load(.nominalFrameRate))
            guard rate.isFinite, rate > 1 else { throw Self.unreadable }
            let ntsc = abs(rate - rate.rounded()) > 0.005
            let duration = CMTime(value: ntsc ? 1001 : 1000, timescale: Int32(rate.rounded()) * 1000)
            // The same intake as the capture card's callbacks.
            let ingest = CaptureFrameIngest()
            let clock = ContinuousClock()
            var start: ContinuousClock.Instant?
            var sequence: Int64 = 0
            // Time already played by earlier loops, and the last frame's time on the running timeline.
            var base = CMTime.zero
            var last: CMTime?
            while !Task.isCancelled {
                let (reader, output) = try Self.reader(for: asset, track: track)
                defer { reader.cancelReading() }
                var first: CMTime?
                func decode(after previous: Decoded?) -> Decoded? {
                    while let sample = output.copyNextSampleBuffer() {
                        guard let image = CMSampleBufferGetImageBuffer(sample) else { continue }
                        let stamp = CMSampleBufferGetPresentationTimeStamp(sample)
                        let origin = first ?? stamp
                        first = origin
                        let pts = CMTimeAdd(base, CMTimeSubtract(stamp, origin))
                        if let earlier = previous?.pts ?? last, CMTimeCompare(pts, earlier) <= 0 { continue }
                        let thumbnail = Self.thumbnail(image)
                        return Decoded(
                            image: image, pts: pts, thumbnail: thumbnail,
                            change: previous.map { Self.change($0.thumbnail, thumbnail) } ?? 255)
                    }
                    return nil
                }
                var before = 0.0
                var shown: CVReadOnlyPixelBuffer?
                var pending = decode(after: nil)
                while !Task.isCancelled, let current = pending {
                    // One decoded frame ahead of playback tells a repeat from slow motion.
                    let next = decode(after: current)
                    pending = next
                    let repeats = Self.isRepeat(change: current.change, before: before, after: next?.change ?? 0)
                    before = current.change
                    last = current.pts
                    defer { sequence += 1 }
                    let began = start ?? clock.now
                    start = began
                    let deadline = began.advanced(by: .seconds(current.pts.seconds))
                    // After a stall, skip to the present. A capture card does not replay old frames either.
                    if clock.now > deadline.advanced(by: .seconds(duration.seconds * 2)) {
                        if !repeats { shown = nil }
                        continue
                    }
                    try await clock.sleep(until: deadline, tolerance: .milliseconds(1))
                    let arrival = mediaHostTime()
                    let pixels: CVReadOnlyPixelBuffer
                    if repeats, let shown {
                        pixels = shown
                    } else {
                        let owned = try ingest.ingest(current.image)
                        pixels = owned.pixelBuffer
                        mailbox?.recordCaptureIngest(
                            copied: owned.copied, seconds: mediaHostTime() - arrival,
                            surface: owned.changedDescription?.summary, generation: generation)
                    }
                    shown = pixels
                    let frame = VideoFrame(
                        pixelBuffer: pixels, presentationTime: current.pts, duration: duration, sequence: sequence,
                        arrivalTime: arrival)
                    mailbox?.capture(frame, generation: generation)
                    switch continuation.yield(frame) {
                    case .terminated: return
                    case .dropped(let dropped): mailbox?.recordInputOverwrite(dropped, generation: generation)
                    case .enqueued: break
                    @unknown default: break
                    }
                }
                try Task.checkCancellation()
                guard reader.status != .failed, first != nil, let end = last else {
                    throw reader.error ?? Self.unreadable
                }
                base = CMTimeAdd(end, duration)
            }
            continuation.finish()
        } catch is CancellationError {
            continuation.finish()
        } catch {
            continuation.finish(throwing: error)
        }
    }
}
