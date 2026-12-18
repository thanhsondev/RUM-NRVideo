import CoreMedia
import CoreVideo
import Foundation
import Metal
import Testing

@testable import Rum

struct DirectVideoTests {
    @Test func syncRecoveryRequiresABurstOfRejectedDrawables() {
        var recovery = PreviewSyncRecovery()
        for time in [0.0, 0.3, 0.6, 0.8, 1.0] { recovery.rejected(at: time) }
        #expect(!recovery.required)
        recovery.rejected(at: 1.05)
        #expect(recovery.required)
        recovery.rejected(at: 9)
        #expect(recovery.required)
    }

    @Test func cancellingAnUnansweredCaptureRequestDoesNotStartTheCamera() async throws {
        typealias Reply = @Sendable (Bool) -> Void
        let (callbacks, sink) = AsyncStream<Reply>.makeStream()
        let request = Task {
            try await CapturePermission.wait { reply in
                sink.yield(reply)
                sink.finish()
            }
        }
        var iterator = callbacks.makeAsyncIterator()
        let delayedReply = try #require(await iterator.next())
        request.cancel()
        do {
            _ = try await request.value
            Issue.record("A cancelled permission wait must not start capture.")
        } catch is CancellationError {}
        delayedReply(true)
        let denied = try await CapturePermission.wait { reply in reply(false) }
        #expect(!denied)
    }

    @Test @MainActor func directPresetClearsVideoEffectsButPreservesAudio() {
        let model = WorkspaceModel()
        model.draft.interpolation = .double
        model.draft.bridge.enabled = true
        model.draft.upscaling = .metalFXSpatial
        model.draft.presentationMode = .steady
        model.draft.audioEnabled = true
        model.captureVolume = 0.3
        model.neuralEnabled = true
        model.originalComparison = true
        model.selectQuickProfile(interpolation: .off)
        #expect(model.draft.directVideo)
        #expect(!model.neuralEnabled && !model.originalComparison && !model.draft.bridge.enabled)
        #expect(model.draft.effectivePresentationMode == .responsive)
        #expect(model.draft.audioEnabled && model.captureVolume == 0.3)
        #expect(model.draft.presentationMode == .steady)
    }

    @Test func steadyPreferenceAppliesOnlyWhenLeavingDirectMode() throws {
        var draft = SessionDraft()
        draft.source = .captureCard
        draft.interpolation = .off
        draft.upscaling = .off
        draft.presentationMode = .steady
        draft.audioEnabled = true
        let stored = SessionPreferences(draft: draft, audioControls: AudioPlaybackControls())
        var restored = SessionDraft()
        try JSONDecoder().decode(SessionPreferences.self, from: JSONEncoder().encode(stored)).apply(to: &restored)
        #expect(restored.directVideo)
        #expect(restored.effectivePresentationMode == .responsive)
        restored.interpolation = .double
        #expect(!restored.directVideo)
        #expect(restored.effectivePresentationMode == .steady)
        restored.interpolation = .off
        restored.upscaling = .metalFXSpatial
        #expect(!restored.directVideo)
        restored.upscaling = .off
        restored.source = .window
        #expect(!restored.directVideo)
    }

    @Test @MainActor func quickInterpolationPresetsSelectLowLatency() {
        let model = WorkspaceModel()
        model.draft.source = .captureCard
        model.draft.upscaling = .off
        model.draft.audioEnabled = true
        for quality in [HybridQuality.fast720, .hd1080] {
            model.draft.presentationMode = .steady
            model.selectQuickProfile(interpolation: .double, hybridQuality: quality)
            #expect(model.draft.effectivePresentationMode == .responsive)
            #expect(model.draft.lowLatencyPreview)
            #expect(!model.draft.buffersVideoForAudio)
            #expect(model.draft.audioEnabled)
            model.draft.presentationMode = .steady
            #expect(!model.draft.lowLatencyPreview)
            #expect(model.draft.buffersVideoForAudio)
        }
        model.draft.presentationMode = .responsive
        model.draft.interpolation = .triple
        #expect(!model.draft.lowLatencyPreview)
        #expect(model.draft.buffersVideoForAudio)
    }

    @Test func nativeMenuDoesNotInheritGeneratedFrameBudget() {
        var scheduler = LivePresentationController()
        let tick = 1.0 / 60
        var gameplay = scheduler.beginPair(
            sequence: 1, pts: 1, anchor: 10, interval: tick * 2, multiplier: 2, bufferedFrames: 1, now: 10)
        let midpoint = gameplay.frame(pts: 1 - tick, ready: 10.004, bufferedFrames: 1)
        let original = gameplay.frame(pts: 1, ready: 10.005, bufferedFrames: 1)
        #expect(!midpoint.immediate && !original.immediate)
        #expect(abs(original.deadline - midpoint.deadline - tick) < 0.000001)
        let native = scheduler.passthroughFrame(
            sequence: 2, pts: 1 + tick, anchor: 10 + tick, outputInterval: tick,
            bufferedFrames: 1, now: 10.017, immediate: true)
        #expect(native.immediate && native.pair.multiplier == 1)
        #expect(native.pair.delay == 0 && native.deadline == 10.017)
        let steady = scheduler.passthroughFrame(
            sequence: 3, pts: 1 + tick * 2, anchor: 10 + tick * 2, outputInterval: tick,
            bufferedFrames: 2, now: 10.034, minimumDelayFloor: 0.08)
        #expect(!steady.immediate && steady.pair.delay >= 0.08)
    }

    @Test func readyMidpointReleasesExcessDelayWithoutCollapsingSpacing() {
        let tick = 1.0 / 60
        var pair = LivePairTiming(
            sequence: 10, sourcePTS: 2, anchor: 100, interval: 2 * tick,
            multiplier: 2, probe: false, evaluate: true, bootstrap: true, delay: 0.06)
        let midpoint = pair.frame(
            pts: 2 - tick, ready: 100.004, bufferedFrames: 1, responsiveMidpoint: true)
        let endpoint = pair.frame(pts: 2, ready: 100.005, bufferedFrames: 1)
        #expect(midpoint.deadline >= 100.004 && midpoint.deadline <= 100.005)
        #expect(abs(endpoint.deadline - midpoint.deadline - tick) < 0.000001)
        #expect(!midpoint.immediate && !endpoint.immediate)
        #expect(endpoint.pair.delay == midpoint.pair.delay)
    }

    @Test(arguments: [true, false])
    func audioDriftCorrectionRespectsBufferHeadroom(starved: Bool) {
        var sync = AudioSyncController()
        let anchor = AudioVideoAnchor(time: CMTime(seconds: 10, preferredTimescale: 1000), hostTime: 0, revision: 1)
        let first = sync.update(anchor: anchor, playbackTime: .invalid, now: 0)
        guard case .align = first else {
            Issue.record("The audio stream must lock to the first presentation.")
            return
        }
        var drift = -0.031
        var adjusted = false
        for sample in 1...1500 {
            let now = Double(sample) * 0.01
            drift += (Double(sync.rate) - 1) * 0.01
            let playback = CMTime(seconds: 10 + now + drift, preferredTimescale: 1_000_000)
            let action = sync.update(
                anchor: anchor, playbackTime: playback, now: now,
                preventSpeedup: starved, slewEntryThreshold: 0.016, slewExitThreshold: 0.006)
            switch action {
            case .pause, .align:
                Issue.record("The playback clock should correct without a reset.")
                return
            case .rate(let rate):
                #expect(rate <= 1.005 && rate >= 0.995)
                adjusted = true
            case .none: break
            }
        }
        #expect(adjusted == !starved)
        #expect(starved ? drift == -0.031 : abs(drift) < 0.008)
        #expect(sync.rate == 1)
    }

    @Test func captureAtNativeRateBypassesInterpolationEvenWithAudio() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        var draft = SessionDraft()
        draft.source = .captureCard
        draft.interpolation = .double
        draft.presentationMode = .responsive
        draft.audioEnabled = true
        draft.bridge.enabled = true
        let generation = UUID()
        let mailbox = FrameMailbox()
        mailbox.begin(generation)
        defer { mailbox.finish(generation) }
        mailbox.configureAudioSynchronization(generation, enabled: true)
        let processor = FrameProcessor(
            settings: draft, generation: generation, mailbox: mailbox, allow120HzCapture: false)
        let pool = try PixelBufferPool(
            size: VideoSize(width: 1280, height: 720), format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
        let pixels = CVReadOnlyPixelBuffer(try pool.makeMutable())
        let tick = CMTime(value: 1, timescale: 60)
        for index: Int64 in 0..<6 {
            let frame = VideoFrame(
                pixelBuffer: pixels, presentationTime: CMTime(value: index, timescale: 60),
                duration: tick, sequence: index, arrivalTime: mediaHostTime())
            try await processor.process(frame, resetHistory: .none, contentDuration: tick, schedulingInterval: tick) {
                mailbox.enqueue($0)
            }
        }
        let stats = mailbox.snapshot()
        #expect(stats.activeEffectiveMultiplier == 1)
        #expect(stats.passthroughFrames == 5 && stats.queueDepth == 1)
        #expect(stats.targetPairDelayMilliseconds == 0)
        let current = try #require(mailbox.next(now: mediaHostTime()))
        #expect(!current.generated && current.video.sequence == 5)
        #expect(current.timing?.immediate == true && current.timing?.audioDelayFloor == 0)
    }

    @Test(arguments: [true, false])
    func captureNeverWaitsForAudioOrRetainsOldFrames(audio: Bool) async throws {
        var draft = SessionDraft()
        draft.source = .captureCard
        draft.interpolation = .off
        draft.presentationMode = .steady
        draft.audioEnabled = audio
        let generation = UUID()
        let mailbox = FrameMailbox()
        mailbox.begin(generation)
        mailbox.configureAudioSynchronization(generation, enabled: audio)
        let processor = FrameProcessor(settings: draft, generation: generation, mailbox: mailbox)
        let pool = try PixelBufferPool(
            size: VideoSize(width: 640, height: 360), format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
        let raw = try pool.makeMutable()
        let pixels = CVReadOnlyPixelBuffer(raw)
        for index: Int64 in 0..<12 {
            let frame = VideoFrame(
                pixelBuffer: pixels, presentationTime: CMTime(value: index, timescale: 60),
                duration: CMTime(value: 1, timescale: 60), sequence: index, arrivalTime: mediaHostTime())
            try await processor.process(frame, resetHistory: .none) { mailbox.enqueue($0) }
        }
        let stats = mailbox.snapshot()
        #expect(stats.queueDepth == 1)
        #expect(stats.realSuperseded == 11)
        #expect(stats.targetPairDelayMilliseconds == 0)
        let deadline = try #require(mailbox.nextPreviewDeadline)
        let latest = try #require(mailbox.next(now: mediaHostTime()))
        #expect(deadline == latest.readyTime && mailbox.nextPreviewDeadline == nil)
        #expect(latest.video.sequence == 11)
        #expect(latest.timing?.immediate == true)
        #expect(latest.timing?.audioDelayFloor == 0)
        #expect(latest.timing?.deadline == latest.readyTime)
        #expect(!latest.generated)
        mailbox.finish(generation)
    }
}
