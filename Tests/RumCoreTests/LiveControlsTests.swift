import Foundation
import Testing

@testable import Rum

struct LiveControlsTests {
    @Test @MainActor func overlaySelectionSurvivesHideAndRestart() throws {
        let name = "RumTests-" + UUID().uuidString
        let defaults = try #require(UserDefaults(suiteName: name))
        defer { defaults.removePersistentDomain(forName: name) }
        let w = WorkspaceModel(defaults: defaults)
        w.telemetry.contentFPS = 30
        w.telemetry.generatedFPS = 29.5
        w.telemetry.presentedFPS = 59.5
        w.overlayMetrics = [.presented, .generated, .native]
        #expect(w.fullscreenHUDSummary(in: .english) == "Native 30.0  FG +29.5 → 59.5 fps")
        w.overlayMetrics.remove(.generated)
        #expect(!w.fullscreenHUDSummary(in: .english).contains("FG"))
        w.toggleFullscreenHUD()
        let restored = WorkspaceModel(defaults: defaults)
        #expect(!restored.fullscreenHUDVisible)
        restored.toggleFullscreenHUD()
        #expect(restored.overlayMetrics == [.native, .presented])
        restored.overlayMetrics.removeAll()
        #expect(!restored.fullscreenHUDVisible)
        restored.toggleFullscreenHUD()
        #expect(restored.overlayMetrics == OverlayMetric.standard)
    }

    @Test @MainActor func volumeDragUpdatesPlaybackAndSavesWhenReleased() throws {
        let name = "RumTests-" + UUID().uuidString
        let defaults = try #require(UserDefaults(suiteName: name))
        defer { defaults.removePersistentDomain(forName: name) }
        let w = WorkspaceModel(defaults: defaults)
        w.captureVolume = 0.7
        w.setVolumeEditing(true)
        w.captureVolume = -2
        #expect(w.mailbox.audioControls().volume == 0)
        w.captureVolume = 2
        #expect(w.mailbox.audioControls().volume == 1)
        w.captureVolume = 0.35
        w.captureVolume = .nan
        #expect(w.mailbox.audioControls().volume == 0.35)
        #expect(SessionPreferences.load(from: defaults)?.audioControls.volume == 0.7)
        w.setVolumeEditing(false)
        #expect(SessionPreferences.load(from: defaults)?.audioControls.volume == 0.35)
        w.toggleAudioMute()
        #expect(w.mailbox.audioControls().muted)
        w.toggleAudioMute()
        #expect(!w.mailbox.audioControls().muted)
        #expect(w.mailbox.audioControls().volume == 0.35)
    }

    @Test @MainActor func compactHUDKeepsMetricsInBoundedRows() {
        let w = WorkspaceModel()
        w.telemetry.presentedFPS = 60
        w.overlayMetrics = [.presented]
        #expect(w.fullscreenHUDSummary(in: .english) == "60.0 fps")
        w.overlayMetrics = Set(OverlayMetric.allCases)
        let lines = w.fullscreenHUDSummary(in: .english).split(separator: "\n")
        #expect(lines.count == 4)
        #expect(lines.allSatisfy { $0.count < 46 })
        #expect(lines.last?.contains("GPU") == true)
    }

    @Test func recentLatencyFollowsRingAcrossWrap() {
        var values = PresentationLatency(capacity: 5)
        #expect(values.recentSamples(limit: 3).isEmpty)
        for i in 1...3 { values.record(seconds: Double(i)) }
        #expect(values.recentSamples(limit: 2) == [2000, 3000])
        for i in 4...7 { values.record(seconds: Double(i)) }
        #expect(values.recentSamples(limit: 4) == [4000, 5000, 6000, 7000])
        #expect(values.recentSamples(limit: 8) == values.samples)
        #expect(values.recentSamples(limit: 0).isEmpty)
    }

    @Test func neuralRejectsLateOrFutureLighting() {
        #expect(NeuralPreview.accepts(source: 1, target: 1.05))
        #expect(!NeuralPreview.accepts(source: 1, target: 1.052))
        #expect(!NeuralPreview.accepts(source: 1, target: 0.999))
        #expect(!NeuralPreview.accepts(source: .nan, target: 1))
    }

    @Test func layerSyncOnlyBypassedOnFastInternalPanel() {
        #expect(!PresentationMode.responsive.requiresDisplaySync(builtIn: true, maximumFPS: 120))
        #expect(PresentationMode.responsive.requiresDisplaySync(builtIn: false, maximumFPS: 120))
        #expect(PresentationMode.responsive.requiresDisplaySync(builtIn: true, maximumFPS: 60))
        #expect(PresentationMode.responsive.requiresDisplaySync(builtIn: true, maximumFPS: .nan))
        #expect(PresentationMode.steady.requiresDisplaySync(builtIn: true, maximumFPS: 120))
    }
}
