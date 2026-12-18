import CoreMedia
import Foundation
import Testing

@testable import Rum

struct StudioTests {
    @Test func rollingGraphKeepsNewestMeasurementsOnly() {
        var graph = RateHistory()
        for value in 0...80 { graph.append(Double(value)) }
        graph.append(.nan)
        graph.append(.infinity)
        graph.append(-1)
        #expect(graph.values.count == RateHistory.limit)
        #expect(graph.values.first == 33)
        #expect(graph.values.last == 80)
    }

    @MainActor @Test func sessionReportContainsOnlyNumbersAndClearsOnReset() {
        let workspace = WorkspaceModel()
        workspace.telemetry.history.append(60)
        workspace.telemetry.inputFPS = 60
        workspace.telemetry.contentFPS = 30
        workspace.telemetry.presentedFPS = 59.94
        workspace.telemetry.generatedFPS = 29.97
        workspace.telemetry.presentationLatencyP50 = 48.245
        let report = SessionReport(model: workspace)
        let rows = report.csv.components(separatedBy: "\r\n")
        #expect(rows.count == 3)
        #expect(rows[0].split(separator: ",").count == 7)
        #expect(rows[1].hasPrefix("60.00,30.00,29.97,59.94,48.2"))
        #expect(rows[1].hasSuffix(",,"))
        workspace.telemetry.reset()
        #expect(workspace.telemetry.history.values.isEmpty)
        #expect(workspace.telemetry.presentationLatencyP50 == nil)
        #expect(workspace.telemetry.presentedFPS == 0)
    }

    @MainActor @Test func deviceCanConnectDisconnectAndReconnectWhileIdle() {
        let workspace = WorkspaceModel()
        let hd = CaptureFormatDescriptor(
            id: "hd", index: 0, size: InputPreset.hd1080.size, subtype: 0x3432_3076,
            duration: CMTime(value: 1, timescale: 60))
        let uhd = CaptureFormatDescriptor(
            id: "uhd", index: 1, size: InputPreset.uhd4K.size, subtype: 0x3432_3076,
            duration: CMTime(value: 1, timescale: 30))
        let device = CaptureDeviceDescriptor(id: "test", name: "Test HDMI", formats: [uhd, hd])
        #expect(!workspace.canStart)
        workspace.applyDiscoveredDevices(video: [device], audio: [])
        #expect(workspace.canStart)
        #expect(workspace.selectedFormat == hd)
        workspace.draft.formatID = uhd.id
        workspace.applyDiscoveredDevices(video: [], audio: [])
        #expect(!workspace.canStart)
        workspace.applyDiscoveredDevices(video: [device], audio: [])
        #expect(workspace.selectedFormat == uhd)
        #expect(!workspace.active)
    }

    @MainActor @Test func demoDoesNotRequireHardware() {
        let workspace = WorkspaceModel()
        workspace.draft.source = .testPattern
        for mode in InterpolationStrategy.availableModes(developmentTools: false) {
            workspace.draft.interpolation = mode
            #expect(workspace.canStart)
        }
        workspace.draft.source = .window
        #expect(!workspace.canStart)
        workspace.draft.source = .captureCard
        #expect(!workspace.canStart)
    }

    @MainActor @Test func quickPresetsDoNotChangeInput() {
        let workspace = WorkspaceModel()
        workspace.draft.source = .testPattern
        workspace.selectQuickProfile(interpolation: .double, hybridQuality: .fast720)
        #expect(workspace.draft.hybridQuality == .fast720)
        #expect(workspace.draft.source == .testPattern)
        workspace.selectQuickProfile(interpolation: .off)
        #expect(workspace.draft.interpolation == .off)
        #expect(workspace.canStart)
    }
}
