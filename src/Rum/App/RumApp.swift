import AppKit
import Darwin
import SwiftUI

@main
enum RumLauncher {
    @MainActor
    static func main() {
        let identifier = Bundle.main.bundleIdentifier ?? "app.rum.macos"
        let lockURL = FileManager.default.temporaryDirectory.appendingPathComponent("\(identifier).lock")
        let descriptor = lockURL.withUnsafeFileSystemRepresentation { path in
            path.map { open($0, O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0o600) } ?? -1
        }
        guard descriptor >= 0 else {
            perror("Rum: could not open the instance lock")
            return
        }
        // Keep the lock file in place. The OS releases the lock when the process exits.
        defer { close(descriptor) }
        let runningApp = NSRunningApplication.runningApplications(withBundleIdentifier: identifier).first {
            $0.processIdentifier != getpid() && $0.isFinishedLaunching && !$0.isTerminated
        }
        // Launch Services covers normal app launches. The lock also covers direct executable launches.
        if flock(descriptor, LOCK_EX | LOCK_NB) != 0 {
            if errno == EWOULDBLOCK {
                runningApp?.activate(options: [.activateAllWindows])
            } else {
                perror("Rum: could not acquire the instance lock")
            }
            return
        }
        if let runningApp, runningApp.activate(options: [.activateAllWindows]) || !runningApp.isTerminated {
            return
        }
        RumApp.main()
    }
}

struct RumApp: App {
    @State private var workspace = WorkspaceModel(defaults: .standard)
    @AppStorage("app.rum.macos.dockPinned") private var dockPinned = true
    @AppStorage(AppLanguage.preferenceKey) private var language = AppLanguage.system
    @AppStorage("app.rum.macos.theme") private var theme: StudioTheme = .graphite
    @State private var updateController = AppUpdateController()

    var body: some Scene {
        let interfaceLanguage = language.resolved
        Window("Rum - MACOS", id: "workspace") {
            WorkspaceView(
                model: workspace, language: interfaceLanguage, languageSelection: $language,
                theme: $theme
            )
            .environment(\.locale, language.locale)
            .environment(\.studioTheme, theme)
            .preferredColorScheme(theme == .paper ? .light : .dark)
            .onOpenURL { workspace.openVideo($0) }
            .frame(minWidth: 990, minHeight: 640)
            .sheet(
                isPresented: Binding(
                    get: { updateController.presentsResult },
                    set: { if !$0 { updateController.dismissResult() } })
            ) {
                UpdateResultView(controller: updateController, language: interfaceLanguage)
            }
            .task {
                SystemDisplayHDRController.shared.restoreOrphanedManagedDisplays()
                updateController.checkAutomaticallyIfNeeded()
                #if RUM_QA
                    if ProcessInfo.processInfo.arguments.contains("--smoke-test") {
                        await smokeTest()
                    }
                #endif
                #if RUM_DEVELOPMENT
                    if ProcessInfo.processInfo.arguments.contains("--demo-autostart") {
                        workspace.draft.source = .testPattern
                        workspace.start()
                    }
                #endif
            }
        }
        .defaultSize(width: 1360, height: 832)
        .windowStyle(.hiddenTitleBar)
        .windowToolbarStyle(.unified(showsTitle: false))
        .restorationBehavior(.disabled)
        .commands {
            CommandGroup(after: .appInfo) {
                Button(interfaceLanguage.text("检查更新…", "Check for Updates…")) {
                    updateController.checkNow()
                }
                .disabled(updateController.state == .checking)
            }
            CommandMenu("Language / 语言") {
                Picker("Language / 语言", selection: $language) {
                    ForEach(AppLanguage.allCases, id: \.self) { option in
                        Text(option.optionName).tag(option)
                    }
                }
                .pickerStyle(.inline)
            }
            CommandGroup(after: .toolbar) {
                Button(
                    workspace.immersive
                        ? interfaceLanguage.text("退出全屏", "Exit Full Screen")
                        : interfaceLanguage.text("进入全屏", "Enter Full Screen")
                ) {
                    workspace.toggleFullScreen()
                }
                .keyboardShortcut("f", modifiers: [.control, .command])
                Toggle(interfaceLanguage.text("固定顶部工具栏", "Pin dock in Pro mode"), isOn: $dockPinned)
                    .keyboardShortcut("d", modifiers: [.command, .option])
                Divider()
                Button(
                    workspace.active
                        ? interfaceLanguage.text("停止会话", "Stop Session")
                        : interfaceLanguage.text("开始会话", "Start Session")
                ) {
                    if workspace.active { workspace.stop() } else { workspace.start() }
                }
                .keyboardShortcut(.return, modifiers: [.command])
                .disabled(workspace.state == .stopping || (!workspace.active && !workspace.canStart))
                Button(
                    workspace.inspectorVisible
                        ? interfaceLanguage.text("隐藏设置栏", "Hide Inspector")
                        : interfaceLanguage.text("显示设置栏", "Show Inspector")
                ) {
                    workspace.inspectorVisible.toggle()
                }
                .keyboardShortcut("i", modifiers: [.command, .option])
                .disabled(workspace.previewOnly)
                Button(
                    workspace.previewExpanded
                        ? interfaceLanguage.text("恢复工作区", "Restore Workspace")
                        : interfaceLanguage.text("画面窗口内最大化", "Expand Preview")
                ) {
                    workspace.togglePreviewExpansion()
                }
                .keyboardShortcut("m", modifiers: [.command, .shift])
                .disabled(workspace.immersive)
                Button(
                    workspace.originalComparison
                        ? interfaceLanguage.text("关闭原画分屏对照", "Hide Original Comparison")
                        : interfaceLanguage.text("左右分屏对照原画", "Compare Original & Processed")
                ) {
                    workspace.originalComparison.toggle()
                }
                .keyboardShortcut("c", modifiers: [.command, .option])
                .disabled(!workspace.active || !workspace.hasOutput)
                Button(
                    workspace.fullscreenHUDVisible
                        ? interfaceLanguage.text("隐藏预览帧率角标", "Hide Performance Overlay")
                        : interfaceLanguage.text("显示预览帧率角标", "Show Performance Overlay")
                ) {
                    workspace.toggleFullscreenHUD()
                }
                .keyboardShortcut("s", modifiers: [.command, .option])
                Button(
                    workspace.audioControls.muted
                        ? interfaceLanguage.text("取消静音", "Unmute Capture Audio")
                        : interfaceLanguage.text("静音采集卡音频", "Mute Capture Audio")
                ) {
                    workspace.toggleAudioMute()
                }
                .keyboardShortcut("m", modifiers: [.command, .option])
                .disabled(!workspace.draft.audioEnabled && workspace.applied?.audioEnabled != true)
                Button(interfaceLanguage.text("提高采集卡音量", "Raise Capture Volume")) {
                    workspace.captureVolume += 0.05
                }
                .keyboardShortcut(.upArrow, modifiers: [.command, .option])
                .disabled(!workspace.draft.audioEnabled && workspace.applied?.audioEnabled != true)
                Button(interfaceLanguage.text("降低采集卡音量", "Lower Capture Volume")) {
                    workspace.captureVolume -= 0.05
                }
                .keyboardShortcut(.downArrow, modifiers: [.command, .option])
                .disabled(!workspace.draft.audioEnabled && workspace.applied?.audioEnabled != true)
                Divider()
                Button(interfaceLanguage.text("直通 · 关闭画面增强", "Passthrough · Video Effects Off")) {
                    workspace.selectQuickProfile(interpolation: .off)
                }
                .keyboardShortcut("0", modifiers: [.command])
                Button(interfaceLanguage.text("2× 高清补帧（1080p 引擎）", "2× High Detail (1080p Engine)")) {
                    workspace.selectQuickProfile(interpolation: .double, hybridQuality: .hd1080)
                }
                .keyboardShortcut("1", modifiers: [.command])
                Button(interfaceLanguage.text("2× 极速补帧（720p 引擎）", "2× Low Latency (720p Engine)")) {
                    workspace.selectQuickProfile(interpolation: .double, hybridQuality: .fast720)
                }
                .keyboardShortcut("2", modifiers: [.command])
                if BuildFeatures.developerUI {
                    Divider()
                    Button(interfaceLanguage.text("开发者性能诊断", "Developer Diagnostics")) {
                        workspace.diagnosticsPresented = true
                    }
                }
            }
        }
    }
}

private struct UpdateResultView: View {
    let controller: AppUpdateController
    let language: AppLanguage

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 10) {
                Image(systemName: iconName)
                    .font(.title2)
                    .foregroundStyle(iconColor)
                Text(language.text("Rum cập nhật", "Rum Updates"))
                    .font(.title2.weight(.semibold))
            }
            content
            HStack {
                Spacer()
                if case .available = controller.state {
                    Button(language.text("Mở GitHub Release", "Open GitHub Release")) {
                        controller.openRelease()
                    }
                    .keyboardShortcut(.defaultAction)
                }
                Button(language.text("Đóng", "Close")) {
                    controller.dismissResult()
                }
                .keyboardShortcut(.cancelAction)
            }
        }
        .padding(24)
        .frame(width: 430)
    }

    @ViewBuilder
    private var content: some View {
        switch controller.state {
        case .idle, .checking:
            HStack(spacing: 10) {
                ProgressView().controlSize(.small)
                Text(language.text("Đang kiểm tra GitHub Releases…", "Checking GitHub Releases…"))
            }
        case .upToDate:
            Text(
                language.text(
                    "Bạn đang dùng bản mới nhất (\(controller.currentVersion.displayLabel)).",
                    "You are using the latest release (\(controller.currentVersion.displayLabel))."))
        case .available(let update):
            VStack(alignment: .leading, spacing: 8) {
                Text(
                    language.text(
                        "Có bản mới \(update.version.description).",
                        "Version \(update.version.description) is available.")
                )
                .font(.headline)
                if let notes = update.notesSummary {
                    Text(notes).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
                Text(update.releaseURL.absoluteString)
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
        case .failed(let message):
            VStack(alignment: .leading, spacing: 8) {
                Text(language.text("Không thể kiểm tra bản mới.", "Could not check for updates."))
                    .font(.headline)
                Text(message).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Button(language.text("Thử lại", "Try Again")) { controller.checkNow() }
            }
        }
    }

    private var iconName: String {
        switch controller.state {
        case .available: "arrow.down.circle.fill"
        case .failed: "exclamationmark.triangle.fill"
        case .upToDate: "checkmark.circle.fill"
        case .idle, .checking: "arrow.triangle.2.circlepath"
        }
    }

    private var iconColor: Color {
        switch controller.state {
        case .available: .green
        case .failed: .orange
        case .upToDate: .green
        case .idle, .checking: .accentColor
        }
    }
}

#if RUM_QA
    extension RumApp {
        @MainActor
        func smokeTest() async {
            let w = workspace
            func pause(_ seconds: Double) async {
                try? await Task.sleep(for: .seconds(seconds))
            }
            func report(_ text: String) {
                FileHandle.standardOutput.write(Data(("QA " + text + "\n").utf8))
            }
            func snapshot(_ name: String) {
                guard let view = NSApp.windows.first(where: { $0.title == "Rum - MACOS" && $0.isVisible })?.contentView,
                    let image = view.bitmapImageRepForCachingDisplay(in: view.bounds)
                else {
                    report("No app view")
                    return
                }
                view.cacheDisplay(in: view.bounds, to: image)
                let url = FileManager.default.temporaryDirectory.appendingPathComponent("rum-" + name + ".png")
                do {
                    try image.representation(using: .png, properties: [:])?.write(to: url)
                    report("snapshot " + url.path)
                } catch { report(error.localizedDescription) }
            }
            func measure(_ name: String) {
                let s = w.mailbox.snapshot()
                report(
                    "counters \(name) submitted=\(s.submitted) unshown=\(s.unpresented) recovered=\(s.redrawRecovered) dropped=\(s.presentationDropped) expired=\(s.generatedExpired) superseded=\(s.realSuperseded) gpuBusy=\(s.gpuBusyUpdates) callbacks=\(s.displayUpdates) direct=\(w.draft.lowLatencyPreview) recovery=\(w.syncAfterDrops) surface=\(w.mailbox.previewPixelSize?.description ?? "-")"
                )
                report(
                    "\(name) front=\(NSApp.isActive) visible=\(NSApp.mainWindow?.occlusionState.contains(.visible) == true) state=\(w.state) input=\(w.inputFPS) content=\(w.contentFPS) generated=\(w.generatedFPS) presented=\(w.presentedFPS) p50=\(w.telemetry.presentationLatencyP50 ?? -1) p95=\(w.telemetry.presentationLatencyP95 ?? -1) received=\(s.received) presentedCount=\(s.presented) midpoints=\(s.presentedGenerated) overwrites=\(s.inputOverwrites) size=\(s.outputSize?.description ?? "-") error=\(w.errorMessage?.english ?? "-")"
                )
            }
            await pause(1.3)
            NSApp.activate()
            NSApp.mainWindow?.makeKeyAndOrderFront(nil)

            if ProcessInfo.processInfo.arguments.contains("--measure-preview") {
                let args = ProcessInfo.processInfo.arguments
                let direct = args.contains("--direct")
                w.draft.testSignal =
                    args.contains("--native60")
                    ? .native60
                    : args.contains("--dynamic")
                        ? .dynamic30to60 : args.contains("--fractional") ? .fractional : .game30over60
                w.draft.inputPreset = args.contains("--uhd") ? .uhd4K : args.contains("--qhd") ? .qhd1440 : .hd1080
                w.draft.upscaling = .off
                w.selectQuickProfile(
                    interpolation: .double, hybridQuality: args.contains("--fast") ? .fast720 : .hd1080)
                w.draft.presentationMode = direct || args.contains("--steady") ? .steady : .responsive
                if direct { w.selectQuickProfile(interpolation: .off) }
                w.neuralEnabled = args.contains("--neural")
                w.draft.bridge.enabled = args.contains("--bridge") || args.contains("--lsfg")
                w.draft.bridge.lsfg = args.contains("--lsfg")
                w.draft.bridge.mode = ProcessInfo.processInfo.arguments.contains("--bridge-fx") ? .metalFX : .balanced
                if ProcessInfo.processInfo.arguments.contains("--cinema") { w.neuralProfile = .cinema }
                w.runDemo()
                await pause(3.5)
                for i in 0..<3 {
                    let start = w.mailbox.snapshot()
                    let time = mediaHostTime()
                    await pause(4)
                    let s = w.mailbox.snapshot()
                    report("neural \(w.mailbox.neural.status) engine=\(s.backend.english) system=\(w.telemetry.system)")
                    let elapsed = mediaHostTime() - time
                    let total = s.presented - start.presented
                    let originals = total - (s.presentedGenerated - start.presentedGenerated)
                    func summary(_ measurements: PresentationLatency, _ count: Int) -> String {
                        let latest = Array(measurements.samples.suffix(max(0, count)))
                        guard let p = PresentationLatency.percentiles(from: latest) else { return "-" }
                        return String(format: "%.2f/%.2f/%.2f", p.p50, p.p95, p.p99)
                    }
                    report(
                        "pacing \(i) front=\(NSApp.isActive) original=\(originals) fps=\(Double(total) / elapsed) "
                            + "lag=\(summary(s.presentationLatency, originals)) ready=\(summary(s.inputReadyLatency, originals)) "
                            + "submit=\(summary(s.queueSubmitLatency, originals)) screen=\(summary(s.submittedPresentationLatency, originals)) "
                            + "interval=\(summary(s.presentedIntervals, total)) refresh=\(s.displayInterval*1000) lead=\(s.displayLead*1000) "
                            + "target=\(s.targetPairDelayMilliseconds) missed=\(s.generatedExpired - start.generatedExpired) "
                            + "gpuBusy=\(s.gpuBusyUpdates - start.gpuBusyUpdates) unshown=\(s.unpresented - start.unpresented)"
                    )
                }
                w.stop()
                await pause(0.3)
                NSApp.terminate(nil)
                return
            }
            theme = .graphite
            w.inspectorVisible = true
            w.draft.source = .captureCard
            w.draft.presentationMode = .responsive
            w.draft.testSignal = .game30over60
            w.draft.upscaling = .off
            w.selectQuickProfile(interpolation: .double, hybridQuality: .hd1080)
            await pause(0.6)
            snapshot("home")
            if let window = NSApp.windows.first(where: { $0.title == "Rum - MACOS" && $0.isVisible }) {
                let size = window.contentLayoutRect.size
                window.setContentSize(NSSize(width: 990, height: 640))
                await pause(0.55)
                snapshot("compact")
                window.setContentSize(size)
            }
            theme = .dusk
            await pause(0.6)
            snapshot("dusk")
            theme = .graphite
            w.runDemo()
            await pause(7.5)
            measure("1080p-2x")
            await pause(3)
            measure("1080p-2x")

            w.originalComparison = true
            w.inspectorVisible = false
            w.selectQuickProfile(interpolation: .double, hybridQuality: .fast720)
            await pause(7.5)
            measure("720p-2x-split")
            w.originalComparison = false
            w.inspectorVisible = true
            w.selectQuickProfile(interpolation: .off)
            await pause(7.5)
            measure("passthrough")
            w.togglePreviewExpansion()
            await pause(1.5)
            snapshot("minimal")
            let savedMetrics = w.overlayMetrics
            w.overlayMetrics = Set(OverlayMetric.allCases)
            await pause(0.35)
            snapshot("minimal-all")
            w.overlayMetrics = savedMetrics
            w.togglePreviewExpansion()
            await pause(1)
            measure("expanded-and-restored")
            w.stop()
            await pause(1.5)
            measure("stopped")
            w.selectQuickProfile(interpolation: .double, hybridQuality: .hd1080)
            w.draft.testSignal = .game30Independent
            w.runDemo()
            await pause(10)
            measure("restart-independent")
            w.stop()
            await pause(1.5)
            w.draft.source = .captureCard
            theme = .paper
            await pause(0.7)
            snapshot("paper")
            report("done")
            NSApp.terminate(nil)
        }
    }
#endif
