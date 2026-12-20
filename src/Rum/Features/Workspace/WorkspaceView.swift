import AVFoundation
import AppKit
import SwiftUI

struct WorkspaceView: View {
    @Environment(\.colorScheme) private var colorScheme
    @Bindable var model: WorkspaceModel
    let language: AppLanguage
    @Binding var languageSelection: AppLanguage
    @Binding var theme: StudioTheme
    @State private var tab = SessionInspector.Panel.source
    @State private var hostWindow: NSWindow?
    @Environment(\.accessibilityReduceMotion) private var reduce
    @AppStorage("app.rum.macos.metrics") private var metrics = true

    private var needsSystemMeters: Bool {
        model.previewOnly
            ? model.fullscreenHUDVisible && !model.overlayMetrics.isDisjoint(with: [.gpu, .cpu, .memory])
            : metrics || model.diagnosticsPresented
    }

    var body: some View {
        ZStack {
            if model.immersive {
                Color.black.ignoresSafeArea(.container)
            } else {
                workspace
                    .opacity(model.previewOnly ? 0 : 1)
                    .allowsHitTesting(!model.previewOnly)
                    .accessibilityHidden(model.previewOnly)
            }
        }
        .tint(theme.accent)
        .background(theme.canvas.ignoresSafeArea())
        .background(
            WindowHostAccessor { window in
                if hostWindow !== window { hostWindow = window }
            }
        )
        .overlayPreferenceValue(PreviewBoundsKey.self) { anchor in
            GeometryReader { geometry in
                let bounds =
                    model.previewOnly
                    ? CGRect(origin: .zero, size: geometry.size)
                    : anchor.map { geometry[$0] } ?? .zero
                // Keep one Metal surface alive while only its bounds change.
                // Collapsing the inspector or expanding the preview must not restart capture.
                PreviewPanel(model: model, language: language)
                    .frame(width: bounds.width, height: bounds.height)
                    .position(x: bounds.midX, y: bounds.midY)
                    .opacity(model.previewOnly || anchor != nil ? 1 : 0)
                    .allowsHitTesting(model.previewOnly || anchor != nil)
                    .accessibilityHidden(!model.previewOnly && anchor == nil)
            }
            .ignoresSafeArea(.container, edges: model.immersive ? .all : [])
        }
        .overlay(alignment: .top) {
            GeometryReader { bounds in
                // Leave space for the R mark, developer credit and team badge at minimum width.
                StudioDock(
                    model: model, language: language, languageSelection: $languageSelection,
                    theme: $theme, tab: $tab, metrics: $metrics, window: hostWindow
                )
                .padding(.leading, model.previewOnly ? 0 : max(0, 1060 - bounds.size.width))
            }.frame(height: 58)
        }
        .ignoresSafeArea(.container, edges: .top)
        .toolbarVisibility(.hidden, for: .windowToolbar)
        .onExitCommand {
            if model.immersive {
                model.toggleFullScreen()
            } else if model.previewExpanded {
                model.previewExpanded = false
            }
        }
        .task { await model.refreshDevices() }
        .task(id: needsSystemMeters) {
            guard needsSystemMeters else { return }
            let sampler = SystemUsageSampler()
            while !Task.isCancelled {
                let reading = await sampler.read()
                guard !Task.isCancelled else { break }
                model.telemetry.system = reading
                try? await Task.sleep(for: .seconds(1))
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: AVCaptureDevice.wasConnectedNotification)) { _ in
            Task { await model.refreshDevices() }
        }
        .onReceive(NotificationCenter.default.publisher(for: AVCaptureDevice.wasDisconnectedNotification)) { _ in
            Task { await model.refreshDevices() }
        }
        .onReceive(NotificationCenter.default.publisher(for: NSWindow.didEnterFullScreenNotification)) { note in
            guard hostWindow == nil || (note.object as? NSWindow) === hostWindow else { return }
            model.immersive = true
        }
        .onReceive(NotificationCenter.default.publisher(for: NSWindow.willExitFullScreenNotification)) { note in
            guard hostWindow == nil || (note.object as? NSWindow) === hostWindow else { return }
            model.hideFullscreenControls()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSWindow.didExitFullScreenNotification)) { note in
            guard hostWindow == nil || (note.object as? NSWindow) === hostWindow else { return }
            model.immersive = false
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didResignActiveNotification)) { _ in
            model.handleApplicationResignedActive()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            model.handleApplicationBecameActive()
        }
        .onDisappear { model.stop() }
        .sheet(isPresented: $model.diagnosticsPresented) {
            PerformanceDiagnosticsView(model: model, language: language)
        }
    }

    private var workspace: some View {
        VStack(spacing: 0) {
            GeometryReader { bounds in
                StudioHeader(
                    model: model, language: language, theme: $theme,
                    metrics: $metrics, showStatus: bounds.size.width >= 1300)
            }.frame(height: 58)
            HStack(spacing: 12) {
                VStack(spacing: 10) {
                    Color.clear
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .anchorPreference(key: PreviewBoundsKey.self, value: .bounds) { $0 }
                    StudioTransport(model: model, language: language)
                    if metrics {
                        GeometryReader { proxy in
                            StudioMetrics(model: model, wide: proxy.size.width >= 860, language: language)
                        }.frame(height: 140).transition(.opacity)
                    }
                }
                .animation(reduce || model.active ? nil : .smooth(duration: 0.22), value: metrics)
                if model.inspectorVisible {
                    SessionInspector(model: model, language: language, tab: $tab)
                        .frame(width: 326)
                        .background(theme.surface, in: RoundedRectangle(cornerRadius: 15))
                        .overlay(RoundedRectangle(cornerRadius: 15).strokeBorder(Color.primary.opacity(0.075)))
                        .transition(.opacity.combined(with: .move(edge: .trailing)))
                }
            }
            .animation(reduce || model.active ? nil : .smooth(duration: 0.24), value: model.inspectorVisible)
            .padding(.horizontal, 14)
            .padding(.bottom, 14)
        }
    }
}

private struct FullscreenHUDBadgeView: View {
    let model: WorkspaceModel
    let language: AppLanguage

    var body: some View {
        let summary = model.fullscreenHUDSummary(in: language)
        Text(verbatim: summary)
            .font(.system(size: 10, weight: .medium, design: .monospaced))
            .foregroundStyle(.white.opacity(0.94))
            .lineSpacing(2)
            .fixedSize()
            .padding(.horizontal, 9).padding(.vertical, 5)
            .background(.black.opacity(0.62), in: RoundedRectangle(cornerRadius: summary.contains("\n") ? 8 : 12))
            .padding(.leading, 10).padding(.top, 10)
            .allowsHitTesting(false)
            .accessibilityIdentifier("rum.preview.fps")
    }
}

private struct PerformanceDiagnosticsView: View {
    var model: WorkspaceModel
    let language: AppLanguage

    var body: some View {
        let summary = model.diagnosticSummary(in: language)
        VStack(alignment: .leading, spacing: 18) {
            Text(language.text("性能诊断", "Performance details")).font(.title2)
            ScrollView {
                Text(summary)
                    .font(.system(.body, design: .monospaced)).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            Button(language.text("关闭", "Close")) { model.diagnosticsPresented = false }.keyboardShortcut(.cancelAction)
        }.padding(24).frame(minWidth: 620, idealHeight: 760)
    }
}

private struct PreviewPanel: View {
    @Environment(\.appearsActive) private var appearsActive
    @Environment(\.colorScheme) private var colorScheme
    var model: WorkspaceModel
    let language: AppLanguage

    private var unobstructedFullscreen: Bool {
        model.immersive && model.active && model.hasOutput
            && model.errorMessage == nil && !model.waitingForInput && !model.waitingForPresentation
            && !model.hasBlockingSignalWarning
    }

    private var showsFullscreenOverlays: Bool {
        model.immersive && (!unobstructedFullscreen || model.fullscreenControlsVisible)
    }

    private var showsExpandedOverlays: Bool {
        !model.immersive && model.previewExpanded
    }

    var body: some View {
        let panelShape = RoundedRectangle(
            cornerRadius: model.previewOnly ? 0 : MetalPreviewView.windowedCornerRadius, style: .circular)
        ZStack {
            if !unobstructedFullscreen {
                panelShape.fill(Color(red: 0.02, green: 0.022, blue: 0.03))
            }
            // Keep the preview's corner clipping on the native Metal layer.
            MetalPreviewSurface(
                mailbox: model.mailbox, active: model.active,
                outputFrameDuration: model.outputFrameDuration,
                presentationMode: (model.applied ?? model.draft).effectivePresentationMode,
                direct: (model.applied ?? model.draft).lowLatencyPreview && !model.effectiveHDR10Active,
                syncAfterDrops: model.syncAfterDrops,
                prefersLateSelection: PreviewDisplayTiming.prefersLateSelection(
                    for: model.applied?.interpolation, inputSize: model.inputSize),
                immersive: model.immersive,
                roundedCorners: !model.previewOnly,
                hdr10Active: model.effectiveHDR10Active,
                hdrDisplayStyle: model.draft.hdrDisplayStyle,
                colorAdjustments: model.draft.colorAdjustments,
                onPointerMove: { nearTopChrome, revealsChrome in
                    if revealsChrome {
                        model.revealFullscreenControls(pointerNearTopChrome: nearTopChrome)
                    } else {
                        model.noteFullscreenPointerMicroMove()
                    }
                },
                onDisplayIDChange: { model.setPreviewDisplayID($0) },
                onDisplayEDRHeadroomChange: { model.setDisplayEDRHeadroom($0) }
            )
            .allowsHitTesting(false).accessibilityHidden(true)

            if model.originalComparison && model.active && model.hasOutput {
                Rectangle().fill(.white.opacity(0.75)).frame(width: 1)
                    .allowsHitTesting(false).accessibilityHidden(true)
                VStack {
                    Spacer()
                    HStack(spacing: 0) {
                        comparisonLabel(language.text("原画", "Original"))
                        comparisonLabel(language.text("处理后", "Processed"))
                    }.padding(.bottom, 16)
                }.allowsHitTesting(false)
            }

            if !model.active || !model.hasOutput {
                idleBackdrop(in: panelShape)
            } else if model.waitingForInput {
                ZStack {
                    panelShape.fill(Color.black.opacity(0.45))
                    VStack(spacing: 12) {
                        ProgressView()
                            .controlSize(.large)
                            .tint(colorScheme.workspaceAccent)
                        Text(language.text("正在等待 HDMI 信号…", "Waiting for HDMI Signal…"))
                            .font(.title3.weight(.medium))
                            .foregroundStyle(.white)
                    }
                    .padding(.horizontal, 24)
                    .padding(.vertical, 18)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                }
                .allowsHitTesting(false)
            } else if model.waitingForPresentation {
                ZStack {
                    panelShape.fill(Color.black.opacity(0.35))
                    VStack(spacing: 12) {
                        ProgressView()
                            .controlSize(.large)
                            .tint(colorScheme.workspaceAccent)
                        Text(language.text("已收到画面，正在等待显示呈现…", "Video received, waiting for display presentation…"))
                            .font(.title3.weight(.medium))
                            .foregroundStyle(.white)
                    }
                    .padding(.horizontal, 24)
                    .padding(.vertical, 18)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                }
                .allowsHitTesting(false)
            }
        }
        .overlay {
            if !model.previewOnly {
                panelShape
                    .strokeBorder(Color.primary.opacity(0.08), lineWidth: 1)
                    .allowsHitTesting(false)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .onTapGesture(count: 2) {
            if model.immersive { model.toggleFullScreen() } else { model.togglePreviewExpansion() }
        }
        .overlay(alignment: .top) {
            if model.previewOnly {
                if let error = model.errorMessage {
                    fullscreenErrorBanner(
                        error.localized(in: language),
                        settingsPane: model.permissionErrorPane)
                }
            } else if let message = model.errorMessage {
                let settingsPane = model.permissionErrorPane
                windowedFloatingBanner(
                    text: message.localized(in: language),
                    icon: "exclamationmark.triangle.fill",
                    actionTitle: settingsPane != nil
                        ? language.text("打开系统设置", "Open System Settings") : nil,
                    action: settingsPane.map { pane in { model.openPrivacySettings(for: pane) } },
                    dismiss: { model.errorMessage = nil })
            } else if let warning = model.signalWarning {
                windowedFloatingBanner(
                    text: warning.localized(in: language),
                    icon: "antenna.radiowaves.left.and.right.slash",
                    actionTitle: model.isColorModeMismatchWarning
                        ? language.text("切换为自动", "Switch to Auto") : nil,
                    action: model.isColorModeMismatchWarning ? { model.switchColorModeToAutomatic() } : nil,
                    dismiss: nil)
            }
        }
        .overlay(alignment: .topLeading) {
            if model.previewOnly && model.active && model.hasOutput && model.fullscreenHUDVisible
                && !model.waitingForInput && !model.waitingForPresentation && model.signalWarning == nil
            {
                FullscreenHUDBadgeView(model: model, language: language)
            } else if showsFullscreenOverlays || showsExpandedOverlays {
                fullscreenStatusPill
                    .allowsHitTesting(false)
            }
        }
        .overlay(alignment: .topTrailing) {
            if showsFullscreenOverlays || showsExpandedOverlays {
                GeometryReader { geometry in
                    fullscreenActionButtons(compact: geometry.size.width < (model.immersive ? 1160 : 1420))
                        .frame(maxWidth: .infinity, alignment: .trailing)
                }
            }
        }
        .onDisappear { model.hideFullscreenControls() }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(language.text("视频预览", "Video Preview"))
    }

    private func idleBackdrop(in shape: RoundedRectangle) -> some View {
        StudioWelcome(model: model, language: language).clipShape(shape)
    }

    private func windowedFloatingBanner(
        text: String, icon: String, actionTitle: String? = nil, action: (() -> Void)? = nil,
        dismiss: (() -> Void)?
    ) -> some View {
        HStack(spacing: 10) {
            Image(systemName: icon)
                .foregroundStyle(colorScheme.workspaceWarning)
            Text(text)
                .font(.callout)
                .foregroundStyle(.primary)
                .lineLimit(2)
                .textSelection(.enabled)
            if let actionTitle, let action {
                Button(actionTitle, action: action)
                    .buttonStyle(.borderedProminent)
                    .tint(colorScheme.workspaceAccent)
                    .controlSize(.small)
            }
            if let dismiss {
                Button {
                    dismiss()
                } label: {
                    Image(systemName: "xmark")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(language.text("关闭提示", "Dismiss Banner"))
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(Capsule().strokeBorder(colorScheme.workspaceWarning.opacity(0.45), lineWidth: 1))
        .shadow(color: .black.opacity(0.35), radius: 12, y: 4)
        .padding(.top, 14)
        .padding(.horizontal, 20)
    }

    private func fullscreenErrorBanner(_ text: String, settingsPane: PrivacySettingsPane?) -> some View {
        HStack(spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.orange)
            Text(text)
                .font(.callout)
                .foregroundStyle(.white)
                .lineLimit(2)
            if let settingsPane {
                Button(language.text("打开系统设置", "Open System Settings")) {
                    model.openPrivacySettings(for: settingsPane)
                }
                .buttonStyle(.borderedProminent)
                .tint(.mint)
                .controlSize(.small)
            }
            Button {
                model.errorMessage = nil
            } label: {
                Image(systemName: "xmark")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.white.opacity(0.75))
            }
            .buttonStyle(.plain)
            .accessibilityLabel(language.text("关闭错误提示", "Dismiss Error"))
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(.black.opacity(0.72), in: Capsule())
        .overlay(Capsule().strokeBorder(Color.orange.opacity(0.55), lineWidth: 1))
        .environment(\.colorScheme, .dark)
        .padding(.top, 54)
        .padding(.horizontal, 20)
    }

    private var fullscreenStatusPill: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(
                    model.signalWarning != nil || model.waitingForInput
                        ? .orange : (model.state == .running ? .mint : .gray)
                )
                .frame(width: 6, height: 6)
            Text(
                model.signalWarning?.localized(in: language)
                    ?? (model.waitingForInput
                        ? language.text("等待 HDMI 信号", "Waiting for HDMI Signal")
                        : (model.effectiveHDR10Active
                            ? (model.displaySupportsActiveEDR
                                ? language.text("HDR10 实时预览", "Live HDR10")
                                : language.text("HDR10 → SDR 映射中", "HDR10 → SDR Tone-Mapping"))
                            : (model.active ? language.text("实时预览", "Live Preview") : language.text("待机", "Standby"))))
            )
            if model.originalComparison {
                Text(language.text("· 左原画 / 右处理", "· Original / Processed")).foregroundStyle(.mint)
            }
        }
        .font(.caption.weight(.medium))
        .foregroundStyle(.white.opacity(0.9))
        .padding(.horizontal, 12).padding(.vertical, 7)
        .background(.black.opacity(0.45), in: Capsule())
        .overlay(Capsule().strokeBorder(Color.white.opacity(0.12), lineWidth: 1))
        .environment(\.colorScheme, .dark)
        .padding(14)
    }

    private func fullscreenActionButtons(compact: Bool) -> some View {
        HStack(spacing: 8) {
            if model.active, model.applied?.source == .captureCard, model.applied?.audioEnabled == true {
                CaptureVolumeControl(model: model, language: language, compact: compact)
            }
            if !model.immersive {
                overlayControl(
                    language.text("全屏", "Full Screen"), icon: "arrow.up.left.and.arrow.down.right", iconOnly: compact
                ) {
                    model.toggleFullScreen()
                }
                .accessibilityIdentifier("rum.preview.fullscreen")
                .help(language.text("进入全屏 (⌃⌘F)", "Enter Full Screen (⌃⌘F)"))
            }
            overlayControl(
                model.immersive
                    ? language.text("退出全屏", "Exit Full Screen") : language.text("恢复工作区", "Restore Workspace"),
                icon: "arrow.down.right.and.arrow.up.left", iconOnly: compact
            ) {
                if model.immersive { model.toggleFullScreen() } else { model.togglePreviewExpansion() }
            }
        }
        .environment(\.colorScheme, .dark)
        .onHover { hovering in
            model.setFullscreenChromeHovering(hovering)
        }
        .onDisappear {
            model.setFullscreenChromeHovering(false)
        }
        .padding(14)
    }

    private func overlayControl(_ label: String, icon: String, iconOnly: Bool = false, action: @escaping () -> Void)
        -> some View
    {
        Button(action: action) {
            HStack(spacing: 6) {
                Image(systemName: icon)
                if !iconOnly { Text(label) }
            }
            .font(.callout.weight(.medium))
            .foregroundStyle(.white)
            .padding(.horizontal, 12).frame(height: 31)
            .background(.black.opacity(0.65), in: Capsule())
            .overlay(Capsule().strokeBorder(Color.white.opacity(0.18)))
            .contentShape(Capsule())
        }.buttonStyle(.plain).accessibilityLabel(label)
    }

    private func comparisonLabel(_ title: String) -> some View {
        Text(title)
            .font(.caption.weight(.semibold))
            .foregroundStyle(.white)
            .padding(.horizontal, 12).padding(.vertical, 6)
            .background(.black.opacity(0.65), in: Capsule())
            .overlay(Capsule().strokeBorder(Color.white.opacity(0.15), lineWidth: 1))
            .environment(\.colorScheme, .dark)
            .frame(maxWidth: .infinity)
    }
}

struct CaptureVolumeControl: View {
    @Bindable var model: WorkspaceModel
    let language: AppLanguage
    var compact = false
    var inInspector = false

    var body: some View {
        let muted = model.audioControls.muted
        let percent = Int((model.captureVolume * 100).rounded())
        let label = muted ? language.text("取消静音", "Unmute") : language.text("静音", "Mute")
        let symbol = percent == 0 ? "speaker.fill" : "speaker.wave.\(min(3, 1 + percent / 34)).fill"
        HStack(spacing: 6) {
            Button(action: model.toggleAudioMute) {
                Image(systemName: muted ? "speaker.slash.fill" : symbol)
                    .font(.system(size: 13, weight: .medium))
                    .contentTransition(.symbolEffect(.replace))
                    .frame(width: 26, height: 30)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(label + " (⌥⌘M)")
            .accessibilityLabel(label)
            .accessibilityIdentifier("rum.audio.mute")
            Slider(value: $model.captureVolume, in: 0...1, step: 0.01, onEditingChanged: model.setVolumeEditing)
                .controlSize(.small)
                .frame(width: inInspector ? nil : (compact ? 82 : 102))
                .tint(inInspector ? Color.accentColor : .white)
                .opacity(muted ? 0.6 : 1)
                .accessibilityLabel(language.text("采集卡音量", "Capture volume"))
                .accessibilityValue("\(percent)%")
                .accessibilityIdentifier("rum.audio.volume")
            Text("\(percent)%")
                .font(.system(size: 11, weight: .medium).monospacedDigit())
                .foregroundStyle(muted ? .secondary : .primary)
                .frame(width: 34, alignment: .trailing)
                .accessibilityHidden(true)
        }
        .frame(height: 31)
        .padding(.leading, inInspector ? 0 : 6)
        .padding(.trailing, inInspector ? 0 : 10)
        .background(.black.opacity(inInspector ? 0 : 0.65), in: Capsule())
        .overlay(Capsule().strokeBorder(Color.white.opacity(inInspector ? 0 : 0.18)).allowsHitTesting(false))
        .onDisappear { model.setVolumeEditing(false) }
    }
}

extension ColorScheme {
    var workspaceAccent: Color {
        self == .light ? StudioTheme.paper.accent : StudioTheme.graphite.accent
    }

    /// High-contrast warning tint meeting W3C WCAG 2.1 AA (>= 4.5:1) on light studio surfaces.
    var workspaceWarning: Color {
        self == .light ? Color(red: 0.65, green: 0.31, blue: 0.0) : .orange
    }

}

private struct PreviewBoundsKey: PreferenceKey {
    static var defaultValue: Anchor<CGRect>? { nil }
    static func reduce(value: inout Anchor<CGRect>?, nextValue: () -> Anchor<CGRect>?) {
        value = nextValue() ?? value
    }
}

private struct WindowHostAccessor: NSViewRepresentable {
    let onResolve: @MainActor (NSWindow?) -> Void

    func makeNSView(context: Context) -> NSView {
        let view = NSView(frame: .zero)
        Task { @MainActor in onResolve(view.window) }
        return view
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        Task { @MainActor in onResolve(nsView.window) }
    }
}
