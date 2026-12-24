import SwiftUI

enum StudioTheme: String, CaseIterable {
    case graphite, dusk, paper

    var surface: Color {
        switch self {
        case .graphite: Color(hex: 0x16161b)
        case .dusk: Color(hex: 0x1b192b)
        case .paper: Color.white
        }
    }

    var canvas: LinearGradient {
        let colors: [Color]
        switch self {
        case .graphite: colors = [Color(hex: 0x101014), Color(hex: 0x0a0a0e)]
        case .dusk: colors = [Color(hex: 0x201e3e), Color(hex: 0x111022), Color(hex: 0x522835)]
        case .paper: colors = [Color(hex: 0xf4f5f8), Color(hex: 0xe6eaf0)]
        }
        return LinearGradient(colors: colors, startPoint: .topLeading, endPoint: .bottomTrailing)
    }

    var accent: Color {
        switch self {
        case .graphite: Color(hex: 0xff914a)
        case .dusk: Color(hex: 0xff8caa)
        case .paper: Color(hex: 0xb54809)
        }
    }

    var accentInk: Color { self == .paper ? .white : Color(hex: 0x211005) }

    var fill: LinearGradient {
        LinearGradient(
            colors: [self == .dusk ? Color(hex: 0xffbc85) : accent, accent],
            startPoint: .leading, endPoint: .trailing)
    }

    func name(_ language: AppLanguage) -> String {
        switch self {
        case .graphite: language.text("石墨", "Graphite")
        case .dusk: language.text("黄昏", "Dusk")
        case .paper: language.text("浅色", "Paper")
        }
    }
}

private struct StudioThemeEnvironmentKey: EnvironmentKey {
    static let defaultValue = StudioTheme.graphite
}

extension EnvironmentValues {
    var studioTheme: StudioTheme {
        get { self[StudioThemeEnvironmentKey.self] }
        set { self[StudioThemeEnvironmentKey.self] = newValue }
    }
}

extension Color {
    init(hex: UInt) {
        self.init(
            red: Double(hex >> 16 & 255) / 255, green: Double(hex >> 8 & 255) / 255, blue: Double(hex & 255) / 255)
    }
}

struct StudioButtonStyle: ButtonStyle {
    @Environment(\.accessibilityReduceMotion) private var reduce
    @Environment(\.isEnabled) private var enabled
    @Environment(\.studioTheme) private var theme
    @State private var hovered = false
    var selected = false
    var prominent = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12, weight: .semibold))
            .foregroundStyle(prominent ? theme.accentInk : (selected ? theme.accent : Color.primary))
            .frame(minWidth: 30, minHeight: 30)
            .background {
                if prominent {
                    RoundedRectangle(cornerRadius: 9).fill(theme.fill)
                } else if hovered || selected {
                    RoundedRectangle(cornerRadius: 8).fill(
                        selected ? theme.accent.opacity(0.13) : Color.primary.opacity(0.08))
                }
            }
            .brightness(hovered && prominent ? 0.06 : 0)
            .contentShape(Rectangle())
            .opacity(enabled ? (configuration.isPressed ? 0.77 : 1) : 0.34)
            .scaleEffect(!reduce && configuration.isPressed ? 0.965 : 1)
            .animation(reduce ? nil : .snappy(duration: 0.17), value: configuration.isPressed)
            .onHover { hovered = $0 && enabled }
    }
}

struct StudioIcon: View {
    let icon: String
    let title: String
    var selected = false
    var action: () -> Void
    var body: some View {
        Button(action: action) {
            Image(systemName: icon).font(.system(size: 14, weight: .medium))
        }
        .buttonStyle(StudioButtonStyle(selected: selected))
        .help(title).accessibilityLabel(title)
    }
}

struct StudioHeader: View {
    @Bindable var model: WorkspaceModel
    let language: AppLanguage
    @Binding var theme: StudioTheme
    @Binding var metrics: Bool
    let showStatus: Bool

    private var preset: String {
        if model.draft.usesBridge { return "\(model.draft.bridge.engineName) \(model.draft.interpolation.rawValue)×" }
        return switch model.draft.interpolation {
        case .off: language.text("直通", "Passthrough")
        case .double:
            model.draft.hybridQuality == .hd1080
                ? language.text("高清", "High Detail") : language.text("极速", "Low Latency")
        default: "\(model.draft.interpolation.rawValue)×"
        }
    }

    var body: some View {
        HStack(spacing: 9) {
            HStack(spacing: 7) {
                Image("RumMark").resizable().scaledToFit().frame(width: 32, height: 32)
                VStack(alignment: .leading, spacing: 1) {
                    HStack(alignment: .firstTextBaseline, spacing: 7) {
                        Text("Rum").font(.system(size: 21, weight: .bold, design: .rounded)).tracking(-0.8)
                        Text("MACOS").font(.system(size: 9, weight: .bold)).tracking(1.3)
                            .foregroundStyle(.secondary)
                        Text(model.appVersion.displayLabel)
                            .font(.system(size: 9, weight: .semibold, design: .monospaced))
                            .foregroundStyle(theme.accent)
                    }
                    Text("Developed by PSVIETHOA Team")
                        .font(.system(size: 9, weight: .medium)).foregroundStyle(.secondary)
                }
                Image("PSVH").resizable().scaledToFit().frame(width: 41, height: 24)
                    .padding(4).background(.white, in: RoundedRectangle(cornerRadius: 7))
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Rum - MACOS. Developed by PSVIETHOA Team")
            if showStatus {
                Divider().frame(height: 19).padding(.horizontal, 8)
                HStack(spacing: 7) {
                    Circle().fill(statusColor).frame(width: 7, height: 7)
                    Text(status).font(.system(size: 12, weight: .medium)).foregroundStyle(.secondary)
                }
            }
            Spacer(minLength: 16)
            Menu {
                Button(language.text("直通 · 关闭画面增强", "Passthrough · Video Effects Off")) {
                    model.selectQuickProfile(interpolation: .off)
                }
                Button(language.text("高清 · 1080p", "High Detail · 1080p")) {
                    model.selectQuickProfile(interpolation: .double, hybridQuality: .hd1080)
                }
                Button(language.text("极速 · 720p", "Low Latency · 720p")) {
                    model.selectQuickProfile(interpolation: .double, hybridQuality: .fast720)
                }
            } label: {
                HStack(spacing: 7) {
                    Image(systemName: "square.3.layers.3d").foregroundStyle(theme.accent)
                    Text(preset)
                    Image(systemName: "chevron.down").font(.system(size: 9, weight: .semibold)).foregroundStyle(
                        .secondary)
                }.font(.system(size: 12, weight: .medium))
                    .padding(.horizontal, 11).frame(height: 30)
                    .background(Color.primary.opacity(0.055), in: RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Color.primary.opacity(0.09)))
            }.menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                .help(language.text("画质预设", "Quick presets"))
            Divider().frame(height: 19).padding(.horizontal, 3)
            StudioIcon(
                icon: "chart.xyaxis.line", title: language.text("性能面板", "Show or hide metrics"), selected: metrics
            ) {
                metrics.toggle()
            }
            StudioIcon(
                icon: "sidebar.right", title: language.text("设置栏", "Show or hide inspector (⌥⌘I)"),
                selected: model.inspectorVisible
            ) {
                model.inspectorVisible.toggle()
            }
        }
        .lineLimit(1).padding(.leading, 85).padding(.trailing, 16)
        .frame(height: 58)
        .background(Color.clear.contentShape(Rectangle()).gesture(WindowDragGesture()))
    }

    private var statusColor: Color {
        if model.errorMessage != nil || model.signalWarning != nil { return .orange }
        return model.hasOutput && !model.waitingForInput ? .mint : .secondary
    }
    private var status: String {
        if model.errorMessage != nil { return language.text("请检查输入", "Check input") }
        switch model.state {
        case .idle: return language.text("待机", "Standby")
        case .starting: return language.text("连接中", "Connecting")
        case .stopping: return language.text("停止中", "Stopping")
        case .running:
            if model.waitingForInput { return language.text("等待信号", "Waiting for signal") }
            return model.applied?.source == .testPattern
                ? language.text("测试中", "Demo running") : language.text("实时", "Live")
        }
    }
}

struct StudioTransport: View {
    @Bindable var model: WorkspaceModel
    let language: AppLanguage
    @Environment(\.studioTheme) private var theme

    var body: some View {
        HStack(spacing: 9) {
            Button {
                if model.active { model.stop() } else { model.start() }
            } label: {
                Image(systemName: model.active ? "stop.fill" : "play.fill")
            }
            .buttonStyle(StudioButtonStyle(prominent: true))
            .accessibilityLabel(model.active ? language.text("停止", "Stop") : language.text("开始", "Start"))
            .disabled(model.state == .stopping || (!model.active && !model.canStart))
            Text(sourceName).font(.system(size: 12, weight: .medium)).lineLimit(1).truncationMode(.middle)
            if model.hasOutput, let size = model.outputSize {
                Text(size.description).font(.system(size: 11).monospacedDigit()).foregroundStyle(.secondary).lineLimit(
                    1)
            }
            Spacer(minLength: 2)
            if model.applied?.source == .captureCard && model.applied?.audioEnabled == true {
                StudioIcon(
                    icon: model.audioControls.muted ? "speaker.slash.fill" : "speaker.wave.2.fill",
                    title: language.text("静音", "Mute audio"), selected: model.audioControls.muted
                ) { model.toggleAudioMute() }
                Slider(value: $model.audioControls.volume, in: 0...1)
                    .controlSize(.mini).frame(width: 66).accessibilityLabel(language.text("音量", "Volume"))
            }
            let mode = (model.applied ?? model.draft).interpolation
            if mode != .off {
                Text("\(mode.rawValue)×").font(.system(size: 11, weight: .bold, design: .rounded))
                    .foregroundStyle(theme.accent).padding(.horizontal, 7).padding(.vertical, 3)
                    .background(theme.accent.opacity(0.13), in: RoundedRectangle(cornerRadius: 5))
            }
            if model.effectiveHDR10Active {
                Text(model.displaySupportsActiveEDR ? "HDR10" : "HDR → SDR").font(.caption).foregroundStyle(
                    theme.accent)
            }
            Divider().frame(height: 16)
            StudioIcon(
                icon: "rectangle.split.2x1", title: language.text("原画对比", "Compare original (⌥⌘C)"),
                selected: model.originalComparison
            ) { model.originalComparison.toggle() }
            .disabled(!model.hasOutput)
            StudioIcon(icon: "viewfinder", title: language.text("展开预览", "Expand preview (⇧⌘M)")) {
                model.togglePreviewExpansion()
            }
            StudioIcon(icon: "arrow.up.left.and.arrow.down.right", title: language.text("全屏", "Fullscreen (⌃⌘F)")) {
                model.toggleFullScreen()
            }
        }
        .padding(.horizontal, 11).frame(height: 48)
        .background(theme.surface, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Color.primary.opacity(0.065)))
    }

    private var sourceName: String {
        switch (model.applied ?? model.draft).source {
        case .window: model.windowTitle.localized(in: language)
        case .testPattern:
            (model.applied ?? model.draft).videoFile?.lastPathComponent ?? language.text("动态测试源", "Motion test")
        case .captureCard:
            model.devices.first(where: { $0.id == (model.applied ?? model.draft).deviceID })?.name
                ?? language.text("未连接采集卡", "No capture card connected")
        }
    }
}
