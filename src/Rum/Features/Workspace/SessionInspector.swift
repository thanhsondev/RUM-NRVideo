import AppKit
import SwiftUI

struct SessionInspector: View {
    @Environment(\.colorScheme) private var colorScheme
    @Bindable var model: WorkspaceModel
    let language: AppLanguage
    @State private var audioDetailsExpanded = false
    @State private var advancedExpanded = true

    @Environment(\.studioTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduce
    @Namespace private var motion
    @Binding var tab: Panel

    enum Panel: CaseIterable {
        case source, motion, display, audio
        var icon: String {
            switch self {
            case .source: "video"
            case .motion: "square.3.layers.3d"
            case .display: "display"
            case .audio: "waveform"
            }
        }
        func name(_ language: AppLanguage) -> String {
            switch self {
            case .source: language.text("输入", "Source")
            case .motion: language.text("补帧", "Motion")
            case .display: language.text("显示", "Display")
            case .audio: language.text("音频", "Audio")
            }
        }
    }

    private var availableSources: [InputSource] { [.captureCard, .window, .testPattern] }

    private var availableInterpolationModes: [InterpolationStrategy] {
        if model.draft.source == .window {
            return [.off, .double]
        }
        return InterpolationStrategy.availableModes(developmentTools: BuildFeatures.developerUI)
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 2) {
                ForEach(Panel.allCases, id: \.self) { item in
                    Button {
                        withAnimation(reduce ? nil : .snappy(duration: 0.21)) { tab = item }
                    } label: {
                        VStack(spacing: 5) {
                            Image(systemName: item.icon).font(.system(size: 16, weight: .medium)).frame(height: 19)
                            Text(item.name(language)).font(.system(size: 11, weight: .medium))
                        }
                        .frame(maxWidth: .infinity).frame(height: 52)
                        .foregroundStyle(item == tab ? theme.accent : Color.secondary)
                        .background {
                            if item == tab {
                                RoundedRectangle(cornerRadius: 9).fill(theme.accent.opacity(0.12))
                                    .matchedGeometryEffect(id: "selected", in: motion)
                            }
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(item == tab ? .isSelected : [])
                }
            }.padding(10)
            Divider().opacity(0.55)
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    switch tab {
                    case .source:
                        StudioSegmentedControl(
                            selection: $model.draft.source,
                            options: availableSources.map { ($0, shortSourceTitle($0)) }
                        )
                        .disabled(model.choosingWindow || model.active)
                        signalCard
                        shortcuts
                    case .motion:
                        motionCard
                        advancedCard
                    case .display:
                        neuralCard
                        overlayCard
                        displayCard
                        scaleCard
                    case .audio:
                        if model.draft.source == .captureCard {
                            audioCard
                            if !model.draft.audioEnabled {
                                note(
                                    language.text(
                                        "开启以监听采集卡的 HDMI 音频。应用会请求麦克风权限。",
                                        "Enable capture audio to monitor HDMI sound. macOS will request microphone access."
                                    ))
                            }
                        } else {
                            InspectorCard(title: language.text("音频", "Audio"), icon: "speaker.slash") {
                                note(
                                    language.text("只有采集卡支持音频监听。", "Audio monitoring is available with a capture card."))
                            }
                        }
                    }
                }.padding(12)
            }.id(tab).transition(.opacity).scrollIndicators(.automatic)
            Divider().opacity(0.55)
            footerBar.padding(14)
        }
        .tint(theme.accent)
        .onChange(of: model.availableUpscalingTargets, initial: true) { _, _ in model.updateUpscalingTarget() }
        .onChange(of: model.draft.source) { _, next in
            if next == .window && model.draft.interpolation.rawValue > 2 { model.draft.interpolation = .double }
        }
    }

    private func note(_ title: String) -> some View {
        Text(title).font(.system(size: 12)).lineSpacing(3).foregroundStyle(.secondary).fixedSize(
            horizontal: false, vertical: true)
    }

    private var shortcuts: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(language.text("处理流程", "Processing chain")).font(.system(size: 12, weight: .semibold))
                .padding(.leading, 3).padding(.vertical, 10)
            VStack(spacing: 2) {
                chainLink(
                    .motion, label: language.text("补帧", "Frame generation"),
                    value: model.draft.interpolation == .off
                        ? language.text("关闭", "Off") : shortInterpolationTitle(model.draft.interpolation),
                    tint: .mint)
                chainLink(
                    .display, label: "MetalFX",
                    value: model.draft.upscaling == .off ? language.text("关闭", "Off") : language.text("开启", "On"),
                    tint: .indigo)
                if model.draft.source == .captureCard {
                    chainLink(
                        .audio, label: language.text("采集音频", "Capture audio"),
                        value: model.draft.audioEnabled ? language.text("开启", "On") : language.text("关闭", "Off"),
                        tint: .blue)
                }
            }.padding(5)
                .background(Color.primary.opacity(0.035), in: RoundedRectangle(cornerRadius: 12))
                .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Color.primary.opacity(0.075)))
        }
    }

    private func chainLink(_ item: Panel, label: String, value: String, tint: Color) -> some View {
        Button {
            withAnimation(reduce ? nil : .snappy(duration: 0.21)) { tab = item }
        } label: {
            HStack(spacing: 10) {
                Image(systemName: item.icon).font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(tint).frame(width: 26, height: 26)
                    .background(tint.opacity(0.13), in: RoundedRectangle(cornerRadius: 7))
                Text(label).font(.system(size: 12, weight: .medium))
                Spacer()
                Text(value).font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(value == language.text("关闭", "Off") ? Color.secondary : theme.accent)
                Image(systemName: "chevron.right").font(.system(size: 10)).foregroundStyle(.secondary)
            }.padding(.horizontal, 9).frame(height: 43).contentShape(Rectangle())
        }.buttonStyle(StudioButtonStyle())
    }

    private func shortSourceTitle(_ source: InputSource) -> String {
        switch source {
        case .captureCard: language.text("采集卡", "Capture Card")
        case .window: language.text("窗口", "Window")
        case .testPattern: language.text("测试源", "Demo")
        }
    }

    private var selectedDeviceLabel: String {
        model.devices.first(where: { $0.id == model.draft.deviceID })?.name
            ?? language.text("未连接采集卡", "No Capture Card")
    }

    private var selectedFormatLabel: String {
        model.selectedFormat?.title.localized(in: language)
            ?? language.text("请先连接采集卡", "Connect a capture card")
    }

    private var deviceMenuOptions: [StudioMenuOption] {
        if model.devices.isEmpty {
            return [StudioMenuOption(language.text("未连接采集卡", "No Capture Card"), isEnabled: false)]
        }
        return model.devices.map { device in
            StudioMenuOption(device.name, isSelected: model.draft.deviceID == device.id) {
                model.draft.deviceID = device.id
                model.deviceChanged()
            }
        }
    }

    private var formatMenuOptions: [StudioMenuOption] {
        if model.formats.isEmpty {
            return [StudioMenuOption(language.text("请先连接采集卡", "Connect a capture card"), isEnabled: false)]
        }
        return model.formats.map { format in
            StudioMenuOption(format.title.localized(in: language), isSelected: model.draft.formatID == format.id) {
                model.draft.formatID = format.id
            }
        }
    }

    private func goalTitle(_ goal: CaptureCardProfile.Goal) -> String {
        switch goal {
        case .console: language.text("主机 60", "Console 60")
        case .highRefresh: "120 Hz"
        case .ultraHD: "4K"
        }
    }

    @ViewBuilder private func cardSetup(_ profile: CaptureCardProfile) -> some View {
        let goals = CaptureCardProfile.Goal.allCases.compactMap { goal in
            profile.format(for: goal).map { (goal: goal, format: $0) }
        }
        if goals.count > 1 {
            InspectorField(language.text("快速设置", "Quick Setup")) {
                StudioSegmentedControl(
                    selection: Binding(
                        get: { goals.first { $0.format.id == model.draft.formatID }?.goal },
                        set: { picked in
                            if let format = goals.first(where: { $0.goal == picked })?.format {
                                model.draft.formatID = format.id
                            }
                        }),
                    options: goals.map { (Optional($0.goal), goalTitle($0.goal)) })
            }
            .help(
                goals.map { "\(goalTitle($0.goal)): \($0.format.title.localized(in: language))" }.joined(
                    separator: "\n"))
        }
        if let link = profile.linkTitle {
            HStack {
                Text(language.text("连接", "Connection")).foregroundStyle(.secondary)
                Spacer()
                Text(link).monospacedDigit()
            }.font(.caption)
        }
        ForEach(Array(profile.advice(selected: model.selectedFormat).enumerated()), id: \.offset) { _, text in
            note(text.localized(in: language))
        }
    }

    private var signalCard: some View {
        InspectorCard(title: language.text("视频输入", "Video input"), icon: "video") {
            if model.draft.source == .captureCard {
                InspectorField(language.text("设备", "Device")) {
                    HStack(spacing: 6) {
                        StudioMenuButton(title: selectedDeviceLabel, options: deviceMenuOptions).disabled(
                            model.devices.isEmpty)
                        Button {
                            Task { await model.refreshDevices() }
                        } label: {
                            Image(systemName: "arrow.clockwise")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.primary.opacity(0.8))
                                .frame(width: 28, height: 28)
                                .background(
                                    Color.primary.opacity(0.06),
                                    in: RoundedRectangle(cornerRadius: 7, style: .continuous)
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                                        .strokeBorder(Color.primary.opacity(0.09), lineWidth: 1)
                                )
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(language.text("刷新设备与格式", "Refresh Devices and Formats"))
                        .help(language.text("刷新设备与格式", "Refresh Devices and Formats"))
                    }
                }

                InspectorField(language.text("分辨率与帧率", "Format")) {
                    StudioMenuButton(title: selectedFormatLabel, options: formatMenuOptions).disabled(
                        model.formats.isEmpty)
                }
                if let profile = model.cardProfile { cardSetup(profile) }

            } else if model.draft.source == .window {
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(language.text("目标窗口", "Target Window"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Text(model.windowTitle.localized(in: language))
                            .font(.callout.weight(.medium))
                            .lineLimit(1)
                    }
                    Spacer()
                    Button {
                        model.chooseWindow()
                    } label: {
                        Text(
                            model.choosingWindow
                                ? language.text("选择中…", "Picking…")
                                : (model.active
                                    ? language.text("更换窗口", "Change")
                                    : language.text("选择窗口", "Choose"))
                        )
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.primary.opacity(0.9))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(
                            Color.primary.opacity(0.08),
                            in: RoundedRectangle(cornerRadius: 7, style: .continuous)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                .strokeBorder(Color.primary.opacity(0.12), lineWidth: 1)
                        )
                    }
                    .buttonStyle(.plain)
                    .disabled(model.choosingWindow || (model.active && model.draft.source != .window))
                }

                InspectorField(language.text("画质策略", "Resolution")) {
                    StudioMenuButton(
                        title: model.draft.windowResolution.title.localized(in: language),
                        options: WindowResolutionMode.allCases.map { mode in
                            StudioMenuOption(
                                mode.title.localized(in: language),
                                isSelected: model.draft.windowResolution == mode
                            ) {
                                model.draft.windowResolution = mode
                            }
                        }
                    )
                }

                if model.draft.windowResolution == .fixed {
                    InspectorField(language.text("采集画布", "Canvas")) {
                        StudioSegmentedControl(
                            selection: $model.draft.windowPreset,
                            options: [
                                (.hd1080, "1080p"),
                                (.qhd1440, "1440p"),
                                (.uhd4K, "4K"),
                            ]
                        )
                    }
                }
            } else {
                InspectorField(language.text("视频文件", "Video file")) {
                    HStack(spacing: 8) {
                        Button(language.text("打开视频…", "Open Video…")) { model.chooseVideo() }
                        if let file = model.draft.videoFile {
                            Text(file.lastPathComponent).font(.caption).lineLimit(1).truncationMode(.middle)
                                .foregroundStyle(.secondary)
                            Button(language.text("清除", "Clear")) { model.draft.videoFile = nil }
                                .buttonStyle(.link)
                        }
                    }
                }
                InspectorField(language.text("原始尺寸", "Resolution")) {
                    StudioMenuButton(
                        title: model.draft.inputPreset.title.localized(in: language),
                        options: InputPreset.allCases.map { preset in
                            StudioMenuOption(
                                preset.title.localized(in: language),
                                isSelected: model.draft.inputPreset == preset
                            ) {
                                model.draft.inputPreset = preset
                            }
                        }
                    )
                }
                InspectorField(language.text("信号场景", "Pattern")) {
                    StudioMenuButton(
                        title: model.draft.testSignal.title.localized(in: language),
                        options: TestSignal.allCases.map { signal in
                            StudioMenuOption(
                                signal.title.localized(in: language),
                                isSelected: model.draft.testSignal == signal
                            ) {
                                model.draft.testSignal = signal
                            }
                        }
                    )
                }
            }
        }
    }

    private var lsfgOptions: some View {
        VStack(alignment: .leading, spacing: 10) {
            InspectorField(language.text("预设", "Preset")) {
                StudioMenuButton(
                    title: model.draft.bridge.lsfgQuality.title,
                    options: LSFGQuality.allCases.map { item in
                        StudioMenuOption(item.title, isSelected: model.draft.bridge.lsfgQuality == item) {
                            model.draft.bridge.lsfgQuality = item
                        }
                    })
            }
            if !LSFGInterpolator.available {
                note(
                    language.text(
                        "未找到 LSFG 4 数据包，正在使用 Rum 引擎。请先运行 scripts/make-lsfg4.sh。",
                        "No LSFG 4 pack found, so the Rum engine runs. Run scripts/make-lsfg4.sh first."))
            } else if model.effectiveHDR10Active {
                note(language.text("HDR 使用 Rum 引擎。", "HDR uses the Rum engine."))
            } else if model.active {
                note(model.statistics.backend.localized(in: language))
            } else {
                note(
                    language.text(
                        "实验性 SDR 16:9 补帧。其他画面比例使用 Rum 引擎。",
                        "Experimental, SDR 16:9 only. Other shapes use the Rum engine."))
            }
        }.font(.callout)
    }

    private var bridgeOptions: some View {
        let triple = model.draft.interpolation == .triple
        let mode: BridgeSettings.Mode =
            triple && model.draft.bridge.mode == .metalFX ? .balanced : model.draft.bridge.mode
        let modes = BridgeSettings.Mode.allCases.filter { !triple || $0 != .metalFX }
        return VStack(alignment: .leading, spacing: 10) {
            InspectorField(language.text("预设", "Preset")) {
                StudioMenuButton(
                    title: mode.title,
                    options: modes.map { item in
                        StudioMenuOption(item.title, isSelected: mode == item) { model.draft.bridge.mode = item }
                    })
            }
            HStack {
                Text(language.text("保护静态界面", "Protect static HUD"))
                Spacer()
                StudioSwitch(isOn: $model.draft.bridge.protectHUD, label: "Protect static HUD")
            }
            HStack {
                Text(language.text("快速移动保护", "Skip unsafe motion"))
                Spacer()
                StudioSwitch(isOn: $model.draft.bridge.fastFallback, label: "Skip unsafe motion")
            }
            if model.effectiveHDR10Active {
                note(language.text("HDR 使用 Rum 引擎。", "HDR uses the Rum engine."))
            } else if model.active {
                note(model.statistics.backend.localized(in: language))
            } else {
                note(language.text("实验性 SDR 补帧。", "Experimental SDR interpolation."))
            }
        }.font(.callout)
    }

    private var motionCard: some View {
        InspectorCard(title: language.text("流畅度与画质", "Motion & Clarity"), icon: "sparkles") {
            InspectorField(language.text("补帧模式", "Frame Generation")) {
                StudioSegmentedControl(
                    selection: $model.draft.interpolation,
                    options: availableInterpolationModes.map { ($0, shortInterpolationTitle($0)) }
                )
            }

            if model.draft.source != .window && model.draft.backend == .automatic
                && (model.draft.interpolation == .double || model.draft.interpolation == .triple)
            {
                InspectorField(language.text("补帧引擎", "Engine")) {
                    StudioSegmentedControl(
                        selection: $model.draft.bridge.engine,
                        options: [(.rum, "Rum"), (.bridgeplay, "Bridgeplay"), (.lsfg, "LSFG 4")])
                }
                if model.draft.usesBridge {
                    if model.draft.bridge.lsfg { lsfgOptions } else { bridgeOptions }
                }
            }
            if model.draft.interpolation == .double && model.draft.backend == .automatic && !model.draft.usesBridge {
                InspectorField(language.text("补帧档位", "Quality Preset")) {
                    StudioSegmentedControl(
                        selection: $model.draft.hybridQuality,
                        options: [
                            (.hd1080, language.text("高清 · 1080p", "High · 1080p")),
                            (.fast720, language.text("极速 · 720p", "Fast · 720p")),
                        ]
                    )
                }
                .help(
                    language.text(
                        "高清档细节更锐利（⌘1）；极速档延迟更低（⌘2），随时实时切换不断流。",
                        "High maximizes motion detail (⌘1). Fast lowers latency (⌘2). Applies live."
                    ))
            }

            if model.draft.interpolation != .off {
                InspectorField(language.text("呈现策略", "Presentation")) {
                    StudioSegmentedControl(
                        selection: $model.draft.presentationMode,
                        options: PresentationMode.allCases.map { ($0, $0.title.localized(in: language)) }
                    )
                }
            }

            if model.draft.directVideo {
                Label(language.text("低延迟直通 · 始终显示最新帧", "Low latency · Latest frame"), systemImage: "bolt.fill")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(theme.accent)
            }
            if model.draft.interpolation != .off && model.draft.source != .window {
                InspectorField(language.text("插帧功耗", "Frame generation power")) {
                    StudioSegmentedControl(
                        selection: $model.draft.powerPreference,
                        options: [
                            (.lowLatency, language.text("性能优先", "Performance")),
                            (.powerSaving, language.text("省电静音", "Power Saving")),
                        ]
                    )
                }
                .help(
                    language.text(
                        "低延迟保持性能状态以压低尾延迟；省电静音关闭帧间等待大幅降低 CPU 功耗。",
                        "Low Latency holds chip performance state for lower latency; Power Saving significantly reduces CPU power."
                    ))
            }

        }
    }

    private var displayCard: some View {
        InspectorCard(title: language.text("色彩", "Color"), icon: "circle.lefthalf.filled") {
            if model.draft.source == .captureCard {
                InspectorField(language.text("色彩模式", "Color Mode")) {
                    StudioSegmentedControl(
                        selection: $model.draft.colorMode,
                        options: [
                            (.sdrRec709, "SDR"),
                            (.hdr10PQ, "HDR10"),
                            (.automatic, language.text("自动", "Auto")),
                        ]
                    )
                }

                if model.draft.colorMode != .sdrRec709 {
                    InspectorField(language.text("HDR 风格", "HDR Tone")) {
                        StudioSegmentedControl(
                            selection: $model.draft.hdrDisplayStyle,
                            options: [
                                (.enhanced, language.text("增强对比", "Enhanced")),
                                (.reference, language.text("精准参考", "Reference")),
                            ]
                        )
                    }
                    InspectorField(language.text("显示器 HDR", "Display HDR")) {
                        StudioMenuButton(
                            title: model.draft.systemHDRPolicy.title.localized(in: language),
                            options: SystemHDRPolicy.allCases.map { policy in
                                StudioMenuOption(
                                    policy.title.localized(in: language),
                                    isSelected: model.draft.systemHDRPolicy == policy
                                ) {
                                    model.draft.systemHDRPolicy = policy
                                    model.syncSystemHDRMode()
                                }
                            }
                        )
                    }
                }
            } else {
                note(language.text("窗口和测试源使用 SDR。", "Window capture and the built-in demo use SDR."))
            }

            Divider().opacity(0.55)
            HStack {
                Text(language.text("画面调整", "Picture adjustments"))
                    .font(.callout.weight(.medium))
                Spacer()
                Button(language.text("重置", "Reset")) {
                    model.draft.colorAdjustments = .neutral
                }
                .buttonStyle(.link)
                .disabled(model.draft.colorAdjustments.isNeutral)
            }
            InspectorField(language.text("画面风格", "Look")) {
                StudioSegmentedControl(
                    selection: $model.draft.colorAdjustments.look,
                    options: PictureLook.allCases.map { ($0, $0.title.localized(in: language)) })
            }
            .help(language.text("仅用于 SDR 输出。", "Applies to SDR output."))
            colorSlider(
                title: language.text("锐度", "Sharpness"),
                value: colorBinding(\.sharpness), range: 0...1,
                display: String(format: "%.0f%%", model.draft.colorAdjustments.sharpness * 100))
            colorSlider(
                title: language.text("亮度", "Brightness"),
                value: colorBinding(\.brightness), range: -1...1,
                display: percentLabel(model.draft.colorAdjustments.brightness))
            colorSlider(
                title: language.text("对比度", "Contrast"),
                value: colorBinding(\.contrast), range: 0...2,
                display: percentLabel(model.draft.colorAdjustments.contrast - 1))
            colorSlider(
                title: language.text("饱和度", "Saturation"),
                value: colorBinding(\.saturation), range: 0...2,
                display: percentLabel(model.draft.colorAdjustments.saturation - 1))
            colorSlider(
                title: language.text("色相", "Hue"),
                value: colorBinding(\.hue), range: -0.5...0.5,
                display: String(format: "%+.0f°", model.draft.colorAdjustments.hue * 360))
        }
    }

    private func colorBinding(_ keyPath: WritableKeyPath<ColorAdjustments, Float>) -> Binding<Double> {
        Binding(
            get: {
                let adjustments = model.draft.colorAdjustments.clamped
                return Double(adjustments[keyPath: keyPath])
            },
            set: { next in
                var adjustments = model.draft.colorAdjustments
                adjustments[keyPath: keyPath] = Float(next)
                model.draft.colorAdjustments = adjustments.clamped
            })
    }

    private func percentLabel(_ value: Float) -> String {
        String(format: "%+.0f%%", value * 100)
    }

    private func colorSlider(title: String, value: Binding<Double>, range: ClosedRange<Double>, display: String)
        -> some View
    {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text(title).font(.caption)
                Spacer()
                Text(display).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
            Slider(value: value, in: range)
                .controlSize(.small)
        }
    }

    private var scaleCard: some View {
        InspectorCard(
            title: language.text("空间放大", "Spatial scaling"), icon: "arrow.up.left.and.down.right.magnifyingglass"
        ) {
            let targets = model.availableUpscalingTargets
            if targets.isEmpty {
                note(
                    model.selectedFormat == nil
                        ? language.text("选择输入格式后可设置 MetalFX。", "Choose an input format to see available MetalFX sizes.")
                        : language.text("没有更高的分辨率可用。", "No larger output size is available for this input."))
            } else {
                HStack {
                    Text(language.text("MetalFX 超分", "MetalFX Upscaling"))
                        .font(.callout)
                    Spacer()
                    StudioSwitch(
                        isOn: Binding(
                            get: { model.draft.upscaling == .metalFXSpatial },
                            set: { model.draft.upscaling = $0 ? .metalFXSpatial : .off }
                        ),
                        label: language.text("MetalFX 超分", "MetalFX Upscaling")
                    )
                }
                if model.draft.upscaling != .off {
                    InspectorField(language.text("输出目标", "Target Size")) {
                        StudioMenuButton(
                            title: model.draft.outputPreset.title.localized(in: language),
                            options: targets.map { target in
                                StudioMenuOption(
                                    target.title.localized(in: language),
                                    isSelected: model.draft.outputPreset == target
                                ) {
                                    model.draft.outputPreset = target
                                }
                            }
                        )
                    }
                }
            }
        }
    }

    private func shortInterpolationTitle(_ mode: InterpolationStrategy) -> String {
        switch mode {
        case .off: language.text("直通", "Off")
        case .double: "2×"
        case .triple: "3×"
        case .quadruple: "4×"
        }
    }

    private var selectedAudioInputLabel: String {
        if model.draft.audioDeviceID.isEmpty {
            return language.text("采集卡自带音频", "Capture Card Audio")
        }
        return model.audioDevices.first(where: { $0.id == model.draft.audioDeviceID })?.name
            ?? language.text("已断开", "Disconnected")
    }

    private var audioInputOptions: [StudioMenuOption] {
        var list = [
            StudioMenuOption(
                language.text("采集卡自带音频", "Capture Card Audio"),
                isSelected: model.draft.audioDeviceID.isEmpty
            ) {
                model.draft.audioDeviceID = ""
            }
        ]
        list.append(
            contentsOf: model.audioDevices.map { device in
                StudioMenuOption(device.name, isSelected: model.draft.audioDeviceID == device.id) {
                    model.draft.audioDeviceID = device.id
                }
            })
        return list
    }

    private var audioOutputOptions: [StudioMenuOption] {
        var list = [
            StudioMenuOption(
                language.text("跟随系统默认", "System Default"),
                isSelected: model.audioControls.normalizedOutputDeviceID.isEmpty
            ) {
                model.audioControls.outputDeviceID = ""
            }
        ]
        list.append(
            contentsOf: model.audioOutputDevices.map { device in
                let label =
                    device.isDefault
                    ? language.text("\(device.name)（默认）", "\(device.name) (Default)")
                    : device.name
                return StudioMenuOption(
                    label,
                    isSelected: model.audioControls.normalizedOutputDeviceID == device.id
                ) {
                    model.audioControls.outputDeviceID = device.id
                }
            })
        return list
    }

    private var neuralCard: some View {
        let available = NeuralPreview.available
        let supported = model.draft.source != .window && !model.effectiveHDR10Active
        return InspectorCard(title: "MLX-DLSS · NR", icon: "sparkles") {
            StudioSwitch(isOn: $model.neuralEnabled, label: "Neural Rendering")
                .accessibilityIdentifier("rum.neural")
                .disabled(!model.neuralEnabled && (!available || !supported))
        } content: {
            if !available {
                note(language.text("缺少本地模型或辅助程序。", "Local model or helper missing. See README."))
            } else if !supported {
                note(language.text("仅支持 SDR 采集卡和演示。", "Available with SDR capture and demo."))
            } else if model.neuralEnabled {
                StudioSegmentedControl(
                    selection: $model.neuralProfile,
                    options: [(.light, "Light"), (.detail, "Detail"), (.cinema, "Cinema")])
                if model.neuralProfile != .light {
                    HStack {
                        Text(language.text("强度", "Strength"))
                        Spacer()
                        Text(model.neuralStrength, format: .percent.precision(.fractionLength(0)))
                            .monospacedDigit()
                    }
                    .font(.caption)
                    Slider(value: $model.neuralStrength, in: 0...1.5, step: 0.05)
                        .accessibilityLabel(language.text("神经渲染强度", "Neural strength"))
                }
                HStack {
                    Text(language.text("左右对比", "Before / After"))
                    Spacer()
                    Text("⌥⌘C").foregroundStyle(.secondary)
                    StudioSwitch(isOn: $model.originalComparison, label: "Before / After")
                }.font(.callout)
                if model.active {
                    TimelineView(.periodic(from: .now, by: 1)) { _ in
                        let stats = model.mailbox.neural.status
                        if stats.failed {
                            note(language.text("处理失败，使用原画。", "NR unavailable. Playing without the effect."))
                        } else if model.neuralProfile != .light && model.neuralStrength == 0 {
                            note(language.text("原画", "Original at 0%"))
                        } else if stats.applied == 0 {
                            note(language.text("正在预热，保持画面播放…", "Waiting for a fresh NR frame…"))
                        } else {
                            let count = model.neuralProfile == .light ? stats.applied : stats.detailed
                            note(String(format: "NR %.1f ms · %d applied", stats.milliseconds, count))
                        }
                    }
                }
            } else {
                note(
                    language.text(
                        "本地 AI 细节增强。关闭以获得最低延迟。", "Local AI detail enhancement. Leave off for minimum latency."))
            }
        }
    }

    private var overlayCard: some View {
        let title = language.text("性能叠加层", "Performance overlay")
        return InspectorCard(title: title, icon: "rectangle.inset.filled") {
            StudioSwitch(isOn: $model.fullscreenHUDVisible, label: title)
                .accessibilityIdentifier("rum.overlay.show")
        } content: {
            note(language.text("极简和全屏预览 · ⌥⌘S", "Minimal & Full Screen  ·  ⌥⌘S"))
            if model.fullscreenHUDVisible {
                VStack(spacing: 10) {
                    ForEach(OverlayMetric.allCases, id: \.self) { metric in
                        let label = metric.title(language)
                        HStack {
                            Text(label).font(.callout)
                            Spacer()
                            StudioSwitch(
                                isOn: Binding(
                                    get: { model.overlayMetrics.contains(metric) },
                                    set: { enabled in
                                        if enabled {
                                            model.overlayMetrics.insert(metric)
                                        } else {
                                            model.overlayMetrics.remove(metric)
                                        }
                                    }),
                                label: label
                            )
                            .accessibilityIdentifier("rum.overlay." + metric.rawValue)
                        }
                    }
                    Divider()
                    Button(language.text("仅显示帧率", "FPS only")) {
                        model.overlayMetrics = OverlayMetric.standard
                    }
                    .buttonStyle(.plain).font(.caption.weight(.medium)).foregroundStyle(theme.accent)
                    .disabled(model.overlayMetrics == OverlayMetric.standard)
                }
            }
        }
    }

    private var audioCard: some View {
        InspectorCard(
            title: language.text("音频", "Audio"),
            icon: model.audioControls.muted ? "speaker.slash.fill" : "speaker.wave.2.fill"
        ) {
            StudioSwitch(
                isOn: $model.draft.audioEnabled,
                label: language.text("采集卡音频", "Capture Audio")
            )
            .onChange(of: model.draft.audioEnabled) { _, _ in model.audioEnabledChanged() }
        } content: {
            if model.active && model.draft.audioEnabled != (model.applied?.audioEnabled ?? false) {
                Text(
                    language.text(
                        "音频开关需点击底部「应用更改并重启」后生效",
                        "Click \"Apply Changes & Restart\" below for audio changes to take effect."
                    )
                )
                .font(.caption)
                .foregroundStyle(colorScheme.workspaceWarning)
            }
            if model.draft.audioEnabled {
                if model.active && model.applied?.audioEnabled == true {
                    Text(model.audioStatus.localized(in: language))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                CaptureVolumeControl(model: model, language: language, inInspector: true)

                StudioDisclosureRow(
                    title: language.text("设备与音画偏移", "Devices & Sync Offset"),
                    isExpanded: $audioDetailsExpanded
                ) {
                    VStack(alignment: .leading, spacing: 10) {
                        InspectorField(language.text("音频输入", "Audio Input")) {
                            StudioMenuButton(title: selectedAudioInputLabel, options: audioInputOptions)
                        }

                        InspectorField(language.text("音频输出", "Audio Output")) {
                            StudioMenuButton(
                                title: model.selectedAudioOutputName.localized(in: language),
                                options: audioOutputOptions
                            )
                        }

                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text(language.text("音画偏移", "Sync Offset"))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                Spacer()
                                Text(String(format: "%+.0f ms", model.audioControls.clampedOffsetMilliseconds))
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.secondary)
                                if abs(model.audioControls.clampedOffsetMilliseconds) >= 1 {
                                    Button(language.text("归零", "Reset")) { model.resetAudioOffset() }
                                        .buttonStyle(.plain)
                                        .font(.caption.weight(.medium))
                                        .foregroundStyle(theme.accent)
                                }
                            }
                            Slider(
                                value: $model.audioControls.offsetMilliseconds,
                                in: AudioPlaybackControls
                                    .minOffsetMilliseconds...AudioPlaybackControls
                                    .maxOffsetMilliseconds,
                                step: 5
                            )
                        }
                    }
                    .padding(.top, 8)
                }
            } else {
                Text(language.text("开启以同步播放采集卡 HDMI 声音", "Enable to play synced HDMI audio"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var advancedCard: some View {
        VStack(alignment: .leading, spacing: 0) {
            StudioDisclosureRow(
                title: language.text("高级设置", "Advanced"),
                isExpanded: $advancedExpanded
            ) {
                VStack(alignment: .leading, spacing: 12) {
                    InspectorField(language.text("帧率检测", "Cadence Detection")) {
                        StudioMenuButton(
                            title: model.draft.contentMode.title.localized(in: language),
                            options: ContentMode.allCases.map { mode in
                                StudioMenuOption(
                                    mode.title.localized(in: language),
                                    isSelected: model.draft.contentMode == mode
                                ) {
                                    model.draft.contentMode = mode
                                }
                            }
                        )
                    }

                    if model.draft.source == .window {
                        InspectorField(language.text("窗口采样", "Window Sampling")) {
                            StudioMenuButton(
                                title: model.draft.windowSampling.title.localized(in: language),
                                options: WindowSamplingRate.allCases.map { rate in
                                    StudioMenuOption(
                                        rate.title.localized(in: language),
                                        isSelected: model.draft.windowSampling == rate
                                    ) {
                                        model.draft.windowSampling = rate
                                    }
                                }
                            )
                        }
                    }

                    if model.draft.interpolation != .off && model.draft.source != .window {
                        HStack {
                            Text(language.text("快速转镜防撕裂", "Fast-Pan Guard"))
                                .font(.callout)
                            Spacer()
                            StudioSwitch(
                                isOn: $model.draft.fastPanGuardEnabled,
                                label: language.text("快速转镜防撕裂", "Fast-Pan Guard")
                            )
                        }
                        .help(
                            language.text(
                                "可选保护（默认关闭以保证全程满帧补帧）：开启后仅在极端满杆甩镜时瞬时暂留清晰原生帧，以短暂回退原生帧率换取人物边缘不碎，减速后下一帧立即恢复补帧。随时实时生效不断流。",
                                "Optional guard (off by default for 100% interpolated cadence): when enabled, holds crisp native frames only during extreme full-stick whip-pans to avoid silhouette tearing, resuming interpolation on the next calm frame. Applies live."
                            ))
                    }

                    if BuildFeatures.developerUI {
                        Rectangle()
                            .fill(Color.primary.opacity(0.06))
                            .frame(height: 1)
                        InspectorField(language.text("开发者处理器", "Developer Engine")) {
                            StudioMenuButton(
                                title: model.draft.backend.title.localized(in: language),
                                options: ProcessingBackend.allCases.map { backend in
                                    StudioMenuOption(
                                        backend.title.localized(in: language),
                                        isSelected: model.draft.backend == backend
                                    ) {
                                        model.draft.backend = backend
                                    }
                                }
                            )
                        }
                        Button(language.text("开发者性能诊断", "Developer Diagnostics")) {
                            model.diagnosticsPresented = true
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }
                .padding(.top, 10)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.06), lineWidth: 1)
        )
    }

    private var footerBar: some View {
        VStack(spacing: 8) {
            if model.configurationChanged && model.active && !model.canHotApplyConfiguration {
                Button {
                    Task { await model.restart() }
                } label: {
                    Label(
                        language.text("应用更改并重启", "Apply Changes & Restart"),
                        systemImage: "arrow.trianglehead.2.clockwise"
                    )
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(.black)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 9)
                    .background(Color.orange, in: RoundedRectangle(cornerRadius: 9, style: .continuous))
                }
                .buttonStyle(.plain)
            }

            Button {
                if model.active { model.stop() } else { model.start() }
            } label: {
                let isRunning = model.active
                let isDisabled = model.state == .stopping || (!isRunning && !model.canStart)
                let startColor = theme.accentInk
                let stopColor =
                    colorScheme == .light
                    ? Color(red: 0.67, green: 0.16, blue: 0.2)
                    : Color(red: 1.0, green: 0.45, blue: 0.46)
                let startTitle =
                    model.draft.source == .testPattern
                    ? language.text("运行测试", "Run demo") : language.text("开始采集", "Start capture")
                Label(
                    isRunning ? language.text("停止采集", "Stop Session") : startTitle,
                    systemImage: isRunning ? "stop.fill" : "play.fill"
                )
                .font(.callout.weight(.semibold))
                .foregroundStyle(
                    isDisabled ? Color.primary.opacity(0.38) : (isRunning ? stopColor : startColor)
                )
                .frame(maxWidth: .infinity)
                .padding(.vertical, 9)
                .background(
                    isDisabled
                        ? Color.primary.opacity(0.06)
                        : (isRunning ? Color.red.opacity(0.14) : theme.accent),
                    in: RoundedRectangle(cornerRadius: 9, style: .continuous)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                        .strokeBorder(
                            isDisabled
                                ? Color.primary.opacity(0.09)
                                : (isRunning ? Color.red.opacity(0.32) : Color.clear),
                            lineWidth: 1)
                )
            }
            .buttonStyle(.plain)
            .disabled(model.state == .stopping || (!model.active && !model.canStart))

            HStack(spacing: 6) {
                Circle().fill(model.hasOutput ? Color.mint : Color.secondary).frame(width: 6, height: 6)
                Text(footerText).lineLimit(2).font(.system(size: 11)).foregroundStyle(.secondary)
                Spacer(minLength: 4)
                Text("⌘ ↵").font(.system(size: 11)).foregroundStyle(.secondary)
            }
        }
    }

    private var footerText: String {
        if model.active {
            if model.overloaded { return model.performanceMessage.localized(in: language) }
            return model.hasOutput ? model.activeModeTag(in: language) : language.text("正在连接…", "Connecting…")
        }
        if model.canStart { return language.text("准备就绪", "Ready to start") }
        return model.draft.source == .window
            ? language.text("请选择窗口", "Choose a window") : language.text("等待输入", "Waiting for source")
    }
}

private struct StudioSegmentedControl<Value: Hashable>: View {
    @Environment(\.studioTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduce
    @Environment(\.colorScheme) private var colorScheme
    @Binding var selection: Value
    let options: [(value: Value, title: String)]

    var body: some View {
        HStack(spacing: 2) {
            ForEach(Array(options.enumerated()), id: \.offset) { _, item in
                let isSelected = selection == item.value
                Button {
                    withAnimation(reduce ? nil : .smooth(duration: 0.14)) {
                        selection = item.value
                    }
                } label: {
                    Text(item.title)
                        .font(.system(size: 12, weight: isSelected ? .semibold : .medium))
                        .foregroundStyle(isSelected ? theme.accent : Color.secondary)
                        .lineLimit(1)
                        .minimumScaleFactor(0.85)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6)
                        .padding(.horizontal, 6)
                        .background(
                            isSelected ? theme.accent.opacity(0.13) : Color.clear,
                            in: RoundedRectangle(cornerRadius: 6, style: .continuous)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .strokeBorder(
                                    isSelected ? theme.accent.opacity(0.22) : Color.clear, lineWidth: 1)
                        )
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
        .padding(2)
        .background(
            Color.black.opacity(colorScheme == .light ? 0.05 : 0.28),
            in: RoundedRectangle(cornerRadius: 8, style: .continuous)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.07), lineWidth: 1)
        )
    }
}

private struct StudioMenuOption {
    let title: String
    let isSelected: Bool
    let isEnabled: Bool
    let action: () -> Void

    init(_ title: String, isSelected: Bool = false, isEnabled: Bool = true, action: @escaping () -> Void = {}) {
        self.title = title
        self.isSelected = isSelected
        self.isEnabled = isEnabled
        self.action = action
    }
}

private struct StudioMenuButton: View {
    let title: String
    let options: [StudioMenuOption]

    var body: some View {
        ZStack {
            HStack(spacing: 6) {
                Text(title)
                    .font(.callout)
                    .foregroundStyle(.primary.opacity(0.9))
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer(minLength: 4)
                Image(systemName: "chevron.up.chevron.down")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 10)
            .frame(height: 28)
            .frame(maxWidth: .infinity)
            .background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 7, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .strokeBorder(Color.primary.opacity(0.09), lineWidth: 1)
            )
            .allowsHitTesting(false)

            StudioMenuHitTarget(title: title, options: options)
                .frame(maxWidth: .infinity, minHeight: 28, maxHeight: 28)
        }
        .frame(height: 28)
    }
}

private struct StudioMenuHitTarget: NSViewRepresentable {
    let title: String
    let options: [StudioMenuOption]

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> NSButton {
        let button = NSButton(title: "", target: context.coordinator, action: #selector(Coordinator.showMenu(_:)))
        button.isBordered = false
        button.isTransparent = true
        button.focusRingType = .default
        button.sendAction(on: [.leftMouseDown])
        button.setAccessibilityRole(.popUpButton)
        return button
    }

    func updateNSView(_ nsView: NSButton, context: Context) {
        context.coordinator.options = options
        nsView.setAccessibilityTitle(title)
    }

    final class Coordinator: NSObject {
        var options: [StudioMenuOption] = []

        @MainActor @objc func showMenu(_ sender: NSButton) {
            let menu = NSMenu()
            menu.autoenablesItems = false
            menu.minimumWidth = sender.bounds.width
            var selectedItem: NSMenuItem?
            for (index, option) in options.enumerated() {
                let item = NSMenuItem(
                    title: option.title, action: #selector(selectOption(_:)), keyEquivalent: "")
                item.target = self
                item.tag = index
                item.state = option.isSelected ? .on : .off
                item.isEnabled = option.isEnabled
                if option.isSelected { selectedItem = item }
                menu.addItem(item)
            }
            let origin = NSPoint(x: 0, y: sender.isFlipped ? sender.bounds.height + 4 : -4)
            menu.popUp(positioning: selectedItem, at: origin, in: sender)
        }

        @MainActor @objc private func selectOption(_ sender: NSMenuItem) {
            guard options.indices.contains(sender.tag) else { return }
            options[sender.tag].action()
        }
    }
}

private struct StudioSwitch: View {
    @Environment(\.studioTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduce
    @Environment(\.colorScheme) private var colorScheme
    @Binding var isOn: Bool
    var label: String = ""

    var body: some View {
        Button {
            withAnimation(reduce ? nil : .smooth(duration: 0.16)) {
                isOn.toggle()
            }
        } label: {
            ZStack(alignment: isOn ? .trailing : .leading) {
                Capsule()
                    .fill(
                        isOn ? theme.accent : Color.primary.opacity(colorScheme == .light ? 0.26 : 0.16)
                    )
                    .frame(width: 34, height: 19)
                Circle()
                    .fill(.white)
                    .frame(width: 15, height: 15)
                    .shadow(color: .black.opacity(0.25), radius: 2, y: 1)
                    .padding(2)
            }
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
        .accessibilityValue(isOn ? "On" : "Off")
        .accessibilityAddTraits(.isToggle)
    }
}

private struct StudioDisclosureRow<Content: View>: View {
    @Environment(\.studioTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduce
    let title: String
    @Binding var isExpanded: Bool
    @ViewBuilder let content: () -> Content

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                withAnimation(reduce ? nil : .smooth(duration: 0.18)) {
                    isExpanded.toggle()
                }
            } label: {
                HStack {
                    Text(title)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Image(systemName: "chevron.right")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(.secondary)
                        .rotationEffect(.degrees(isExpanded ? 90 : 0))
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isExpanded {
                content()
            }
        }
    }
}

private struct InspectorCard<Trailing: View, Content: View>: View {
    @Environment(\.studioTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduce
    @Environment(\.colorScheme) private var colorScheme
    let title: String
    let icon: String
    @ViewBuilder let headerTrailing: () -> Trailing
    @ViewBuilder let content: () -> Content

    init(
        title: String,
        icon: String,
        @ViewBuilder headerTrailing: @escaping () -> Trailing = { EmptyView() },
        @ViewBuilder content: @escaping () -> Content
    ) {
        self.title = title
        self.icon = icon
        self.headerTrailing = headerTrailing
        self.content = content
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 15) {
            HStack(spacing: 7) {
                Image(systemName: icon)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(theme.accent)
                Text(title)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(.primary.opacity(0.84))
                Spacer()
                headerTrailing()
            }
            content()
        }
        .padding(13)
        .background(Color.primary.opacity(0.042), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.075), lineWidth: 1)
        )
    }
}

private struct InspectorField<Content: View>: View {
    let label: String
    @ViewBuilder let content: () -> Content

    init(_ label: String, @ViewBuilder content: @escaping () -> Content) {
        self.label = label
        self.content = content
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(label)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(.secondary)
            content()
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}
