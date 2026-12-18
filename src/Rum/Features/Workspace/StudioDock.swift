import AppKit
import GameController
import SwiftUI
import UniformTypeIdentifiers

// Native counterpart to the Veyra top dock. Pointer state stays local to this overlay.
struct StudioDock: View {
    let model: WorkspaceModel
    let language: AppLanguage
    @Binding var languageSelection: AppLanguage
    @Binding var theme: StudioTheme
    @Binding var tab: SessionInspector.Panel
    @Binding var metrics: Bool
    let window: NSWindow?
    @AppStorage("app.rum.macos.dockPinned") private var pinned = true
    @Environment(\.accessibilityReduceMotion) private var reduce
    @State private var revealed = false
    @State private var hovering = false
    @State private var edge = false
    @State private var popup: Item?
    @State private var focus: Item?
    @State private var hideTask: Task<Void, Never>?
    @State private var exporting = false
    @State private var report = SessionReport()
    @State private var exportError: String?
    @Namespace private var selection

    private enum Item: String {
        case home, minimal, pro, export, settings, controller, minimize, maximize, close

        var symbol: String {
            switch self {
            case .home: "gamecontroller.fill"
            case .minimal: "tv"
            case .pro: "slider.horizontal.3"
            case .export: "square.and.arrow.up"
            case .settings: "gearshape"
            case .controller: "gamecontroller"
            case .minimize: "minus"
            case .maximize: "arrow.up.left.and.arrow.down.right"
            case .close: "xmark"
            }
        }

        func title(_ lang: AppLanguage) -> String {
            switch self {
            case .home: lang.text("输入源", "Home")
            case .minimal: lang.text("极简", "Minimal")
            case .pro: lang.text("专业模式", "Pro mode")
            case .export: lang.text("导出性能数据", "Export session CSV")
            case .settings: lang.text("设置", "Settings")
            case .controller: lang.text("手柄", "Controllers")
            case .minimize: lang.text("最小化", "Minimize")
            case .maximize: lang.text("切换全屏", "Toggle Full Screen")
            case .close: lang.text("关闭窗口", "Close window")
            }
        }
    }

    private var visible: Bool { (pinned && !model.previewOnly) || revealed || popup != nil }
    private var active: Item { popup ?? (model.previewOnly ? .minimal : .pro) }
    private var host: NSWindow? { window ?? NSApp.mainWindow }
    private var live: Bool { model.state == .running && model.hasOutput && !model.waitingForInput }

    var body: some View {
        ZStack(alignment: .top) {
            Color.clear.frame(height: 12)
                .contentShape(Rectangle())
                .onHover {
                    edge = $0
                    track()
                }
                .onTapGesture(count: 2) { zoom() }
                .gesture(WindowDragGesture())
            if !visible && (!model.immersive || model.fullscreenControlsVisible) {
                Capsule().fill(Color.primary.opacity(0.34)).frame(width: 44, height: 4)
                    .padding(.top, 5).allowsHitTesting(false)
            }
            if visible {
                bar
                    .padding(.top, 8)
                    .transition(reduce ? .opacity : .offset(y: -66).combined(with: .opacity))
            }
        }
        .animation(reduce ? nil : .spring(duration: 0.44, bounce: 0.11), value: visible)
        .onChange(of: popup) { _, _ in track() }
        .onChange(of: hovering) { _, inside in
            if model.immersive { model.setFullscreenChromeHovering(inside) }
        }
        .onChange(of: pinned) { _, _ in track() }
        .onChange(of: model.previewOnly) { _, _ in track() }
        .onDisappear { hideTask?.cancel() }
        .fileExporter(
            isPresented: $exporting, document: report, contentType: .commaSeparatedText,
            defaultFilename: "Rum-session.csv"
        ) { result in
            if case .failure(let error) = result { exportError = error.localizedDescription }
        }
        .alert(
            language.text("导出失败", "Export failed"),
            isPresented: Binding(
                get: { exportError != nil }, set: { if !$0 { exportError = nil } })
        ) {
            Button("OK") { exportError = nil }
        } message: {
            Text(exportError ?? "")
        }
    }

    private var bar: some View {
        HStack(spacing: 2) {
            key(.home, width: 40)
            separator
            key(.minimal)
            key(.pro)
            key(.export, disabled: !model.hasOutput || !model.active)
            key(.settings)
                .popover(isPresented: presented(.settings), arrowEdge: .top) { settings }
            separator
            key(.controller)
                .popover(isPresented: presented(.controller), arrowEdge: .top) { ControllerInfo(language: language) }
            Circle().fill(live ? Color(hex: 0x42e490) : (model.active ? .orange : .gray.opacity(0.6)))
                .frame(width: 7, height: 7).shadow(color: live ? .green.opacity(0.65) : .clear, radius: 4)
                .frame(width: 18).accessibilityLabel(live ? "Live" : "Idle")
            separator
            key(.minimize, width: 29, disabled: model.immersive)
            key(.maximize, width: 29)
            key(.close, width: 29)
        }
        .padding(.horizontal, 10).frame(height: 44)
        .background(theme == .paper ? Color.white : Color(hex: 0x050507), in: Capsule())
        .overlay(Capsule().strokeBorder(Color.primary.opacity(0.12)))
        .shadow(color: .black.opacity(0.28), radius: 12, y: 5)
        .contentShape(Capsule())
        .onHover {
            hovering = $0
            if !$0 { focus = nil }
            track()
        }
        .background(Capsule().fill(.clear).contentShape(Capsule()).gesture(WindowDragGesture()))
        .animation(reduce ? nil : .snappy(duration: 0.29), value: active)
    }

    private var separator: some View {
        Rectangle().fill(Color.primary.opacity(0.15)).frame(width: 1, height: 16).padding(.horizontal, 3)
    }

    private func key(_ item: Item, width: CGFloat = 32, disabled: Bool = false) -> some View {
        let chosen = active == item
        let hover = focus == item
        let danger = item == .close && hover
        return Button {
            perform(item)
        } label: {
            Image(systemName: item.symbol)
                .font(.system(size: item == .home ? 19 : (width < 30 ? 12 : 15), weight: .medium))
                .foregroundStyle(
                    danger ? Color.red : Color.primary.opacity(chosen || hover || item == .home ? 1 : 0.62)
                )
                .frame(width: width, height: 30)
                .background {
                    if chosen {
                        Capsule().fill(Color.primary.opacity(0.16)).matchedGeometryEffect(id: "selected", in: selection)
                    } else if hover {
                        Capsule().fill(danger ? Color.red.opacity(0.2) : Color.primary.opacity(0.08))
                    }
                }.contentShape(Rectangle())
        }
        .buttonStyle(DockPress()).disabled(disabled).opacity(disabled ? 0.42 : 1)
        .accessibilityLabel(item.title(language)).accessibilityIdentifier("rum.dock." + item.rawValue)
        .accessibilityAddTraits(chosen ? .isSelected : [])
        .onHover { over in
            if over { focus = item } else if focus == item { focus = nil }
        }
        .overlay(alignment: .top) {
            if hover && popup == nil {
                Text(item.title(language)).font(.system(size: 11, weight: .medium))
                    .padding(.horizontal, 9).frame(height: 24).fixedSize()
                    .background(theme.surface, in: RoundedRectangle(cornerRadius: 7))
                    .overlay(RoundedRectangle(cornerRadius: 7).strokeBorder(Color.primary.opacity(0.14)))
                    .shadow(color: .black.opacity(0.28), radius: 5, y: 2)
                    .offset(y: 41).allowsHitTesting(false).accessibilityHidden(true)
                    .transition(reduce ? .opacity : .scale(scale: 0.91, anchor: .top).combined(with: .opacity))
            }
        }.animation(reduce ? nil : .easeOut(duration: 0.14), value: hover)
    }

    private func presented(_ item: Item) -> Binding<Bool> {
        Binding(
            get: { popup == item },
            set: {
                if !$0 && popup == item {
                    popup = nil
                    focus = nil
                }
            })
    }

    private func track() {
        hideTask?.cancel()
        if edge || hovering || popup != nil {
            revealed = true
        } else {
            hideTask = Task { @MainActor in
                do { try await Task.sleep(for: .milliseconds(450)) } catch { return }
                revealed = false
                focus = nil
            }
        }
    }

    private func zoom() {
        if model.immersive { host?.toggleFullScreen(nil) } else { host?.performZoom(nil) }
    }

    private func perform(_ item: Item) {
        switch item {
        case .home, .pro:
            if model.immersive { host?.toggleFullScreen(nil) }
            model.previewExpanded = false
            model.inspectorVisible = true
            tab = item == .home ? .source : .motion
            if item == .home && !model.active { model.draft.source = .captureCard }
        case .minimal:
            if model.immersive { host?.toggleFullScreen(nil) }
            model.previewExpanded = true
        case .settings, .controller: popup = item
        case .export:
            report = SessionReport(model: model)
            exporting = true
        case .minimize: host?.performMiniaturize(nil)
        case .maximize: model.toggleFullScreen()
        case .close: host?.performClose(nil)
        }
    }

    private var settings: some View {
        VStack(alignment: .leading, spacing: 15) {
            HStack {
                Label(language.text("设置", "Settings"), systemImage: "gearshape").font(.headline)
                Spacer()
                Text("Rum  \(model.appVersion.displayLabel)").font(.caption).foregroundStyle(.secondary)
            }
            Picker(language.text("外观", "Appearance"), selection: $theme) {
                ForEach(StudioTheme.allCases, id: \.self) { value in Text(value.name(language)).tag(value) }
            }.pickerStyle(.segmented).labelsHidden()
            Toggle(language.text("固定顶部工具栏", "Pin dock in Pro mode"), isOn: $pinned)
            Toggle(language.text("性能面板", "Show performance panels"), isOn: $metrics)
            Toggle(
                language.text("极简和全屏帧率", "Performance overlay"),
                isOn: Binding(get: { model.fullscreenHUDVisible }, set: { model.fullscreenHUDVisible = $0 })
            )
            Picker(language.text("语言", "Language"), selection: $languageSelection) {
                ForEach(AppLanguage.allCases, id: \.self) { option in Text(option.optionName).tag(option) }
            }
            Divider()
            Button(language.text("性能诊断", "Performance details")) {
                popup = nil
                model.diagnosticsPresented = true
            }
        }.toggleStyle(.switch).controlSize(.small).padding(18).frame(width: 288)
    }
}

private struct DockPress: ButtonStyle {
    @Environment(\.accessibilityReduceMotion) private var reduce
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.scaleEffect(configuration.isPressed && !reduce ? 0.87 : 1)
            .opacity(configuration.isPressed ? 0.7 : 1)
            .animation(reduce ? nil : .snappy(duration: 0.22), value: configuration.isPressed)
    }
}

private struct ControllerInfo: View {
    let language: AppLanguage
    @State private var controllers = [String]()
    private func reload() {
        controllers = GCController.controllers().map { $0.vendorName ?? $0.productCategory }
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label(language.text("手柄", "Controllers"), systemImage: "gamecontroller").font(.headline)
            if controllers.isEmpty {
                Text(
                    language.text("未检测到手柄。可通过蓝牙或 USB 连接。", "No controllers detected. Connect one via Bluetooth or USB.")
                )
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            ForEach(controllers.indices, id: \.self) { index in
                Label(controllers[index], systemImage: "checkmark.circle.fill")
            }
        }
        .padding(18).frame(width: 248, alignment: .leading)
        .onAppear { reload() }
        .onReceive(NotificationCenter.default.publisher(for: .GCControllerDidConnect)) { _ in reload() }
        .onReceive(NotificationCenter.default.publisher(for: .GCControllerDidDisconnect)) { _ in reload() }
    }
}

struct SessionReport: FileDocument {
    static let readableContentTypes: [UTType] = [.commaSeparatedText]
    var csv: String = ""
    init() {}
    @MainActor init(model: WorkspaceModel) {
        let data = model.telemetry
        let values = [
            data.inputFPS, data.contentFPS, data.generatedFPS, data.presentedFPS,
            data.presentationLatencyP50, data.presentationLatencyP95, data.audioSyncErrorMilliseconds,
        ]
        csv = "input_fps,content_fps,generated_fps,presented_fps,latency_p50_ms,latency_p95_ms,audio_error_ms\r\n"
        csv +=
            values.map { value in
                guard let value, value.isFinite else { return "" }
                return String(format: "%.2f", locale: Locale(identifier: "en_US_POSIX"), value)
            }.joined(separator: ",") + "\r\n"
    }
    init(configuration: ReadConfiguration) throws {
        guard let data = configuration.file.regularFileContents else { throw CocoaError(.fileReadCorruptFile) }
        csv = String(decoding: data, as: UTF8.self)
    }
    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        FileWrapper(regularFileWithContents: Data(csv.utf8))
    }
}
