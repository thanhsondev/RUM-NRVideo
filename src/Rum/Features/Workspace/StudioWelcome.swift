import SwiftUI

struct StudioWelcome: View {
    var model: WorkspaceModel
    let language: AppLanguage
    @Environment(\.studioTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduce
    @State private var scanning = false

    var body: some View {
        GeometryReader { proxy in
            let compact = proxy.size.height < 385 || proxy.size.width < 680
            ZStack(alignment: .leading) {
                Image("Twilight").resizable().scaledToFill()
                    .frame(width: proxy.size.width, height: proxy.size.height).clipped()
                    .accessibilityHidden(true)
                LinearGradient(colors: [.black.opacity(0.36), .clear], startPoint: .leading, endPoint: .trailing)
                if model.active {
                    HStack(spacing: 12) {
                        ProgressView().controlSize(.small)
                        Text(
                            model.state == .stopping
                                ? language.text("正在停止…", "Stopping…") : language.text("正在准备画面…", "Preparing preview…"))
                    }.padding(16).background(.black.opacity(0.6), in: Capsule())
                        .frame(maxWidth: .infinity)
                } else {
                    VStack(alignment: .leading, spacing: compact ? 10 : 15) {
                        HStack(spacing: 7) {
                            Image(systemName: symbol)
                            Text(label.uppercased()).tracking(1.55)
                        }.font(.system(size: 11, weight: .semibold)).foregroundStyle(Color(hex: 0xffb279))
                        Text(title).font(.system(size: compact ? 30 : 42, weight: .bold, design: .rounded))
                            .tracking(-1.1).lineLimit(2).minimumScaleFactor(0.72)
                        Text(detail).font(.system(size: compact ? 13 : 15)).lineSpacing(4)
                            .foregroundStyle(.white.opacity(0.8)).fixedSize(horizontal: false, vertical: true)
                            .lineLimit(3)
                        HStack(spacing: 12) {
                            Button {
                                if needsDevice {
                                    model.runDemo()
                                } else if model.draft.source == .window && !model.canStart {
                                    model.chooseWindow()
                                } else {
                                    model.start()
                                }
                            } label: {
                                Label(
                                    actionTitle,
                                    systemImage: model.draft.source == .window && !model.canStart
                                        ? "macwindow" : "play.fill"
                                )
                                .padding(.horizontal, 17).frame(height: 38)
                            }
                            .buttonStyle(StudioButtonStyle(prominent: true))
                            .disabled(model.choosingWindow)
                            if needsDevice {
                                Button {
                                    scanning = true
                                    Task {
                                        await model.refreshDevices()
                                        try? await Task.sleep(for: .milliseconds(550))
                                        scanning = false
                                    }
                                } label: {
                                    HStack(spacing: 7) {
                                        Image(systemName: "arrow.clockwise")
                                            .rotationEffect(.degrees(scanning && !reduce ? 360 : 0))
                                            .animation(scanning ? .easeInOut(duration: 0.5) : nil, value: scanning)
                                        Text(language.text("重新扫描", "Rescan"))
                                    }.padding(.horizontal, 15).frame(height: 38)
                                        .background(.white.opacity(0.09), in: RoundedRectangle(cornerRadius: 9))
                                        .overlay(RoundedRectangle(cornerRadius: 9).strokeBorder(.white.opacity(0.16)))
                                }.buttonStyle(StudioButtonStyle()).disabled(scanning)
                            }
                        }.padding(.top, compact ? 3 : 9)
                    }
                    .frame(width: min(410, proxy.size.width * 0.49), alignment: .leading)
                    .padding(.leading, proxy.size.width * 0.065)
                }
            }.foregroundStyle(.white).environment(\.colorScheme, .dark)
        }
    }

    private var needsDevice: Bool { model.draft.source == .captureCard && !model.canStart }
    private var symbol: String {
        switch model.draft.source {
        case .captureCard: "cable.connector"
        case .window: "macwindow"
        case .testPattern: "waveform.path.ecg"
        }
    }
    private var label: String {
        switch model.draft.source {
        case .captureCard: language.text("采集卡", "HDMI capture")
        case .window: language.text("窗口采集", "Window capture")
        case .testPattern: language.text("内置测试源", "Built-in demo")
        }
    }
    private var title: String {
        switch model.draft.source {
        case .captureCard:
            needsDevice ? language.text("等待信号", "Waiting for input") : language.text("准备就绪", "Ready to play")
        case .window:
            model.canStart ? model.windowTitle.localized(in: language) : language.text("选择窗口", "Choose a window")
        case .testPattern: language.text("动态测试", "Motion test")
        }
    }
    private var detail: String {
        switch model.draft.source {
        case .window:
            return language.text("选择一个窗口，在本机预览和补帧。", "Select a window to preview and enhance its video locally.")
        case .testPattern:
            return model.draft.videoFile?.lastPathComponent ?? model.draft.testSignal.title.localized(in: language)
        case .captureCard:
            if !needsDevice { return model.selectedFormat?.title.localized(in: language) ?? "" }
            if !model.devices.isEmpty {
                return language.text("请选择可用的输入格式。", "Select a supported capture format in the Source panel.")
            }
            return language.text(
                "通过 USB 连接采集卡，或先运行内置测试。", "Connect a USB capture card to your Mac or try the built-in motion test.")
        }
    }
    private var actionTitle: String {
        if needsDevice || model.draft.source == .testPattern { return language.text("运行测试", "Run demo") }
        if model.draft.source == .window && !model.canStart { return language.text("选择窗口", "Choose window") }
        return language.text("开始采集", "Start capture")
    }
}
