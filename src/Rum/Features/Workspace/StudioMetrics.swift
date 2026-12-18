import IOKit
import SwiftUI

struct RateHistory {
    static let limit = 48
    private(set) var values = [Double]()
    mutating func append(_ value: Double) {
        guard value.isFinite, value >= 0 else { return }
        if values.count == Self.limit { values.removeFirst() }
        values.append(value)
    }
}

struct StudioMetrics: View {
    let model: WorkspaceModel
    var wide: Bool
    let language: AppLanguage
    @Environment(\.studioTheme) private var theme

    var body: some View {
        let data = model.telemetry
        let on = model.hasOutput
        let mint = theme == .paper ? Color(hex: 0x057450) : Color(hex: 0x5ee3b0)
        let blue = theme == .paper ? Color(hex: 0x3e56b6) : Color(hex: 0x94aaff)
        HStack(spacing: 10) {
            if wide {
                tile(language.text("信号", "Signal"), "waveform.path.ecg", blue) {
                    entry(language.text("输入", "Input"), model.inputSize?.description ?? "—")
                    entry(language.text("输出", "Output"), model.outputSize?.description ?? "—")
                    entry(language.text("色彩", "Color"), on ? (model.effectiveHDR10Active ? "HDR10" : "SDR") : "—")
                }
            }
            tile(language.text("系统负载", "System"), "cpu", blue) {
                SystemGauges(usage: data.system, language: language)
            }
            tile(language.text("补帧", "Frame generation"), "square.3.layers.3d", theme.accent) {
                meter(language.text("源信号", "Input"), data.inputFPS, blue)
                meter(language.text("原画", "Native"), data.contentFPS, theme.accent)
                meter(language.text("生成", "Frame Gen"), data.generatedFPS, mint)
            }
            tile(language.text("呈现", "Presentation"), "chart.xyaxis.line", mint) {
                HStack(alignment: .firstTextBaseline, spacing: 4) {
                    Text(rate(data.presentedFPS)).font(.system(size: 24, weight: .semibold, design: .rounded))
                        .foregroundStyle(mint).monospacedDigit()
                    Text("fps").font(.caption).foregroundStyle(.secondary)
                    Spacer(minLength: 10)
                    sparkline(data.history.values, tint: mint).frame(height: 24)
                }
                entry(language.text("延迟 p50", "Latency p50"), time(data.presentationLatencyP50))
                if let error = data.audioSyncErrorMilliseconds, model.applied?.audioEnabled == true {
                    entry(language.text("音画偏差", "Audio offset"), time(error))
                } else {
                    entry(language.text("延迟 p95", "Latency p95"), time(data.presentationLatencyP95))
                }
            }
            .help(language.text("从接收帧到呈现的耗时", "Time from frame arrival in Rum to display presentation."))
        }
        .frame(height: 140)
    }

    private func rate(_ value: Double) -> String {
        model.hasOutput && value.isFinite ? String(format: "%.1f", value) : "—"
    }

    private func time(_ value: Double?) -> String {
        guard let value, value.isFinite, model.hasOutput else { return "—" }
        return String(format: "%.1f ms", value)
    }

    private func tile<Content: View>(
        _ title: String, _ symbol: String, _ color: Color,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 7) {
                Image(systemName: symbol).foregroundStyle(color)
                Text(title).font(.system(size: 12, weight: .semibold))
                Spacer(minLength: 0)
            }.padding(.bottom, 11)
            VStack(spacing: 5) { content() }
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        }
        .padding(15).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(theme.surface, in: RoundedRectangle(cornerRadius: 13))
        .overlay(RoundedRectangle(cornerRadius: 13).strokeBorder(Color.primary.opacity(0.07)))
        .lineLimit(1).minimumScaleFactor(0.85)
    }

    private func entry(_ title: String, _ value: String) -> some View {
        HStack {
            Text(title).foregroundStyle(.secondary)
            Spacer(minLength: 4)
            Text(value).fontWeight(.medium).monospacedDigit()
        }.font(.system(size: 12)).frame(minHeight: 17)
    }

    private func meter(_ title: String, _ value: Double, _ color: Color) -> some View {
        let peak = max(60, model.telemetry.inputFPS, model.telemetry.presentedFPS)
        return HStack(spacing: 6) {
            Text(title).foregroundStyle(.secondary).frame(width: 63, alignment: .leading)
            GeometryReader { proxy in
                Capsule().fill(Color.primary.opacity(0.085))
                    .overlay(alignment: .leading) {
                        Capsule().fill(color).frame(width: proxy.size.width * min(1, max(0, value / peak)))
                    }
            }.frame(height: 4)
            Text(rate(value)).monospacedDigit().frame(width: 34, alignment: .trailing)
        }.font(.system(size: 12)).frame(minHeight: 17)
    }

    private func sparkline(_ values: [Double], tint: Color) -> some View {
        Canvas { context, size in
            var axis = Path()
            axis.move(to: CGPoint(x: 0, y: size.height - 1))
            axis.addLine(to: CGPoint(x: size.width, y: size.height - 1))
            context.stroke(axis, with: .color(.primary.opacity(0.24)), style: StrokeStyle(lineWidth: 1, dash: [3, 3]))
            guard values.count > 1 else { return }
            let scale = max(60, values.max() ?? 0)
            var line = Path()
            for (index, value) in values.enumerated() {
                let p = CGPoint(
                    x: Double(index) * size.width / Double(values.count - 1),
                    y: size.height - 1 - (size.height - 4) * value / scale)
                if index == 0 { line.move(to: p) } else { line.addLine(to: p) }
            }
            context.stroke(line, with: .color(tint), style: StrokeStyle(lineWidth: 1.5, lineJoin: .round))
            line.addLine(to: CGPoint(x: size.width, y: size.height))
            line.addLine(to: CGPoint(x: 0, y: size.height))
            line.closeSubpath()
            context.fill(
                line,
                with: .linearGradient(
                    Gradient(colors: [tint.opacity(0.25), .clear]),
                    startPoint: .zero, endPoint: CGPoint(x: 0, y: size.height)))
        }
        .accessibilityHidden(true)
    }
}

struct SystemUsage: Equatable, Sendable {
    var gpu: Double?
    var cpu: Double?
    var memory: Double?
    var memoryLabel: String {
        guard let memory else { return "—" }
        return String(format: "%.1f GB", Double(ProcessInfo.processInfo.physicalMemory) * memory / 1_073_741_824)
    }

    static func percent(_ fraction: Double?) -> String {
        guard let fraction, fraction.isFinite else { return "—" }
        return String(format: "%.0f%%", 100 * min(1, max(0, fraction)))
    }
}

actor SystemUsageSampler {
    private var previous: host_cpu_load_info_data_t?

    func read() -> SystemUsage {
        var sample = SystemUsage()
        var load = host_cpu_load_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: load) / MemoryLayout<integer_t>.size)
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        let cpu = withUnsafeMutablePointer(to: &load) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics(host, HOST_CPU_LOAD_INFO, $0, &count)
            }
        }
        if cpu == KERN_SUCCESS {
            if let old = previous?.cpu_ticks {
                let now = load.cpu_ticks
                let busy = Double(now.0 &- old.0) + Double(now.1 &- old.1) + Double(now.3 &- old.3)
                let total = busy + Double(now.2 &- old.2)
                if total > 0 { sample.cpu = busy / total }
            }
            previous = load
        }
        var vm = vm_statistics64_data_t()
        count = mach_msg_type_number_t(MemoryLayout.size(ofValue: vm) / MemoryLayout<integer_t>.size)
        let ram = withUnsafeMutablePointer(to: &vm) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        if ram == KERN_SUCCESS {
            let pages = Double(vm.active_count) + Double(vm.wire_count) + Double(vm.compressor_page_count)
            sample.memory = min(1, pages * Double(getpagesize()) / Double(ProcessInfo.processInfo.physicalMemory))
        }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOAccelerator"))
        if service != IO_OBJECT_NULL {
            defer { IOObjectRelease(service) }
            let stats = IORegistryEntryCreateCFProperty(
                service, "PerformanceStatistics" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue()
            if let dict = stats as? [String: Any], let value = dict["Device Utilization %"] as? NSNumber {
                sample.gpu = min(1, max(0, value.doubleValue / 100))
            }
        }
        return sample
    }
}

private struct SystemGauges: View {
    let usage: SystemUsage
    let language: AppLanguage
    @Environment(\.studioTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduce

    var body: some View {
        HStack(spacing: 5) {
            gauge("GPU", usage.gpu, theme == .paper ? .teal : Color(hex: 0x5ee3b0))
            gauge("CPU", usage.cpu, theme == .paper ? .indigo : Color(hex: 0x94aaff))
            gauge("RAM", usage.memory, theme.accent)
        }
        .help(language.text("全系统使用率，内存估算值", "System-wide usage · RAM estimate") + " " + usage.memoryLabel)
    }

    private func gauge(_ title: String, _ value: Double?, _ color: Color) -> some View {
        VStack(spacing: 5) {
            Circle().stroke(Color.primary.opacity(0.09), lineWidth: 4)
                .overlay {
                    Circle().trim(from: 0, to: value ?? 0)
                        .stroke(color, style: StrokeStyle(lineWidth: 4, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                        .animation(reduce ? nil : .easeOut(duration: 0.25), value: value)
                }
                .overlay {
                    Text(SystemUsage.percent(value)).font(.system(size: 11, weight: .semibold))
                        .monospacedDigit().lineLimit(1).minimumScaleFactor(0.7)
                }.frame(width: 43, height: 43)
            Text(title).font(.system(size: 10, weight: .medium)).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .ignore).accessibilityLabel(title).accessibilityValue(
            SystemUsage.percent(value))
    }
}
