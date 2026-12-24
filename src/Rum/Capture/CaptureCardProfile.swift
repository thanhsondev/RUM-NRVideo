import CoreMedia
import Foundation
import IOKit

/// What the connected card can really do: the formats it reports, weighed against the USB link it runs on.
struct CaptureCardProfile: Sendable, Equatable {
    enum Model: Sendable, Equatable { case hd60X, fourKS, fourKX, other }

    /// One-click setups. Each resolves to a format the card itself reports, or to none.
    enum Goal: CaseIterable, Sendable {
        case console, highRefresh, ultraHD
    }

    let model: Model
    let linkBitsPerSecond: Double?
    let formats: [CaptureFormatDescriptor]

    init(_ device: CaptureDeviceDescriptor) {
        let words = device.name.lowercased().split { !$0.isLetter && !$0.isNumber }.joined(separator: " ")
        model =
            if words.contains("hd60 x") {
                .hd60X
            } else if words.contains("4k s") {
                .fourKS
            } else if words.contains("4k x") {
                .fourKX
            } else {
                .other
            }
        linkBitsPerSecond = device.linkBitsPerSecond
        formats = device.formats
    }

    /// Picture data the link carries after USB overhead. The 5 Gbps and 480 Mbps limits separate the raw modes in
    /// Elgato's published 4K S table from the ones it offers only as MJPEG.
    static func rawLimit(linkBitsPerSecond link: Double) -> Double {
        link <= 480e6 ? 0.335e9 : link * 0.64
    }

    /// macOS can list a mode as `420v` although the card has to compress it for the cable.
    func compressesOnCable(_ format: CaptureFormatDescriptor) -> Bool {
        if format.isCompressed { return true }
        guard let linkBitsPerSecond else { return false }
        return format.rawBitsPerSecond > Self.rawLimit(linkBitsPerSecond: linkBitsPerSecond)
    }

    func format(for goal: Goal) -> CaptureFormatDescriptor? {
        // Consoles send 59.94 Hz. Capturing at 60.00 repeats a frame every 17 seconds.
        func distance(_ f: CaptureFormatDescriptor, _ fps: Double) -> Double { abs(f.fps - fps) }
        func best(_ list: [CaptureFormatDescriptor], near fps: Double) -> CaptureFormatDescriptor? {
            // `formats` is sorted with native 420v first, and `min` keeps the first of equals.
            list.min {
                let raw = (compressesOnCable($0) ? 1 : 0, compressesOnCable($1) ? 1 : 0)
                if raw.0 != raw.1 { return raw.0 < raw.1 }
                return distance($0, fps) < distance($1, fps) - 0.01
            }
        }
        let hd = InputPreset.hd1080.size
        switch goal {
        case .console:
            return best(formats.filter { $0.size == hd && distance($0, 60) < 0.1 }, near: 59.94)
        case .highRefresh:
            let fast = formats.filter { distance($0, 120) < 0.2 && !compressesOnCable($0) }
            let qhd = fast.filter { $0.size == InputPreset.qhd1440.size }
            return best(qhd.isEmpty ? fast.filter { $0.size == hd } : qhd, near: 119.88)
        case .ultraHD:
            let uhd = formats.filter { $0.size == InputPreset.uhd4K.size && $0.fps < 60.1 }
            let full = uhd.filter { distance($0, 60) < 0.1 }
            return best(full.isEmpty ? uhd.filter { distance($0, 30) < 0.1 } : full, near: full.isEmpty ? 29.97 : 59.94)
        }
    }

    /// The starting format for a card without a saved choice.
    var recommendedFormat: CaptureFormatDescriptor? { model == .other ? nil : format(for: .console) }

    /// Only what the user can act on, most important first.
    func advice(selected: CaptureFormatDescriptor?) -> [AppText] {
        var result = [AppText]()
        if let link = linkBitsPerSecond, link <= 480e6 {
            result.append(
                AppText(
                    "采集卡运行在 USB 2.0。请使用原装 USB 3 线并直接连接 Mac。",
                    "The card runs at USB 2.0 speed. Use its own USB 3 cable, straight into the Mac."))
        } else if model == .fourKX, let link = linkBitsPerSecond, link < 9e9 {
            result.append(
                AppText(
                    "4K X 当前为 5 Gbps。在 Elgato Capture Device Utility 中开启 USB 10 Gbps 可获得无压缩 4K60。",
                    "The 4K X runs at 5 Gbps. Turn on USB 10 Gbps in Elgato Capture Device Utility for raw 4K60."))
        }
        if let selected, compressesOnCable(selected) {
            result.append(
                AppText(
                    "此格式超出 USB 带宽，画面会先压缩再传输。",
                    "This format needs more than the USB link carries, so the picture arrives compressed."))
        }
        if let selected, selected.size == InputPreset.uhd4K.size, selected.fps < 31 {
            result.append(
                AppText("此 4K 格式最高 30 fps。", "This 4K format stops at 30 fps. Use 1080p or 1440p for 60 fps games."))
        }
        return result
    }

    var linkTitle: String? {
        guard let linkBitsPerSecond else { return nil }
        return linkBitsPerSecond < 1e9
            ? String(format: "USB %.0f Mbps", linkBitsPerSecond / 1e6)
            : String(format: "USB %.0f Gbps", linkBitsPerSecond / 1e9)
    }
}

/// Reads the negotiated speed of the port a capture device sits on.
enum USBLink {
    /// AVFoundation names a USB video device by its location, vendor and product, in one hexadecimal number.
    static func identity(uniqueID: String) -> (location: UInt32, vendor: UInt16, product: UInt16)? {
        guard uniqueID.hasPrefix("0x"), let value = UInt64(uniqueID.dropFirst(2), radix: 16), value >> 32 != 0 else {
            return nil
        }
        return (
            UInt32(truncatingIfNeeded: value >> 32), UInt16(truncatingIfNeeded: value >> 16),
            UInt16(truncatingIfNeeded: value)
        )
    }

    static func bitsPerSecond(uniqueID: String) -> Double? {
        guard let wanted = identity(uniqueID: uniqueID) else { return nil }
        var iterator: io_iterator_t = 0
        guard
            IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOUSBHostDevice"), &iterator)
                == KERN_SUCCESS
        else { return nil }
        defer { IOObjectRelease(iterator) }
        while case let service = IOIteratorNext(iterator), service != 0 {
            defer { IOObjectRelease(service) }
            func number(_ key: String) -> Double? {
                (IORegistryEntryCreateCFProperty(service, key as CFString, kCFAllocatorDefault, 0)?
                    .takeRetainedValue() as? NSNumber)?.doubleValue
            }
            guard number("locationID") == Double(wanted.location), number("idVendor") == Double(wanted.vendor),
                number("idProduct") == Double(wanted.product)
            else { continue }
            if let speed = number("UsbLinkSpeed"), speed > 0 { return speed }
            // IOUSBHostFamily's connection speed codes.
            switch number("USBSpeed") {
            case 3: return 480e6
            case 4: return 5e9
            case 5: return 10e9
            case 6: return 20e9
            default: return nil
            }
        }
        return nil
    }
}
