import CoreMedia
import Foundation
import Testing

@testable import Rum

@MainActor struct CaptureCardTests {
    private static let nv12: UInt32 = 0x3432_3076  // 420v
    private static let yuy2: UInt32 = 0x7975_7673  // yuvs
    private static let p010: UInt32 = 0x7834_3230  // x420

    private static func format(
        _ index: Int, _ width: Int, _ height: Int, _ fps: Double, _ subtype: UInt32 = nv12
    ) -> CaptureFormatDescriptor {
        // UVC states a frame interval in 100 ns units.
        let duration = CMTime(value: Int64((10_000_000 / fps).rounded()), timescale: 10_000_000)
        return CaptureFormatDescriptor(
            id: "\(index):\(duration.value):\(duration.timescale)", index: index,
            size: VideoSize(width: width, height: height), subtype: subtype, duration: duration)
    }
    private static func card(
        _ name: String, id: String = "0x22000000fd9009b", link: Double?, _ formats: [CaptureFormatDescriptor]
    ) -> CaptureDeviceDescriptor {
        CaptureDeviceDescriptor(id: id, name: name, formats: formats, linkBitsPerSecond: link)
    }

    private static let hd60X = card(
        "Game Capture HD60 X", link: 5e9,
        [
            format(0, 1920, 1080, 60), format(1, 1920, 1080, 59.94), format(2, 2560, 1440, 60),
            format(3, 3840, 2160, 30), format(4, 3840, 2160, 29.97), format(5, 1920, 1080, 59.94, yuy2),
        ])
    private static let fourKS = card(
        "Elgato 4K S", link: 5e9,
        [
            format(0, 3840, 2160, 59.94), format(1, 3840, 2160, 30), format(2, 2560, 1440, 119.88),
            format(3, 1920, 1080, 119.88), format(4, 1920, 1080, 60), format(5, 1920, 1080, 59.94),
        ])
    private static func fourKX(link: Double) -> CaptureDeviceDescriptor {
        card(
            "Elgato 4K X", link: link,
            [
                format(0, 3840, 2160, 60), format(1, 3840, 2160, 59.94), format(2, 2560, 1440, 119.88),
                format(3, 1920, 1080, 119.88), format(4, 1920, 1080, 59.94),
            ])
    }

    /// Elgato's published 4K S modes on a 5 Gbps port: the raw formats and rates it has, and ones it has only as MJPEG.
    @Test func bandwidthRuleMatchesThePublished4KSTable() {
        let profile = CaptureCardProfile(Self.fourKS)
        let raw = [
            Self.format(0, 3840, 2160, 30), Self.format(0, 2560, 1440, 60), Self.format(0, 1920, 1080, 120),
            Self.format(0, 3440, 1440, 50), Self.format(0, 2560, 1080, 60, Self.yuy2),
            Self.format(0, 1920, 1080, 60, Self.yuy2), Self.format(0, 1920, 1080, 60, Self.p010),
        ]
        let compressed = [
            Self.format(0, 3840, 2160, 60), Self.format(0, 2560, 1440, 120), Self.format(0, 2560, 1440, 144),
            Self.format(0, 3440, 1440, 60), Self.format(0, 2560, 1440, 60, Self.yuy2),
            Self.format(0, 1920, 1080, 120, Self.yuy2),
        ]
        for f in raw { #expect(!profile.compressesOnCable(f), "\(f.signature)") }
        for f in compressed { #expect(profile.compressesOnCable(f), "\(f.signature)") }
        let slow = CaptureCardProfile(Self.card("Elgato 4K S", link: 480e6, []))
        #expect(!slow.compressesOnCable(Self.format(0, 1280, 720, 30)))
        #expect(slow.compressesOnCable(Self.format(0, 1920, 1080, 60)))
    }

    @Test func eachCardGetsFormatsItCanCarry() {
        func pick(_ device: CaptureDeviceDescriptor, _ goal: CaptureCardProfile.Goal) -> String? {
            CaptureCardProfile(device).format(for: goal)?.signature
        }
        #expect(pick(Self.hd60X, .console) == "1920x1080@59.94:420v")
        #expect(pick(Self.hd60X, .highRefresh) == nil)
        #expect(pick(Self.hd60X, .ultraHD) == "3840x2160@29.97:420v")
        #expect(pick(Self.fourKS, .console) == "1920x1080@59.94:420v")
        #expect(pick(Self.fourKS, .highRefresh) == "1920x1080@119.88:420v")
        #expect(pick(Self.fourKS, .ultraHD) == "3840x2160@59.94:420v")
        #expect(pick(Self.fourKX(link: 10e9), .highRefresh) == "2560x1440@119.88:420v")
        #expect(pick(Self.fourKX(link: 5e9), .highRefresh) == "1920x1080@119.88:420v")
    }

    @Test func adviceNamesTheBottleneck() {
        func count(_ device: CaptureDeviceDescriptor, _ goal: CaptureCardProfile.Goal) -> Int {
            let profile = CaptureCardProfile(device)
            return profile.advice(selected: profile.format(for: goal)).count
        }
        #expect(count(Self.hd60X, .console) == 0 && count(Self.hd60X, .ultraHD) == 1)
        #expect(count(Self.fourKS, .console) == 0 && count(Self.fourKS, .ultraHD) == 1)
        #expect(count(Self.fourKX(link: 10e9), .ultraHD) == 0)
        #expect(count(Self.fourKX(link: 5e9), .console) == 1 && count(Self.fourKX(link: 5e9), .ultraHD) == 2)
        #expect(CaptureCardProfile(Self.card("Cam", link: nil, [])).advice(selected: nil).isEmpty)
    }

    @Test func deviceIDCarriesItsUSBIdentity() throws {
        let id = try #require(USBLink.identity(uniqueID: "0x22000000fd9009b"))
        #expect(id.location == 0x0220_0000 && id.vendor == 0x0fd9 && id.product == 0x009b)
        #expect(USBLink.identity(uniqueID: "elgato") == nil)
        #expect(USBLink.bitsPerSecond(uniqueID: "0xffffffff0fd9ffff") == nil)
    }

    @Test func choiceSurvivesAnotherUSBSpeedAndPort() {
        let model = WorkspaceModel(defaults: UserDefaults(suiteName: "rum-card-\(UUID().uuidString)")!)
        func connect(_ device: CaptureDeviceDescriptor?) {
            model.applyDiscoveredDevices(video: device.map { [$0] } ?? [], audio: [])
        }
        // A new card starts on the console setup.
        connect(Self.fourKX(link: 10e9))
        #expect(model.selectedFormat?.signature == "1920x1080@59.94:420v")
        model.draft.formatID = Self.format(2, 2560, 1440, 119.88).id
        #expect(model.selectedFormat?.signature == "2560x1440@119.88:420v")
        // At 5 Gbps the list is shorter: position 2 at the same rate is now 1080p.
        connect(
            Self.card(
                "Elgato 4K X", link: 5e9, [Self.format(1, 1920, 1080, 59.94), Self.format(2, 1920, 1080, 119.88)]))
        #expect(model.selectedFormat?.signature == "1920x1080@59.94:420v")
        model.draft.audioEnabled = true
        // Back at 10 Gbps, on another port, in another order.
        connect(nil)
        connect(
            Self.card(
                "Elgato 4K X", id: "0x12000000fd9009b", link: 10e9,
                [Self.format(0, 1920, 1080, 59.94), Self.format(7, 2560, 1440, 119.88)]))
        #expect(model.selectedFormat?.signature == "2560x1440@119.88:420v")
    }
}
