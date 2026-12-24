import Metal
import Testing

@testable import Rum

struct PreviewContainerTests {
    private static let sdr = PreviewContainerPolicy.containerState(
        hdr10Input: false, immersive: false, referencePQ: false)
    private static let windowedHDR = PreviewContainerPolicy.containerState(
        hdr10Input: true, immersive: false, referencePQ: false)
    private static let fullscreenHDR = PreviewContainerPolicy.containerState(
        hdr10Input: true, immersive: true, referencePQ: false)

    @Test(arguments: [true, false]) func sdrNeverEntersAnHDRLayer(immersive: Bool) {
        let state = PreviewContainerPolicy.containerState(hdr10Input: false, immersive: immersive, referencePQ: false)
        #expect(!state.pqActive && !state.linearEDR)
        #expect(Self.windowedHDR.linearEDR && Self.fullscreenHDR.pqActive && !Self.fullscreenHDR.linearEDR)
    }

    @Test func leftoverDrawablesKeepTheEncodingOfTheirOwnLayer() {
        // A 10-bit drawable from before SDR became windowed HDR belongs to an sRGB layer. PQ in it shows gray blacks.
        #expect(Self.windowedHDR.encoding(for: .bgr10a2Unorm, replaced: Self.sdr) == (false, false))
        #expect(Self.windowedHDR.encoding(for: .bgr10a2Unorm, replaced: Self.fullscreenHDR) == (true, false))
        #expect(Self.windowedHDR.encoding(for: .rgba16Float, replaced: Self.sdr) == (false, true))
        #expect(Self.fullscreenHDR.encoding(for: .rgba16Float, replaced: Self.windowedHDR) == (false, true))
        #expect(Self.fullscreenHDR.encoding(for: .bgr10a2Unorm, replaced: Self.windowedHDR) == (true, false))
        #expect(Self.sdr.encoding(for: .rgba16Float, replaced: Self.windowedHDR) == (false, true))
        #expect(Self.sdr.encoding(for: .bgr10a2Unorm, replaced: Self.fullscreenHDR) == (false, false))
    }

    @Test func controllerRemembersTheReplacedContainer() {
        let controller = PreviewLayerContainerController()
        var scheduled = [PreviewLayerContainerState]()
        _ = controller.resolveDrawableEncoding(desired: Self.windowedHDR) { scheduled.append($0) }
        #expect(scheduled == [Self.windowedHDR] && !controller.appliedState.linearEDR)
        controller.commitPendingForTesting(Self.windowedHDR)
        #expect(controller.appliedState == Self.windowedHDR && !controller.replacedState.pqActive)
    }
}
