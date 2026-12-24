import CoreImage
import CoreMedia
import CoreVideo
import Foundation
import Metal
import Testing

@testable import Rum

struct PictureLookTests {
    /// Draws a left-to-right step (or a flat color) through the app's preview shader and returns BGRA pixels.
    private func draw(
        _ adjustments: ColorAdjustments, left: UInt32, right: UInt32, spatial: Bool = false
    ) throws -> [UInt32]? {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        let queue = try #require(device.makeCommandQueue())
        let renderer = PreviewImageRenderer(device: device, context: CIContext(mtlCommandQueue: queue))
        renderer.colorAdjustments = adjustments
        let size = VideoSize(width: 256, height: 144)
        let output = spatial ? VideoSize(width: 512, height: 288) : size
        let pixels = try PixelBufferPool(size: size, format: kCVPixelFormatType_32BGRA).makeMutable()
        pixels.withUnsafeBuffer { raw in
            CVPixelBufferLockBaseAddress(raw, [])
            defer { CVPixelBufferUnlockBaseAddress(raw, []) }
            for y in 0..<size.height {
                let row = (CVPixelBufferGetBaseAddress(raw)! + y * CVPixelBufferGetBytesPerRow(raw))
                    .assumingMemoryBound(to: UInt32.self)
                for x in 0..<size.width { row[x] = x < size.width / 2 ? left : right }
            }
            PixelConverter.attach709(to: raw)
        }
        let video = VideoFrame(
            pixelBuffer: CVReadOnlyPixelBuffer(pixels), presentationTime: .zero,
            duration: CMTime(value: 1, timescale: 60), sequence: 1, arrivalTime: 0)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: output.width, height: output.height, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = [.renderTarget, .shaderRead]
        let target = try #require(device.makeTexture(descriptor: descriptor))
        let command = try #require(queue.makeCommandBuffer())
        _ = try renderer.encode(
            PresentationFrame(
                generation: UUID(), video: video, original: video, generated: false, outputSize: output,
                spatial: spatial, presentationDelay: 0),
            compare: false, to: target, command: command)
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed)
        var row = [UInt32](repeating: 0, count: output.width)
        target.getBytes(
            &row, bytesPerRow: output.width * 4, from: MTLRegionMake2D(0, output.height / 2, output.width, 1),
            mipmapLevel: 0)
        return row
    }
    private func channel(_ pixel: UInt32, _ shift: UInt32) -> Int { Int(pixel >> shift & 255) }

    @Test(arguments: PictureLook.allCases) func looksKeepBlackWhiteAndNeutralGray(look: PictureLook) throws {
        let settings = ColorAdjustments(look: look)
        guard let ends = try draw(settings, left: 0xff00_0000, right: 0xffff_ffff) else { return }
        #expect(channel(ends[20], 8) <= 1 && channel(ends[236], 8) >= 254)
        let gray = try #require(try draw(settings, left: 0xff40_4040, right: 0xffc0_c0c0))
        for x in [20, 236] {
            #expect(abs(channel(gray[x], 0) - channel(gray[x], 16)) <= 2)
        }
        let plain = try #require(try draw(.neutral, left: 0xff40_4040, right: 0xffc0_c0c0))
        if look == .off {
            #expect(gray == plain)
        } else {
            // An S curve: shadows go down and highlights go up.
            #expect(channel(gray[20], 8) < channel(plain[20], 8))
            #expect(channel(gray[236], 8) > channel(plain[236], 8))
        }
    }

    @Test func sharpeningRaisesDetailWithoutHalos() throws {
        guard let soft = try draw(.neutral, left: 0xff60_6060, right: 0xff90_9090) else { return }
        let sharp = try #require(
            try draw(ColorAdjustments(sharpness: 1), left: 0xff60_6060, right: 0xff90_9090))
        // A clean step is already as sharp as it can be. Halos would leave the range of its two sides.
        let low = channel(soft[20], 8)
        let high = channel(soft[236], 8)
        #expect(sharp.allSatisfy { (low - 1...high + 1).contains(channel($0, 8)) })
        #expect(channel(sharp[20], 8) == low && channel(sharp[236], 8) == high)
    }

    @Test func metalFXAppliesPictureAdjustmentsOnce() throws {
        let settings = ColorAdjustments(brightness: 0.1, look: .cinema)
        guard let direct = try draw(settings, left: 0xff60_6060, right: 0xff60_6060) else { return }
        let scaled = try #require(try draw(settings, left: 0xff60_6060, right: 0xff60_6060, spatial: true))
        #expect(abs(channel(direct[128], 8) - channel(scaled[256], 8)) <= 3)
    }

    @Test func colorsSavedBeforeLooksKeepTheirValues() throws {
        let old = #"{"brightness":0.2,"contrast":1.1,"saturation":0.9,"hue":0.1}"#
        let saved = try JSONDecoder().decode(ColorAdjustments.self, from: Data(old.utf8))
        #expect(saved == ColorAdjustments(brightness: 0.2, contrast: 1.1, saturation: 0.9, hue: 0.1))
    }
}
