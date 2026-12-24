import Foundation
import Testing
import simd

@testable import Rum

struct NeuralTransferTests {
    private static let width = 160
    private static let height = 96

    /// A colorful picture and the same picture graded by a known transform, with the model's kind of pixel noise.
    private static func pair(shift: Double = 0, noise: Int = 0, seed: UInt64 = 1, gain: Double = 1.2) -> (Data, Data) {
        var random = seed
        func jitter() -> Int {
            guard noise > 0 else { return 0 }
            random = random &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int(random >> 33) % (2 * noise + 1) - noise
        }
        var source = Data(capacity: width * height * 4)
        var enhanced = Data(capacity: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let u = Double(x) + shift
                let color = [
                    120 + 50 * sin(u / 9), 120 + 50 * sin(Double(y) / 7), 120 + 50 * sin((u + Double(y)) / 11),
                ]
                for c in color {
                    source.append(UInt8(c))
                    enhanced.append(UInt8(min(255, max(0, Int((c - 120) * gain + 126) + jitter()))))
                }
                source.append(255)
                enhanced.append(255)
            }
        }
        return (source, enhanced)
    }
    private static func make(_ pair: (Data, Data), previous: NeuralTransfer? = nil) throws -> NeuralTransfer {
        try #require(
            NeuralTransfer(source: pair.0, enhanced: pair.1, width: width, height: height, previous: previous))
    }
    private static func change(_ transfer: NeuralTransfer, _ color: SIMD3<Float>, cell: Int) -> SIMD3<Float> {
        let v = SIMD4(color, 1)
        let c = transfer.coefficients
        return SIMD3(simd_dot(c[cell * 3], v), simd_dot(c[cell * 3 + 1], v), simd_dot(c[cell * 3 + 2], v))
    }
    private static func distance(_ a: NeuralTransfer, _ b: NeuralTransfer) -> Float {
        let color = SIMD3<Float>(0.5, 0.45, 0.55)
        let cells = a.columns * a.rows
        return (0..<cells).map { simd_length(change(a, color, cell: $0) - change(b, color, cell: $0)) }.reduce(0, +)
            / Float(cells) * 255
    }

    @Test func recoversTheModelsGrading() throws {
        let map = try Self.make(Self.pair())
        #expect(map.columns == 40 && map.rows == 24)
        // Contrast 1.2 around 120 and six steps brighter: 150 becomes 162.
        let change = Self.change(map, SIMD3(repeating: 150.0 / 255), cell: 12 * 40 + 20) * 255
        // The filter trades some contrast for steadiness, evenly in all channels.
        print("NeuralTransfer change=\(change)")
        #expect(change.min() > 8.5 && change.max() < 12.5 && change.max() - change.min() < 1.5)
    }

    @Test func modelNoiseDoesNotReachThePicture() throws {
        let clean = try Self.make(Self.pair())
        // Twelve steps of random color noise in every pixel.
        #expect(try Self.distance(Self.make(Self.pair(noise: 12)), clean) < 1)
    }

    @Test func stillPictureStaysSteadyWhileTheModelTrembles() throws {
        var steady = try Self.make(Self.pair(noise: 12, seed: 1))
        var smoothed: Float = 0
        var raw: Float = 0
        var last = steady
        for seed in 2..<12 as Range<UInt64> {
            let pair = Self.pair(noise: 12, seed: seed)
            let next = try Self.make(pair, previous: steady)
            let alone = try Self.make(pair)
            smoothed += Self.distance(next, steady)
            raw += Self.distance(alone, last)
            steady = next
            last = alone
        }
        #expect(smoothed < raw * 0.4)
    }

    @Test func newSceneDropsTheOldGrading() throws {
        let old = try Self.make(Self.pair(gain: 0.6))
        let dark = (
            Data(repeating: 20, count: Self.width * Self.height * 4),
            Data(repeating: 24, count: Self.width * Self.height * 4)
        )
        #expect(try Self.distance(Self.make(dark, previous: old), Self.make(dark)) < 0.5)
    }

    @Test func wrongSizesAreRefused() {
        #expect(NeuralTransfer(source: Data(), enhanced: Data(), width: 640, height: 360, previous: nil) == nil)
    }
}
