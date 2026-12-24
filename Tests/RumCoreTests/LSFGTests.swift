import CoreMedia
import CoreVideo
import Foundation
import Metal
import QuartzCore
import Testing

@testable import Rum

/// The pack is local to each user. Set RUM_LSFG_PACK to a folder made by scripts/make-lsfg4.sh for the GPU tests.
private let localPack = ProcessInfo.processInfo.environment["RUM_LSFG_PACK"].map { URL(filePath: $0) }

@Suite(.serialized) struct LSFGTests {
    private static let graphs = URL(filePath: #filePath).deletingLastPathComponent()
        .appending(path: "../../Tools/LSFG4/graphs").standardized

    @Test func oldPreferencesKeepTheirBridgeSettings() throws {
        let old = #"{"enabled":true,"mode":2,"protectHUD":false,"fastFallback":true}"#
        let saved = try JSONDecoder().decode(BridgeSettings.self, from: Data(old.utf8))
        #expect(saved.engine == .bridgeplay && saved.mode == .quality && !saved.protectHUD)
        var next = saved
        next.engine = .lsfg
        next.lsfgQuality = .performance
        #expect(try JSONDecoder().decode(BridgeSettings.self, from: JSONEncoder().encode(next)) == next)
        next.engine = .rum
        #expect(!next.enabled && !next.lsfg)
    }

    @Test(arguments: LSFGQuality.allCases) func graphParses(quality: LSFGQuality) throws {
        let url = Self.graphs.appending(path: "graph-\(quality.flowHeight).txt")
        let graph = try LSFGGraph(text: String(contentsOf: url, encoding: .utf8))
        #expect(
            graph.shaders.count == (quality == .performance ? 31 : 32) && graph.real.count == 2
                && graph.added.count == 2)
        #expect(graph.flow == VideoSize(width: quality.flowHeight * 16 / 9, height: quality.flowHeight))
        #expect(throws: (any Error).self) { try LSFGGraph(text: "image A rgba8 1 1 work\n") }
    }

    @Test func onlyWidescreenSizesAreAccepted() {
        for (w, h) in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)] {
            #expect(LSFGInterpolator.supports(VideoSize(width: w, height: h)))
        }
        #expect(!LSFGInterpolator.supports(VideoSize(width: 720, height: 576)))
        #expect(!LSFGInterpolator.supports(VideoSize(width: 1920, height: 1200)))
    }

    /// Smooth texture moving at constant speed: the true in-between picture is known exactly.
    static func frame(_ position: Double, sequence: Int64, pool: PixelBufferPool) throws -> VideoFrame {
        let pixels = try pool.makeMutable()
        let size = pool.size
        let scale = Double(size.height) / 720
        pixels.withUnsafeBuffer { raw in
            CVPixelBufferLockBaseAddress(raw, [])
            defer { CVPixelBufferUnlockBaseAddress(raw, []) }
            let stride = CVPixelBufferGetBytesPerRow(raw)
            let base = CVPixelBufferGetBaseAddress(raw)!
            nonisolated(unsafe) let start = base
            DispatchQueue.concurrentPerform(iterations: size.height) { y in
                let row = (start + y * stride).assumingMemoryBound(to: UInt32.self)
                let v = Double(y) / scale
                for x in 0..<size.width {
                    let u = Double(x) / scale - 14 * position
                    let a = sin(u / 9 + sin(v / 31) * 2) * cos(v / 13 + u / 57)
                    let b = sin(u / 41 - v / 23) + sin(v / 7 + u / 19) * 0.5
                    let g = UInt32(128 + 60 * a + 35 * b)
                    let r = UInt32(128 + 70 * b * 0.8 + 30 * a)
                    row[x] = 0xff00_0000 | r << 16 | g << 8 | (255 - g)
                }
            }
        }
        return VideoFrame(
            pixelBuffer: CVReadOnlyPixelBuffer(pixels), presentationTime: CMTime(value: sequence, timescale: 60),
            duration: CMTime(value: 1, timescale: 60), sequence: sequence, arrivalTime: 1)
    }

    static func psnr(_ a: CVReadOnlyPixelBuffer, _ b: CVReadOnlyPixelBuffer) -> Double {
        a.withUnsafeBuffer { a in
            b.withUnsafeBuffer { b in
                CVPixelBufferLockBaseAddress(a, .readOnly)
                CVPixelBufferLockBaseAddress(b, .readOnly)
                defer {
                    CVPixelBufferUnlockBaseAddress(a, .readOnly)
                    CVPixelBufferUnlockBaseAddress(b, .readOnly)
                }
                let w = CVPixelBufferGetWidth(a)
                let h = CVPixelBufferGetHeight(a)
                var sum = 0.0
                var count = 0
                for y in Swift.stride(from: h / 8, to: h * 7 / 8, by: 3) {
                    let p = (CVPixelBufferGetBaseAddress(a)! + y * CVPixelBufferGetBytesPerRow(a))
                        .assumingMemoryBound(to: UInt8.self)
                    let q = (CVPixelBufferGetBaseAddress(b)! + y * CVPixelBufferGetBytesPerRow(b))
                        .assumingMemoryBound(to: UInt8.self)
                    for x in Swift.stride(from: w / 8 * 4, to: w * 7 / 8 * 4, by: 5) where x % 4 != 3 {
                        let d = Double(p[x]) - Double(q[x])
                        sum += d * d
                        count += 1
                    }
                }
                return 10 * log10(255 * 255 / max(sum / Double(count), 1e-6))
            }
        }
    }

    @Test(.enabled(if: localPack != nil), arguments: [720, 1080, 1440, 2160], LSFGQuality.allCases)
    func placesMotionBetweenRealFrames(height: Int, quality: LSFGQuality) throws {
        let size = VideoSize(width: height * 16 / 9, height: height)
        let pool = try PixelBufferPool(size: size, format: kCVPixelFormatType_32BGRA)
        let start = ContinuousClock.now
        let engine = try LSFGInterpolator(size: size, quality: quality, pack: #require(localPack))
        let setup = ContinuousClock.now - start
        var frames = [VideoFrame]()
        for i in 0..<4 { frames.append(try Self.frame(Double(i), sequence: Int64(i), pool: pool)) }
        var made = [CVReadOnlyPixelBuffer]()
        for i in 1..<4 {
            made = try engine.interpolate(previous: frames[i - 1], current: frames[i], phases: [1.0 / 3, 0.5])
        }
        try #require(made.count == 2)
        let middle = try Self.frame(2.5, sequence: 0, pool: pool).pixelBuffer
        let third = try Self.frame(2 + 1.0 / 3, sequence: 0, pool: pool).pixelBuffer
        let half = Self.psnr(made[1], middle)
        let early = Self.psnr(made[0], third)
        let repeated = Self.psnr(frames[2].pixelBuffer, middle)
        print("LSFG \(height)p \(quality) setup=\(setup) psnr half=\(half) third=\(early) repeat=\(repeated)")
        #expect(half > repeated + 6 && early > repeated + 6)
    }

    /// Real 60 Hz pacing: the GPU clocks down between frames, unlike in a tight loop.
    @Test(.enabled(if: localPack != nil && ProcessInfo.processInfo.environment["RUM_LSFG_BENCH"] == "1"))
    func pacedCost() throws {
        for (height, quality) in [
            (1080, LSFGQuality.performance), (1080, .balanced), (2160, .performance), (2160, .balanced),
        ] {
            let size = VideoSize(width: height * 16 / 9, height: height)
            let pool = try PixelBufferPool(size: size, format: kCVPixelFormatType_32BGRA)
            let pictures = try (0..<4).map { try Self.frame(Double($0), sequence: Int64($0), pool: pool) }
            func at(_ n: Int) -> VideoFrame {
                VideoFrame(
                    pixelBuffer: pictures[n % 4].pixelBuffer, presentationTime: CMTime(value: Int64(n), timescale: 60),
                    duration: CMTime(value: 1, timescale: 60), sequence: Int64(n), arrivalTime: 1)
            }
            func run(_ name: String, paced: Bool, _ body: (VideoFrame, VideoFrame) throws -> (Double, Double)) rethrows
            {
                var samples = [(wall: Double, gpu: Double, encode: Double)]()
                let start = CACurrentMediaTime()
                for n in 1...180 {
                    if paced { Thread.sleep(forTimeInterval: max(0, start + Double(n) / 60 - CACurrentMediaTime())) }
                    let begin = CACurrentMediaTime()
                    let (gpu, encode) = try body(at(n - 1), at(n))
                    samples.append(((CACurrentMediaTime() - begin) * 1000, gpu * 1000, encode * 1000))
                }
                let kept = samples.dropFirst(30)
                let w = kept.map(\.wall).sorted()
                print(
                    String(
                        format: "BENCH %dp %@ paced=%d wall p50=%.2f p95=%.2f p99=%.2f gpu=%.2f encode=%.2f ms", height,
                        name, paced ? 1 : 0, w[w.count / 2], w[w.count * 95 / 100], w[w.count * 99 / 100],
                        kept.map(\.gpu).sorted()[kept.count / 2], kept.map(\.encode).sorted()[kept.count / 2]))
            }
            let engine = try LSFGInterpolator(size: size, quality: quality, pack: #require(localPack))
            for paced in [true, false] {
                try run("LSFG " + quality.rawValue, paced: paced) {
                    _ = try engine.interpolate(previous: $0, current: $1, phases: [0.5])
                    return (engine.lastGPUTime, engine.lastEncodeTime)
                }
            }
            if quality == .balanced {
                let bridge = try #require(
                    BridgeInterpolator(size: size, settings: BridgeSettings(enabled: true), multiplier: 2))
                try run("Bridgeplay", paced: true) {
                    _ = try bridge.interpolate(previous: $0, current: $1, phases: [0.5])
                    return (0, 0)
                }
            }
        }
    }
}
