import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import Testing

@testable import Rum

struct VideoFileTests {
    /// Writes a tiny movie whose luma rises by a fixed step in every frame.
    private func movie(frames: Int) async throws -> URL {
        let url = FileManager.default.temporaryDirectory.appending(path: "rum-\(UUID().uuidString).mov")
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(
            mediaType: .video,
            outputSettings: [
                AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 320, AVVideoHeightKey: 180,
            ])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
        writer.add(input)
        try #require(writer.startWriting())
        writer.startSession(atSourceTime: .zero)
        for i in 0..<frames {
            var made: CVPixelBuffer?
            CVPixelBufferCreate(nil, 320, 180, kCVPixelFormatType_32BGRA, nil, &made)
            let pixels = try #require(made)
            CVPixelBufferLockBaseAddress(pixels, [])
            memset(
                CVPixelBufferGetBaseAddress(pixels)!, Int32(40 + i * 8), CVPixelBufferGetBytesPerRow(pixels) * 180)
            CVPixelBufferUnlockBaseAddress(pixels, [])
            while !input.isReadyForMoreMediaData { try await Task.sleep(for: .milliseconds(2)) }
            #expect(adaptor.append(pixels, withPresentationTime: CMTime(value: Int64(i), timescale: 60)))
        }
        input.markAsFinished()
        await writer.finishWriting()
        try #require(writer.status == .completed)
        return url
    }

    @Test func fileArrivesInRealTimeAndLoops() async throws {
        let url = try await movie(frames: 12)
        defer { try? FileManager.default.removeItem(at: url) }
        let source = VideoFileSource(url: url)
        // The intake pool is bounded, so keep times and not pictures.
        var frames = [(pts: Double, arrival: Double, size: VideoSize)]()
        for try await frame in try await source.start() {
            frames.append((frame.presentationTime.seconds, frame.arrivalTime, frame.size))
            if frames.count == 30 { break }
        }
        await source.stop()
        #expect(frames.count == 30 && frames[0].size == VideoSize(width: 320, height: 180))
        #expect(zip(frames, frames.dropFirst()).allSatisfy { $0.pts < $1.pts })
        // Times go on across the loop, and arrive no faster than a 60 Hz card would send them.
        let video = frames[29].pts - frames[0].pts
        let wall = frames[29].arrival - frames[0].arrival
        #expect(video > 0.45 && wall > video - 0.05)
    }

    @Test func compressedRepeatsCountAsRepeatsAndSlowMotionDoesNot() {
        // Changes measured in a 30 fps game recording saved as 60 fps H.264.
        #expect(VideoFileSource.isRepeat(change: 0.07, before: 10.9, after: 10.9))
        #expect(VideoFileSource.isRepeat(change: 0.19, before: 14.4, after: 0.08))
        #expect(!VideoFileSource.isRepeat(change: 10.9, before: 0.07, after: 0.06))
        // A big change is motion, even beside a bigger one.
        #expect(!VideoFileSource.isRepeat(change: 20, before: 53, after: 11))
        // A real 60 fps pan changes about as much in every frame.
        #expect(!VideoFileSource.isRepeat(change: 0.5, before: 0.6, after: 0.55))
        #expect(!VideoFileSource.isRepeat(change: 4, before: 5, after: 6))
    }

    @Test func brokenFileReportsAnError() async throws {
        let url = FileManager.default.temporaryDirectory.appending(path: "rum-\(UUID().uuidString).mov")
        try Data("not a movie".utf8).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let source = VideoFileSource(url: url)
        await #expect(throws: (any Error).self) {
            for try await _ in try await source.start() {}
        }
    }

    @Test func choosingAnotherFileNeedsARestartButSettingsDoNot() {
        var a = SessionDraft()
        a.source = .testPattern
        a.videoFile = URL(filePath: "/tmp/a.mov")
        var b = a
        b.interpolation = .triple
        #expect(a.canHotReconfigure(to: b))
        b.videoFile = URL(filePath: "/tmp/b.mov")
        #expect(!a.canHotReconfigure(to: b) && a.hasRelevantChanges(comparedTo: b))
    }
}
