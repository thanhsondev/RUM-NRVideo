import CoreVideo
import Foundation
import Metal
import QuartzCore
import Synchronization

/// Runs the LSFG 4 pass graph from a local pack that `scripts/make-lsfg4.sh` builds from the user's own
/// Lossless.dll. Rum ships no Lossless Scaling code: without the pack this engine does not exist.
///
/// The graph's layout depends only on the size of its flow image, so one graph serves every 16:9 capture size.
final class LSFGInterpolator {
    static var pack: URL { URL.applicationSupportDirectory.appending(path: "Rum/LSFG4.rumlsfg") }
    static var available: Bool {
        FileManager.default.fileExists(atPath: pack.appending(path: "shaders.metal").path)
    }
    static func supports(_ size: VideoSize) -> Bool {
        size.width >= 640 && size.height >= 360 && size.width * 9 == size.height * 16
    }

    struct Failure: Error { let reason: String }

    private enum Image {
        case newer, older, added, scratch
        case work(any MTLTexture)
    }
    private struct Pass {
        let pipeline: any MTLComputePipelineState
        let groups: MTLSize
        let groupSize: MTLSize
        let barrier: Bool
        let images: [(index: Int, image: Image)]
        let samplers: [(index: Int, zeroEdge: Bool)]
    }
    /// uint2 I, uint A, uint H, float R (frame pixels per flow pixel), float T (phase), uint2 padding.
    private struct Block {
        var offset = SIMD2<UInt32>(0, 0)
        var a: UInt32 = 0
        var h: UInt32 = 0
        var ratio: Float
        var phase: Float = 0
        var padding = SIMD2<UInt32>(0, 0)
    }

    let size: VideoSize
    private(set) var lastGPUTime = 0.0
    private(set) var lastEncodeTime = 0.0
    private let queue: any MTLCommandQueue
    private let cache: CVMetalTextureCache
    private let pool: PixelBufferPool
    private let converter = PixelConverter()
    private let clampSampler: any MTLSamplerState
    private let zeroSampler: any MTLSamplerState
    private let scratch: any MTLTexture
    private let clear: any MTLComputePipelineState
    private let work: [any MTLTexture]
    private let real: [[Pass]]
    private let added: [[Pass]]
    private let ratio: Float
    private var state = 0
    private var last: VideoFrame?

    init(size: VideoSize, quality: LSFGQuality, pack: URL = LSFGInterpolator.pack) throws {
        guard Self.supports(size) else { throw Failure(reason: "size") }
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw Failure(reason: "device")
        }
        var cache: CVMetalTextureCache?
        guard CVMetalTextureCacheCreate(nil, nil, device, nil, &cache) == kCVReturnSuccess, let cache else {
            throw Failure(reason: "cache")
        }
        let graph = try LSFGGraph(
            text: String(contentsOf: pack.appending(path: "graph-\(quality.flowHeight).txt"), encoding: .utf8))
        let library = try LSFGPipelines.shared.load(
            device: device, source: pack.appending(path: "shaders.metal"), names: Set(graph.shaders))

        func sampler(_ mode: MTLSamplerAddressMode) throws -> any MTLSamplerState {
            let d = MTLSamplerDescriptor()
            d.minFilter = .linear
            d.magFilter = .linear
            d.sAddressMode = mode
            d.tAddressMode = mode
            guard let s = device.makeSamplerState(descriptor: d) else { throw Failure(reason: "sampler") }
            return s
        }
        func texture(_ format: MTLPixelFormat, _ width: Int, _ height: Int) throws -> any MTLTexture {
            let d = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: format, width: width, height: height, mipmapped: false)
            d.storageMode = .private
            d.usage = [.shaderRead, .shaderWrite]
            // Barriers inside the one concurrent encoder order every pass.
            d.hazardTrackingMode = .untracked
            guard let t = device.makeTexture(descriptor: d) else { throw Failure(reason: "memory") }
            return t
        }
        clampSampler = try sampler(.clampToEdge)
        zeroSampler = try sampler(.clampToZero)
        // Nothing reads the scratch frame. Shaders bounds-check each store, so one pixel drops the copy.
        scratch = try texture(.rgba8Unorm, 1, 1)

        var work = [any MTLTexture]()
        let images = try graph.images.map { image -> Image in
            switch image.role {
            case .newer: return .newer
            case .older: return .older
            case .added: return .added
            case .scratch: return .scratch
            case .work:
                let t = try texture(image.format, image.width, image.height)
                work.append(t)
                return .work(t)
            }
        }
        func passes(_ list: [LSFGGraph.Pass]) throws -> [Pass] {
            var read = Set<Int>()
            var written = Set<Int>()
            return try list.enumerated().map { position, pass in
                guard let shader = library.shaders[pass.shader] else { throw Failure(reason: pass.shader) }
                let writes = Set(pass.writes.map(\.image))
                let reads = Set(pass.reads.map(\.image))
                let barrier =
                    position == 0 || !written.isDisjoint(with: reads) || !written.isDisjoint(with: writes)
                    || !read.isDisjoint(with: writes)
                if barrier {
                    read.removeAll()
                    written.removeAll()
                }
                read.formUnion(reads)
                written.formUnion(writes)
                return Pass(
                    pipeline: shader,
                    groups: try graph.groups(pass, frame: size),
                    groupSize: try graph.groupSize(pass.shader), barrier: barrier,
                    images: (pass.reads.map { ($0.binding, images[$0.image]) }
                        + pass.writes.map { ($0.binding, images[$0.image]) }),
                    samplers: pass.reads.map { ($0.binding, $0.zeroEdge) })
            }
        }
        real = try graph.real.map(passes)
        added = try graph.added.map(passes)
        self.work = work
        clear = library.clear
        ratio = Float(size.width) / Float(graph.flow.width)
        pool = try PixelBufferPool(size: size, format: kCVPixelFormatType_32BGRA)
        self.size = size
        self.queue = queue
        self.cache = cache
    }

    func reset() { last = nil }

    // A Metal view retained until the command finishes on this same actor.
    private struct TextureView: @unchecked Sendable {
        let reference: CVMetalTexture
        let texture: any MTLTexture
    }
    private func view(_ raw: CVPixelBuffer, usage: MTLTextureUsage) throws -> TextureView {
        var result: CVMetalTexture?
        let attributes = [kCVMetalTextureUsage: usage.rawValue] as CFDictionary
        guard
            CVMetalTextureCacheCreateTextureFromImage(
                nil, cache, raw, attributes, .bgra8Unorm, size.width, size.height, 0, &result) == kCVReturnSuccess,
            let result, let texture = CVMetalTextureGetTexture(result)
        else { throw Failure(reason: "buffer") }
        return TextureView(reference: result, texture: texture)
    }

    private func bgra(_ frame: VideoFrame) throws -> VideoFrame {
        if frame.pixelBuffer.withUnsafeBuffer({
            CVPixelBufferGetPixelFormatType($0) == kCVPixelFormatType_32BGRA && CVPixelBufferGetIOSurface($0) != nil
        }) {
            return frame
        }
        return try converter.convert(frame, pool: pool)
    }

    private func encode(
        _ passes: [Pass], into encoder: any MTLComputeCommandEncoder, newer: any MTLTexture,
        older: any MTLTexture, output: (any MTLTexture)?, phase: Float
    ) {
        var block = Block(ratio: ratio, phase: phase)
        encoder.setBytes(&block, length: MemoryLayout<Block>.stride, index: 0)
        var edges = [Bool?](repeating: nil, count: 16)
        for pass in passes {
            if pass.barrier { encoder.memoryBarrier(scope: .textures) }
            encoder.setComputePipelineState(pass.pipeline)
            for (index, image) in pass.images {
                switch image {
                case .newer: encoder.setTexture(newer, index: index)
                case .older: encoder.setTexture(older, index: index)
                case .added: encoder.setTexture(output, index: index)
                case .scratch: encoder.setTexture(scratch, index: index)
                case .work(let texture): encoder.setTexture(texture, index: index)
                }
            }
            for (index, zero) in pass.samplers where edges[index] != zero {
                edges[index] = zero
                encoder.setSamplerState(zero ? zeroSampler : clampSampler, index: index)
            }
            encoder.dispatchThreadgroups(pass.groups, threadsPerThreadgroup: pass.groupSize)
        }
    }

    /// Every real frame advances the graph's own history once. A gap in the sequence starts it again.
    func interpolate(previous: VideoFrame, current: VideoFrame, phases: [Float]) throws -> [CVReadOnlyPixelBuffer] {
        guard previous.size == size, current.size == size, !phases.isEmpty,
            phases.allSatisfy({ $0 > 0 && $0 < 1 }), let command = queue.makeCommandBufferWithUnretainedReferences(),
            let encoder = command.makeComputeCommandEncoder(dispatchType: .concurrent)
        else {
            reset()
            return []
        }
        let began = CACurrentMediaTime()
        var open = true
        defer { if open { encoder.endEncoding() } }
        let continues = last.map {
            $0.sequence == previous.sequence && $0.presentationTime == previous.presentationTime
        }
        let a = continues == true ? last! : try bgra(previous)
        let b = try bgra(current)
        last = nil
        let older = try a.pixelBuffer.withUnsafeBuffer { try view($0, usage: .shaderRead) }
        let newer = try b.pixelBuffer.withUnsafeBuffer { try view($0, usage: .shaderRead) }
        if continues != true {
            state = 0
            encoder.setComputePipelineState(clear)
            for texture in work {
                encoder.setTexture(texture, index: 0)
                encoder.dispatchThreads(
                    MTLSize(width: texture.width, height: texture.height, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            }
            advance(encoder, newer: older.texture, older: older.texture)
        }
        advance(encoder, newer: newer.texture, older: older.texture)
        var views = [older, newer]
        var outputs = [CVReadOnlyPixelBuffer]()
        for phase in phases {
            let output = try pool.makeMutable()
            let target = try output.withUnsafeBuffer { raw in
                CVBufferRemoveAllAttachments(raw)
                PixelConverter.attach709(to: raw)
                return try view(raw, usage: .shaderWrite)
            }
            views.append(target)
            encode(
                added[state], into: encoder, newer: newer.texture, older: older.texture, output: target.texture,
                phase: phase)
            outputs.append(CVReadOnlyPixelBuffer(output))
        }
        encoder.endEncoding()
        open = false
        lastEncodeTime = CACurrentMediaTime() - began
        withExtendedLifetime((a, b, views, outputs)) {
            command.commit()
            command.waitUntilCompleted()
        }
        guard command.status == .completed else { throw Failure(reason: "gpu") }
        lastGPUTime = command.gpuEndTime - command.gpuStartTime
        last = b
        return outputs
    }

    private func advance(_ encoder: any MTLComputeCommandEncoder, newer: any MTLTexture, older: any MTLTexture) {
        state = (state + real.count - 1) % real.count
        encode(real[state], into: encoder, newer: newer, older: older, output: nil, phase: 0)
    }
}

/// The pass graph as FGNG describes it (GPL-3.0-or-later, github.com/Swordpdf/ps5-fgng), one statement per line.
struct LSFGGraph {
    enum Role: String { case work, newer, added, older, scratch }
    struct Image {
        let role: Role
        let format: MTLPixelFormat
        let width: Int
        let height: Int
    }
    struct Pass {
        let shader: String
        var groups: (Int, Int)
        var reads = [(binding: Int, image: Int, zeroEdge: Bool)]()
        var writes = [(binding: Int, image: Int)]()
    }
    struct Malformed: Error { let line: String }

    private(set) var images = [Image]()
    private(set) var shaders = [String]()
    private(set) var real = [[Pass]]()
    private(set) var added = [[Pass]]()
    private(set) var flow = VideoSize(width: 0, height: 0)
    private var groupSizes = [String: MTLSize]()

    init(text: String) throws {
        let formats: [Substring: MTLPixelFormat] = [
            "rgba8": .rgba8Unorm, "r8": .r8Unorm, "rg16f": .rg16Float, "r16f": .r16Float, "rgba16f": .rgba16Float,
        ]
        var names = [Substring: Int]()
        var isReal = true
        var lists = (real: [Int: [Pass]](), added: [Int: [Pass]]())
        var state = 0
        var passes = [Pass]()
        var ended = false
        func store() {
            guard !passes.isEmpty else { return }
            if isReal { lists.real[state] = passes } else { lists.added[state] = passes }
            passes = []
        }
        for raw in text.split(separator: "\n") {
            let w = raw.prefix { $0 != "#" }.split(separator: " ")
            guard let key = w.first else { continue }
            func number(_ i: Int) throws -> Int {
                guard i < w.count, let n = Int(w[i]), (0...16384).contains(n) else {
                    throw Malformed(line: String(raw))
                }
                return n
            }
            func image(_ i: Int) throws -> Int {
                guard i < w.count, let n = names[w[i]] else { throw Malformed(line: String(raw)) }
                return n
            }
            switch key {
            case "image":
                guard w.count == 6, let format = formats[w[2]], let role = Role(rawValue: String(w[5])),
                    try number(3) > 0, try number(4) > 0
                else { throw Malformed(line: String(raw)) }
                names[w[1]] = images.count
                images.append(Image(role: role, format: format, width: try number(3), height: try number(4)))
                if w[1] == "PYR[0]" { flow = VideoSize(width: try number(3), height: try number(4)) }
            case "shader":
                guard w.count == 6 else { throw Malformed(line: String(raw)) }
                shaders.append(String(w[1]))
                groupSizes[String(w[1])] = MTLSize(width: try number(3), height: try number(4), depth: try number(5))
            case "list":
                store()
                guard w.count == 3 else { throw Malformed(line: String(raw)) }
                isReal = w[1] == "real"
                state = try number(2)
            case "pass":
                guard w.count == 4 else { throw Malformed(line: String(raw)) }
                passes.append(Pass(shader: String(w[1]), groups: (try number(2), try number(3))))
            case "bind":
                guard !passes.isEmpty, w.count >= 3 else { throw Malformed(line: String(raw)) }
                let binding = try number(1)
                guard binding < 31 else { throw Malformed(line: String(raw)) }
                switch w[2] {
                case "block": break  // every pass sees the block at buffer 0
                case "read":
                    guard w.count == 6, w[5] == "linear", binding < 16 else { throw Malformed(line: String(raw)) }
                    passes[passes.count - 1].reads.append((binding, try image(3), w[4] == "zero"))
                case "write": passes[passes.count - 1].writes.append((binding, try image(3)))
                default: throw Malformed(line: String(raw))
                }
            case "end":
                store()
                ended = true
            default: continue
            }
        }
        real = lists.real.sorted { $0.key < $1.key }.map(\.value)
        added = lists.added.sorted { $0.key < $1.key }.map(\.value)
        guard ended, !real.isEmpty, real.count == added.count, flow.width > 0 else { throw Malformed(line: "end") }
    }

    func groupSize(_ shader: String) throws -> MTLSize {
        guard let size = groupSizes[shader] else { throw Malformed(line: shader) }
        return size
    }

    /// Work passes keep the graph's dispatch. Three passes were sized from the frame the text was written for.
    func groups(_ pass: Pass, frame: VideoSize) throws -> MTLSize {
        func cover(_ w: Int, _ h: Int, _ step: Int) -> MTLSize {
            MTLSize(width: (w + step - 1) / step, height: (h + step - 1) / step, depth: 1)
        }
        switch pass.shader {
        case "s401": return cover(flow.width, flow.height, 64)  // 32 threads, each writes 2 x 2 flow pixels
        case "s403":
            guard let image = pass.writes.first.map({ images[$0.image] }) else { throw Malformed(line: pass.shader) }
            return cover(image.width, image.height, 16)
        case "s404": return cover(frame.width, frame.height, 16)
        default: return MTLSize(width: pass.groups.0, height: pass.groups.1, depth: 1)
        }
    }
}

/// Compiled once per app run, so changing a setting or the capture format does not compile again.
private final class LSFGPipelines: Sendable {
    struct Loaded: @unchecked Sendable {
        let modified: Date?
        let clear: any MTLComputePipelineState
        let shaders: [String: any MTLComputePipelineState]
    }
    static let shared = LSFGPipelines()
    private let loaded = Mutex<Loaded?>(nil)

    func load(device: any MTLDevice, source: URL, names: Set<String>) throws -> Loaded {
        let modified = try? source.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate
        return try loaded.withLock { cached in
            if let cached, cached.modified == modified, names.isSubset(of: cached.shaders.keys) { return cached }
            let options = MTLCompileOptions()
            options.mathMode = .fast
            let library = try device.makeLibrary(source: String(contentsOf: source, encoding: .utf8), options: options)
            func pipeline(_ name: String) throws -> any MTLComputePipelineState {
                guard let function = library.makeFunction(name: name) else {
                    throw LSFGInterpolator.Failure(reason: name)
                }
                return try device.makeComputePipelineState(function: function)
            }
            var shaders = [String: any MTLComputePipelineState]()
            for name in names { shaders[name] = try pipeline("lsfg_" + name.dropFirst()) }
            let result = Loaded(modified: modified, clear: try pipeline("lsfg_clear"), shaders: shaders)
            cached = result
            return result
        }
    }
}
