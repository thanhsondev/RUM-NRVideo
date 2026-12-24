import CoreImage
import CoreVideo
import Foundation
import Metal
import Synchronization

/// Low-frequency RGB changes estimated from an MLX input/output pair. No past
/// image pixels are blended into the live video. Layout matches rumNeuralBlend.
struct NeuralLighting: Sendable {
    static let knots = 17
    static let columns = 8
    static let rows = 5
    var values = [SIMD4<Float>](repeating: .zero, count: knots + columns * rows)

    init() {}

    init(source: Data, enhanced: Data, width: Int, height: Int) {
        guard width > 0, height > 0, source.count == width * height * 4,
            source.count == enhanced.count
        else { return }
        var bins = values
        source.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            enhanced.withUnsafeBytes { (processed: UnsafeRawBufferPointer) in
                // Stratified samples over the downscaled image. Bound outliers
                // before averaging so tiny highlights cannot flash a whole tile.
                for y in stride(from: 1, to: height, by: 4) {
                    let row = Self.knots + y * Self.rows / height * Self.columns
                    for x in stride(from: 1 + (y / 4) % 3, to: width, by: 4) {
                        let i = (y * width + x) * 4
                        let r = Int(raw[i + 2])
                        let g = Int(raw[i + 1])
                        let b = Int(raw[i])
                        let luma = (54 * r + 183 * g + 19 * b + 128) >> 8
                        let bin = (luma + 8) >> 4
                        let delta = SIMD4<Float>(
                            Float(Int(processed[i + 2]) - r), Float(Int(processed[i + 1]) - g),
                            Float(Int(processed[i]) - b), 0)
                        var sample = delta.clamped(lowerBound: .init(repeating: -36), upperBound: .init(repeating: 36))
                        sample.w = 1
                        bins[bin] += sample
                        bins[row + x * Self.columns / width] += sample
                    }
                }
            }
        }
        for i in values.indices {
            var sum = bins[i]
            if i < Self.knots {
                sum *= 2
                if i > 0 { sum += bins[i - 1] }
                if i + 1 < Self.knots { sum += bins[i + 1] }
            }
            // Shrink sparsely populated bins toward neutral.
            sum /= 255 * (sum.w + 24)
            sum.w = 0
            values[i] = sum
        }
    }
}

/// Follow presentation time, not inference completion order. Midpoints and
/// originals share one exposure, and a repeated drawable always looks identical.
struct NeuralLightingFilter: Sendable {
    private var current = NeuralLighting()
    private var goal = NeuralLighting()
    private var previousPTS: Double?
    private var lastResultPTS: Double?

    mutating func invalidate() {
        lastResultPTS = nil
        goal = NeuralLighting()
    }

    mutating func advance(at pts: Double, resultPTS: Double?, lighting: NeuralLighting?) -> NeuralLighting? {
        guard pts.isFinite else { return nil }
        if let previousPTS {
            let elapsed = pts - previousPTS
            // A late midpoint or a redraw must not restart the exposure ramp.
            if elapsed <= 0 && elapsed >= -0.100 { return current }
            if elapsed < 0 || elapsed > 0.5 { self = NeuralLightingFilter() }
        }
        let seconds = min(1.0 / 30, pts - (previousPTS ?? (pts - 1.0 / 60)))
        if let resultPTS, let lighting, NeuralPreview.accepts(source: resultPTS, target: pts),
            resultPTS > (lastResultPTS ?? -.infinity)
        {
            goal = lighting
            lastResultPTS = resultPTS
        }
        guard lastResultPTS != nil || previousPTS != nil else { return nil }
        let age = pts - (lastResultPTS ?? -.infinity)
        // Hold only the colour adjustment across short inference gaps. Fade
        // smoothly to neutral on a stall, rather than pulsing on/off at 30 Hz.
        let fading = age > 0.165
        let alpha = Float(1 - exp(-seconds / (fading ? 0.105 : 0.145)))
        let limit = SIMD4<Float>(repeating: Float(seconds * 0.24))
        var peak: Float = 0
        for i in current.values.indices {
            let target: SIMD4<Float> = fading ? .zero : goal.values[i]
            let step = (target - current.values[i]) * alpha
            let value = current.values[i] + step.clamped(lowerBound: -limit, upperBound: limit)
            current.values[i] = value
            peak = max(peak, value.max(), -value.min())
        }
        if fading && peak < 0.0005 {
            self = NeuralLightingFilter()
            return nil
        }
        previousPTS = pts
        return current
    }
}

/// One optional inference at a time. Capture and preview can only offer or
/// borrow a result. They never wait for the helper, MLX, or a GPU fence.
final class NeuralPreview: Sendable {
    private static let width = 640
    private static let height = 360
    private static let bytes = width * height * 4
    static var model: URL {
        URL.applicationSupportDirectory.appending(path: "Rum/NeuralRendering.dlssmodel")
    }
    static var executable: URL? { Bundle.main.url(forAuxiliaryExecutable: "RumNR") }
    static var available: Bool {
        executable != nil
            && ["manifest.json", "weights.safetensors"].allSatisfy {
                FileManager.default.fileExists(atPath: model.appending(path: $0).path)
            }
    }

    enum Profile: UInt8, Sendable {
        case light, detail, cinema
    }

    /// Choose corrections by capture time. Never show a future result on its
    /// own. A generated midpoint can interpolate two known corrections.
    struct Blend: Equatable {
        let fraction: Float
        let strength: Float

        init?(at pts: Double, previous: Double, next: Double?) {
            let elapsed = pts - previous
            guard elapsed >= 0, elapsed < 0.100 else { return nil }
            if let next, next >= pts, next > previous, next - previous < 0.085 {
                fraction = Float(elapsed / (next - previous))
                strength = 1
            } else {
                fraction = 0
                let t = Float(max(0, (elapsed - 0.034) / 0.066))
                strength = 1 - t * t * (3 - 2 * t)
            }
        }
    }

    private struct Result: @unchecked Sendable {
        let pts: Double
        let lighting: NeuralLighting
        let pair: (any MTLTexture)?
        let pipelines: [UInt: any MTLRenderPipelineState]
    }

    struct Status: Equatable, Sendable {
        var failed = false
        var completed = 0
        var applied = 0
        var detailed = 0
        var milliseconds = 0.0
    }
    private struct State {
        var generation: UUID?
        var profile: Profile = .detail
        var strength: Float = 1
        var lastDrawing: Drawing?
        var revision: UInt64 = 0
        var inFlight: UInt64?
        var previous = -Double.infinity
        var results: [Result] = []
        var filter = NeuralLightingFilter()
        var pipelines: [UInt: any MTLRenderPipelineState] = [:]
        var status = Status()
    }
    private let state = Mutex(State())
    private let queue = DispatchQueue(label: "app.rum.macos.neural", qos: .utility)
    // The helper, Core Image context and pipes belong exclusively to queue.
    nonisolated(unsafe) private var worker: Worker?
    var status: Status { state.withLock { $0.status } }

    func setStrength(_ value: Double) {
        state.withLock { $0.strength = Float(min(1.5, max(0, value))) }
    }

    func setSession(_ generation: UUID?, profile: Profile = .detail) {
        state.withLock {
            $0 = State(generation: generation, profile: profile, strength: $0.strength, revision: $0.revision &+ 1)
        }
        if generation == nil { queue.async { self.worker = nil } }
    }

    func offer(_ frame: VideoFrame, generation: UUID, reset: Bool, hdr: Bool) {
        let request: (UInt64, Profile)? = state.withLock { s in
            guard s.generation == generation, !s.status.failed else { return nil }
            if reset || hdr {
                s.filter.invalidate()
                s.lastDrawing = nil
                s.results.removeAll(keepingCapacity: true)
                s.revision &+= 1
                s.previous = -.infinity
            }
            // Only accept another real frame when the worker is free.
            // Keep GPU headroom for interpolation on 60/120 Hz sources.
            let interval = s.profile == .light ? 0.055 : 0.026
            guard !hdr, s.profile == .light || s.strength > 0, s.inFlight == nil,
                frame.arrivalTime - s.previous >= interval
            else { return nil }
            s.previous = frame.arrivalTime
            s.inFlight = s.revision
            return (s.revision, s.profile)
        }
        guard let (revision, profile) = request else { return }
        queue.async {
            autoreleasepool {
                guard self.state.withLock({ $0.inFlight == revision }) else { return }
                do {
                    if self.worker == nil { self.worker = try Worker() }
                    guard let worker = self.worker else { throw Failure.unavailable }
                    let start = mediaHostTime()
                    let result = try worker.process(frame, profile: profile, revision: revision)
                    let elapsed = mediaHostTime() - start
                    self.state.withLock { s in
                        guard s.inFlight == revision else { return }
                        s.inFlight = nil
                        guard s.revision == revision else { return }
                        s.status.completed += 1
                        s.status.milliseconds = elapsed * 1000
                        guard elapsed < 0.065 else { return }
                        s.pipelines = result.pipelines
                        s.results.append(result)
                        if s.results.count > 6 { s.results.removeFirst() }
                    }
                } catch {
                    self.worker = nil
                    self.state.withLock {
                        if $0.inFlight == revision {
                            $0.inFlight = nil
                            guard $0.revision == revision else { return }
                            $0.status.failed = true
                            $0.lastDrawing = nil
                            $0.results.removeAll()
                            $0.filter.invalidate()
                        }
                    }
                }
            }
        }
    }

    static func accepts(source: Double, target: Double) -> Bool {
        let age = target - source
        return age >= 0 && age <= 0.051
    }

    fileprivate struct Drawing: @unchecked Sendable {
        let id: UUID
        let lighting: NeuralLighting
        let pair: (any MTLTexture)?
        let next: (any MTLTexture)?
        let blend: Blend?
    }

    /// A correction that is ready for one frame. The preview leaves the picture ungraded when it gets one.
    struct Prepared {
        fileprivate let drawing: Drawing
        fileprivate let pipeline: any MTLRenderPipelineState
        fileprivate let strength: Float
    }

    func prepare(_ frame: PresentationFrame, format: MTLPixelFormat) -> Prepared? {
        let pts = frame.video.presentationTime.seconds
        return state.withLock { s -> Prepared? in
            guard s.generation == frame.generation, !s.status.failed, !s.results.isEmpty,
                s.profile == .light || s.strength > 0,
                let pipeline = s.pipelines[format.rawValue]
            else { return nil }
            if let cached = s.lastDrawing, cached.id == frame.id {
                return Prepared(drawing: cached, pipeline: pipeline, strength: s.strength)
            }
            let old = s.results.last { $0.pts <= pts }
            let new = frame.generated ? s.results.first { $0.pts > pts } : nil
            guard let lighting = s.filter.advance(at: pts, resultPTS: old?.pts, lighting: old?.lighting)
            else { return nil }
            let blend = old.flatMap { Blend(at: pts, previous: $0.pts, next: new?.pts) }
            let pair = old?.pair ?? s.results.first?.pair
            guard s.profile == .light || pair != nil else { return nil }
            let drawing = Drawing(id: frame.id, lighting: lighting, pair: pair, next: new?.pair ?? pair, blend: blend)
            s.lastDrawing = drawing
            return Prepared(drawing: drawing, pipeline: pipeline, strength: s.strength)
        }
    }

    func encode(
        _ prepared: Prepared, frame: PresentationFrame, target: any MTLTexture, command: any MTLCommandBuffer,
        compare: Bool, colorMode: Float, adjustments: ColorAdjustments
    ) {
        let drawing = prepared.drawing
        let strength = prepared.strength
        let lighting = drawing.lighting
        let size = frame.original.size
        let scale = min(Float(target.width) / Float(size.width), Float(target.height) / Float(size.height))
        let fit = SIMD2<Float>(Float(size.width), Float(size.height)) * scale
        let origin = (SIMD2<Float>(Float(target.width), Float(target.height)) - fit) / 2
        var bounds = SIMD4<Float>(origin.x, origin.y, 1 / fit.x, 1 / fit.y)
        var options = SIMD2<Float>(colorMode, compare ? 1 : 0)
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .load
        pass.colorAttachments[0].storeAction = .store
        guard let encoder = command.makeRenderCommandEncoder(descriptor: pass) else { return }
        encoder.setRenderPipelineState(prepared.pipeline)
        if let pair = drawing.pair, let next = drawing.next {
            encoder.setFragmentTexture(pair, index: 0)
            encoder.setFragmentTexture(next, index: 1)
            var mix = SIMD4<Float>(drawing.blend?.fraction ?? 0, drawing.blend?.strength ?? 0, strength, 0)
            encoder.setFragmentBytes(&mix, length: MemoryLayout.size(ofValue: mix), index: 3)
        }
        lighting.values.withUnsafeBytes { bytes in
            encoder.setFragmentBytes(bytes.baseAddress!, length: bytes.count, index: 2)
        }
        encoder.setFragmentBytes(&bounds, length: MemoryLayout.size(ofValue: bounds), index: 0)
        encoder.setFragmentBytes(&options, length: MemoryLayout.size(ofValue: options), index: 1)
        let look = colorMode == 0 ? adjustments.look.curve : .zero
        var grade = [adjustments.shaderVector, SIMD4<Float>(lowHalf: look, highHalf: .zero)]
        encoder.setFragmentBytes(&grade, length: 32, index: 4)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        state.withLock {
            if $0.generation == frame.generation {
                $0.status.applied += 1
                if drawing.pair != nil && drawing.blend != nil { $0.status.detailed += 1 }
            }
        }
    }

    private enum Failure: Error { case unavailable, disconnected }

    private final class Worker {
        let device: any MTLDevice
        let context: CIContext
        let process = Process()
        let input = Pipe()
        let output = Pipe()
        var pipelines: [UInt: any MTLRenderPipelineState] = [:]

        var lastRevision: UInt64?
        var lastTime = -Double.infinity
        var detailPipelines: [UInt: any MTLRenderPipelineState] = [:]
        private var transfer: NeuralTransfer?

        init() throws {
            guard let device = MTLCreateSystemDefaultDevice(), let executable, available else {
                throw Failure.unavailable
            }
            self.device = device
            context = CIContext(mtlDevice: device, options: [.cacheIntermediates: false, .priorityRequestLow: true])
            let library = try MetalLibraryLoader.loadLibrary(
                device: device, requiredFunctions: ["rumNeuralBlend", "rumNeuralDetail"],
                shaderFile: "PreviewShaders.metal"
            ).library
            for format: MTLPixelFormat in [.bgra8Unorm, .bgr10a2Unorm, .rgba16Float] {
                let descriptor = MTLRenderPipelineDescriptor()
                descriptor.vertexFunction = library.makeFunction(name: "previewVertex")
                descriptor.fragmentFunction = library.makeFunction(name: "rumNeuralBlend")
                descriptor.colorAttachments[0].pixelFormat = format
                pipelines[format.rawValue] = try device.makeRenderPipelineState(descriptor: descriptor)
                descriptor.fragmentFunction = library.makeFunction(name: "rumNeuralDetail")
                detailPipelines[format.rawValue] = try device.makeRenderPipelineState(descriptor: descriptor)
            }
            process.executableURL = executable
            process.arguments = [model.path]
            process.standardInput = input
            process.standardOutput = output
            process.qualityOfService = .utility
            _ = fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
            try process.run()
        }

        deinit {
            try? input.fileHandleForWriting.close()
            if process.isRunning { process.terminate() }
        }

        func process(_ frame: VideoFrame, profile: Profile, revision: UInt64) throws -> Result {
            let row = width * 4
            var image = Data(count: bytes)
            let source = frame.pixelBuffer.withUnsafeBuffer { CIImage(cvPixelBuffer: $0) }
            let fitted = source.transformed(
                by: CGAffineTransform(
                    scaleX: CGFloat(width) / source.extent.width,
                    y: CGFloat(height) / source.extent.height))
            image.withUnsafeMutableBytes { ptr in
                context.render(
                    fitted, toBitmap: ptr.baseAddress!, rowBytes: row,
                    bounds: CGRect(x: 0, y: 0, width: width, height: height),
                    format: .BGRA8, colorSpace: PixelConverter.sRGB)
            }
            guard process.isRunning else { throw Failure.disconnected }
            let pts = frame.presentationTime.seconds
            let reset = revision != lastRevision || pts <= lastTime || pts - lastTime > 0.20
            lastRevision = revision
            lastTime = pts
            let header = (profile.rawValue << 1) | (reset ? 1 : 0)
            try input.fileHandleForWriting.write(contentsOf: Data([header]))
            try input.fileHandleForWriting.write(contentsOf: image)
            var response = Data()
            let reader = output.fileHandleForReading
            while response.count < bytes {
                var descriptor = pollfd(fd: reader.fileDescriptor, events: Int16(POLLIN), revents: 0)
                guard poll(&descriptor, 1, 15000) > 0,
                    let part = try reader.read(upToCount: bytes - response.count), !part.isEmpty
                else { throw Failure.disconnected }
                response.append(part)
            }
            var pair: (any MTLTexture)?
            if profile != .light {
                transfer = NeuralTransfer(
                    source: image, enhanced: response, width: width, height: height, previous: reset ? nil : transfer)
                guard let texture = transfer?.texture(device: device) else { throw Failure.unavailable }
                pair = texture
            } else {
                transfer = nil
            }
            return Result(
                pts: pts,
                lighting: NeuralLighting(source: image, enhanced: response, width: width, height: height),
                pair: pair, pipelines: profile == .light ? pipelines : detailPipelines)
        }
    }
}
