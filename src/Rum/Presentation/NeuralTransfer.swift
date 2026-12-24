import Foundation
import Metal
import simd

/// The model's change as a smooth map of local color transforms: change = A · color + b in every cell.
///
/// Copying the change pixel by pixel onto a later frame flickers wherever the picture moved, and carries the model's
/// own color noise. A smooth transform applied to the shown frame's own pixels does neither. The method, a color
/// guided filter blended over time, follows "local affine transfer" in github.com/Laurent00TT/dlss5-metal
/// (docs/article.en.md, section 6, Apache-2.0).
struct NeuralTransfer {
    static let cell = 4
    private static let radius = 4
    private static let regularization: Float = 0.004

    let columns: Int
    let rows: Int
    /// Three rows (r, g, b) of A with b in `w`, one after another for each cell.
    private(set) var coefficients: [SIMD4<Float>]
    /// Mean source color around each cell, to tell still content from new content.
    private let means: [SIMD4<Float>]

    init?(source: Data, enhanced: Data, width: Int, height: Int, previous: NeuralTransfer?) {
        let columns = width / Self.cell
        let rows = height / Self.cell
        guard columns > 0, rows > 0, source.count == width * height * 4, enhanced.count == source.count else {
            return nil
        }
        // Six moments: color · (color, 1) and change · (color, 1), one per channel.
        var moments = [SIMD4<Float>](repeating: .zero, count: columns * rows * 6)
        source.withUnsafeBytes { (a: UnsafeRawBufferPointer) in
            enhanced.withUnsafeBytes { (b: UnsafeRawBufferPointer) in
                moments.withUnsafeMutableBufferPointer { m in
                    for y in 0..<rows * Self.cell {
                        let line = y / Self.cell * columns
                        for x in 0..<columns * Self.cell {
                            let i = (y * width + x) * 4
                            let color = SIMD4<Float>(Float(a[i + 2]), Float(a[i + 1]), Float(a[i]), 255) / 255
                            let change =
                                SIMD4<Float>(Float(b[i + 2]), Float(b[i + 1]), Float(b[i]), 255) / 255 - color
                            let k = (line + x / Self.cell) * 6
                            m[k] += color * color.x
                            m[k + 1] += color * color.y
                            m[k + 2] += color * color.z
                            m[k + 3] += color * change.x
                            m[k + 4] += color * change.y
                            m[k + 5] += color * change.z
                        }
                    }
                }
            }
        }
        Self.boxBlur(&moments, columns: columns, rows: rows, planes: 6)
        var fitted = [SIMD4<Float>](repeating: .zero, count: columns * rows * 3)
        var means = [SIMD4<Float>](repeating: .zero, count: columns * rows)
        let scale = 1 / Float(Self.cell * Self.cell)
        for i in 0..<columns * rows {
            let r = moments[i * 6] * scale
            let g = moments[i * 6 + 1] * scale
            let b = moments[i * 6 + 2] * scale
            let mean = SIMD3(r.w, g.w, b.w)
            means[i] = SIMD4(mean, 0)
            var covariance = simd_float3x3(
                SIMD3(r.x, r.y, r.z) - mean * mean.x, SIMD3(g.x, g.y, g.z) - mean * mean.y,
                SIMD3(b.x, b.y, b.z) - mean * mean.z)
            for c in 0..<3 { covariance[c][c] += Self.regularization }
            let inverse = covariance.inverse
            for c in 0..<3 {
                let p = moments[i * 6 + 3 + c] * scale
                let row = inverse * (SIMD3(p.x, p.y, p.z) - mean * p.w)
                fitted[i * 3 + c] = SIMD4(row, p.w - simd_dot(row, mean))
            }
        }
        Self.boxBlur(&fitted, columns: columns, rows: rows, planes: 3)
        if let previous, previous.columns == columns, previous.rows == rows {
            for i in means.indices {
                let difference = simd_abs(means[i] - previous.means[i]).max()
                // Still content keeps most of the last transform, moving content some, a new scene none.
                let kept =
                    (0.75 - 0.35 * simd_smoothstep(0.012, 0.05, difference))
                    * (1 - simd_smoothstep(0.10, 0.25, difference))
                for c in i * 3..<i * 3 + 3 { fitted[c] += (previous.coefficients[c] - fitted[c]) * kept }
            }
        }
        self.columns = columns
        self.rows = rows
        self.means = means
        coefficients = fitted
    }

    /// Mean over a square window, edges repeated.
    private static func boxBlur(_ values: inout [SIMD4<Float>], columns: Int, rows: Int, planes: Int) {
        func pass(_ input: [SIMD4<Float>], lines: Int, length: Int, line: Int, step: Int) -> [SIMD4<Float>] {
            var output = input
            let weight = 1 / Float(2 * radius + 1)
            for l in 0..<lines {
                for p in 0..<planes {
                    func at(_ i: Int) -> Int { (l * line + min(max(i, 0), length - 1) * step) * planes + p }
                    var sum = SIMD4<Float>.zero
                    for i in -radius...radius { sum += input[at(i)] }
                    for i in 0..<length {
                        output[at(i)] = sum * weight
                        sum += input[at(i + radius + 1)] - input[at(i - radius)]
                    }
                }
            }
            return output
        }
        values = pass(values, lines: rows, length: columns, line: columns, step: 1)
        values = pass(values, lines: columns, length: rows, line: 1, step: columns)
    }

    /// One slice for each output channel. The shader samples it bilinearly.
    func texture(device: any MTLDevice) -> (any MTLTexture)? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: columns, height: rows, mipmapped: false)
        descriptor.textureType = .type2DArray
        descriptor.arrayLength = 3
        descriptor.usage = .shaderRead
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        for channel in 0..<3 {
            let plane = (0..<columns * rows).map { SIMD4<Float16>(coefficients[$0 * 3 + channel]) }
            plane.withUnsafeBytes {
                texture.replace(
                    region: MTLRegionMake2D(0, 0, columns, rows), mipmapLevel: 0, slice: channel,
                    withBytes: $0.baseAddress!, bytesPerRow: columns * 8, bytesPerImage: columns * rows * 8)
            }
        }
        return texture
    }
}
