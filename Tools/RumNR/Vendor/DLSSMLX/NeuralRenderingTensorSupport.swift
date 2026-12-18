import Foundation
import MLX
import Metal

/// What the Neural Accelerator kernels (TensorOps `matmul2d`) share: the
/// hardware gate, the headers and the check of how the hardware hands a
/// result to the threads.
enum NeuralRenderingTensorSupport {
  /// The same rule MLX uses for its own Neural Accelerator kernels: macOS 26.2
  /// or newer and an Apple GPU of generation 17 (18 for the phone parts).
  static let isSupported: Bool = {
    guard #available(macOS 26.2, iOS 26.2, *), let device = MTLCreateSystemDefaultDevice() else { return false }
    let name = device.architecture.name
    guard let marker = name.range(of: "applegpu_g") else { return false }
    let tail = name[marker.upperBound...]
    guard let generation = Int(tail.prefix(while: \.isNumber)) else { return false }
    return generation >= (tail.last == "p" ? 18 : 17)
  }()

  /// The switch for every Neural Accelerator kernel: `DLSS5_ACCELERATOR=0`
  /// builds the network from the simdgroup-matrix kernels and the GEMM chains
  /// only (diagnostics). A model reads it when it is built, so two models can
  /// be compared in one process; each kernel family has its own switch too.
  nonisolated(unsafe) static var isEnabled: Bool =
    isSupported && ProcessInfo.processInfo.environment["DLSS5_ACCELERATOR"] != "0"

  static let header =
    "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"

  /// A thread's elements of a result four at a time (`hasRunsOfFour`).
  static let runMacros = #"""
    #define RUN(t, j) half4(t[(j) * 4], t[(j) * 4 + 1], t[(j) * 4 + 2], t[(j) * 4 + 3])
    #define SET_RUN(t, j, v) { const half4 run_ = (v); t[(j) * 4] = run_.x; t[(j) * 4 + 1] = run_.y; t[(j) * 4 + 2] = run_.z; t[(j) * 4 + 3] = run_.w; }

    """#

  /// One cooperative result tensor to check: the expression that makes it,
  /// how many elements a thread holds, and its extents.
  struct Result {
    let expression: String
    let capacity: Int
    let rows: Int
    let columns: Int
  }

  /// Whether every thread holds its elements of each result as runs of four
  /// consecutive columns of one row, starting at a column that is a multiple
  /// of four, every element valid, and results of equal capacity at the same
  /// positions. The kernels rely on it to handle four elements at once and to
  /// look positions up once; the layout of a cooperative tensor is the
  /// hardware's choice, so it is asked on the device, once per kernel family.
  static func hasRunsOfFour(
    name: String, declarations: String, results: [Result], template: [(String, Int)] = [], header extra: String = ""
  ) -> Bool {
    guard isSupported, !results.isEmpty else { return false }
    var source = declarations + "\nbool ok = true;\n"
    for (index, result) in results.enumerated() {
      source += """
        auto t\(index) = \(result.expression);
        ok = ok && t\(index).get_capacity() == \(result.capacity);
        for (ushort i = 0; ok && i < \(result.capacity); ++i) {
          const auto first = t\(index).get_multidimensional_index(ushort(i & ~3));
          const auto index = t\(index).get_multidimensional_index(i);
          ok = t\(index).is_valid_element(i) && first[0] % 4 == 0 && index[0] == first[0] + (i & 3) && index[1] == first[1]
            && index[0] >= 0 && index[0] < \(result.columns) && index[1] >= 0 && index[1] < \(result.rows);
        }

        """
      if let earlier = results[..<index].firstIndex(where: { $0.capacity == result.capacity }) {
        source += """
          for (ushort i = 0; ok && i < \(result.capacity); ++i) {
            const auto a = t\(earlier).get_multidimensional_index(i);
            const auto b = t\(index).get_multidimensional_index(i);
            ok = a[0] == b[0] && a[1] == b[1];
          }

          """
      }
    }
    source += "output[thread_position_in_grid.x] = ok ? 1.0f : 0.0f;\n"
    let probe = MLXFast.metalKernel(
      name: name, inputNames: ["seed"], outputNames: ["output"], source: source, header: header + extra)
    let result = probe(
      [MLXArray([Float(0)])], template: template, grid: (32, 1, 1), threadGroup: (32, 1, 1),
      outputShapes: [[32]], outputDTypes: [.float32])[0]
    return result.asArray(Float.self).allSatisfy { $0 == 1 }
  }
}
