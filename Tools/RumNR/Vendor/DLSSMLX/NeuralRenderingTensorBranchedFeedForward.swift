import Foundation
import MLX

/// The multi-head window blocks' branched feed-forward and its published
/// cosine residual, `E4M3(FFN(x) + x * cos)` with the dense arrangement of
/// `NeuralRenderingTransformerOperations.denseBranchedFeedForward`, in one
/// Metal kernel with every matrix product on the GPU's Neural Accelerators
/// (TensorOps `matmul2d`). The contract of
/// `NeuralRenderingFusedBranchedFeedForward.apply`.
///
/// The feed-forward has no window structure, so a threadgroup takes 16
/// consecutive rows straight from device memory. Its simdgroups are the
/// output groups (C / 32 of them): each makes the four 32-wide hidden tiles
/// of its group one after the other (expansion over all C inputs, gate and
/// E4M3 in registers) and feeds each to the group's branch projection, which
/// accumulates in float; the published group projections meet in threadgroup
/// memory, and each simdgroup then computes one 32-wide column tile of the
/// output projection. The `[rows, 4C]` hidden activation never reaches
/// device memory. Rounding points are those of the GEMM chain: half results
/// of float accumulations, the gate, the E4M3 publications, the two half
/// roundings of the residual.
///
/// Why the groups run side by side: a simdgroup gets through its products at
/// a fixed rate (2.5 to 5 us each on an M5 Ultra, more for wider inputs)
/// however idle the GPU is, and at the sizes these widths have in a frame the
/// GPU is far from full. One simdgroup doing all groups in turn took 0.36 ms
/// at 256 channels for any number of rows up to 5000.
enum NeuralRenderingTensorBranchedFeedForward {
  static let supportedChannels: Set<Int> = [64, 128, 256]

  /// `DLSS5_TENSOR_FFN=0` keeps the simdgroup-matrix kernel and the GEMM chain (diagnostics).
  nonisolated(unsafe) static var isEnabled: Bool =
    NeuralRenderingTensorSupport.isSupported && ProcessInfo.processInfo.environment["DLSS5_TENSOR_FFN"] != "0"

  private static let declarations = #"""
      // Extents are (columns, rows).
      using Input = tensor<device half, extents<int, channels, 16>, tensor_inline>;
      using Columns = tensor<device half, extents<int, 32, channels>, tensor_inline>;
      using Tile = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>;
      using Matrix = tensor<device half, extents<int, 32, 32>, tensor_inline>;
      using Projected = tensor<threadgroup half, extents<int, channels, 16>, tensor_inline>;
      constexpr auto wideDescriptor = mpp::tensor_ops::matmul2d_descriptor(16, 32, channels);
      constexpr auto accumulateDescriptor = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
      mpp::tensor_ops::matmul2d<wideDescriptor, execution_simdgroup> wideOp;
      mpp::tensor_ops::matmul2d<accumulateDescriptor, execution_simdgroup> accumulateOp;

      """#

  nonisolated(unsafe) private static var layouts: [Int: Bool] = [:]
  private static let lock = NSLock()

  /// Whether the three results of the kernel come as runs of four at the same
  /// positions for this width (`NeuralRenderingTensorSupport.hasRunsOfFour`).
  static func layoutIsSupported(channels: Int) -> Bool {
    lock.lock()
    defer { lock.unlock() }
    if let known = layouts[channels] { return known }
    let supported = NeuralRenderingTensorSupport.hasRunsOfFour(
      name: "dlss5_tensor_branched_feed_forward_layout", declarations: declarations,
      results: [
        .init(expression: "wideOp.template get_destination_cooperative_tensor<Input, Columns, half>()", capacity: 16, rows: 16, columns: 32),
        .init(expression: "accumulateOp.get_destination_cooperative_tensor<Tile, Matrix, float>()", capacity: 16, rows: 16, columns: 32),
        .init(expression: "wideOp.template get_destination_cooperative_tensor<Projected, Columns, half>()", capacity: 16, rows: 16, columns: 32),
      ],
      template: [("channels", channels)])
    layouts[channels] = supported
    return supported
  }

  /// Whether `apply` can take this input.
  static func canApply(_ input: MLXArray) -> Bool {
    let channels = input.shape[input.ndim - 1]
    return isEnabled && supportedChannels.contains(channels) && input.dtype == .float16
      && (input.size / channels).isMultiple(of: 16) && layoutIsSupported(channels: channels)
  }

  private static let kernel = makeKernel(name: "dlss5_tensor_branched_feed_forward", source: source)

  static func makeKernel(
    name: String, source: String, e4m3Header: String = NeuralRenderingNativeE4M3.vectorMetalHeader
  ) -> MLXFast.MLXFastKernel {
    MLXFast.metalKernel(
      name: name,
      inputNames: ["input", "expansion", "projection", "outputProjection", "cosine"],
      outputNames: ["output"],
      source: source,
      header: NeuralRenderingTensorSupport.header + e4m3Header
    )
  }

  static let source = #"""
      constexpr uint groups = channels / 32;
      // One threadgroup takes 16 rows; simdgroup g is output group g. Memory:
      // a 16 x 32 hidden tile H per simdgroup, then the 16 x C published
      // group projections P that all of them fill and all of them read.
      threadgroup half4 arena4[(groups * 512 + 16 * channels) / 4];
      const ushort lane = thread_index_in_simdgroup;
      const uint g = simdgroup_index_in_threadgroup;
      threadgroup half* H = (threadgroup half*)arena4 + g * 512;
      threadgroup half* P = (threadgroup half*)arena4 + groups * 512;
      const uint row0 = threadgroup_position_in_grid.x * 16;

  """# + declarations + NeuralRenderingTensorSupport.runMacros + #"""
      Input x((device half*)input + row0 * channels, extents<int, channels, 16>(), array<int, 2>{1, int(channels)});
      Tile hTile(H, extents<int, 32, 16>(), array<int, 2>{1, 32});
      Projected pTile(P, extents<int, channels, 16>(), array<int, 2>{1, int(channels)});

      // A thread's elements of every result here are four runs of four
      // consecutive columns of one row (`layoutIsSupported`).
      uint runRow[4], runColumn[4];
      {
        auto tile = wideOp.template get_destination_cooperative_tensor<Input, Columns, half>();
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 4; ++j) {
          const auto index = tile.get_multidimensional_index(ushort(j * 4));
          runColumn[j] = uint(index[0]);
          runRow[j] = uint(index[1]);
        }
      }

      // Group g: four hidden tiles into one float accumulation.
      {
        auto branch = accumulateOp.get_destination_cooperative_tensor<Tile, Matrix, float>();
        _Pragma("clang loop unroll(full)")
        for (ushort i = 0; i < 16; ++i) { branch[i] = 0.0f; }
        for (uint b = 0; b < 4; ++b) {
          // Hidden tile (columns g, b, 0..31) = x * W1 (half result), gate, E4M3.
          Columns e((device half*)expansion + (g * 4 + b) * 32, extents<int, 32, channels>(), array<int, 2>{1, int(channels) * 4});
          auto hidden = wideOp.template get_destination_cooperative_tensor<Input, Columns, half>();
          wideOp.run(x, e, hidden);
          _Pragma("clang loop unroll(full)")
          for (ushort j = 0; j < 4; ++j) {
            const half4 value = RUN(hidden, j);
            const half4 clamped = clamp(value, half4(-4.0h), half4(4.0h));
            const half4 linear = fma(abs(clamped), half4(-0.055908203125h), half4(0.447265625h));
            const half4 gate = fma(clamped, linear, half4(0.89453125h));
            SET_RUN(hidden, j, mlxdlss_e4m3_general_x4(value * gate));
          }
          hidden.store(hTile);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          // The next 32 k-steps (b * 32 ...) of the group's branch projection.
          Matrix p((device half*)projection + (g * 128 + b * 32) * 32, extents<int, 32, 32>(), array<int, 2>{1, 32});
          accumulateOp.run(hTile, p, branch);
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        // The published group projection, columns g * 32 ... of P.
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 4; ++j) {
          *(threadgroup half4*)(P + runRow[j] * channels + g * 32 + runColumn[j]) = mlxdlss_e4m3_general_x4(
            half4(float4(branch[j * 4], branch[j * 4 + 1], branch[j * 4 + 2], branch[j * 4 + 3])));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Column tile g of the output projection (half result), residual with
      // the input (two half roundings) and publication.
      {
        Columns w((device half*)outputProjection + g * 32, extents<int, 32, channels>(), array<int, 2>{1, int(channels)});
        auto out = wideOp.template get_destination_cooperative_tensor<Projected, Columns, half>();
        wideOp.run(pTile, w, out);
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 4; ++j) {
          const uint column = g * 32 + runColumn[j];
          const uint element = (row0 + runRow[j]) * channels + column;
          const half4 skip = *(const device half4*)(input + element) * *(const device half4*)(cosine + column);
          *(device half4*)(output + element) = mlxdlss_e4m3_general_x4(RUN(out, j) + skip);
        }
      }
      """#

  /// `E4M3(denseBranchedFeedForward(input) + input * cosine)` for a half input
  /// with 64, 128 or 256 channels and a multiple of 16 rows (`canApply`).
  static func apply(
    _ input: MLXArray,
    denseExpansionWeight: MLXArray,
    groupedProjectionWeight: MLXArray,
    outputProjectionWeight: MLXArray,
    cosine: MLXArray,
    kernel: MLXFast.MLXFastKernel? = nil
  ) -> MLXArray {
    let channels = input.shape[input.ndim - 1]
    precondition(supportedChannels.contains(channels) && input.dtype == .float16)
    precondition(denseExpansionWeight.shape == [channels, channels * 4])
    precondition(groupedProjectionWeight.shape == [channels / 32, 128, 32])
    precondition(outputProjectionWeight.shape == [channels, channels] && cosine.shape == [channels])
    let rowCount = input.size / channels
    precondition(rowCount.isMultiple(of: 16))
    let threadsPerThreadgroup = 32 * (channels / 32)
    let half = { (array: MLXArray) in array.asType(.float16) }
    return (kernel ?? Self.kernel)(
      [
        input, half(denseExpansionWeight), half(groupedProjectionWeight), half(outputProjectionWeight), half(cosine),
      ],
      template: [("channels", channels)],
      grid: (rowCount / 16 * threadsPerThreadgroup, 1, 1),
      threadGroup: (threadsPerThreadgroup, 1, 1),
      outputShapes: [input.shape],
      outputDTypes: [.float16]
    )[0]
  }
}
