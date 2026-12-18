import Foundation
import MLX

/// The group MLP of a split block (512 channels in eight groups of 64) on the
/// GPU's Neural Accelerators: for every group, expansion to 256 with the
/// quadratic gate, projection back to 64 and the E4M3 publication,
/// `e4m3RoundTrip(matmul(quadraticGateActivation(matmul(x_g, E_g)), P_g))`,
/// the second half of
/// `NeuralRenderingTransformerOperations.splitGroupFeedForward`.
///
/// The input is the published first projection as E4M3 codes and the result
/// is E4M3 codes again (`NeuralRenderingTensorLinear` reads and writes them);
/// the gated hidden activation is not published, so it stays in half. One
/// simdgroup takes 16 rows, one group and 32 of the group's 64 outputs: it
/// makes the eight 32-wide hidden chunks one after the other and feeds each
/// to its float accumulation. The two simdgroups of a group both compute the
/// hidden chunks; at this resolution (2160 tokens in a 1088 x 1920 frame)
/// the GPU has room, and a chain half as long is what counts.
enum NeuralRenderingTensorSplitGroupFeedForward {
  private static let declarations = #"""
      // Extents are (columns, rows).
      using Left8 = tensor<device metal_fp8_e4m3_format, extents<int, 64, 16>, tensor_inline>;
      using Expand8 = tensor<device metal_fp8_e4m3_format, extents<int, 32, 64>, tensor_inline>;
      using Tile = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>;
      using Project8 = tensor<device metal_fp8_e4m3_format, extents<int, 32, 32>, tensor_inline>;
      constexpr auto expandDescriptor = mpp::tensor_ops::matmul2d_descriptor(16, 32, 64);
      constexpr auto accumulateDescriptor = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
      mpp::tensor_ops::matmul2d<expandDescriptor, execution_simdgroup> expandOp;
      mpp::tensor_ops::matmul2d<accumulateDescriptor, execution_simdgroup> accumulateOp;

      """#

  /// Whether both results come as runs of four at the same positions
  /// (`NeuralRenderingTensorSupport.hasRunsOfFour`).
  static let layoutIsSupported: Bool =
    NeuralRenderingNativeE4M3.isSupported
    && NeuralRenderingTensorSupport.hasRunsOfFour(
      name: "dlss5_tensor_split_group_layout", declarations: declarations,
      results: [
        .init(expression: "expandOp.get_destination_cooperative_tensor<Left8, Expand8, half>()", capacity: 16, rows: 16, columns: 32),
        .init(expression: "accumulateOp.get_destination_cooperative_tensor<Tile, Project8, float>()", capacity: 16, rows: 16, columns: 32),
      ],
      header: NeuralRenderingNativeE4M3.wordMetalHeader)

  private static let kernel = MLXFast.metalKernel(
    name: "dlss5_tensor_split_group_feed_forward",
    inputNames: ["input", "expand", "project"],
    outputNames: ["output"],
    source: source,
    header: NeuralRenderingTensorSupport.header + NeuralRenderingNativeE4M3.wordMetalHeader
  )

  static let source = #"""
      constexpr uint groups = channels / 64;
      // One simdgroup: 16 rows, one group, 32 of its 64 outputs. Its
      // threadgroup memory is the 16 x 32 hidden chunk.
      threadgroup half4 scratch4[128];
      threadgroup half* H = (threadgroup half*)scratch4;
      const uint tile = thread_position_in_grid.x / 32;
      const uint half0 = (tile % 2) * 32;
      const uint g = (tile / 2) % groups;
      const uint row0 = (tile / (2 * groups)) * 16;

  """# + declarations + NeuralRenderingTensorSupport.runMacros + #"""
      Left8 x((device uchar*)input + row0 * channels + g * 64, extents<int, 64, 16>(), array<int, 2>{1, int(channels)});
      Tile hTile(H, extents<int, 32, 16>(), array<int, 2>{1, 32});
      auto projected = accumulateOp.get_destination_cooperative_tensor<Tile, Project8, float>();
      _Pragma("clang loop unroll(full)")
      for (ushort i = 0; i < 16; ++i) { projected[i] = 0.0f; }
      for (uint c = 0; c < 8; ++c) {
        // Hidden chunk c of the group (half result), gate, not published.
        Expand8 e((device uchar*)expand + g * 64 * 256 + c * 32, extents<int, 32, 64>(), array<int, 2>{1, 256});
        auto hidden = expandOp.get_destination_cooperative_tensor<Left8, Expand8, half>();
        expandOp.run(x, e, hidden);
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 4; ++j) {
          const half4 value = RUN(hidden, j);
          const half4 clamped = clamp(value, half4(-4.0h), half4(4.0h));
          const half4 linear = fma(abs(clamped), half4(-0.055908203125h), half4(0.447265625h));
          const half4 gate = fma(clamped, linear, half4(0.89453125h));
          SET_RUN(hidden, j, value * gate);
        }
        hidden.store(hTile);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // The next 32 k-steps of the group's projection, this half of its outputs.
        Project8 p((device uchar*)project + (g * 256 + c * 32) * 64 + half0, extents<int, 32, 32>(), array<int, 2>{1, 64});
        accumulateOp.run(hTile, p, projected);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      // The published projection as E4M3 codes.
      _Pragma("clang loop unroll(full)")
      for (ushort j = 0; j < 4; ++j) {
        const auto index = projected.get_multidimensional_index(ushort(j * 4));
        const uint element = (row0 + uint(index[1])) * channels + g * 64 + half0 + uint(index[0]);
        *(device uint*)(output + element) = dlss5_fp8_general_word(
          half4(float4(projected[j * 4], projected[j * 4 + 1], projected[j * 4 + 2], projected[j * 4 + 3])));
      }
      """#

  /// Whether `apply` can take these E4M3 codes (`[..., C]`, C a multiple of 64).
  static func canApply(_ codes: MLXArray) -> Bool {
    let channels = codes.shape[codes.ndim - 1]
    return codes.dtype == .uint8 && channels.isMultiple(of: 64) && (codes.size / channels).isMultiple(of: 16)
      && layoutIsSupported
  }

  /// The group MLP on the E4M3 codes of the first projection; E4M3 codes of
  /// the same shape. `expandCodes` is `[G, 64, 256]`, `projectCodes` `[G, 256, 64]`.
  static func apply(_ codes: MLXArray, expandCodes: MLXArray, projectCodes: MLXArray) -> MLXArray {
    let channels = codes.shape[codes.ndim - 1]
    let groups = channels / 64
    precondition(codes.dtype == .uint8 && channels.isMultiple(of: 64))
    precondition(expandCodes.shape == [groups, 64, 256] && expandCodes.dtype == .uint8)
    precondition(projectCodes.shape == [groups, 256, 64] && projectCodes.dtype == .uint8)
    let rowCount = codes.size / channels
    precondition(rowCount.isMultiple(of: 16))
    return kernel(
      [codes, expandCodes, projectCodes],
      template: [("channels", channels)],
      grid: (rowCount / 16 * groups * 2 * 32, 1, 1),
      threadGroup: (32, 1, 1),
      outputShapes: [codes.shape],
      outputDTypes: [.uint8]
    )[0]
  }
}
