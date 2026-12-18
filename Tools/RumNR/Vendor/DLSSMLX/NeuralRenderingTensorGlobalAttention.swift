import Foundation
import MLX

/// The attention of a global block (1024 channels in 32 heads of 32 over
/// every token of the low-resolution grid) on the GPU's Neural Accelerators,
/// for any number of tokens: 640 in a 1088 x 1920 frame, 2160 at 4K.
///
/// The recovered softmax rounds every probability to E4M3 after multiplying
/// by the reciprocal of the row's total, and the total is a sequential half
/// sum over the keys in order, so the total of a row must be complete before
/// its first probability exists. The kernel runs the two passes this needs
/// in one dispatch: over all keys for the totals, then over all keys again
/// for the probabilities and `P * V`. It recomputes the scores in the second
/// pass instead of keeping them (2160 x 2160 halfs per head at 4K), so no
/// quadratic intermediate reaches memory. The per-operation chain at 4K
/// materialises the scores, probabilities and both products (45 ms of the
/// frame on an M5 Ultra); the resident kernel that serves 640 tokens keeps a
/// whole row of scores in threadgroup memory and stops at 1024 tokens.
///
/// Inputs are the published heads from the QKV projection as E4M3 codes,
/// `[3, heads, tokens, 32]` (`NeuralRenderingTensorLinear`, `.heads`): the
/// scaled cosine queries, the cosine keys and the values, all E4M3 values,
/// so every product here is FP8 times FP8 or half times FP8. The result is
/// `E4M3(P * V)` as codes in token-major layout `[1, tokens, heads * 32]`,
/// the left operand of the output projection.
///
/// One threadgroup takes `simdgroups` x 16 query rows of one head and streams
/// the head's keys and values through threadgroup memory 64 at a time; every
/// simdgroup computes its 16 x 64 scores on the accelerator. The roundings
/// are the chain's: half scores of float accumulations capped to [-3, 3],
/// the bit-affine weights, the sequential half total summed by one thread per
/// row in key order, `E4M3(weight * reciprocal)`, a float accumulation of
/// `P * V` rounded to half and published.
enum NeuralRenderingTensorGlobalAttention {
  /// `DLSS5_TENSOR_GLOBAL=0` keeps the resident and per-operation kernels (diagnostics).
  nonisolated(unsafe) static var isEnabled: Bool =
    NeuralRenderingTensorSupport.isSupported && NeuralRenderingNativeE4M3.isSupported
    && ProcessInfo.processInfo.environment["DLSS5_TENSOR_GLOBAL"] != "0"

  /// Whether the kernel also serves the token counts the resident kernel
  /// takes (up to 1024). It does: the same bits (the overlay's fingerprint
  /// test on 11 real frames) and never slower on an M5 Ultra. Global stage,
  /// eight blocks: 960 tokens (internal 1440p) 3.43 -> 2.83 ms, 640 tokens
  /// (1080p) 2.32 -> 2.07 ms, 240 tokens (720p) 1.44 -> 1.44 ms.
  /// `DLSS5_TENSOR_GLOBAL_ALL=0` gives those sizes back to the resident
  /// kernel (diagnostics, timing).
  nonisolated(unsafe) static var replacesResident: Bool =
    ProcessInfo.processInfo.environment["DLSS5_TENSOR_GLOBAL_ALL"] != "0"

  /// One pass instead of two, not bit-exact with the recovered softmax: the
  /// weights (the same capped, bit-affine exponential) multiply the values
  /// unnormalised, the row totals are summed in float in parallel alongside,
  /// and the division comes last; the probabilities are never rounded to E4M3.
  /// The cap bounds the weights, so nothing overflows without a running
  /// maximum. For callers that only need the network's look, not its bits
  /// (the overlay fits a smooth transform to it). `DLSS5_GLOBAL_SINGLE_PASS=1`.
  nonisolated(unsafe) static var singlePass: Bool =
    ProcessInfo.processInfo.environment["DLSS5_GLOBAL_SINGLE_PASS"] == "1"

  /// Simdgroups (16 query rows each) per threadgroup. They share every tile
  /// of keys and values they load. `DLSS5_GLOBAL_SIMDGROUPS` overrides it.
  nonisolated(unsafe) static var simdgroups: Int =
    ProcessInfo.processInfo.environment["DLSS5_GLOBAL_SIMDGROUPS"].flatMap(Int.init)
      .flatMap { [1, 2, 4, 8].contains($0) ? $0 : nil } ?? 4

  private static let declarations = #"""
      // Extents are (columns, rows).
      using Query8 = tensor<threadgroup metal_fp8_e4m3_format, extents<int, 32, 16>, tensor_inline>;
      using Keys8 = tensor<threadgroup metal_fp8_e4m3_format, extents<int, 32, 64>, tensor_inline>;
      using Weights = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>;
      constexpr auto scoreDescriptor = mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true);
      constexpr auto attendDescriptor = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 64, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
      mpp::tensor_ops::matmul2d<scoreDescriptor, execution_simdgroup> scoreOp;
      mpp::tensor_ops::matmul2d<attendDescriptor, execution_simdgroup> attendOp;

      """#

  /// Whether both results come as runs of four (`NeuralRenderingTensorSupport.hasRunsOfFour`).
  static let layoutIsSupported: Bool =
    NeuralRenderingNativeE4M3.isSupported
    && NeuralRenderingTensorSupport.hasRunsOfFour(
      name: "dlss5_tensor_global_attention_layout", declarations: declarations,
      results: [
        .init(expression: "scoreOp.get_destination_cooperative_tensor<Query8, Keys8, half>()", capacity: 32, rows: 16, columns: 64),
        .init(expression: "attendOp.get_destination_cooperative_tensor<Weights, Keys8, float>()", capacity: 16, rows: 16, columns: 32),
      ],
      header: NeuralRenderingNativeE4M3.wordMetalHeader)

  /// Whether `apply` serves `tokens` tokens of `heads` heads.
  static func canApply(tokens: Int) -> Bool {
    isEnabled && tokens >= 2 && layoutIsSupported
  }

  private static let weightsHeader = #"""

    // The recovered softmax weight of four capped scores: the vendor's
    // (packed << 5) + 0x7FF88000 on each half pair of the clamped affine
    // value, as 32-bit words.
    inline half4 dlss5_global_weights(half4 score) {
      half4 affine = fma(clamp(score, half4(-3.0h), half4(3.0h)), half4(0.044921875h), half4(1.30078125h));
      affine = clamp(affine, half4(1.03125h), half4(1.5693359375h));
      return as_type<half4>(uint2((as_type<uint2>(affine) << uint2(5u)) + uint2(0x7FF88000u)));
    }
    """#

  private static let kernel = makeKernel(name: "dlss5_tensor_global_attention", source: source)
  private static let singlePassKernel = makeKernel(name: "dlss5_tensor_global_attention_single", source: singlePassSource)

  static func makeKernel(name: String, source: String) -> MLXFast.MLXFastKernel {
    MLXFast.metalKernel(
      name: name,
      inputNames: ["codes", "params"],
      outputNames: ["output"],
      source: source,
      header: NeuralRenderingTensorSupport.header + NeuralRenderingNativeE4M3.wordMetalHeader + weightsHeader
    )
  }

  static let source = #"""
      // Threadgroup memory: this threadgroup's queries as E4M3 codes (16 x 32
      // bytes per simdgroup), one tile of 64 keys and one of 64 values as
      // E4M3 codes (2 KB each), the weights or probabilities of a simdgroup's
      // rows for the current tile (16 x 64 halfs per simdgroup) and one
      // reciprocal per row.
      threadgroup uint4 queries4[simdgroups * 32];
      threadgroup uint4 keys4[128];
      threadgroup uint4 values4[128];
      threadgroup half4 weights4[simdgroups * 256];
      threadgroup half R[simdgroups * 16];
      const uint tokens = params[0];
      const uint heads = params[1];
      constexpr uint rowsPerThreadgroup = simdgroups * 16;
      const uint queryTiles = (tokens + rowsPerThreadgroup - 1) / rowsPerThreadgroup;
      const uint head = threadgroup_position_in_grid.x / queryTiles;
      const uint simd = simdgroup_index_in_threadgroup;
      const ushort lane = thread_index_in_simdgroup;
      const uint tid = simd * 32 + lane;
      const uint row0 = (threadgroup_position_in_grid.x % queryTiles) * rowsPerThreadgroup + simd * 16;
      const device uchar* queryCodes = (const device uchar*)codes + head * tokens * 32;
      const device uchar* keyCodes = (const device uchar*)codes + (heads + head) * tokens * 32;
      const device uchar* valueCodes = (const device uchar*)codes + (2 * heads + head) * tokens * 32;
      threadgroup uchar* Q = (threadgroup uchar*)queries4 + simd * 512;
      threadgroup half* W = (threadgroup half*)weights4 + simd * 1024;

  """# + declarations + NeuralRenderingTensorSupport.runMacros + #"""
      Query8 qTile(Q, extents<int, 32, 16>(), array<int, 2>{1, 32});
      Keys8 kTile((threadgroup uchar*)keys4, extents<int, 32, 64>(), array<int, 2>{1, 32});
      Keys8 vTile((threadgroup uchar*)values4, extents<int, 32, 64>(), array<int, 2>{1, 32});
      Weights wTile(W, extents<int, 64, 16>(), array<int, 2>{1, 64});

      // A thread's scores are eight runs of four consecutive keys of one row
      // (`layoutIsSupported`); their positions are asked once.
      uint scoreRow[8], scoreKey[8];
      {
        auto scores = scoreOp.get_destination_cooperative_tensor<Query8, Keys8, half>();
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 8; ++j) {
          const auto index = scores.get_multidimensional_index(ushort(j * 4));
          scoreKey[j] = uint(index[0]);
          scoreRow[j] = uint(index[1]);
        }
      }

      // This simdgroup's queries (zeros past the last token).
      {
        const uint row = row0 + lane / 2;
        const uint offset = (lane % 2) * 16;
        *(threadgroup uint4*)(Q + (lane / 2) * 32 + offset) =
          row < tokens ? *(const device uint4*)(queryCodes + row * 32 + offset) : uint4(0u);
      }

      // Pass 1: every row's sequential half total of the weights, in key order.
      half total = 0.0h;
      for (uint key0 = 0; key0 < tokens; key0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 128; i += simdgroups * 32) {
          const uint key = key0 + i / 2;
          keys4[i] = key < tokens ? *(const device uint4*)(keyCodes + key * 32 + (i % 2) * 16) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto scores = scoreOp.get_destination_cooperative_tensor<Query8, Keys8, half>();
        scoreOp.run(qTile, kTile, scores);
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 8; ++j) { SET_RUN(scores, j, dlss5_global_weights(RUN(scores, j))); }
        scores.store(wTile);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16) {
          if (key0 + 64 <= tokens) {
            const threadgroup half4* row4 = (const threadgroup half4*)(W + lane * 64);
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 16; ++i) {
              const half4 w = row4[i];
              total += w.x;
              total += w.y;
              total += w.z;
              total += w.w;
            }
          } else {
            const threadgroup half* row = W + lane * 64;
            for (uint i = 0; i < tokens - key0; ++i) { total += row[i]; }
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (lane < 16) { R[simd * 16 + lane] = half(1.0f / float(total)); }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      half reciprocal[8];
      _Pragma("clang loop unroll(full)")
      for (ushort j = 0; j < 8; ++j) { reciprocal[j] = R[simd * 16 + scoreRow[j]]; }

      // Pass 2: E4M3 probabilities (non-negative, at most about 1: no NaN,
      // nothing to saturate; zero for keys past the last token) and their
      // products with the values, accumulated in float over all keys.
      auto attended = attendOp.get_destination_cooperative_tensor<Weights, Keys8, float>();
      _Pragma("clang loop unroll(full)")
      for (ushort i = 0; i < 16; ++i) { attended[i] = 0.0f; }
      for (uint key0 = 0; key0 < tokens; key0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 128; i += simdgroups * 32) {
          const uint key = key0 + i / 2;
          const uint offset = (i % 2) * 16;
          const bool inside = key < tokens;
          keys4[i] = inside ? *(const device uint4*)(keyCodes + key * 32 + offset) : uint4(0u);
          values4[i] = inside ? *(const device uint4*)(valueCodes + key * 32 + offset) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto scores = scoreOp.get_destination_cooperative_tensor<Query8, Keys8, half>();
        scoreOp.run(qTile, kTile, scores);
        const bool partial = key0 + 64 > tokens;
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 8; ++j) {
          half4 p = mlxdlss_e4m3_x4(dlss5_global_weights(RUN(scores, j)) * reciprocal[j]);
          if (partial) {
            p = select(p, half4(0.0h), uint4(key0 + scoreKey[j]) + uint4(0u, 1u, 2u, 3u) >= uint4(tokens));
          }
          SET_RUN(scores, j, p);
        }
        scores.store(wTile);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        attendOp.run(wTile, vTile, attended);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }

      // E4M3(P * V) as codes, token-major: [token][head * 32 + channel].
      _Pragma("clang loop unroll(full)")
      for (ushort j = 0; j < 4; ++j) {
        const auto index = attended.get_multidimensional_index(ushort(j * 4));
        const uint row = row0 + uint(index[1]);
        if (row < tokens) {
          *(device uint*)((device uchar*)output + row * heads * 32 + head * 32 + uint(index[0])) =
            dlss5_fp8_general_word(half4(float4(attended[j * 4], attended[j * 4 + 1], attended[j * 4 + 2], attended[j * 4 + 3])));
        }
      }
      """#

  static let singlePassSource = #"""
      threadgroup uint4 queries4[simdgroups * 32];
      threadgroup uint4 keys4[128];
      threadgroup uint4 values4[128];
      threadgroup half4 weights4[simdgroups * 256];
      threadgroup float R[simdgroups * 16];
      const uint tokens = params[0];
      const uint heads = params[1];
      constexpr uint rowsPerThreadgroup = simdgroups * 16;
      const uint queryTiles = (tokens + rowsPerThreadgroup - 1) / rowsPerThreadgroup;
      const uint head = threadgroup_position_in_grid.x / queryTiles;
      const uint simd = simdgroup_index_in_threadgroup;
      const ushort lane = thread_index_in_simdgroup;
      const uint tid = simd * 32 + lane;
      const uint row0 = (threadgroup_position_in_grid.x % queryTiles) * rowsPerThreadgroup + simd * 16;
      const device uchar* queryCodes = (const device uchar*)codes + head * tokens * 32;
      const device uchar* keyCodes = (const device uchar*)codes + (heads + head) * tokens * 32;
      const device uchar* valueCodes = (const device uchar*)codes + (2 * heads + head) * tokens * 32;
      threadgroup uchar* Q = (threadgroup uchar*)queries4 + simd * 512;
      threadgroup half* W = (threadgroup half*)weights4 + simd * 1024;

  """# + declarations + NeuralRenderingTensorSupport.runMacros + #"""
      Query8 qTile(Q, extents<int, 32, 16>(), array<int, 2>{1, 32});
      Keys8 kTile((threadgroup uchar*)keys4, extents<int, 32, 64>(), array<int, 2>{1, 32});
      Keys8 vTile((threadgroup uchar*)values4, extents<int, 32, 64>(), array<int, 2>{1, 32});
      Weights wTile(W, extents<int, 64, 16>(), array<int, 2>{1, 64});

      uint scoreKey[8];
      {
        auto scores = scoreOp.get_destination_cooperative_tensor<Query8, Keys8, half>();
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 8; ++j) {
          const auto index = scores.get_multidimensional_index(ushort(j * 4));
          scoreKey[j] = uint(index[0]);
        }
      }
      {
        const uint row = row0 + lane / 2;
        const uint offset = (lane % 2) * 16;
        *(threadgroup uint4*)(Q + (lane / 2) * 32 + offset) =
          row < tokens ? *(const device uint4*)(queryCodes + row * 32 + offset) : uint4(0u);
      }

      // One pass: unnormalised weights times the values, and each lane's
      // share (half a row) of the row totals, in float.
      float total = 0.0f;
      auto attended = attendOp.get_destination_cooperative_tensor<Weights, Keys8, float>();
      _Pragma("clang loop unroll(full)")
      for (ushort i = 0; i < 16; ++i) { attended[i] = 0.0f; }
      for (uint key0 = 0; key0 < tokens; key0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 128; i += simdgroups * 32) {
          const uint key = key0 + i / 2;
          const uint offset = (i % 2) * 16;
          const bool inside = key < tokens;
          keys4[i] = inside ? *(const device uint4*)(keyCodes + key * 32 + offset) : uint4(0u);
          values4[i] = inside ? *(const device uint4*)(valueCodes + key * 32 + offset) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto scores = scoreOp.get_destination_cooperative_tensor<Query8, Keys8, half>();
        scoreOp.run(qTile, kTile, scores);
        const bool partial = key0 + 64 > tokens;
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 8; ++j) {
          half4 w = dlss5_global_weights(RUN(scores, j));
          if (partial) {
            w = select(w, half4(0.0h), uint4(key0 + scoreKey[j]) + uint4(0u, 1u, 2u, 3u) >= uint4(tokens));
          }
          SET_RUN(scores, j, w);
        }
        scores.store(wTile);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        attendOp.run(wTile, vTile, attended);
        {
          const threadgroup half4* part = (const threadgroup half4*)(W + (lane / 2) * 64 + (lane % 2) * 32);
          float4 sum = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (uint i = 0; i < 8; ++i) { sum += float4(part[i]); }
          total += sum.x + sum.y + sum.z + sum.w;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      total += simd_shuffle_xor(total, ushort(1));
      if (lane % 2 == 0) { R[simd * 16 + lane / 2] = 1.0f / total; }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      _Pragma("clang loop unroll(full)")
      for (ushort j = 0; j < 4; ++j) {
        const auto index = attended.get_multidimensional_index(ushort(j * 4));
        const uint local = uint(index[1]);
        const uint row = row0 + local;
        if (row < tokens) {
          const float r = R[simd * 16 + local];
          *(device uint*)((device uchar*)output + row * heads * 32 + head * 32 + uint(index[0])) =
            dlss5_fp8_general_word(half4(r * float4(attended[j * 4], attended[j * 4 + 1], attended[j * 4 + 2], attended[j * 4 + 3])));
        }
      }
      """#

  /// `E4M3(P * V)` of every head as E4M3 codes `[1, tokens, heads * 32]`
  /// for published heads `[3, heads, tokens, 32]` (`canApply`).
  static func apply(_ codes: MLXArray, kernel: MLXFast.MLXFastKernel? = nil, simdgroups: Int? = nil) -> MLXArray {
    precondition(codes.ndim == 4 && codes.shape[0] == 3 && codes.shape[3] == 32 && codes.dtype == .uint8)
    let heads = codes.shape[1], tokens = codes.shape[2]
    let simdgroups = simdgroups ?? Self.simdgroups
    let queryTiles = (tokens + simdgroups * 16 - 1) / (simdgroups * 16)
    return (kernel ?? (singlePass ? Self.singlePassKernel : Self.kernel))(
      [codes, NeuralRenderingKernelParameters.array([UInt32(tokens), UInt32(heads)])],
      template: [("simdgroups", simdgroups)],
      grid: (heads * queryTiles * simdgroups * 32, 1, 1),
      threadGroup: (simdgroups * 32, 1, 1),
      outputShapes: [[1, tokens, heads * 32]],
      outputDTypes: [.uint8]
    )[0]
  }
}
