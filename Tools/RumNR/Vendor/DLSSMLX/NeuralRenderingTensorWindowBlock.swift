import Foundation
import MLX

/// The single-head 32-channel window block of `NeuralRenderingFusedWindowBlock`
/// with every matrix product on the GPU's Neural Accelerators (TensorOps
/// `matmul2d`): FFN, cosine residual, QKV, vendor cosine normalisation,
/// attention with bias and the recovered bit-affine softmax, projection,
/// residual and E4M3 publication, one Metal kernel per 8x8 window, with the
/// same prologues (input adapter, upsample merge) and epilogues (publish and
/// pool, output head) folded in.
///
/// One threadgroup of four simdgroups owns a window; each simdgroup owns two
/// window rows (16 tokens) and runs its own `matmul2d` operations
/// (`execution_simdgroup`). Operands are tensors over threadgroup or device
/// memory; results are cooperative tensors that the threads post-process in
/// registers and store as whole tiles.
///
/// With the matrix products on the accelerators the kernel is limited by its
/// scalar work, so that is kept small: a thread handles its elements four at a
/// time (the hardware gives every thread runs of four consecutive columns of
/// one row), looks the position of each run up once, and rounds to E4M3 with
/// the GPU's FP8 conversion (`NeuralRenderingNativeE4M3`). `layoutIsSupported`
/// checks the runs on the device before the kernel is used.
///
/// Rounding points follow the per-operation chain: half results of float
/// accumulations, E4M3 publications, the two half roundings of each residual.
/// The two order-sensitive reductions are computed by one thread per token in
/// the recovered order: the squared norm of a query or key (the vendor's xor
/// reduction over fragment lanes) and the sequential half total of a softmax
/// row. What differs from the simdgroup-matrix kernel is the accumulation
/// inside each matrix product, which the accelerator defines; on an M5 Ultra
/// the block reproduces the per-operation MLX chain bit for bit
/// (`TensorOpsPrototypeTests`).
enum NeuralRenderingTensorWindowBlock {
  typealias Prologue = NeuralRenderingFusedWindowBlock.Prologue
  typealias Epilogue = NeuralRenderingFusedWindowBlock.Epilogue
  typealias Rows = NeuralRenderingFusedWindowBlock.Rows
  typealias Weights = NeuralRenderingFusedWindowBlock.Weights

  static let channels = 32
  static let windowSize = 8

  static var isSupported: Bool { NeuralRenderingTensorSupport.isSupported }

  /// `DLSS5_TENSOR_WINDOW_BLOCK=0` keeps the simdgroup-matrix kernel (diagnostics).
  nonisolated(unsafe) static var isEnabled: Bool =
    isSupported && ProcessInfo.processInfo.environment["DLSS5_TENSOR_WINDOW_BLOCK"] != "0" && layoutIsSupported

  /// How the block output leaves the kernel.
  enum StoreStyle: String {
    /// Every thread writes its own runs of four straight to device memory.
    case direct
    /// The tile goes to threadgroup memory first; every thread then copies
    /// half a token, 16 consecutive channels.
    case tile
  }

  /// `DLSS5_TENSOR_STORE=direct|tile` (diagnostics).
  nonisolated(unsafe) static var storeStyle: StoreStyle =
    ProcessInfo.processInfo.environment["DLSS5_TENSOR_STORE"].flatMap(StoreStyle.init(rawValue:)) ?? .tile

  private static var tensorHeader: String { NeuralRenderingTensorSupport.header }

  /// Tensor and operation types shared by the kernel and the layout probe.
  private static let declarations = #"""
      // Extents are (columns, rows).
      using Rows = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>;
      using Window = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>;
      using Weights = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>;
      using Matrix = tensor<device half, extents<int, 32, 32>, tensor_inline>;
      constexpr auto multiplyDescriptor = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32);
      constexpr auto accumulateDescriptor = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
      constexpr auto scoreDescriptor = mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true);
      constexpr auto attendDescriptor = mpp::tensor_ops::matmul2d_descriptor(16, 32, 64);
      mpp::tensor_ops::matmul2d<multiplyDescriptor, execution_simdgroup> multiplyOp;
      mpp::tensor_ops::matmul2d<accumulateDescriptor, execution_simdgroup> accumulateOp;
      mpp::tensor_ops::matmul2d<scoreDescriptor, execution_simdgroup> scoreOp;
      mpp::tensor_ops::matmul2d<attendDescriptor, execution_simdgroup> attendOp;

      """#

  /// Whether every thread holds its elements of the five result tensors as
  /// runs of four consecutive columns of one row, starting at a column that
  /// is a multiple of four, with every element valid and the same positions
  /// in the half and float forms. The kernel relies on it; the layout of a
  /// cooperative tensor is the hardware's choice, so it is asked once.
  static let layoutIsSupported: Bool = {
    guard isSupported else { return false }
    let probe = MLXFast.metalKernel(
      name: "dlss5_tensor_window_block_layout",
      inputNames: ["seed"],
      outputNames: ["output"],
      source: declarations + #"""
        auto a = multiplyOp.get_destination_cooperative_tensor<Rows, Matrix, half>();
        auto b = accumulateOp.get_destination_cooperative_tensor<Rows, Matrix, float>();
        auto c = scoreOp.get_destination_cooperative_tensor<Rows, Window, half>();
        auto d = attendOp.get_destination_cooperative_tensor<Weights, Window, half>();
        bool ok = a.get_capacity() == 16 && b.get_capacity() == 16 && c.get_capacity() == 32 && d.get_capacity() == 16;
        #define CHECK(t, capacity, rows, columns) \
          for (ushort i = 0; ok && i < capacity; ++i) { \
            const auto first = t.get_multidimensional_index(ushort(i & ~3)); \
            const auto index = t.get_multidimensional_index(i); \
            ok = t.is_valid_element(i) && first[0] % 4 == 0 && index[0] == first[0] + (i & 3) && index[1] == first[1] \
              && index[0] >= 0 && index[0] < columns && index[1] >= 0 && index[1] < rows; \
          }
        CHECK(a, 16, 16, 32) CHECK(b, 16, 16, 32) CHECK(c, 32, 16, 64) CHECK(d, 16, 16, 32)
        for (ushort i = 0; ok && i < 16; ++i) {
          const auto x = a.get_multidimensional_index(i);
          const auto y = b.get_multidimensional_index(i);
          const auto z = d.get_multidimensional_index(i);
          ok = x[0] == y[0] && x[1] == y[1] && x[0] == z[0] && x[1] == z[1];
        }
        output[thread_position_in_grid.x] = ok ? 1.0f : 0.0f;
        """#,
      header: tensorHeader
    )
    let result = probe(
      [MLXArray([Float(0)])], grid: (32, 1, 1), threadGroup: (32, 1, 1),
      outputShapes: [[32]], outputDTypes: [.float32])[0]
    return result.asArray(Float.self).allSatisfy { $0 == 1 }
  }()

  // MARK: The kernel source, in the pieces the variants are made of

  private static let preamble = #"""
      // Threadgroup memory, in halfs: the window's input X, feed-forward output
      // F, a scratch S (hidden chunk, raw q or k, then queries, then attended,
      // then the block output), normalised keys K, published values V (64 x 32
      // each), softmax weights and probabilities W (64 x 64) and one
      // reciprocal per token R.
      threadgroup half4 arena4[3600];
      threadgroup half* arena = (threadgroup half*)arena4;
      threadgroup half* X = arena;
      threadgroup half* F = arena + 2048;
      threadgroup half* S = arena + 4096;
      threadgroup half* K = arena + 6144;
      threadgroup half* V = arena + 8192;
      threadgroup half* W = arena + 10240;
      threadgroup half* R = arena + 14336;
      const ushort lane = thread_index_in_simdgroup;
      // Window tokens are numbered row * 8 + column; this simdgroup owns 16 of them.
      const uint token0 = uint(simdgroup_index_in_threadgroup) * 16;

      const uint height = params[0];
      const uint width = params[1];
      const uint padTop = params[2];
      const uint padLeft = params[3];
      const bool publish = params[4] != 0u;
      const uint windowsX = (width + padLeft + 7) / 8;
      const uint windowIndex = threadgroup_position_in_grid.x;
      const int rowY0 = int((windowIndex / windowsX) * 8) - int(padTop);
      const int colX0 = int((windowIndex % windowsX) * 8) - int(padLeft);
      const half scale = attentionScale[0];

  """# + declarations + #"""
      Rows xTile(X + token0 * 32, extents<int, 32, 16>(), array<int, 2>{1, 32});
      Rows fTile(F + token0 * 32, extents<int, 32, 16>(), array<int, 2>{1, 32});
      Rows sTile(S + token0 * 32, extents<int, 32, 16>(), array<int, 2>{1, 32});
      Rows kRows(K + token0 * 32, extents<int, 32, 16>(), array<int, 2>{1, 32});
      Rows vRows(V + token0 * 32, extents<int, 32, 16>(), array<int, 2>{1, 32});
      Window kTile(K, extents<int, 32, 64>(), array<int, 2>{1, 32});
      Window vTile(V, extents<int, 32, 64>(), array<int, 2>{1, 32});
      Weights wTile(W + token0 * 64, extents<int, 64, 16>(), array<int, 2>{1, 64});

      // A thread's elements of a result come in runs of four consecutive
      // columns of one row (`layoutIsSupported`): four runs of a 16 x 32
      // result, eight of the 16 x 64 scores. Their positions are asked once.
      #define RUN(t, j) half4(t[(j) * 4], t[(j) * 4 + 1], t[(j) * 4 + 2], t[(j) * 4 + 3])
      #define SET_RUN(t, j, v) { const half4 run_ = (v); t[(j) * 4] = run_.x; t[(j) * 4 + 1] = run_.y; t[(j) * 4 + 2] = run_.z; t[(j) * 4 + 3] = run_.w; }
      uint runToken[4], runChannel[4], scoreToken[8], scoreKey[8];
      {
        auto tile = multiplyOp.get_destination_cooperative_tensor<Rows, Matrix, half>();
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 4; ++j) {
          const auto index = tile.get_multidimensional_index(ushort(j * 4));
          runChannel[j] = uint(index[0]);
          runToken[j] = token0 + uint(index[1]);
        }
        auto scores = scoreOp.get_destination_cooperative_tensor<Rows, Window, half>();
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 8; ++j) {
          const auto index = scores.get_multidimensional_index(ushort(j * 4));
          scoreKey[j] = uint(index[0]);
          scoreToken[j] = token0 + uint(index[1]);
        }
      }
      // For the row-major copies in and out of device memory every thread
      // takes half a token, 16 consecutive channels.
      const uint copyToken = token0 + lane / 2;
      const uint copyChannel = (lane % 2) * 16;
      const int copyY = rowY0 + int(copyToken / 8);
      const int copyX = colX0 + int(copyToken % 8);
      const bool copyInside = copyY >= 0 && copyY < int(height) && copyX >= 0 && copyX < int(width);
      const uint copyPixel = copyInside ? uint(copyY) * width + uint(copyX) : 0u;


  """#

  private static let loadPrologue = #"""
      // Phase 0: this simdgroup's 16 tokens into X (zeros outside the image).
      {
        const device half4* source = (const device half4*)(input + copyPixel * 32 + copyChannel);
        threadgroup half4* destination = (threadgroup half4*)(X + copyToken * 32 + copyChannel);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 4; ++i) { destination[i] = copyInside ? source[i] : half4(0.0h); }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

  """#

  private static let adapterPrologue = #"""
      // Phase 0 (adapter): the 16-channel network input of this simdgroup's
      // tokens into the scratch (zeros outside the image), then X = input x
      // adapter [16, 32] on the accelerator, a half result like the MLX GEMM.
      // The 16 x 16 tile lies in the first half of this simdgroup's own
      // scratch rows: nothing synchronises the simdgroups before phase 2, so
      // no simdgroup may touch another one's rows until then.
      {
        const uint channel8 = (lane % 2) * 8;
        const device half4* source = (const device half4*)(input + copyPixel * 16 + channel8);
        threadgroup half4* destination =
          (threadgroup half4*)(S + token0 * 32 + (copyToken - token0) * 16 + channel8);
        destination[0] = copyInside ? source[0] : half4(0.0h);
        destination[1] = copyInside ? source[1] : half4(0.0h);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      {
        using Narrow = tensor<threadgroup half, extents<int, 16, 16>, tensor_inline>;
        using Adapter = tensor<device half, extents<int, 32, 16>, tensor_inline>;
        constexpr auto adapterDescriptor = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16);
        mpp::tensor_ops::matmul2d<adapterDescriptor, execution_simdgroup> adapterOp;
        Narrow raw(S + token0 * 32, extents<int, 16, 16>(), array<int, 2>{1, 16});
        Adapter weight((device half*)adapter, extents<int, 32, 16>(), array<int, 2>{1, 32});
        auto adapted = adapterOp.get_destination_cooperative_tensor<Narrow, Adapter, half>();
        adapterOp.run(raw, weight, adapted);
        adapted.store(xTile);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

  """#

  private static let mergePrologue = #"""
      // Phase 0 (merge): low[y / 2, x / 2] (* lowScale) + skip * skipScale in
      // half, E4M3-published when asked (zeros outside the image).
      {
        const uint lowWidth = params[5];
        const bool hasLowScale = (params[6] & 1u) != 0u;
        const bool publishMerged = (params[6] & 2u) != 0u;
        const uint lowPixel = copyInside ? uint(copyY / 2) * lowWidth + uint(copyX / 2) : 0u;
        const device half4* low4 = (const device half4*)(low + lowPixel * 32 + copyChannel);
        const device half4* skip4 = (const device half4*)(skip + copyPixel * 32 + copyChannel);
        const device half4* lowScale4 = (const device half4*)(lowScale + copyChannel);
        const device half4* skipScale4 = (const device half4*)(skipScale + copyChannel);
        threadgroup half4* destination = (threadgroup half4*)(X + copyToken * 32 + copyChannel);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 4; ++i) {
          half4 upsampled = low4[i];
          if (hasLowScale) { upsampled = upsampled * lowScale4[i]; }
          const half4 scaledSkip = skip4[i] * skipScale4[i];
          half4 value = upsampled + scaledSkip;
          if (publishMerged) { value = mlxdlss_e4m3_general_x4(value); }
          destination[i] = copyInside ? value : half4(0.0h);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

  """#

  /// Phases 1 to 3, and phase 4 up to the block output of one run.
  private static let body = #"""
      // @stage load

      // Phase 1: feed-forward. Per 32-wide hidden chunk: expansion, gate and
      // E4M3 in registers, then the projection accumulates the chunk in float.
      // Residual: F = branch + X * cos (two half roundings).
      {
        auto branch = accumulateOp.get_destination_cooperative_tensor<Rows, Matrix, float>();
        _Pragma("clang loop unroll(full)")
        for (ushort i = 0; i < 16; ++i) { branch[i] = 0.0f; }
        for (uint chunk = 0; chunk < 4; ++chunk) {
          Matrix e((device half*)expansion + chunk * 32, extents<int, 32, 32>(), array<int, 2>{1, 128});
          auto hidden = multiplyOp.get_destination_cooperative_tensor<Rows, Matrix, half>();
          multiplyOp.run(xTile, e, hidden);
          _Pragma("clang loop unroll(full)")
          for (ushort j = 0; j < 4; ++j) {
            const half4 value = RUN(hidden, j);
            const half4 clamped = clamp(value, half4(-4.0h), half4(4.0h));
            const half4 linear = fma(abs(clamped), half4(-0.055908203125h), half4(0.447265625h));
            const half4 gate = fma(clamped, linear, half4(0.89453125h));
            SET_RUN(hidden, j, mlxdlss_e4m3_general_x4(value * gate));
          }
          hidden.store(sTile);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          Matrix p((device half*)projection + chunk * 1024, extents<int, 32, 32>(), array<int, 2>{1, 32});
          accumulateOp.run(sTile, p, branch);
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 4; ++j) {
          const uint element = runToken[j] * 32 + runChannel[j];
          const half4 skip = *(const threadgroup half4*)(X + element) * *(const device half4*)(feedForwardCosine + runChannel[j]);
          *(threadgroup half4*)(F + element) = half4(float4(branch[j * 4], branch[j * 4 + 1], branch[j * 4 + 2], branch[j * 4 + 3])) + skip;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      // @stage feedForward

      // Phase 2: QKV projection (float accumulation, half result), keys first
      // and queries last so that the scratch ends up holding the queries.
      // Vendor cosine normalisation of q (scaled) and k, E4M3 of all three.
      // A token's squared norm is summed by one thread in the vendor's order:
      // per column c of the first eight, (x[c]^2 + x[8+c]^2) + (x[16+c]^2 +
      // x[24+c]^2) with the fused multiply-adds of the simdgroup-matrix kernel,
      // then ((c0 + c4) + (c2 + c6)) + ((c1 + c5) + (c3 + c7)).
      for (uint step = 0; step < 3; ++step) {
        const uint part = step == 0 ? 1u : (step == 1 ? 2u : 0u);
        Matrix weight((device half*)qkvWeight + part * 32, extents<int, 32, 32>(), array<int, 2>{1, 96});
        auto projected = multiplyOp.get_destination_cooperative_tensor<Rows, Matrix, half>();
        multiplyOp.run(fTile, weight, projected);
        if (part == 2) {
          _Pragma("clang loop unroll(full)")
          for (ushort j = 0; j < 4; ++j) { SET_RUN(projected, j, mlxdlss_e4m3_general_x4(RUN(projected, j))); }
          projected.store(vRows);
        } else {
          projected.store(sTile);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          // @begin norms
          if (lane < 16) {
            const threadgroup half* v = S + (token0 + lane) * 32;
            half partial[8];
            _Pragma("clang loop unroll(full)")
            for (uint c = 0; c < 8; ++c) {
              const half first = fma(v[8 + c], v[8 + c], v[c] * v[c]);
              const half second = fma(v[24 + c], v[24 + c], v[16 + c] * v[16 + c]);
              partial[c] = first + second;
            }
            const half even = (partial[0] + partial[4]) + (partial[2] + partial[6]);
            const half odd = (partial[1] + partial[5]) + (partial[3] + partial[7]);
            const half norm = max(even + odd, half(0.00006198883056640625));
            R[token0 + lane] = half(metal::fast::rsqrt(float(norm)));
          }
          // @end norms
          simdgroup_barrier(mem_flags::mem_threadgroup);
          _Pragma("clang loop unroll(full)")
          for (ushort j = 0; j < 4; ++j) {
            half4 normalized = RUN(projected, j) * R[runToken[j]];
            if (part == 0) { normalized *= scale; }
            SET_RUN(projected, j, mlxdlss_e4m3_general_x4(normalized));
          }
          if (part == 0) { projected.store(sTile); } else { projected.store(kRows); }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // @stage qkv

      // Phase 3: scores = q * transpose(k) (float accumulation), bias, the
      // bit-affine softmax weights, the sequential half total of each query
      // row summed by one thread per row, E4M3 probabilities, attended =
      // E4M3(P * v). (This source reaches the compiler as ASCII.)
      {
        auto scores = scoreOp.get_destination_cooperative_tensor<Rows, Window, half>();
        scoreOp.run(sTile, kTile, scores);
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 8; ++j) {
          const half4 score = RUN(scores, j) + *(const device half4*)(attentionBias + scoreToken[j] * 64 + scoreKey[j]);
          half4 affine = fma(score, half4(0.044921875h), half4(1.30078125h));
          affine = clamp(affine, half4(1.03125h), half4(1.5693359375h));
          // The vendor's (packed << 5) + 0x7FF88000 on a half pair: within the
          // clamp range (bits 0x3C20..0x3E47) the low half always carries one
          // into the high half and shifts 7 into it, so each half becomes
          // (bits << 5) ^ 0x8000. Kept as 32-bit words: the same thing on
          // 16-bit integer vectors took a fifth of this kernel on an M5 Ultra.
          SET_RUN(scores, j, as_type<half4>(uint2((as_type<uint2>(affine) << uint2(5u)) + uint2(0x7FF88000u))));
        }
        scores.store(wTile);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // @begin totals
        if (lane < 16) {
          const threadgroup half4* row4 = (const threadgroup half4*)(W + (token0 + lane) * 64);
          half total = 0.0h;
          _Pragma("clang loop unroll(full)")
          for (uint i = 0; i < 16; ++i) {
            const half4 w = row4[i];
            total += w.x;
            total += w.y;
            total += w.z;
            total += w.w;
          }
          R[token0 + lane] = half(1.0f / float(total));
        }
        // @end totals
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // The weights lie in [2^-14, 9.75] and the total is at least the
        // largest of them, so the probabilities are non-negative and at most
        // about 1: no NaN, nothing to saturate.
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 8; ++j) { SET_RUN(scores, j, mlxdlss_e4m3_x4(RUN(scores, j) * R[scoreToken[j]])); }
        scores.store(wTile);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      // @stage probabilities
      {
        // P * v stays within 64 * 1.125 * 448 and cannot be NaN.
        auto attended = attendOp.get_destination_cooperative_tensor<Weights, Window, half>();
        attendOp.run(wTile, vTile, attended);
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 4; ++j) { SET_RUN(attended, j, mlxdlss_e4m3_x4(RUN(attended, j))); }
        attended.store(sTile);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      // @stage attended

      // Phase 4: output projection (float accumulation, half result) and the
      // residual with the feed-forward output.
      {
        Matrix weight((device half*)attentionProjection, extents<int, 32, 32>(), array<int, 2>{1, 32});
        auto projected = multiplyOp.get_destination_cooperative_tensor<Rows, Matrix, half>();
        multiplyOp.run(sTile, weight, projected);
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 4; ++j) {
          const uint token = runToken[j];
          const half4 skip = *(const threadgroup half4*)(F + token * 32 + runChannel[j])
            * *(const device half4*)(attentionCosine + runChannel[j]);
          half4 value = RUN(projected, j) + skip;

  """#

  /// The end of phase 4 that writes each run of the block output straight to
  /// device memory, published when asked.
  private static let directStoreTail = #"""
          if (publish) { value = mlxdlss_e4m3_general_x4(value); }
          const int y = rowY0 + int(token / 8);
          const int x = colX0 + int(token % 8);
          if (y >= 0 && y < int(height) && x >= 0 && x < int(width)) {
            *(device half4*)(output + (uint(y) * width + uint(x)) * 32 + runChannel[j]) = value;
          }
        }
      }

  """#

  /// The end of phase 4 that leaves the unpublished block output of this
  /// simdgroup's 16 tokens in the scratch S, for an epilogue that reads it.
  private static let keepTail = #"""
          SET_RUN(projected, j, value);
        }
        projected.store(sTile);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

  """#

  private static let tileStoreEpilogue = #"""
      // Store: half a token per thread from the scratch, published when asked.
      if (copyInside) {
        const threadgroup half4* source = (const threadgroup half4*)(S + copyToken * 32 + copyChannel);
        device half4* destination = (device half4*)(output + copyPixel * 32 + copyChannel);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 4; ++i) {
          destination[i] = publish ? mlxdlss_e4m3_general_x4(source[i]) : source[i];
        }
      }

  """#

  private static let poolEpilogue = #"""
      // Pool epilogue (window origins and image extents even): the published
      // output when asked, half a token per thread; then the published 2 x 2
      // mean of the unpublished output in MLX's float16 order (row-major half
      // sums, then x 0.25). This simdgroup owns both window rows of one row
      // of 2 x 2 groups: every thread pools four channels of one output token.
      if (params[7] != 0u && copyInside) {
        const threadgroup half4* source = (const threadgroup half4*)(S + copyToken * 32 + copyChannel);
        device half4* destination = (device half4*)(output + copyPixel * 32 + copyChannel);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 4; ++i) { destination[i] = mlxdlss_e4m3_general_x4(source[i]); }
      }
      {
        const uint pooledX = lane / 8;
        const uint channel = (lane % 8) * 4;
        const int sourceY = rowY0 + int(token0 / 8);
        const int sourceX = colX0 + int(pooledX * 2);
        if (sourceY >= 0 && sourceY < int(height) && sourceX >= 0 && sourceX < int(width)) {
          const threadgroup half* base = S + (token0 + pooledX * 2) * 32 + channel;
          half4 sum = *(const threadgroup half4*)base;
          sum = sum + *(const threadgroup half4*)(base + 32);
          sum = sum + *(const threadgroup half4*)(base + 8 * 32);
          sum = sum + *(const threadgroup half4*)(base + 9 * 32);
          sum = sum * 0.25h;
          *(device half4*)(pooled + (uint(sourceY / 2) * (width / 2) + uint(sourceX / 2)) * 32 + channel) =
            mlxdlss_e4m3_general_x4(sum);
        }
      }

  """#

  private static let headEpilogue = #"""
      // Head epilogue: features x head [32, 8] on the accelerator (a half
      // result like the MLX GEMM) into this simdgroup's own, by now dead,
      // input rows, then output = columns 0..3 + columns 4..7, one thread per
      // token.
      {
        using Narrow = tensor<threadgroup half, extents<int, 8, 16>, tensor_inline>;
        using Head = tensor<device half, extents<int, 8, 32>, tensor_inline>;
        constexpr auto headDescriptor = mpp::tensor_ops::matmul2d_descriptor(16, 8, 32);
        mpp::tensor_ops::matmul2d<headDescriptor, execution_simdgroup> headOp;
        Head weight((device half*)headWeight, extents<int, 8, 32>(), array<int, 2>{1, 8});
        Narrow result(X + token0 * 32, extents<int, 8, 16>(), array<int, 2>{1, 8});
        auto projected = headOp.get_destination_cooperative_tensor<Rows, Head, half>();
        headOp.run(sTile, weight, projected);
        projected.store(result);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16) {
          const uint token = token0 + lane;
          const int y = rowY0 + int(token / 8);
          const int x = colX0 + int(token % 8);
          if (y >= 0 && y < int(height) && x >= 0 && x < int(width)) {
            const threadgroup half4* pair = (const threadgroup half4*)(X + token0 * 32 + lane * 8);
            *(device half4*)(output + (uint(y) * width + uint(x)) * 4) = pair[0] + pair[1];
          }
        }
      }

  """#

  /// The full-resolution skip (block 0's published output, which the post
  /// block merges) as E4M3 codes, one byte a value instead of a half: the same
  /// values (published values are E4M3 already) and half the memory traffic
  /// of the two full-resolution kernels. `DLSS5_COMPACT_SKIP=0` keeps halfs.
  nonisolated(unsafe) static var compactSkip: Bool =
    NeuralRenderingNativeE4M3.isSupported && ProcessInfo.processInfo.environment["DLSS5_COMPACT_SKIP"] != "0"

  private static let halfSkipRead = "const device half4* skip4 = (const device half4*)(skip + copyPixel * 32 + copyChannel);"
  private static let codeSkipRead = "const device uint* skipWords = (const device uint*)(skip + copyPixel * 32 + copyChannel);"
  private static let halfSkipUse = "const half4 scaledSkip = skip4[i] * skipScale4[i];"
  private static let codeSkipUse = "const half4 scaledSkip = dlss5_fp8_unpack(skipWords[i]) * skipScale4[i];"
  private static let halfFullWrite = """
        device half4* destination = (device half4*)(output + copyPixel * 32 + copyChannel);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 4; ++i) { destination[i] = mlxdlss_e4m3_general_x4(source[i]); }
  """
  private static let codeFullWrite = """
        device uint* destination = (device uint*)(output + copyPixel * 32 + copyChannel);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 4; ++i) { destination[i] = dlss5_fp8_general_word(source[i]); }
  """

  private static func replacingOnce(_ text: String, _ target: String, with replacement: String) -> String {
    precondition(text.components(separatedBy: target).count == 2, "tensor window block codes variant: anchor not unique")
    return text.replacingOccurrences(of: target, with: replacement)
  }

  /// The kernel source of a variant; `codes`: the merge reads the skip as
  /// E4M3 codes, the pool writes the published full output as E4M3 codes.
  static func source(
    _ prologue: Prologue, _ epilogue: Epilogue, storeStyle: StoreStyle = storeStyle, codes: Bool = false
  ) -> String {
    var head: String
    switch prologue {
    case .load: head = loadPrologue
    case .adapter: head = adapterPrologue
    case .merge: head = mergePrologue
    }
    var tail: String
    switch epilogue {
    case .store: tail = storeStyle == .direct ? directStoreTail : keepTail + tileStoreEpilogue
    case .pool: tail = keepTail + poolEpilogue
    case .head: tail = keepTail + headEpilogue
    }
    if codes, prologue == .merge {
      head = replacingOnce(replacingOnce(head, halfSkipRead, with: codeSkipRead), halfSkipUse, with: codeSkipUse)
    }
    if codes, epilogue == .pool { tail = replacingOnce(tail, halfFullWrite, with: codeFullWrite) }
    return preamble + head + body + tail
  }

  /// The plain block: load, block, store.
  static var source: String { source(.load, .store) }

  private static let weightInputNames = [
    "expansion", "projection", "feedForwardCosine", "qkvWeight", "attentionScale", "attentionBias",
    "attentionProjection", "attentionCosine",
  ]

  /// Builds a variant kernel from `source` (changed copies of it in the timing probes).
  static func makeKernel(
    _ prologue: Prologue = .load, _ epilogue: Epilogue = .store, name: String, source: String,
    e4m3Header: String = NeuralRenderingNativeE4M3.vectorMetalHeader
  ) -> MLXFast.MLXFastKernel {
    let inputs: [String]
    switch prologue {
    case .load: inputs = ["input"]
    case .adapter: inputs = ["input", "adapter"]
    case .merge: inputs = ["low", "skip", "lowScale", "skipScale"]
    }
    return MLXFast.metalKernel(
      name: name,
      inputNames: inputs + weightInputNames + (epilogue == .head ? ["headWeight"] : []) + ["params"],
      outputNames: epilogue == .pool ? ["output", "pooled"] : ["output"],
      source: source,
      header: tensorHeader + e4m3Header
    )
  }

  private struct VariantKey: Hashable {
    let prologue: Prologue
    let epilogue: Epilogue
    let codes: Bool
  }

  nonisolated(unsafe) private static var variantKernels: [VariantKey: MLXFast.MLXFastKernel] = [:]
  private static let variantLock = NSLock()

  private static func variantKernel(_ prologue: Prologue, _ epilogue: Epilogue, codes: Bool = false) -> MLXFast.MLXFastKernel {
    variantLock.lock()
    defer { variantLock.unlock() }
    let key = VariantKey(prologue: prologue, epilogue: epilogue, codes: codes)
    if let kernel = variantKernels[key] { return kernel }
    let kernel = makeKernel(
      prologue, epilogue, name: "dlss5_tensor_window_block_1h32_\(prologue)_\(epilogue)\(codes ? "_codes" : "")",
      source: source(prologue, epilogue, codes: codes),
      e4m3Header: codes ? NeuralRenderingNativeE4M3.wordMetalHeader : NeuralRenderingNativeE4M3.vectorMetalHeader)
    variantKernels[key] = kernel
    return kernel
  }

  /// A single-head window block with its glue: the contract of
  /// `NeuralRenderingFusedWindowBlock.applyVariant`.
  static func applyVariant(
    _ rows: Rows, weights: Weights, windowOrigin: NeuralRenderingWindowOrigin, epilogue: Epilogue,
    publish: Bool, headWeight: MLXArray? = nil, kernel: MLXFast.MLXFastKernel? = nil, fullCodes: Bool = false
  ) -> [MLXArray] {
    let half = { (array: MLXArray) in array.asType(.float16) }
    var codes = fullCodes && epilogue == .pool && publish && compactSkip
    let prologue: Prologue
    let rowInputs: [MLXArray]
    let height: Int, width: Int
    var lowWidth = 0, mergeFlags = 0
    switch rows {
    case .input(let input):
      precondition(input.ndim == 4 && input.shape[0] == 1 && input.shape[3] == channels && input.dtype == .float16)
      prologue = .load
      rowInputs = [input]
      (height, width) = (input.shape[1], input.shape[2])
    case .adapter(let input, let weight):
      precondition(input.ndim == 4 && input.shape[0] == 1 && input.shape[3] == 16 && input.dtype == .float16)
      precondition(weight.shape == [16, channels])
      prologue = .adapter
      rowInputs = [input, half(weight)]
      (height, width) = (input.shape[1], input.shape[2])
    case .merge(let low, let skip, let lowScale, let skipScale, let publishMerged):
      precondition(low.ndim == 4 && skip.ndim == 4 && low.shape[0] == 1 && skip.shape[0] == 1)
      precondition(low.dtype == .float16 && (skip.dtype == .float16 || (skip.dtype == .uint8 && compactSkip)))
      codes = skip.dtype == .uint8
      precondition(low.shape[3] == channels && skip.shape[3] == channels && skipScale.shape == [channels])
      precondition(low.shape[1] * 2 >= skip.shape[1] && low.shape[2] * 2 >= skip.shape[2])
      prologue = .merge
      rowInputs = [low, skip, half(lowScale ?? skipScale), half(skipScale)]
      (height, width) = (skip.shape[1], skip.shape[2])
      lowWidth = low.shape[2]
      mergeFlags = (lowScale != nil ? 1 : 0) | (publishMerged ? 2 : 0)
    }
    let padTop = -windowOrigin.y, padLeft = -windowOrigin.x
    precondition(padTop >= 0 && padLeft >= 0)
    if epilogue == .pool {
      precondition(height.isMultiple(of: 2) && width.isMultiple(of: 2) && padTop.isMultiple(of: 2) && padLeft.isMultiple(of: 2))
    }
    if epilogue == .head { precondition(headWeight?.shape == [channels, 8]) }
    let windowCount = ((height + padTop + windowSize - 1) / windowSize) * ((width + padLeft + windowSize - 1) / windowSize)
    let params = NeuralRenderingKernelParameters.array([
      UInt32(height), UInt32(width), UInt32(padTop), UInt32(padLeft), publish && epilogue == .store ? 1 : 0,
      UInt32(lowWidth), UInt32(mergeFlags), publish && epilogue == .pool ? 1 : 0,
    ])
    let outputShapes: [[Int]]
    switch epilogue {
    case .store: outputShapes = [[1, height, width, channels]]
    case .pool: outputShapes = [publish ? [1, height, width, channels] : [1], [1, height / 2, width / 2, channels]]
    case .head: outputShapes = [[1, height, width, 4]]
    }
    let outputs = (kernel ?? variantKernel(prologue, epilogue, codes: codes))(
      rowInputs + weights.kernelInputs + (headWeight.map { [half($0)] } ?? []) + [params],
      grid: (windowCount * 128, 1, 1),
      threadGroup: (128, 1, 1),
      outputShapes: outputShapes,
      outputDTypes: outputShapes.enumerated().map { index, _ in
        codes && epilogue == .pool && index == 0 ? DType.uint8 : DType.float16
      }
    )
    return epilogue == .pool ? [outputs[1], outputs[0]] : outputs
  }

  /// Whole window block for a `[1, H, W, 32]` half-precision input: the same
  /// contract as `NeuralRenderingFusedWindowBlock.apply`.
  static func apply(
    _ input: MLXArray,
    expansionWeight: MLXArray,
    feedForwardProjectionWeight: MLXArray,
    feedForwardCosine: MLXArray,
    qkvWeight: MLXArray,
    attentionScale: MLXArray,
    attentionBias: MLXArray,
    attentionProjectionWeight: MLXArray,
    attentionCosine: MLXArray,
    windowOrigin: NeuralRenderingWindowOrigin,
    publish: Bool,
    kernel: MLXFast.MLXFastKernel? = nil
  ) -> MLXArray {
    applyVariant(
      .input(input),
      weights: Weights(
        expansion: expansionWeight, feedForwardProjection: feedForwardProjectionWeight,
        feedForwardCosine: feedForwardCosine, qkv: qkvWeight, attentionScale: attentionScale,
        attentionBias: attentionBias, attentionProjection: attentionProjectionWeight,
        attentionCosine: attentionCosine),
      windowOrigin: windowOrigin, epilogue: .store, publish: publish, kernel: kernel)[0]
  }
}
