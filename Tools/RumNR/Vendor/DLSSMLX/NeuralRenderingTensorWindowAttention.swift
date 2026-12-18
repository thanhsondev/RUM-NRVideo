import Foundation
import MLX

/// The attention half of a multi-head window block on the GPU's Neural
/// Accelerators (TensorOps `matmul2d`), in two kernels: the contract of
/// `NeuralRenderingFusedWindowAttentionBlock.apply`,
/// `cosineResidual(input, windowAttention(input), cosine)`, published when
/// asked, on the published feed-forward output.
///
/// 1. `attended`: one threadgroup per (8x8 window, pair of heads), four
///    simdgroups of 16 tokens each. It loads the window as E4M3 codes into
///    threadgroup memory (the input is published, so the codes are exact and
///    a 256-channel window fits in 16 KB), and for each of its two heads runs
///    the QKV projection of that head, the vendor cosine normalisation, the
///    scores with bias, the bit-affine softmax and `E4M3(P * v)`, writing the
///    attended values as E4M3 codes in image layout.
/// 2. `residual`: one simdgroup per 16 rows and 32 output columns: the output
///    projection of the attended codes, the residual with the input and the
///    publication.
///
/// The activations that the network publishes are E4M3 values and so are the
/// weights of every large matrix; both go to `matmul2d` as FP8 tensors, the
/// network's own arithmetic. Rounding points are those of the per-operation
/// chain: half results of the matrix products, E4M3 publications, the vendor's
/// order for a token's squared norm, the sequential half total of a softmax
/// row, the two half roundings of the residual.
///
/// Why pairs of heads: a simdgroup gets through its products at a fixed rate
/// (`NeuralRenderingTensorBranchedFeedForward`), and the low-resolution widths
/// have few windows; with every head of a window in one threadgroup the GPU
/// stays idle while four simdgroups work through 40 products at 256 channels.
/// Two heads per threadgroup keeps the chain at ten products and the copies of
/// the window at one per pair.
enum NeuralRenderingTensorWindowAttention {
  static let supportedChannels: Set<Int> = [64, 128, 256]

  /// `DLSS5_TENSOR_ATTENTION=0` keeps the simdgroup-matrix kernels and the GEMMs (diagnostics).
  nonisolated(unsafe) static var isEnabled: Bool =
    NeuralRenderingTensorSupport.isSupported && NeuralRenderingNativeE4M3.isSupported
    && ProcessInfo.processInfo.environment["DLSS5_TENSOR_ATTENTION"] != "0"

  /// The two weight matrices as E4M3 codes, made once when the block is built.
  struct Codes {
    /// `[C, 3C]`
    let qkv: MLXArray
    /// `[C, C]`
    let projection: MLXArray

    /// `nil` when a weight is not exactly E4M3 or the GPU has no FP8 conversion.
    init?(qkvWeight: MLXArray, projectionWeight: MLXArray) {
      guard NeuralRenderingTensorWindowAttention.isEnabled,
        let qkv = NeuralRenderingNativeE4M3.codes(qkvWeight),
        let projection = NeuralRenderingNativeE4M3.codes(projectionWeight)
      else { return nil }
      self.qkv = qkv
      self.projection = projection
    }
  }

  private static let attendedDeclarations = #"""
      // Extents are (columns, rows).
      using FRows = tensor<threadgroup metal_fp8_e4m3_format, extents<int, channels, 16>, tensor_inline>;
      using Columns8 = tensor<device metal_fp8_e4m3_format, extents<int, 32, channels>, tensor_inline>;
      using Rows8 = tensor<threadgroup metal_fp8_e4m3_format, extents<int, 32, 16>, tensor_inline>;
      using Window8 = tensor<threadgroup metal_fp8_e4m3_format, extents<int, 32, 64>, tensor_inline>;
      using Raw = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>;
      using Weights = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>;
      constexpr auto wideDescriptor = mpp::tensor_ops::matmul2d_descriptor(16, 32, channels);
      constexpr auto scoreDescriptor = mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true);
      constexpr auto attendDescriptor = mpp::tensor_ops::matmul2d_descriptor(16, 32, 64);
      mpp::tensor_ops::matmul2d<wideDescriptor, execution_simdgroup> wideOp;
      mpp::tensor_ops::matmul2d<scoreDescriptor, execution_simdgroup> scoreOp;
      mpp::tensor_ops::matmul2d<attendDescriptor, execution_simdgroup> attendOp;

      """#

  private static let residualDeclarations = #"""
      using Left8 = tensor<device metal_fp8_e4m3_format, extents<int, channels, 16>, tensor_inline>;
      using Columns8 = tensor<device metal_fp8_e4m3_format, extents<int, 32, channels>, tensor_inline>;
      constexpr auto wideDescriptor = mpp::tensor_ops::matmul2d_descriptor(16, 32, channels);
      mpp::tensor_ops::matmul2d<wideDescriptor, execution_simdgroup> wideOp;

      """#

  nonisolated(unsafe) private static var layouts: [Int: Bool] = [:]
  private static let lock = NSLock()

  /// Whether the results of both kernels come as runs of four for this width
  /// (`NeuralRenderingTensorSupport.hasRunsOfFour`).
  static func layoutIsSupported(channels: Int) -> Bool {
    lock.lock()
    defer { lock.unlock() }
    if let known = layouts[channels] { return known }
    let header = NeuralRenderingNativeE4M3.wordMetalHeader
    let supported =
      NeuralRenderingTensorSupport.hasRunsOfFour(
        name: "dlss5_tensor_window_attention_layout", declarations: attendedDeclarations,
        results: [
          .init(expression: "wideOp.template get_destination_cooperative_tensor<FRows, Columns8, half>()", capacity: 16, rows: 16, columns: 32),
          .init(expression: "attendOp.get_destination_cooperative_tensor<Weights, Window8, half>()", capacity: 16, rows: 16, columns: 32),
          .init(expression: "scoreOp.get_destination_cooperative_tensor<Rows8, Window8, half>()", capacity: 32, rows: 16, columns: 64),
        ],
        template: [("channels", channels)], header: header)
      && NeuralRenderingTensorSupport.hasRunsOfFour(
        name: "dlss5_tensor_attention_residual_layout", declarations: residualDeclarations,
        results: [
          .init(expression: "wideOp.template get_destination_cooperative_tensor<Left8, Columns8, half>()", capacity: 16, rows: 16, columns: 32)
        ],
        template: [("channels", channels)], header: header)
    layouts[channels] = supported
    return supported
  }

  /// Whether `apply` can take this input.
  static func canApply(_ input: MLXArray) -> Bool {
    guard isEnabled, input.ndim == 4, input.shape[0] == 1, input.dtype == .float16 else { return false }
    let channels = input.shape[3]
    return supportedChannels.contains(channels) && (input.shape[1] * input.shape[2]).isMultiple(of: 16)
      && layoutIsSupported(channels: channels)
  }

  /// Heads one threadgroup takes in turn (it copies the window once for all
  /// of them). Two at every width: measured on an M5 Ultra inside a frame,
  /// one head per threadgroup was 0.116 / 0.095 / 0.103 ms at 64 / 128 / 256
  /// channels, two 0.105 / 0.091 / 0.098 ms, four 0.092 / 0.113 ms at 128 / 256.
  static func headsPerThreadgroup(channels: Int) -> Int { 2 }

  // MARK: 1. attended values

  private static let attendedKernel = makeAttendedKernel(name: "dlss5_tensor_window_attention", source: attendedSource)

  static func makeAttendedKernel(name: String, source: String) -> MLXFast.MLXFastKernel {
    MLXFast.metalKernel(
      name: name,
      inputNames: ["input", "qkvWeight", "attentionScale", "attentionBias", "params"],
      outputNames: ["attended"],
      source: source,
      header: NeuralRenderingTensorSupport.header + NeuralRenderingNativeE4M3.wordMetalHeader
    )
  }

  static let attendedSource = #"""
      constexpr uint heads = channels / 32;
      // Threadgroups per window: each takes `headsPerThreadgroup` heads in turn.
      constexpr uint pairs = heads / headsPerThreadgroup;
      // Threadgroup memory, in bytes: the window as E4M3 codes F8 (64 x C),
      // the current head's queries Q8, keys K8 and values V8 as codes
      // (64 x 32 each), then in halfs the softmax weights and probabilities W
      // (64 x 64; its rows also take a simdgroup's raw q or k for the norms)
      // and one reciprocal per token R.
      threadgroup half4 arena4[(64 * channels + 3 * 2048 + 2 * 4096 + 2 * 64) / 8];
      threadgroup uchar* F8 = (threadgroup uchar*)arena4;
      threadgroup uchar* Q8 = F8 + 64 * channels;
      threadgroup uchar* K8 = Q8 + 2048;
      threadgroup uchar* V8 = K8 + 2048;
      threadgroup half* W = (threadgroup half*)(V8 + 2048);
      threadgroup half* R = W + 4096;
      const ushort lane = thread_index_in_simdgroup;
      // Window tokens are numbered row * 8 + column; this simdgroup owns 16 of them.
      const uint token0 = uint(simdgroup_index_in_threadgroup) * 16;

      const uint height = params[0];
      const uint width = params[1];
      const uint padTop = params[2];
      const uint padLeft = params[3];
      const uint windowsX = (width + padLeft + 7) / 8;
      const uint windowIndex = threadgroup_position_in_grid.x / pairs;
      const uint pair = threadgroup_position_in_grid.x % pairs;
      const int rowY0 = int((windowIndex / windowsX) * 8) - int(padTop);
      const int colX0 = int((windowIndex % windowsX) * 8) - int(padLeft);

  """# + attendedDeclarations + NeuralRenderingTensorSupport.runMacros + #"""
      FRows fTile(F8 + token0 * channels, extents<int, channels, 16>(), array<int, 2>{1, int(channels)});
      Raw rawTile(W + token0 * 64, extents<int, 32, 16>(), array<int, 2>{1, 32});
      Rows8 qRows(Q8 + token0 * 32, extents<int, 32, 16>(), array<int, 2>{1, 32});
      Window8 kTile(K8, extents<int, 32, 64>(), array<int, 2>{1, 32});
      Window8 vTile(V8, extents<int, 32, 64>(), array<int, 2>{1, 32});
      Weights wTile(W + token0 * 64, extents<int, 64, 16>(), array<int, 2>{1, 64});

      // A thread's elements of a result are runs of four consecutive columns
      // of one row (`layoutIsSupported`); their positions are asked once.
      uint runToken[4], runChannel[4], runPixel[4], scoreToken[8], scoreKey[8];
      bool runInside[4];
      {
        auto tile = wideOp.template get_destination_cooperative_tensor<FRows, Columns8, half>();
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 4; ++j) {
          const auto index = tile.get_multidimensional_index(ushort(j * 4));
          runChannel[j] = uint(index[0]);
          runToken[j] = token0 + uint(index[1]);
          const int y = rowY0 + int(runToken[j] / 8);
          const int x = colX0 + int(runToken[j] % 8);
          runInside[j] = y >= 0 && y < int(height) && x >= 0 && x < int(width);
          runPixel[j] = runInside[j] ? uint(y) * width + uint(x) : 0u;
        }
        auto scores = scoreOp.get_destination_cooperative_tensor<Rows8, Window8, half>();
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 8; ++j) {
          const auto index = scores.get_multidimensional_index(ushort(j * 4));
          scoreKey[j] = uint(index[0]);
          scoreToken[j] = token0 + uint(index[1]);
        }
      }

      // The window as E4M3 codes (zeros outside the image, like the padded
      // GEMM input): every thread packs half a token.
      {
        const uint token = token0 + lane / 2;
        const uint channel0 = (lane % 2) * (channels / 2);
        const int y = rowY0 + int(token / 8);
        const int x = colX0 + int(token % 8);
        const bool inside = y >= 0 && y < int(height) && x >= 0 && x < int(width);
        const device half4* source =
          (const device half4*)(input + (inside ? uint(y) * width + uint(x) : 0u) * channels + channel0);
        threadgroup uint* destination = (threadgroup uint*)(F8 + token * channels + channel0);
        for (uint i = 0; i < channels / 8; ++i) { destination[i] = inside ? dlss5_fp8_word(source[i]) : 0u; }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      for (uint hh = 0; hh < headsPerThreadgroup; ++hh) {
        const uint head = pair * headsPerThreadgroup + hh;
        const half scale = attentionScale[head];
        // QKV projection of this head (half result), keys first and queries
        // last. Vendor cosine normalisation of q (scaled) and k, E4M3 of all
        // three. A token's squared norm is summed by one thread in the
        // vendor's order: per column c of the first eight, (x[c]^2 +
        // x[8+c]^2) + (x[16+c]^2 + x[24+c]^2) with the fused multiply-adds
        // of the simdgroup-matrix kernel, then ((c0 + c4) + (c2 + c6)) +
        // ((c1 + c5) + (c3 + c7)).
        for (uint step = 0; step < 3; ++step) {
          const uint part = step == 0 ? 1u : (step == 1 ? 2u : 0u);
          Columns8 weight((device uchar*)qkvWeight + part * channels + head * 32, extents<int, 32, channels>(), array<int, 2>{1, int(channels) * 3});
          auto projected = wideOp.template get_destination_cooperative_tensor<FRows, Columns8, half>();
          wideOp.run(fTile, weight, projected);
          if (part == 2) {
            _Pragma("clang loop unroll(full)")
            for (ushort j = 0; j < 4; ++j) {
              *(threadgroup uint*)(V8 + runToken[j] * 32 + runChannel[j]) = dlss5_fp8_general_word(RUN(projected, j));
            }
          } else {
            projected.store(rawTile);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 16) {
              const threadgroup half* v = W + token0 * 64 + lane * 32;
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
            simdgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup uchar* destination = part == 0 ? Q8 : K8;
            _Pragma("clang loop unroll(full)")
            for (ushort j = 0; j < 4; ++j) {
              half4 normalized = RUN(projected, j) * R[runToken[j]];
              if (part == 0) { normalized *= scale; }
              *(threadgroup uint*)(destination + runToken[j] * 32 + runChannel[j]) = dlss5_fp8_general_word(normalized);
            }
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // scores = q * transpose(k) (half result), bias, the bit-affine softmax
        // weights, the sequential half total of each query row summed by one
        // thread per row, E4M3 probabilities, attended = E4M3(P * v) as codes
        // in image layout.
        {
          auto scores = scoreOp.get_destination_cooperative_tensor<Rows8, Window8, half>();
          scoreOp.run(qRows, kTile, scores);
          _Pragma("clang loop unroll(full)")
          for (ushort j = 0; j < 8; ++j) {
            const half4 score = RUN(scores, j)
              + *(const device half4*)(attentionBias + (head * 64 + scoreToken[j]) * 64 + scoreKey[j]);
            half4 affine = fma(score, half4(0.044921875h), half4(1.30078125h));
            affine = clamp(affine, half4(1.03125h), half4(1.5693359375h));
            // The vendor's (packed << 5) + 0x7FF88000 on a half pair, as
            // 32-bit words (`NeuralRenderingTensorWindowBlock`).
            SET_RUN(scores, j, as_type<half4>(uint2((as_type<uint2>(affine) << uint2(5u)) + uint2(0x7FF88000u))));
          }
          scores.store(wTile);
          simdgroup_barrier(mem_flags::mem_threadgroup);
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
          simdgroup_barrier(mem_flags::mem_threadgroup);
          // Non-negative and at most about 1: no NaN, nothing to saturate.
          _Pragma("clang loop unroll(full)")
          for (ushort j = 0; j < 8; ++j) { SET_RUN(scores, j, mlxdlss_e4m3_x4(RUN(scores, j) * R[scoreToken[j]])); }
          scores.store(wTile);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
          // P * v stays within 64 * 1.125 * 448 and cannot be NaN.
          auto values = attendOp.get_destination_cooperative_tensor<Weights, Window8, half>();
          attendOp.run(wTile, vTile, values);
          _Pragma("clang loop unroll(full)")
          for (ushort j = 0; j < 4; ++j) {
            if (runInside[j]) {
              *(device uint*)(attended + runPixel[j] * channels + head * 32 + runChannel[j]) = dlss5_fp8_word(RUN(values, j));
            }
          }
        }
        // The next head overwrites the keys and values.
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      """#

  /// `E4M3(P * v)` of every head as E4M3 codes, `[1, H, W, C]` uint8.
  static func attended(
    _ input: MLXArray, qkvCodes: MLXArray, attentionScale: MLXArray, attentionBias: MLXArray,
    windowOrigin: NeuralRenderingWindowOrigin, kernel: MLXFast.MLXFastKernel? = nil,
    headsPerThreadgroup: Int? = nil
  ) -> MLXArray {
    precondition(input.ndim == 4 && input.shape[0] == 1 && input.dtype == .float16)
    let channels = input.shape[3]
    let headCount = channels / 32
    let headsPerThreadgroup = headsPerThreadgroup ?? Self.headsPerThreadgroup(channels: channels)
    precondition(supportedChannels.contains(channels) && headCount.isMultiple(of: headsPerThreadgroup))
    precondition(qkvCodes.shape == [channels, channels * 3] && qkvCodes.dtype == .uint8)
    precondition(attentionScale.shape == [headCount] && attentionBias.shape == [headCount, 64, 64])
    let height = input.shape[1], width = input.shape[2]
    let padTop = -windowOrigin.y, padLeft = -windowOrigin.x
    precondition(padTop >= 0 && padLeft >= 0)
    let windowCount = ((height + padTop + 7) / 8) * ((width + padLeft + 7) / 8)
    let params = NeuralRenderingKernelParameters.array([UInt32(height), UInt32(width), UInt32(padTop), UInt32(padLeft)])
    return (kernel ?? attendedKernel)(
      [
        input, qkvCodes, attentionScale.asType(.float16),
        attentionBias.asType(.float16).reshaped([headCount * 64 * 64]), params,
      ],
      template: [("channels", channels), ("headsPerThreadgroup", headsPerThreadgroup)],
      grid: (windowCount * (headCount / headsPerThreadgroup) * 128, 1, 1),
      threadGroup: (128, 1, 1),
      outputShapes: [input.shape],
      outputDTypes: [.uint8]
    )[0]
  }

  // MARK: 2. output projection, residual, publication

  private static let residualKernel = makeResidualKernel(name: "dlss5_tensor_attention_residual", source: residualSource)

  static func makeResidualKernel(name: String, source: String) -> MLXFast.MLXFastKernel {
    MLXFast.metalKernel(
      name: name,
      inputNames: ["attended", "projection", "skip", "cosine", "params"],
      outputNames: ["output"],
      source: source,
      header: NeuralRenderingTensorSupport.header + NeuralRenderingNativeE4M3.wordMetalHeader
    )
  }

  static let residualSource = #"""
      constexpr uint groups = channels / 32;
      // One simdgroup per 16 rows and 32 output columns.
      const uint tile = thread_position_in_grid.x / 32;
      const uint row0 = (tile / groups) * 16;
      const uint column0 = (tile % groups) * 32;
      const bool publish = params[0] != 0u;

  """# + residualDeclarations + NeuralRenderingTensorSupport.runMacros + #"""
      Left8 a((device uchar*)attended + row0 * channels, extents<int, channels, 16>(), array<int, 2>{1, int(channels)});
      Columns8 w((device uchar*)projection + column0, extents<int, 32, channels>(), array<int, 2>{1, int(channels)});
      auto out = wideOp.template get_destination_cooperative_tensor<Left8, Columns8, half>();
      wideOp.run(a, w, out);
      // Residual with the block's feed-forward output (two half roundings)
      // and the publication, four elements at a time.
      _Pragma("clang loop unroll(full)")
      for (ushort j = 0; j < 4; ++j) {
        const auto index = out.get_multidimensional_index(ushort(j * 4));
        const uint column = column0 + uint(index[0]);
        const uint element = (row0 + uint(index[1])) * channels + column;
        const half4 scaled = *(const device half4*)(skip + element) * *(const device half4*)(cosine + column);
        half4 value = RUN(out, j) + scaled;
        if (publish) { value = mlxdlss_e4m3_general_x4(value); }
        *(device half4*)(output + element) = value;
      }
      """#

  /// `attended * projection + skip * cosine`, published when asked.
  static func residual(
    attended: MLXArray, projectionCodes: MLXArray, skip: MLXArray, cosine: MLXArray, publish: Bool,
    kernel: MLXFast.MLXFastKernel? = nil
  ) -> MLXArray {
    let channels = skip.shape[skip.ndim - 1]
    precondition(attended.dtype == .uint8 && attended.shape == skip.shape && skip.dtype == .float16)
    precondition(projectionCodes.shape == [channels, channels] && projectionCodes.dtype == .uint8)
    precondition(cosine.shape == [channels])
    let rowCount = skip.size / channels
    precondition(rowCount.isMultiple(of: 16))
    let tiles = rowCount / 16 * (channels / 32)
    return (kernel ?? residualKernel)(
      [
        attended, projectionCodes, skip, cosine.asType(.float16),
        NeuralRenderingKernelParameters.array([publish ? UInt32(1) : UInt32(0)]),
      ],
      template: [("channels", channels)],
      grid: (tiles * 32, 1, 1),
      threadGroup: (32, 1, 1),
      outputShapes: [skip.shape],
      outputDTypes: [.float16]
    )[0]
  }

  /// `cosineResidual(input, windowAttention(input), cosine)`, E4M3-published
  /// when `publish`, for a `[1, H, W, channels]` half input (`canApply`).
  static func apply(
    _ input: MLXArray, codes: Codes, attentionScale: MLXArray, attentionBias: MLXArray, cosine: MLXArray,
    windowOrigin: NeuralRenderingWindowOrigin, publish: Bool
  ) -> MLXArray {
    let values = attended(
      input, qkvCodes: codes.qkv, attentionScale: attentionScale, attentionBias: attentionBias,
      windowOrigin: windowOrigin)
    return residual(attended: values, projectionCodes: codes.projection, skip: input, cosine: cosine, publish: publish)
  }
}
