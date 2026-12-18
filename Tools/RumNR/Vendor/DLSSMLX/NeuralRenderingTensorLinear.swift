import Foundation
import MLX

/// A linear layer over rows with what follows it folded in, on the GPU's
/// Neural Accelerators (TensorOps `matmul2d`): `epilogue(x * W)` for
/// `x` `[rows, K]` and E4M3 weights `[K, N]`, one simdgroup per 32 rows and 32
/// output columns.
///
/// It replaces an MLX GEMM and the element-wise kernel after it with one
/// dispatch. In the wide low-resolution blocks (the 1024-channel global
/// blocks have 640 tokens in a 1088 x 1920 frame) the element-wise kernels
/// have almost nothing to compute, but every dispatch that depends on the
/// one before costs about 13 us on the GPU however small it is, and a global
/// block has ten of them.
///
/// The weights are E4M3 codes (`NeuralRenderingNativeE4M3.codes`): half the
/// bytes to read for every tile of rows. The left operand is half values or
/// E4M3 codes. A tile takes 32 rows like MLX's GEMM tiles, so the weights are
/// read as often as there, or 16 rows when 32 would leave the GPU short of
/// simdgroups (`tileRows`): a simdgroup works through its product at a fixed
/// rate, so a layer with few and large tiles is bounded by one tile's time.
/// When the rows are not a multiple of the tile the last tile starts one
/// tile before the end and recomputes some rows of the tile before it (the
/// same values, written twice).
enum NeuralRenderingTensorLinear {
  /// How the left operand is stored.
  enum Operand: String {
    /// Half values.
    case half
    /// E4M3 codes (uint8).
    case codes
  }

  enum Epilogue: String {
    /// The half result.
    case half
    /// E4M3 publication, as E4M3 codes (uint8): `e4m3RoundTrip`.
    case codes
    /// Quadratic gate and E4M3 publication, as E4M3 codes (uint8):
    /// `quadraticGatePublish`.
    case gateCodes
    /// `result + skip * cosine` in half (two roundings), published as E4M3
    /// when the `publish` parameter is set: `cosineResidual`.
    case residual
    /// A QKV projection's heads published for attention, as E4M3 codes in
    /// head-major layout `[3, heads, rows, 32]`: the vendor cosine
    /// normalisation of the queries (times the per-head `scale`) and keys,
    /// the E4M3 publication of all three (`vendorCosinePublish`,
    /// `e4m3RoundTrip`). Every 32-column tile is one head of q, k or v.
    case heads
  }

  /// What a global block needs to run its linear layers here, made once when
  /// the block is built: the four weight matrices as E4M3 codes and the
  /// attention scale already multiplied by the square root of the head width
  /// (one small dispatch per block and frame otherwise).
  struct GlobalBlock {
    let expansion: MLXArray
    let projection: MLXArray
    let qkv: MLXArray
    let attentionProjection: MLXArray
    let attentionScale: MLXArray

    /// `nil` when a weight is not exactly E4M3 or the kernels cannot run here.
    init?(
      expansionWeight: MLXArray, projectionWeight: MLXArray, qkvWeight: MLXArray,
      attentionProjectionWeight: MLXArray, attentionScale: MLXArray, headCount: Int
    ) {
      guard NeuralRenderingTensorLinear.isEnabled, NeuralRenderingTensorSupport.isEnabled,
        let expansion = NeuralRenderingNativeE4M3.codes(expansionWeight),
        let projection = NeuralRenderingNativeE4M3.codes(projectionWeight),
        let qkv = NeuralRenderingNativeE4M3.codes(qkvWeight),
        let attentionProjection = NeuralRenderingNativeE4M3.codes(attentionProjectionWeight)
      else { return nil }
      let channels = expansionWeight.shape[0], hidden = expansionWeight.shape[1]
      // The layouts are asked now, not while a frame's graph is being built.
      for tileRows in [16, 32] {
        guard NeuralRenderingTensorLinear.layoutIsSupported(.half, inputs: channels, tileRows: tileRows),
          NeuralRenderingTensorLinear.layoutIsSupported(.codes, inputs: hidden, tileRows: tileRows),
          NeuralRenderingTensorLinear.layoutIsSupported(.codes, inputs: channels, tileRows: tileRows)
        else { return nil }
      }
      self.expansion = expansion
      self.projection = projection
      self.qkv = qkv
      self.attentionProjection = attentionProjection
      let scaled = attentionScale * Float(channels / headCount).squareRoot()
      eval(scaled)
      self.attentionScale = scaled
    }
  }

  /// The same for a split block (512 channels): its six weight tensors as
  /// E4M3 codes.
  struct SplitBlock {
    let firstProjection: MLXArray
    let groupExpand: MLXArray
    let groupProject: MLXArray
    let feedForwardProjection: MLXArray
    let qkv: MLXArray
    let attentionProjection: MLXArray

    /// `nil` when a weight is not exactly E4M3 or the kernels cannot run here.
    init?(
      firstProjectionWeight: MLXArray, groupExpandWeight: MLXArray, groupProjectWeight: MLXArray,
      feedForwardProjectionWeight: MLXArray, qkvWeight: MLXArray, attentionProjectionWeight: MLXArray
    ) {
      guard NeuralRenderingTensorLinear.isEnabled, NeuralRenderingTensorSupport.isEnabled,
        let firstProjection = NeuralRenderingNativeE4M3.codes(firstProjectionWeight),
        let groupExpand = NeuralRenderingNativeE4M3.codes(groupExpandWeight),
        let groupProject = NeuralRenderingNativeE4M3.codes(groupProjectWeight),
        let feedForwardProjection = NeuralRenderingNativeE4M3.codes(feedForwardProjectionWeight),
        let qkv = NeuralRenderingNativeE4M3.codes(qkvWeight),
        let attentionProjection = NeuralRenderingNativeE4M3.codes(attentionProjectionWeight)
      else { return nil }
      let channels = firstProjectionWeight.shape[0]
      for tileRows in [16, 32] {
        guard NeuralRenderingTensorLinear.layoutIsSupported(.half, inputs: channels, tileRows: tileRows),
          NeuralRenderingTensorLinear.layoutIsSupported(.codes, inputs: channels, tileRows: tileRows)
        else { return nil }
      }
      guard NeuralRenderingTensorSplitGroupFeedForward.layoutIsSupported else { return nil }
      self.firstProjection = firstProjection
      self.groupExpand = groupExpand
      self.groupProject = groupProject
      self.feedForwardProjection = feedForwardProjection
      self.qkv = qkv
      self.attentionProjection = attentionProjection
    }
  }

  /// `DLSS5_TENSOR_LINEAR=0` keeps the GEMMs and the separate kernels (diagnostics).
  nonisolated(unsafe) static var isEnabled: Bool =
    NeuralRenderingTensorSupport.isSupported && NeuralRenderingNativeE4M3.isSupported
    && ProcessInfo.processInfo.environment["DLSS5_TENSOR_LINEAR"] != "0"

  private static func declarations(_ operand: Operand) -> String {
    let element = operand == .codes ? "metal_fp8_e4m3_format" : "half"
    return """
      // Extents are (columns, rows).
      using Left = tensor<device \(element), extents<int, inputs, tileRows>, tensor_inline>;
      using Columns8 = tensor<device metal_fp8_e4m3_format, extents<int, 32, inputs>, tensor_inline>;
      constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(tileRows, 32, inputs);
      mpp::tensor_ops::matmul2d<descriptor, execution_simdgroup> op;

      """
  }

  /// Rows per simdgroup: 32, or 16 when 32-row tiles would be too few to
  /// keep the GPU busy. Measured on an M5 Ultra with 1024 inputs or outputs:
  /// 640 tiles of 32 rows beat 1280 of 16 (0.129 against 0.142 ms for a global
  /// block's feed-forward), 256 tiles of 32 rows lose to 512 of 16 (0.102
  /// against 0.090 ms).
  static func tileRows(rowCount: Int, outputs: Int) -> Int {
    (rowCount + 31) / 32 * (outputs / 32) >= 512 ? 32 : 16
  }

  private struct LayoutKey: Hashable {
    let operand: Operand
    let inputs: Int
    let tileRows: Int
  }

  nonisolated(unsafe) private static var layouts: [LayoutKey: Bool] = [:]
  nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]
  private static let lock = NSLock()

  /// Whether the 32 x 32 result comes as runs of four for this operand and
  /// inner dimension (`NeuralRenderingTensorSupport.hasRunsOfFour`).
  static func layoutIsSupported(_ operand: Operand, inputs: Int, tileRows: Int) -> Bool {
    lock.lock()
    defer { lock.unlock() }
    let key = LayoutKey(operand: operand, inputs: inputs, tileRows: tileRows)
    if let known = layouts[key] { return known }
    let supported = NeuralRenderingTensorSupport.hasRunsOfFour(
      name: "dlss5_tensor_linear_layout_\(operand.rawValue)", declarations: declarations(operand),
      results: [
        .init(
          expression: "op.template get_destination_cooperative_tensor<Left, Columns8, half>()", capacity: tileRows,
          rows: tileRows, columns: 32)
      ],
      template: [("inputs", inputs), ("tileRows", tileRows)], header: NeuralRenderingNativeE4M3.wordMetalHeader)
    layouts[key] = supported
    return supported
  }

  /// Whether `apply` can take `x` (`[..., K]`, at least 32 rows) for these weights.
  static func canApply(_ x: MLXArray, operand: Operand, weightCodes: MLXArray) -> Bool {
    guard isEnabled, weightCodes.ndim == 2, weightCodes.dtype == .uint8 else { return false }
    let inputs = weightCodes.shape[0], outputs = weightCodes.shape[1]
    guard x.ndim >= 2, x.shape[x.ndim - 1] == inputs, inputs.isMultiple(of: 32), outputs.isMultiple(of: 32) else {
      return false
    }
    let rowCount = x.size / inputs
    guard x.dtype == (operand == .codes ? .uint8 : .float16), rowCount >= 32 else { return false }
    return layoutIsSupported(operand, inputs: inputs, tileRows: tileRows(rowCount: rowCount, outputs: outputs))
  }

  private static func epilogueSource(_ epilogue: Epilogue) -> String {
    switch epilogue {
    case .half:
      return "*(device half4*)(output + element) = RUN(out, j);"
    case .codes:
      return "*(device uint*)(output + element) = dlss5_fp8_general_word(RUN(out, j));"
    case .gateCodes:
      return #"""
        const half4 value = RUN(out, j);
                const half4 clamped = clamp(value, half4(-4.0h), half4(4.0h));
                const half4 linear = fma(abs(clamped), half4(-0.055908203125h), half4(0.447265625h));
                const half4 gate = fma(clamped, linear, half4(0.89453125h));
                *(device uint*)(output + element) = dlss5_fp8_general_word(value * gate);
        """#
    case .residual:
      return #"""
        const half4 scaled = *(const device half4*)(skip + element) * *(const device half4*)(cosine + column);
                half4 value = RUN(out, j) + scaled;
                if (params[1] != 0u) { value = mlxdlss_e4m3_general_x4(value); }
                *(device half4*)(output + element) = value;
        """#
    case .heads:
      // The whole tail is `headsTail`.
      return ""
    }
  }

  /// The end of the `.heads` variant. A tile is one head of q, k or v; the
  /// rows' squared norms are summed by one thread per row in the vendor's
  /// order (`vendorCosineNormalize32Kernel`) from the tile in threadgroup
  /// memory, then every thread normalises, scales and publishes its runs.
  private static let headsTail = """
      threadgroup half T[tileRows * 32];
      threadgroup half R[tileRows];
      using Tile = tensor<threadgroup half, extents<int, 32, tileRows>, tensor_inline>;
      Tile t(T, extents<int, 32, tileRows>(), array<int, 2>{1, 32});
      out.store(t);
      constexpr uint headCount = outputs / 96;
      const uint part = column0 / (headCount * 32);
      const uint head = (column0 % (headCount * 32)) / 32;
      const ushort lane = thread_index_in_simdgroup;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (part < 2 && lane < tileRows) {
        const threadgroup half* v = T + lane * 32;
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
        R[lane] = half(metal::fast::rsqrt(float(norm)));
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const half headScale = part == 0 ? half(scale[head]) : 1.0h;
      device uchar* destination = (device uchar*)output + (part * headCount + head) * rowCount * 32;
      _Pragma("clang loop unroll(full)")
      for (ushort j = 0; j < tileRows / 4; ++j) {
        const auto index = out.get_multidimensional_index(ushort(j * 4));
        const uint row = uint(index[1]);
        half4 value = RUN(out, j);
        if (part < 2) { value = value * R[row]; }
        if (part == 0) { value = value * headScale; }
        *(device uint*)(destination + (row0 + row) * 32 + uint(index[0])) = dlss5_fp8_general_word(value);
      }
      """

  /// The kernel source of a variant.
  static func source(_ operand: Operand, _ epilogue: Epilogue) -> String {
    let pointer = operand == .codes ? "(device uchar*)input" : "(device half*)input"
    let product = """
      // One simdgroup per `tileRows` rows and 32 output columns; the last
      // tile of rows starts one tile before the end.
      const uint tile = thread_position_in_grid.x / 32;
      constexpr uint columnTiles = outputs / 32;
      const uint rowCount = params[0];
      const uint row0 = min((tile / columnTiles) * uint(tileRows), rowCount - uint(tileRows));
      const uint column0 = (tile % columnTiles) * 32;

      """ + declarations(operand) + NeuralRenderingTensorSupport.runMacros + """
      Left a(\(pointer) + row0 * inputs, extents<int, inputs, tileRows>(), array<int, 2>{1, int(inputs)});
      Columns8 w((device uchar*)weight + column0, extents<int, 32, inputs>(), array<int, 2>{1, int(outputs)});
      auto out = op.template get_destination_cooperative_tensor<Left, Columns8, half>();
      op.run(a, w, out);

      """
    if epilogue == .heads { return product + headsTail }
    return product + """
      // A thread holds `tileRows / 4` runs of four consecutive columns of one row.
      _Pragma("clang loop unroll(full)")
      for (ushort j = 0; j < tileRows / 4; ++j) {
        const auto index = out.get_multidimensional_index(ushort(j * 4));
        const uint column = column0 + uint(index[0]);
        const uint element = (row0 + uint(index[1])) * outputs + column;
        \(epilogueSource(epilogue))
      }
      """
  }

  private static func kernel(_ operand: Operand, _ epilogue: Epilogue) -> MLXFast.MLXFastKernel {
    lock.lock()
    defer { lock.unlock() }
    let name = "dlss5_tensor_linear_\(operand.rawValue)_\(epilogue.rawValue)"
    if let kernel = kernels[name] { return kernel }
    let kernel = MLXFast.metalKernel(
      name: name,
      inputNames: ["input", "weight"] + (epilogue == .residual ? ["skip", "cosine"] : [])
        + (epilogue == .heads ? ["scale"] : []) + ["params"],
      outputNames: ["output"],
      source: source(operand, epilogue),
      header: NeuralRenderingTensorSupport.header + NeuralRenderingNativeE4M3.wordMetalHeader
    )
    kernels[name] = kernel
    return kernel
  }

  /// `epilogue(x * W)` with the shape of `x` except for the last dimension
  /// (`canApply`). `.residual` needs `skip` (half, the output's shape) and
  /// `cosine` (`[N]`); `.codes` and `.gateCodes` return uint8; `.heads`
  /// needs the query `scale` (`[N / 96]`) and returns uint8 `[3, N / 96, rows, 32]`.
  static func apply(
    _ x: MLXArray, operand: Operand, weightCodes: MLXArray, epilogue: Epilogue, skip: MLXArray? = nil,
    cosine: MLXArray? = nil, publish: Bool = false, tileRows: Int? = nil, scale: MLXArray? = nil
  ) -> MLXArray {
    let inputs = weightCodes.shape[0], outputs = weightCodes.shape[1]
    precondition(x.shape[x.ndim - 1] == inputs && weightCodes.dtype == .uint8)
    precondition(x.dtype == (operand == .codes ? .uint8 : .float16))
    let rowCount = x.size / inputs
    precondition(rowCount >= 32)
    var outputShape = Array(x.shape.dropLast()) + [outputs]
    var arrays = [x, weightCodes]
    if epilogue == .residual {
      guard let skip, let cosine else { preconditionFailure("the residual epilogue needs skip and cosine") }
      precondition(skip.shape == outputShape && skip.dtype == .float16 && cosine.shape == [outputs])
      arrays += [skip, cosine.asType(.float16)]
    }
    if epilogue == .heads {
      precondition(outputs.isMultiple(of: 96))
      guard let scale else { preconditionFailure("the heads epilogue needs the query scale") }
      precondition(scale.shape == [outputs / 96])
      arrays.append(scale.asType(.float16))
      outputShape = [3, outputs / 96, rowCount, 32]
    }
    arrays.append(NeuralRenderingKernelParameters.array([UInt32(rowCount), publish ? 1 : 0]))
    let tileRows = tileRows ?? Self.tileRows(rowCount: rowCount, outputs: outputs)
    let tiles = (rowCount + tileRows - 1) / tileRows * (outputs / 32)
    return kernel(operand, epilogue)(
      arrays,
      template: [("inputs", inputs), ("outputs", outputs), ("tileRows", tileRows)],
      grid: (tiles * 32, 1, 1),
      threadGroup: (32, 1, 1),
      outputShapes: [outputShape],
      outputDTypes: [epilogue == .half || epilogue == .residual ? .float16 : .uint8]
    )[0]
  }
}
