import Foundation
import MLX

/// E4M3 rounding with the GPU's own FP8 conversion instead of integer bit
/// arithmetic on the half.
///
/// Metal 4.1 (macOS 27) has `pack` and `unpack` for the `metal_fp8_e4m3_format`
/// type: a half or float vector goes to E4M3 with round-to-nearest-even and
/// saturation, and comes back. One round trip is one E4M3 publication. The
/// kernels publish every activation, so this is the most frequent scalar
/// operation in the network: 352 times per token in a single-head window block,
/// 40% of that block's time with the bit-arithmetic form on an M5 Ultra.
///
/// The header declares the same names as `e4m3MetalHeaderText`
/// (`mlxdlss_e4m3`, `mlxdlss_e4m3_no_nan`, `mlxdlss_e4m3_nonnegative`), so a
/// kernel does not change. Its first line carries the marker that makes the
/// patched MLX compile the kernel as Metal 4.1 (`patches/mlx-dlss5.patch`).
/// `NativeE4M3Tests` compares it with the bit-arithmetic form for every half.
enum NeuralRenderingNativeE4M3 {
  enum Mode: String {
    /// The bit-arithmetic forms of `NeuralRenderingTransformerOperations`.
    case emulated
    /// `pack` / `unpack` on the GPU.
    case native
    /// No rounding at all: wrong results, for timing what the rounding costs.
    case identity
  }

  static let isSupported: Bool = {
    if #available(macOS 27, iOS 27, *) { return true }
    return false
  }()

  /// `DLSS5_E4M3=native|emulated|identity`. Emulated unless asked otherwise.
  nonisolated(unsafe) static var mode: Mode = {
    let requested = ProcessInfo.processInfo.environment["DLSS5_E4M3"].flatMap(Mode.init(rawValue:)) ?? .emulated
    return requested == .native && !isSupported ? .emulated : requested
  }()

  static let metalHeader = #"""
    // dlss5:metal41
    #include <metal_packed_numeric>
    // Four values to E4M3 and back with the GPU's FP8 conversion: round to
    // nearest even, saturating at 448.
    inline half4 mlxdlss_e4m3_x4(half4 value) {
      return unpack<half>(pack<metal_fp8_e4m3_format>(value));
    }
    inline half4 mlxdlss_e4m3_x4(float4 value) {
      return unpack<half>(pack<metal_fp8_e4m3_format>(value));
    }
    struct mlxdlss_e4m3 {
      // The conversion keeps a NaN; the bit-arithmetic form saturates it to
      // +448, so the general form does too. Every other half and float rounds
      // to the same value (`NativeE4M3Tests`).
      mlxdlss_e4m3(half value) { rounded = isnan(value) ? half(448.0) : mlxdlss_e4m3_x4(half4(value)).x; }
      mlxdlss_e4m3(float value) { rounded = isnan(value) ? half(448.0) : mlxdlss_e4m3_x4(float4(value)).x; }

      operator float() {
        return float(rounded);
      }

      half rounded;
    };
    inline half mlxdlss_e4m3_no_nan(half value) { return mlxdlss_e4m3_x4(half4(value)).x; }
    inline half mlxdlss_e4m3_nonnegative(half value) { return mlxdlss_e4m3_x4(half4(value)).x; }
    """#

  // MARK: four values at a time

  /// What a kernel written for four-wide rounding uses. The native conversion
  /// wherever the GPU has it, since it is the same function (`NativeE4M3Tests`)
  /// at a third of the cost; `DLSS5_E4M3` overrides it like `mode`.
  static let vectorMode: Mode = {
    if let requested = ProcessInfo.processInfo.environment["DLSS5_E4M3"].flatMap(Mode.init(rawValue:)) {
      return requested == .native && !isSupported ? .emulated : requested
    }
    return isSupported ? .native : .emulated
  }()

  static var vectorMetalHeader: String { vectorHeader(for: vectorMode) }

  /// A header with the scalar names and two four-wide forms:
  /// `mlxdlss_e4m3_general_x4` for any input (a NaN becomes +448) and
  /// `mlxdlss_e4m3_x4` for inputs that cannot be NaN.
  static func vectorHeader(for mode: Mode) -> String {
    switch mode {
    case .native:
      metalHeader + #"""

        inline half4 mlxdlss_e4m3_general_x4(half4 value) {
          return select(mlxdlss_e4m3_x4(value), half4(448.0h), isnan(value));
        }
        """#
    case .emulated:
      NeuralRenderingTransformerOperations.e4m3FastMetalHeaderText + "\n" + scalarVectorForms
    case .identity:
      identityMetalHeader + "\n" + scalarVectorForms
    }
  }

  /// The four-wide forms from the scalar ones of the header in front of them.
  /// The GPU runs a vector operation one component at a time, so this costs
  /// what a hand-vectorised form would and adds no arithmetic of its own.
  private static let scalarVectorForms = #"""
    inline half4 mlxdlss_e4m3_general_x4(half4 value) {
      return half4(
        half(float(mlxdlss_e4m3(value.x))), half(float(mlxdlss_e4m3(value.y))),
        half(float(mlxdlss_e4m3(value.z))), half(float(mlxdlss_e4m3(value.w))));
    }
    inline half4 mlxdlss_e4m3_x4(half4 value) {
      return half4(
        mlxdlss_e4m3_no_nan(value.x), mlxdlss_e4m3_no_nan(value.y),
        mlxdlss_e4m3_no_nan(value.z), mlxdlss_e4m3_no_nan(value.w));
    }
    """#

  // MARK: E4M3 codes: activations and weights as FP8 bytes

  /// `vectorHeader(for: .native)` plus the conversions to E4M3 codes, four
  /// values as one 32-bit word, for the kernels that keep activations as FP8
  /// bytes and hand them to `matmul2d` as FP8 tensors.
  static let wordMetalHeader = vectorHeader(for: .native) + #"""

    // Four values to their E4M3 codes (round to nearest even, saturating at
    // 448), as the four bytes of one word.
    inline uint dlss5_fp8_word(half4 value) {
      return as_type<uint>(uchar4(pack<metal_fp8_e4m3_format>(value).as_storage_type()));
    }
    // The same with a NaN becoming +448 (code 0x7E), like `mlxdlss_e4m3_general_x4`.
    inline uint dlss5_fp8_general_word(half4 value) {
      const uchar4 codes = uchar4(pack<metal_fp8_e4m3_format>(value).as_storage_type());
      return as_type<uint>(select(codes, uchar4(0x7E), isnan(value)));
    }
    inline half4 dlss5_fp8_unpack(uint word) {
      return unpack<half>(packed_metal_fp8_e4m3<4>(packed_uchar4(as_type<uchar4>(word))));
    }
    """#

  private static let decodeKernel = MLXFast.metalKernel(
    name: "dlss5_e4m3_decode",
    inputNames: ["codes"],
    outputNames: ["decoded"],
    source: #"""
      const uint i = thread_position_in_grid.x * 4;
      *(device half4*)(decoded + i) = dlss5_fp8_unpack(*(const device uint*)(codes + i));
      """#,
    header: wordMetalHeader)

  /// The values of E4M3 codes (`uint8`, a multiple of four of them) as halfs.
  static func decode(_ codes: MLXArray) -> MLXArray {
    precondition(codes.dtype == .uint8 && codes.size % 4 == 0)
    return decodeKernel(
      [codes], grid: (codes.size / 4, 1, 1), threadGroup: (256, 1, 1),
      outputShapes: [codes.shape], outputDTypes: [.float16])[0]
  }

  private static let codesKernel = MLXFast.metalKernel(
    name: "dlss5_e4m3_codes",
    inputNames: ["input"],
    outputNames: ["codes", "decoded"],
    source: #"""
      const uint i = thread_position_in_grid.x * 4;
      const half4 value = *(const device half4*)(input + i);
      const uint word = dlss5_fp8_word(value);
      *(device uint*)(codes + i) = word;
      *(device half4*)(decoded + i) = dlss5_fp8_unpack(word);
      """#,
    header: wordMetalHeader
  )

  /// The E4M3 codes of `array` (uint8, same shape) when every value lies on
  /// the E4M3 grid, which holds for every large weight matrix of the
  /// network; `nil` otherwise, or without the GPU conversion.
  static func codes(_ array: MLXArray) -> MLXArray? {
    guard isSupported, array.size.isMultiple(of: 4), array.size > 0 else { return nil }
    let input = array.asType(.float16).reshaped([array.size])
    let outputs = codesKernel(
      [input], grid: (array.size / 4, 1, 1), threadGroup: (min(array.size / 4, 256), 1, 1),
      outputShapes: [[array.size], [array.size]], outputDTypes: [.uint8, .float16])
    // -0 and +0 compare equal and both have a code; a NaN never compares equal.
    guard all(outputs[1] .== input).item(Bool.self) else { return nil }
    let codes = outputs[0].reshaped(array.shape)
    eval(codes)
    return codes
  }

  static let identityMetalHeader = #"""
    struct mlxdlss_e4m3 {
      mlxdlss_e4m3(half value) { rounded = value; }
      mlxdlss_e4m3(float value) { rounded = half(value); }

      operator float() {
        return float(rounded);
      }

      half rounded;
    };
    inline half mlxdlss_e4m3_no_nan(half value) { return value; }
    inline half mlxdlss_e4m3_nonnegative(half value) { return value; }
    """#
}
