import Foundation
import Testing

@testable import Rum

/// Runtime shader `#include` expansion; text-only, so no Metal device is needed.
struct ShaderIncludeLoaderTests {
    private static let shaderDirectory = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("src/Rum/Shaders")

    @Test func pragmaOnceHeadersAreExpandedExactlyOnce() throws {
        let files = [
            "A.h": "#pragma once\nint a;",
            "B.h": "#pragma once\n#include \"A.h\"\nint b;",
        ]
        let expanded = try MetalLibraryLoader.expandShaderIncludes(
            in: "#include \"A.h\"\n#include \"B.h\"\n#include <metal_stdlib>\nkernel", fileName: "Main.metal"
        ) { name in
            try #require(files[name])
        }
        #expect(expanded.components(separatedBy: "int a;").count == 2)
        #expect(expanded.contains("int b;"))
        #expect(expanded.contains("#include <metal_stdlib>"))
        #expect(!expanded.contains("#pragma once"))
    }

    @Test func circularIncludesAreRejected() {
        let files = ["A.h": "#include \"B.h\"", "B.h": "#include \"A.h\""]
        #expect(throws: (any Error).self) {
            _ = try MetalLibraryLoader.expandShaderIncludes(in: "#include \"A.h\"", fileName: "Main.metal") { name in
                try #require(files[name])
            }
        }
    }

    @Test(arguments: ["HybridShaders.metal", "PreviewShaders.metal", "FlowShaders.metal"])
    func shippedShadersExpandWithoutUnresolvedLocalIncludes(_ fileName: String) throws {
        let directory = Self.shaderDirectory
        let source = try String(contentsOf: directory.appendingPathComponent(fileName), encoding: .utf8)
        let expanded = try MetalLibraryLoader.expandShaderIncludes(in: source, fileName: fileName) { name in
            try String(contentsOf: directory.appendingPathComponent(name), encoding: .utf8)
        }
        let unresolved = expanded.split(whereSeparator: \.isNewline).filter {
            $0.trimmingCharacters(in: .whitespaces).hasPrefix("#include \"")
        }
        #expect(unresolved.isEmpty)
        #expect(expanded.contains("kernel void"))
    }

    @Test func previewUsesRec709TransferForSDRShadows() throws {
        let source = try String(
            contentsOf: Self.shaderDirectory.appendingPathComponent("PreviewShaders.metal"), encoding: .utf8)

        // HD60 X SDR frames arrive as video-range 420v. The NV12 decoder produces
        // Rec.709 OETF values, so preview must decode Rec.709 before encoding sRGB.
        #expect(source.contains("float3 rec709Low = v * (1.0f / 4.5f);"))
        #expect(source.contains("float3 rec709High = powr((v + 0.099f) * (1.0f / 1.099f)"))
        #expect(source.contains("float3 linear = select(rec709High, rec709Low, v < 0.081f);"))
        #expect(source.contains("float3 sRGBHigh = fma(1.055f, powr(linear"))

        // This was the shadow-crushing implementation. Keep the check local to
        // the Rec.709 helper so unrelated transfer functions can still use 2.4.
        let helperStart = try #require(source.range(of: "static inline half3 rec709ToSRGB"))
        let helperEnd = try #require(
            source.range(of: "static inline float3 rec709ToLinear", range: helperStart.upperBound..<source.endIndex))
        let rec709Helper = source[helperStart.lowerBound..<helperEnd.lowerBound]
        #expect(!rec709Helper.contains("powr(v, 2.4f)"))
    }
}
