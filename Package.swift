// swift-tools-version: 6.0
// Public, hardware-independent core unit tests for CI (`swift test`).
// The shipping app is still built from `Rum - MACOS.xcodeproj` (generated from `project.yml`).
import PackageDescription

let package = Package(
    name: "Rum",
    defaultLocalization: "en",
    platforms: [.macOS("26.0")],
    targets: [
        .target(
            name: "RumBridge", path: "src/RumBridge", cSettings: [.unsafeFlags(["-fno-objc-arc"])],
            linkerSettings: [.linkedFramework("MetalFX")]),
        .executableTarget(
            name: "Rum",
            dependencies: ["RumBridge"], path: "src/Rum",
            resources: [.process("Resources"), .copy("Shaders")]
        ),
        .testTarget(name: "RumCoreTests", dependencies: ["Rum"], path: "Tests/RumCoreTests"),
    ]
)
