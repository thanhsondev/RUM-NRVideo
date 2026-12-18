// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "RumNR",
    platforms: [.macOS(.v26)],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.0")
    ],
    targets: [
        .target(
            name: "DLSSCore", path: "Vendor/DLSSCore",
            linkerSettings: [.linkedFramework("Accelerate"), .linkedFramework("Metal")]),
        .target(
            name: "DLSSMLX",
            dependencies: [
                "DLSSCore", .product(name: "MLX", package: "mlx-swift"), .product(name: "MLXNN", package: "mlx-swift"),
            ], path: "Vendor/DLSSMLX", swiftSettings: [.swiftLanguageMode(.v5)],
            linkerSettings: [.linkedFramework("IOSurface")]),
        .target(
            name: "DLSSMedia", dependencies: ["DLSSCore", "DLSSMLX"], path: "Vendor/DLSSMedia",
            swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(
            name: "RumNR",
            dependencies: [
                "DLSSCore", "DLSSMLX", "DLSSMedia", .product(name: "MLX", package: "mlx-swift"),
            ], path: "Sources"),
    ])
