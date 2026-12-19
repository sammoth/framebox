// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "GIMMSwift",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "GIMM", targets: ["GIMM"]),
        .executable(name: "gimm-cli", targets: ["gimm-cli"]),
        .executable(name: "Framebox", targets: ["Framebox"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.1")
    ],
    targets: [
        .target(
            name: "GIMM",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]
        ),
        .executableTarget(name: "gimm-cli", dependencies: ["GIMM"]),
        .executableTarget(
            name: "Framebox",
            dependencies: ["GIMM"],
            exclude: ["Info.plist"],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
