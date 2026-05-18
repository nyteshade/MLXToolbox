// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "MLXToolbox",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
    ],
    products: [
        .library(name: "MLXSafety", targets: ["MLXSafety"]),
        .library(name: "MLXModelKit", targets: ["MLXModelKit"]),
    ],
    dependencies: [
        .package(
            url: "https://github.com/ml-explore/mlx-swift.git",
from: "0.29.1"
        ),
        .package(
            url: "https://github.com/ml-explore/mlx-swift-examples.git",
            from: "2.29.1"
        ),
    ],
    targets: [
        .target(
            name: "MLXSafety",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .target(
            name: "MLXModelKit",
            dependencies: [
                .target(name: "MLXSafety"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-examples"),
                .product(name: "MLXLMCommon", package: "mlx-swift-examples"),
                .product(name: "MLXEmbedders", package: "mlx-swift-examples"),
            ]
        ),
    ]
)
