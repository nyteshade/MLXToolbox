# Getting Started

Add MLXToolbox to your project and run your first inference.

## Add the package

```swift
// Package.swift
.package(url: "https://github.com/nyteshade/MLXToolbox.git", branch: "main")
```

Then add both products to your target:

```swift
.target(
    name: "MyApp",
    dependencies: [
        .product(name: "MLXSafety", package: "MLXToolbox"),
        .product(name: "MLXModelKit", package: "MLXToolbox"),
    ]
)
```

## Define your model catalog

Create a ``ModelVariant`` for each model your app supports:

```swift
import MLXModelKit

extension ModelVariant {
    static let myModels: [ModelVariant] = [
        ModelVariant(
            id: "phi-4-mini-4bit",
            displayName: "Phi-4 Mini (4-bit)",
            huggingFaceRepo: "mlx-community/Phi-4-mini-instruct-4bit",
            quant: .fourBit,
            parameterScale: .b1_7,
            estimatedBytes: Int(2.0 * 1024 * 1024 * 1024),
            sizeOnDiskHint: "~1.2 GB"
        ),
    ]
}
```

## Configure and load

```swift
import MLXSafety
import MLXModelKit

let harness = MLXMemoryHarness()
await harness.configure(physicalRAMBytes: DeviceRAM.physical)

let coordinator = MLXModelCoordinator(harness: harness)

// Pick the best-fit downloaded variant
if let variant = ModelCatalog.resolveActive(
    preference: "auto",
    physicalRAMBytes: DeviceRAM.physical,
    in: ModelVariant.myModels
) {
    try await coordinator.load(
        modelID: variant.id,
        huggingFaceRepo: variant.huggingFaceRepo,
        estimatedBytes: variant.estimatedBytes
    )
}
```

## Run inference

```swift
let answer = try await coordinator.respond(
    instructions: "You are a helpful coding assistant.",
    to: "Write a haiku about Swift.",
    maxTokens: 256,
    temperature: 0.7
)
print(answer)
```

## Stream tokens

```swift
let stream = try await coordinator.streamResponse(
    instructions: nil,
    to: "Tell me a story.",
    options: InferOptions(maxTokens: 512, temperature: 0.7)
)
for try await token in stream {
    print(token, terminator: "")
}
```

## Handle memory warnings

```swift
let decision = await harness.canAccept(
    estimatedAdditionalBytes: variant.estimatedBytes
)
switch decision {
case .allowed:
    try await coordinator.load(...)
case .rejected(let reason):
    showAlert(reason.userMessage) { userChoseContinue in
        if userChoseContinue {
            try await coordinator.load(..., force: true)
        }
    }
}
```
