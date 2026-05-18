# MLXToolbox

Reusable Swift packages for running on-device LLM inference with [MLX](https://github.com/ml-explore/mlx-swift) on Apple platforms.

Two library products in one package:

- **MLXSafety** — Memory safety harness with testable GPU abstraction
- **MLXModelKit** — Model lifecycle, streaming, embeddings, catalog, auto-load policy

## Features

- **Memory safety** — Actor-based admission control, budget config, pressure handling
- **GPU abstraction** — ``MLXGPUControlling`` protocol enables unit testing
- **Streaming** — Token-by-token generation via `AsyncThrowingStream`
- **Multi-model** — Load LLM + embedding model simultaneously
- **Embeddings** — In-process embedding via ``MLXEmbeddingCoordinator``
- **Thinking hints** — Qwen3 `/think` prefix + `<think>` response stripping
- **Auto-load policy** — Pure-function decision gate for startup model loading
- **Catalog** — Pool-based variant recommendation, on-disk detection, incomplete-download checks

## Requirements

- macOS 14+ / iOS 17+
- Swift 6.0
- Apple Silicon (MLX requires Metal)

## Adding to your project

### Via Xcode

1. File → Add Package Dependencies…
2. Add the repo URL
3. Select both `MLXSafety` and `MLXModelKit` (or just `MLXSafety` if you only need the harness)

### Via Package.swift

```swift
.package(url: "https://github.com/your-org/MLXToolbox.git", branch: "main")
```

Then add to your target:

```swift
.target(
    name: "MyApp",
    dependencies: [
        .product(name: "MLXSafety", package: "MLXToolbox"),
        .product(name: "MLXModelKit", package: "MLXToolbox"),
    ]
)
```

## MLXSafety

Actor-based admission control for MLX GPU memory. Prevents the known kernel-panic class where MLX wired memory bypasses macOS pressure notifications.

```swift
import MLXSafety

let harness = MLXMemoryHarness()

// Configure once at startup with the device's physical RAM
await harness.configure(physicalRAMBytes: DeviceRAM.physical)

// Check before loading a model
let decision = await harness.canAccept(estimatedAdditionalBytes: 6_000_000_000)
switch decision {
case .allowed:
    // proceed with load
case .rejected(let reason):
    print(reason.userMessage) // shows a user-facing explanation
}
```

Conservative budget defaults: 60% of RAM as `memoryLimit` on macOS, 65% on iOS. Mach VM stats for system-level free-memory checks (macOS only — iOS uses the per-process limit).

## MLXModelKit

Model lifecycle + catalog infrastructure. Depends on `MLXSafety`.

### ModelVariant

Describe each model variant your app knows about:

```swift
import MLXModelKit

extension ModelVariant {
    static let myModels: [ModelVariant] = [
        ModelVariant(
            id: "my-model-4bit",
            displayName: "My Model (4-bit)",
            huggingFaceRepo: "org/My-Model-MLX-4bit",
            quant: .fourBit,
            parameterScale: .b9,
            estimatedBytes: 6_000_000_000,
            sizeOnDiskHint: "~5.4 GB"
        ),
    ]
}
```

### ModelCatalog

Pure functions that operate on any variant pool:

```swift
// Which variants are already downloaded?
let downloaded = ModelCatalog.onDiskVariants(in: ModelVariant.myModels)

// Best variant for this device?
let rec = ModelCatalog.recommended(
    physicalRAMBytes: DeviceRAM.physical,
    among: ModelVariant.myModels
)

// Resolve user preference ("auto" or a variant ID)
let variant = ModelCatalog.resolveActive(
    preference: "auto",
    physicalRAMBytes: DeviceRAM.physical,
    in: ModelVariant.myModels
)
```

### Model loading and inference

```swift
let harness = MLXMemoryHarness()
await harness.configure(physicalRAMBytes: DeviceRAM.physical)

let coordinator = MLXModelCoordinator(harness: harness)

// Load a model (downloads from HuggingFace if not cached)
try await coordinator.load(
    modelID: variant.id,
    huggingFaceRepo: variant.huggingFaceRepo,
    estimatedBytes: variant.estimatedBytes
)

// Run inference through ChatSession (auto-applies the model's chat template)
let response = try await coordinator.respond(
    instructions: "You are a helpful assistant.",
    to: "Hello!",
    maxTokens: 512,
    temperature: 0.7
)

// When done
await coordinator.unload()
```

### DeviceRAM

Apple device model → physical RAM lookup (40+ models). Handles the iOS Simulator quirk where `ProcessInfo.physicalMemory` reports the host Mac's RAM:

```swift
let ram = DeviceRAM.physical          // Best available
let model = DeviceRAM.modelIdentifier() // e.g. "Mac16,7"
let known = DeviceRAM.ramForModel("iPhone18,1") // nil if unrecognized
```

### ModelCacheProvider

HuggingFace hub cache path resolution — mirrors `swift-huggingface`'s own resolution so on-disk checks match where the library downloads:

```swift
let cacheRoot = ModelCacheProvider.defaultCacheDirectory
// Resolution: HF_HUB_CACHE → HF_HOME/hub → sandbox-aware default
```

## Package structure

```
MLXToolbox/
  Package.swift          # Two products: MLXSafety, MLXModelKit
  Sources/
    MLXSafety/
      MLXMemoryHarness.swift   # Actor, budget, admission gate, Mach VM stats
    MLXModelKit/
      MLXModelCoordinator.swift # Actor: load/unload/inference via ChatSession
      ModelVariant.swift        # Generic variant descriptor struct
      ModelCatalog.swift        # Pool-based helpers (recommended, on-disk, etc.)
      DeviceRAM.swift           # Device model → RAM lookup table
      ModelRecommendation.swift # Recommendation + FitWarning types
      ModelCacheProvider.swift  # HF cache path resolution
```
