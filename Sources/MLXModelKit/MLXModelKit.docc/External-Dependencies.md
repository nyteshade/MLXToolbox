# External Dependencies

Guide to the third-party MLX types that MLXToolbox wraps and composes.
Each section covers a module you'll interact with when using
MLXToolbox directly.

## MLX — GPU and memory

Module: `MLX`

The `MLX.GPU` namespace controls GPU memory allocation and buffer
reuse. ``MLXGPUControlling`` abstracts this for testing; production
code uses ``LiveMLXGPU`` which forwards every call to `MLX.GPU`.

| Static member | Description |
|---|---|
| `GPU.activeMemory` | Bytes currently allocated to MLX arrays (Int) |
| `GPU.cacheMemory` | Bytes held in the buffer recycling pool (Int) |
| `GPU.peakMemory` | Peak active memory since program start (Int) |
| `GPU.memoryLimit` | Hard allocation ceiling; MLX stalls beyond this (Int) |
| `GPU.cacheLimit` | Current cache limit in bytes (Int) |
| `GPU.snapshot()` | Returns a `GPU.Snapshot` with `activeMemory`, `cacheMemory`, `peakMemory` |
| `GPU.set(memoryLimit:relaxed:)` | Sets a new memory limit; `relaxed` (default true) allows temporary overshoot |
| `GPU.set(cacheLimit:)` | Sets the cache limit; returns the previous limit |
| `GPU.clearCache()` | Deallocates all cached Metal buffers immediately |
| `GPU.resetPeakMemory()` | Resets the peak memory counter to zero |
| `GPU.deviceInfo()` | Returns `GPU.DeviceInfo` with architecture, max buffer size, and total system memory |

`GPU.Snapshot` is `Codable` and `Sendable`. Call `delta(_:)` to
compute the difference between two snapshots — useful for measuring
memory before and after a load.

## MLXLMCommon — LLM inference

Module: `MLXLMCommon`

### ModelContainer

An actor that owns a loaded language model, tokenizer, processor,
and configuration. Created by `loadModelContainer(...)` or
``MLXModelCoordinator/load(modelID:huggingFaceRepo:estimatedBytes:force:weightSizeBytes:downloadBase:)``.

```swift
// Direct access (bypassing MLXToolbox):
let result = await container.perform { context in
    // context.model: any LanguageModel
    // context.tokenizer: Tokenizer
    // context.processor: any UserInputProcessor
    // context.configuration: ModelConfiguration
    return context.tokenizer.encode(text: prompt)
}
```

### ModelConfiguration

Identifies a model by HuggingFace ID or local directory:

```swift
// From HuggingFace hub:
let config = ModelConfiguration(id: "mlx-community/Qwen3-4B-4bit")

// From a local directory:
let config = ModelConfiguration(directory: URL(filePath: "/path/to/model"))

// With a revision:
let config = ModelConfiguration(
    id: "mlx-community/Qwen3-4B-4bit",
    revision: "main"
)
```

Properties: `defaultPrompt` (pre-filled system prompt), `extraEOSTokens`
(additional end-of-sequence tokens), `tokenizerId` (alternate tokenizer
source), `overrideTokenizer` (tokenizer class override).

### ChatSession

Created internally by ``MLXModelCoordinator/respond(instructions:to:modelID:maxTokens:temperature:)``.
Wraps a `ModelContainer` with `GenerateParameters`. Applies the
model's chat template automatically:

```swift
let session = ChatSession(
    container,
    instructions: "You are a helpful assistant.",  // system prompt
    generateParameters: GenerateParameters(
        maxTokens: 512,
        temperature: 0.7
    )
)
let response = try await session.respond(to: "Hello!")
```

Methods: `respond(to:)` (blocking), `streamResponse(to:)`
(`AsyncThrowingStream<String, Error>`).

### GenerateParameters

Holds all parameters controlling text generation:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `maxTokens` | `Int?` | `nil` | Maximum tokens to generate (`nil` = unlimited) |
| `temperature` | `Float` | `0.6` | Sampling temperature; `0.0` is deterministic argmax |
| `topP` | `Float` | `1.0` | Nucleus sampling threshold (`1.0` = disabled) |
| `repetitionPenalty` | `Float?` | `nil` | Penalty for repeating tokens (`nil` = disabled) |
| `repetitionContextSize` | `Int` | `20` | Sliding window for repetition detection |
| `prefillStepSize` | `Int` | `512` | Step size for processing the prompt |
| `maxKVSize` | `Int?` | `nil` | Max KV cache size (enables rotating cache) |
| `kvBits` | `Int?` | `nil` | KV cache quantization bits |
| `kvGroupSize` | `Int` | `64` | Group size for quantized KV cache |
| `quantizedKVStart` | `Int` | `0` | Step to begin quantized KV cache |

### loadModelContainer

The function-based loader used by ``MLXModelCoordinator``:

```swift
import MLXLMCommon
import Hub

let hub = HubApi(downloadBase: customDirectory)
let container = try await loadModelContainer(
    hub: hub,
    configuration: ModelConfiguration(id: "mlx-community/Qwen3-4B-4bit"),
    progressHandler: { progress in
        print("Download: \(Int(progress.fractionCompleted * 100))%")
    }
)
```

### UserInput

Flexible input container supporting text prompts, structured chat
messages, images, videos, and tool specifications:

```swift
let input = UserInput(text: "Hello!")
let input = UserInput(messages: [
    Chat.Message(role: .system, content: "You are helpful."),
    Chat.Message(role: .user, content: "Hello!"),
])
```

## MLXLLM — Model registries

Module: `MLXLLM`

### LLMRegistry

A registry of ~40 pre-configured `ModelConfiguration` instances for
known HuggingFace model IDs:

```swift
import MLXLLM

let config = LLMRegistry.llama3_8B_4bit     // Pre-configured
let config = LLMRegistry.qwen3_4b_4bit       // Has thinking hints
let config = LLMRegistry.deepseek_r1_4bit    // Reasoning model
let config = LLMRegistry.phi4_mini_instruct_4bit
```

Each entry includes sensible `defaultPrompt` and `extraEOSTokens`.

### LLMModelFactory

The factory that loads LLM models. Used internally by
`loadModelContainer(...)`. The `shared` singleton registers ~30
model architectures (llama, qwen, phi, gemma, mistral, deepseek,
and more).

## Embedders — Embedding models

Module: `MLXEmbedders`

### ModelContainer (Embedders)

A separate actor type from the LLM `ModelContainer`. Holds an
embedding model, tokenizer, and pooler. Used internally by
``MLXEmbeddingCoordinator``:

```swift
import MLXEmbedders

let container = try await MLXEmbedders.loadModelContainer(
    configuration: MLXEmbedders.ModelConfiguration(
        id: "mlx-community/BGE-small-en-4bit"
    )
)
```

Access components via `perform`:

```swift
let result: [Float] = await container.perform { model, tokenizer, pooler in
    let tokens = tokenizer.encode(text: "Hello world")
    let array = MLXArray(tokens).expandedDimensions(axis: 0)
    let output = model.callAsFunction(
        array, positionIds: nil, tokenTypeIds: nil, attentionMask: nil)
    let pooled = pooler.callAsFunction(output)
    eval(pooled)
    return pooled.asArray(Float.self).map { $0 }
}
```

### EmbeddingModel

Protocol for embedding models. Conforms to `Module`. Key members:

| Member | Description |
|---|---|
| `vocabularySize: Int` | The model's vocabulary size |
| `callAsFunction(_:positionIds:tokenTypeIds:attentionMask:) -> EmbeddingModelOutput` | Forward pass |
| `sanitize(weights:) -> [String: MLXArray]` | Optional weight preprocessing |

### EmbeddingModelOutput

| Property | Type | Description |
|---|---|---|
| `hiddenStates` | `MLXArray?` | Raw hidden states |
| `pooledOutput` | `MLXArray?` | Pre-pooled output (e.g., CLS token) |

### Pooling

An MLX module that pools hidden states into a single vector.

| Strategy | Behavior |
|---|---|
| `.mean` | Average all token embeddings |
| `.cls` | Use the CLS token (first token) |
| `.first` | First token embedding |
| `.last` | Last token embedding |
| `.max` | Max pooling across tokens |
| `.none` | No pooling (pass-through) |

```swift
let pooler = Pooling(strategy: .mean)
let pooled = pooler.callAsFunction(
    output,
    normalize: true,      // L2-normalize the result
    applyLayerNorm: false  // Apply layer norm before pooling
)
```

### ModelConfiguration (Embedders)

The Embedders library uses the same `ModelConfiguration` type from
`MLXLMCommon`. The `Configuration.swift` file in Embedders defines
`ModelType` (the model type registry) and the `StringOrNumber`
helper but reuses `ModelConfiguration` from MLXLMCommon.

## Hub — HuggingFace API

Module: `Hub`

`HubApi` manages downloads from the HuggingFace hub:

```swift
import Hub

// Default cache location (HF_HUB_CACHE or ~/.cache/huggingface/hub)
let hub = HubApi()

// Custom download directory:
let hub = HubApi(downloadBase: URL(filePath: "~/.myapp/models/"))

// Download a specific file:
let url = try await hub.snapshot(
    from: "mlx-community/Qwen3-4B-4bit",
    matching: ["*.safetensors", "*.json"]
)
```

The `downloadBase` parameter controls where files are cached — pass
it to ``MLXModelCoordinator/load(modelID:huggingFaceRepo:estimatedBytes:force:weightSizeBytes:downloadBase:)``
to pin models to a custom directory.

## Tokenizers — Text tokenization

Module: `Tokenizers`

`Tokenizer` is the protocol for encoding/decoding text.

```swift
import Tokenizers

// Available through ModelContainer.perform { context in ... }
let tokens: [Int] = tokenizer.encode(text: "Hello world!")
let text: String = tokenizer.decode(tokens: tokens)
```

`PreTrainedTokenizer` loads tokenizer configuration from
`tokenizer_config.json` and merges from `tokenizer.json` (or
SentencePiece `tokenizer.model`):

```swift
let tokenizer = try await PreTrainedTokenizer.from(
    hub: hub,
    configuration: config
)
```

## Topics

- ``MLXModelCoordinator``
- ``MLXEmbeddingCoordinator``
- ``MLXMemoryHarness``
