# Embeddings

In-process text embeddings via MLX for RAG, semantic search, and
clustering.

## Overview

``MLXEmbeddingCoordinator`` manages the lifecycle of an embedding
model — downloading from HuggingFace, loading into GPU memory,
running the tokenize→model→pool pipeline, and returning `[Float]`
vectors.

It uses ``MLXEmbedders`` (from `mlx-swift-examples`) to load
embedding-specific model containers. The coordinator wraps the
resulting model container actor and provides a simpler
``MLXEmbeddingCoordinator/embed(text:)`` method that handles
tokenization, inference, and pooling internally.

## Loading an embedding model

```swift
import MLXSafety
import MLXModelKit

let harness = MLXMemoryHarness()
await harness.configure(physicalRAMBytes: DeviceRAM.physical)

let embedder = MLXEmbeddingCoordinator(harness: harness)
try await embedder.load(
    modelID: "bge-small",
    huggingFaceRepo: "mlx-community/BGE-small-en-4bit",
    estimatedBytes: 512_000_000,
    dimensions: 384  // BGE-small produces 384-dim vectors
)
```

## Producing embeddings

```swift
// Single text
let vector: [Float] = try await embedder.embed(text: "Hello world")
print(vector.count) // 384

// Batch (submits all texts at once for efficiency)
let vectors: [[Float]] = try await embedder.embedBatch(texts: [
    "First sentence.",
    "Second sentence.",
])
```

## The embedding pipeline

Each ``MLXEmbeddingCoordinator/embed(text:)`` call runs through:

1. **Tokenization** — Text is tokenized via the model's tokenizer.
2. **Model forward pass** — Tokens are converted to an `MLXArray`,
   batched, and run through the embedding model.
3. **Pooling** — Hidden states are pooled (mean, cls, max, or first
   token depending on model configuration) into a single vector.
4. **Normalization** — The pooled output is optionally layer-normed
   and L2-normalized, depending on the model's config.

## Protocol abstraction

``MLXEmbeddingProviding`` is a protocol your app can use to abstract
over different embedding backends (in-process MLX, Ollama HTTP, LM
Studio, etc.):

```swift
let provider: any MLXEmbeddingProviding = embedder
if await provider.isAvailable() {
    let vector = try await provider.embed(text: "Hello")
}
```

The protocol requires `embed(text:)`, `embedBatch(texts:)` (with a
sequential default), and `isAvailable()`. Properties include
`providerName`, `modelName`, and `dimensions`.

## Keeping the LLM loaded

Because ``MLXModelCoordinator`` supports multiple concurrent models,
you can keep both an LLM and an embedding model loaded
simultaneously.

## Topics

- ``MLXEmbeddingCoordinator``
- ``MLXEmbeddingProviding``
