# Coordinator

Load, unload, and run inference with MLX models.

## Overview

``MLXModelCoordinator`` is the central actor for model lifecycle. It
holds in-process model containers, serializes all load/unload
operations, and provides both blocking and streaming inference.

### Multi-model support

Unlike a single-model coordinator, ``MLXModelCoordinator`` holds a
dictionary of models keyed by ID. Use ``MLXModelCoordinator/loadedModelIDs``
to see what's resident, and pass `modelID` to target a specific model:

```swift
try await coordinator.load(modelID: "llm", ...)
try await coordinator.load(modelID: "embedder", ...)

// Both are now resident — query by ID
print(await coordinator.loadedModelIDs) // ["llm", "embedder"]
let answer = try await coordinator.respond(to: "Hello", modelID: "llm")
```

Use ``MLXModelCoordinator/unload(modelID:)`` to drop one, or
``MLXModelCoordinator/unload()`` to drop all.

### Memory gating

Every load call runs through three harness gates:

1. **Budget gate** — ``MLXMemoryHarness/canAccept(estimatedAdditionalBytes:)``
   checks the MLX GPU memory budget.
2. **Physical RAM gate** — ``MLXMemoryHarness/canLoad(weightSizeBytes:)``
   verifies the model fits in the device's physical RAM.
3. **System memory gate** — ``MLXMemoryHarness/canAcceptAgainstSystemMemory(weightBytes:modelName:)``
   checks OS-level free memory (macOS only).

Pass `force: true` to ``MLXModelCoordinator/load(modelID:huggingFaceRepo:estimatedBytes:force:weightSizeBytes:downloadBase:)``
to skip gate 1. Use ``InferOptions`` to configure generation parameters.

### Streaming

Call ``MLXModelCoordinator/streamResponse(instructions:to:modelID:options:)``
for token-by-token generation via `AsyncThrowingStream`:

```swift
let stream = try await coordinator.streamResponse(
    instructions: "You are a storyteller.",
    to: "Tell me a short story.",
    options: InferOptions(maxTokens: 256, temperature: 0.7)
)
for try await token in stream {
    print(token, terminator: "")
}
```

Use ``MLXModelCoordinator/isInferenceInFlight`` to guard UI state,
and ``MLXModelCoordinator/lastInferenceCompletedAt`` for telemetry.

### Cancellation

Call ``MLXModelCoordinator/cancelLoad(modelID:)`` to abort an
in-flight download. The coordinator tracks in-progress loads via
``MLXModelCoordinator/loadingModelIDs``.

## Topics

- ``MLXModelCoordinator``
- ``MLXLoadedModel``
- ``MLXTranslatorError``
- ``InferOptions``
