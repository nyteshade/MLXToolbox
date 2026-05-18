# MLXToolbox

Reusable Swift components for running on-device LLM inference with
MLX on Apple platforms.

## Overview

MLXToolbox provides two layered libraries:

| Library | Purpose |
|---------|---------|
| ``MLXSafety`` | Memory safety harness — prevents OOM kills and kernel panics |
| ``MLXModelKit`` | Model lifecycle — download, load, inference, catalog |

Add both products to your target, or just `MLXSafety` if you only
need the admission-control layer.

## Topics

### Essentials

- <doc:Getting-Started>
- ``MLXMemoryHarness``
- ``MLXModelCoordinator``

### Memory Safety

- ``MLXMemoryHarness``
- ``MLXMemorySnapshot``
- ``MemoryBudget``
- ``MLXLoadDecision``
- ``MLXLoadRejection``
- ``freeSystemMemoryBytes()``

### Model Lifecycle

- ``MLXModelCoordinator``
- ``MLXLoadedModel``
- ``MLXTranslatorError``

### Catalog

- ``ModelVariant``
- ``ModelCatalog``
- ``ModelRecommendation``
- ``DeviceRAM``
- ``ModelCacheProvider``

### Platform

- ``DeviceRAM``
- ``ModelCacheProvider``
