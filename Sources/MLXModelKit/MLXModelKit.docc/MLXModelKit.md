# MLXModelKit

Model lifecycle management for on-device MLX inference — download,
load, unload, inference, embeddings, and catalog.

## Overview

``MLXModelCoordinator`` owns in-process model containers and
serializes all load, unload, and inference operations. It supports
multiple concurrently-loaded models, streaming token generation,
and custom download directories.

``MLXEmbeddingCoordinator`` manages embedding-specific models via
``MLXEmbedders`` for RAG and semantic search.

``ModelCatalog`` provides pure-function helpers for on-disk
detection, variant recommendation, and preference resolution.
Pair it with ``ModelVariant`` instances that describe your app's
available models.

## Topics

### Essentials

- <doc:Getting-Started>
- ``MLXModelCoordinator``
- ``ModelVariant``
- ``ModelCatalog``

### Coordinator

- <doc:Coordinator>

### Catalog

- <doc:Catalog>

### Embeddings

- <doc:Embeddings>

### Inference hints

- <doc:Inference-Hints>

### Startup policy

- <doc:Startup-Policy>

### External dependencies

- <doc:External-Dependencies>
