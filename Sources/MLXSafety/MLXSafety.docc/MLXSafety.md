# MLXSafety

Memory safety harness that prevents OOM kills and kernel panics when
running MLX models on Apple Silicon.

## Overview

``MLXMemoryHarness`` is an actor-based admission control layer that
sits between your app and the MLX GPU runtime. Configure it once at
startup with your device's physical RAM, then gate every model load
through ``MLXMemoryHarness/canAccept(estimatedAdditionalBytes:)``.

### Key types

- ``MLXMemoryHarness`` — the central actor
- ``MLXMemorySnapshot`` — point-in-time GPU memory reading
- ``MemoryBudget`` — budget configuration with conservative defaults
- ``MLXLoadDecision`` / ``MLXLoadRejection`` — admission gate results
- ``MLXGPUControlling`` — abstraction over `MLX.GPU` (testable)
- ``SystemMemoryReporting`` — abstraction over Mach VM stats (testable)
- ``AppleSiliconDetection`` — runtime Apple Silicon check

### Protocols for testing

The harness accepts ``MLXGPUControlling`` and
``SystemMemoryReporting`` through its initializer, both with
production defaults (``LiveMLXGPU`` and ``LiveSystemMemory``). Pass
mock implementations in unit tests to verify admission logic without
a real GPU.

## Topics

### Harness

- <doc:Harness>

### GPU abstraction

- ``MLXGPUControlling``
- ``LiveMLXGPU``

### System memory

- ``SystemMemoryReporting``
- ``LiveSystemMemory``

### Platform

- ``AppleSiliconDetection``
- ``freeSystemMemoryBytes()``
