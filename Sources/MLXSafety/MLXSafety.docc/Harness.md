# Memory Harness

Configure, gate, and monitor MLX GPU memory.

## Overview

``MLXMemoryHarness`` is an actor that serializes all MLX GPU memory
operations. Create one at app startup, configure it with the device's
physical RAM, then gate every model load through admission control.

## Configuration

Call ``MLXMemoryHarness/configure(physicalRAMBytes:overrides:)``
once at startup:

```swift
import MLXSafety

let harness = MLXMemoryHarness()
await harness.configure(
    physicalRAMBytes: DeviceRAM.physical,
    overrides: MemoryBudget.Overrides(
        memoryLimitFraction: 0.65,   // Override the default 60%
        cacheLimitBytes: 512_000_000 // Override the 256 MB default
    )
)
```

``MemoryBudget`` provides ``MemoryBudget/conservativeDefaults(physicalRAMBytes:)``
and ``MemoryBudget/resolve(physicalRAMBytes:overrides:)``. On macOS
the default memory share is 60%, on iOS 65%. The cache limit is
always 256 MB unless overridden via ``MemoryBudget/Overrides``.

Read the current state with ``MLXMemoryHarness/currentBudget()``
and ``MLXMemoryHarness/currentSnapshot()``.

## Admission control

Before loading a model, call one of the admission gates:

```swift
// Primary gate: MLX GPU budget
let decision = await harness.canAccept(
    estimatedAdditionalBytes: variant.estimatedBytes
)

// Physical RAM gate: model size vs device RAM
let ramDecision = await harness.canLoad(
    weightSizeBytes: variant.estimatedBytes
)

// System memory gate: OS-level free pages (macOS only)
let sysDecision = await harness.canAcceptAgainstSystemMemory(
    weightBytes: variant.estimatedBytes,
    modelName: variant.displayName
)
```

If any gate returns ``MLXLoadDecision/rejected(reason:)``, read
``MLXLoadRejection/userMessage`` for a human-readable explanation.

## Lifecycle hooks

Call ``MLXMemoryHarness/willLoadModel(weightSize:)`` before loading
and ``MLXMemoryHarness/didUnloadModel(weightSize:)`` after unloading
so the harness tracks lifecycle state and clears the GPU cache.

## Memory pressure

Respond to system memory-pressure notifications:

```swift
// Warning — clear cache but keep loading.
await harness.handlePressureWarning()

// Critical — clear cache AND block all future loads.
await harness.handlePressureCritical()

// Lift the critical block when pressure subsides.
await harness.clearCriticalPressure()
```

While ``MLXMemoryHarness/criticalPressureActive`` is `true`, every
admission check fails with
``MLXLoadRejection/memoryPressureCritical``.

## Monitoring

Enable the self-monitoring loop to periodically check that MLX
active memory hasn't exceeded the configured budget:

```swift
await harness.setPollInterval(.seconds(1_500_000_000)) // 1.5 s
await harness.startMonitoring()
```

Call ``MLXMemoryHarness/stopMonitoring()`` to tear it down.
``MLXMemoryHarness/tickMonitor()`` runs a single iteration and is
`public` so tests can drive the harness tick-by-tick without
wall-clock waits.

## Testing

The harness accepts ``MLXGPUControlling`` and
``SystemMemoryReporting`` through its initializer. The production
defaults are ``LiveMLXGPU`` and ``LiveSystemMemory`` — pass mock
implementations in tests:

```swift
let mockGPU = MockMLXGPU()
let mockSys = MockSystemMemory(freeBytes: 0)
let harness = MLXMemoryHarness(gpu: mockGPU, systemMemory: mockSys)
await harness.configure(physicalRAMBytes: 8_589_934_592)

let decision = await harness.canAccept(
    estimatedAdditionalBytes: 10_000_000_000
)
XCTAssertFalse(decision.isAllowed)
```

Existing callers are source-compatible because the initializer
parameters have production defaults.

## Topics

- ``MLXMemoryHarness``
- ``MLXMemorySnapshot``
- ``MemoryBudget``
- ``MLXLoadDecision``
- ``MLXLoadRejection``
- ``MLXGPUControlling``
- ``LiveMLXGPU``
- ``SystemMemoryReporting``
- ``LiveSystemMemory``
- ``AppleSiliconDetection``
