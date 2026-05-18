# Startup Policy

Decide whether to auto-load a model at app launch with a pure-function
decision gate.

## Overview

``MLXAutoLoadPolicy`` is a static decision function that takes a
handful of app-state inputs via ``MLXAutoLoadPolicy/Inputs`` and
returns a single ``MLXAutoLoadDecision``. It separates policy
(should we load?) from execution (actually calling `coordinator.load()`),
making the decision logic testable and reviewable in one place.

## Running the policy

```swift
import MLXSafety
import MLXModelKit

let inputs = MLXAutoLoadPolicy.Inputs(
    isAppleSilicon: AppleSiliconDetection.isAvailable,
    physicalRAMGB: Double(DeviceRAM.physical) / 1_073_741_824,
    userOverride: nil,  // nil = use default threshold
    selectedHelperID: UserDefaults.standard.string(forKey: "helperID"),
    isOnDisk: ModelCatalog.isOnDisk(myVariant),
    harnessRefusalReason: nil,
    helpersOnDisk: ["qwen3-1.7b", "phi-4-mini-4bit"]
)

switch MLXAutoLoadPolicy.decide(inputs) {
case .shouldLoad(let modelID):
    try await coordinator.load(modelID: modelID, ...)
case .skip(let reason):
    print("Skipping auto-load: \(reason)")
}
```

## Gates

The policy runs five gates in order via
``MLXAutoLoadPolicy/decide(_:)``. The first failing gate produces
the ``MLXAutoLoadDecision/skip(reason:)``:

1. **Apple Silicon** — Must be running native arm64. Skips with
   ``MLXAutoLoadDecision/SkipReason/notAppleSilicon`` on Intel or
   Rosetta.
2. **RAM + user override** — User can explicitly enable (`true`)
   or disable (`false`) via `userOverride`. Otherwise, requires at
   least ``MLXAutoLoadPolicy/defaultRAMThresholdGB`` (16 GB).
3. **Selected helper** — A `selectedHelperID` must be set. Falls
   back to the first on-disk helper if none is selected but helpers
   are available.
4. **On-disk** — The selected variant must be downloaded.
5. **Harness** — The memory harness must not have refused the load.

## Fallback

When no helper is explicitly selected but `helpersOnDisk` is
non-empty, the policy returns ``MLXAutoLoadDecision/shouldLoad(modelID:)``
with the first on-disk helper. This avoids the user seeing "no
model selected" when they've already downloaded one.

## Topics

- ``MLXAutoLoadPolicy``
- ``MLXAutoLoadDecision``
