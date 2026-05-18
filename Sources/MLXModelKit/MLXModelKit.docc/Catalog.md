# Catalog

Describe your models, detect what's on disk, and find the best fit
for the current device.

## Overview

``ModelVariant`` is the building block — a flat struct that describes
one selectable model variant: its HuggingFace repo, quantization,
parameter scale, estimated memory footprint, and on-disk location.

``ModelCatalog`` provides pure functions that operate on any pool of
``ModelVariant`` instances. No global state, no singletons — each app
owns its variant list and passes it to the catalog helpers.

## Defining variants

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

## On-disk detection

``ModelCatalog/isOnDisk(_:)`` checks that a variant's snapshots
directory exists, is non-empty, and has no `*.incomplete` marker
files from a killed download.

``ModelCatalog/hasIncompleteDownloads(for:)`` scans the variant's
cache directory for `*.incomplete` files — a signal that a previous
download was interrupted and the weights may be truncated.

``ModelCatalog/sizeOnDisk(_:)`` returns the total bytes of all files
in the variant's cache directory, or `nil` if it doesn't exist.

## Recommendation

``ModelCatalog/recommended(physicalRAMBytes:among:)`` picks the
largest variant that fits comfortably within the device's physical
RAM, with 25% headroom (capped at 8 GB). It returns a
``ModelRecommendation`` with a ``ModelRecommendation/FitWarning``:

```swift
let rec = ModelCatalog.recommended(
    physicalRAMBytes: DeviceRAM.physical,
    among: ModelVariant.myModels
)

switch rec?.fitWarning {
case .none:
    // Best fit — load confidently.
case .tight:
    // Fits but leaves little room. Show a caution.
case .exceedsRAM:
    // Won't fit. Offer forceLoad as an override.
case nil:
    // Pool was empty.
}
```

No variant is ever excluded — the smallest variant is always
returned, even if it exceeds RAM, so the UI can badge it with a
warning rather than showing nothing.

## Preference resolution

``ModelCatalog/resolveActive(preference:physicalRAMBytes:in:)``
takes a user preference (`"auto"` or a variant ID) and returns a
concrete variant that exists on disk:

```swift
let variant = ModelCatalog.resolveActive(
    preference: "auto",
    physicalRAMBytes: DeviceRAM.physical,
    in: ModelVariant.myModels
)
```

## Device RAM

``DeviceRAM`` provides a lookup table of 40+ Apple device models
mapped to their known physical RAM. It handles the iOS Simulator
quirk where `ProcessInfo.processInfo.physicalMemory` reports the
host Mac's RAM.

## Cache paths

``ModelCacheProvider`` resolves the HuggingFace hub cache directory,
mirroring `swift-huggingface`'s own resolution so on-disk checks
never drift from where the library downloads.

## Topics

- ``ModelVariant``
- ``ModelCatalog``
- ``ModelRecommendation``
- ``DeviceRAM``
- ``ModelCacheProvider``
