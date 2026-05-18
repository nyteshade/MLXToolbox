# Inference Hints

Model-family-aware prompt manipulation and response cleanup.

## Overview

Some model families use special prompt prefixes to control whether
they emit an internal reasoning ("thinking") block before the final
answer. ``ThinkingModeHint`` applies these prefixes and strips the
resulting blocks from responses.

Currently supported: **Qwen3** (case-insensitive match on `"qwen3"`
in the model ID). Check ``ThinkingModeHint/supportsHint(modelID:)``
before applying.

## Thinking modes

``ThinkingMode`` controls whether a prefix is added:

| Mode | Prefix | Behavior |
|------|--------|----------|
| ``ThinkingMode/enabled`` | `/think` | Model emits a `<think>...</think>` reasoning block before the answer |
| ``ThinkingMode/disabled`` | `/no_think` | Model answers directly, no reasoning block |
| ``ThinkingMode/auto`` | _(none)_ | Model uses its default behavior |

## Applying hints

Use ``ThinkingModeHint/applyPromptPrefix(to:mode:modelID:)`` before
passing the prompt to the coordinator:

```swift
let finalPrompt = ThinkingModeHint.applyPromptPrefix(
    to: rawPrompt,
    mode: .disabled,
    modelID: "qwen3-1.7b"
)
// "/no_think\nExplain quantum computing in one paragraph."
```

Non-Qwen3 models pass through unchanged — the method returns the
original prompt when ``ThinkingModeHint/supportsHint(modelID:)``
returns `false`.

## Stripping responses

After inference, strip the thinking block with
``ThinkingModeHint/stripThinkBlock(from:)``:

```swift
let raw = "<think>Hmm, quantum computing...</think>\n\nQuantum computing uses qubits..."
let clean = ThinkingModeHint.stripThinkBlock(from: raw)
// "Quantum computing uses qubits..."
```

The regex `(?s)<think>[\s\S]*?</think>` matches case-sensitive tag
literals, including multi-line and empty blocks. Trailing whitespace
left by removed leading blocks is trimmed.

## Integration

Call `applyPromptPrefix` before inference, and `stripThinkBlock` on
the returned text:

```swift
let prefixed = ThinkingModeHint.applyPromptPrefix(
    to: userPrompt, mode: mode, modelID: modelID
)
let raw = try await coordinator.respond(
    instructions: nil, to: prefixed, modelID: modelID
)
let clean = ThinkingModeHint.stripThinkBlock(from: raw)
```

## Topics

- ``ThinkingModeHint``
- ``ThinkingMode``
