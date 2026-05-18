import Foundation

/// Controls whether a model-family-aware thinking-mode prefix
/// (e.g. Qwen3's `/think` / `/no_think`) is prepended to prompts.
public enum ThinkingMode: String, Sendable {
    /// Prepends `/think` to prompts on supported models.
    case enabled
    /// Prepends `/no_think` to prompts on supported models.
    case disabled
    /// No prefix — the model uses its default behavior.
    case auto
}

/// Applies model-family-specific thinking-mode prompt prefixes and
/// strips `<think>...</think>` blocks from responses.
///
/// Currently supports Qwen3 (case-insensitive substring match on
/// `"qwen3"` in the model ID). Other model families may get their
/// own hints in the future.
public enum ThinkingModeHint {

    /// Apply the appropriate prompt prefix for `mode` if `modelID`
    /// is a model that supports thinking hints.
    ///
    /// - Returns: The modified prompt (or the original if the model
    ///   doesn't support hints or mode is `.auto`).
    public static func applyPromptPrefix(
        to prompt: String,
        mode: ThinkingMode,
        modelID: String
    ) -> String {
        guard mode != .auto, supportsHint(modelID: modelID) else {
            return prompt
        }
        switch mode {
        case .enabled:
            return "/think\n\(prompt)"
        case .disabled:
            return "/no_think\n\(prompt)"
        case .auto:
            return prompt
        }
    }

    /// `true` if `modelID` is known to support thinking-mode hints.
    public static func supportsHint(modelID: String) -> Bool {
        modelID.range(of: "qwen3", options: .caseInsensitive) != nil
    }

    /// Strip all `<think>...</think>` blocks (including empty shells
    /// and multi-line blocks) from the model's response text.
    ///
    /// The regex is `(?s)<think>[\s\S]*?</think>` — case-sensitive,
    /// tag-literal match only.
    ///
    /// - Returns: The cleaned text with trailing whitespace trimmed.
    public static func stripThinkBlock(from text: String) -> String {
        guard let regex = try? NSRegularExpression(
            pattern: "(?s)<think>[\\s\\S]*?</think>",
            options: []
        ) else { return text }

        let range = NSRange(text.startIndex..., in: text)
        let stripped = regex.stringByReplacingMatches(
            in: text,
            options: [],
            range: range,
            withTemplate: ""
        )
        return stripped.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
