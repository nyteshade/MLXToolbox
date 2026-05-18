import Foundation
import MLXSafety

/// Errors thrown by ``MLXModelCoordinator`` during load, inference,
/// and embedding.
public enum MLXTranslatorError: Error {
    /// ``MLXModelCoordinator/respond(instructions:to:maxTokens:temperature:)``
    /// was called with no matching model loaded.
    case noModelLoaded
    /// The memory harness rejected the load request.
    case harnessRejection(reason: MLXLoadRejection)
    /// The HuggingFace download or MLX load failed.
    case modelLoadFailed(modelID: String, reason: String)
    /// The model's response could not be parsed into the expected
    /// JSON structure.
    case responseParseFailed(raw: String)
    /// MLX's Metal backend is unavailable on the iOS Simulator.
    case simulatorUnsupported
    /// The loaded weights are not in a format MLX can load (e.g.
    /// missing `config.json` or unrecognized quantization).
    case modelNotMLXFormat(modelID: String)
    /// The model's weight size exceeds the device's physical RAM.
    case insufficientPhysicalRAM(requiredGB: Double, machineGB: Double)
    /// No embedding model is currently loaded.
    case noEmbeddingModelLoaded
    /// The embedding model failed to produce a vector.
    case embeddingFailed(modelID: String, reason: String)

    /// A human-readable description suitable for display in alerts
    /// or status banners.
    public var localizedDescription: String {
        switch self {
        case .noModelLoaded:
            return "No model is currently loaded."
        case .harnessRejection(let reason):
            return reason.userMessage
        case .modelLoadFailed(let id, let reason):
            return "Loading '\(id)' failed: \(reason)"
        case .responseParseFailed(let raw):
            return "Could not parse model response. Raw: \(raw.prefix(200))"
        case .simulatorUnsupported:
            return "MLX inference is not supported in the iOS Simulator. Install on a real iPhone or iPad to download and run models."
        case .modelNotMLXFormat(let id):
            return "'\(id)' is not in a recognized MLX format (missing config.json or unsupported quantization)."
        case .insufficientPhysicalRAM(let requiredGB, let machineGB):
            return "This model requires roughly \(String(format: "%.1f", requiredGB)) GB of RAM, but this machine only has \(String(format: "%.1f", machineGB)) GB."
        case .noEmbeddingModelLoaded:
            return "No embedding model is currently loaded."
        case .embeddingFailed(let id, let reason):
            return "Embedding with '\(id)' failed: \(reason)"
        }
    }
}
