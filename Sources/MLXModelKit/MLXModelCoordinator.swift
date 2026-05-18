import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXHuggingFace
import HuggingFace
import Tokenizers
import MLXSafety

/// A model that has been loaded into the MLX GPU backend.
///
/// Wraps an MLXLMCommon `ModelContainer` with metadata the coordinator
/// uses for admission checks and user-facing status.
public struct MLXLoadedModel: Sendable {
    /// The stable identifier for this model variant (e.g.
    /// `"my-model-4bit"`). Matches ``ModelVariant/id``.
    public let modelID: String
    /// The HuggingFace repository (e.g. `"org/My-Model-MLX-4bit"`).
    /// This is the value passed to `ModelConfiguration(id:)`.
    public let huggingFaceRepo: String
    /// The loaded model container, ready for inference via
    /// `ChatSession` or direct MLX calls.
    public let container: ModelContainer
}

/// Owns the in-process ``ModelContainer`` and serializes all
/// load, unload, and inference operations.
///
/// Single-model: loading a new variant unloads the previous one.
/// Every load is gated by a ``MLXMemoryHarness`` — call
/// ``load(modelID:huggingFaceRepo:estimatedBytes:force:)`` with
/// `force: true` to bypass the harness admission check (e.g. after
/// the user confirms a RAM-warning sheet).
///
/// ## Example
///
/// ```swift
/// let harness = MLXMemoryHarness()
/// await harness.configure(physicalRAMBytes: DeviceRAM.physical)
///
/// let coordinator = MLXModelCoordinator(harness: harness)
/// try await coordinator.load(
///     modelID: variant.id,
///     huggingFaceRepo: variant.huggingFaceRepo,
///     estimatedBytes: variant.estimatedBytes
/// )
///
/// let answer = try await coordinator.respond(
///     instructions: "You are a helpful assistant.",
///     to: "Hello!",
///     maxTokens: 512,
///     temperature: 0.7
/// )
/// ```
public actor MLXModelCoordinator {
    private let harness: MLXMemoryHarness
    private var loaded: MLXLoadedModel?
    private var loadTask: Task<Void, Error>?

    /// `true` while a load is in progress. The UI can use this to
    /// show a spinner and disable other load buttons.
    public private(set) var isLoadInFlight: Bool = false
    /// Download progress fraction (0…1), or `nil` when no load is
    /// in flight or the phase is not quantifiable.
    public private(set) var loadProgressFraction: Double?
    /// `true` while an inference call is running. The UI can use this
    /// to show a "thinking…" indicator.
    public private(set) var isInferenceInFlight: Bool = false

    /// - Parameter harness: A configured ``MLXMemoryHarness``.
    public init(harness: MLXMemoryHarness) {
        self.harness = harness
    }

    /// The identifier of the currently loaded model, or `nil`.
    public var loadedModelID: String? { loaded?.modelID }
    /// `true` if a model is currently resident.
    public func isLoaded() -> Bool { loaded != nil }

    /// Download (if needed) and load a model variant from HuggingFace.
    ///
    /// - Parameters:
    ///   - modelID: Stable identifier matching ``ModelVariant/id``.
    ///   - huggingFaceRepo: HuggingFace repository path.
    ///   - estimatedBytes: Approximate resident bytes after load.
    ///     Passed through to ``MLXMemoryHarness/canAccept(estimatedAdditionalBytes:)``.
    ///   - force: If `true`, skip the harness admission check.
    /// - Throws: ``MLXTranslatorError/harnessRejection`` if the
    ///   harness denies the load and `force` is `false`.
    /// - Throws: ``MLXTranslatorError/modelLoadFailed`` if the
    ///   HuggingFace download or MLX load fails.
    public func load(
        modelID: String,
        huggingFaceRepo: String,
        estimatedBytes: Int,
        force: Bool = false
    ) async throws {
        if !force {
            let admission = await harness.canAccept(estimatedAdditionalBytes: estimatedBytes)
            if case .rejected(let reason) = admission {
                throw MLXTranslatorError.harnessRejection(reason: reason)
            }
        }

        isLoadInFlight = true
        defer { isLoadInFlight = false }

        let configuration = ModelConfiguration(id: huggingFaceRepo)

        let (stream, continuation) = AsyncStream<Double>.makeStream()
        let progressTask = Task { [weak self] in
            for await fraction in stream {
                await self?.updateLoadProgress(fraction)
            }
        }

        let container: ModelContainer
        do {
            container = try await #huggingFaceLoadModelContainer(
                configuration: configuration,
                progressHandler: { progress in
                    continuation.yield(progress.fractionCompleted)
                }
            )
            continuation.finish()
            await progressTask.value
            loadProgressFraction = nil
        } catch {
            continuation.finish()
            await progressTask.value
            loadProgressFraction = nil
            await harness.didUnload()
            throw MLXTranslatorError.modelLoadFailed(
                modelID: modelID, reason: String(describing: error)
            )
        }

        if loaded != nil {
            await harness.didUnload()
        }
        loaded = MLXLoadedModel(
            modelID: modelID,
            huggingFaceRepo: huggingFaceRepo,
            container: container
        )
    }

    private func updateLoadProgress(_ fraction: Double) {
        loadProgressFraction = fraction
    }

    /// Unload the current model and clear MLX's memory cache.
    ///
    /// Safe to call when nothing is loaded — no-op.
    public func unload() async {
        loaded = nil
        await harness.didUnload()
    }

    /// Cancel an in-flight load task, if any. No-op otherwise.
    public func cancelLoad() {
        loadTask?.cancel()
        loadTask = nil
    }

    /// Run a one-shot text generation against the loaded model.
    ///
    /// Uses `ChatSession` from MLXLMCommon, which automatically
    /// applies the model's chat template (ChatML for EuroLLM, etc.).
    ///
    /// - Parameters:
    ///   - instructions: Optional system prompt. When non-`nil`,
    ///     `ChatSession` prepends it as a `.system` message.
    ///   - userMessage: The user's input, wrapped in a `.user` message.
    ///   - maxTokens: Generation budget (default 512).
    ///   - temperature: Sampling temperature (default 0.2).
    /// - Returns: The model's plain-text response.
    /// - Throws: ``MLXTranslatorError/noModelLoaded`` if no model is
    ///   resident. ``MLXTranslatorError/harnessRejection`` if the
    ///   harness admission check fails.
    public func respond(
        instructions: String?,
        to userMessage: String,
        maxTokens: Int = 512,
        temperature: Float = 0.2
    ) async throws -> String {
        guard let model = loaded else {
            throw MLXTranslatorError.noModelLoaded
        }

        let admission = await harness.canAccept(estimatedAdditionalBytes: 0)

        if case .rejected(let reason) = admission {
            throw MLXTranslatorError.harnessRejection(reason: reason)
        }

        isInferenceInFlight = true
        defer { isInferenceInFlight = false }

        let session = ChatSession(
            model.container,
            instructions: instructions,
            generateParameters: GenerateParameters(
                maxTokens: maxTokens,
                temperature: temperature
            )
        )

        return try await session.respond(to: userMessage)
    }
}

/// Errors thrown by ``MLXModelCoordinator`` during load and inference.
public enum MLXTranslatorError: Error {
    /// ``MLXModelCoordinator/respond(instructions:to:maxTokens:temperature:)``
    /// was called with no model loaded.
    case noModelLoaded
    /// The memory harness rejected the load request.
    /// - Parameter reason: The specific rejection reason, whose
    ///   ``MLXLoadRejection/userMessage`` can be shown to the user.
    case harnessRejection(reason: MLXLoadRejection)
    /// The HuggingFace download or MLX load failed.
    /// - Parameters:
    ///   - modelID: The variant identifier that was being loaded.
    ///   - reason: The underlying error, stringified.
    case modelLoadFailed(modelID: String, reason: String)
    /// The model's response could not be parsed into the expected
    /// JSON structure. Common with small instruction-tuned models
    /// that echo the prompt template verbatim.
    /// - Parameter raw: The raw response text (truncated to 200 chars
    ///   in ``localizedDescription``).
    case responseParseFailed(raw: String)
    /// MLX's Metal backend is unavailable on the iOS Simulator —
    /// the device-init path reads a `NULL` property and crashes.
    /// Real devices are not affected.
    case simulatorUnsupported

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
            return "MLX inference is not supported in the iOS Simulator. The Metal backend's device init reads a property that is NULL on the simulator and crashes the process. Install on a real iPhone or iPad to download and run models."
        }
    }
}
