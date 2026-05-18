import Foundation
import Hub
import MLX
import MLXLLM
import MLXLMCommon
import MLXSafety

/// A model that has been loaded into the MLX GPU backend.
///
/// Wraps an MLXLMCommon `ModelContainer` with metadata the coordinator
/// uses for admission checks and user-facing status.
public struct MLXLoadedModel: Sendable {
    /// The stable identifier for this model variant.
    public let modelID: String
    /// The HuggingFace repository path.
    public let huggingFaceRepo: String
    /// The loaded model container, ready for inference.
    public let container: ModelContainer
    /// Approximate weight size in bytes, if known.
    public let weightSizeBytes: Int?

    /// - Parameters:
    ///   - modelID: The stable identifier for this model variant.
    ///   - huggingFaceRepo: The HuggingFace repository path.
    ///   - container: The loaded ``ModelContainer`` from MLXLMCommon.
    ///   - weightSizeBytes: Approximate weight size for harness gating.
    public init(
        modelID: String,
        huggingFaceRepo: String,
        container: ModelContainer,
        weightSizeBytes: Int? = nil
    ) {
        self.modelID = modelID
        self.huggingFaceRepo = huggingFaceRepo
        self.container = container
        self.weightSizeBytes = weightSizeBytes
    }
}

// MARK: - InferOptions

/// Configuration for a single inference or streaming call.
public struct InferOptions: Sendable {
    /// Maximum tokens to generate (default 512).
    public var maxTokens: Int
    /// Sampling temperature (default 0.2).
    public var temperature: Float

    /// - Parameters:
    ///   - maxTokens: Maximum tokens to generate (default 512).
    ///   - temperature: Sampling temperature, 0.0–2.0 (default 0.2).
    public init(maxTokens: Int = 512, temperature: Float = 0.2) {
        self.maxTokens = maxTokens
        self.temperature = temperature
    }
}

// MARK: - Coordinator

/// Owns in-process ``ModelContainer`` instances and serializes all
/// load, unload, and inference operations.
///
/// Supports multiple concurrently-loaded models (e.g. an LLM and an
/// embedding model). Every load is gated by a ``MLXMemoryHarness``.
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
///     to: "Hello!"
/// )
/// ```
public actor MLXModelCoordinator {
    private let harness: MLXMemoryHarness
    private var loaded: [String: MLXLoadedModel] = [:]
    private var loadTasks: [String: Task<Void, Error>] = [:]

    /// `true` while any load is in progress.
    public private(set) var isLoadInFlight: Bool = false
    /// Download progress fraction (0…1), or `nil`.
    public private(set) var loadProgressFraction: Double?
    /// `true` while an inference call is running.
    public private(set) var isInferenceInFlight: Bool = false
    /// When the last inference completed.
    public private(set) var lastInferenceCompletedAt: Date?

    // MARK: - Lifecycle

    /// - Parameter harness: A configured ``MLXMemoryHarness``.
    public init(harness: MLXMemoryHarness) {
        self.harness = harness
    }

    // MARK: - Queries

    /// The first loaded model ID (convenience for single-model apps).
    public var loadedModelID: String? { loaded.first?.key }

    /// All currently loaded model IDs.
    public var loadedModelIDs: Set<String> {
        Set(loaded.keys)
    }

    /// IDs of models currently mid-load.
    public var loadingModelIDs: Set<String> {
        Set(loadTasks.keys)
    }

    /// `true` if `modelID` is currently resident.
    public func isLoaded(modelID: String) -> Bool {
        loaded[modelID] != nil
    }

    /// `true` if *any* model is currently resident.
    public func isLoaded() -> Bool {
        !loaded.isEmpty
    }

    /// All currently loaded models.
    public func loadedModels() -> [MLXLoadedModel] {
        Array(loaded.values)
    }

    // MARK: - Load

    /// Download (if needed) and load a model variant from HuggingFace.
    ///
    /// - Parameters:
    ///   - modelID: Stable identifier matching ``ModelVariant/id``.
    ///   - huggingFaceRepo: HuggingFace repository path.
    ///   - estimatedBytes: Approximate resident bytes after load.
    ///   - force: If `true`, skip the harness admission check.
    ///   - weightSizeBytes: Known weight size for physical-RAM gate.
    ///   - downloadBase: Optional custom download directory. When
    ///     `nil`, uses the default HuggingFace hub cache.
    /// - Throws: ``MLXTranslatorError`` on harness rejection or
    ///   download failure.
    public func load(
        modelID: String,
        huggingFaceRepo: String,
        estimatedBytes: Int,
        force: Bool = false,
        weightSizeBytes: Int? = nil,
        downloadBase: URL? = nil
    ) async throws {
        if !force {
            let admission = await harness.canAccept(estimatedAdditionalBytes: estimatedBytes)
            if case .rejected(let reason) = admission {
                throw MLXTranslatorError.harnessRejection(reason: reason)
            }
        }

        // Physical-RAM gate
        if let wsb = weightSizeBytes {
            let decision = await harness.canLoad(weightSizeBytes: wsb)
            if case .rejected(let reason) = decision {
                throw MLXTranslatorError.harnessRejection(reason: reason)
            }
        }

        // System-memory gate
        let sysDecision = await harness.canAcceptAgainstSystemMemory(
            weightBytes: estimatedBytes,
            modelName: modelID
        )
        if case .rejected(let reason) = sysDecision {
            throw MLXTranslatorError.harnessRejection(reason: reason)
        }

        // Re-load semantics: if the same modelID is already loaded or
        // loading, skip.
        if loaded[modelID] != nil || loadTasks[modelID] != nil {
            return
        }

        isLoadInFlight = true
        defer { isLoadInFlight = false }

        await harness.willLoadModel(weightSize: estimatedBytes)

        let configuration = ModelConfiguration(id: huggingFaceRepo)

        let (stream, continuation) = AsyncStream<Double>.makeStream()
        let progressTask = Task { [weak self] in
            for await fraction in stream {
                await self?.updateLoadProgress(fraction)
            }
        }

        let container: ModelContainer
        do {
            let hub = HubApi(downloadBase: downloadBase)
            container = try await loadModelContainer(
                hub: hub,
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
            await harness.didUnloadModel(weightSize: estimatedBytes)
            throw MLXTranslatorError.modelLoadFailed(
                modelID: modelID, reason: String(describing: error)
            )
        }

        loaded[modelID] = MLXLoadedModel(
            modelID: modelID,
            huggingFaceRepo: huggingFaceRepo,
            container: container,
            weightSizeBytes: weightSizeBytes
        )
    }

    private func updateLoadProgress(_ fraction: Double) {
        loadProgressFraction = fraction
    }

    // MARK: - Unload

    /// Unload all models and clear MLX's memory cache.
    public func unload() async {
        for (_, model) in loaded {
            await harness.didUnloadModel(weightSize: model.weightSizeBytes ?? 0)
        }
        loaded.removeAll()
    }

    /// Unload a specific model by ID. No-op if not loaded.
    public func unload(modelID: String) async {
        if let model = loaded[modelID] {
            await harness.didUnloadModel(weightSize: model.weightSizeBytes ?? 0)
            loaded[modelID] = nil
        }
    }

    // MARK: - Load task management

    /// Register an external load task so
    /// ``loadingModelIDs`` stays accurate.
    public func registerLoadTask(
        _ task: Task<Void, Error>,
        for modelID: String
    ) {
        loadTasks[modelID] = task
    }

    /// Clear a completed load task.
    public func clearLoadTask(for modelID: String) {
        loadTasks[modelID] = nil
    }

    /// Cancel an in-flight load by model ID.
    public func cancelLoad(modelID: String) {
        loadTasks[modelID]?.cancel()
        loadTasks[modelID] = nil
    }

    // MARK: - Blocking inference

    /// Run a one-shot text generation against a loaded model.
    ///
    /// Uses `ChatSession` which automatically applies the model's chat
    /// template (ChatML for EuroLLM, etc.).
    ///
    /// - Parameters:
    ///   - modelID: The model to use. Defaults to the first loaded
    ///     model (convenience for single-model apps).
    ///   - instructions: Optional system prompt.
    ///   - userMessage: The user's input.
    ///   - maxTokens: Generation budget (default 512).
    ///   - temperature: Sampling temperature (default 0.2).
    /// - Returns: The model's plain-text response.
    /// - Throws: ``MLXTranslatorError/noModelLoaded`` if the model
    ///   isn't loaded.
    public func respond(
        instructions: String?,
        to userMessage: String,
        modelID: String? = nil,
        maxTokens: Int = 512,
        temperature: Float = 0.2
    ) async throws -> String {
        let id = modelID ?? loaded.first?.key
        guard let id, let model = loaded[id] else {
            throw MLXTranslatorError.noModelLoaded
        }

        let admission = await harness.canAccept(estimatedAdditionalBytes: 0)
        if case .rejected(let reason) = admission {
            throw MLXTranslatorError.harnessRejection(reason: reason)
        }

        isInferenceInFlight = true
        defer {
            isInferenceInFlight = false
            lastInferenceCompletedAt = Date()
        }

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

    // MARK: - Streaming inference

    /// Stream a text generation token-by-token.
    ///
    /// - Parameters:
    ///   - modelID: The model to use. Defaults to the first loaded
    ///     model.
    ///   - instructions: Optional system prompt.
    ///   - userMessage: The user's input.
    ///   - options: Generation parameters.
    /// - Returns: An `AsyncThrowingStream` that yields tokens.
    public func streamResponse(
        instructions: String?,
        to userMessage: String,
        modelID: String? = nil,
        options: InferOptions = InferOptions()
    ) async throws -> AsyncThrowingStream<String, Error> {
        let id = modelID ?? loaded.first?.key
        guard let id, let model = loaded[id] else {
            throw MLXTranslatorError.noModelLoaded
        }

        let admission = await harness.canAccept(estimatedAdditionalBytes: 0)
        if case .rejected(let reason) = admission {
            throw MLXTranslatorError.harnessRejection(reason: reason)
        }

        isInferenceInFlight = true

        let session = ChatSession(
            model.container,
            instructions: instructions,
            generateParameters: GenerateParameters(
                maxTokens: options.maxTokens,
                temperature: options.temperature
            )
        )

        return AsyncThrowingStream { continuation in
            Task {
                do {
                    for try await token in session.streamResponse(to: userMessage) {
                        continuation.yield(token)
                    }
                    continuation.finish()
                    await markStreamCompleted()
                } catch {
                    continuation.finish(throwing: error)
                    await markStreamCompleted()
                }
            }
        }
    }

    /// Lifecycle hook called when a stream terminates (success or
    /// failure). Resets ``isInferenceInFlight``.
    public func markStreamCompleted() {
        isInferenceInFlight = false
        lastInferenceCompletedAt = Date()
    }
}
