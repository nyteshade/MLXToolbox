import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXEmbedders
import MLXSafety

/// Manages an in-process MLX embedding model — download, load,
/// unload, and embed.
///
/// Uses `MLXEmbedders.loadModelContainer(configuration:)` to fetch
/// and load embedding-specific models from HuggingFace, then wraps the
/// resulting ``MLXEmbedders/ModelContainer`` actor.
///
/// ## Example
///
/// ```swift
/// let coordinator = MLXEmbeddingCoordinator(harness: harness)
/// try await coordinator.load(
///     modelID: "bge-small",
///     huggingFaceRepo: "mlx-community/BGE-small-en-4bit",
///     estimatedBytes: 512_000_000
/// )
///
/// let vector = try await coordinator.embed(text: "Hello world")
/// ```
public actor MLXEmbeddingCoordinator {
    private let harness: MLXMemoryHarness
    private var modelID: String = ""
    private var estimatedBytes: Int = 0
    private var container: MLXEmbedders.ModelContainer?
    private var modelDimensions: Int?

    /// - Parameter harness: A configured ``MLXMemoryHarness``.
    public init(harness: MLXMemoryHarness) {
        self.harness = harness
    }

    /// The embedding vector dimensions, or `nil` if no model is
    /// loaded or the dimensions are not yet known.
    public var dimensions: Int? { modelDimensions }

    /// `true` if an embedding model is currently loaded.
    public private(set) var isLoaded: Bool = false

    // MARK: - Load / Unload

    /// Download (if needed) and load an embedding model.
    ///
    /// - Parameters:
    ///   - modelID: Stable identifier for this model.
    ///   - huggingFaceRepo: HuggingFace repository path.
    ///   - estimatedBytes: Approximate resident bytes after load.
    ///   - dimensions: Known embedding dimensions, or `nil` to
    ///     determine lazily on first ``embed(text:)``.
    /// - Throws: ``MLXTranslatorError`` on harness rejection or
    ///   download failure.
    public func load(
        modelID: String,
        huggingFaceRepo: String,
        estimatedBytes: Int,
        dimensions: Int? = nil
    ) async throws {
        let admission = await harness.canAccept(
            estimatedAdditionalBytes: estimatedBytes
        )
        if case .rejected(let reason) = admission {
            throw MLXTranslatorError.harnessRejection(reason: reason)
        }

        await harness.willLoadModel(weightSize: estimatedBytes)

        let configuration = MLXEmbedders.ModelConfiguration(id: huggingFaceRepo)
        do {
            container = try await MLXEmbedders.loadModelContainer(
                configuration: configuration
            )
        } catch {
            await harness.didUnloadModel(weightSize: estimatedBytes)
            throw MLXTranslatorError.modelLoadFailed(
                modelID: modelID, reason: String(describing: error)
            )
        }

        self.modelID = modelID
        self.estimatedBytes = estimatedBytes
        self.modelDimensions = dimensions
        isLoaded = true
    }

    /// Unload the embedding model and free its memory.
    public func unload() async {
        isLoaded = false
        modelDimensions = nil
        container = nil
        await harness.didUnloadModel(weightSize: estimatedBytes)
        estimatedBytes = 0
    }

    // MARK: - Embedding

    /// Produce an embedding vector for `text`.
    ///
    /// - Throws: ``MLXTranslatorError/noEmbeddingModelLoaded`` if no
    ///   model is loaded.
    public func embed(text: String) async throws -> [Float] {
        guard let container else {
            throw MLXTranslatorError.noEmbeddingModelLoaded
        }

        let admission = await harness.canAccept(
            estimatedAdditionalBytes: 0
        )
        if case .rejected(let reason) = admission {
            throw MLXTranslatorError.harnessRejection(reason: reason)
        }

        do {
            return try await container.perform { model, tokenizer, pooler in
                let tokens = tokenizer.encode(text: text)
                let mlxArray = MLXArray(tokens)
                    .expandedDimensions(axis: 0)
                let output = model.callAsFunction(
                    mlxArray, positionIds: nil, tokenTypeIds: nil,
                    attentionMask: nil)
                let pooled = pooler.callAsFunction(output)
                eval(pooled)
                return pooled.asArray(Float.self).map { $0 }
            }
        } catch {
            throw MLXTranslatorError.embeddingFailed(
                modelID: modelID,
                reason: String(describing: error)
            )
        }
    }

    /// `true` if a model is loaded and the harness is not in critical
    /// pressure state.
    public func isAvailable() async -> Bool {
        guard isLoaded else { return false }
        let decision = await harness.canAccept(
            estimatedAdditionalBytes: 0
        )
        return decision.isAllowed
    }
}
