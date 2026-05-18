import Foundation

/// A provider that converts text into embedding vectors via
/// in-process MLX models.
///
/// Implementations can use ``MLXEmbeddingCoordinator`` for the
/// in-process path, or any other backend (Ollama, LM Studio, etc.).
///
/// ## Example
///
/// ```swift
/// let coordinator = MLXEmbeddingCoordinator(harness: harness)
/// try await coordinator.load(modelID: "bge-small", ...)
///
/// let vector = try await coordinator.embed(text: "Hello world")
/// print("Dimensions: \(coordinator.dimensions ?? 0)")
/// ```
public protocol MLXEmbeddingProviding: Sendable {
    /// A human-readable name for this provider.
    var providerName: String { get }
    /// The embedding model name or identifier.
    var modelName: String { get }
    /// The number of dimensions in each embedding vector, or `nil`
    /// if not yet known (the provider should determine this lazily).
    var dimensions: Int? { get }

    /// Produce an embedding vector for a single text.
    func embed(text: String) async throws -> [Float]

    /// Produce embedding vectors for a batch of texts. The default
    /// implementation calls ``embed(text:)`` sequentially.
    func embedBatch(texts: [String]) async throws -> [[Float]]

    /// Check whether the provider is available and ready.
    func isAvailable() async -> Bool
}

extension MLXEmbeddingProviding {
    /// Default implementation — calls ``embed(text:)`` sequentially.
    /// Override for batch-optimized providers that can submit all
    /// texts in a single request.
    public func embedBatch(texts: [String]) async throws -> [[Float]] {
        var results: [[Float]] = []
        results.reserveCapacity(texts.count)
        for text in texts {
            results.append(try await embed(text: text))
        }
        return results
    }
}
