import Foundation
import MLX

/// An abstraction over the `MLX.GPU` static API so memory management
/// can be unit-tested without a real GPU.
public protocol MLXGPUControlling: Sendable {
    /// Set the GPU memory limit.
    /// - Parameters:
    ///   - bytes: The new limit in bytes.
    ///   - relaxed: If `true`, allow the limit to be raised above the
    ///     previous value without requiring a full reset.
    func setMemoryLimit(bytes: Int, relaxed: Bool)
    /// Set the GPU cache limit in bytes.
    func setCacheLimit(bytes: Int)
    /// Clear the GPU memory cache.
    func clearCache()
    /// Reset the peak-memory tracker to zero.
    func resetPeakMemory()
    /// Take a point-in-time snapshot of GPU memory usage.
    func snapshot() -> MLXMemorySnapshot
}

/// Production binding that forwards every call to `MLX.GPU`'s static
/// API.
public struct LiveMLXGPU: MLXGPUControlling {
    /// Creates a live GPU controller that forwards to `MLX.GPU`.
    public init() {}

    /// Forwards to `MLX.GPU.set(memoryLimit:relaxed:)`.
    public func setMemoryLimit(bytes: Int, relaxed: Bool) {
        MLX.GPU.set(memoryLimit: bytes, relaxed: relaxed)
    }

    /// Forwards to `MLX.GPU.set(cacheLimit:)`.
    public func setCacheLimit(bytes: Int) {
        MLX.GPU.set(cacheLimit: bytes)
    }

    /// Forwards to `MLX.GPU.clearCache()`.
    public func clearCache() {
        MLX.GPU.clearCache()
    }

    /// Forwards to `MLX.GPU.resetPeakMemory()`.
    public func resetPeakMemory() {
        MLX.GPU.resetPeakMemory()
    }

    /// Forwards to `MLX.GPU.snapshot()` and wraps the result in
    /// ``MLXMemorySnapshot``.
    public func snapshot() -> MLXMemorySnapshot {
        MLXMemorySnapshot(from: MLX.GPU.snapshot())
    }
}
