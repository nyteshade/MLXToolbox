import Foundation
import MLX

/// Total free plus reclaimable system memory in bytes, read from Mach
/// VM statistics.
///
/// Uses `free_count + inactive_count` — inactive pages can be reclaimed
/// by the kernel before swapping, so they count as available for
/// practical purposes.
///
/// Returns zero if the Mach host-statistics call fails (extremely rare
/// on a running system).
public func freeSystemMemoryBytes() -> Int {
    let host = mach_host_self()
    var size = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
    var vmInfo = vm_statistics64_data_t()
    let kr = withUnsafeMutablePointer(to: &vmInfo) { ptr in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(size)) { intPtr in
            host_statistics64(host, HOST_VM_INFO64, intPtr, &size)
        }
    }
    guard kr == KERN_SUCCESS else { return 0 }
    let pageSize = Int(sysconf(_SC_PAGESIZE))
    return (Int(vmInfo.free_count) + Int(vmInfo.inactive_count)) * pageSize
}

/// A point-in-time snapshot of MLX GPU memory usage.
///
/// All values are in bytes. Obtain a snapshot via
/// ``MLXMemoryHarness/currentSnapshot()`` or construct one directly
/// from ``MLX/Memory/Snapshot``.
public struct MLXMemorySnapshot: Equatable, Sendable {
    /// Bytes currently allocated to active MLX arrays and buffers.
    public let activeMemory: Int
    /// Bytes held in MLX's internal cache (reclaimable).
    public let cacheMemory: Int
    /// Highest `activeMemory` value since the last
    /// ``MLXMemoryHarness/configure(physicalRAMBytes:)`` call.
    public let peakMemory: Int

    /// Create a snapshot from raw values.
    public init(activeMemory: Int, cacheMemory: Int, peakMemory: Int) {
        self.activeMemory = activeMemory
        self.cacheMemory = cacheMemory
        self.peakMemory = peakMemory
    }

    /// Create a snapshot from an ``MLX/Memory/Snapshot``.
    public init(from gpuSnapshot: MLX.Memory.Snapshot) {
        self.activeMemory = gpuSnapshot.activeMemory
        self.cacheMemory = gpuSnapshot.cacheMemory
        self.peakMemory = gpuSnapshot.peakMemory
    }
}

/// The memory budget applied to MLX via `MLX.Memory.memoryLimit` and
/// `MLX.Memory.cacheLimit`.
///
/// Use ``conservativeDefaults(physicalRAMBytes:)`` to produce a budget
/// tuned for the current device's total RAM.
public struct MemoryBudget: Equatable, Sendable {
    /// The `MLX.Memory.memoryLimit` in bytes.
    public let memoryLimitBytes: Int
    /// Estimated maximum wired-memory ceiling in bytes (informational;
    /// MLX does not have a direct wired-limit setter).
    public let wiredLimitBytes: Int
    /// The `MLX.Memory.cacheLimit` in bytes.
    public let cacheLimitBytes: Int

    /// Conservative defaults suitable for running alongside a UI process.
    ///
    /// - macOS: 60 % of physical RAM for `memoryLimit`, 40 % for `wiredLimit`.
    /// - iOS:   65 % of physical RAM for `memoryLimit`, 40 % for `wiredLimit`.
    ///
    /// Cache limit is always 256 MB.
    ///
    /// - Parameter physicalRAMBytes: Total device RAM from
    ///   `ProcessInfo.processInfo.physicalMemory` or ``DeviceRAM/physical``.
    public static func conservativeDefaults(physicalRAMBytes: Int) -> MemoryBudget {
        #if os(iOS)
        let memoryShare = 0.65
        let wiredShare  = 0.40
        #else
        let memoryShare = 0.60
        let wiredShare  = 0.40
        #endif
        return MemoryBudget(
            memoryLimitBytes: Int(Double(physicalRAMBytes) * memoryShare),
            wiredLimitBytes: Int(Double(physicalRAMBytes) * wiredShare),
            cacheLimitBytes: 256 * 1024 * 1024
        )
    }
}

/// The result of a ``MLXMemoryHarness/canAccept(estimatedAdditionalBytes:)``
/// admission check.
public enum MLXLoadDecision: Equatable, Sendable {
    /// The requested load is within budget.
    case allowed
    /// The requested load was denied; see the associated ``MLXLoadRejection``
    /// for a user-presentable reason.
    case rejected(reason: MLXLoadRejection)

    /// `true` if the decision is ``allowed``.
    public var isAllowed: Bool {
        if case .allowed = self { return true }
        return false
    }
}

/// Why the harness rejected a model-load request.
///
/// Each case carries enough context to build a user-facing message
/// via ``userMessage``.
public enum MLXLoadRejection: Equatable, Sendable {
    /// The projected active memory would exceed the configured budget.
    /// - Parameters:
    ///   - requestedBytes: The model's estimated resident size.
    ///   - budgetBytes: The current `MLX.Memory.memoryLimit`.
    ///   - currentBytes: MLX's current `activeMemory`.
    case wouldExceedMemoryLimit(requestedBytes: Int, budgetBytes: Int, currentBytes: Int)
    /// ``MLXMemoryHarness/configure(physicalRAMBytes:)`` has not been called.
    case notConfigured
    /// The system sent a critical memory-pressure notification;
    /// new loads are paused until
    /// ``MLXMemoryHarness/clearCriticalPressure()`` is called.
    case memoryPressureCritical
    /// The projected active memory would exceed 90 % of the budget
    /// ceiling (too close for comfort).
    /// - Parameters:
    ///   - currentBytes: MLX's current `activeMemory`.
    ///   - ceilingBytes: The 90 % safety ceiling (`budget × 0.9`).
    case approachingBudgetCeiling(currentBytes: Int, ceilingBytes: Int)
    /// macOS system-wide free pages are too low to accommodate the
    /// requested load. Not sent on iOS (the kernel reclaims too
    /// aggressively for this heuristic to be useful).
    /// - Parameters:
    ///   - requestedBytes: The model's estimated resident size.
    ///   - availableBytes: The Mach-derived free + inactive page count.
    case freeMemoryLow(requestedBytes: Int, availableBytes: Int)

    /// A human-readable description of the rejection, suitable for
    /// display in an alert or status banner.
    public var userMessage: String {
        switch self {
        case .wouldExceedMemoryLimit(let requested, let budget, let current):
            return "Loading would push MLX memory past the configured limit (request \(format(requested)) + already \(format(current)) > limit \(format(budget))). Free another model first or raise the limit."
        case .notConfigured:
            return "MLX memory harness has not been configured."
        case .memoryPressureCritical:
            return "macOS reported low memory recently. New MLX loads are paused until the system recovers."
        case .approachingBudgetCeiling(let current, let ceiling):
            return "MLX is near its memory ceiling (\(format(current)) / \(format(ceiling))). New loads paused; complete or unload current work first."
        case .freeMemoryLow(let requested, let available):
            return "System does not have enough free memory to load the model (needs \(format(requested)), only \(format(available)) available). Close other applications and try again."
        }
    }

    private func format(_ bytes: Int) -> String {
        let gb = Double(bytes) / 1_073_741_824
        if gb >= 1.0 { return String(format: "%.1f GB", gb) }
        let mb = Double(bytes) / 1_048_576
        return String(format: "%.0f MB", mb)
    }
}

/// A single, serialized safety harness for every MLX GPU memory
/// operation.
///
/// Mitigates the known kernel-panic class where MLX wired memory
/// bypasses macOS pressure notifications. Call
/// ``configure(physicalRAMBytes:)`` once at startup, then gate every
/// model load through ``canAccept(estimatedAdditionalBytes:)``.
///
/// The harness is an `actor` — all memory checks and cache flushes
/// are serialized, so it's safe to share across the app without
/// external locking.
///
/// ## Example
///
/// ```swift
/// let harness = MLXMemoryHarness()
/// await harness.configure(physicalRAMBytes: DeviceRAM.physical)
///
/// let decision = await harness.canAccept(estimatedAdditionalBytes: 6_000_000_000)
/// if case .rejected(let reason) = decision {
///     showAlert(reason.userMessage)
///     return
/// }
/// // proceed with load...
/// ```
public actor MLXMemoryHarness {
    private var budget: MemoryBudget?
    private var physicalRAMBytes: Int = 0

    /// `true` after ``handlePressureCritical()`` is called; cleared by
    /// ``clearCriticalPressure()``. While active, every admission
    /// check fails with ``MLXLoadRejection/memoryPressureCritical``.
    public private(set) var criticalPressureActive: Bool = false

    private let safetyThreshold: Double = 0.90
    private let freeMemoryThreshold: Double = 0.85

    /// Creates an unconfigured harness. Call
    /// ``configure(physicalRAMBytes:)`` before use.
    public init() {}

    /// Idempotent setup — safe to call multiple times.
    ///
    /// Sets `MLX.Memory.memoryLimit`, `MLX.Memory.cacheLimit`, and
    /// resets `MLX.Memory.peakMemory` to zero.
    ///
    /// - Parameter physicalRAMBytes: Total device RAM in bytes.
    ///   Use ``DeviceRAM/physical`` or
    ///   `ProcessInfo.processInfo.physicalMemory`.
    public func configure(physicalRAMBytes: Int) {
        self.physicalRAMBytes = physicalRAMBytes
        let resolved = MemoryBudget.conservativeDefaults(physicalRAMBytes: physicalRAMBytes)
        self.budget = resolved
        MLX.Memory.memoryLimit = resolved.memoryLimitBytes
        MLX.Memory.cacheLimit = resolved.cacheLimitBytes
        MLX.Memory.peakMemory = 0
    }

    /// The current budget, or `nil` if ``configure(physicalRAMBytes:)``
    /// has not been called.
    public func currentBudget() -> MemoryBudget? { budget }

    /// A snapshot of MLX's current GPU memory state.
    public func currentSnapshot() -> MLXMemorySnapshot {
        MLXMemorySnapshot(from: MLX.Memory.snapshot())
    }

    /// Decide whether an additional `requested` bytes can be loaded
    /// into MLX without exceeding the configured budget.
    ///
    /// The check runs through several gates in order:
    /// 1. ``configure(physicalRAMBytes:)`` must have been called.
    /// 2. ``criticalPressureActive`` must be `false`.
    /// 3. On **macOS only**, Mach-derived system free memory must
    ///    have at least 85 % of the requested bytes available (iOS
    ///    skips this — the kernel reclaims too aggressively for the
    ///    heuristic to be useful).
    /// 4. Projected MLX active memory (`current + requested`) must
    ///    not exceed the budget's `memoryLimitBytes`.
    /// 5. Projected active memory must not exceed 90 % of the budget
    ///    ceiling.
    ///
    /// - Parameter requested: Estimated resident bytes the new model
    ///   will consume.
    /// - Returns: ``MLXLoadDecision/allowed`` or
    ///   ``MLXLoadDecision/rejected(reason:)``.
    public func canAccept(estimatedAdditionalBytes requested: Int) -> MLXLoadDecision {
        guard let budget = budget else { return .rejected(reason: .notConfigured) }
        if criticalPressureActive {
            return .rejected(reason: .memoryPressureCritical)
        }

        #if !os(iOS)
        let available = freeSystemMemoryBytes()
        let headroom = Int(Double(available) * freeMemoryThreshold)
        if requested > headroom {
            return .rejected(reason: .freeMemoryLow(
                requestedBytes: requested,
                availableBytes: available
            ))
        }
        #endif

        let snap = MLX.Memory.snapshot()
        let projected = snap.activeMemory + requested
        if projected > budget.memoryLimitBytes {
            return .rejected(reason: .wouldExceedMemoryLimit(
                requestedBytes: requested,
                budgetBytes: budget.memoryLimitBytes,
                currentBytes: snap.activeMemory
            ))
        }
        let ceiling = Int(Double(budget.memoryLimitBytes) * safetyThreshold)
        if projected > ceiling {
            return .rejected(reason: .approachingBudgetCeiling(
                currentBytes: snap.activeMemory,
                ceilingBytes: ceiling
            ))
        }
        return .allowed
    }

    /// Call after a model is unloaded. Clears MLX's internal memory
    /// cache so the freed memory is immediately available.
    public func didUnload() {
        MLX.Memory.clearCache()
    }

    /// Respond to a system memory-pressure warning by clearing MLX's
    /// internal cache. Does **not** block future loads.
    public func handlePressureWarning() {
        MLX.Memory.clearCache()
    }

    /// Respond to a system memory-pressure-critical notification by
    /// clearing MLX's cache and putting the harness into a critical
    /// state that rejects all future loads until
    /// ``clearCriticalPressure()`` is called.
    public func handlePressureCritical() {
        MLX.Memory.clearCache()
        criticalPressureActive = true
    }

    /// Lift the critical-pressure block and allow loads again.
    public func clearCriticalPressure() {
        criticalPressureActive = false
    }
}
