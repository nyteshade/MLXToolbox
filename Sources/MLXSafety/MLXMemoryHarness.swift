import Foundation
import MLX

// MARK: - Memory Snapshot

/// A point-in-time snapshot of MLX GPU memory usage.
///
/// All values are in bytes. Obtain a snapshot via
/// ``MLXMemoryHarness/currentSnapshot()`` or construct one directly
/// from ``MLX/GPU/Snapshot``.
public struct MLXMemorySnapshot: Equatable, Sendable {
    /// Bytes currently allocated to active MLX arrays and buffers.
    public let activeMemory: Int
    /// Bytes held in MLX's internal cache (reclaimable).
    public let cacheMemory: Int
    /// Highest `activeMemory` value since the last
    /// ``MLXMemoryHarness/configure(physicalRAMBytes:overrides:)`` call.
    public let peakMemory: Int

    /// Create a snapshot from raw values.
    public init(activeMemory: Int, cacheMemory: Int, peakMemory: Int) {
        self.activeMemory = activeMemory
        self.cacheMemory = cacheMemory
        self.peakMemory = peakMemory
    }

    /// Create a snapshot from an ``MLX/GPU/Snapshot``.
    public init(from gpuSnapshot: MLX.GPU.Snapshot) {
        self.activeMemory = gpuSnapshot.activeMemory
        self.cacheMemory = gpuSnapshot.cacheMemory
        self.peakMemory = gpuSnapshot.peakMemory
    }
}

// MARK: - Memory Budget

/// The memory budget applied to MLX via `MLX.GPU.set(memoryLimit:)`
/// and `MLX.GPU.set(cacheLimit:)`.
///
/// Use ``conservativeDefaults(physicalRAMBytes:)`` to produce a budget
/// tuned for the current device's total RAM.
public struct MemoryBudget: Equatable, Sendable {
    /// The MLX GPU memory limit in bytes.
    public let memoryLimitBytes: Int
    /// Estimated maximum wired-memory ceiling in bytes (informational).
    public let wiredLimitBytes: Int
    /// The MLX GPU cache limit in bytes.
    public let cacheLimitBytes: Int

    /// Optional overrides for the conservative defaults. Set a
    /// property to a non-`nil` value to override that specific budget
    /// component.
    public struct Overrides: Equatable, Sendable {
        /// Override the memory-limit fraction (e.g. `0.75` for 75 %).
        public var memoryLimitFraction: Double?
        /// Override the wired-limit fraction (e.g. `0.50` for 50 %).
        public var wiredLimitFraction: Double?
        /// Override the cache limit in bytes.
        public var cacheLimitBytes: Int?

        /// - Parameters:
        ///   - memoryLimitFraction: Override the memory-limit fraction.
        ///   - wiredLimitFraction: Override the wired-limit fraction.
        ///   - cacheLimitBytes: Override the cache limit in bytes.
        public init(
            memoryLimitFraction: Double? = nil,
            wiredLimitFraction: Double? = nil,
            cacheLimitBytes: Int? = nil
        ) {
            self.memoryLimitFraction = memoryLimitFraction
            self.wiredLimitFraction = wiredLimitFraction
            self.cacheLimitBytes = cacheLimitBytes
        }
    }

    /// Conservative defaults suitable for running alongside a UI process.
    ///
    /// - macOS: 60 % of physical RAM for `memoryLimit`, 40 % for `wiredLimit`.
    /// - iOS:   65 % of physical RAM for `memoryLimit`, 40 % for `wiredLimit`.
    ///
    /// Cache limit is always 256 MB.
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

    /// Resolve a budget from physical RAM with optional per-component
    /// overrides.
    public static func resolve(
        physicalRAMBytes: Int,
        overrides: Overrides
    ) -> MemoryBudget {
        var budget = conservativeDefaults(physicalRAMBytes: physicalRAMBytes)
        if let f = overrides.memoryLimitFraction {
            budget = MemoryBudget(
                memoryLimitBytes: Int(Double(physicalRAMBytes) * f),
                wiredLimitBytes: budget.wiredLimitBytes,
                cacheLimitBytes: budget.cacheLimitBytes
            )
        }
        if let f = overrides.wiredLimitFraction {
            budget = MemoryBudget(
                memoryLimitBytes: budget.memoryLimitBytes,
                wiredLimitBytes: Int(Double(physicalRAMBytes) * f),
                cacheLimitBytes: budget.cacheLimitBytes
            )
        }
        if let c = overrides.cacheLimitBytes {
            budget = MemoryBudget(
                memoryLimitBytes: budget.memoryLimitBytes,
                wiredLimitBytes: budget.wiredLimitBytes,
                cacheLimitBytes: c
            )
        }
        return budget
    }
}

// MARK: - Load Decision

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
    case wouldExceedMemoryLimit(requestedBytes: Int, budgetBytes: Int, currentBytes: Int)
    /// ``MLXMemoryHarness/configure(physicalRAMBytes:overrides:)`` has
    /// not been called.
    case notConfigured
    /// The system sent a critical memory-pressure notification;
    /// new loads are paused until
    /// ``MLXMemoryHarness/clearCriticalPressure()`` is called.
    case memoryPressureCritical
    /// The model requires more RAM than the device physically has.
    case insufficientPhysicalRAM(requiredGB: Double, machineGB: Double)
    /// The projected active memory would exceed 90 % of the budget
    /// ceiling.
    case approachingBudgetCeiling(currentBytes: Int, ceilingBytes: Int)
    /// System-wide free memory is too low to accommodate the load.
    case insufficientAvailableMemory(
        requiredBytes: Int, availableBytes: Int, modelName: String?
    )

    /// A human-readable description suitable for display in an alert
    /// or status banner.
    public var userMessage: String {
        switch self {
        case .wouldExceedMemoryLimit(let requested, let budget, let current):
            return "Loading would push MLX memory past the configured limit (request \(format(requested)) + already \(format(current)) > limit \(format(budget))). Free another model first or raise the limit."
        case .notConfigured:
            return "MLX memory harness has not been configured."
        case .memoryPressureCritical:
            return "macOS reported low memory recently. New MLX loads are paused until the system recovers."
        case .insufficientPhysicalRAM(let requiredGB, let machineGB):
            return "This model requires roughly \(String(format: "%.1f", requiredGB)) GB of RAM, but this machine only has \(String(format: "%.1f", machineGB)) GB."
        case .approachingBudgetCeiling(let current, let ceiling):
            return "MLX is near its memory ceiling (\(format(current)) / \(format(ceiling))). New loads paused; complete or unload current work first."
        case .insufficientAvailableMemory(let required, let available, let modelName):
            let label = modelName ?? "model"
            return "Not enough free system memory to load \(label) (needs \(format(required)), only \(format(available)) available). Close other applications and try again."
        }
    }

    private func format(_ bytes: Int) -> String {
        let gb = Double(bytes) / 1_073_741_824
        if gb >= 1.0 { return String(format: "%.1f GB", gb) }
        let mb = Double(bytes) / 1_048_576
        return String(format: "%.0f MB", mb)
    }
}

// MARK: - Harness

/// A single, serialized safety harness for every MLX GPU memory
/// operation.
///
/// Mitigates the known kernel-panic class where MLX wired memory
/// bypasses macOS pressure notifications. Call
/// ``configure(physicalRAMBytes:overrides:)`` once at startup, then
/// gate every model load through ``canAccept(estimatedAdditionalBytes:)``.
///
/// The harness is an `actor` — all memory checks and cache flushes
/// are serialized, so it's safe to share across the app without
/// external locking.
///
/// ## Testing
///
/// The harness accepts ``MLXGPUControlling`` and
/// ``SystemMemoryReporting`` dependencies through its initializer,
/// both with production defaults. Pass mock implementations in tests
/// to verify admission-control logic without a real GPU.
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
    private let gpu: any MLXGPUControlling
    private let systemMemory: any SystemMemoryReporting
    private let systemMemoryHeadroomFactor: Double = 1.2

    private var budget: MemoryBudget?
    private var physicalRAMBytes: Int = 0

    /// `true` after ``handlePressureCritical()`` is called; cleared by
    /// ``clearCriticalPressure()``. While active, every admission
    /// check fails with ``MLXLoadRejection/memoryPressureCritical``.
    public private(set) var criticalPressureActive: Bool = false

    private var monitoringTask: Task<Void, Never>?
    private var pollInterval: Duration = .seconds(1_500_000_000) // 1.5 seconds in nanoseconds
    private let safetyThreshold: Double = 0.90

    // MARK: - Lifecycle

    /// Creates a harness with production GPU and system-memory bindings.
    ///
    /// - Parameters:
    ///   - gpu: A ``MLXGPUControlling`` implementation. Defaults to
    ///     ``LiveMLXGPU``.
    ///   - systemMemory: A ``SystemMemoryReporting`` implementation.
    ///     Defaults to ``LiveSystemMemory``.
    public init(
        gpu: any MLXGPUControlling = LiveMLXGPU(),
        systemMemory: any SystemMemoryReporting = LiveSystemMemory()
    ) {
        self.gpu = gpu
        self.systemMemory = systemMemory
    }

    /// Idempotent setup — safe to call multiple times.
    ///
    /// Sets the GPU memory limit, cache limit, and resets peak memory
    /// to zero.
    ///
    /// - Parameters:
    ///   - physicalRAMBytes: Total device RAM in bytes.
    ///     Use ``DeviceRAM/physical`` or
    ///     `ProcessInfo.processInfo.physicalMemory`.
    ///   - overrides: Optional per-component budget overrides.
    public func configure(
        physicalRAMBytes: Int,
        overrides: MemoryBudget.Overrides = .init()
    ) {
        self.physicalRAMBytes = physicalRAMBytes
        let resolved = MemoryBudget.resolve(
            physicalRAMBytes: physicalRAMBytes,
            overrides: overrides
        )
        self.budget = resolved
        gpu.setMemoryLimit(bytes: resolved.memoryLimitBytes, relaxed: true)
        gpu.setCacheLimit(bytes: resolved.cacheLimitBytes)
        gpu.resetPeakMemory()
    }

    // MARK: - Queries

    /// The current budget, or `nil` if
    /// ``configure(physicalRAMBytes:overrides:)`` has not been called.
    public func currentBudget() -> MemoryBudget? { budget }

    /// A snapshot of MLX's current GPU memory state.
    public func currentSnapshot() -> MLXMemorySnapshot {
        gpu.snapshot()
    }

    // MARK: - Admission control

    /// Decide whether an additional `requested` bytes can be loaded
    /// into MLX without exceeding the configured budget.
    ///
    /// The check runs through several gates in order:
    /// 1. ``configure(physicalRAMBytes:overrides:)`` must have been
    ///    called.
    /// 2. ``criticalPressureActive`` must be `false`.
    /// 3. Projected MLX active memory must not exceed the budget's
    ///    `memoryLimitBytes`.
    /// 4. Projected active memory must not exceed 90 % of the budget
    ///    ceiling.
    ///
    /// For system-memory checks, use
    /// ``canAcceptAgainstSystemMemory(weightBytes:modelName:)``.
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

        let snap = gpu.snapshot()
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

    /// Pre-load check against OS-level available memory (macOS only —
    /// skipped on iOS where the kernel reclaims too aggressively for
    /// this heuristic to be useful).
    ///
    /// - Parameters:
    ///   - weightBytes: The model's weight size in bytes.
    ///   - modelName: Optional model name for the rejection message.
    /// - Returns: ``MLXLoadDecision/allowed`` or
    ///   ``MLXLoadDecision/rejected(reason:)``.
    public func canAcceptAgainstSystemMemory(
        weightBytes: Int,
        modelName: String? = nil
    ) -> MLXLoadDecision {
        #if os(iOS)
        return .allowed
        #else
        let available = systemMemory.availableBytesForProcess()
        guard available > 0 else { return .allowed }

        let headroom = Int(Double(weightBytes) * systemMemoryHeadroomFactor)
        if headroom > available {
            return .rejected(reason: .insufficientAvailableMemory(
                requiredBytes: headroom,
                availableBytes: available,
                modelName: modelName
            ))
        }
        return .allowed
        #endif
    }

    /// Check whether `entry`'s known weight size can fit in physical
    /// RAM. Assumes the harness has been configured.
    ///
    /// - Parameter weightSizeBytes: The model's weight size.
    /// - Returns: ``MLXLoadDecision/allowed`` or
    ///   ``MLXLoadDecision/rejected(reason:)`` with
    ///   ``MLXLoadRejection/insufficientPhysicalRAM``.
    public func canLoad(weightSizeBytes: Int) -> MLXLoadDecision {
        guard physicalRAMBytes > 0 else {
            return .rejected(reason: .notConfigured)
        }
        if weightSizeBytes > physicalRAMBytes {
            return .rejected(reason: .insufficientPhysicalRAM(
                requiredGB: Double(weightSizeBytes) / 1_073_741_824,
                machineGB: Double(physicalRAMBytes) / 1_073_741_824
            ))
        }
        return .allowed
    }

    // MARK: - Lifecycle hooks

    /// Call before a model load begins.
    public func willLoadModel(weightSize: Int) {}

    /// Call after a model is unloaded. Clears MLX's internal memory
    /// cache so the freed memory is immediately available.
    public func didUnloadModel(weightSize: Int) {
        gpu.clearCache()
    }

    /// Respond to a system memory-pressure warning by clearing MLX's
    /// internal cache. Does **not** block future loads.
    public func handlePressureWarning() {
        gpu.clearCache()
    }

    /// Respond to a system memory-pressure-critical notification by
    /// clearing MLX's cache and putting the harness into a critical
    /// state that rejects all future loads until
    /// ``clearCriticalPressure()`` is called.
    public func handlePressureCritical() {
        gpu.clearCache()
        criticalPressureActive = true
    }

    /// Lift the critical-pressure block and allow loads again.
    public func clearCriticalPressure() {
        criticalPressureActive = false
    }

    // MARK: - Monitoring

    /// Set the polling interval for the self-monitoring loop.
    public func setPollInterval(_ interval: Duration) {
        pollInterval = interval
    }

    /// Start the self-monitoring loop. Idempotent — no-op if already
    /// running.
    public func startMonitoring() {
        guard monitoringTask == nil else { return }
        monitoringTask = Task { [weak self] in
            await self?.monitoringLoop()
        }
    }

    /// Stop the self-monitoring loop.
    public func stopMonitoring() {
        monitoringTask?.cancel()
        monitoringTask = nil
    }

    /// Run a single monitoring iteration. Public so tests can drive
    /// the harness tick-by-tick without wall-clock waits.
    public func tickMonitor() {
        let snap = gpu.snapshot()
        guard let budget = budget else { return }
        if snap.activeMemory > budget.memoryLimitBytes {
            gpu.clearCache()
        }
    }

    private func monitoringLoop() async {
        while !Task.isCancelled {
            tickMonitor()
            try? await Task.sleep(for: pollInterval)
        }
    }
}
