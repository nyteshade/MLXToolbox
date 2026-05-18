import Foundation

/// The result of ``MLXAutoLoadPolicy/decide(_:)``.
public enum MLXAutoLoadDecision: Equatable, Sendable {
    /// A model should be loaded at startup.
    case shouldLoad(modelID: String)
    /// No model should be loaded; see the reason.
    case skip(reason: SkipReason)

    /// Why the policy decided to skip auto-load.
    public enum SkipReason: Equatable, Sendable {
        /// Not running natively on Apple Silicon.
        case notAppleSilicon
        /// The device has insufficient RAM.
        case insufficientRAM(physicalGB: Double)
        /// The user has explicitly disabled auto-load.
        case explicitlyDisabled
        /// No helper model is selected.
        case noSelectedHelper
        /// No helper is selected and none are on disk.
        case noSelectedHelperNoneOnDisk
        /// The selected helper is not on disk.
        case selectedHelperNotOnDisk(modelID: String)
        /// The memory harness refused the load.
        case harnessRefused(modelID: String, reason: String)
    }
}

/// A pure-function decision policy for auto-loading a model at app
/// startup. Each gate is a standalone `Bool` or `String?` input;
/// provide them from your app's state and get a single decision back.
///
/// ## Example
///
/// ```swift
/// let inputs = MLXAutoLoadPolicy.Inputs(
///     isAppleSilicon: AppleSiliconDetection.isAvailable,
///     physicalRAMGB: Double(DeviceRAM.physical) / 1e9,
///     userOverride: nil,
///     selectedHelperID: UserDefaults.standard.string(forKey: "helperID"),
///     isOnDisk: ModelCatalog.isOnDisk(myVariant),
///     harnessRefusalReason: nil,
///     helpersOnDisk: ["phi-4-mini-4bit"]
/// )
/// let decision = MLXAutoLoadPolicy.decide(inputs)
/// ```
public enum MLXAutoLoadPolicy {

    /// The minimum physical RAM in GB recommended for auto-load.
    public static let defaultRAMThresholdGB: Double = 16

    /// All the inputs the policy needs to decide.
    public struct Inputs: Sendable {
        /// `true` if running on native Apple Silicon.
        public var isAppleSilicon: Bool
        /// Physical RAM in GB.
        public var physicalRAMGB: Double
        /// User's explicit auto-load preference: `true` to force on,
        /// `false` to force off, `nil` to use the default.
        public var userOverride: Bool?
        /// The ID of the user's selected helper model.
        public var selectedHelperID: String?
        /// Whether the selected helper is on disk.
        public var isOnDisk: Bool
        /// If the harness refused, the refusal reason string.
        public var harnessRefusalReason: String?
        /// All helper variant IDs that are currently on disk.
        public var helpersOnDisk: [String]

        /// - Parameters:
        ///   - isAppleSilicon: `AppleSiliconDetection.isAvailable`.
        ///   - physicalRAMGB: `DeviceRAM.physical` ÷ 1,073,741,824.
        ///   - userOverride: `true` to force on, `false` to force
        ///     off, `nil` to use the default threshold.
        ///   - selectedHelperID: The user's chosen helper model ID.
        ///   - isOnDisk: Whether the selected helper is downloaded.
        ///   - harnessRefusalReason: Non-`nil` if the harness refused.
        ///   - helpersOnDisk: All helper IDs currently on disk.
        public init(
            isAppleSilicon: Bool,
            physicalRAMGB: Double,
            userOverride: Bool? = nil,
            selectedHelperID: String? = nil,
            isOnDisk: Bool = false,
            harnessRefusalReason: String? = nil,
            helpersOnDisk: [String] = []
        ) {
            self.isAppleSilicon = isAppleSilicon
            self.physicalRAMGB = physicalRAMGB
            self.userOverride = userOverride
            self.selectedHelperID = selectedHelperID
            self.isOnDisk = isOnDisk
            self.harnessRefusalReason = harnessRefusalReason
            self.helpersOnDisk = helpersOnDisk
        }
    }

    /// Run all gates and produce a single decision.
    ///
    /// Gates run in order: Apple Silicon → RAM / user override →
    /// selected-helper → on-disk → harness.
    ///
    /// When no helper is selected but helpers are on disk, the policy
    /// falls back to the first on-disk helper rather than skipping.
    public static func decide(_ inputs: Inputs) -> MLXAutoLoadDecision {
        // Gate 1: Apple Silicon only.
        guard inputs.isAppleSilicon else {
            return .skip(reason: .notAppleSilicon)
        }

        // Gate 2: RAM threshold + user override.
        if let override = inputs.userOverride {
            if !override {
                return .skip(reason: .explicitlyDisabled)
            }
        } else if inputs.physicalRAMGB < defaultRAMThresholdGB {
            return .skip(reason: .insufficientRAM(
                physicalGB: inputs.physicalRAMGB
            ))
        }

        // Gate 3: Selected helper.
        guard let selectedID = inputs.selectedHelperID else {
            if let fallback = inputs.helpersOnDisk.first {
                return .shouldLoad(modelID: fallback)
            }
            return .skip(reason: .noSelectedHelperNoneOnDisk)
        }

        // Gate 4: On-disk.
        guard inputs.isOnDisk else {
            return .skip(
                reason: .selectedHelperNotOnDisk(modelID: selectedID)
            )
        }

        // Gate 5: Harness.
        if let reason = inputs.harnessRefusalReason {
            return .skip(
                reason: .harnessRefused(
                    modelID: selectedID, reason: reason
                )
            )
        }

        return .shouldLoad(modelID: selectedID)
    }
}
