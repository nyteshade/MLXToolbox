import Foundation

/// The result of ``ModelCatalog/recommended(physicalRAMBytes:among:)`` —
/// the best ``ModelVariant`` for this device plus a budget-fit
/// assessment.
///
/// The UI can use ``fitWarning`` to show a caution banner; the user
/// can override any warning via a `forceLoad` path.
public struct ModelRecommendation: Sendable {
    /// The recommended variant.
    public let variant: ModelVariant
    /// The budget-fit assessment, or `nil` if the pool was empty.
    public let fitWarning: FitWarning?
    /// The device RAM in bytes used for the recommendation.
    public let deviceRAMBytes: Int

    /// Describes how well a variant fits within the device's physical
    /// RAM budget after accounting for the catalog's configured
    /// headroom.
    public enum FitWarning: String, Sendable {
        /// Variant fits with comfortable headroom. No warning needed.
        case none
        /// Variant fits but leaves little room for other processes.
        /// On iOS this means the app is at risk of jetsam if another
        /// memory-heavy app is in the background.
        case tight
        /// Estimated resident bytes exceed the device's physical RAM.
        /// The OS may kill the process during load. Proceed at your
        /// own risk — the `forceLoad` path is available.
        case exceedsRAM
    }
}
