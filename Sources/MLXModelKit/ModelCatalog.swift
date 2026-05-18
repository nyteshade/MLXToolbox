import Foundation

/// Helpers for on-disk detection and "best fit" recommendation.
/// Each app provides its own variant pool; the catalog methods are
/// pure functions that operate on any pool of `ModelVariant`.
public enum ModelCatalog {

    /// Check whether `variant`'s snapshots directory exists and is
    /// non-empty — the same signal swift-huggingface uses to decide
    /// "already downloaded."
    public static func isOnDisk(_ variant: ModelVariant) -> Bool {
        let snapshots = variant.cacheDir
            .appendingPathComponent("snapshots")
        var isDir: ObjCBool = false

        guard FileManager.default.fileExists(
            atPath: snapshots.path, isDirectory: &isDir
        ),
              isDir.boolValue
        else { return false }

        let contents = (try? FileManager.default
            .contentsOfDirectory(atPath: snapshots.path)) ?? []

        return !contents.isEmpty
    }

    /// All variants from `pool` whose snapshots are on disk.
    public static func onDiskVariants(in pool: [ModelVariant]) -> [ModelVariant] {
        pool.filter(isOnDisk)
    }

    /// Find a variant by ID within `pool`.
    public static func find(id: String, in pool: [ModelVariant]) -> ModelVariant? {
        pool.first(where: { $0.id == id })
    }

    /// "Best quality that fits": from `pool`, pick the variant with the
    /// largest `estimatedBytes` whose `estimatedBytes + headroom <=
    /// physicalRAMBytes`.
    ///
    /// Headroom is `min(25 % of RAM, 8 GB)`. If nothing fits, fall
    /// back to the smallest candidate so the picker always badges
    /// *something* when there's any choice at all.
    ///
    /// No variant is ever excluded — the recommendation always returns
    /// the best-fit variant, but the `fitWarning` field tells the UI
    /// whether to show a caution. Use `forceLoad` to override.
    public static func recommended(
        physicalRAMBytes: Int,
        among pool: [ModelVariant]
    ) -> ModelRecommendation? {
        guard !pool.isEmpty else { return nil }

        let headroom = min(
            Int(Double(physicalRAMBytes) * 0.25),
            8 * 1024 * 1024 * 1024
        )

        let fits = pool.filter {
            $0.estimatedBytes + headroom <= physicalRAMBytes
        }

        if let best = fits.max(by: { $0.estimatedBytes < $1.estimatedBytes }) {
            return ModelRecommendation(
                variant: best,
                fitWarning: .none,
                deviceRAMBytes: physicalRAMBytes
            )
        }

        let smallest = pool.min(by: {
            $0.estimatedBytes < $1.estimatedBytes
        })!

        let warning: ModelRecommendation.FitWarning =
            smallest.estimatedBytes > physicalRAMBytes
                ? .exceedsRAM
                : .tight

        return ModelRecommendation(
            variant: smallest,
            fitWarning: warning,
            deviceRAMBytes: physicalRAMBytes
        )
    }

    /// Resolve a persisted preference ("auto" or a variant id) to a
    /// concrete variant *that exists on disk* within `pool`.
    public static func resolveActive(
        preference: String,
        physicalRAMBytes: Int,
        in pool: [ModelVariant]
    ) -> ModelVariant? {
        if preference == "auto" {
            let disk = onDiskVariants(in: pool)

            guard !disk.isEmpty else { return nil }

            return recommended(
                physicalRAMBytes: physicalRAMBytes, among: disk
            )?.variant
        }

        guard let variant = find(id: preference, in: pool),
              isOnDisk(variant)
        else { return nil }

        return variant
    }
}
