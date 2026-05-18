import Foundation

/// Pure-function helpers that operate on any pool of ``ModelVariant``
/// instances.
///
/// No global state, no singletons — each app owns its variant list
/// and passes it to the catalog helpers. This keeps the catalog
/// testable (pass any pool) and avoids coupling to a specific model
/// family.
///
/// ## Example
///
/// ```swift
/// // Which of my variants are downloaded?
/// let downloaded = ModelCatalog.onDiskVariants(in: ModelVariant.euroLLMAll)
///
/// // What's the best variant for this device?
/// let rec = ModelCatalog.recommended(
///     physicalRAMBytes: DeviceRAM.physical,
///     among: ModelVariant.euroLLMAll
/// )
///
/// // Resolve user preference to a concrete variant
/// let active = ModelCatalog.resolveActive(
///     preference: "auto",
///     physicalRAMBytes: DeviceRAM.physical,
///     in: ModelVariant.euroLLMAll
/// )
/// ```
public enum ModelCatalog {

    // MARK: - On-disk detection

    /// Check whether `variant`'s snapshots directory exists, is
    /// non-empty, and has no incomplete-download marker files.
    ///
    /// A killed download can leave `config.json` present but
    /// `safetensors` truncated — the `*.incomplete` marker files
    /// left by `swift-transformers` catch this case.
    ///
    /// - Parameter variant: The variant to check.
    /// - Returns: `true` if the variant is fully downloaded and
    ///   ready to load.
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

        guard !contents.isEmpty else { return false }

        if hasIncompleteDownloads(for: variant) {
            return false
        }

        return true
    }

    /// Scan the variant's cache directory for `*.incomplete` marker
    /// files that `swift-transformers` leaves when a download is
    /// killed or fails.
    ///
    /// - Parameter variant: The variant to scan.
    /// - Returns: `true` if any file in the cache tree has a
    ///   `.incomplete` extension.
    public static func hasIncompleteDownloads(
        for variant: ModelVariant
    ) -> Bool {
        guard let enumerator = FileManager.default.enumerator(
            at: variant.cacheDir,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else { return false }

        for case let url as URL in enumerator {
            if url.pathExtension == "incomplete" {
                return true
            }
        }
        return false
    }

    /// Recursive size of the variant's cache directory.
    ///
    /// - Parameter variant: The variant to measure.
    /// - Returns: Total bytes of all files in the cache tree, or
    ///   `nil` if the directory doesn't exist.
    public static func sizeOnDisk(
        _ variant: ModelVariant
    ) -> Int64? {
        guard let enumerator = FileManager.default.enumerator(
            at: variant.cacheDir,
            includingPropertiesForKeys: [.fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else { return nil }

        var total: Int64 = 0
        for case let url as URL in enumerator {
            guard let size = try? url.resourceValues(
                forKeys: [.fileSizeKey]
            ).fileSize else { continue }
            total += Int64(size)
        }
        return total
    }

    // MARK: - Pool queries

    /// All variants from `pool` whose snapshots are on disk.
    ///
    /// - Parameter pool: The variants to filter.
    /// - Returns: Only variants where ``isOnDisk(_:)`` returns `true`.
    public static func onDiskVariants(in pool: [ModelVariant]) -> [ModelVariant] {
        pool.filter(isOnDisk)
    }

    /// Find a variant by ID within `pool`.
    ///
    /// - Parameters:
    ///   - id: The variant ID to search for (matches ``ModelVariant/id``).
    ///   - pool: The variants to search.
    /// - Returns: The matching variant, or `nil` if not found.
    public static func find(id: String, in pool: [ModelVariant]) -> ModelVariant? {
        pool.first(where: { $0.id == id })
    }

    // MARK: - Recommendation

    /// Pick the largest variant from `pool` whose estimated memory
    /// footprint fits comfortably within `physicalRAMBytes`.
    ///
    /// Headroom is `min(25 % of RAM, 8 GB)` — the variant's
    /// ``ModelVariant/estimatedBytes`` plus headroom must be ≤ the
    /// device's physical RAM to be considered a comfortable fit.
    ///
    /// If nothing fits comfortably, the smallest variant in the pool
    /// is returned with a ``ModelRecommendation/FitWarning`` so the
    /// picker always shows *something* — the user can still load it
    /// via a `forceLoad` path.
    ///
    /// - Parameters:
    ///   - physicalRAMBytes: Total device RAM from ``DeviceRAM/physical``
    ///     or `ProcessInfo.processInfo.physicalMemory`.
    ///   - pool: The variants to evaluate.
    /// - Returns: A ``ModelRecommendation`` with the best-fit variant
    ///   and an optional ``ModelRecommendation/FitWarning``, or `nil`
    ///   if `pool` is empty.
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

    // MARK: - Preference resolution

    /// Resolve a persisted user preference to a concrete variant
    /// *that exists on disk*.
    ///
    /// When `preference` is `"auto"`, the best-fit on-disk variant
    /// is returned (via ``recommended(physicalRAMBytes:among:)``
    /// scoped to downloaded variants). When `preference` is a
    /// specific ``ModelVariant/id``, that variant is returned only
    /// if it is on disk.
    ///
    /// - Parameters:
    ///   - preference: `"auto"` or a ``ModelVariant/id`` string.
    ///   - physicalRAMBytes: Total device RAM in bytes.
    ///   - pool: The variants to resolve against.
    /// - Returns: A concrete variant, or `nil` if the preference
    ///   cannot be resolved (e.g. the named variant isn't downloaded,
    ///   or no variants are on disk for `"auto"`).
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
