import Foundation

/// One selectable MLX model variant. Drives both model-load decisions
/// and Settings model pickers. Keep this struct flat so catalogs stay
/// readable.
public struct ModelVariant: Identifiable, Hashable, Sendable {
    public enum Quant: String, Sendable {
        case fourBit = "4-bit"
        case bfloat16 = "bf16"
    }

    public enum ParameterScale: String, Sendable {
        case b1_7 = "1.7B"
        case b9 = "9B"
        case b22 = "22B"
    }

    /// Stable identifier used in `@AppStorage`, coordinator routing,
    /// and on-disk lookups.
    public let id: String

    /// Human-readable label for Settings, e.g. "EuroLLM 9B Instruct (4-bit)".
    public let displayName: String

    /// HuggingFace repo path, e.g. `stelterlab/EuroLLM-9B-Instruct-MLX-4bit`.
    public let huggingFaceRepo: String

    public let quant: Quant
    public let parameterScale: ParameterScale

    /// Approximate resident bytes after load. Used by the harness
    /// admission check and by `ModelCatalog.recommended` to decide which
    /// variant fits comfortably on the current machine.
    public let estimatedBytes: Int

    /// Short on-disk size hint shown in the picker, e.g. "~5.4 GB".
    public let sizeOnDiskHint: String

    public init(
        id: String,
        displayName: String,
        huggingFaceRepo: String,
        quant: Quant,
        parameterScale: ParameterScale,
        estimatedBytes: Int,
        sizeOnDiskHint: String
    ) {
        self.id = id
        self.displayName = displayName
        self.huggingFaceRepo = huggingFaceRepo
        self.quant = quant
        self.parameterScale = parameterScale
        self.estimatedBytes = estimatedBytes
        self.sizeOnDiskHint = sizeOnDiskHint
    }

    /// HuggingFace hub cache directory for this variant — used to check
    /// "is it downloaded yet?" and to delete cached weights. Rooted at
    /// `ModelCacheProvider.defaultCacheDirectory` so it tracks the App
    /// Sandbox container automatically.
    public var cacheDir: URL {
        let parts = huggingFaceRepo.split(separator: "/")
        let folder: String
        if parts.count == 2 {
            folder = "models--\(parts[0])--\(parts[1])"
        } else {
            folder = "models--\(huggingFaceRepo.replacingOccurrences(of: "/", with: "--"))"
        }
        return ModelCacheProvider.defaultCacheDirectory.appendingPathComponent(folder)
    }
}
