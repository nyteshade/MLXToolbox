import Foundation

/// One selectable MLX model variant.
///
/// Each variant describes a specific model + quantization combination
/// available for download from HuggingFace. The struct is flat and
/// `Sendable` — pass it across actor boundaries, store it in
/// `@AppStorage` (via ``id``), and feed it to
/// ``ModelCatalog/recommended(physicalRAMBytes:among:)``.
///
/// ## Defining variants
///
/// ```swift
/// extension ModelVariant {
///     static let myModels: [ModelVariant] = [
///         ModelVariant(
///             id: "phi-4-mini-4bit",
///             displayName: "Phi-4 Mini (4-bit)",
///             huggingFaceRepo: "mlx-community/Phi-4-mini-instruct-4bit",
///             quant: .fourBit,
///             parameterScale: .b1_7,
///             estimatedBytes: Int(2.0 * 1024 * 1024 * 1024),
///             sizeOnDiskHint: "~1.2 GB"
///         ),
///     ]
/// }
/// ```
public struct ModelVariant: Identifiable, Hashable, Sendable {

    // MARK: - Quant

    /// The quantization level of a model variant.
    ///
    /// Use ``fourBit`` for quantized models (smaller download, less
    /// GPU memory, slightly reduced quality). Use ``bfloat16`` for
    /// full-precision weights (larger download, more GPU memory,
    /// highest quality).
    public enum Quant: String, Sendable {
        /// 4-bit quantized weights. Smaller and faster; recommended
        /// for most devices.
        case fourBit = "4-bit"
        /// Full bfloat16 weights. Highest quality; requires
        /// significantly more GPU memory.
        case bfloat16 = "bf16"
    }

    // MARK: - Parameter scale

    /// The parameter-count class of a model variant.
    ///
    /// Used by ``ModelCatalog/recommended(physicalRAMBytes:among:)``
    /// for coarse RAM-based filtering, and by prompt loaders to
    /// select scale-specific prompt templates.
    public enum ParameterScale: String, Sendable {
        /// ~1.7 billion parameters. Fits on all supported devices.
        case b1_7 = "1.7B"
        /// ~9 billion parameters. Fits on 11 GB+ iPads and all Macs.
        case b9 = "9B"
        /// ~22 billion parameters. Requires 16 GB+ devices.
        case b22 = "22B"
    }

    // MARK: - Properties

    /// Stable identifier used in `@AppStorage`, coordinator routing,
    /// and on-disk lookups. Choose a kebab-case name, e.g.
    /// `"phi-4-mini-4bit"`.
    public let id: String

    /// Human-readable label for Settings pickers, e.g.
    /// `"EuroLLM 9B Instruct (4-bit)"`.
    public let displayName: String

    /// HuggingFace repository path, e.g.
    /// `"stelterlab/EuroLLM-9B-Instruct-MLX-4bit"`. This is the value
    /// passed to `ModelConfiguration(id:)` when loading.
    public let huggingFaceRepo: String

    /// The quantization level — ``Quant/fourBit`` or
    /// ``Quant/bfloat16``.
    public let quant: Quant

    /// The parameter-count class — ``ParameterScale/b1_7``,
    /// ``ParameterScale/b9``, or ``ParameterScale/b22``.
    public let parameterScale: ParameterScale

    /// Approximate resident bytes after load.
    ///
    /// Used by the harness admission check and by
    /// ``ModelCatalog/recommended(physicalRAMBytes:among:)`` to decide
    /// which variant fits comfortably on the current machine.
    /// Conservative estimates are better than optimistic ones.
    public let estimatedBytes: Int

    /// Short on-disk download size hint shown in Settings pickers,
    /// e.g. `"~5.4 GB"`.
    public let sizeOnDiskHint: String

    // MARK: - Init

    /// Create a model variant descriptor.
    ///
    /// - Parameters:
    ///   - id: Stable identifier, e.g. `"phi-4-mini-4bit"`.
    ///   - displayName: Human-readable label for the UI.
    ///   - huggingFaceRepo: HuggingFace repository path.
    ///   - quant: The quantization level.
    ///   - parameterScale: The parameter-count class.
    ///   - estimatedBytes: Approximate resident bytes after load.
    ///   - sizeOnDiskHint: Short download-size label, e.g. `"~1.2 GB"`.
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

    // MARK: - Cache

    /// HuggingFace hub cache directory for this variant.
    ///
    /// Used to check "is it downloaded yet?" via
    /// ``ModelCatalog/isOnDisk(_:)`` and to delete cached weights.
    /// Rooted at ``ModelCacheProvider/defaultCacheDirectory`` so it
    /// automatically tracks the App Sandbox container.
    ///
    /// The path follows the `models--<owner>--<repo>` convention
    /// used by `swift-huggingface`.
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
