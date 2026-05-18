import Foundation

/// Determines whether the current process is running natively on
/// Apple Silicon (arm64). Returns `false` under Rosetta even on Apple
/// Silicon hardware — MLX requires native arm64.
///
/// The result is cached on first access.
public enum AppleSiliconDetection {
    private static let cached: Bool = {
        var size = 0
        sysctlbyname("hw.optional.arm64", nil, &size, nil, 0)
        guard size > 0 else { return false }
        var value: Int32 = 0
        var valueSize = MemoryLayout<Int32>.size
        let kr = sysctlbyname("hw.optional.arm64", &value, &valueSize, nil, 0)
        return kr == 0 && value == 1
    }()

    /// `true` on native Apple Silicon, `false` on Intel or x86_64
    /// Rosetta emulation.
    public static var isAvailable: Bool { cached }
}
