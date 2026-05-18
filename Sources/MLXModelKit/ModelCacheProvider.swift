import Foundation

/// HuggingFace hub cache root resolution. Mirrors swift-huggingface's
/// `CacheLocationProvider.defaultCacheDirectory` so on-disk checks and
/// the library's own download path stay in lockstep. If these ever drift,
/// the library would download to one directory and we'd check another.
public enum ModelCacheProvider {
    /// The directory that holds `models--<owner>--<repo>` folders.
    /// Resolution order:
    ///   1. `HF_HUB_CACHE` env var — explicit override.
    ///   2. `HF_HOME` env var + `/hub`.
    ///   3. Sandbox-aware default (caches dir on iOS, `~/.cache/huggingface/hub`
    ///      on macOS unless sandboxed).
    public static var defaultCacheDirectory: URL {
        let env = ProcessInfo.processInfo.environment

        if let hubCache = env["HF_HUB_CACHE"], !hubCache.isEmpty {
            return URL(fileURLWithPath: (hubCache as NSString).expandingTildeInPath)
        }
        if let hfHome = env["HF_HOME"], !hfHome.isEmpty {
            return URL(fileURLWithPath: (hfHome as NSString).expandingTildeInPath)
                .appendingPathComponent("hub")
        }
        #if os(macOS)
        let isSandboxed = env["APP_SANDBOX_CONTAINER_ID"] != nil
        if isSandboxed {
            return URL.cachesDirectory
                .appendingPathComponent("huggingface")
                .appendingPathComponent("hub")
        }
        return URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
            .appendingPathComponent(".cache")
            .appendingPathComponent("huggingface")
            .appendingPathComponent("hub")
        #else
        return URL.cachesDirectory
            .appendingPathComponent("huggingface")
            .appendingPathComponent("hub")
        #endif
    }
}
