import Foundation

/// iOS / iPadOS device model identifier → physical RAM (bytes).
/// Used as a fallback when ProcessInfo reports the host Mac's RAM on
/// the simulator, and as a cross-check on real devices.
///
/// Sources: Apple spec sheets, Geekbench teardowns, everymac.com.
/// Devices not listed here fall back to ProcessInfo (real device) or
/// a conservative 6 GB estimate (simulator).
public enum DeviceRAM {

    /// Known device RAM in bytes, keyed by `hw.model` (e.g. "iPhone18,1").
    /// Sorted roughly newest → oldest within each family.
    private static let table: [String: Int] = {
        let gb = 1_073_741_824
        return [
            // MARK: iPhones
            "iPhone18,1": 12 * gb,  // iPhone 17 Pro Max
            "iPhone18,2": 12 * gb,  // iPhone 17 Pro
            "iPhone18,3": 11 * gb,  // iPhone 17 Air (11.5 → 11)
            "iPhone18,4":  8 * gb,  // iPhone 17
            "iPhone17,5":  8 * gb,  // iPhone 17e
            "iPhone17,1":  8 * gb,  // iPhone 16 Pro Max
            "iPhone17,2":  8 * gb,  // iPhone 16 Pro
            "iPhone17,3":  8 * gb,  // iPhone 16
            "iPhone17,4":  8 * gb,  // iPhone 16 Plus
            "iPhone16,1":  8 * gb,  // iPhone 15 Pro Max
            "iPhone16,2":  8 * gb,  // iPhone 15 Pro
            "iPhone15,4":  6 * gb,  // iPhone 15
            "iPhone15,5":  6 * gb,  // iPhone 15 Plus
            "iPhone15,2":  6 * gb,  // iPhone 14 Pro Max
            "iPhone15,3":  6 * gb,  // iPhone 14 Pro
            "iPhone14,7":  6 * gb,  // iPhone 14
            "iPhone14,8":  6 * gb,  // iPhone 14 Plus
            "iPhone14,2":  6 * gb,  // iPhone 13 Pro Max
            "iPhone14,3":  6 * gb,  // iPhone 13 Pro
            "iPhone14,4":  4 * gb,  // iPhone 13 mini
            "iPhone14,5":  4 * gb,  // iPhone 13
            "iPhone14,6":  4 * gb,  // iPhone SE (3rd gen)
            "iPhone13,2":  6 * gb,  // iPhone 12 Pro Max
            "iPhone13,3":  6 * gb,  // iPhone 12 Pro
            "iPhone13,1":  4 * gb,  // iPhone 12 mini
            "iPhone13,4":  4 * gb,  // iPhone 12
            "iPhone12,8":  4 * gb,  // iPhone SE (2nd gen)
            "iPhone12,1":  4 * gb,  // iPhone 11
            "iPhone12,3":  4 * gb,  // iPhone 11 Pro
            "iPhone12,5":  4 * gb,  // iPhone 11 Pro Max

            // MARK: iPads (M-series + A-series)
            "iPad16,3": 16 * gb,  // iPad Pro 13" M5
            "iPad16,4": 16 * gb,  // iPad Pro 13" M5 (WiFi+Cellular)
            "iPad16,5": 12 * gb,  // iPad Pro 11" M5
            "iPad16,6": 12 * gb,  // iPad Pro 11" M5 (WiFi+Cellular)
            "iPad16,1":  8 * gb,  // iPad Air M4 13"
            "iPad16,2":  8 * gb,  // iPad Air M4 11"
            "iPad14,8": 16 * gb,  // iPad Pro 13" M4
            "iPad14,9": 16 * gb,  // iPad Pro 13" M4 (WiFi+Cellular)
            "iPad14,3":  8 * gb,  // iPad Pro 11" M4
            "iPad14,4":  8 * gb,  // iPad Pro 11" M4 (WiFi+Cellular)
            "iPad14,10": 8 * gb,  // iPad Air M2 13"
            "iPad14,11": 8 * gb,  // iPad Air M2 13" (WiFi+Cellular)
            "iPad13,18": 8 * gb,  // iPad Pro 12.9" M2
            "iPad13,19": 8 * gb,  // iPad Pro 12.9" M2 (WiFi+Cellular)
            "iPad13,20": 8 * gb,  // iPad Pro 11" M2
            "iPad13,21": 8 * gb,  // iPad Pro 11" M2 (WiFi+Cellular)
            "iPad13,16": 8 * gb,  // iPad Air M1
            "iPad13,17": 8 * gb,  // iPad Air M1 (WiFi+Cellular)
            "iPad13,8":  16 * gb,  // iPad Pro 12.9" M1 (16 GB SKU)
            "iPad13,9":  16 * gb,  // iPad Pro 12.9" M1 (16 GB SKU, Cellular)
            "iPad13,4":   8 * gb,  // iPad Pro 11" M1
            "iPad13,5":   8 * gb,  // iPad Pro 11" M1 (WiFi+Cellular)
            "iPad13,10":  8 * gb,  // iPad Pro 12.9" M1 (8 GB SKU)
            "iPad13,11":  8 * gb,  // iPad Pro 12.9" M1 (8 GB SKU, Cellular)
        ]
    }()

    /// Best available physical RAM for this device in bytes.
    ///
    /// On real devices `ProcessInfo.processInfo.physicalMemory` is
    /// accurate. On the iOS Simulator it reports the host Mac's RAM,
    /// so we fall back to the device-model table. If the model isn't
    /// recognized on simulator, we assume 6 GB (the iPhone-midpoint)
    /// so recommendations are conservative rather than wildly wrong.
    public static var physical: Int {
        #if os(iOS) && targetEnvironment(simulator)
        return ramForModel(modelIdentifier(), fallback: 6 * 1_073_741_824)
        #else
        let reported = Int(ProcessInfo.processInfo.physicalMemory)
        return reported
        #endif
    }

    /// The device model identifier from `sysctl hw.model`.
    /// Returns e.g. "iPhone18,1" or "Mac16,7".
    public static func modelIdentifier() -> String {
        var size = 0
        sysctlbyname("hw.model", nil, &size, nil, 0)
        var model = [CChar](repeating: 0, count: size)
        sysctlbyname("hw.model", &model, &size, nil, 0)
        return String(cString: model)
    }

    /// Look up known RAM for `model`. Returns nil if unrecognized.
    public static func ramForModel(_ model: String) -> Int? {
        table[model]
    }

    /// Look up known RAM for `model` with a caller-supplied fallback.
    public static func ramForModel(_ model: String, fallback: Int) -> Int {
        table[model] ?? fallback
    }
}
