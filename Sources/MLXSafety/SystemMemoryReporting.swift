import Foundation

/// An abstraction for querying OS-level available memory, so admission
/// control can be tested without hitting Mach host statistics.
public protocol SystemMemoryReporting: Sendable {
    /// Estimated bytes the current process could allocate without
    /// triggering a system-level memory-pressure kill. Returns `0` if
    /// the value cannot be determined (callers should treat `0` as
    /// "skip this gate").
    func availableBytesForProcess() -> Int
}

/// Production binding that reads free + inactive + speculative pages
/// from Mach VM statistics.
public struct LiveSystemMemory: SystemMemoryReporting {
    /// Creates a system-memory reporter that queries Mach VM stats.
    public init() {}

    /// Reads `free + inactive + speculative` pages from Mach VM stats.
    public func availableBytesForProcess() -> Int {
        let host = mach_host_self()
        var size = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size
        )
        var vmInfo = vm_statistics64_data_t()
        let kr = withUnsafeMutablePointer(to: &vmInfo) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(size)) { intPtr in
                host_statistics64(host, HOST_VM_INFO64, intPtr, &size)
            }
        }
        guard kr == KERN_SUCCESS else { return 0 }
        let pageSize = Int(sysconf(_SC_PAGESIZE))
        return (
            Int(vmInfo.free_count)
            + Int(vmInfo.inactive_count)
            + Int(vmInfo.speculative_count)
        ) * pageSize
    }
}
