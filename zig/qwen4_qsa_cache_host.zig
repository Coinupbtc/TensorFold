//! CUDA QSA cache lifecycle contracts without a device or checkpoint.
test {
    _ = @import("src/families/qwen4/cuda_qsa_cache_test.zig");
    _ = @import("src/families/qwen4/cuda_qsa_compact_test.zig");
    _ = @import("src/families/qwen4/snapshot_test.zig");
    _ = @import("src/families/qwen4/lane_snapshots_test.zig");
    _ = @import("src/families/qwen4/native_host_test.zig");
}
