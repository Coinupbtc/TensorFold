//! Host test root for WI-28 Slice 2B zero-sync MTP7 chain and adaptive exact-BF16 QSA Split-K.
test {
    _ = @import("src/families/qwen4/metal_wi28_s2b_test.zig");
    _ = @import("src/families/qwen4/metal_wi28_s2b_live_test.zig");
}
