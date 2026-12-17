//! The shared cache saves CUDA QSA tails and resumes growing token histories through the native snapshot hooks.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const core = @import("core");
const L = core.lanes;
const PC = core.api.prompt_cache;
const cfg = @import("config.zig");
const layout = @import("state_layout.zig");
const Rig = @import("cuda_qsa_compact_sim.zig").Rig;

const Engine = struct {
    pub const Storage = Rig.B;
    pub const State = Rig.State;
    pub const Gpu = Rig.G;
    pub const Tensor = Rig.Arena.Tensor;
    pub const Slot = struct { state: State, last: Storage.Buffer, has_logits: bool = true };
    o: struct { capacity: usize = 128, window: usize = 16, streams: usize = 1 } = .{},
    slots: []Slot,
    backend: *Storage,
    gpu: *Gpu,
    c: cfg.Config,
    config_text: []const u8 = "qsa-cache-contract",
    failed: bool = false,
    pub fn healthy(e: *const Engine) bool {
        return !e.failed;
    }
    pub fn fail(e: *Engine) void {
        e.failed = true;
    }
    pub fn lease(e: *Engine) !*Slot {
        try e.slots[0].state.reset();
        return &e.slots[0];
    }
    pub fn keep(_: *Engine, slot: *Slot, n: usize) !void {
        try slot.state.keep(n);
    }
    pub fn release(_: *Engine, slot: *Slot) !void {
        try slot.state.reset();
    }
};
const Drawer = struct {};
const Adapter = @import("lanes_adapter.zig").Adapter(Engine, Drawer, L);
const Hooks = @import("lane_snapshots.zig").Hooks(Adapter, PC);

fn sameState(full: *Rig.State, compact: *Rig.State) !void {
    try t.expectEqual(full.pos, compact.pos);
    try t.expectEqualSlices(u32, full.history(), compact.history());
    const f = full.layout.layers[1];
    const c = compact.layout.layers[1];
    const kv = full.pos * full.c.kv_heads * full.c.head_dim * 2;
    const pool = full.pos / full.c.index_ratio * full.c.index_dim * 2;
    for ([_]layout.Range{ f.key, f.value, f.pooled }, [_]layout.Range{ c.key, c.value, c.pooled }, [_]usize{ kv, kv, pool }) |fr, cr, n| {
        try t.expectEqualSlices(u8, full.buffer.backing.?[fr.offset..][0..n], compact.buffer.backing.?[cr.offset..][0..n]);
    }
    const tail = try compact.current(compact.layout.indexTail(1));
    const n = full.pos % full.c.index_ratio * full.c.index_dim * 2;
    const start = full.pos / full.c.index_ratio * full.c.index_ratio * full.c.index_dim * 2;
    try t.expectEqualSlices(u8, full.buffer.backing.?[f.index.offset + start ..][0..n], compact.buffer.backing.?[tail.offset..][0..n]);
    try t.expect(std.mem.allEqual(u8, compact.buffer.backing.?[tail.offset + n ..][0 .. tail.len - n], 0));
}

// Synthetic token histories isolate state custody; served thinking templates require the live model harness.
fn conversation(long_history: bool) !void {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/native-dense.json"), &problem);
    defer c.deinit();
    c.context = 128;
    c.ple = @splat(false);
    c.ple_count = 0;
    c.index_ratio = 4;
    var rig: Rig = .{};
    try rig.init(&c, 128, 32);
    defer rig.deinit();
    const proj = try a.alloc(u16, 64 * rig.pw);
    defer a.free(proj);
    var rng: std.Random.DefaultPrng = .init(if (long_history) 99731 else 99730);
    for (proj) |*v| v.* = @import("cuda_qsa_compact_sim.zig").f32ToBf(rng.random().float(f32) * 2 - 1);
    var full = try Rig.State.open(a, &rig.storage, &c, 128, 16, std.math.maxInt(u64));
    defer full.deinitDrained();
    try full.reset();
    var slots = [_]Engine.Slot{.{
        .state = try Rig.State.openWithLayout(a, &rig.storage, &c, try layout.Layout.ofCompact(&c, 128), 16, std.math.maxInt(u64)),
        .last = try rig.storage.allocate(c.vocab * 2),
    }};
    defer slots[0].state.deinitDrained();
    defer rig.storage.release(slots[0].last);
    var engine: Engine = .{ .slots = &slots, .backend = &rig.storage, .gpu = &rig.gpu, .c = c };
    var drawer: Drawer = .{};
    var adapter = try Adapter.init(a, &engine, &drawer);
    defer adapter.deinitDrained();
    var hooks: Hooks = .{ .adapter = &adapter };
    defer hooks.reclaimDrained();
    var store = PC.Store.init(a, hooks.snapshots(), .{ .lookahead = 0, .chunk = 16, .warm = .on }, 16 << 20);
    defer store.deinit();
    var tokens: [64]u32 = undefined;
    for (&tokens, 0..) |*v, i| v.* = @intCast(i % c.vocab);
    const ends: [3]usize = if (long_history) .{ 23, 34, 47 } else .{ 19, 30, 43 };
    var saved_at: usize = 0;
    for (ends, 0..) |end, turn| {
        var s = try L.Stream.init(a, .{ .id = "chat", .prompt = tokens[0..end], .max_new = 1 });
        defer s.deinit(a);
        const found = try store.lookup(a, s.prompt(), @intCast(end), &.{}, &.{}, &.{});
        defer a.free(found.marks);
        if (found.entry) |entry| s.reuse = .{ .saved = entry.saved, .at = entry.at };
        const lane = try adapter.acquire(&s);
        defer lane.* = .{};
        try t.expectEqual(@as(u32, @intCast(saved_at)), s.cached);
        try t.expect(!s.reuse_failed);
        try t.expectEqual(turn > 0, found.entry != null);
        if (turn > 0) try t.expect(std.mem.allEqual(u8, slots[0].last.backing.?[0 .. c.vocab * 2], @intCast(turn)));
        if (found.entry) |entry| store.resumed(entry, s.prompt(), true);
        var pos = saved_at;
        while (pos < end) {
            const n = @min(@as(usize, 7), end - pos);
            try rig.step(&full, proj, pos, n, true);
            const scores = try a.dupe(f32, rig.drv.last_scores);
            defer a.free(scores);
            const ids = try a.dupe(i32, rig.drv.last_ids);
            defer a.free(ids);
            try full.keep(n);
            try rig.step(&slots[0].state, proj, pos, n, true);
            try slots[0].state.keep(n);
            try sameState(&full, &slots[0].state);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(scores), std.mem.sliceAsBytes(rig.drv.last_scores));
            try t.expectEqualSlices(i32, ids, rig.drv.last_ids);
            pos += n;
        }
        @memset(slots[0].last.backing.?[0 .. c.vocab * 2], @intCast(turn + 1));
        try t.expect(store.keep(s.prompt(), @intCast(end), &s, &.{}, &.{}));
        const snap: *Adapter.Snap = @ptrCast(@alignCast(store.entries.items[store.entries.items.len - 1].saved));
        try t.expect(snap.compact_index and snap.last_valid);
        @memset(slots[0].last.backing.?[0 .. c.vocab * 2], 0);
        saved_at = end;
    }
    try t.expectEqual(@as(u64, 2), store.counts.hits);
    try t.expectEqual(@as(u64, 3), store.counts.kept);
}

test "Qwen4 CUDA QSA cache: short chat token history saves and resumes with exact state" {
    try conversation(false);
}

test "Qwen4 CUDA QSA cache: long chat token history saves and resumes with exact state" {
    try conversation(true);
}
