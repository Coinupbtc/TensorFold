const std = @import("std");
const attention = @import("cuda_attention.zig");
const scratch = @import("cuda_scratch.zig");
const t = std.testing;

const C = struct {
    pub const Driver = struct {};
    pub const Module = struct { d: *const Driver };
    pub const Stream = struct { d: *const Driver };
    pub const Function = enum { prep, pool, pool_media, scores, select, chunks, merge, gate };
    pub const DeviceBuffer = struct { d: *const Driver, ptr: u64, len: usize };
    pub const Args = struct {
        data: [32]u64 = @splat(0),
        n: usize = 0,
        pub fn add(a: *Args, value: anytype) void {
            a.data[a.n] = if (@TypeOf(value) == f32) @as(u32, @bitCast(value)) else @intCast(value);
            a.n += 1;
        }
    };
    const Launch = struct {
        const Dims = struct { x: u32, y: u32 = 1, z: u32 = 1 };
        grid: Dims,
        block: Dims,
        shared: u32,
    };
    var spans: [23][]u8 = undefined;
    var local_span: []u8 = &.{};
    var pooled_off: usize = 0;
    var calls: [7]Function = undefined;
    var count: usize = 0;
    var sparse: bool = false;
    var digest: u64 = 0;
    pub const launch = struct {
        pub fn launch(f: Function, _: Launch, _: Stream, args: *Args) !void {
            calls[count] = f;
            count += 1;
            const reads: []const usize = switch (f) {
                .prep => &.{ 0, 1, 2, 3, 4, 6 },
                .pool => &.{ 11, 1, 5, 6 },
                .pool_media => &.{ 11, 5, 6 },
                .scores => &.{ 10, 12, 1 },
                .select => &.{ 13, 1 },
                .chunks => if (sparse) &.{ 7, 8, 9, 1, 14, 15, 16 } else &.{ 7, 8, 9, 1 },
                .merge => if (sparse) &.{ 17, 18, 19, 1, 15, 16 } else &.{ 17, 18, 19, 1 },
                .gate => &.{ 20, 0 },
            };
            const writes: []const usize = switch (f) {
                .prep => &.{ 7, 8, 9, 10, 11 },
                .pool, .pool_media => &.{12},
                .scores => &.{13},
                .select => &.{ 14, 15, 16 },
                .chunks => &.{ 17, 18, 19 },
                .merge => &.{20},
                .gate => &.{ 21, 22 },
            };
            var hash: u64 = @as(u64, @backingInt(f)) + 1;
            for (reads) |i| hash = std.hash.Wyhash.hash(hash, spans[i]);
            if (f == .pool_media) hash = std.hash.Wyhash.hash(hash, local_span);
            for (writes) |i| {
                const off = if (f == .pool_media and i == 12) pooled_off else 0;
                try t.expect(std.mem.indexOfScalar(u64, args.data[0..args.n], @intFromPtr(spans[i].ptr) + off) != null);
                @memset(spans[i][off..], @truncate(hash ^ i));
            }
            digest = std.hash.Wyhash.hash(digest, std.mem.asBytes(&hash));
        }
    };
};

const K = attention.Kernels(C);
const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    d: *C.Driver,
    buffers: *[23]C.DeviceBuffer,
    views: [23]K.View,
    z: attention.Sizes,
    p: attention.Call,
    g: attention.Geometry,

    fn open(rows: usize, start: usize, gate: bool, planned: bool, retain: bool) !Fixture {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const d = try a.create(C.Driver);
        d.* = .{};
        const buffers = try a.create([23]C.DeviceBuffer);
        const g: attention.Geometry = .{ .heads = 2, .kv = 1, .index_heads = 1, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 2 };
        const p: attention.Call = .{ .rows = rows, .start = start, .capacity = 64, .eps = 1e-6, .gate = gate, .phase_scratch = planned, .retain_scratch = retain };
        const z = try attention.sizes(g, p);
        const layout = try scratch.layout(z, p);
        const shared = try a.alignedAlloc(u8, .@"16", layout.stats.peak);
        @memset(shared, 0);
        var out: Fixture = .{ .arena = arena, .d = d, .buffers = buffers, .views = undefined, .z = z, .p = p, .g = g };
        for (&out.views, buffers, z.bytes, 0..) |*v, *b, n, i| {
            if (planned and scratch.slot(i) != null) {
                const slot = scratch.slot(i).?;
                b.* = .{ .d = d, .ptr = @intFromPtr(shared.ptr), .len = shared.len };
                v.* = .{ .buffer = b, .offset = layout.offsets[slot], .len = layout.requests[slot].bytes };
            } else {
                const bytes = try a.alignedAlloc(u8, .@"16", n);
                @memset(bytes, if (scratch.slot(i) == null or i == 1) @as(u8, @intCast(i + 37)) else 0);
                b.* = .{ .d = d, .ptr = @intFromPtr(bytes.ptr), .len = n };
                v.* = .{ .buffer = b, .len = n };
            }
        }
        const pos = out.views[1];
        const pos_ptr: [*]u8 = @ptrFromInt(pos.buffer.ptr + pos.offset);
        @memset(pos_ptr[0..4], 38);
        out.arena = arena;
        return out;
    }

    fn close(f: *Fixture) void {
        f.arena.deinit();
    }

    fn run(f: *Fixture) !u64 {
        C.count = 0;
        C.digest = 0;
        C.sparse = f.z.sparse;
        for (f.views, 0..) |v, i| {
            const ptr: [*]u8 = @ptrFromInt(v.buffer.ptr + v.offset);
            C.spans[i] = ptr[0..v.len];
        }
        const k: K = .{ .attention = .{ .d = f.d }, .batch = .{ .d = f.d }, .f = .{ .prep, .pool, .scores, .select, .chunks, .merge, .gate } };
        try k.encode(.{ .d = f.d }, f.g, f.p, f.views);
        const want: []const C.Function = if (f.z.sparse)
            (if (f.p.gate) &.{ .prep, .pool, .scores, .select, .chunks, .merge, .gate } else &.{ .prep, .pool, .scores, .select, .chunks, .merge })
        else
            (if (f.p.gate) &.{ .prep, .pool, .chunks, .merge, .gate } else &.{ .prep, .pool, .chunks, .merge });
        try t.expectEqualSlices(C.Function, want, C.calls[0..C.count]);
        return C.digest;
    }
};

test "Qwen4 scratch lifetime: production QSA dispatch order and operand bytes equal separate storage" {
    for ([_]usize{ 1, 4, 16 }) |rows| for ([_]usize{ 0, 32 }) |start| {
        for ([_]bool{ false, true }) |gate| for ([_]bool{ false, true }) |retain| {
            var before = try Fixture.open(rows, start, gate, false, retain);
            defer before.close();
            var after = try Fixture.open(rows, start, gate, true, retain);
            defer after.close();
            const expected = try before.run();
            const output = if (gate) 21 else @as(usize, 20);
            const want = try t.allocator.dupe(u8, C.spans[output]);
            defer t.allocator.free(want);
            try t.expectEqual(expected, try after.run());
            try t.expectEqualSlices(u8, want, C.spans[output]);
        };
    };
}

test "Qwen4 scratch lifetime: production encoder rejects live, persistent, trace and unaligned aliases" {
    var f = try Fixture.open(16, 32, false, true, false);
    defer f.close();
    const original = f.views;
    f.views[18] = f.views[19];
    try t.expectError(error.Qwen4AttentionAlias, f.run());
    try t.expectEqual(@as(usize, 0), C.count);
    f.views = original;
    f.views[7] = f.views[8];
    try t.expectError(error.Qwen4AttentionAlias, f.run());
    f.views = original;
    f.views[7].offset += 2;
    f.views[7].len -= 2;
    try t.expectError(error.Qwen4AttentionBuffer, f.run());
    f.views = original;
    f.views[7].buffer = f.views[0].buffer;
    f.views[7].offset = 2;
    try t.expectError(error.Qwen4AttentionAlignment, f.run());
    f.views = original;
    f.p.retain_scratch = true;
    try t.expectError(error.Qwen4AttentionAlias, f.run());
    f.p.retain_scratch = false;
    f.p.phase_scratch = false;
    try t.expectError(error.Qwen4AttentionBuffer, f.run());
    try t.expectEqual(@as(usize, 0), C.count);
}

test "Qwen4 scratch lifetime: compact encoder preserves phase-planned scratch and rejects compact aliases" {
    for ([_]usize{ 4, 16 }) |rows| for ([_]usize{ 0, 32 }) |start| {
        for ([_]bool{ false, true }) |gate| for ([_]bool{ false, true }) |retain| {
            var before = try Fixture.open(rows, start, gate, false, retain);
            defer before.close();
            var after = try Fixture.open(rows, start, gate, true, retain);
            defer after.close();
            const raw_len = try attention.compactRawSpan(before.g, start, rows);
            const raw_a = try before.arena.allocator().alignedAlloc(u8, .@"16", raw_len);
            const raw_b = try after.arena.allocator().alignedAlloc(u8, .@"16", raw_len);
            @memset(raw_a, 48);
            @memset(raw_b, 48);
            before.buffers[11] = .{ .d = before.d, .ptr = @intFromPtr(raw_a.ptr), .len = raw_len };
            before.views[11] = .{ .buffer = &before.buffers[11], .len = raw_len };
            after.buffers[11] = .{ .d = after.d, .ptr = @intFromPtr(raw_b.ptr), .len = raw_len };
            after.views[11] = .{ .buffer = &after.buffers[11], .len = raw_len };
            var local_bytes: [4]u8 align(4) = @splat(19);
            const local_a: C.DeviceBuffer = .{ .d = before.d, .ptr = @intFromPtr(&local_bytes), .len = 4 };
            const local_b: C.DeviceBuffer = .{ .d = after.d, .ptr = @intFromPtr(&local_bytes), .len = 4 };
            const local_view_a: K.View = .{ .buffer = &local_a, .len = 4 };
            const local_view_b: K.View = .{ .buffer = &local_b, .len = 4 };

            const runCompact = struct {
                fn go(f: *Fixture, lv: K.View) !u64 {
                    C.count = 0;
                    C.digest = 0;
                    C.sparse = f.z.sparse;
                    C.pooled_off = (f.p.start / f.g.ratio) * f.g.index_dim * 2;
                    const lp: [*]u8 = @ptrFromInt(lv.buffer.ptr + lv.offset);
                    C.local_span = lp[0..lv.len];
                    for (f.views, 0..) |v, i| {
                        const ptr: [*]u8 = @ptrFromInt(v.buffer.ptr + v.offset);
                        C.spans[i] = ptr[0..v.len];
                    }
                    const k: K = .{ .attention = .{ .d = f.d }, .batch = .{ .d = f.d }, .f = .{ .prep, .pool, .scores, .select, .chunks, .merge, .gate }, .pool_media = .pool_media };
                    try k.encodeCompact(.{ .d = f.d }, f.g, f.p, f.views, lv);
                    return C.digest;
                }
            }.go;

            const expected = try runCompact(&before, local_view_a);
            const output = if (gate) 21 else @as(usize, 20);
            const want = try t.allocator.dupe(u8, C.spans[output]);
            defer t.allocator.free(want);
            try t.expectEqual(expected, try runCompact(&after, local_view_b));
            try t.expectEqualSlices(u8, want, C.spans[output]);
            if (rows == 16 and start == 32 and !gate and !retain) {
                try t.expectError(error.Qwen4AttentionAlias, runCompact(&after, after.views[1]));
                try t.expectEqual(@as(usize, 0), C.count);
                var aliased = after.views;
                aliased[11] = aliased[7];
                const saved = after.views;
                after.views = aliased;
                defer after.views = saved;
                try t.expectError(error.Qwen4AttentionAlias, runCompact(&after, local_view_b));
                try t.expectEqual(@as(usize, 0), C.count);
            }
        };
    };
}
