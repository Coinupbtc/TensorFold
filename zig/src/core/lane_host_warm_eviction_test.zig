//! Virtual device charges exercise the real host's reply, interrupted warm and completed warm retention paths.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const api = @import("engine_api.zig");
const Rig = @import("lane_host_reply_keep_test.zig").Rig;

fn charge(at: u32, head: bool, compact: bool) u64 {
    const n: u64 = at;
    const frame = 30 * (3 * 8192 * 2 + 32 * 128 * 128 * 4) + 3 * 3 * 8192 * 2;
    const tail: u64 = if (compact) 10 * 3 * 128 * 2 else 0;
    const raw: u64 = if (compact) 0 else 10 * n * 128 * 2;
    const target = frame + tail + 10 * n * 2 * 256 * 4 + raw + 10 * (n / 4) * 128 * 2 + 248320 * 2;
    const mtp = if (head) n * (2 * 256 * 4 + 128 * 2) + (n / 4) * 128 * 2 else 0;
    return target + mtp + n * 4 + 256;
}
fn compactCharge(at: u32, head: bool) u64 {
    return charge(at, head, true);
}
fn fullCharge(at: u32, head: bool) u64 {
    return charge(at, head, false);
}

const Reply = @import("lane_host_reply_keep_test.zig").Reply;
const Arrival = struct {
    engine: api.Engine,
    request: *const api.Request,
    reply: *Reply,
    id: api.Id,
    fn submit(ptr: *anyopaque) !void {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        try self.engine.submit(self.id, self.request, .{ .ctx = self.reply, .event = Reply.event });
    }
};

fn replay(compact: bool, thinking: bool, idle: bool) !void {
    const r = try Rig.open(a, false, false, true);
    defer r.close(a);
    r.target.virtual_charge = if (compact) compactCharge else fullCharge;
    r.store.rules = .{ .lookahead = 0, .chunk = 16, .warm = .on };
    r.store.budget = 2048 << 20;
    r.host.info_.warm_turns = true;
    try r.host.start();
    const prompt_len: u32 = if (thinking) 28587 else 28588;
    const reply_len: u32 = if (thinking) 128 else 64;
    const prompt = try a.alloc(u32, prompt_len);
    defer a.free(prompt);
    for (prompt, 0..) |*v, i| v.* = @intCast(i % 97 + 1);
    const request: api.Request = .{ .prompt = prompt, .history_len = 28583, .max_tokens = reply_len };
    var first = try r.turn(1, &request);
    defer first.deinit();
    try t.expectEqual(@as(u32, 0), first.cached);
    var second = try r.turn(2, &request);
    defer second.deinit();
    try t.expectEqual(@as(u32, 28583), second.cached);
    try t.expectEqualSlices(u32, first.tokens.items, second.tokens.items);
    const warm = try a.alloc(u32, if (thinking) 28593 else prompt.len + first.tokens.items.len + 5);
    defer a.free(warm);
    if (thinking) {
        @memcpy(warm[0..28583], prompt[0..28583]);
        @memset(warm[28583..], 101);
    } else {
        @memcpy(warm[0..prompt.len], prompt);
        @memcpy(warm[prompt.len..][0..first.tokens.items.len], first.tokens.items);
        @memset(warm[prompt.len + first.tokens.items.len ..], 101);
    }
    for (0..2) |pass| {
        var next: Reply = .{};
        defer next.deinit();
        var arrival: Arrival = .{ .engine = r.host.engine(), .request = &request, .reply = &next, .id = @intCast(pass + 3) };
        r.target.interrupt_hook = if (pass == 1 and idle) null else Arrival.submit;
        r.target.interrupt_ctx = &arrival;
        const from = r.store.find(warm, &.{}, &.{}).?.at;
        r.target.interrupt_at = if (pass == 1 and idle) null else if (pass == 0) warm.len - 1 else from + 1;
        var warmed = try r.turn(@intCast(pass + 10), &.{ .prompt = warm, .born = prompt_len, .history_len = @intCast(warm.len), .max_tokens = 0, .background = true });
        defer warmed.deinit();
        if (pass == 1 and idle) next = try r.turn(arrival.id, &request);
        const next_reason = next.wait();
        try t.expectEqual(if (pass == 1 and (compact or idle)) api.Reason.length else .cancelled, warmed.done.?);
        try t.expectEqual(api.Reason.length, next_reason);
        try t.expectEqual(@as(u32, 28583), next.cached);
        try t.expectEqualSlices(u32, first.tokens.items, next.tokens.items);
        try t.expect(r.store.held <= r.store.budget);
        if (pass == 0) {
            try t.expectEqual(@as(usize, if (compact) 3 else 2), r.store.entries.items.len);
            if (compact) try t.expectEqual(warm.len - 1, r.store.find(warm, &.{}, &.{}).?.at);
        }
    }
    const cold = try Rig.open(a, false, false, false);
    defer cold.close(a);
    try cold.host.start();
    var oracle = try cold.turn(99, &request);
    defer oracle.deinit();
    try t.expectEqual(@as(u32, 0), oracle.cached);
    try t.expectEqualSlices(u32, oracle.tokens.items, first.tokens.items);
}

test "warm cache eviction: full QSA, thinking off, 2048 MiB" {
    try replay(false, false, false);
}

test "warm cache eviction: full QSA, thinking on, 2048 MiB" {
    try replay(false, true, false);
}

test "warm cache eviction: compact QSA, thinking off, 2048 MiB" {
    try replay(true, false, false);
}

test "warm cache eviction: compact QSA, thinking on, 2048 MiB" {
    try replay(true, true, false);
}

test "warm cache eviction: idle completed warm pass retains full QSA history" {
    try replay(false, false, true);
    try replay(false, true, true);
}

test "warm cache eviction: idle completed warm pass retains compact QSA history" {
    try replay(true, false, true);
    try replay(true, true, true);
}

test "warm cache eviction: idle pin retains a prefix usable by the original request" {
    const r = try Rig.open(a, false, false, true);
    defer r.close(a);
    r.store.budget = 300;
    r.store.rules.warm = .on;
    r.host.info_.warm_turns = true;
    try r.host.start();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var seed = try r.turn(1, &.{ .prompt = &prompt, .history_len = 4, .max_tokens = 0 });
    defer seed.deinit();
    try t.expectEqual(@as(usize, 2), r.store.entries.items.len);
    const warm = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    var warmed = try r.turn(2, &.{ .prompt = &warm, .history_len = 10, .born = 8, .max_tokens = 0, .background = true });
    defer warmed.deinit();
    try t.expectEqual(api.Reason.length, warmed.done.?);
    var rep = try r.turn(3, &.{ .prompt = &prompt, .history_len = 4, .max_tokens = 2 });
    defer rep.deinit();
    try t.expectEqual(@as(u32, 4), rep.cached);
    try t.expect(r.store.held <= r.store.budget);
}
