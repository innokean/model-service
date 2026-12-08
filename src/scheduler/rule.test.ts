import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { SchedulerPolicy } from "../config/types.ts";
import { decideCluster, type ClusterView, type DeviceView, type TaskView } from "./rule.ts";

const policy: SchedulerPolicy = {
  holdMs: 15_000,
  holdRemoteMs: 600_000,
  overlapRemotePrewarm: true,
  maxStreak: { interactive: 2, batch: 3 },
  chatLingerMs: 5000,
  idleReturnMs: 90_000,
  pollBackoffMs: [25, 50, 100, 200],
};

function dev(id: string, patch: Partial<DeviceView> = {}): DeviceView {
  return {
    id,
    available: true,
    transitioning: false,
    current: null,
    currentGroup: null,
    freeLanes: ["0"],
    running: 0,
    started: 0,
    switchOrdinal: 0,
    lastChat: null,
    returnTarget: null,
    eager: null,
    prewarm: null,
    idleSince: 0,
    holdSince: null,
    idleUnloadMs: 0,
    ...patch,
  };
}

function task(id: string, patch: Partial<TaskView> & Pick<TaskView, "key" | "devices" | "cls">): TaskView {
  return {
    id,
    lane: "0",
    enqueuedAt: 100,
    state: "ready",
    readyOrdinal: 0,
    ...patch,
  };
}

describe("decideCluster (pure scheduler rule)", () => {
  it("preempts running batch work for a waiting chat task (drains first, then switches)", () => {
    const base: ClusterView = {
      devices: { gpu0: dev("gpu0", { current: "runtime:sd-main", running: 1, freeLanes: [] }) },
      tasks: [task("t1", { key: "llama:qwen3.8", devices: ["gpu0"], cls: "chat" })],
    };
    const d1 = decideCluster(base, 1000, policy);
    assert.equal(d1[0]!.do, "wait");
    assert.match((d1[0] as { reason: string }).reason, /draining/);

    base.devices.gpu0!.running = 0;
    base.devices.gpu0!.freeLanes = ["0"];
    const d2 = decideCluster(base, 2000, policy);
    assert.deepEqual(d2, [{ do: "switch", key: "llama:qwen3.8", devices: ["gpu0"], reason: "chat request" }]);
  });

  it("drains and switches multi-device engines atomically without deadlock", () => {
    // gpu0 is running a batch render, cpu is idle on audio-cpu, and interactive big-moe wants [gpu0, cpu]
    const view: ClusterView = {
      devices: {
        gpu0: dev("gpu0", { current: "runtime:sd-main", running: 1, freeLanes: [] }),
        cpu: dev("cpu", { current: "runtime:audio-cpu", running: 0, freeLanes: ["lfm3"] }),
      },
      tasks: [
        task("sd2", { key: "runtime:sd-main", devices: ["gpu0"], cls: "batch", enqueuedAt: 50 }),
        task("moe", { key: "llama:big-moe", devices: ["gpu0", "cpu"], cls: "interactive", enqueuedAt: 100 }),
      ],
    };
    // Must NOT admit sd2 on gpu0; must drain [gpu0, cpu] for big-moe
    const a1 = decideCluster(view, 1000, policy);
    assert.equal(a1.length, 1);
    assert.equal(a1[0]!.do, "wait");
    assert.deepEqual(a1[0]!.devices, ["gpu0", "cpu"]);

    // Once gpu0 finishes running, switches BOTH devices atomically
    view.devices.gpu0!.running = 0;
    view.devices.gpu0!.freeLanes = ["0"];
    const a2 = decideCluster(view, 2000, policy);
    assert.equal(a2[0]!.do, "switch");
    assert.deepEqual(a2[0]!.devices, ["gpu0", "cpu"]);
  });

  it("groups equal-class sd renders by currentGroup before switching diffusion recipes", () => {
    const view: ClusterView = {
      devices: {
        gpu0: dev("gpu0", { current: "runtime:sd-main", currentGroup: "qwen-image-21", freeLanes: ["0"] }),
      },
      tasks: [
        task("turbo1", { key: "runtime:sd-main", groupKey: "qwen-image-21-turbo", devices: ["gpu0"], cls: "batch", enqueuedAt: 10 }),
        task("main2", { key: "runtime:sd-main", groupKey: "qwen-image-21", devices: ["gpu0"], cls: "batch", enqueuedAt: 20 }),
      ],
    };
    const a = decideCluster(view, 1000, policy);
    assert.equal(a[0]!.do, "run");
    assert.deepEqual((a[0] as { ids: string[] }).ids, ["main2"]);
  });

  it("enforces maxStreak starvation bound for equal-class waiting work of another job", () => {
    const view: ClusterView = {
      devices: {
        gpu0: dev("gpu0", { current: "runtime:sd-main", started: 5, switchOrdinal: 1, freeLanes: ["0"] }),
      },
      tasks: [
        task("b1", { key: "runtime:sd-main", devices: ["gpu0"], cls: "batch", jobId: "j1", enqueuedAt: 10 }),
        task("b2", { key: "llama:pe", devices: ["gpu0"], cls: "batch", jobId: "j2", enqueuedAt: 20, readyOrdinal: 2 }), // 5 - 2 = 3 >= maxStreak.batch (3)
      ],
    };
    const a = decideCluster(view, 1000, policy);
    assert.equal(a[0]!.do, "switch");
    assert.equal((a[0] as { key: string }).key, "llama:pe");
  });

  it("respects chatLingerMs for batch work after a tool-call chat turn", () => {
    const view: ClusterView = {
      devices: {
        gpu0: dev("gpu0", {
          current: "llama:qwen3.8",
          lastChat: { key: "llama:qwen3.8", endedAt: 10_000, toolCalls: true },
        }),
      },
      tasks: [task("b1", { key: "runtime:sd-main", devices: ["gpu0"], cls: "batch" })],
    };
    const a1 = decideCluster(view, 12_000, policy);
    assert.equal(a1[0]!.do, "wait");
    assert.equal((a1[0] as { until: number }).until, 15_000);

    const a2 = decideCluster(view, 15_000, policy);
    assert.equal(a2[0]!.do, "switch");
    assert.equal((a2[0] as { key: string }).key, "runtime:sd-main");
  });

  it("holds for remote pending dependencies up to holdRemoteMs and prewarms when enabled", () => {
    const holdView: ClusterView = {
      devices: { gpu0: dev("gpu0", { current: "runtime:sd-main", holdSince: 1000 }) },
      tasks: [task("p1", { key: "runtime:sd-main", devices: ["gpu0"], cls: "interactive", state: "pending", remote: true })],
    };
    const h = decideCluster(holdView, 50_000, policy);
    assert.equal(h[0]!.do, "wait");
    assert.match((h[0] as { reason: string }).reason, /another device/);

    // Prewarm overlap switches gpu0 to sd-main while PE runs elsewhere, and expires after holdMs
    const prewarmView: ClusterView = {
      devices: {
        gpu0: dev("gpu0", {
          current: "llama:qwen3.8",
          prewarm: { key: "runtime:sd-main", devices: ["gpu0"], cls: "interactive", setAt: 10_000 },
        }),
      },
      tasks: [],
    };
    const p1 = decideCluster(prewarmView, 12_000, policy);
    assert.deepEqual(p1, [{ do: "switch", key: "runtime:sd-main", devices: ["gpu0"], reason: "remote prewarm overlap" }]);

    // Expired prewarm does not switch
    const p2 = decideCluster(prewarmView, 30_000, policy);
    assert.deepEqual(p2, []);

    // Disabled policy does not prewarm
    const p3 = decideCluster(prewarmView, 12_000, { ...policy, overlapRemotePrewarm: false });
    assert.deepEqual(p3, []);
  });

  it("returns to home immediately when empty and after idleReturnMs when holding another key", () => {
    const ret = { key: "llama:qwen3.8", devices: ["gpu0"] };
    const empty: ClusterView = { devices: { gpu0: dev("gpu0", { current: null, returnTarget: ret }) }, tasks: [] };
    assert.equal(decideCluster(empty, 0, policy)[0]!.do, "switch");

    const busy: ClusterView = {
      devices: { gpu0: dev("gpu0", { current: "runtime:sd-main", idleSince: 1000, returnTarget: ret }) },
      tasks: [],
    };
    assert.equal(decideCluster(busy, 50_000, policy)[0]!.do, "wait");
    assert.equal(decideCluster(busy, 91_000, policy)[0]!.do, "switch");
  });

  it("unloads an idle engine after idleUnloadMs and leaves an empty device alone", () => {
    const lastChat = { key: "llama:qwen3.8", endedAt: 1000, toolCalls: false };
    const ret = { key: "llama:qwen3.8", devices: ["gpu0"] };
    // Resident on its own lastChat: nothing to return to, so wait for the unload deadline, then unload.
    const view: ClusterView = {
      devices: { gpu0: dev("gpu0", { current: "llama:qwen3.8", idleSince: 1000, lastChat, returnTarget: ret, idleUnloadMs: 600_000 }) },
      tasks: [],
    };
    assert.deepEqual(decideCluster(view, 5000, policy), [{ do: "wait", devices: ["gpu0"], until: 601_000, reason: "idle" }]);
    assert.deepEqual(decideCluster(view, 601_000, policy), [{ do: "unload", key: "llama:qwen3.8", devices: ["gpu0"], reason: "idle unload" }]);

    // Waiting work for the resident engine wins over the unload.
    const wanted: ClusterView = { ...view, tasks: [task("t1", { key: "llama:qwen3.8", devices: ["gpu0"], cls: "batch" })] };
    assert.equal(decideCluster(wanted, 601_000, policy)[0]!.do, "run");

    // A running lease blocks it.
    const running: ClusterView = { devices: { gpu0: dev("gpu0", { ...view.devices.gpu0!, running: 1, freeLanes: [] }) }, tasks: [] };
    assert.equal(decideCluster(running, 601_000, policy)[0]!.do, "wait");

    // Without idleUnloadMs, no timer and no unload.
    const off: ClusterView = { devices: { gpu0: dev("gpu0", { ...view.devices.gpu0!, idleUnloadMs: 0 }) }, tasks: [] };
    assert.deepEqual(decideCluster(off, 601_000, policy), []);

    // Empty device with no return target stays empty.
    const empty: ClusterView = { devices: { gpu0: dev("gpu0", { current: null, idleUnloadMs: 600_000 }) }, tasks: [] };
    assert.deepEqual(decideCluster(empty, 601_000, policy), []);

    // Idle return (90 s) to lastChat still happens first when another engine is resident; the wait
    // timer is the earlier of the two deadlines.
    const other: ClusterView = {
      devices: { gpu0: dev("gpu0", { current: "runtime:sd-main", idleSince: 1000, lastChat, returnTarget: ret, idleUnloadMs: 600_000 }) },
      tasks: [],
    };
    assert.deepEqual(decideCluster(other, 5000, policy), [{ do: "wait", devices: ["gpu0"], until: 91_000, reason: "idle" }]);
    assert.equal(decideCluster(other, 91_000, policy)[0]!.do, "switch");
  });

  it("unloads a multi-device engine only when every device opted in and is idle", () => {
    const base = { current: "llama:big-moe", idleSince: 1000, idleUnloadMs: 600_000 };
    const both: ClusterView = { devices: { gpu0: dev("gpu0", base), cpu: dev("cpu", base) }, tasks: [] };
    assert.deepEqual(decideCluster(both, 601_000, policy), [{ do: "unload", key: "llama:big-moe", devices: ["gpu0", "cpu"], reason: "idle unload" }]);

    const oneOptedOut: ClusterView = { devices: { gpu0: dev("gpu0", base), cpu: dev("cpu", { ...base, idleUnloadMs: 0 }) }, tasks: [] };
    assert.deepEqual(decideCluster(oneOptedOut, 601_000, policy), []);

    const oneBusy: ClusterView = { devices: { gpu0: dev("gpu0", base), cpu: dev("cpu", { ...base, running: 1 }) }, tasks: [] };
    assert.ok(decideCluster(oneBusy, 601_000, policy).every((a) => a.do === "wait"));
  });
});
