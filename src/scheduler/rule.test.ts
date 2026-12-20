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

  it("runs co-resident engines concurrently on a budgeted device in one tick", () => {
    const view: ClusterView = {
      devices: {
        gpu0: dev("gpu0", {
          current: "http:strata",
          residents: [{ key: "http:strata", sharing: "exclusive", memMiB: 28000, freeLanes: ["0"], running: 0, devices: ["gpu0", "gpu1"], pinned: false, idleSince: 0 }],
        }),
        gpu1: dev("gpu1", {
          sharing: "budget",
          capacityMiB: 15500,
          current: "runtime:aux",
          residents: [
            {
              key: "runtime:aux",
              sharing: "budget",
              memMiB: 512,
              freeLanes: ["lfm3", "pe"],
              running: 0,
              devices: ["gpu1"],
              pinned: false,
              idleSince: 0,
              subModels: [{ id: "lfm3", memMiB: 4200, running: 0, pinned: true, idleSince: 0 }],
            },
            { key: "http:strata", sharing: "budget", memMiB: 2500, freeLanes: ["0"], running: 0, devices: ["gpu0", "gpu1"], pinned: false, idleSince: 0 },
          ],
        }),
      },
      tasks: [
        task("t-strata", {
          key: "http:strata",
          devices: ["gpu0", "gpu1"],
          claims: [
            { device: "gpu0", sharing: "exclusive" },
            { device: "gpu1", sharing: "budget", memMiB: 2500 },
          ],
          cls: "chat",
          lane: "0",
        }),
        task("t-lfm3", {
          key: "runtime:aux",
          devices: ["gpu1"],
          claims: [{ device: "gpu1", sharing: "budget", memMiB: 512 }],
          subModel: { id: "lfm3", memMiB: 4200, staticPinned: true },
          cls: "chat",
          lane: "lfm3",
        }),
      ],
    };
    const actions = decideCluster(view, 1000, policy);
    const runs = actions.filter((a) => a.do === "run");
    assert.equal(runs.length, 2);
    assert.deepEqual(new Set(runs.flatMap((a) => (a.do === "run" ? a.ids : []))), new Set(["t-strata", "t-lfm3"]));
  });

  it("evicts in tiered order on a budgeted device: Tier 1 router sub-model -> Tier 2 single-device -> Tier 3 multi-device", () => {
    const makeGpu1 = () =>
      dev("gpu1", {
        sharing: "budget",
        capacityMiB: 15500,
        current: "runtime:aux",
        residents: [
          {
            key: "runtime:aux",
            sharing: "budget",
            memMiB: 512,
            freeLanes: ["lfm3", "pe"],
            running: 0,
            devices: ["gpu1"],
            pinned: false,
            idleSince: 10,
            subModels: [
              { id: "lfm3", memMiB: 4200, running: 0, pinned: true, idleSince: 10 },
              { id: "pe", memMiB: 4000, running: 0, pinned: false, idleSince: 50 },
            ],
          },
          { key: "http:vision-solo", sharing: "budget", memMiB: 3000, freeLanes: ["0"], running: 0, devices: ["gpu1"], pinned: false, idleSince: 40 },
          { key: "http:strata", sharing: "budget", memMiB: 2500, freeLanes: ["0"], running: 0, devices: ["gpu0", "gpu1"], pinned: false, idleSince: 20 },
        ],
      });
    const gpu0 = dev("gpu0", {
      current: "http:strata",
      residents: [{ key: "http:strata", sharing: "exclusive", memMiB: 28000, freeLanes: ["0"], running: 0, devices: ["gpu0", "gpu1"], pinned: false, idleSince: 20 }],
    });
    // Used on gpu1 = 512 + 4200 + 4000 + 3000 + 2500 = 14212 MiB (free = 1288 MiB).

    // Need 3000 MiB (deficit 1712): Tier 1 (pe, 4000 MiB) alone suffices -> only unload-model pe!
    const tTier1 = task("t1", {
      key: "http:new-vis",
      devices: ["gpu1"],
      claims: [{ device: "gpu1", sharing: "budget", memMiB: 3000 }],
      cls: "interactive",
    });
    const a1 = decideCluster({ devices: { gpu0, gpu1: makeGpu1() }, tasks: [tTier1] }, 1000, policy);
    assert.deepEqual(a1, [
      { do: "unload-model", key: "runtime:aux", modelId: "pe", devices: ["gpu1"], reason: "freeing budget for http:new-vis: ready interactive task" },
    ]);

    // Need 7000 MiB (deficit 5712): emits Tier 1 (pe 4000) first; once pe is gone, emits Tier 2 (vision-solo 3000) -> leaves multi-device strata untouched!
    const tTier2 = task("t2", {
      key: "http:new-vis",
      devices: ["gpu1"],
      claims: [{ device: "gpu1", sharing: "budget", memMiB: 7000 }],
      cls: "interactive",
    });
    const a2a = decideCluster({ devices: { gpu0, gpu1: makeGpu1() }, tasks: [tTier2] }, 1000, policy);
    assert.deepEqual(a2a, [
      { do: "unload-model", key: "runtime:aux", modelId: "pe", devices: ["gpu1"], reason: "freeing budget for http:new-vis: ready interactive task" },
    ]);
    // After Tier 1 (pe) finishes unloading, Tier 2 (single-device vision-solo) is evicted before Tier 3 (multi-device strata).
    const gpu1AfterTier1 = makeGpu1();
    gpu1AfterTier1.residents![0]!.subModels = [{ id: "lfm3", memMiB: 4200, running: 0, pinned: true, idleSince: 10 }];
    const a2b = decideCluster({ devices: { gpu0, gpu1: gpu1AfterTier1 }, tasks: [tTier2] }, 1000, policy);
    assert.deepEqual(a2b, [
      { do: "stop", key: "http:vision-solo", devices: ["gpu1"], reason: "freeing budget for http:new-vis: ready interactive task" },
    ]);

    // After Tier 1 & Tier 2 are gone, Tier 3 (multi-device strata 2500) is evicted when needed (need 9500 MiB).
    const gpu1AfterTier2 = makeGpu1();
    gpu1AfterTier2.residents![0]!.subModels = [{ id: "lfm3", memMiB: 4200, running: 0, pinned: true, idleSince: 10 }];
    gpu1AfterTier2.residents = gpu1AfterTier2.residents!.filter((r) => r.key !== "http:vision-solo");
    const tTier3 = task("t3", {
      key: "http:new-vis",
      devices: ["gpu1"],
      claims: [{ device: "gpu1", sharing: "budget", memMiB: 9500 }],
      cls: "interactive",
    });
    const a3 = decideCluster({ devices: { gpu0, gpu1: gpu1AfterTier2 }, tasks: [tTier3] }, 1000, policy);
    assert.deepEqual(a3, [
      { do: "stop", key: "http:strata", devices: ["gpu0", "gpu1"], reason: "freeing budget for http:new-vis: ready interactive task" },
    ]);
  });

  it("handles atomic mixed exclusive+budget admission and fails fast with reject when pins over-commit", () => {
    const gpu0Idle = dev("gpu0", {
      current: "llama:qwen",
      residents: [{ key: "llama:qwen", sharing: "exclusive", memMiB: 28000, freeLanes: ["0"], running: 0, devices: ["gpu0"], pinned: false, idleSince: 0 }],
    });
    const gpu1PinnedFull = dev("gpu1", {
      sharing: "budget",
      capacityMiB: 15500,
      current: "runtime:aux",
      pinDescriptions: ["lfm3 (4200 MiB, static pin)", "vision-pinned (9000 MiB, by client-a)"],
      residents: [
        {
          key: "runtime:aux",
          sharing: "budget",
          memMiB: 512,
          freeLanes: ["lfm3"],
          running: 0,
          devices: ["gpu1"],
          pinned: false,
          idleSince: 0,
          subModels: [{ id: "lfm3", memMiB: 4200, running: 0, pinned: true, idleSince: 0 }],
        },
        { key: "http:vision-pinned", sharing: "budget", memMiB: 9000, freeLanes: ["0"], running: 0, devices: ["gpu1"], pinned: true, idleSince: 0 },
      ],
    });
    // Non-evictable on gpu1 = 512 + 4200 + 9000 = 13712 MiB -> only 1788 MiB unpinned; strata needs 2500 MiB.
    const strataTask = task("t-strata", {
      key: "http:strata",
      devices: ["gpu0", "gpu1"],
      claims: [
        { device: "gpu0", sharing: "exclusive" },
        { device: "gpu1", sharing: "budget", memMiB: 2500 },
      ],
      cls: "chat",
    });
    const rejected = decideCluster({ devices: { gpu0: gpu0Idle, gpu1: gpu1PinnedFull }, tasks: [strataTask] }, 1000, policy);
    assert.equal(rejected.length, 1);
    assert.equal(rejected[0]!.do, "reject");
    assert.match(rejected[0]!.reason, /gpu1 needs 2500 MiB.*1788 MiB unpinned.*lfm3/);
    // Importantly, gpu0's llama:qwen was NOT stopped because admission is checked atomically before evicting!

    // Exclusive device dynamic pin also rejects competing models cleanly.
    const gpu0Pinned = dev("gpu0", {
      current: "llama:qwen",
      pinDescriptions: ["qwen (by client-a)"],
      residents: [{ key: "llama:qwen", sharing: "exclusive", memMiB: 28000, freeLanes: ["0"], running: 0, devices: ["gpu0"], pinned: true, idleSince: 0 }],
    });
    const otherOnGpu0 = task("t-other", { key: "llama:other", devices: ["gpu0"], cls: "chat" });
    const exclRej = decideCluster({ devices: { gpu0: gpu0Pinned }, tasks: [otherOnGpu0] }, 1000, policy);
    assert.equal(exclRej.length, 1);
    assert.equal(exclRej[0]!.do, "reject");
    assert.match(exclRej[0]!.reason, /held by pinned/);
  });

  it("unloads idle unpinned router sub-models after swapIdleUnloadMs and immediately on pin release", () => {
    const view: ClusterView = {
      devices: {
        gpu1: dev("gpu1", {
          sharing: "budget",
          capacityMiB: 15500,
          current: "runtime:aux",
          residents: [
            {
              key: "runtime:aux",
              sharing: "budget",
              memMiB: 512,
              freeLanes: ["lfm3", "pe"],
              running: 0,
              devices: ["gpu1"],
              pinned: false,
              idleSince: 1000,
              swapIdleUnloadMs: 60_000,
              subModels: [
                { id: "lfm3", memMiB: 4200, running: 0, pinned: true, idleSince: 1000 },
                { id: "pe", memMiB: 6000, running: 0, pinned: false, idleSince: 1000 },
              ],
            },
          ],
        }),
      },
      tasks: [],
    };
    assert.deepEqual(decideCluster(view, 30_000, policy), [{ do: "wait", devices: ["gpu1"], until: 61_000, reason: "idle" }]);
    assert.deepEqual(decideCluster(view, 61_000, policy), [
      { do: "unload-model", key: "runtime:aux", modelId: "pe", devices: ["gpu1"], reason: "swap idle unload" },
    ]);

    // Immediate unload when a dynamic pin was released with onRelease: "immediate".
    const immView: ClusterView = {
      devices: {
        gpu1: dev("gpu1", {
          ...view.devices.gpu1!,
          residents: [
            {
              ...view.devices.gpu1!.residents![0]!,
              subModels: [
                { id: "lfm3", memMiB: 4200, running: 0, pinned: false, idleSince: 2000, immediateUnload: true },
              ],
            },
          ],
        }),
      },
      tasks: [],
    };
    assert.deepEqual(decideCluster(immView, 2001, policy), [
      { do: "unload-model", key: "runtime:aux", modelId: "lfm3", devices: ["gpu1"], reason: "pin released" },
    ]);

    // Regression: an exclusive gpu0 with a returnTarget spanning [gpu0, gpu1] must NOT starve
    // gpu1's immediateUnload or swapIdleUnloadMs during idle maintenance.
    const crossDevView: ClusterView = {
      devices: {
        gpu0: dev("gpu0", {
          current: null,
          idleSince: 2000,
          returnTarget: {
            key: "http:strata",
            devices: ["gpu0", "gpu1"],
            claims: [
              { device: "gpu0", sharing: "exclusive" },
              { device: "gpu1", sharing: "budget", memMiB: 2000 },
            ],
          },
        }),
        gpu1: immView.devices.gpu1!,
      },
      tasks: [],
    };
    const crossActions = decideCluster(crossDevView, 2001, policy);
    assert.deepEqual(crossActions, [
      { do: "unload-model", key: "runtime:aux", modelId: "lfm3", devices: ["gpu1"], reason: "pin released" },
    ]);
  });

  it("claims sibling devices of a multi-device resident so two switches never contend in one tick (H1)", () => {
    const bigResident = {
      key: "llama:big",
      sharing: "exclusive" as const,
      memMiB: 0,
      freeLanes: ["0"],
      running: 0,
      devices: ["gpu0", "gpu1"],
      pinned: false,
      idleSince: 0,
    };
    const view: ClusterView = {
      devices: {
        gpu0: dev("gpu0", { current: "llama:big", residents: [bigResident] }),
        gpu1: dev("gpu1", { current: "llama:big", residents: [bigResident] }),
      },
      tasks: [
        task("t0", { key: "llama:a", devices: ["gpu0"], cls: "chat", enqueuedAt: 1 }),
        task("t1", { key: "llama:b", devices: ["gpu1"], cls: "chat", enqueuedAt: 2 }),
      ],
    };
    const actions = decideCluster(view, 100, policy);
    const switches = actions.filter((a) => a.do === "switch");
    assert.equal(switches.length, 1, "only one switch may touch the multi-device resident per tick");
    assert.deepEqual(switches[0], { do: "switch", key: "llama:a", devices: ["gpu0"], reason: "chat request" });

    // If the multi-device resident is still running on sibling gpu1, switching gpu0 waits on both devices.
    const busyView: ClusterView = {
      devices: {
        gpu0: dev("gpu0", { current: "llama:big", running: 0, residents: [bigResident] }),
        gpu1: dev("gpu1", { current: "llama:big", running: 1, residents: [{ ...bigResident, running: 1 }] }),
      },
      tasks: [task("t0", { key: "llama:a", devices: ["gpu0"], cls: "chat", enqueuedAt: 1 })],
    };
    const busyActions = decideCluster(busyView, 100, policy);
    assert.equal(busyActions.length, 1);
    assert.equal(busyActions[0]!.do, "wait");
    assert.deepEqual([...busyActions[0]!.devices].sort(), ["gpu0", "gpu1"]);
  });

  it("enforces maxStreak fairness across recipe groups on the same resident runtime (M6)", () => {
    const baseView = (started: number): ClusterView => ({
      devices: {
        gpu0: dev("gpu0", {
          current: "runtime:sd",
          currentGroup: "recipe-a",
          groupSwitchOrdinal: 2,
          started,
          switchOrdinal: 0,
        }),
      },
      tasks: [
        task("b1", { key: "runtime:sd", devices: ["gpu0"], groupKey: "recipe-b", jobId: "job-b", cls: "batch", enqueuedAt: 1, readyOrdinal: 2 }),
        task("a1", { key: "runtime:sd", devices: ["gpu0"], groupKey: "recipe-a", jobId: "job-a", cls: "batch", enqueuedAt: 5, readyOrdinal: 5 }),
      ],
    });
    // Before maxStreak.batch (3), currentGroup ("recipe-a") stays first (4 - 2 = 2 < 3).
    assert.deepEqual(decideCluster(baseView(4), 100, policy), [
      { do: "run", key: "runtime:sd", devices: ["gpu0"], ids: ["a1"], groupKey: "recipe-a" },
    ]);
    // Once started - max(readyOrdinal, groupSwitchOrdinal) >= maxStreak.batch (5 - 2 = 3 >= 3), yield to recipe-b.
    assert.deepEqual(decideCluster(baseView(5), 100, policy), [
      { do: "run", key: "runtime:sd", devices: ["gpu0"], ids: ["b1"], groupKey: "recipe-b" },
    ]);
  });

  it("blocks prewarm and eager hints from evicting a pinned resident and checks budget siblings on idle unload", () => {
    const pinnedRes = {
      key: "llama:pinned",
      sharing: "exclusive" as const,
      memMiB: 0,
      freeLanes: ["0"],
      running: 0,
      devices: ["gpu0"],
      pinned: true,
      idleSince: 0,
    };
    const hintView: ClusterView = {
      devices: {
        gpu0: dev("gpu0", {
          current: "llama:pinned",
          residents: [pinnedRes],
          prewarm: { key: "runtime:sd", devices: ["gpu0"], cls: "interactive", setAt: 90 },
          eager: { key: "llama:other", devices: ["gpu0"], cls: "chat" },
        }),
      },
      tasks: [],
    };
    assert.deepEqual(decideCluster(hintView, 100, policy), []);

    // Mixed-device engine spanning exclusive gpu0 (idleUnloadMs > 0) and budgeted gpu1 (idleUnloadMs = 0)
    // must NOT be unloaded because not all claimed devices opted in to idleUnloadMs.
    const mixedRes = {
      key: "http:strata",
      sharing: "exclusive" as const,
      memMiB: 0,
      freeLanes: ["0"],
      running: 0,
      devices: ["gpu0", "gpu1"],
      pinned: false,
      idleSince: 0,
    };
    const mixedView: ClusterView = {
      devices: {
        gpu0: dev("gpu0", { current: "http:strata", idleUnloadMs: 1000, idleSince: 0, residents: [mixedRes] }),
        gpu1: dev("gpu1", { sharing: "budget", capacityMiB: 8000, current: "http:strata", idleUnloadMs: 0, idleSince: 0, residents: [{ ...mixedRes, sharing: "budget", memMiB: 2000 }] }),
      },
      tasks: [],
    };
    assert.deepEqual(decideCluster(mixedView, 5000, policy), []);
  });

  it("allows exclusive switch when an unrelated co-resident on a budgeted sibling device is pinned", () => {
    const strataGpu0 = {
      key: "llama:strata",
      sharing: "exclusive" as const,
      memMiB: 0,
      freeLanes: ["0"],
      running: 0,
      devices: ["gpu0", "gpu1"],
      pinned: false,
      idleSince: 0,
    };
    const strataGpu1 = { ...strataGpu0, sharing: "budget" as const, memMiB: 2500 };
    const auxPinned = {
      key: "runtime:aux",
      sharing: "budget" as const,
      memMiB: 512,
      freeLanes: ["lfm3"],
      running: 0,
      devices: ["gpu1"],
      pinned: false,
      idleSince: 0,
      subModels: [{ id: "lfm3", memMiB: 4200, running: 0, pinned: true, idleSince: 0 }],
    };
    const sdTask: TaskView = {
      id: "sd-1",
      key: "runtime:sd-main",
      devices: ["gpu0"],
      cls: "interactive",
      lane: "0",
      state: "ready",
      remote: false,
      enqueuedAt: 10,
      readyOrdinal: 1,
    };
    const gpu1OtherTask: TaskView = {
      id: "gpu1-other",
      key: "http:sidecar",
      devices: ["gpu1"],
      claims: [{ device: "gpu1", sharing: "budget", memMiB: 1000 }],
      cls: "interactive",
      lane: "0",
      state: "ready",
      remote: false,
      enqueuedAt: 20,
      readyOrdinal: 2,
    };

    const view: ClusterView = {
      devices: {
        gpu0: dev("gpu0", { current: "llama:strata", residents: [strataGpu0] }),
        gpu1: dev("gpu1", {
          sharing: "budget",
          capacityMiB: 15_500,
          current: "runtime:aux",
          residents: [strataGpu1, auxPinned],
          pinDescriptions: ["lfm3 (4200 MiB, static pin)"],
        }),
      },
      tasks: [sdTask, gpu1OtherTask],
    };
    const actions = decideCluster(view, 100, policy);
    assert.ok(
      actions.some((a) => a.do === "switch" && a.key === "runtime:sd-main" && a.devices.length === 1 && a.devices[0] === "gpu0"),
      `expected switch to runtime:sd-main on gpu0, got ${JSON.stringify(actions)}`,
    );
    assert.equal(
      actions.some((a) => (a.do === "stop" || a.do === "unload-model") && a.key === "runtime:aux"),
      false,
      "must not stop or unload unrelated pinned runtime:aux",
    );
    assert.equal(
      actions.some((a) => (a.do === "start" || a.do === "switch") && a.devices.includes("gpu1")),
      false,
      "must lock gpu1 against conflicting transitions in the same tick",
    );

    // Negative control: pinning the actual victim (strata) must reject demand and suppress prewarm.
    const pinnedStrataView: ClusterView = {
      devices: {
        gpu0: dev("gpu0", {
          current: "llama:strata",
          residents: [{ ...strataGpu0, pinned: true }],
          pinDescriptions: ["strata (dynamic pin)"],
        }),
        gpu1: dev("gpu1", {
          sharing: "budget",
          capacityMiB: 15_500,
          current: "runtime:aux",
          residents: [{ ...strataGpu1, pinned: true }, auxPinned],
          pinDescriptions: ["strata (dynamic pin)", "lfm3 (4200 MiB, static pin)"],
        }),
      },
      tasks: [sdTask],
    };
    const rejectActions = decideCluster(pinnedStrataView, 100, policy);
    assert.equal(rejectActions.length, 1);
    assert.equal(rejectActions[0]!.do, "reject");

    const prewarmView: ClusterView = {
      devices: {
        gpu0: dev("gpu0", {
          current: "llama:strata",
          residents: [{ ...strataGpu0, pinned: true }],
          prewarm: { key: "runtime:sd-main", devices: ["gpu0"], cls: "interactive", setAt: 90 },
        }),
        gpu1: dev("gpu1", {
          sharing: "budget",
          capacityMiB: 15_500,
          current: "runtime:aux",
          residents: [{ ...strataGpu1, pinned: true }, auxPinned],
        }),
      },
      tasks: [],
    };
    assert.deepEqual(decideCluster(prewarmView, 100, policy), []);
  });

  it("distinguishes interactive tool renders from batch linger after an HTTP tool-call turn and defers idle return until idleReturnMs", () => {
    const afterToolCall = () => ({
      gpu0: dev("gpu0", {
        current: "http:primary",
        idleSince: 10_000,
        lastChat: { key: "http:primary", endedAt: 10_000, toolCalls: true },
        returnTarget: { key: "http:primary", devices: ["gpu0"] },
      }),
    });

    // Conflicting batch work respects chatLingerMs (5000 ms).
    const batchDuringLinger = decideCluster(
      { devices: afterToolCall(), tasks: [task("sd-batch", { key: "runtime:sd-main", devices: ["gpu0"], cls: "batch" })] },
      12_000,
      policy,
    );
    assert.deepEqual(batchDuringLinger, [{ do: "wait", devices: ["gpu0"], until: 15_000, reason: "chat linger after a tool call" }]);
    const batchAfterLinger = decideCluster(
      { devices: afterToolCall(), tasks: [task("sd-batch", { key: "runtime:sd-main", devices: ["gpu0"], cls: "batch" })] },
      15_000,
      policy,
    );
    assert.deepEqual(batchAfterLinger, [{ do: "switch", key: "runtime:sd-main", devices: ["gpu0"], reason: "ready batch task" }]);

    // Equivalent interactive image tool request switches immediately without batch linger.
    const interactiveImmediate = decideCluster(
      { devices: afterToolCall(), tasks: [task("sd-int", { key: "runtime:sd-main", devices: ["gpu0"], cls: "interactive" })] },
      12_000,
      policy,
    );
    assert.deepEqual(interactiveImmediate, [{ do: "switch", key: "runtime:sd-main", devices: ["gpu0"], reason: "ready interactive task" }]);

    // No next request yet after I finishes: wait until idleReturnMs, then return to http:primary.
    const idleOnSd: ClusterView = {
      devices: {
        gpu0: dev("gpu0", {
          current: "runtime:sd-main",
          idleSince: 20_000,
          lastChat: { key: "http:primary", endedAt: 10_000, toolCalls: true },
          returnTarget: { key: "http:primary", devices: ["gpu0"] },
        }),
      },
      tasks: [],
    };
    assert.deepEqual(decideCluster(idleOnSd, 50_000, policy), [{ do: "wait", devices: ["gpu0"], until: 110_000, reason: "idle" }]);
    assert.deepEqual(decideCluster(idleOnSd, 110_000, policy), [{ do: "switch", key: "http:primary", devices: ["gpu0"], reason: "idle return" }]);
  });
});
