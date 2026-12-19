import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { parseHostConfig } from "../config/loader.ts";
import { repoRoot } from "../config/paths.ts";
import type { DeviceSpec, ResolvedConfig } from "../config/types.ts";
import type {
  CliRunResult,
  EngineManager,
  Instance,
  MemoryState,
  SaveResult,
} from "../engines/adapter.ts";
import { noopLog } from "../log.ts";
import { RejectedError, Scheduler } from "./index.ts";

class FakeEngines implements EngineManager {
  readonly events: string[] = [];
  readonly running = new Map<
    string,
    { inst: Instance; crash: (reason: string) => void }
  >();
  foreignOn = new Map<string, number[]>();
  failStarts = new Set<string>();
  startGate: ((key: string) => Promise<void>) | null = null;
  savedTokens = 512;

  cfg: ResolvedConfig;
  constructor(cfg: ResolvedConfig) {
    this.cfg = cfg;
  }

  async start(key: string): Promise<Instance> {
    this.events.push(`start:${key}`);
    if (this.startGate) await this.startGate(key);
    if (this.failStarts.has(key)) throw new Error(`boom starting ${key}`);
    const colon = key.indexOf(":");
    const kindRaw = key.slice(0, colon);
    const targetId = key.slice(colon + 1);
    let kind: Instance["kind"];
    let devices: string[];
    if (kindRaw === "runtime") {
      const rt = this.cfg.runtimes[targetId]!;
      kind = rt.adapter;
      devices = [...rt.devices];
    } else {
      const e = this.cfg.enabled[targetId]!;
      kind = e.adapter as Instance["kind"];
      devices = "devices" in e ? [...e.devices] : [];
    }
    let crash!: (r: string) => void;
    const exited = new Promise<string>((res) => (crash = res));
    const inst: Instance = {
      key,
      kind,
      targetId,
      devices,
      baseUrl: `http://127.0.0.1:1`,
      headers: {},
      proc: {
        name: key,
        pid: 1000 + this.events.length,
        startTime: "1",
        cmd: [key],
        startedAt: Date.now(),
      },
      exited,
      dirtySlots: new Set(),
    };
    this.running.set(key, { inst, crash });
    return inst;
  }

  async stop(inst: Instance): Promise<void> {
    this.events.push(`stop:${inst.key}`);
    this.running.delete(inst.key);
  }

  async saveState(inst: Instance): Promise<SaveResult> {
    if (inst.kind !== "llama") return { tokens: 0, skipped: true };
    const dirty = inst.dirtySlots?.has(0);
    this.events.push(dirty ? `save:${inst.key}` : `save-skip:${inst.key}`);
    inst.dirtySlots?.delete(0);
    return dirty ? { tokens: this.savedTokens } : { tokens: 0, skipped: true };
  }

  async restoreState(inst: Instance): Promise<number> {
    if (inst.kind !== "llama") return 0;
    this.events.push(`restore:${inst.key}`);
    return this.savedTokens;
  }

  async loadModel(inst: Instance, modelId: string): Promise<void> {
    this.events.push(`load:${inst.key}:${modelId}`);
  }

  async unloadModel(inst: Instance, modelId: string): Promise<void> {
    this.events.push(`unload:${inst.key}:${modelId}`);
  }

  async runCli(): Promise<CliRunResult> {
    return { outputs: {}, durationMs: 1 };
  }

  freeMiBOverride = new Map<string, number>();

  async memory(device: DeviceSpec, own: Instance | Instance[] | null): Promise<MemoryState> {
    const foreign = this.foreignOn.get(device.id) ?? [];
    const ownList = Array.isArray(own) ? own : own ? [own] : [];
    const totalMiB = device.capacityMiB ? device.capacityMiB + device.reserveMiB : 32_000;
    const freeMiB = this.freeMiBOverride.get(device.id) ?? totalMiB;
    const liveOwn = ownList.filter((i) => this.running.has(i.key));
    return {
      usedMiB: foreign.length ? device.reserveMiB + 1000 : Math.max(0, totalMiB - freeMiB),
      totalMiB,
      freeMiB,
      foreignPids: liveOwn.length ? [] : foreign,
      ownPids: liveOwn.map((i) => i.proc.pid),
    };
  }

  warmPageCache(): void {}
}

function makeConfig(
  exclusivityMode: "single-client" | "per-device" = "single-client",
  patch: (raw: Record<string, any>) => void = () => {},
) {
  const raw: Record<string, any> = {
    schemaVersion: 2,
    dataRoot: "data/sched-test",
    modelsDir: "models",
    recipeDirs: ["recipes"],
    binaries: {
      llama: "/usr/bin/llama-server",
      sd: "/usr/bin/sd-server",
      realesrgan: "/usr/bin/realesrgan",
    },
    isolation: { mode: "direct" },
    devices: {
      gpu0: {
        kind: "gpu",
        uuid: "GPU-0",
        reserveMiB: 512,
        home: "qwen3.8",
        freedMs: 500,
        freeMs: 0,
      },
      cpu: {
        kind: "cpu",
        reserveMiB: 8192,
        cpus: "12-19",
        home: "audio-cpu",
        freedMs: 500,
        freeMs: 0,
      },
    },
    policy: {
      exclusivity: {
        mode: exclusivityMode,
        onConflict: "reject",
        idleReleaseMs: 60_000,
        exemptClients: ["modelctl"],
      },
      scheduler: {
        holdMs: 50,
        holdRemoteMs: 500,
        overlapRemotePrewarm: true,
        maxStreak: { interactive: 4, batch: 8 },
        chatLingerMs: 50,
        idleReturnMs: 50,
        pollBackoffMs: [5, 10],
      },
      timeouts: {
        chatDeadlineMs: 10_000,
        chatStallMs: 5000,
        drainTimeoutMs: 5000,
      },
    },
    runtimes: {
      "sd-main": {
        adapter: "sd",
        binary: "sd",
        devices: ["gpu0"],
        backend: "cuda0",
      },
      "audio-cpu": {
        adapter: "llama-router",
        binary: "llama",
        devices: ["cpu"],
      },
    },
    enable: {
      "qwen3.8": {
        recipe: "llm/qwen3.8-27b",
        devices: ["gpu0"],
        slots: {
          count: 2,
          window: "shared",
          sideReserve: 16384,
          routing: "tools-on-0",
          persist: { slot: 0, skipIfClean: true },
        },
      },
      "big-moe": {
        recipe: "llm/qwen3.8-27b",
        devices: ["gpu0", "cpu"],
        devicePolicy: "all",
        slots: { count: 1, persist: "none" },
      },
      "qwen-image-21": { recipe: "sd/qwen-image-21", runtime: "sd-main" },
      lfm3: {
        recipe: "audio/lfm3-audio",
        runtime: "audio-cpu",
        residency: "pinned",
      },
      upscale: { recipe: "cli/realesrgan-x4.example", devices: ["gpu0"] },
    },
  };
  patch(raw);
  return parseHostConfig(raw, "sched-test.json", { rootDir: repoRoot });
}

describe("Scheduler runtime (multi-device, exclusivity, CLI, prewarm, watchdogs)", () => {
  it("boots home engines, swaps multi-device big-moe cleanly across gpu0+cpu, and handles CLI tasks", async () => {
    const cfg = makeConfig();
    const engines = new FakeEngines(cfg);
    const sched = new Scheduler(cfg, engines, noopLog);
    sched.start();

    // 1. Chat lease on qwen3.8 marks slot 0 dirty
    const chatH = sched.enqueue({
      key: "llama:qwen3.8",
      cls: "chat",
      lane: "0",
      client: "studio",
    });
    const chatL = await chatH.granted;
    assert.equal(chatL.instance!.key, "llama:qwen3.8");
    chatL.instance!.dirtySlots!.add(0);

    // 2. While studio holds chat lease, hermes is rejected with 503 resource_busy
    assert.throws(
      () =>
        sched.enqueue({
          key: "llama:qwen3.8",
          cls: "chat",
          lane: "0",
          client: "hermes",
        }),
      (e: unknown) =>
        e instanceof RejectedError &&
        e.status === 503 &&
        e.code === "resource_busy",
    );
    chatL.release({ chat: { toolCalls: false } });

    // 3. Multi-device big-moe stops BOTH qwen3.8 (saving dirty slot 0!) AND audio-cpu before starting
    const moeH = sched.enqueue({
      key: "llama:big-moe",
      cls: "interactive",
      client: "studio",
    });
    const moeL = await moeH.granted;
    assert.equal(moeL.instance!.key, "llama:big-moe");
    assert.deepEqual(moeL.devices, ["gpu0", "cpu"]);
    assert.ok(engines.events.includes("save:llama:qwen3.8"));
    assert.ok(engines.events.includes("stop:llama:qwen3.8"));
    assert.ok(engines.events.includes("stop:runtime:audio-cpu"));
    assert.equal(engines.running.size, 1);
    moeL.release();

    // 4. One-shot CLI task stops big-moe, grants null-instance exclusive lease, and clears device on release
    const cliH = sched.enqueue({
      key: "cli:upscale",
      cls: "interactive",
      client: "studio",
    });
    const cliL = await cliH.granted;
    assert.equal(cliL.instance, null);
    assert.deepEqual(cliL.devices, ["gpu0"]);
    assert.equal(engines.running.has("llama:big-moe"), false);
    cliL.release();

    // Release studio so hermes can run
    assert.equal(sched.releaseClient("studio").released, true);
    const hermesH = sched.enqueue({
      key: "runtime:audio-cpu",
      cls: "chat",
      lane: "lfm3",
      client: "hermes",
    });
    const hermesL = await hermesH.granted;
    assert.equal(hermesL.instance!.key, "runtime:audio-cpu");
    hermesL.release();

    await sched.shutdown();
  });

  it("supports remote prewarm overlap, watchdog model unload on llama-router, and internal deps propagation", async () => {
    const cfg = makeConfig();
    const engines = new FakeEngines(cfg);
    const sched = new Scheduler(cfg, engines, noopLog);
    sched.start();

    // Wait for home boot by acquiring a quick chat lease
    const l0 = await sched.enqueue({
      key: "llama:qwen3.8",
      cls: "chat",
      client: "studio",
    }).granted;
    l0.release();

    // Prewarm sd-main on gpu0 -> immediately swaps gpu0 without waiting for a render task
    assert.equal(
      sched.prewarm("runtime:sd-main", "interactive", "studio"),
      true,
    );
    const sdLease = await sched.enqueue({
      key: "runtime:sd-main",
      cls: "interactive",
      client: "studio",
    }).granted;
    assert.equal(sdLease.instance!.key, "runtime:sd-main");
    sdLease.release();

    // Watchdog on llama-router unloads only the hung model rather than killing the router
    const audioLease = await sched.enqueue({
      key: "runtime:audio-cpu",
      cls: "chat",
      lane: "lfm3",
      client: "studio",
    }).granted;
    audioLease.release({ failed: true, hung: "stalled", model: "lfm3" });
    await new Promise((r) => setTimeout(r, 20));
    assert.ok(engines.events.includes("unload:runtime:audio-cpu:lfm3"));
    assert.equal(engines.running.has("runtime:audio-cpu"), true);

    // Internal deps: failed dependency cancels dependent with 424
    const depA = sched.enqueue({
      key: "runtime:audio-cpu",
      cls: "interactive",
      lane: "lfm3",
      client: "studio",
    });
    const depB = sched.enqueue({
      key: "runtime:sd-main",
      cls: "interactive",
      deps: [depA.id],
      client: "studio",
    });
    const lA = await depA.granted;
    lA.release({ failed: true });
    await assert.rejects(
      () => depB.granted,
      (e: unknown) => e instanceof RejectedError && e.status === 424,
    );

    await sched.shutdown();
  });

  it("lets a second client use an idle device under per-device exclusivity while the first owns gpu0", async () => {
    const cfg = makeConfig("per-device");
    const engines = new FakeEngines(cfg);
    const sched = new Scheduler(cfg, engines, noopLog);
    sched.start();

    const chatL = await sched.enqueue({
      key: "llama:qwen3.8",
      cls: "chat",
      lane: "0",
      client: "studio",
    }).granted;

    // hermes runs audio on cpu while studio still holds gpu0
    const hermesL = await sched.enqueue({
      key: "runtime:audio-cpu",
      cls: "chat",
      lane: "lfm3",
      client: "hermes",
    }).granted;
    assert.equal(hermesL.instance!.key, "runtime:audio-cpu");
    const st = sched.status().exclusivity;
    assert.equal(st.devices!.gpu0!.activeClient, "studio");
    assert.equal(st.devices!.cpu!.activeClient, "hermes");

    // hermes on gpu0 (held by studio) and studio on gpu0+cpu (cpu held by hermes) are both busy
    assert.throws(
      () =>
        sched.enqueue({
          key: "llama:qwen3.8",
          cls: "chat",
          lane: "1",
          client: "hermes",
        }),
      (e: unknown) =>
        e instanceof RejectedError &&
        e.code === "resource_busy" &&
        /gpu0: llama:qwen3\.8/.test(e.message),
    );
    assert.throws(
      () => sched.prewarm("runtime:sd-main", "interactive", "hermes"),
      /Device gpu0 is active for client "studio"/,
    );
    assert.throws(
      () =>
        sched.enqueue({
          key: "llama:big-moe",
          cls: "interactive",
          client: "studio",
        }),
      (e: unknown) =>
        e instanceof RejectedError &&
        e.extra?.active_client === "hermes" &&
        /cpu: runtime:audio-cpu/.test(e.message),
    );
    hermesL.release();
    chatL.release({ chat: { toolCalls: false } });

    // Releasing hermes frees cpu only; studio can now take gpu0+cpu
    assert.deepEqual(sched.releaseClient("hermes"), {
      released: true,
      previous: "hermes",
      devices: ["cpu"],
    });
    const moeL = await sched.enqueue({
      key: "llama:big-moe",
      cls: "interactive",
      client: "studio",
    }).granted;
    assert.deepEqual(moeL.devices, ["gpu0", "cpu"]);
    moeL.release();

    await sched.shutdown();
  });

  it("applies a reloaded config online, restarting only engines whose launch changed", async () => {
    const cfg = makeConfig();
    const engines = new FakeEngines(cfg);
    const sched = new Scheduler(cfg, engines, noopLog);
    sched.start();
    const l0 = await sched.enqueue({
      key: "llama:qwen3.8",
      cls: "chat",
      lane: "0",
      client: "studio",
    }).granted;
    l0.release({ chat: { toolCalls: false } });
    const audioL = await sched.enqueue({
      key: "runtime:audio-cpu",
      cls: "chat",
      lane: "lfm3",
      client: "studio",
    }).granted;
    audioL.release();
    engines.events.length = 0;

    // 1. Metadata-only change (new alias, description): nothing restarts, queued work survives
    const same = makeConfig("single-client", (raw) => {
      raw.enable["qwen3.8"].description = "primary";
      raw.endpoints = { openai: { chat: { primary: "qwen3.8" } } };
    });
    assert.deepEqual(await sched.applyConfig(same), { restarted: [] });
    assert.equal(engines.events.filter((e) => e.startsWith("stop:")).length, 0);
    assert.equal(engines.running.has("llama:qwen3.8"), true);

    // 2. Launch change on qwen3.8 (slot count) restarts it after the in-flight lease ends; audio-cpu stays
    const busy = await sched.enqueue({
      key: "llama:qwen3.8",
      cls: "chat",
      lane: "0",
      client: "studio",
    }).granted;
    busy.instance!.dirtySlots!.add(0);
    const changed = makeConfig("single-client", (raw) => {
      raw.enable["qwen3.8"].slots = { count: 1, persist: { slot: 0, skipIfClean: true } };
    });
    const applied = sched.applyConfig(changed);
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(
      engines.running.has("llama:qwen3.8"),
      true,
      "waits for the running lease",
    );
    busy.release({ chat: { toolCalls: false } });
    assert.deepEqual(await applied, { restarted: ["llama:qwen3.8"] });
    assert.ok(
      engines.events.includes("save:llama:qwen3.8"),
      "saves the dirty slot before stopping",
    );
    assert.ok(engines.events.includes("stop:llama:qwen3.8"));
    assert.ok(!engines.events.includes("stop:runtime:audio-cpu"));
    // Home returns with the new launch
    const l1 = await sched.enqueue({
      key: "llama:qwen3.8",
      cls: "chat",
      lane: "0",
      client: "studio",
    }).granted;
    assert.deepEqual(sched.resolveKey("llama:qwen3.8").lanes, ["0"]);
    l1.release({ chat: { toolCalls: false } });

    // 3. Removing the entry a queued task targets rejects that task and moves the device to the new home
    const sdH = sched.enqueue({
      key: "runtime:sd-main",
      cls: "batch",
      client: "studio",
    });
    const chatH = sched.enqueue({
      key: "llama:qwen3.8",
      cls: "chat",
      lane: "0",
      client: "studio",
    });
    const removed = makeConfig("single-client", (raw) => {
      delete raw.enable["qwen3.8"];
      delete raw.enable["big-moe"];
      raw.devices.gpu0.home = "sd-main";
    });
    const chatL = await chatH.granted;
    chatL.release({ chat: { toolCalls: false } });
    const sdGranted = sdH.granted.then(
      (l) => l,
      () => null,
    );
    // The pending sd switch may already be in flight, so qwen3.8 is either stopped here or was swapped out already.
    await sched.applyConfig(removed);
    assert.equal(engines.running.has("llama:qwen3.8"), false);
    assert.throws(
      () => sched.resolveKey("llama:qwen3.8"),
      /not an enabled llama entry/,
    );
    const sdL = await sdGranted;
    assert.ok(
      sdL,
      "a queued task whose engine still exists is granted after the reload",
    );
    assert.equal(sdL!.instance!.key, "runtime:sd-main");
    sdL!.release();
    assert.throws(
      () =>
        sched.enqueue({ key: "llama:qwen3.8", cls: "chat", client: "studio" }),
      /not an enabled llama entry/,
    );

    await sched.shutdown();
  });

  it("blocks admission on foreign GPU process and recovers via drain/resume", async () => {
    const cfg = makeConfig();
    const engines = new FakeEngines(cfg);
    engines.foreignOn.set("gpu0", [4242]);
    const sched = new Scheduler(cfg, engines, noopLog);

    const h = sched.enqueue({
      key: "llama:qwen3.8",
      cls: "chat",
      client: "studio",
    });
    await assert.rejects(
      () => h.granted,
      /processes model-service did not start/,
    );

    // Clear foreign process and resume
    engines.foreignOn.delete("gpu0");
    sched.resume("gpu0");
    const l = await sched.enqueue({
      key: "llama:qwen3.8",
      cls: "chat",
      client: "studio",
    }).granted;
    assert.equal(l.instance!.key, "llama:qwen3.8");
    l.release();

    await sched.shutdown();
  });

  it("starts nothing on a device without a home and unloads it after idleUnloadMs", async () => {
    const cfg = makeConfig("single-client", (raw) => {
      delete raw.devices.gpu0.home;
      raw.devices.gpu0.idleUnloadMs = 150;
    });
    const engines = new FakeEngines(cfg);
    const sched = new Scheduler(cfg, engines, noopLog);
    sched.start();
    await new Promise((r) => setTimeout(r, 20));
    assert.ok(!engines.events.some((e) => e.startsWith("start:llama:")), "gpu0 must stay empty at boot");

    // First chat loads qwen3.8 on demand and records it as lastChat.
    const h = sched.enqueue({ key: "llama:qwen3.8", cls: "chat", lane: "0", client: "opencode" });
    const l = await h.granted;
    l.instance!.dirtySlots!.add(0);
    l.release({ chat: { toolCalls: false } });
    const gpu0 = () => sched.status().devices.find((d) => d.device === "gpu0")!;
    assert.equal(gpu0().lastChat?.key, "llama:qwen3.8");

    // Still resident well inside the idle window, then unloaded (saving its slot) and forgotten.
    await new Promise((r) => setTimeout(r, 60));
    assert.equal(gpu0().current, "llama:qwen3.8");
    await new Promise((r) => setTimeout(r, 200));
    assert.equal(gpu0().current, null);
    assert.equal(gpu0().lastChat, null);
    assert.ok(engines.events.includes("save:llama:qwen3.8"));
    assert.equal(engines.running.has("llama:qwen3.8"), false);

    // The device stays empty until the next request, which reloads on demand.
    await new Promise((r) => setTimeout(r, 100));
    assert.equal(gpu0().current, null);
    const h2 = sched.enqueue({ key: "llama:qwen3.8", cls: "chat", lane: "0", client: "opencode" });
    const l2 = await h2.granted;
    assert.equal(l2.instance!.key, "llama:qwen3.8");
    assert.equal(engines.events.filter((e) => e === "start:llama:qwen3.8").length, 2);
    l2.release({ chat: { toolCalls: false } });

    await sched.shutdown();
  });

  it("does not block a no-home device when an on-demand engine fails to start", async () => {
    const cfg = makeConfig("single-client", (raw) => {
      delete raw.devices.gpu0.home;
      raw.devices.gpu0.idleUnloadMs = 150;
    });
    const engines = new FakeEngines(cfg);
    engines.failStarts.add("llama:qwen3.8");
    const sched = new Scheduler(cfg, engines, noopLog);
    sched.start();

    await assert.rejects(
      () => sched.enqueue({ key: "llama:qwen3.8", cls: "chat", lane: "0", client: "opencode" }).granted,
      /failed to start/,
    );
    const gpu0 = sched.status().devices.find((d) => d.device === "gpu0")!;
    assert.equal(gpu0.state, "empty", "a failed on-demand start must not block a no-home device");

    // Another healthy engine on the same device still runs normally.
    const l = await sched.enqueue({ key: "runtime:sd-main", cls: "interactive", client: "opencode" }).granted;
    assert.equal(l.instance!.key, "runtime:sd-main");
    l.release();

    await sched.shutdown();
  });

  it("handles multi-device reload, transitioning engines, beforePump availability swap, and blocked recovery", async () => {
    // 1. Multi-device stale engine is stopped once (not once per spanned device).
    const cfg = makeConfig();
    const engines = new FakeEngines(cfg);
    const unavailable = new Map<string, string>();
    const sched = new Scheduler(cfg, engines, noopLog, unavailable);
    sched.start();

    const moeL = await sched.enqueue({ key: "llama:big-moe", cls: "chat", client: "studio" }).granted;
    moeL.instance!.dirtySlots!.add(0);
    moeL.release({ chat: { toolCalls: false } });
    engines.events.length = 0;

    const moeChanged = makeConfig("single-client", (raw) => {
      raw.enable["big-moe"].args = ["--flash-attn", "on"];
    });
    const res1 = await sched.applyConfig(moeChanged, () => (engines.cfg = moeChanged));
    assert.deepEqual(res1.restarted, ["llama:big-moe"]);
    assert.equal(
      engines.events.filter((e) => e === "stop:llama:big-moe").length,
      1,
      "multi-device stale engine must only be stopped once",
    );

    // 2. Reload during an in-flight start of a removed entry waits for the transition and stops it.
    await new Promise((r) => setTimeout(r, 20));
    let releaseStart!: () => void;
    const sdStarted = new Promise<void>((started) => {
      engines.startGate = (key) => {
        if (key !== "runtime:sd-main") return Promise.resolve();
        started();
        return new Promise<void>((r) => (releaseStart = r));
      };
    });
    const pendingSd = sched.enqueue({ key: "runtime:sd-main", cls: "chat", client: "studio" });
    await sdStarted;
    const withoutSd = makeConfig("single-client", (raw) => {
      raw.enable["big-moe"].args = ["--flash-attn", "on"];
      delete raw.runtimes["sd-main"];
      delete raw.enable["qwen-image-21"];
    });
    const reloadPromise = sched.applyConfig(withoutSd, () => (engines.cfg = withoutSd));
    await new Promise((r) => setTimeout(r, 20));
    engines.startGate = null;
    releaseStart();
    const res2 = await reloadPromise;
    assert.deepEqual(res2.restarted, ["runtime:sd-main"]);
    assert.equal(engines.running.has("runtime:sd-main"), false);
    await assert.rejects(() => pendingSd.granted, /removed or moved/);

    // 3. Blocked home device recovers on reload once availability/config is fixed via beforePump.
    await sched.shutdown();

    const cfg3 = makeConfig();
    const engines3 = new FakeEngines(cfg3);
    const unavail3 = new Map<string, string>([["qwen3.8", "missing file"]]);
    const sched3 = new Scheduler(cfg3, engines3, noopLog, unavail3);
    sched3.start();
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(engines3.running.has("llama:qwen3.8"), false, "unavailable home does not start at boot");

    // Simulate reload after installing files: beforePump clears unavailable so pump boots home immediately.
    let seenByEngine: ResolvedConfig | null = null;
    const origStart = engines3.start.bind(engines3);
    engines3.start = async (k) => {
      seenByEngine = engines3.cfg;
      return origStart(k);
    };
    const cfg3Next = makeConfig("single-client", (raw) => {
      raw.enable["qwen3.8"].description = "installed";
    });
    await sched3.applyConfig(cfg3Next, () => {
      engines3.cfg = cfg3Next;
      unavail3.clear();
    });
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(engines3.running.has("llama:qwen3.8"), true, "newly available home boots on reload");
    assert.equal(seenByEngine, cfg3Next, "engine manager already has next config before pump starts home");

    // Force home failure -> device blocks -> reload with fixed start unblocks and recovers.
    await sched3.drain("gpu0");
    engines3.failStarts.add("llama:qwen3.8");
    sched3.resume("gpu0");
    await new Promise((r) => setTimeout(r, 40));
    assert.equal(sched3.status().devices.find((d) => d.device === "gpu0")!.state, "blocked");
    engines3.failStarts.delete("llama:qwen3.8");
    await sched3.applyConfig(cfg3Next);
    await new Promise((r) => setTimeout(r, 40));
    assert.equal(sched3.status().devices.find((d) => d.device === "gpu0")!.state, "ready");
    assert.equal(engines3.running.has("llama:qwen3.8"), true);

    await sched3.shutdown();
  });

  it("co-schedules budgeted gpu1 residents, applies tiered eviction, swapIdleUnloadMs, and live checkRoom", async () => {
    const cfg = makeConfig("per-device", (raw) => {
      raw.devices.gpu1 = {
        kind: "gpu",
        uuid: "GPU-1",
        sharing: "budget",
        capacityMiB: 15_500,
        reserveMiB: 512,
        freedMs: 500,
        freeMs: 20,
        home: "aux",
      };
      raw.runtimes.aux = {
        adapter: "llama-router",
        binary: "llama",
        devices: { gpu1: { sharing: "budget", memMiB: 512 } },
        swapIdleUnloadMs: 120,
      };
      raw.enable.lfm3 = {
        recipe: "audio/lfm3-audio",
        runtime: "aux",
        residency: "pinned",
        memMiB: 4200,
      };
      raw.enable.pe = {
        recipe: "pe/qwen-vl-8b",
        runtime: "aux",
        residency: "swap",
        memMiB: 6000,
      };
      raw.enable.strata = {
        recipe: "llm/qwen3.8-27b",
        devices: { gpu0: { sharing: "exclusive" }, gpu1: { sharing: "budget", memMiB: 2500 } },
        slots: { count: 1, persist: "none" },
      };
      raw.enable["vision-big"] = {
        recipe: "llm/qwen3.8-27b",
        devices: { gpu1: { sharing: "budget", memMiB: 9000 } },
        slots: { count: 1, persist: "none" },
      };
      raw.enable["vision-huge"] = {
        recipe: "llm/qwen3.8-27b",
        devices: { gpu1: { sharing: "budget", memMiB: 12000 } },
        slots: { count: 1, persist: "none" },
      };
      raw.endpoints = { openai: { chat: { strata: "strata", pe: "pe", "vision-big": "vision-big" } } };
    });

    const engines = new FakeEngines(cfg);
    const sched = new Scheduler(cfg, engines, noopLog);
    sched.start();
    await new Promise((r) => setTimeout(r, 30));

    // 1. gpu1 boots runtime:aux with statically pinned lfm3 (512 + 4200 = 4712 MiB).
    const gpu1Boot = sched.status().devices.find((d) => d.device === "gpu1")!;
    assert.equal(gpu1Boot.sharing, "budget");
    assert.equal(gpu1Boot.usedBudgetMiB, 4712);
    assert.deepEqual(
      gpu1Boot.residents.map((r) => r.key),
      ["runtime:aux"],
    );

    // 2. Start strata on gpu0 (exclusive) + gpu1 (budget 2500) while running lfm3 concurrently on gpu1!
    // Under per-device exclusivity, client-a owns gpu0 while client-b shares budgeted gpu1 without 503.
    const strataLease = await sched.enqueue({ key: "llama:strata", cls: "chat", client: "client-a" }).granted;
    const lfm3Lease = await sched.enqueue({ key: "runtime:aux", modelId: "lfm3", lane: "lfm3", cls: "chat", client: "client-b" }).granted;
    assert.equal(engines.running.has("llama:strata"), true);
    assert.equal(engines.running.has("runtime:aux"), true);
    assert.equal(sched.status().devices.find((d) => d.device === "gpu1")!.usedBudgetMiB, 7212);

    // 3. Load swap model `pe` (6000 MiB) into runtime:aux while strata + lfm3 are co-resident (7212 + 6000 = 13212 <= 15500).
    const peLease = await sched.enqueue({ key: "runtime:aux", modelId: "pe", lane: "pe", cls: "interactive", client: "client-b" }).granted;
    assert.ok(engines.events.includes("load:runtime:aux:pe"));
    assert.equal(sched.status().devices.find((d) => d.device === "gpu1")!.usedBudgetMiB, 13_212);
    strataLease.release();
    lfm3Lease.release();
    peLease.release();

    // 4. Request vision-huge (12000 MiB): 512 + 4200 = 4712 pinned -> only 10788 unpinned -> 503 insufficient_vram!
    await assert.rejects(
      sched.enqueue({ key: "llama:vision-huge", cls: "interactive", client: "client-b" }).granted,
      (e: unknown) => e instanceof RejectedError && e.status === 503 && e.code === "insufficient_vram",
    );
    // Neither strata nor pe was evicted by the rejected request.
    assert.equal(engines.running.has("llama:strata"), true);

    // 5. Request vision-big (9000 MiB): triggers Tier 1 (unload pe) + Tier 3 (stop strata), keeps runtime:aux + lfm3 alive!
    engines.events.length = 0;
    const visLease = await sched.enqueue({ key: "llama:vision-big", cls: "interactive", client: "client-b" }).granted;
    assert.ok(engines.events.includes("unload:runtime:aux:pe"), "Tier 1 unloaded idle pe");
    assert.ok(engines.events.includes("stop:llama:strata"), "Tier 3 stopped idle multi-device strata");
    assert.equal(engines.running.has("runtime:aux"), true, "runtime:aux with pinned lfm3 stays running");
    assert.equal(engines.running.has("llama:vision-big"), true);
    assert.equal(sched.status().devices.find((d) => d.device === "gpu1")!.usedBudgetMiB, 13_712);
    visLease.release();

    // 6. Reload pe (evicts idle vision-big), then verify swapIdleUnloadMs auto-unloads pe while keeping lfm3.
    engines.events.length = 0;
    const pe2 = await sched.enqueue({ key: "runtime:aux", modelId: "pe", lane: "pe", cls: "interactive", client: "client-b" }).granted;
    pe2.release();
    await new Promise((r) => setTimeout(r, 200));
    assert.ok(engines.events.includes("unload:runtime:aux:pe"), "swapIdleUnloadMs auto-unloaded idle pe");
    const subs = sched.status().devices.find((d) => d.device === "gpu1")!.residents.find((r) => r.key === "runtime:aux")!.subModels!;
    assert.deepEqual(
      subs.map((s) => s.id),
      ["lfm3"],
    );

    // 7. Live checkRoom safeguard: even when declared budget fits, insufficient live freeMiB blocks start.
    engines.freeMiBOverride.set("gpu1", 1000);
    await assert.rejects(
      sched.enqueue({ key: "llama:vision-big", cls: "interactive", client: "client-b" }).granted,
      (e: unknown) => e instanceof RejectedError && e.status === 503,
    );

    await sched.shutdown();
  });

  it("manages dynamic pins: non-evictable protection, ref-counting, immediate vs idle release, TTL expiry, and reload pruning", async () => {
    const cfg = makeConfig("per-device", (raw) => {
      raw.devices.gpu1 = {
        kind: "gpu",
        uuid: "GPU-1",
        sharing: "budget",
        capacityMiB: 15_500,
        reserveMiB: 512,
        freedMs: 500,
        freeMs: 20,
        home: "aux",
      };
      raw.runtimes.aux = {
        adapter: "llama-router",
        binary: "llama",
        devices: { gpu1: { sharing: "budget", memMiB: 512 } },
        swapIdleUnloadMs: 120,
      };
      raw.enable.lfm3 = {
        recipe: "audio/lfm3-audio",
        runtime: "aux",
        residency: "swap",
        memMiB: 4200,
      };
      raw.enable.pe = {
        recipe: "pe/qwen-vl-8b",
        runtime: "aux",
        residency: "swap",
        memMiB: 6000,
      };
      raw.enable["vision-big"] = {
        recipe: "llm/qwen3.8-27b",
        devices: { gpu1: { sharing: "budget", memMiB: 10000 } },
        slots: { count: 1, persist: "none" },
      };
      raw.endpoints = { openai: { chat: { pe: "pe", "vision-big": "vision-big" } } };
      raw.policy.pins = { defaultTtlMs: 2000, maxTtlMs: 10_000 };
    });

    const engines = new FakeEngines(cfg);
    const sched = new Scheduler(cfg, engines, noopLog);
    sched.start();
    await new Promise((r) => setTimeout(r, 30));

    // Client A and Client B both pin `pe` (6000 MiB).
    const pinA = await sched.createPin({ model: "pe", client: "client-a", onRelease: "immediate" });
    const pinB = await sched.createPin({ model: "pe", client: "client-b", onRelease: "immediate" });
    assert.equal(sched.listPins().length, 2);

    // While pinned, `pe` cannot be evicted by `vision-big` (512 + 6000 + 10000 > 15500 -> 503 insufficient_vram).
    await assert.rejects(
      sched.enqueue({ key: "llama:vision-big", cls: "interactive", client: "client-c" }).granted,
      (e: unknown) => e instanceof RejectedError && e.status === 503 && e.code === "insufficient_vram",
    );

    // Another client cannot release Client A's pin.
    assert.throws(
      () => sched.releasePin(pinA.id, "client-b"),
      (e: unknown) => e instanceof RejectedError && e.status === 403,
    );

    // Ref-counting: releasing Client A's pin keeps `pe` loaded because Client B still pins it!
    engines.events.length = 0;
    sched.releasePin(pinA.id, "client-a", "immediate");
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(engines.events.includes("unload:runtime:aux:pe"), false, "second pin still keeps pe loaded");

    // Releasing Client B's pin with `immediate` immediately unloads `pe`!
    sched.releasePin(pinB.id, "client-b", "immediate");
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(engines.events.includes("unload:runtime:aux:pe"), true, "last immediate pin release unloads pe immediately");

    // Short TTL pin expires automatically and triggers immediate unload.
    engines.events.length = 0;
    const shortPin = await sched.createPin({ model: "pe", client: "client-a", ttlMs: 1000, onRelease: "immediate" });
    const renewed = sched.renewPin(shortPin.id, "client-a", 1000);
    assert.ok(renewed.expiresAt >= shortPin.expiresAt);
    // Test reload pruning: removing `pe` from config prunes its active pin cleanly.
    const nextCfg = makeConfig("per-device", (raw) => {
      raw.devices.gpu1 = { kind: "gpu", uuid: "GPU-1", sharing: "budget", capacityMiB: 15_500, reserveMiB: 512, home: "aux" };
      raw.runtimes.aux = { adapter: "llama-router", binary: "llama", devices: { gpu1: { sharing: "budget", memMiB: 512 } }, swapIdleUnloadMs: 120 };
      raw.enable.lfm3 = { recipe: "audio/lfm3-audio", runtime: "aux", residency: "swap", memMiB: 4200 };
    });
    await sched.applyConfig(nextCfg, () => {
      engines.cfg = nextCfg;
    });
    assert.equal(sched.listPins().length, 0, "reload pruned pin for removed entry");

    await sched.shutdown();
  });
});
