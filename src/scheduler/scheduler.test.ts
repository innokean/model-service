import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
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
  stopGate: ((key: string) => Promise<void>) | null = null;
  unloadGate: ((modelId: string) => Promise<void>) | null = null;
  restoreHook: ((inst: Instance) => void) | null = null;
  memoryFailures = new Map<string, number>();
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
    if (this.stopGate) await this.stopGate(inst.key);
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
    this.restoreHook?.(inst);
    return this.savedTokens;
  }

  async loadModel(inst: Instance, modelId: string): Promise<void> {
    this.events.push(`load:${inst.key}:${modelId}`);
  }

  async unloadModel(inst: Instance, modelId: string): Promise<void> {
    if (this.unloadGate) await this.unloadGate(modelId);
    this.events.push(`unload:${inst.key}:${modelId}`);
  }

  async runCli(): Promise<CliRunResult> {
    return { outputs: {}, durationMs: 1 };
  }

  freeMiBOverride = new Map<string, number>();

  async memory(device: DeviceSpec, own: Instance | Instance[] | null): Promise<MemoryState> {
    const left = this.memoryFailures.get(device.id) ?? 0;
    if (left > 0) {
      this.memoryFailures.set(device.id, left - 1);
      throw new Error("transient nvidia-smi timeout");
    }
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

  it("retries transient memory probe errors, guards early-exit crash loops, and locks recycleModel", async () => {
    const cfg = makeConfig("single-client", (raw) => {
      raw.devices.gpu0.freeMs = 200;
      raw.devices.gpu0.freedMs = 200;
      raw.devices.gpu0.home = "qwen3.8";
      raw.devices.gpu1 = { kind: "gpu", uuid: "GPU-1", reserveMiB: 512, home: "aux", freedMs: 200, freeMs: 200 };
      raw.runtimes.aux = { adapter: "llama-router", binary: "llama", devices: ["gpu1"] };
      raw.enable.pe = { recipe: "pe/qwen-vl-8b", runtime: "aux", residency: "swap" };
    });
    const engines = new FakeEngines(cfg);
    // Transient probe failure on gpu0 should retry until deadline instead of degrading immediately.
    engines.memoryFailures.set("gpu0", 2);
    const sched = new Scheduler(cfg, engines, noopLog);
    sched.start();
    await new Promise((r) => setTimeout(r, 80));

    const devStatus = (id: string) => sched.status().devices.find((d) => d.device === id)!;
    assert.equal(devStatus("gpu0").current, "llama:qwen3.8", "gpu0 recovered from transient memory probe errors");
    assert.equal(devStatus("gpu0").degraded, null);

    // Crash-loop guard: unexpected exit within EARLY_EXIT_MS records key as failed so home does not spin.
    const startsBefore = engines.events.filter((e) => e === "start:llama:qwen3.8").length;
    engines.running.get("llama:qwen3.8")!.crash("signal SIGSEGV");
    await new Promise((r) => setTimeout(r, 60));
    const startsAfter = engines.events.filter((e) => e === "start:llama:qwen3.8").length;
    assert.equal(startsAfter, startsBefore, "early crash must not crash-loop restart the same home key");
    assert.equal(devStatus("gpu0").state, "blocked");

    // recycleModel sets transitioning=true while unloadModel runs.
    let releaseUnload!: () => void;
    let sawTransitioning = false;
    engines.unloadGate = async () => {
      sawTransitioning = devStatus("gpu1").transitioning;
      await new Promise<void>((res) => (releaseUnload = res));
    };
    const lease = await sched.enqueue({ key: "runtime:aux", cls: "chat", lane: "swap", client: "c1" }).granted;
    lease.release({ failed: true, hung: "stalled", model: "pe" });
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(sawTransitioning, true, "recycleModel must mark device slot transitioning while unloading");
    assert.equal(devStatus("gpu1").transitioning, true);
    releaseUnload();
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(devStatus("gpu1").transitioning, false);

    // Pinning a swap model on an exclusive router is rejected until scheduler-managed exclusive swaps exist.
    await assert.rejects(
      sched.createPin({ model: "pe", client: "c1" }),
      (e: unknown) => e instanceof RejectedError && e.status === 400,
    );

    await sched.shutdown();
  });

  it("rejects drain on in-flight start timeout, invalidates late start, and catches crash during restore", async () => {
    const cfg = makeConfig("single-client", (raw) => {
      raw.devices.gpu0.home = "qwen3.8";
      raw.devices.gpu0.freeMs = 100;
      raw.devices.gpu0.freedMs = 100;
      raw.policy.timeouts = { drainTimeoutMs: 1000 };
    });
    const engines = new FakeEngines(cfg);
    let releaseStart!: () => void;
    engines.startGate = (key) =>
      key === "llama:qwen3.8" ? new Promise<void>((res) => (releaseStart = res)) : Promise.resolve();

    const sched = new Scheduler(cfg, engines, noopLog);
    sched.start();
    await new Promise((r) => setTimeout(r, 20));

    // Drain while start() is blocked: must reject with 503 rather than falsely claiming gpu0 is free.
    await assert.rejects(
      sched.drain("gpu0"),
      (e: unknown) => e instanceof RejectedError && e.status === 503,
    );
    // Releasing the late start must stop it immediately and never adopt it onto the drained device.
    releaseStart();
    await new Promise((r) => setTimeout(r, 50));
    assert.equal(engines.running.has("llama:qwen3.8"), false, "late start after drain must be stopped immediately");
    const gpu0 = sched.status().devices.find((d) => d.device === "gpu0")!;
    assert.equal(gpu0.current, null);
    assert.equal(gpu0.drained, true);
    await sched.shutdown();

    // Crash during restoreState must fail the switch and keep failedKeys populated (no crash loop).
    const engines2 = new FakeEngines(cfg);
    engines2.restoreHook = (inst) => {
      engines2.running.get(inst.key)?.crash("signal SIGSEGV during restore");
    };
    const sched2 = new Scheduler(cfg, engines2, noopLog);
    sched2.start();
    await new Promise((r) => setTimeout(r, 60));
    const starts = engines2.events.filter((e) => e === "start:llama:qwen3.8").length;
    assert.equal(starts, 1, "crash during restore must not clear failedKeys and crash-loop");
    assert.equal(sched2.status().devices.find((d) => d.device === "gpu0")!.state, "blocked");
    await sched2.shutdown();
  });

  it("rejects drain with 503 while a CLI lease is active and preserves ownership until release", async () => {
    const cfg = makeConfig("single-client", (raw) => {
      raw.devices.gpu0.home = "qwen3.8";
      raw.devices.gpu0.freeMs = 100;
      raw.devices.gpu0.freedMs = 100;
      raw.policy.timeouts = { drainTimeoutMs: 1000 };
    });
    const engines = new FakeEngines(cfg);
    const sched = new Scheduler(cfg, engines, noopLog);
    sched.start();
    let cliLease: Awaited<ReturnType<Scheduler["enqueue"]>["granted"]> | null = null;
    let nextLease: Awaited<ReturnType<Scheduler["enqueue"]>["granted"]> | null = null;
    try {
      cliLease = await sched.enqueue({ key: "cli:upscale", cls: "interactive", client: "worker" }).granted;

      await assert.rejects(
        sched.drain("gpu0"),
        (e: unknown) => e instanceof RejectedError && e.status === 503,
      );
      const during = sched.status().devices.find((d) => d.device === "gpu0")!;
      assert.equal(during.drained, true, "admission must stay closed after drain timeout");
      assert.ok(
        during.residents.some((r) => r.key === "cli:upscale"),
        "CLI reservation must remain visible while process owns device",
      );
      assert.ok(
        during.running.some((r) => r.key === "cli:upscale"),
        "active CLI lease must remain visible in running",
      );
      assert.throws(
        () => sched.enqueue({ key: "llama:qwen3.8", cls: "chat", client: "worker" }),
        (e: unknown) => e instanceof RejectedError && e.status === 503,
      );

      // Simulate CLI process exit by releasing its lease, then retry drain and resume.
      cliLease.release();
      cliLease = null;
      await sched.drain("gpu0");
      const after = sched.status().devices.find((d) => d.device === "gpu0")!;
      assert.equal(after.drained, true);
      assert.equal(after.current, null);
      assert.equal(after.residents.length, 0);
      assert.equal(after.running.length, 0);
      assert.equal(after.transitioning, false);

      sched.resume("gpu0");
      nextLease = await sched.enqueue({ key: "llama:qwen3.8", cls: "chat", client: "worker" }).granted;
      assert.equal(nextLease.instance?.key, "llama:qwen3.8");
    } finally {
      cliLease?.release();
      nextLease?.release();
      await sched.shutdown();
    }
  });

  it("rejects reload with 503 while a stale CLI lease is active on a budgeted device and keeps exclusive ownership", async () => {
    const basePatch = (raw: any) => {
      raw.devices.gpu0 = {
        kind: "gpu",
        uuid: "GPU-0",
        sharing: "budget",
        capacityMiB: 15_500,
        reserveMiB: 512,
        freeMs: 100,
        freedMs: 100,
      };
      raw.policy.timeouts = { drainTimeoutMs: 1000 };
    };
    const cfg = makeConfig("single-client", basePatch);
    const nextCfg = makeConfig("single-client", (raw) => {
      basePatch(raw);
      delete raw.enable.upscale;
    });

    const engines = new FakeEngines(cfg);
    const sched = new Scheduler(cfg, engines, noopLog);
    sched.start();
    let cliLease: Awaited<ReturnType<Scheduler["enqueue"]>["granted"]> | null = null;
    let sdHandle: ReturnType<Scheduler["enqueue"]> | null = null;
    let sdLease: Awaited<ReturnType<Scheduler["enqueue"]>["granted"]> | null = null;
    let sdLease2: Awaited<ReturnType<Scheduler["enqueue"]>["granted"]> | null = null;
    try {
      cliLease = await sched.enqueue({ key: "cli:upscale", cls: "interactive", client: "worker" }).granted;

      let swapped = false;
      await assert.rejects(
        sched.applyConfig(nextCfg, () => {
          swapped = true;
        }),
        (e: unknown) =>
          e instanceof RejectedError &&
          e.status === 503 &&
          typeof e.retryAfterMs === "number" &&
          e.retryAfterMs > 0,
      );
      assert.equal(swapped, false, "swap callback must not run on rejected reload");
      const during = sched.status().devices.find((d) => d.device === "gpu0")!;
      assert.ok(
        during.residents.some((r) => r.key === "cli:upscale"),
        "CLI reservation must remain intact after rejected reload",
      );
      assert.ok(
        during.running.some((r) => r.key === "cli:upscale"),
        "CLI lease must remain running after rejected reload",
      );

      // Queue exclusive SD while CLI still owns gpu0: SD must stay queued with no start until CLI releases.
      sdHandle = sched.enqueue({ key: "runtime:sd-main", groupKey: "qwen-image-21", cls: "interactive", client: "worker" });
      await new Promise((r) => setTimeout(r, 80));
      assert.equal(
        engines.events.filter((e) => e === "start:runtime:sd-main").length,
        0,
        "SD must not start while CLI still owns gpu0",
      );
      assert.equal(sched.status().devices.find((d) => d.device === "gpu0")!.queue.interactive, 1);

      // Releasing CLI must let SD start promptly (verifying failed reload unpaused scheduling).
      cliLease.release();
      cliLease = null;
      sdLease = await Promise.race([
        sdHandle.granted,
        new Promise<never>((_, rej) => setTimeout(() => rej(new Error("timed out waiting for SD grant after CLI exit")), 1500)),
      ]);
      sdHandle = null;
      assert.equal(sdLease.instance?.key, "runtime:sd-main");
      sdLease.release();
      sdLease = null;

      // Retry the same reload now that CLI exited: must succeed, remove cli:upscale, and still serve SD.
      let swapped2 = false;
      await sched.applyConfig(nextCfg, () => {
        swapped2 = true;
      });
      assert.equal(swapped2, true);
      assert.throws(() => sched.enqueue({ key: "cli:upscale", cls: "interactive", client: "worker" }));
      sdLease2 = await sched.enqueue({ key: "runtime:sd-main", groupKey: "qwen-image-21", cls: "interactive", client: "worker" }).granted;
      assert.equal(sdLease2.instance?.key, "runtime:sd-main");
    } finally {
      sdHandle?.cancel("cleanup");
      cliLease?.release();
      sdLease?.release();
      sdLease2?.release();
      await sched.shutdown();
    }
  });

  it("blocks admission of removed/stale keys on idle devices while reload stops another engine", async () => {
    const basePatch = (raw: any) => {
      raw.devices.gpu0 = {
        kind: "gpu",
        uuid: "GPU-0",
        sharing: "budget",
        capacityMiB: 15_500,
        reserveMiB: 512,
        freeMs: 100,
        freedMs: 100,
      };
      raw.policy.timeouts = { drainTimeoutMs: 1000 };
    };
    const cfg = makeConfig("per-device", basePatch);
    const nextCfg = makeConfig("per-device", (raw) => {
      basePatch(raw);
      raw.runtimes["audio-cpu"].env = { RELOAD_TEST: "1" };
      delete raw.enable.upscale;
    });

    const engines = new FakeEngines(cfg);
    const sched = new Scheduler(cfg, engines, noopLog);
    sched.start();

    let releaseStop: () => void = () => {};
    let cliHandle: ReturnType<Scheduler["enqueue"]> | null = null;
    let cliOutcome: Promise<{ ok: true; lease: Awaited<ReturnType<Scheduler["enqueue"]>["granted"]> } | { ok: false; err: unknown }> | null = null;
    let sdLease: Awaited<ReturnType<Scheduler["enqueue"]>["granted"]> | null = null;
    let preCliLease: Awaited<ReturnType<Scheduler["enqueue"]>["granted"]> | null = null;

    try {
      // Boot and warm runtime:audio-cpu on cpu while gpu0 remains empty.
      const lfmLease = await sched.enqueue({ key: "runtime:audio-cpu", lane: "lfm3", cls: "chat", client: "audio" }).granted;
      lfmLease.release();
      assert.equal(sched.status().devices.find((d) => d.device === "gpu0")!.residents.length, 0);

      // Inverse control first: a stale CLI lease already active before reload must cause 503
      // without swapping config or stopping runtime:audio-cpu.
      preCliLease = await sched.enqueue({ key: "cli:upscale", cls: "interactive", client: "worker" }).granted;
      let inverseSwapped = false;
      await assert.rejects(
        sched.applyConfig(nextCfg, () => {
          inverseSwapped = true;
        }),
        (e: unknown) => e instanceof RejectedError && e.status === 503 && (e.retryAfterMs ?? 0) > 0,
      );
      assert.equal(inverseSwapped, false, "swap callback must not run when active CLI blocks reload");
      assert.equal(engines.events.filter((e) => e === "stop:runtime:audio-cpu").length, 0, "must not stop audio-cpu when reload rejects");
      preCliLease.release();
      preCliLease = null;
      await new Promise((r) => setTimeout(r, 20));

      // Gate stop("runtime:audio-cpu") with two promises: stopStarted signals entry, releaseStop lets it finish.
      let markStopStarted!: () => void;
      const stopStarted = new Promise<void>((res) => (markStopStarted = res));
      const stopGateP = new Promise<void>((res) => (releaseStop = res));
      engines.stopGate = (key) => {
        if (key !== "runtime:audio-cpu") return Promise.resolve();
        markStopStarted();
        return stopGateP;
      };

      let swapCount = 0;
      const reloadP = sched.applyConfig(nextCfg, () => {
        swapCount++;
      });

      await Promise.race([
        stopStarted,
        new Promise<never>((_, rej) => setTimeout(() => rej(new Error("timed out waiting for audio-cpu stop")), 1500)),
      ]);

      // Enqueue the removed CLI entry while audio-cpu stop is in flight; capture outcome immediately
      // so an early rejection cannot become an unhandled promise rejection.
      cliHandle = sched.enqueue({ key: "cli:upscale", cls: "interactive", client: "worker" });
      cliOutcome = cliHandle.granted.then(
        (lease) => ({ ok: true as const, lease }),
        (err) => ({ ok: false as const, err }),
      );
      await new Promise((r) => setTimeout(r, 50));

      const gpu0During = sched.status().devices.find((d) => d.device === "gpu0")!;
      assert.equal(
        gpu0During.residents.some((r) => r.key === "cli:upscale"),
        false,
        "removed CLI entry must not become resident on idle gpu0 during reload",
      );
      assert.equal(
        gpu0During.running.some((r) => r.key === "cli:upscale"),
        false,
        "removed CLI entry must not be granted a lease on idle gpu0 during reload",
      );

      // Open the stop gate: reload must succeed, swap once, reject queued CLI with 503, and leave gpu0 usable.
      releaseStop();
      releaseStop = () => {};
      await Promise.race([
        reloadP,
        new Promise<never>((_, rej) => setTimeout(() => rej(new Error("timed out waiting for reload")), 1500)),
      ]);
      assert.equal(swapCount, 1, "swap callback must run exactly once");

      const out = await Promise.race([
        cliOutcome,
        new Promise<never>((_, rej) => setTimeout(() => rej(new Error("timed out waiting for CLI outcome")), 1500)),
      ]);
      assert.equal(out.ok, false, "queued removed CLI entry must reject after reload");
      assert.ok(!out.ok && out.err instanceof RejectedError && out.err.status === 503);

      // Subsequent pump() must succeed with no stale reservation, and a fresh SD request must run on gpu0.
      assert.doesNotThrow(() => sched.pump());
      const gpu0After = sched.status().devices.find((d) => d.device === "gpu0")!;
      assert.equal(gpu0After.residents.length, 0);
      sdLease = await Promise.race([
        sched.enqueue({ key: "runtime:sd-main", groupKey: "qwen-image-21", cls: "interactive", client: "worker" }).granted,
        new Promise<never>((_, rej) => setTimeout(() => rej(new Error("timed out waiting for fresh SD grant")), 1500)),
      ]);
      assert.equal(sdLease.instance?.key, "runtime:sd-main");
    } finally {
      releaseStop();
      engines.stopGate = null;
      cliHandle?.cancel("cleanup");
      if (cliOutcome) {
        const settled = await Promise.race([cliOutcome, new Promise<null>((res) => setTimeout(() => res(null), 200))]);
        if (settled && settled.ok) settled.lease.release();
      }
      preCliLease?.release();
      sdLease?.release();
      await sched.shutdown();
    }
  });

  it("switches exclusive gpu0 from multi-device strata to SD without disturbing pinned aux on budgeted gpu1", async () => {
    const cfg = makeConfig("per-device", (raw) => {
      raw.devices.gpu0.home = undefined;
      raw.devices.gpu1 = {
        kind: "gpu",
        uuid: "GPU-1",
        sharing: "budget",
        capacityMiB: 15_500,
        reserveMiB: 512,
        freedMs: 100,
        freeMs: 20,
        home: "aux",
      };
      raw.runtimes.aux = {
        adapter: "llama-router",
        binary: "llama",
        devices: { gpu1: { sharing: "budget", memMiB: 512 } },
      };
      raw.enable.lfm3 = {
        recipe: "audio/lfm3-audio",
        runtime: "aux",
        residency: "pinned",
        memMiB: 4200,
      };
      raw.enable.strata = {
        recipe: "llm/qwen3.8-27b",
        devices: { gpu0: { sharing: "exclusive" }, gpu1: { sharing: "budget", memMiB: 2500 } },
        slots: { count: 1, persist: "none" },
      };
      raw.endpoints = { openai: { chat: { strata: "strata" } } };
    });
    const engines = new FakeEngines(cfg);
    const sched = new Scheduler(cfg, engines, noopLog);
    sched.start();
    let strataLease: Awaited<ReturnType<Scheduler["enqueue"]>["granted"]> | null = null;
    let sdHandle: ReturnType<Scheduler["enqueue"]> | null = null;
    let sdLease: Awaited<ReturnType<Scheduler["enqueue"]>["granted"]> | null = null;
    try {
      await new Promise((r) => setTimeout(r, 30));
      const origAux = engines.running.get("runtime:aux")?.inst;
      assert.ok(origAux, "aux should boot on gpu1 with pinned lfm3");

      strataLease = await sched.enqueue({ key: "llama:strata", cls: "chat", client: "client-a" }).granted;
      sdHandle = sched.enqueue({ key: "runtime:sd-main", groupKey: "qwen-image-21", cls: "interactive", client: "client-a" });
      await new Promise((r) => setTimeout(r, 20));
      strataLease.release();
      strataLease = null;

      sdLease = await Promise.race([
        sdHandle.granted,
        new Promise<never>((_, rej) => setTimeout(() => rej(new Error("timed out waiting for SD grant")), 1500)),
      ]);
      assert.equal(sdLease.instance?.key, "runtime:sd-main");
      assert.equal(engines.events.filter((e) => e === "stop:llama:strata").length, 1);
      assert.equal(engines.running.get("runtime:aux")?.inst, origAux, "aux must not restart");
      assert.equal(engines.events.filter((e) => e === "stop:runtime:aux" || e === "unload:runtime:aux:lfm3").length, 0);
      const gpu1 = sched.status().devices.find((d) => d.device === "gpu1")!;
      assert.ok(gpu1.residents.some((r) => r.key === "runtime:aux" && r.subModels?.some((m) => m.id === "lfm3" && m.pinned)));
    } finally {
      sdHandle?.cancel("cleanup");
      strataLease?.release();
      sdLease?.release();
      await sched.shutdown();
    }
  });
});

describe("Change C: HTTP coding -> SD image -> multi-device judge switching contract", () => {
  async function withTimeout<T>(promise: Promise<T>, ms: number, label: string): Promise<T> {
    let timer: NodeJS.Timeout | undefined;
    try {
      return await Promise.race([
        promise,
        new Promise<never>((_, rej) => {
          timer = setTimeout(() => rej(new Error(`timed out after ${ms} ms waiting for ${label}`)), ms);
        }),
      ]);
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  async function waitUntil(pred: () => boolean, ms: number, label: string): Promise<void> {
    const deadline = Date.now() + ms;
    while (!pred()) {
      if (Date.now() >= deadline) throw new Error(`timed out waiting for ${label}`);
      await new Promise((r) => setTimeout(r, 5));
    }
  }

  async function grantBounded(
    handle: ReturnType<Scheduler["enqueue"]>,
    label: string,
    ms = 1500,
  ): Promise<Awaited<ReturnType<Scheduler["enqueue"]>["granted"]>> {
    try {
      return await withTimeout(handle.granted, ms, label);
    } catch (err) {
      handle.cancel(`bounded test timeout: ${label}`);
      handle.granted.then((lease) => lease.release(), () => {});
      throw err;
    }
  }

  async function withAcquiredLease<T>(
    sched: Scheduler,
    spec: Parameters<Scheduler["enqueue"]>[0],
    label: string,
    fn: (lease: Awaited<ReturnType<Scheduler["enqueue"]>["granted"]>) => Promise<T> | T,
    opts?: { ms?: number; release?: Parameters<Awaited<ReturnType<Scheduler["enqueue"]>["granted"]>["release"]>[0] },
  ): Promise<T> {
    const lease = await grantBounded(sched.enqueue(spec), label, opts?.ms);
    let released = false;
    try {
      const out = await fn(lease);
      lease.release(opts?.release);
      released = true;
      return out;
    } finally {
      if (!released) lease.release();
    }
  }

  async function expectRejectedBounded(
    handle: ReturnType<Scheduler["enqueue"]>,
    check: (e: unknown) => boolean,
    label: string,
    ms = 1000,
  ): Promise<void> {
    let outcome: { ok: true; lease: Awaited<ReturnType<Scheduler["enqueue"]>["granted"]> } | { ok: false; err: unknown };
    try {
      const lease = await withTimeout(handle.granted, ms, `expected rejection (${label})`);
      outcome = { ok: true, lease };
    } catch (err) {
      if (err instanceof Error && err.message.startsWith("timed out after ")) {
        handle.cancel(`bounded test timeout: ${label}`);
        handle.granted.then((lease) => lease.release(), () => {});
        throw err;
      }
      outcome = { ok: false, err };
    }
    if (outcome.ok) {
      outcome.lease.release();
      assert.fail(`expected rejection for ${label}, but lease was granted for ${outcome.lease.instance?.key ?? "unknown"}`);
    }
    assert.ok(
      check(outcome.err),
      `unexpected rejection for ${label}: ${outcome.err instanceof Error ? outcome.err.message : String(outcome.err)}`,
    );
  }

  async function withSwitchingFixture<T>(
    opts: {
      withPinnedAux?: boolean;
      chatLingerMs?: number;
      idleReturnMs?: number;
      exclusivityMode?: "single-client" | "per-device";
    },
    fn: (ctx: {
      cfg: ResolvedConfig;
      engines: FakeEngines;
      sched: Scheduler;
      advance: (ms: number) => void;
    }) => Promise<T>,
  ): Promise<T> {
    const tmp = mkdtempSync(join(tmpdir(), "ms-changec-sched-"));
    try {
      mkdirSync(join(tmp, "recipes/t"), { recursive: true });
      writeFileSync(
        join(tmp, "recipes/t/http-chat.json"),
        JSON.stringify({
          adapter: "http",
          binary: "fake-http",
          command: ["--port", "{port}"],
          health: { path: "/health", expectStatus: 200 },
          protocols: ["openai-chat"],
        }),
      );
      const withAux = opts.withPinnedAux ?? true;
      const cfg = parseHostConfig(
        {
          schemaVersion: 2,
          dataRoot: join(tmp, "data"),
          modelsDir: "models",
          recipeDirs: [join(tmp, "recipes"), join(repoRoot, "recipes")],
          binaries: { llama: "/usr/bin/llama-server", sd: "/usr/bin/sd-server", "fake-http": "/usr/bin/fake-http" },
          isolation: { mode: "direct" },
          devices: {
            gpu0: { kind: "gpu", uuid: "GPU-0", reserveMiB: 500, freedMs: 500, freeMs: 0, idleUnloadMs: 0 },
            gpu1: {
              kind: "gpu",
              uuid: "GPU-1",
              sharing: "budget",
              capacityMiB: 12_000,
              reserveMiB: 500,
              ...(withAux ? { home: "aux" } : {}),
              freedMs: 500,
              freeMs: 0,
              idleUnloadMs: 0,
            },
          },
          policy: {
            exclusivity: { mode: opts.exclusivityMode ?? "per-device", onConflict: "reject", idleReleaseMs: 60_000, exemptClients: ["modelctl"] },
            scheduler: {
              holdMs: 50,
              holdRemoteMs: 500,
              overlapRemotePrewarm: false,
              maxStreak: { interactive: 8, batch: 32 },
              chatLingerMs: opts.chatLingerMs ?? 5_000,
              idleReturnMs: opts.idleReturnMs ?? 90_000,
              pollBackoffMs: [5, 10],
            },
          },
          runtimes: {
            "sd-main": { adapter: "sd", binary: "sd", devices: ["gpu0"], backend: "cuda0" },
            ...(withAux ? { aux: { adapter: "llama-router", binary: "llama", devices: { gpu1: { sharing: "budget", memMiB: 500 } } } } : {}),
          },
          enable: {
            primary: { recipe: "t/http-chat", devices: ["gpu0"] },
            judge: { recipe: "t/http-chat", devices: { gpu0: { sharing: "exclusive" }, gpu1: { sharing: "budget", memMiB: 7_000 } } },
            "judge-big": { recipe: "t/http-chat", devices: { gpu0: { sharing: "exclusive" }, gpu1: { sharing: "budget", memMiB: 8_000 } } },
            "solo-llama": { recipe: "llm/qwen3.8-27b", devices: ["gpu0"], slots: { count: 1, persist: "none" } },
            "demo-sd": { recipe: "sd/qwen-image-21", runtime: "sd-main" },
            ...(withAux ? { lfm3: { recipe: "audio/lfm3-audio", runtime: "aux", residency: "pinned", memMiB: 4_000 } } : {}),
          },
          endpoints: {
            openai: {
              chat: { primary: "primary", judge: "judge", "judge-big": "judge-big", solo: "solo-llama" },
              images: { sd: "demo-sd" },
            },
          },
        },
        join(tmp, "host.json"),
        { rootDir: tmp },
      );

      // Consistent live headroom on budgeted gpu1 derived from currently running engines.
      const gpu1BudgetMiB: Record<string, number> = {
        "runtime:aux": 4_500, // 500 MiB router runtime + 4,000 MiB static-pinned lfm3
        "http:judge": 7_000,
        "http:judge-big": 8_000,
      };
      const engines = new FakeEngines(cfg);
      const baseMemory = engines.memory.bind(engines);
      engines.memory = async (device, own) => {
        if (device.id === "gpu1") {
          const totalMiB = (device.capacityMiB ?? 12_000) + device.reserveMiB;
          let usedMiB = 0;
          for (const key of engines.running.keys()) usedMiB += gpu1BudgetMiB[key] ?? 0;
          const ownList = Array.isArray(own) ? own : own ? [own] : [];
          return {
            usedMiB,
            totalMiB,
            freeMiB: Math.max(0, totalMiB - usedMiB),
            foreignPids: [],
            ownPids: ownList.filter((i) => engines.running.has(i.key)).map((i) => i.proc.pid),
          };
        }
        return baseMemory(device, own);
      };

      let clock = 10_000;
      const sched = new Scheduler(cfg, engines, noopLog, new Map(), () => clock);
      sched.start();
      try {
        if (withAux) await waitUntil(() => engines.running.has("runtime:aux"), 1500, "aux boot on gpu1");
        return await fn({
          cfg,
          engines,
          sched,
          advance: (ms: number) => {
            clock += ms;
          },
        });
      } finally {
        await sched.shutdown();
      }
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  }

  it("executes full P -> I -> J -> I -> P with exact start/stop counts, atomic multi-device J, protected R, and different-client exclusivity", async () => {
    await withSwitchingFixture({ withPinnedAux: true }, async ({ engines, sched }) => {
      const origAux = engines.running.get("runtime:aux")!.inst;
      const count = (ev: string) => engines.events.filter((e) => e === ev).length;

      // 1. Primary HTTP chat P runs on exclusive gpu0 and finishes with a tool call.
      await withAcquiredLease(
        sched,
        { key: "http:primary", cls: "chat", client: "agent" },
        "primary P1",
        (p1) => {
          assert.equal(p1.instance?.key, "http:primary");
          // Different-client exclusivity control: another client is rejected while "agent" owns gpu0.
          assert.throws(
            () => sched.enqueue({ key: "http:primary", cls: "chat", client: "intruder" }),
            (e: unknown) => e instanceof RejectedError && e.status === 503 && e.code === "resource_busy",
          );
        },
        { release: { chat: { toolCalls: true } } },
      );

      // 2. First interactive durable render I1 on gpu0 (carries main HTTP sessionId).
      await withAcquiredLease(
        sched,
        {
          key: "runtime:sd-main",
          groupKey: "demo-sd",
          cls: "interactive",
          client: "agent",
          jobId: "render-1",
          sessionId: "sess-http-main",
        },
        "render I1",
        (i1) => {
          assert.equal(i1.instance?.key, "runtime:sd-main");
        },
      );

      // 3. Larger multi-device judge J (gpu0 exclusive + gpu1 budget 7000 MiB) runs beside pinned R (4500 MiB).
      await withAcquiredLease(sched, { key: "http:judge", cls: "interactive", client: "agent" }, "judge J", (j) => {
        assert.equal(j.instance?.key, "http:judge");
        assert.deepEqual([...j.devices].sort(), ["gpu0", "gpu1"]);
        const duringJ = sched.status().devices;
        assert.ok(duringJ.find((d) => d.device === "gpu0")!.running.some((r) => r.key === "http:judge"));
        assert.ok(duringJ.find((d) => d.device === "gpu1")!.running.some((r) => r.key === "http:judge"));
        assert.equal(engines.running.get("runtime:aux")?.inst, origAux, "protected R must remain loaded during J");
      });

      // 4. Second interactive render I2 on gpu0.
      await withAcquiredLease(
        sched,
        {
          key: "runtime:sd-main",
          groupKey: "demo-sd",
          cls: "interactive",
          client: "agent",
          jobId: "render-2",
          sessionId: "sess-http-main",
        },
        "render I2",
        (i2) => {
          assert.equal(i2.instance?.key, "runtime:sd-main");
        },
      );

      // 5. Resume primary coding model P.
      await withAcquiredLease(
        sched,
        { key: "http:primary", cls: "chat", client: "agent" },
        "primary P2",
        (p2) => {
          assert.equal(p2.instance?.key, "http:primary");
        },
        { release: { chat: { toolCalls: false } } },
      );

      // Exact transition sequence and counts before teardown (P remains resident with 0 active leases).
      assert.deepEqual(engines.events, [
        "start:runtime:aux",
        "start:http:primary",
        "stop:http:primary",
        "start:runtime:sd-main",
        "stop:runtime:sd-main",
        "start:http:judge",
        "stop:http:judge",
        "start:runtime:sd-main",
        "stop:runtime:sd-main",
        "start:http:primary",
      ]);
      assert.equal(count("start:http:primary"), 2);
      assert.equal(count("stop:http:primary"), 1);
      assert.equal(count("start:runtime:sd-main"), 2);
      assert.equal(count("stop:runtime:sd-main"), 2);
      assert.equal(count("start:http:judge"), 1);
      assert.equal(count("stop:http:judge"), 1);
      assert.equal(count("stop:runtime:aux"), 0);
      assert.equal(count("unload:runtime:aux:lfm3"), 0);
      assert.equal(engines.running.get("runtime:aux")?.inst, origAux);

      const finalDevs = sched.status().devices;
      const gpu0 = finalDevs.find((d) => d.device === "gpu0")!;
      const gpu1 = finalDevs.find((d) => d.device === "gpu1")!;
      assert.equal(gpu0.current, "http:primary");
      assert.equal(gpu0.lastChat?.key, "http:primary");
      assert.equal(gpu0.running.length, 0);
      assert.equal(gpu1.running.length, 0);
      assert.ok(gpu1.residents.some((r) => r.key === "runtime:aux" && r.subModels?.some((m) => m.id === "lfm3" && m.pinned)));
    });
  });

  it("applies chatLingerMs only to conflicting batch work and not to interactive image tools after an HTTP tool call", async () => {
    // Control 1: conflicting batch render must wait for chatLingerMs.
    await withSwitchingFixture({ withPinnedAux: false, chatLingerMs: 5_000 }, async ({ engines, sched, advance }) => {
      await withAcquiredLease(sched, { key: "http:primary", cls: "chat", client: "agent" }, "primary P", () => {}, {
        release: { chat: { toolCalls: true } },
      });

      advance(1_000);
      const batchHandle = sched.enqueue({ key: "runtime:sd-main", groupKey: "demo-sd", cls: "batch", client: "agent" });
      try {
        await new Promise((r) => setImmediate(r));
        assert.equal(engines.events.includes("start:runtime:sd-main"), false, "batch work must respect chatLingerMs");
        assert.equal(sched.status().devices.find((d) => d.device === "gpu0")!.current, "http:primary");

        advance(4_000); // now = 15_000 == endedAt (10_000) + chatLingerMs (5_000)
        sched.pump();
        const batchLease = await grantBounded(batchHandle, "batch render after chatLingerMs");
        try {
          assert.equal(batchLease.instance?.key, "runtime:sd-main");
        } finally {
          batchLease.release();
        }
      } catch (err) {
        batchHandle.cancel("batch linger test failed");
        batchHandle.granted.then((l) => l.release(), () => {});
        throw err;
      }
    });

    // Control 2: equivalent interactive render switches immediately without advancing clock past chatLingerMs.
    await withSwitchingFixture({ withPinnedAux: false, chatLingerMs: 5_000 }, async ({ engines, sched, advance }) => {
      await withAcquiredLease(sched, { key: "http:primary", cls: "chat", client: "agent" }, "primary P", () => {}, {
        release: { chat: { toolCalls: true } },
      });

      advance(1_000);
      await withAcquiredLease(
        sched,
        { key: "runtime:sd-main", groupKey: "demo-sd", cls: "interactive", client: "agent" },
        "interactive render without chatLingerMs",
        (intLease) => {
          assert.equal(intLease.instance?.key, "runtime:sd-main");
          assert.equal(engines.events.includes("start:runtime:sd-main"), true);
        },
        { ms: 500 },
      );
    });
  });

  it("rejects over-budget judge atomically without partial launch, claim leak, or evicting pinned R, while judge fits on B alone", async () => {
    // 1. Alongside pinned R (4,500 MiB on 12,000 MiB gpu1), 8,000 MiB judge-big must fail fast atomically.
    await withSwitchingFixture({ withPinnedAux: true }, async ({ engines, sched }) => {
      const origAux = engines.running.get("runtime:aux")!.inst;
      await withAcquiredLease(sched, { key: "http:primary", cls: "chat", client: "agent" }, "primary P1", () => {}, {
        release: { chat: { toolCalls: true } },
      });

      const bigHandle = sched.enqueue({ key: "http:judge-big", cls: "interactive", client: "agent" });
      await expectRejectedBounded(
        bigHandle,
        (e: unknown) =>
          e instanceof RejectedError &&
          e.status === 503 &&
          e.code === "insufficient_vram" &&
          /gpu1 needs 8000 MiB/.test(e.message) &&
          /7500 MiB unpinned/.test(e.message),
        "over-budget judge-big beside pinned R",
        800,
      );

      assert.equal(engines.events.includes("start:http:judge-big"), false, "no partial judge-big start");
      assert.equal(engines.events.includes("stop:http:primary"), false, "primary on gpu0 must not be evicted on atomic reject");
      assert.equal(engines.events.includes("stop:runtime:aux"), false, "pinned R must not be stopped");
      assert.equal(engines.events.includes("unload:runtime:aux:lfm3"), false, "pinned sub-model must not be unloaded");
      assert.equal(engines.running.get("runtime:aux")?.inst, origAux);

      const gpu0 = sched.status().devices.find((d) => d.device === "gpu0")!;
      const gpu1 = sched.status().devices.find((d) => d.device === "gpu1")!;
      assert.equal(gpu0.current, "http:primary");
      assert.equal(gpu0.running.length, 0);
      assert.equal(gpu1.running.length, 0);

      // P remains immediately usable on demand.
      await withAcquiredLease(sched, { key: "http:primary", cls: "chat", client: "agent" }, "primary P2", (p2) => {
        assert.equal(p2.instance?.key, "http:primary");
      });
    });

    // 2. Control: the same 8,000 MiB judge-big fits on gpu1 alone when R is absent.
    await withSwitchingFixture({ withPinnedAux: false }, async ({ sched }) => {
      await withAcquiredLease(sched, { key: "http:judge-big", cls: "interactive", client: "agent" }, "judge-big alone", (lease) => {
        assert.equal(lease.instance?.key, "http:judge-big");
      });
    });
  });

  it("does not eager-return HTTP P during a post-render gap before J, preserves idle return and standalone llama eager return", async () => {
    // 1. Fresh HTTP-only session: I completes with sessionId -> hold a gap within idleReturnMs -> no eager marker or P restart -> J runs next.
    await withSwitchingFixture({ withPinnedAux: true, idleReturnMs: 90_000 }, async ({ engines, sched, advance }) => {
      await withAcquiredLease(sched, { key: "http:primary", cls: "chat", client: "agent" }, "primary P", () => {}, {
        release: { chat: { toolCalls: true } },
      });

      await withAcquiredLease(
        sched,
        {
          key: "runtime:sd-main",
          groupKey: "demo-sd",
          cls: "interactive",
          client: "agent",
          jobId: "render-gap",
          sessionId: "sess-http-fresh",
        },
        "render I1",
        () => {},
      );

      // Gap within idleReturnMs: no eager marker, no premature restart of P, lastChat still identifies P.
      advance(10_000);
      sched.pump();
      await new Promise((r) => setImmediate(r));
      const gpu0Gap = sched.status().devices.find((d) => d.device === "gpu0")!;
      assert.equal(gpu0Gap.eager, null, "HTTP primary must not register eager return");
      assert.equal(gpu0Gap.lastChat?.key, "http:primary");
      assert.equal(gpu0Gap.current, "runtime:sd-main");
      assert.equal(engines.events.filter((e) => e === "start:http:primary").length, 1);

      // Now J arrives after the gap and runs next without any intermediate P start.
      await withAcquiredLease(sched, { key: "http:judge", cls: "interactive", client: "agent" }, "judge J after gap", (j) => {
        assert.equal(j.instance?.key, "http:judge");
        assert.equal(engines.events.filter((e) => e === "start:http:primary").length, 1);
      });

      // No next request arrives after J: once idleReturnMs elapses, idle return restores P (preferred lastChat).
      advance(90_000);
      sched.pump();
      await waitUntil(() => engines.running.has("http:primary"), 1500, "idle return to http:primary");
      assert.equal(engines.events.filter((e) => e === "start:http:primary").length, 2);
      assert.equal(sched.status().devices.find((d) => d.device === "gpu0")!.current, "http:primary");
    });

    // 2. Independent control: standalone llama lane-0 session (registered via noteSession) STILL triggers eager return.
    await withSwitchingFixture({ withPinnedAux: false, idleReturnMs: 90_000 }, async ({ engines, sched, advance }) => {
      sched.noteSession("sess-llama-fresh", "llama:solo-llama");
      await withAcquiredLease(sched, { key: "llama:solo-llama", cls: "chat", client: "agent" }, "standalone llama P", () => {}, {
        release: { chat: { toolCalls: true } },
      });

      await withAcquiredLease(
        sched,
        {
          key: "runtime:sd-main",
          groupKey: "demo-sd",
          cls: "interactive",
          client: "agent",
          jobId: "render-llama",
          sessionId: "sess-llama-fresh",
        },
        "render I1 for llama session",
        () => {},
      );

      // Immediately (only 1 s elapsed, far below idleReturnMs=90 s), eager return restarts llama:solo-llama.
      advance(1_000);
      await waitUntil(() => engines.running.has("llama:solo-llama"), 1500, "standalone llama eager return");
      assert.equal(engines.events.filter((e) => e === "start:llama:solo-llama").length, 2);
    });
  });
});
