import type { DeviceSpec, ResolvedConfig } from "../config/types.ts";
import type { EngineManager, Instance } from "../engines/adapter.ts";
import { backoffDelay, sleep } from "../engines/proc.ts";
import type { Log } from "../log.ts";

/**
 * Multi-device lifecycle manager: owns the live state of every configured GPU and CPU device,
 * enforces strict 1-engine-per-device, verifies VRAM/RAM release and absence of foreign GPU
 * processes before starting, saves/restores opt-in KV state, and handles degraded/blocked recovery.
 */

export type DeviceState = "empty" | "starting" | "ready" | "stopping" | "blocked";

export class DeviceError extends Error {
  readonly kind: "foreign" | "blocked" | "start" | "degraded";
  constructor(kind: DeviceError["kind"], message: string) {
    super(message);
    this.kind = kind;
  }
}

export interface Transition {
  at: string;
  from: string | null;
  to: string | null;
  ms: number;
  ok: boolean;
  detail?: string;
  phases?: Record<string, number>;
}

export class DeviceSlot {
  readonly id: string;
  /** Replaced on online reload (home, fallback, thresholds); kind and uuid never change. */
  spec: DeviceSpec;
  state: DeviceState = "empty";
  drained = false;
  foreign: number[] | null = null;
  blockedReason: string | null = null;
  degraded: { reason: string; failures: number } | null = null;
  static readonly MAX_DEGRADED = 10;

  currentKey: string | null = null;
  instance: Instance | null = null;
  transitioning = false;
  readonly transitions: Transition[] = [];

  constructor(spec: DeviceSpec) {
    this.id = spec.id;
    this.spec = spec;
  }

  get available(): boolean {
    return !this.drained && this.state !== "blocked" && !this.foreign && !this.degraded;
  }

  record(log: Log, from: string | null, to: string | null, t0: number, ok: boolean, detail?: string, phases?: Record<string, number>) {
    const t: Transition = { at: new Date().toISOString(), from, to, ms: Date.now() - t0, ok, detail, phases };
    this.transitions.push(t);
    if (this.transitions.length > 50) this.transitions.shift();
    log("device.transition", { device: this.id, ...t });
  }
}

export class DevicePool {
  readonly slots = new Map<string, DeviceSlot>();
  private cfg: ResolvedConfig;
  private readonly engines: EngineManager;
  private readonly log: Log;
  private readonly stoppingInsts = new WeakSet<Instance>();
  private readonly stoppingPromises = new WeakMap<Instance, Promise<Record<string, number>>>();
  onChange: (devices: string[]) => void = () => {};

  constructor(cfg: ResolvedConfig, engines: EngineManager, log: Log) {
    this.cfg = cfg;
    this.engines = engines;
    this.log = log;
    for (const spec of Object.values(cfg.devices)) {
      this.slots.set(spec.id, new DeviceSlot(spec));
    }
  }

  get(id: string): DeviceSlot | undefined {
    return this.slots.get(id);
  }

  /** Online reload: same device set (see reloadBlockers), possibly new home/fallback/thresholds. */
  applyConfig(next: ResolvedConfig) {
    this.cfg = next;
    for (const slot of this.slots.values()) slot.spec = next.devices[slot.id] ?? slot.spec;
  }

  /**
   * Atomically transition `deviceIds` to `key` (or clear them for one-shot `cli:*` execution).
   * Stops any conflicting engines across `deviceIds` (including all devices those engines span),
   * verifies memory release, checks devices are free, starts `key`, and restores opt-in state.
   */
  async switchTo(key: string, deviceIds: string[]): Promise<void> {
    const targets = deviceIds.map((id) => {
      const s = this.slots.get(id);
      if (!s) throw new DeviceError("start", `unknown device "${id}"`);
      if (s.transitioning) throw new Error(`${id}: switch already in progress`);
      if (s.state === "blocked") throw new DeviceError("blocked", s.blockedReason ?? "blocked");
      if (s.degraded) throw new DeviceError("degraded", s.degraded.reason);
      return s;
    });

    if (targets.every((s) => s.currentKey === key && (key.startsWith("cli:") || s.instance !== null))) return;

    // Collect every distinct resident instance overlapping any target device (and all devices it spans).
    const conflicting = new Set<Instance>();
    const lockedIds = new Set<string>(deviceIds);
    for (const s of targets) {
      if (s.instance) {
        conflicting.add(s.instance);
        for (const d of s.instance.devices) lockedIds.add(d);
      }
    }

    const lockedSlots = [...lockedIds].map((id) => this.slots.get(id)!);
    for (const s of lockedSlots) {
      if (s.transitioning) throw new Error(`${s.id}: switch already in progress`);
    }
    for (const s of lockedSlots) s.transitioning = true;

    const prevKeys = new Map(lockedSlots.map((s) => [s.id, s.currentKey]));
    const t0 = Date.now();
    const phases: Record<string, number> = {};
    const timed = async <T>(name: string, f: () => Promise<T>): Promise<T> => {
      const t = Date.now();
      try {
        return await f();
      } finally {
        phases[name] = (phases[name] ?? 0) + Date.now() - t;
      }
    };

    try {
      // 1. Stop every conflicting engine (saving opt-in KV state first) and verify freed.
      for (const inst of conflicting) {
        const stopPhases = await this.stopInstanceInternal(inst, true);
        for (const [k, v] of Object.entries(stopPhases)) phases[k] = (phases[k] ?? 0) + v;
      }
      // Clear any lingering non-instance CLI reservation markers on targets.
      for (const s of targets) {
        if (!s.instance) {
          s.currentKey = null;
          if (s.state !== "blocked") s.state = "empty";
        }
      }

      // 2. Verify every target device is free (no foreign GPU processes, memory within reserve).
      await timed("checkMs", async () => {
        for (const s of targets) await this.checkFree(s);
      });

      // 3. One-shot CLI reservation: devices are now verified empty & ready to host the CLI run.
      if (key.startsWith("cli:")) {
        for (const s of targets) {
          s.currentKey = key;
          s.instance = null;
          s.state = "ready";
          s.record(this.log, prevKeys.get(s.id) ?? null, key, t0, true, "reserved for CLI task", phases);
        }
        return;
      }

      // 4. Start daemon engine (retry once on start error after re-checking devices are free).
      for (const s of targets) s.state = "starting";
      let inst: Instance;
      try {
        inst = await timed("startMs", () => this.engines.start(key));
      } catch (e) {
        this.log("engine.start_failed", { devices: deviceIds, key, attempt: 1, error: (e as Error).message });
        for (const s of targets) await this.checkFree(s);
        inst = await timed("startMs", () => this.engines.start(key));
      }

      this.adopt(inst, key, targets);

      // 5. Restore opt-in KV state if present.
      const restored = await timed("restoreMs", () => this.engines.restoreState(inst).catch(() => 0));
      const detail = restored ? `slot restored: ${restored} tokens` : undefined;
      for (const s of targets) s.record(this.log, prevKeys.get(s.id) ?? null, key, t0, true, detail, phases);
    } catch (e) {
      for (const s of targets) {
        if (s.state !== "blocked") s.state = "empty";
        if (!s.instance) s.currentKey = null;
        s.record(this.log, prevKeys.get(s.id) ?? null, key, t0, false, (e as Error).message, phases);
      }
      throw e instanceof DeviceError ? e : new DeviceError("start", (e as Error).message);
    } finally {
      for (const s of lockedSlots) s.transitioning = false;
    }
  }

  /** Clear a one-shot CLI reservation once the CLI process exits. */
  releaseCli(key: string, deviceIds: string[]) {
    for (const id of deviceIds) {
      const s = this.slots.get(id);
      if (s && s.currentKey === key && !s.instance) {
        s.currentKey = null;
        if (s.state !== "blocked") s.state = "empty";
      }
    }
  }

  private adopt(inst: Instance, key: string, targets: DeviceSlot[]) {
    for (const s of targets) {
      s.instance = inst;
      s.currentKey = key;
      s.state = "ready";
    }
    void inst.exited.then((reason) => {
      if (this.stoppingInsts.has(inst)) return;
      const owned = targets.filter((s) => s.instance === inst);
      if (!owned.length) return;
      this.log("engine.exited", { devices: owned.map((s) => s.id), key, reason });
      for (const s of owned) {
        s.instance = null;
        s.currentKey = null;
        if (s.state !== "blocked") s.state = "empty";
        s.record(this.log, key, null, Date.now(), false, `engine exited: ${reason}`);
      }
      this.onChange(owned.map((s) => s.id));
    });
  }

  /** Stop an instance currently resident on a device (used by drain, reload, and shutdown). */
  async stopDevice(deviceId: string, save = true): Promise<Record<string, number>> {
    const s = this.slots.get(deviceId);
    if (!s) return {};
    if (!s.instance) {
      s.currentKey = null;
      if (s.state !== "blocked") s.state = "empty";
      return {};
    }
    const inst = s.instance;
    const inflight = this.stoppingPromises.get(inst);
    if (inflight) return inflight;
    const owned = inst.devices.map((id) => this.slots.get(id)!).filter((x) => x.instance === inst);
    for (const o of owned) o.transitioning = true;
    const p = this.stopInstanceInternal(inst, save).finally(() => {
      for (const o of owned) o.transitioning = false;
      this.stoppingPromises.delete(inst);
    });
    this.stoppingPromises.set(inst, p);
    return p;
  }

  private async stopInstanceInternal(inst: Instance, save: boolean): Promise<Record<string, number>> {
    const owned = inst.devices.map((id) => this.slots.get(id)!).filter((x) => x.instance === inst);
    for (const s of owned) s.state = "stopping";
    this.stoppingInsts.add(inst);
    const phases: Record<string, number> = {};
    let t = Date.now();
    if (save) {
      const saved = await this.engines.saveState(inst).catch((e) => {
        this.log("slot.save_failed", { devices: inst.devices, key: inst.key, error: (e as Error).message });
        return { tokens: 0, skipped: false };
      });
      phases.saveMs = Date.now() - t;
      this.log(saved.skipped ? "slot.save_skipped" : "slot.saved", { devices: inst.devices, key: inst.key, tokens: saved.tokens, ms: phases.saveMs });
    }
    t = Date.now();
    await this.engines.stop(inst);
    phases.stopMs = Date.now() - t;
    for (const s of owned) {
      s.instance = null;
      s.currentKey = null;
      if (s.state !== "blocked") s.state = "empty";
    }
    t = Date.now();
    for (const s of owned) await this.verifyFreed(s, inst);
    phases.freedMs = Date.now() - t;
    return phases;
  }

  /** Watchdog: stop a hung engine without attempting a slot save. */
  async recycle(inst: Instance, reason: string): Promise<void> {
    const owned = inst.devices.map((id) => this.slots.get(id)!).filter((s) => s.instance === inst);
    if (!owned.length || owned.some((s) => s.transitioning)) return;
    for (const s of owned) s.transitioning = true;
    const t0 = Date.now();
    this.log("engine.hung", { devices: owned.map((s) => s.id), key: inst.key, reason });
    try {
      const phases = await this.stopInstanceInternal(inst, false);
      for (const s of owned) s.record(this.log, inst.key, null, t0, true, `stopped by watchdog: ${reason}`, phases);
    } catch (e) {
      for (const s of owned) s.record(this.log, inst.key, null, t0, false, `watchdog stop failed: ${(e as Error).message}`);
    } finally {
      for (const s of owned) s.transitioning = false;
    }
  }

  /** Watchdog for one model inside a llama-router: unload only that model; recycle router on failure. */
  async recycleModel(inst: Instance, modelId: string, reason: string): Promise<void> {
    const owned = inst.devices.map((id) => this.slots.get(id)!).filter((s) => s.instance === inst);
    if (!owned.length || owned.some((s) => s.transitioning)) return;
    this.log("engine.model_hung", { devices: owned.map((s) => s.id), model: modelId, reason });
    try {
      await this.engines.unloadModel(inst, modelId);
    } catch (e) {
      await this.recycle(inst, `${reason}; unloading ${modelId} failed: ${(e as Error).message}`);
    }
  }

  private async verifyFreed(slot: DeviceSlot, inst: Instance) {
    const deadline = Date.now() + slot.spec.freedMs;
    const schedule = this.cfg.policy.scheduler.pollBackoffMs;
    let attempt = 0;
    for (;;) {
      const m = await this.memory(slot, inst);
      if (m.ownPids.length === 0 && m.usedMiB <= slot.spec.reserveMiB) return;
      if (Date.now() > deadline) {
        const what = `memory not freed after stopping ${inst.proc.name}: ${m.note ?? `${m.usedMiB} MiB used`}, engine pids ${m.ownPids.join(",") || "none"}`;
        if (m.ownPids.length > 0) {
          this.block(slot, what);
          throw new DeviceError("blocked", slot.blockedReason!);
        }
        this.degrade(slot, what);
      }
      await sleep(backoffDelay(attempt++, schedule));
    }
  }

  private async checkFree(slot: DeviceSlot, waitMs = slot.spec.freeMs) {
    const deadline = Date.now() + waitMs;
    const schedule = this.cfg.policy.scheduler.pollBackoffMs;
    let attempt = 0;
    for (;;) {
      const m = await this.memory(slot, null);
      if (m.foreignPids.length === 0 && m.usedMiB <= slot.spec.reserveMiB) break;
      if (m.foreignPids.length > 0 || Date.now() > deadline) {
        slot.foreign = m.foreignPids;
        throw new DeviceError(
          "foreign",
          m.note
            ? `${slot.id}: ${m.note}`
            : `${slot.id} is in use by processes model-service did not start (pids ${m.foreignPids.join(",") || "unknown"}, ${m.usedMiB} MiB used)`,
        );
      }
      await sleep(backoffDelay(attempt++, schedule));
    }
    slot.foreign = null;
  }

  private async memory(slot: DeviceSlot, own: Instance | null) {
    try {
      return await this.engines.memory(slot.spec, own);
    } catch (e) {
      return this.degrade(slot, `memory probe failed: ${(e as Error).message}`);
    }
  }

  degrade(slot: DeviceSlot, reason: string): never {
    const failures = (slot.degraded?.failures ?? 0) + 1;
    if (failures >= DeviceSlot.MAX_DEGRADED) {
      slot.degraded = null;
      this.block(slot, `${reason} (${failures} consecutive failures)`);
      throw new DeviceError("blocked", slot.blockedReason!);
    }
    slot.degraded = { reason, failures };
    this.log("device.degraded", { device: slot.id, reason, failures });
    throw new DeviceError("degraded", reason);
  }

  block(slot: DeviceSlot, reason: string) {
    slot.state = "blocked";
    slot.blockedReason = reason;
    this.log("device.blocked", { device: slot.id, reason });
  }

  unblock(slot: DeviceSlot) {
    if (slot.state === "blocked") slot.state = slot.instance ? "ready" : "empty";
    slot.blockedReason = null;
    slot.degraded = null;
    slot.foreign = null;
    slot.drained = false;
  }

  async recheck(deviceId: string): Promise<boolean> {
    const slot = this.slots.get(deviceId);
    if (!slot || (!slot.foreign && !slot.degraded)) return true;
    if (slot.transitioning) return false;
    try {
      if (slot.instance) await this.engines.memory(slot.spec, slot.instance);
      else await this.checkFree(slot, 0);
      if (slot.degraded) this.log("device.recovered", { device: slot.id, after: slot.degraded.reason });
      slot.degraded = null;
      slot.foreign = null;
      return true;
    } catch (e) {
      if (slot.degraded && !(e instanceof DeviceError)) {
        try {
          this.degrade(slot, `memory probe failed: ${(e as Error).message}`);
        } catch {
          /* recorded */
        }
      }
      return false;
    }
  }
}
