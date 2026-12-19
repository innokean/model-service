import { routerModels } from "../config/loader.ts";
import type { DeviceClaim, DeviceSharing, DeviceSpec, ResolvedConfig } from "../config/types.ts";
import type { EngineManager, Instance } from "../engines/adapter.ts";
import { backoffDelay, sleep } from "../engines/proc.ts";
import type { Log } from "../log.ts";

/**
 * Multi-device lifecycle manager: owns the live state of every configured GPU and CPU device,
 * enforces strict 1-engine-per-device on "exclusive" devices and VRAM/RAM-budgeted co-residency
 * on opt-in "budget" devices, verifies memory release and absence of foreign GPU processes,
 * saves/restores opt-in KV state, and handles degraded/blocked recovery.
 */

export type DeviceState = "empty" | "starting" | "ready" | "stopping" | "blocked";

export class DeviceError extends Error {
  readonly kind: "foreign" | "blocked" | "start" | "degraded" | "busy";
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
  measuredDeltaMiB?: number;
}

export interface Resident {
  key: string;
  /** Live daemon instance, or null for a one-shot CLI reservation. */
  instance: Instance | null;
  sharing: DeviceSharing;
  /** Declared MiB for this resident (baseMemMiB for budgeted llama-router, full claim for budgeted standalone, 0 for exclusive without memMiB). */
  memMiB: number;
  /** llama-router only: loaded sub-models -> declared memMiB. */
  subModels: Map<string, number>;
}

export class DeviceSlot {
  readonly id: string;
  /** Replaced on online reload (home, fallback, thresholds, capacityMiB); kind, uuid, sharing never change. */
  spec: DeviceSpec;
  state: DeviceState = "empty";
  drained = false;
  foreign: number[] | null = null;
  blockedReason: string | null = null;
  degraded: { reason: string; failures: number } | null = null;
  static readonly MAX_DEGRADED = 10;

  readonly residents = new Map<string, Resident>();
  transitioning = false;
  readonly transitions: Transition[] = [];

  constructor(spec: DeviceSpec) {
    this.id = spec.id;
    this.spec = spec;
  }

  /** Primary resident key (sole resident on exclusive devices, or first resident on budgeted devices). */
  get currentKey(): string | null {
    const first = this.residents.values().next().value as Resident | undefined;
    return first?.key ?? null;
  }

  /** Primary resident instance (sole instance on exclusive devices, or first instance on budgeted devices). */
  get instance(): Instance | null {
    const first = this.residents.values().next().value as Resident | undefined;
    return first?.instance ?? null;
  }

  /** All live daemon instances currently resident on this device. */
  instances(): Instance[] {
    const out: Instance[] = [];
    for (const r of this.residents.values()) {
      if (r.instance) out.push(r.instance);
    }
    return out;
  }

  /** Declared MiB currently reserved on this device. */
  get usedBudgetMiB(): number {
    for (const r of this.residents.values()) {
      if (r.sharing === "exclusive") return this.spec.capacityMiB ?? r.memMiB;
    }
    let total = 0;
    for (const r of this.residents.values()) {
      total += r.memMiB;
      for (const m of r.subModels.values()) total += m;
    }
    return total;
  }

  get available(): boolean {
    return !this.drained && this.state !== "blocked" && !this.foreign && !this.degraded;
  }

  record(
    log: Log,
    from: string | null,
    to: string | null,
    t0: number,
    ok: boolean,
    detail?: string,
    phases?: Record<string, number>,
    measuredDeltaMiB?: number,
  ) {
    const t: Transition = {
      at: new Date().toISOString(),
      from,
      to,
      ms: Date.now() - t0,
      ok,
      ...(detail !== undefined ? { detail } : {}),
      ...(phases !== undefined ? { phases } : {}),
      ...(measuredDeltaMiB !== undefined ? { measuredDeltaMiB } : {}),
    };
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
  /** Crash-loop threshold: unexpected exit within this window of becoming ready counts as a start failure. */
  static readonly EARLY_EXIT_MS = 30_000;
  onChange: (devices: string[]) => void = () => {};
  onEarlyExit: (key: string, devices: string[]) => void = () => {};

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

  /** Initial static pinned sub-models loaded on startup for a llama-router key. */
  private initialSubModels(key: string): Map<string, number> {
    const out = new Map<string, number>();
    if (!key.startsWith("runtime:")) return out;
    const rtId = key.slice("runtime:".length);
    const rt = this.cfg.runtimes[rtId];
    if (!rt || rt.adapter !== "llama-router") return out;
    for (const m of routerModels(this.cfg, rtId)) {
      if (m.residency === "pinned") out.set(m.id, m.memMiB ?? 0);
    }
    return out;
  }

  /** Resolve configured DeviceClaims for `key` (falling back to exclusive claims on `deviceIds`). */
  private claimsFor(key: string, deviceIds: string[]): DeviceClaim[] {
    const colon = key.indexOf(":");
    const kind = colon > 0 ? key.slice(0, colon) : "";
    const id = colon > 0 ? key.slice(colon + 1) : "";
    if (kind === "runtime") {
      const rt = this.cfg.runtimes[id];
      if (rt) return rt.deviceClaims;
    } else if (kind === "llama" || kind === "http" || kind === "cli") {
      const e = this.cfg.enabled[id];
      if (e && "deviceClaims" in e) return e.deviceClaims;
    }
    return deviceIds.map((device) => ({ device, sharing: "exclusive" }));
  }

  /**
   * Atomically transition `deviceIds` to `key` (exclusive replacement on exclusive claims,
   * co-resident additive start on budgeted claims, or reservation for one-shot `cli:*`).
   */
  async switchTo(key: string, deviceIds: string[], explicitClaims?: DeviceClaim[]): Promise<void> {
    const claims = explicitClaims ?? this.claimsFor(key, deviceIds);
    const claimByDev = new Map(claims.map((c) => [c.device, c]));
    const targets = deviceIds.map((id) => {
      const s = this.slots.get(id);
      if (!s) throw new DeviceError("start", `unknown device "${id}"`);
      if (s.transitioning) throw new DeviceError("busy", `${id}: switch already in progress`);
      if (s.state === "blocked") throw new DeviceError("blocked", s.blockedReason ?? "blocked");
      if (s.degraded) throw new DeviceError("degraded", s.degraded.reason);
      return s;
    });

    if (
      targets.every((s) => {
        const r = s.residents.get(key);
        return r !== undefined && (key.startsWith("cli:") || r.instance !== null);
      })
    ) {
      return;
    }

    // Collect every distinct conflicting resident overlapping any target device (and all devices it spans).
    // Exclusive claims conflict with all residents on that device; budgeted claims conflict only with
    // an existing exclusive resident on that device.
    const conflicting = new Set<Instance>();
    const conflictingCliKeys = new Map<DeviceSlot, string[]>();
    const lockedIds = new Set<string>(deviceIds);
    for (const s of targets) {
      const claim = claimByDev.get(s.id) ?? { device: s.id, sharing: "exclusive" as const };
      const isExclusiveClaim = claim.sharing === "exclusive" || s.spec.sharing === "exclusive";
      for (const r of s.residents.values()) {
        if (r.key === key) continue;
        if (!isExclusiveClaim && r.sharing === "budget") continue;
        if (r.instance) {
          conflicting.add(r.instance);
          for (const d of r.instance.devices) lockedIds.add(d);
        } else {
          const list = conflictingCliKeys.get(s) ?? [];
          list.push(r.key);
          conflictingCliKeys.set(s, list);
        }
      }
    }

    const lockedSlots = [...lockedIds].map((id) => this.slots.get(id)!);
    for (const s of lockedSlots) {
      if (s.transitioning) throw new DeviceError("busy", `${s.id}: switch already in progress`);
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

    const initSubs = this.initialSubModels(key);
    const initSubsMiB = [...initSubs.values()].reduce((n, m) => n + m, 0);
    const needOn = (s: DeviceSlot): { exclusive: boolean; needMiB: number } => {
      const claim = claimByDev.get(s.id) ?? { device: s.id, sharing: "exclusive" as const };
      if (claim.sharing === "budget" && s.spec.sharing === "budget") {
        return { exclusive: false, needMiB: claim.memMiB + initSubsMiB };
      }
      return { exclusive: true, needMiB: claim.memMiB ?? 0 };
    };

    try {
      // 1. Stop every conflicting engine (saving opt-in KV state first) and verify freed.
      for (const inst of conflicting) {
        const stopPhases = await this.stopInstanceInternal(inst, true);
        for (const [k, v] of Object.entries(stopPhases)) phases[k] = (phases[k] ?? 0) + v;
      }
      for (const [s, keys] of conflictingCliKeys) {
        for (const k of keys) s.residents.delete(k);
        if (s.residents.size === 0 && s.state !== "blocked") s.state = "empty";
      }

      // 2. Verify every target device is free (exclusive) or has live room + no foreign PIDs (budget).
      const beforeUsed = new Map<string, number>();
      await timed("checkMs", async () => {
        for (const s of targets) {
          const req = needOn(s);
          const m = req.exclusive ? await this.checkFree(s) : await this.checkRoom(s, req.needMiB);
          beforeUsed.set(s.id, m.usedMiB);
        }
      });

      // 3. One-shot CLI reservation: devices are verified and ready to host the CLI run.
      if (targets.some((s) => s.drained || s.state === "blocked")) {
        throw new DeviceError("blocked", "device was drained or blocked during transition");
      }
      if (key.startsWith("cli:")) {
        for (const s of targets) {
          const claim = claimByDev.get(s.id) ?? { device: s.id, sharing: "exclusive" as const };
          s.residents.set(key, {
            key,
            instance: null,
            sharing: claim.sharing,
            memMiB: claim.memMiB ?? 0,
            subModels: new Map(),
          });
          s.state = "ready";
          s.record(this.log, prevKeys.get(s.id) ?? null, key, t0, true, "reserved for CLI task", phases);
        }
        return;
      }

      // 4. Start daemon engine (retry once on start error after re-checking devices).
      for (const s of targets) {
        if (s.residents.size === 0) s.state = "starting";
      }
      let inst: Instance;
      try {
        inst = await timed("startMs", () => this.engines.start(key));
      } catch (e) {
        if (targets.some((s) => s.drained || s.state === "blocked")) {
          throw new DeviceError("blocked", "device was drained or blocked during startup");
        }
        this.log("engine.start_failed", { devices: deviceIds, key, attempt: 1, error: (e as Error).message });
        for (const s of targets) {
          const req = needOn(s);
          if (req.exclusive) await this.checkFree(s);
          else await this.checkRoom(s, req.needMiB);
        }
        inst = await timed("startMs", () => this.engines.start(key));
      }

      // Abort adoption if any target device was drained or blocked while start() was in flight.
      if (targets.some((s) => s.drained || s.state === "blocked")) {
        this.stoppingInsts.add(inst);
        await this.engines.stop(inst).catch(() => {});
        for (const s of targets) await this.verifyFreed(s, inst).catch(() => {});
        throw new DeviceError("blocked", "device was drained or blocked during startup");
      }

      this.adopt(inst, key, targets, claimByDev, initSubs);

      // 5. Restore opt-in KV state if present.
      const restored = await timed("restoreMs", () => this.engines.restoreState(inst).catch(() => 0));
      const detail = restored ? `slot restored: ${restored} tokens` : undefined;
      for (const s of targets) {
        let measuredDeltaMiB: number | undefined;
        if (s.spec.sharing === "budget") {
          const after = await this.engines.memory(s.spec, s.instances()).catch(() => null);
          const before = beforeUsed.get(s.id);
          if (after && before !== undefined) measuredDeltaMiB = Math.max(0, after.usedMiB - before);
        }
        if (s.residents.get(key)?.instance === inst) {
          s.record(this.log, prevKeys.get(s.id) ?? null, key, t0, true, detail, phases, measuredDeltaMiB);
        }
      }

      // Re-check ownership after restore/measurement: a drain during restore must stop the new
      // instance, and an early crash during restore must fail the switch so failedKeys stays set.
      if (targets.some((s) => s.drained || s.state === "blocked")) {
        await this.stopInstanceInternal(inst, false).catch(() => {});
        throw new DeviceError("blocked", "device was drained or blocked during startup");
      }
      if (!targets.every((s) => s.residents.get(key)?.instance === inst)) {
        throw new DeviceError("start", `${key} exited during startup/restore`);
      }
    } catch (e) {
      for (const s of targets) {
        if (s.state !== "blocked") s.state = s.residents.size > 0 ? "ready" : "empty";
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
      const r = s?.residents.get(key);
      if (s && r && !r.instance) {
        s.residents.delete(key);
        if (s.residents.size === 0 && s.state !== "blocked") s.state = "empty";
      }
    }
  }

  private adopt(
    inst: Instance,
    key: string,
    targets: DeviceSlot[],
    claimByDev: Map<string, DeviceClaim>,
    initSubs: Map<string, number>,
  ) {
    const adoptedAt = Date.now();
    for (const s of targets) {
      const claim = claimByDev.get(s.id) ?? { device: s.id, sharing: "exclusive" as const };
      s.residents.set(key, {
        key,
        instance: inst,
        sharing: claim.sharing,
        memMiB: claim.memMiB ?? 0,
        subModels: new Map(initSubs),
      });
      s.state = "ready";
    }
    void inst.exited.then((reason) => {
      if (this.stoppingInsts.has(inst)) return;
      const owned = targets.filter((s) => s.residents.get(key)?.instance === inst);
      if (!owned.length) return;
      const uptimeMs = Date.now() - adoptedAt;
      this.log("engine.exited", { devices: owned.map((s) => s.id), key, reason, uptimeMs });
      for (const s of owned) {
        s.residents.delete(key);
        if (s.state !== "blocked") s.state = s.residents.size > 0 ? "ready" : "empty";
        s.record(this.log, key, null, Date.now(), false, `engine exited: ${reason}`);
      }
      const devIds = owned.map((s) => s.id);
      if (uptimeMs < DevicePool.EARLY_EXIT_MS) {
        this.onEarlyExit(key, devIds);
      }
      this.onChange(devIds);
    });
  }

  /** Stop one specific resident engine across all devices it spans, leaving co-residents running. */
  async stopKey(key: string, save = true): Promise<Record<string, number>> {
    let targetInst: Instance | null = null;
    for (const s of this.slots.values()) {
      const r = s.residents.get(key);
      if (!r) continue;
      if (r.instance) {
        targetInst = r.instance;
        break;
      }
      s.residents.delete(key);
      if (s.residents.size === 0 && s.state !== "blocked") s.state = "empty";
    }
    if (!targetInst) return {};
    return this.stopInstance(targetInst, save);
  }

  /** Stop every resident instance on a device (used by drain and shutdown). */
  async stopDevice(deviceId: string, save = true): Promise<Record<string, number>> {
    const s = this.slots.get(deviceId);
    if (!s) return {};
    const phases: Record<string, number> = {};
    for (const r of [...s.residents.values()]) {
      if (!r.instance) {
        s.residents.delete(r.key);
        continue;
      }
      const p = await this.stopInstance(r.instance, save);
      for (const [k, v] of Object.entries(p)) phases[k] = (phases[k] ?? 0) + v;
    }
    if (s.residents.size === 0 && s.state !== "blocked") s.state = "empty";
    return phases;
  }

  private async stopInstance(inst: Instance, save: boolean): Promise<Record<string, number>> {
    const inflight = this.stoppingPromises.get(inst);
    if (inflight) return inflight;
    const owned = inst.devices
      .map((id) => this.slots.get(id)!)
      .filter((x) => x.residents.get(inst.key)?.instance === inst);
    if (!owned.length) return {};
    for (const o of owned) o.transitioning = true;
    const p = this.stopInstanceInternal(inst, save).finally(() => {
      for (const o of owned) o.transitioning = false;
      this.stoppingPromises.delete(inst);
    });
    this.stoppingPromises.set(inst, p);
    return p;
  }

  private async stopInstanceInternal(inst: Instance, save: boolean): Promise<Record<string, number>> {
    const owned = inst.devices
      .map((id) => this.slots.get(id)!)
      .filter((s) => s.residents.get(inst.key)?.instance === inst);
    for (const s of owned) {
      if (s.residents.size <= 1) s.state = "stopping";
    }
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
      s.residents.delete(inst.key);
      if (s.state !== "blocked") s.state = s.residents.size > 0 ? "ready" : "empty";
    }
    t = Date.now();
    for (const s of owned) await this.verifyFreed(s, inst);
    phases.freedMs = Date.now() - t;
    return phases;
  }

  /** Load a sub-model inside a resident llama-router after verifying live free memory on budgeted devices. */
  async loadSubModel(runtimeKey: string, modelId: string, memMiB: number): Promise<void> {
    const owned = [...this.slots.values()].filter((s) => s.residents.get(runtimeKey)?.instance);
    if (!owned.length) throw new DeviceError("start", `${runtimeKey} is not resident`);
    for (const s of owned) {
      if (s.transitioning) throw new DeviceError("busy", `${s.id}: transition already in progress`);
      if (s.state === "blocked") throw new DeviceError("blocked", s.blockedReason ?? "blocked");
      if (s.degraded) throw new DeviceError("degraded", s.degraded.reason);
    }
    const inst = owned[0]!.residents.get(runtimeKey)!.instance!;
    if (owned.every((s) => s.residents.get(runtimeKey)?.subModels.has(modelId))) return;

    for (const s of owned) s.transitioning = true;
    const t0 = Date.now();
    try {
      const beforeUsed = new Map<string, number>();
      for (const s of owned) {
        if (s.spec.sharing === "budget") {
          const m = await this.checkRoom(s, memMiB);
          beforeUsed.set(s.id, m.usedMiB);
        }
      }
      if (!this.engines.loadModel) {
        throw new DeviceError("start", `engine manager does not support loadModel for ${runtimeKey}`);
      }
      await this.engines.loadModel(inst, modelId);
      for (const s of owned) {
        s.residents.get(runtimeKey)?.subModels.set(modelId, memMiB);
        let measuredDeltaMiB: number | undefined;
        if (s.spec.sharing === "budget") {
          const after = await this.engines.memory(s.spec, s.instances()).catch(() => null);
          const before = beforeUsed.get(s.id);
          if (after && before !== undefined) measuredDeltaMiB = Math.max(0, after.usedMiB - before);
        }
        this.log("router.model_loaded", {
          device: s.id,
          key: runtimeKey,
          model: modelId,
          declaredMiB: memMiB,
          ...(measuredDeltaMiB !== undefined ? { measuredDeltaMiB } : {}),
          ms: Date.now() - t0,
        });
      }
    } catch (e) {
      throw e instanceof DeviceError ? e : new DeviceError("start", (e as Error).message);
    } finally {
      for (const s of owned) s.transitioning = false;
    }
  }

  /** Unload a sub-model inside a resident llama-router and release its budget reservation. */
  async unloadSubModel(runtimeKey: string, modelId: string): Promise<void> {
    const owned = [...this.slots.values()].filter((s) => s.residents.get(runtimeKey)?.instance);
    if (!owned.length) return;
    for (const s of owned) {
      if (s.transitioning) throw new DeviceError("busy", `${s.id}: transition already in progress`);
    }
    const inst = owned[0]!.residents.get(runtimeKey)!.instance!;
    for (const s of owned) s.transitioning = true;
    const t0 = Date.now();
    try {
      await this.engines.unloadModel(inst, modelId);
      for (const s of owned) {
        s.residents.get(runtimeKey)?.subModels.delete(modelId);
        this.log("router.model_unloaded", { device: s.id, key: runtimeKey, model: modelId, ms: Date.now() - t0 });
      }
    } finally {
      for (const s of owned) s.transitioning = false;
    }
  }

  /** Watchdog: stop a hung engine without attempting a slot save. */
  async recycle(inst: Instance, reason: string): Promise<void> {
    const owned = inst.devices
      .map((id) => this.slots.get(id)!)
      .filter((s) => s.residents.get(inst.key)?.instance === inst);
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
    const owned = inst.devices
      .map((id) => this.slots.get(id)!)
      .filter((s) => s.residents.get(inst.key)?.instance === inst);
    if (!owned.length || owned.some((s) => s.transitioning)) return;
    this.log("engine.model_hung", { devices: owned.map((s) => s.id), model: modelId, reason });
    let unloadErr: unknown;
    for (const s of owned) s.transitioning = true;
    try {
      await this.engines.unloadModel(inst, modelId);
      for (const s of owned) s.residents.get(inst.key)?.subModels.delete(modelId);
    } catch (e) {
      unloadErr = e;
    } finally {
      for (const s of owned) s.transitioning = false;
    }
    if (unloadErr) {
      await this.recycle(inst, `${reason}; unloading ${modelId} failed: ${(unloadErr as Error).message}`);
    }
  }

  private async verifyFreed(slot: DeviceSlot, inst: Instance) {
    const deadline = Date.now() + slot.spec.freedMs;
    const schedule = this.cfg.policy.scheduler.pollBackoffMs;
    let attempt = 0;
    for (;;) {
      const m = await this.probeMemoryUntil(slot, [inst], deadline);
      if (!m) {
        await sleep(backoffDelay(attempt++, schedule));
        continue;
      }
      const stoppedPids = m.pidsByKey ? (m.pidsByKey[inst.key] ?? []) : m.ownPids;
      const allEmpty = slot.residents.size === 0;
      if (stoppedPids.length === 0 && (!allEmpty || m.usedMiB <= slot.spec.reserveMiB)) return;
      if (Date.now() >= deadline) {
        const what = `memory not freed after stopping ${inst.proc.name}: ${m.note ?? `${m.usedMiB} MiB used`}, engine pids ${stoppedPids.join(",") || "none"}`;
        if (stoppedPids.length > 0) {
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
      const m = await this.probeMemoryUntil(slot, null, deadline);
      if (!m) {
        await sleep(backoffDelay(attempt++, schedule));
        continue;
      }
      if (m.foreignPids.length === 0 && m.usedMiB <= slot.spec.reserveMiB) {
        slot.foreign = null;
        return m;
      }
      if (m.foreignPids.length > 0 || Date.now() >= deadline) {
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
  }

  private async checkRoom(slot: DeviceSlot, needMiB: number, waitMs = slot.spec.freeMs) {
    const deadline = Date.now() + waitMs;
    const schedule = this.cfg.policy.scheduler.pollBackoffMs;
    let attempt = 0;
    for (;;) {
      const own = slot.instances();
      const m = await this.probeMemoryUntil(slot, own, deadline);
      if (!m) {
        await sleep(backoffDelay(attempt++, schedule));
        continue;
      }
      if (m.foreignPids.length > 0) {
        slot.foreign = m.foreignPids;
        throw new DeviceError(
          "foreign",
          m.note
            ? `${slot.id}: ${m.note}`
            : `${slot.id} is in use by processes model-service did not start (pids ${m.foreignPids.join(",") || "unknown"}, ${m.usedMiB} MiB used)`,
        );
      }
      const fits =
        m.freeMiB !== undefined
          ? m.freeMiB >= needMiB + slot.spec.reserveMiB
          : slot.residents.size > 0 || m.usedMiB <= slot.spec.reserveMiB;
      if (fits) {
        slot.foreign = null;
        return m;
      }
      if (Date.now() >= deadline) {
        throw new DeviceError(
          "start",
          m.freeMiB !== undefined
            ? `${slot.id}: only ${m.freeMiB} MiB free, need ${needMiB} MiB (+ ${slot.spec.reserveMiB} MiB reserve)`
            : `${slot.id}: memory not free (${m.usedMiB} MiB used)`,
        );
      }
      await sleep(backoffDelay(attempt++, schedule));
    }
  }

  private async probeMemoryUntil(slot: DeviceSlot, own: Instance | Instance[] | null, deadline: number) {
    try {
      return await this.engines.memory(slot.spec, own);
    } catch (e) {
      if (Date.now() >= deadline) {
        this.degrade(slot, `memory probe failed: ${(e as Error).message}`);
      }
      return null;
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
    if (slot.state === "blocked") slot.state = slot.residents.size > 0 ? "ready" : "empty";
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
      const own = slot.instances();
      if (own.length) {
        const m = await this.engines.memory(slot.spec, own);
        if (m.foreignPids.length > 0) {
          slot.foreign = m.foreignPids;
          return false;
        }
      } else {
        await this.checkFree(slot, 0);
      }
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
