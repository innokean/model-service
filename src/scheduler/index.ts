import { randomUUID } from "node:crypto";
import { isBudgetedRuntime, launchFingerprint, routerLane, routerLanes, routerModels } from "../config/loader.ts";
import type { Cls, DeviceClaim, EnabledLlamaRouterModel, ResolvedConfig } from "../config/types.ts";
import type { EngineManager, Instance } from "../engines/adapter.ts";
import { sleep } from "../engines/proc.ts";
import type { Log } from "../log.ts";
import { DeviceError, DevicePool, type DeviceSlot } from "./devices.ts";
import { ExclusivityGuard, RejectedError } from "./exclusivity.ts";
import { PinManager, type PinRecord, type PinReleaseMode, type PinView } from "./pins.ts";
import {
  decideCluster,
  type Action,
  type ClusterView,
  type DeviceView,
  type ResidentView,
  type SubModelView,
  type TaskView,
} from "./rule.ts";

export { RejectedError } from "./exclusivity.ts";
export type { PinReleaseMode, PinView } from "./pins.ts";

/** Backoff between rechecks of a degraded device: 1, 2, 5, 10, then 30 s. */
export function recheckDelay(failures: number): number {
  return [1000, 2000, 5000, 10_000][failures - 1] ?? 30_000;
}

export interface TaskSpec {
  /** Engine key: "llama:<id>", "runtime:<id>", "http:<id>", or "cli:<id>". */
  key: string;
  /** Optional sub-group for batching within one resident engine (e.g. sd recipe id). */
  groupKey?: string;
  /** llama-router sub-model id (used for budgeted sub-model load/unload tracking). */
  modelId?: string;
  cls: Cls;
  /** Lane/slot on the engine; default "0". */
  lane?: string;
  /** Internal task dependency IDs (preserved for future DAG extensions). */
  deps?: string[];
  jobId?: string;
  /** Chat session waiting on this task (for eager return). */
  sessionId?: string;
  /** Client identifier (for single-client exclusivity). */
  client?: string;
  label?: string;
}

export interface Lease {
  readonly taskId: string;
  /** Present for long-lived HTTP engines; null for one-shot CLI leases. */
  readonly instance: Instance | null;
  readonly devices: string[];
  readonly lane: string;
  release(o?: { failed?: boolean; chat?: { toolCalls: boolean }; hung?: string; model?: string }): void;
}

export interface TaskHandle {
  readonly id: string;
  readonly granted: Promise<Lease>;
  cancel(reason?: string): void;
}

type TaskState = "blocked" | "ready" | "running" | "done" | "failed" | "cancelled";

interface Task {
  id: string;
  spec: TaskSpec;
  devices: string[];
  claims: DeviceClaim[];
  lane: string;
  state: TaskState;
  enqueuedAt: number;
  startedAt?: number;
  readyOrdinal: number;
  deps: Set<string>;
  dependents: Set<string>;
  endExclusivity: () => void;
  resolve: (l: Lease) => void;
  reject: (e: Error) => void;
}

interface DeviceRuntime {
  slot: DeviceSlot;
  started: number;
  switchOrdinal: number;
  groupSwitchOrdinal: number;
  currentGroup: string | null;
  /** Active leases keyed by `${engineKey}\0${lane}` -> task id (supports co-resident engines on budgeted devices). */
  running: Map<string, string>;
  /** Last time each resident key became idle on this device. */
  residentIdleSince: Map<string, number>;
  /** Active leases per router sub-model (`${engineKey}\0${modelId}` -> count). */
  subModelRunning: Map<string, number>;
  /** Last time each router sub-model became idle (`${engineKey}\0${modelId}` -> timestamp). */
  subModelIdleSince: Map<string, number>;
  /** Online reload is stopping a stale engine on this device: queued work waits instead of being rejected. */
  reloading: boolean;
  lastChat: { key: string; endedAt: number; toolCalls: boolean } | null;
  eager: { key: string; devices: string[]; cls: Cls } | null;
  prewarm: { key: string; devices: string[]; claims: DeviceClaim[]; cls: Cls; setAt: number } | null;
  idleSince: number;
  holdSince: number | null;
  failedKeys: Set<string>;
  lastDecision: string;
}

export class Scheduler {
  private cfg: ResolvedConfig;
  private readonly pool: DevicePool;
  private readonly exclusivity: ExclusivityGuard;
  private readonly pins: PinManager;
  private readonly log: Log;
  private readonly unavailable: Map<string, string>;
  private readonly now: () => number;
  private readonly tasks = new Map<string, Task>();
  private readonly devs = new Map<string, DeviceRuntime>();
  private readonly sessionKeys = new Map<string, { key: string; devices: string[] }>();
  private readonly timers = new Map<string, NodeJS.Timeout>();
  /** Targets marked for immediate unload after a pin released with onRelease:"immediate". */
  private readonly immediateUnloads = new Set<string>();
  /** True while `applyConfig` is running (serializes overlapping reloads). */
  private reloading = false;
  /** Old engine keys whose launch fingerprint changes or disappears during an in-flight reload. */
  private readonly reloadingKeys = new Set<string>();
  private closed = false;

  constructor(
    cfg: ResolvedConfig,
    engines: EngineManager,
    log: Log,
    unavailable: Map<string, string> = new Map(),
    now: () => number = Date.now,
  ) {
    this.cfg = cfg;
    this.pool = new DevicePool(cfg, engines, log);
    this.exclusivity = new ExclusivityGuard(cfg.policy.exclusivity, now);
    this.pins = new PinManager(
      cfg.policy.pins,
      (pin, mode, reason) => this.handlePinReleased(pin, mode, reason),
      now,
    );
    this.log = log;
    this.unavailable = unavailable;
    this.now = now;
    for (const slot of this.pool.slots.values()) {
      this.devs.set(slot.id, {
        slot,
        started: 0,
        switchOrdinal: 0,
        groupSwitchOrdinal: 0,
        currentGroup: null,
        running: new Map(),
        residentIdleSince: new Map(),
        subModelRunning: new Map(),
        subModelIdleSince: new Map(),
        reloading: false,
        lastChat: null,
        eager: null,
        prewarm: null,
        idleSince: now(),
        holdSince: null,
        failedKeys: new Set(),
        lastDecision: "",
      });
    }
    this.pool.onChange = () => this.pump();
    this.pool.onEarlyExit = (key, devices) => {
      for (const id of devices) this.devs.get(id)?.failedKeys.add(key);
    };
  }

  private handlePinReleased(pin: PinRecord, mode: PinReleaseMode, reason: string) {
    this.log("pin.released", {
      id: pin.id,
      client: pin.client,
      entryId: pin.entryId,
      key: pin.key,
      ...(pin.modelId ? { modelId: pin.modelId } : {}),
      mode,
      reason,
    });
    // Reference-counted: if another dynamic pin or static config pin still holds it, do nothing.
    if (pin.modelId) {
      if (this.isStaticPinnedSubModel(pin.key, pin.modelId) || this.pins.isSubModelPinned(pin.key, pin.modelId)) {
        return;
      }
      const subKey = `${pin.key}\0${pin.modelId}`;
      const t = this.now();
      for (const devId of pin.devices) {
        this.devs.get(devId)?.subModelIdleSince.set(subKey, t);
      }
      if (mode === "immediate") this.immediateUnloads.add(subKey);
    } else {
      if (this.pins.isEnginePinned(pin.key)) return;
      const t = this.now();
      for (const devId of pin.devices) {
        this.devs.get(devId)?.residentIdleSince.set(pin.key, t);
      }
      if (mode === "immediate") this.immediateUnloads.add(pin.key);
    }
    this.pump();
  }

  private isStaticPinnedSubModel(runtimeKey: string, modelId: string): boolean {
    if (!runtimeKey.startsWith("runtime:")) return false;
    const e = this.cfg.enabled[modelId];
    return e?.adapter === "llama-router-model" && e.runtime === runtimeKey.slice("runtime:".length) && e.residency === "pinned";
  }

  /** Devices guarded by ExclusivityGuard: under per-device mode, budgeted devices are shared across clients. */
  private exclusivityDevices(devices: string[]): string[] {
    if (this.cfg.policy.exclusivity.mode !== "per-device") return devices;
    return devices.filter((id) => this.cfg.devices[id]?.sharing !== "budget");
  }

  /** Resolve engine key to its claimed devices, claims, and valid lanes. */
  resolveKey(key: string): { devices: string[]; claims: DeviceClaim[]; lanes: string[] } {
    const colon = key.indexOf(":");
    if (colon <= 0) throw new RejectedError(400, `invalid engine key "${key}"`);
    const kind = key.slice(0, colon);
    const id = key.slice(colon + 1);
    if (kind === "runtime") {
      const rt = this.cfg.runtimes[id];
      if (!rt) throw new RejectedError(400, `unknown runtime "${id}"`);
      return {
        devices: rt.devices,
        claims: rt.deviceClaims,
        lanes: rt.adapter === "llama-router" ? routerLanes(this.cfg, rt.id) : ["0"],
      };
    }
    if (kind === "llama" || kind === "http" || kind === "cli") {
      const e = this.cfg.enabled[id];
      if (!e || e.adapter !== kind) throw new RejectedError(400, `"${id}" is not an enabled ${kind} entry`);
      return {
        devices: e.devices,
        claims: e.deviceClaims,
        lanes: e.adapter === "llama" ? Array.from({ length: e.slots.count }, (_, i) => String(i)) : ["0"],
      };
    }
    throw new RejectedError(400, `unsupported engine key "${key}"`);
  }

  /** Resolve a published model name or enabled entry id into a pinnable target. */
  private resolvePinTarget(model: string): {
    entryId: string;
    key: string;
    modelId?: string;
    devices: string[];
    lane: string;
    memMiB: number;
  } {
    const oa = this.cfg.endpoints.openai;
    const entryId =
      oa.chat[model] ??
      oa.embeddings[model] ??
      oa.stt[model] ??
      oa.tts[model] ??
      (this.cfg.enabled[model] ? model : undefined);
    if (!entryId) throw new RejectedError(404, `unknown model "${model}"`);
    const entry = this.cfg.enabled[entryId]!;
    if (entry.adapter === "cli" || entry.adapter === "sd-recipe") {
      throw new RejectedError(400, `"${model}" (${entry.adapter}) cannot be pinned`);
    }
    const why =
      this.unavailable.get(entry.id) ??
      (entry.adapter === "llama-router-model" ? this.unavailable.get(`runtime:${entry.runtime}`) : undefined);
    if (why) throw new RejectedError(503, `model "${model}" is unavailable: ${why}`);

    if (entry.adapter === "llama-router-model") {
      const rt = this.cfg.runtimes[entry.runtime]!;
      if (entry.residency === "swap" && !isBudgetedRuntime(this.cfg, entry.runtime)) {
        throw new RejectedError(400, `"${model}" is a swap model on exclusive runtime "${entry.runtime}" and cannot be dynamically pinned`);
      }
      return {
        entryId: entry.id,
        key: `runtime:${entry.runtime}`,
        modelId: entry.id,
        devices: rt.devices,
        lane: routerLane(entry, this.cfg),
        memMiB: entry.memMiB ?? 0,
      };
    }
    const key = `${entry.adapter}:${entry.id}`;
    const memMiB = entry.deviceClaims.reduce(
      (n, c) => n + (c.memMiB ?? this.cfg.devices[c.device]?.capacityMiB ?? 0),
      0,
    );
    return {
      entryId: entry.id,
      key,
      devices: entry.devices,
      lane: "0",
      memMiB,
    };
  }

  /** Map a device's home/fallback name (runtime id or enabled entry id) to its engine key. */
  private targetKey(name: string | undefined): { key: string; devices: string[] } | null {
    if (!name) return null;
    if (this.cfg.runtimes[name]) {
      const key = `runtime:${name}`;
      if (this.unavailable.has(`runtime:${name}`)) return null;
      return { key, devices: this.cfg.runtimes[name]!.devices };
    }
    const e = this.cfg.enabled[name];
    if (e && "devices" in e && e.adapter !== "cli") {
      if (this.unavailable.has(e.id)) return null;
      return { key: `${e.adapter}:${e.id}`, devices: e.devices };
    }
    return null;
  }

  start() {
    this.pump();
  }

  private describeHeld(devices: string[] = []): string {
    const active: string[] = [];
    for (const d of this.devs.values()) {
      if (devices.length && !devices.includes(d.slot.id)) continue;
      if (d.slot.residents.size) {
        active.push(`${d.slot.id}: ${[...d.slot.residents.keys()].join("+")}`);
      }
    }
    return active.join(", ");
  }

  /** Fail fast on exclusivity before doing work for `client`; `key` scopes the check to that engine's devices. */
  checkClient(client: string, key?: string) {
    const devices = key ? this.exclusivityDevices(this.resolveKey(key).devices) : undefined;
    this.exclusivity.checkAndTouch(client, devices, (held) => this.describeHeld(held));
    this.pins.touchClient(client);
  }

  releaseClient(client?: string, force = false) {
    const res = this.exclusivity.release(client, force);
    const releasedPins = this.pins.releaseClient(client, { force });
    if (releasedPins === 0) return res;
    if (!res.released) {
      return { released: true, previous: client ?? res.previous, releasedPins };
    }
    return { ...res, releasedPins };
  }

  /** Pin an enabled model (loading it if needed) and keep it resident until unpinned or TTL/stream expiry. */
  async createPin(opts: {
    model: string;
    client: string;
    ttlMs?: number;
    onRelease?: PinReleaseMode;
  }): Promise<PinView> {
    if (this.closed) throw new RejectedError(503, "model-service is shutting down", 10_000);
    const target = this.resolvePinTarget(opts.model);
    const ttlMs = this.pins.validateTtl(opts.ttlMs);
    const onRelease = this.pins.validateReleaseMode(opts.onRelease);
    this.checkClient(opts.client, target.key);

    // Clear any pending immediate unload for this target.
    if (target.modelId) this.immediateUnloads.delete(`${target.key}\0${target.modelId}`);
    else this.immediateUnloads.delete(target.key);

    // Fast path: client already holds a pin on this entry and it is currently resident/loaded.
    const existing = this.pins.findByClientAndEntry(opts.client, target.entryId);
    const alreadyResident = target.devices.every((devId) => {
      const r = this.devs.get(devId)?.slot.residents.get(target.key);
      if (!r || !r.instance) return false;
      return !target.modelId || r.subModels.has(target.modelId);
    });
    if (existing && alreadyResident && !this.reloadingKeys.has(target.key)) {
      const { pin } = this.pins.addOrUpdate({ ...target, client: opts.client, ttlMs, onRelease });
      return this.pins.view(pin);
    }

    // Activate through the normal scheduler pipeline so admission, eviction, live VRAM verification,
    // and 503 insufficient_vram checks go through one source of truth.
    const handle = this.enqueue({
      key: target.key,
      modelId: target.modelId,
      cls: "interactive",
      lane: target.lane,
      client: opts.client,
      label: `pin ${target.entryId}`,
    });
    const lease = await handle.granted;
    // Register the pin BEFORE releasing the activation lease so nothing can evict it in the gap.
    let view: PinView;
    try {
      const { pin } = this.pins.addOrUpdate({ ...target, client: opts.client, ttlMs, onRelease });
      this.log("pin.created", {
        id: pin.id,
        client: pin.client,
        entryId: pin.entryId,
        key: pin.key,
        ...(pin.modelId ? { modelId: pin.modelId } : {}),
        memMiB: pin.memMiB,
        ttlMs: pin.ttlMs,
        onRelease: pin.onRelease,
      });
      view = this.pins.view(pin);
    } finally {
      lease.release();
    }
    return view;
  }

  renewPin(id: string, client: string, ttlMs?: number): PinView {
    const exempt = this.cfg.policy.exclusivity.exemptClients.includes(client);
    return this.pins.renew(id, client, { exempt, ttlMs });
  }

  releasePin(id: string, client: string, mode?: PinReleaseMode): { released: boolean; id: string } {
    const exempt = this.cfg.policy.exclusivity.exemptClients.includes(client);
    const pin = this.pins.release(id, { client, exempt, mode, reason: "explicit" });
    if (!pin) throw new RejectedError(404, `pin "${id}" not found`);
    return { released: true, id: pin.id };
  }

  attachPinHold(id: string, client: string, onCloseRemote: () => void) {
    const exempt = this.cfg.policy.exclusivity.exemptClients.includes(client);
    return this.pins.attachHold(id, client, onCloseRemote, exempt);
  }

  listPins(): PinView[] {
    return this.pins.list();
  }

  noteSession(sessionId: string, key: string) {
    const { devices } = this.resolveKey(key);
    this.sessionKeys.set(sessionId, { key, devices });
    if (this.sessionKeys.size > 1000) this.sessionKeys.delete(this.sessionKeys.keys().next().value!);
  }

  /** Hint that `key` is about to be needed (e.g. sd-main while PE runs on another device). */
  prewarm(key: string, cls: Cls = "interactive", client?: string): boolean {
    if (!this.cfg.policy.scheduler.overlapRemotePrewarm) return false;
    if (client) this.checkClient(client, key);
    const { devices, claims } = this.resolveKey(key);
    const now = this.now();
    for (const id of devices) {
      const d = this.devs.get(id);
      if (!d || !d.slot.available) return false;
    }
    for (const id of devices) {
      this.devs.get(id)!.prewarm = { key, devices, claims, cls, setAt: now };
    }
    this.pump();
    return true;
  }

  enqueue(spec: TaskSpec): TaskHandle {
    if (this.closed) throw new RejectedError(503, "model-service is shutting down", 10_000);
    const { devices, claims, lanes } = this.resolveKey(spec.key);
    const lane = spec.lane ?? "0";
    if (!lanes.includes(lane)) throw new RejectedError(400, `${spec.key} has no lane "${lane}"`);
    for (const id of devices) this.admissible(this.devs.get(id)!);

    const endExclusivity = spec.client
      ? this.exclusivity.beginLease(spec.client, this.exclusivityDevices(devices), (held) => this.describeHeld(held))
      : () => {};
    if (spec.client) this.pins.touchClient(spec.client);

    // A fresh request for a target cancels any pending immediate unload on that target.
    if (spec.modelId) this.immediateUnloads.delete(`${spec.key}\0${spec.modelId}`);
    else this.immediateUnloads.delete(spec.key);

    let resolve!: (l: Lease) => void;
    let reject!: (e: Error) => void;
    const granted = new Promise<Lease>((res, rej) => ((resolve = res), (reject = rej)));
    granted.catch(() => {});

    const t: Task = {
      id: randomUUID(),
      spec,
      devices,
      claims,
      lane,
      state: "blocked",
      enqueuedAt: this.now(),
      readyOrdinal: 0,
      deps: new Set(),
      dependents: new Set(),
      endExclusivity,
      resolve,
      reject,
    };

    try {
      for (const depId of spec.deps ?? []) {
        const dep = this.tasks.get(depId);
        if (!dep || dep.state === "done") continue;
        if (dep.state === "failed" || dep.state === "cancelled") {
          throw new RejectedError(409, `dependency ${depId} ${dep.state}`);
        }
        t.deps.add(depId);
        dep.dependents.add(t.id);
      }
    } catch (e) {
      endExclusivity();
      throw e;
    }

    this.tasks.set(t.id, t);
    if (t.deps.size === 0) this.makeReady(t);
    this.pump();
    return { id: t.id, granted, cancel: (reason) => this.cancel(t.id, reason ?? "cancelled") };
  }

  private admissible(d: DeviceRuntime) {
    const s = d.slot;
    if (s.drained) throw new RejectedError(503, `${s.id} is drained by the owner`);
    if (s.state === "blocked") throw new RejectedError(503, `${s.id} is blocked: ${s.blockedReason}`);
    if (s.foreign) throw new RejectedError(503, `${s.id} is in use by processes model-service did not start (pids ${s.foreign.join(",")})`, 5000);
    if (s.degraded) throw new RejectedError(503, `${s.id} is degraded: ${s.degraded.reason}`, recheckDelay(s.degraded.failures));
  }

  private makeReady(t: Task) {
    t.state = "ready";
    t.readyOrdinal = Math.max(...t.devices.map((id) => this.devs.get(id)!.started));
  }

  private cancel(id: string, reason: string) {
    const t = this.tasks.get(id);
    if (!t || (t.state !== "blocked" && t.state !== "ready")) return;
    this.finish(t, "cancelled", new RejectedError(499, reason));
  }

  private runningForKey(d: DeviceRuntime, key: string): number {
    const prefix = `${key}\0`;
    let n = 0;
    for (const k of d.running.keys()) {
      if (k.startsWith(prefix)) n++;
    }
    return n;
  }

  private finish(t: Task, state: "done" | "failed" | "cancelled", error?: Error) {
    const wasRunning = t.state === "running";
    t.state = state;
    t.endExclusivity();
    if (error) t.reject(error);
    if (wasRunning) {
      const now = this.now();
      const runKey = `${t.spec.key}\0${t.lane}`;
      const subKey = t.spec.modelId ? `${t.spec.key}\0${t.spec.modelId}` : null;
      for (const devId of t.devices) {
        const d = this.devs.get(devId)!;
        d.running.delete(runKey);
        if (d.running.size === 0) d.idleSince = now;
        if (this.runningForKey(d, t.spec.key) === 0) d.residentIdleSince.set(t.spec.key, now);
        if (subKey) {
          const left = Math.max(0, (d.subModelRunning.get(subKey) ?? 1) - 1);
          if (left === 0) {
            d.subModelRunning.delete(subKey);
            d.subModelIdleSince.set(subKey, now);
          } else {
            d.subModelRunning.set(subKey, left);
          }
        }
      }
      if (t.spec.key.startsWith("cli:")) {
        this.pool.releaseCli(t.spec.key, t.devices);
      }
    }
    this.tasks.delete(t.id);

    for (const depId of t.dependents) {
      const dep = this.tasks.get(depId);
      if (!dep) continue;
      if (state === "done") {
        dep.deps.delete(t.id);
        if (dep.deps.size === 0 && dep.state === "blocked") this.makeReady(dep);
      } else {
        this.finish(dep, "cancelled", new RejectedError(424, `dependency ${t.id} ${state}`));
      }
    }

    if (state === "done" && t.spec.jobId && t.spec.sessionId) {
      const sess = this.sessionKeys.get(t.spec.sessionId);
      if (sess) {
        const more = [...this.tasks.values()].some(
          (o) => o.spec.jobId === t.spec.jobId && o.devices.some((id) => sess.devices.includes(id)),
        );
        if (!more) {
          for (const id of sess.devices) {
            this.devs.get(id)!.eager = { key: sess.key, devices: sess.devices, cls: t.spec.cls };
          }
        }
      }
    }
    this.pump();
  }

  private grant(t: Task) {
    const firstDev = this.devs.get(t.devices[0]!)!;
    const inst = firstDev.slot.residents.get(t.spec.key)?.instance ?? null;
    t.state = "running";
    t.startedAt = this.now();
    const runKey = `${t.spec.key}\0${t.lane}`;
    const subKey = t.spec.modelId ? `${t.spec.key}\0${t.spec.modelId}` : null;
    for (const devId of t.devices) {
      const d = this.devs.get(devId)!;
      d.running.set(runKey, t.id);
      d.started++;
      d.holdSince = null;
      if (t.spec.groupKey && t.spec.groupKey !== d.currentGroup) {
        d.currentGroup = t.spec.groupKey;
        d.groupSwitchOrdinal = d.started;
      }
      if (subKey) d.subModelRunning.set(subKey, (d.subModelRunning.get(subKey) ?? 0) + 1);
    }
    let released = false;
    t.resolve({
      taskId: t.id,
      instance: inst,
      devices: [...t.devices],
      lane: t.lane,
      release: (o = {}) => {
        if (released) return;
        released = true;
        if (o.chat) {
          for (const devId of t.devices) {
            this.devs.get(devId)!.lastChat = { key: t.spec.key, endedAt: this.now(), toolCalls: o.chat.toolCalls };
          }
        }
        if (o.hung && inst) {
          if (o.model && inst.kind === "llama-router") {
            void this.pool.recycleModel(inst, o.model, o.hung).then(() => this.pump());
          } else {
            void this.pool.recycle(inst, o.hung).then(() => this.pump());
          }
        }
        this.finish(t, o.failed || o.hung ? "failed" : "done");
      },
    });
  }

  private returnTarget(d: DeviceRuntime): { key: string; devices: string[]; claims?: DeviceClaim[] } | null {
    const candidates: ({ key: string; devices: string[]; claims?: DeviceClaim[] } | null)[] = [
      d.lastChat ? { key: d.lastChat.key, ...this.resolveKey(d.lastChat.key) } : null,
      this.targetKey(d.slot.spec.home),
      this.targetKey(d.slot.spec.fallback),
    ];
    for (const c of candidates) {
      if (!c) continue;
      if (this.reloadingKeys.has(c.key)) continue;
      if (c.devices.some((id) => this.devs.get(id)?.failedKeys.has(c.key))) continue;
      return c;
    }
    return null;
  }

  private buildView(): ClusterView {
    const tasks: TaskView[] = [];
    for (const t of this.tasks.values()) {
      if (t.state !== "ready" && t.state !== "blocked") continue;
      if (this.reloadingKeys.has(t.spec.key)) continue;
      let state: "ready" | "pending" = "ready";
      let remote = false;
      if (t.state === "blocked") {
        const deps = [...t.deps].map((id) => this.tasks.get(id));
        if (!deps.every((d) => d?.state === "ready" || d?.state === "running")) continue;
        state = "pending";
        const mySet = new Set(t.devices);
        remote = deps.every((d) => d!.devices.every((devId) => !mySet.has(devId)));
      }

      let subModel: TaskView["subModel"];
      let startupMemMiB: number | undefined;
      if (t.spec.key.startsWith("runtime:")) {
        const rtId = t.spec.key.slice("runtime:".length);
        const rt = this.cfg.runtimes[rtId];
        if (rt?.adapter === "llama-router" && isBudgetedRuntime(this.cfg, rtId)) {
          const attached = routerModels(this.cfg, rtId);
          startupMemMiB = attached.filter((m) => m.residency === "pinned").reduce((n, m) => n + (m.memMiB ?? 0), 0);
          if (t.spec.modelId) {
            const m = this.cfg.enabled[t.spec.modelId] as EnabledLlamaRouterModel | undefined;
            if (m && m.adapter === "llama-router-model") {
              subModel = { id: m.id, memMiB: m.memMiB ?? 0, staticPinned: m.residency === "pinned" };
            }
          }
        }
      }

      tasks.push({
        id: t.id,
        key: t.spec.key,
        ...(t.spec.groupKey ? { groupKey: t.spec.groupKey } : {}),
        devices: t.devices,
        claims: t.claims,
        ...(subModel ? { subModel } : {}),
        ...(startupMemMiB !== undefined ? { startupMemMiB } : {}),
        cls: t.spec.cls,
        lane: t.lane,
        enqueuedAt: t.enqueuedAt,
        state,
        readyOrdinal: t.readyOrdinal,
        jobId: t.spec.jobId,
        ...(remote ? { remote } : {}),
      });
    }

    const devices: Record<string, DeviceView> = {};
    for (const d of this.devs.values()) {
      const cur = d.slot.currentKey;
      const allLanes = cur ? this.resolveKey(cur).lanes : [];
      const freeLanes = cur ? allLanes.filter((l) => !d.running.has(`${cur}\0${l}`)) : [];

      const residents: ResidentView[] = [];
      for (const r of d.slot.residents.values()) {
        const rInfo = this.resolveKey(r.key);
        const rFreeLanes = rInfo.lanes.filter((l) => !d.running.has(`${r.key}\0${l}`));
        const rRunning = this.runningForKey(d, r.key);
        const rt = r.key.startsWith("runtime:") ? this.cfg.runtimes[r.key.slice("runtime:".length)] : undefined;
        let subModels: SubModelView[] | undefined;
        let swapIdleUnloadMs: number | undefined;
        if (rt?.adapter === "llama-router") {
          swapIdleUnloadMs = rt.swapIdleUnloadMs;
          subModels = [];
          for (const [mid, memMiB] of r.subModels) {
            const subKey = `${r.key}\0${mid}`;
            const staticPinned = d.slot.spec.sharing === "budget" && this.isStaticPinnedSubModel(r.key, mid);
            const pinned = staticPinned || this.pins.isSubModelPinned(r.key, mid);
            subModels.push({
              id: mid,
              memMiB,
              running: d.subModelRunning.get(subKey) ?? 0,
              pinned,
              idleSince: d.subModelIdleSince.get(subKey) ?? d.idleSince,
              ...(this.immediateUnloads.has(subKey) ? { immediateUnload: true } : {}),
            });
          }
        }
        residents.push({
          key: r.key,
          sharing: r.sharing,
          memMiB: r.memMiB,
          freeLanes: rFreeLanes,
          running: rRunning,
          devices: r.instance ? r.instance.devices : rInfo.devices,
          pinned: this.pins.isEnginePinned(r.key),
          idleSince: d.residentIdleSince.get(r.key) ?? d.idleSince,
          ...(this.immediateUnloads.has(r.key) ? { immediateUnload: true } : {}),
          ...(subModels !== undefined ? { subModels } : {}),
          ...(swapIdleUnloadMs !== undefined ? { swapIdleUnloadMs } : {}),
        });
      }

      const pinDescriptions = this.pins.describeOn(d.slot.id);
      // Include static pinned router models on budgeted devices in diagnostics too.
      if (d.slot.spec.sharing === "budget") {
        for (const r of residents) {
          for (const sm of r.subModels ?? []) {
            if (this.isStaticPinnedSubModel(r.key, sm.id)) {
              pinDescriptions.push(`${sm.id} (${sm.memMiB} MiB, static pin)`);
            }
          }
        }
      }

      devices[d.slot.id] = {
        id: d.slot.id,
        available: d.slot.available && !d.reloading,
        transitioning: d.slot.transitioning,
        sharing: d.slot.spec.sharing,
        ...(d.slot.spec.capacityMiB !== undefined ? { capacityMiB: d.slot.spec.capacityMiB } : {}),
        residents,
        ...(pinDescriptions.length ? { pinDescriptions } : {}),
        current: cur,
        currentGroup: d.currentGroup,
        groupSwitchOrdinal: d.groupSwitchOrdinal,
        freeLanes,
        running: d.running.size,
        started: d.started,
        switchOrdinal: d.switchOrdinal,
        lastChat: d.lastChat,
        returnTarget: this.returnTarget(d),
        eager: d.eager && !this.reloadingKeys.has(d.eager.key) ? d.eager : null,
        prewarm: d.prewarm && !this.reloadingKeys.has(d.prewarm.key) ? d.prewarm : null,
        idleSince: d.idleSince,
        holdSince: d.holdSince,
        idleUnloadMs: d.slot.spec.idleUnloadMs,
      };
    }
    return { devices, tasks };
  }

  private clearTimer(key: string) {
    const old = this.timers.get(key);
    if (old) {
      clearTimeout(old);
      this.timers.delete(key);
    }
  }

  private clearWaitTimers(deviceId: string) {
    for (const key of [...this.timers.keys()]) {
      if (key.startsWith("wait:") && key.slice(5).split("+").includes(deviceId)) {
        this.clearTimer(key);
      }
    }
  }

  private setTimer(key: string, ms: number, fn: () => void) {
    this.clearTimer(key);
    this.timers.set(
      key,
      setTimeout(() => {
        this.timers.delete(key);
        fn();
      }, Math.max(0, ms)),
    );
  }

  pump() {
    if (this.closed) return;

    // Handle unavailable devices (reject waiting tasks & arm recheck timers)
    for (const d of this.devs.values()) {
      const s = d.slot;
      if (s.transitioning || s.drained || d.reloading) continue;
      if (s.state === "blocked") {
        this.rejectWaitingOn(s.id, new RejectedError(503, `${s.id} is blocked: ${s.blockedReason}`));
        continue;
      }
      if (s.foreign || s.degraded) {
        const delay = s.degraded ? recheckDelay(s.degraded.failures) : 5000;
        const why = s.degraded ? `${s.id} is degraded: ${s.degraded.reason}` : `${s.id} is in use by processes model-service did not start`;
        this.rejectWaitingOn(s.id, new RejectedError(503, why, delay));
        this.setTimer(`recheck:${s.id}`, delay, () => void this.pool.recheck(s.id).then(() => this.pump()));
        continue;
      }
      // Clear satisfied eager / prewarm markers
      if (d.eager && s.residents.has(d.eager.key)) d.eager = null;
      if (d.prewarm && s.residents.has(d.prewarm.key)) d.prewarm = null;
    }

    // Iterate pure decideCluster until no immediate runs or rejects remain
    for (let iter = 0; iter < 50; iter++) {
      const now = this.now();
      const actions = decideCluster(this.buildView(), now, this.cfg.policy.scheduler);
      let ran = false;

      for (const a of actions) {
        this.noteAction(a);
        if (a.do === "run") {
          for (const id of a.ids) {
            const task = this.tasks.get(id);
            if (task) this.grant(task);
          }
          ran = true;
        } else if (a.do === "reject") {
          const task = this.tasks.get(a.id);
          if (task) {
            this.finish(task, "failed", new RejectedError(503, a.reason, { code: "insufficient_vram", retryAfterMs: 5000 }));
            ran = true;
          }
        } else if (a.do === "switch" || a.do === "start") {
          this.executeSwitch(a.key, a.devices, a.reason);
        } else if (a.do === "stop") {
          this.executeStop(a.key, a.devices, a.reason);
        } else if (a.do === "load-model") {
          this.executeLoadModel(a.key, a.modelId, a.devices, a.reason);
        } else if (a.do === "unload-model") {
          this.executeUnloadModel(a.key, a.modelId, a.devices, a.reason);
        } else if (a.do === "unload") {
          this.executeUnload(a.key, a.devices, a.reason);
        } else if (a.do === "wait") {
          for (const id of a.devices) {
            const d = this.devs.get(id)!;
            if (a.reason === "hold" && d.holdSince === null) d.holdSince = now;
          }
          if (a.until !== null) {
            const tKey = `wait:${a.devices.join("+")}`;
            this.setTimer(tKey, Math.max(0, a.until - now) + 5, () => this.pump());
          }
        }
      }

      if (!ran) break;
    }

    // If an empty device has configured return target(s) (home/fallback) and every one failed,
    // block it rather than spinning silently. A no-home device stays empty and usable for other models.
    for (const d of this.devs.values()) {
      const hasConfiguredTarget = this.targetKey(d.slot.spec.home) !== null || this.targetKey(d.slot.spec.fallback) !== null;
      if (d.slot.available && !d.slot.transitioning && d.slot.residents.size === 0 && hasConfiguredTarget && d.failedKeys.size > 0 && this.returnTarget(d) === null) {
        this.pool.block(d.slot, `no return target could start (${[...d.failedKeys].join(", ")})`);
        this.rejectWaitingOn(d.slot.id, new RejectedError(503, `${d.slot.id} is blocked: ${d.slot.blockedReason}`));
      }
    }
  }

  private noteAction(a: Action) {
    const s =
      a.do === "run"
        ? `run ${a.ids.length}`
        : a.do === "switch" || a.do === "start" || a.do === "stop" || a.do === "unload"
          ? `${a.do} ${a.key}: ${a.reason}`
          : a.do === "load-model" || a.do === "unload-model"
            ? `${a.do} ${a.key}/${a.modelId}: ${a.reason}`
            : a.do === "reject"
              ? `reject ${a.id}: ${a.reason}`
              : `wait: ${a.reason}`;
    for (const id of a.devices) {
      const d = this.devs.get(id)!;
      if (d.lastDecision === s) continue;
      d.lastDecision = s;
      this.log("scheduler.decision", { device: id, decision: s, current: d.slot.currentKey });
    }
  }

  private executeSwitch(key: string, devices: string[], reason: string) {
    for (const id of devices) {
      const d = this.devs.get(id)!;
      d.holdSince = null;
      if (d.prewarm?.key === key) d.prewarm = null;
      this.clearWaitTimers(id);
    }
    this.immediateUnloads.delete(key);
    void this.pool.switchTo(key, devices).then(
      () => {
        const now = this.now();
        for (const id of devices) {
          const d = this.devs.get(id)!;
          d.failedKeys.delete(key);
          d.idleSince = now;
          d.residentIdleSince.set(key, now);
          const r = d.slot.residents.get(key);
          if (r) {
            for (const mid of r.subModels.keys()) d.subModelIdleSince.set(`${key}\0${mid}`, now);
          }
          d.switchOrdinal = d.started;
          d.groupSwitchOrdinal = d.started;
          d.currentGroup = null;
        }
        this.pump();
      },
      (e: unknown) => {
        const err = e instanceof DeviceError ? e : new DeviceError("start", String(e));
        if (err.kind === "busy") {
          // Concurrent transition on a sibling device; wait for it to finish and re-pump.
          this.pump();
          return;
        }
        this.log("scheduler.switch_failed", { devices, key, reason, kind: err.kind, error: err.message });
        if (err.kind === "start") {
          for (const id of devices) this.devs.get(id)!.failedKeys.add(key);
          for (const t of [...this.tasks.values()]) {
            if (t.spec.key === key && (t.state === "ready" || t.state === "blocked")) {
              this.finish(t, "failed", new RejectedError(503, `${key} failed to start: ${err.message}`, 10_000));
            }
          }
        }
        this.pump();
      },
    );
  }

  private executeStop(key: string, devices: string[], reason: string) {
    for (const id of devices) {
      const d = this.devs.get(id)!;
      if (d.lastChat?.key === key) d.lastChat = null;
      if (d.eager?.key === key) d.eager = null;
      this.clearWaitTimers(id);
    }
    this.immediateUnloads.delete(key);
    this.log("scheduler.evict", { devices, key, reason });
    void this.pool.stopKey(key, true).then(
      () => {
        const now = this.now();
        for (const id of devices) {
          const d = this.devs.get(id)!;
          d.residentIdleSince.delete(key);
          if (d.slot.residents.size === 0) d.idleSince = now;
        }
        this.pump();
      },
      (e: unknown) => {
        this.log("scheduler.evict_failed", { devices, key, error: String(e) });
        this.pump();
      },
    );
  }

  private executeLoadModel(key: string, modelId: string, devices: string[], reason: string) {
    const entry = this.cfg.enabled[modelId] as EnabledLlamaRouterModel | undefined;
    const memMiB = entry?.adapter === "llama-router-model" ? (entry.memMiB ?? 0) : 0;
    for (const id of devices) this.clearWaitTimers(id);
    this.immediateUnloads.delete(`${key}\0${modelId}`);
    void this.pool.loadSubModel(key, modelId, memMiB).then(
      () => {
        const now = this.now();
        for (const id of devices) {
          this.devs.get(id)!.subModelIdleSince.set(`${key}\0${modelId}`, now);
        }
        this.pump();
      },
      (e: unknown) => {
        const err = e instanceof DeviceError ? e : new DeviceError("start", String(e));
        if (err.kind === "busy") {
          this.pump();
          return;
        }
        this.log("scheduler.load_model_failed", { devices, key, model: modelId, reason, kind: err.kind, error: err.message });
        if (err.kind === "start") {
          for (const t of [...this.tasks.values()]) {
            if (t.spec.key === key && t.spec.modelId === modelId && (t.state === "ready" || t.state === "blocked")) {
              this.finish(t, "failed", new RejectedError(503, `${modelId} failed to load: ${err.message}`, 10_000));
            }
          }
        }
        this.pump();
      },
    );
  }

  private executeUnloadModel(key: string, modelId: string, devices: string[], reason: string) {
    for (const id of devices) this.clearWaitTimers(id);
    this.immediateUnloads.delete(`${key}\0${modelId}`);
    this.log("scheduler.unload_model", { devices, key, model: modelId, reason });
    void this.pool.unloadSubModel(key, modelId).then(
      () => {
        for (const id of devices) {
          this.devs.get(id)!.subModelIdleSince.delete(`${key}\0${modelId}`);
        }
        this.pump();
      },
      (e: unknown) => {
        if (e instanceof DeviceError && e.kind === "busy") {
          this.pump();
          return;
        }
        this.log("scheduler.unload_model_failed", { devices, key, model: modelId, error: String(e) });
        this.pump();
      },
    );
  }

  /** Idle or pin-released unload: forget lastChat (so the empty device is not reloaded at once) and stop `key`. */
  private executeUnload(key: string, devices: string[], reason: string) {
    const first = this.devs.get(devices[0]!);
    if (!first || !first.slot.residents.has(key) || first.slot.transitioning) return;
    this.immediateUnloads.delete(key);
    for (const id of devices) {
      const d = this.devs.get(id)!;
      d.holdSince = null;
      if (d.lastChat?.key === key) d.lastChat = null;
      if (d.eager?.key === key) d.eager = null;
      this.clearWaitTimers(id);
    }
    this.log("scheduler.unload", { devices, key, reason });
    void this.pool.stopKey(key, true).then(
      () => {
        const now = this.now();
        for (const id of devices) {
          const d = this.devs.get(id)!;
          d.residentIdleSince.delete(key);
          if (d.slot.residents.size === 0) {
            d.idleSince = now;
            d.currentGroup = null;
          }
        }
        this.pump();
      },
      (e: unknown) => {
        this.log("scheduler.unload_failed", { devices, key, error: String(e) });
        this.pump();
      },
    );
  }

  private rejectWaitingOn(deviceId: string, err: RejectedError) {
    for (const t of [...this.tasks.values()]) {
      if (t.devices.includes(deviceId) && (t.state === "ready" || t.state === "blocked")) {
        this.finish(t, "failed", err);
      }
    }
  }

  async drain(deviceId: string): Promise<void> {
    const d = this.devs.get(deviceId);
    if (!d) throw new RejectedError(404, `unknown device "${deviceId}"`);
    d.slot.drained = true;
    this.pins.releaseDevice(deviceId, "drain");
    this.clearTimer(`recheck:${deviceId}`);
    this.clearWaitTimers(deviceId);
    this.rejectWaitingOn(deviceId, new RejectedError(503, `${deviceId} is drained by the owner`));
    const deadline = this.now() + this.cfg.policy.timeouts.drainTimeoutMs;
    while ((d.running.size > 0 || d.slot.transitioning) && this.now() < deadline) await sleep(50);
    if (d.running.size > 0) this.log("scheduler.drain_timeout", { device: deviceId, running: [...d.running.values()] });
    const transDeadline = this.now() + this.cfg.policy.timeouts.drainTimeoutMs;
    while (d.slot.transitioning && this.now() < transDeadline) await sleep(50);
    if (d.slot.transitioning) {
      this.log("scheduler.drain_transition_timeout", { device: deviceId, current: d.slot.currentKey });
      throw new RejectedError(
        503,
        `${deviceId} is still transitioning after drain timeout; admission remains closed`,
        5000,
      );
    }
    const activeCli = [...d.running.keys()].filter((runKey) => runKey.startsWith("cli:"));
    if (activeCli.length > 0) {
      const cliKeys = [...new Set(activeCli.map((rk) => rk.slice(0, rk.indexOf("\0"))))];
      throw new RejectedError(
        503,
        `${deviceId} still has active CLI owner (${cliKeys.join(", ")}) after drain timeout; admission remains closed`,
        5000,
      );
    }
    await this.pool.stopDevice(deviceId, true);
  }

  resume(deviceId: string) {
    const d = this.devs.get(deviceId);
    if (!d) throw new RejectedError(404, `unknown device "${deviceId}"`);
    this.pool.unblock(d.slot);
    d.failedKeys.clear();
    this.pump();
  }

  /**
   * Online reload. Engines whose launch fingerprint changed (or whose entry disappeared) are drained
   * and stopped first, so no request ever runs against an engine that does not match the config it
   * is resolved from; everything else keeps running. `beforePump` runs after stopping stale engines
   * and before scheduling resumes, so callers can swap component configs and availability maps first.
   */
  async applyConfig(next: ResolvedConfig, beforePump?: () => void): Promise<{ restarted: string[] }> {
    if (this.reloading) {
      throw new RejectedError(409, "configuration reload already in progress", 1000);
    }
    this.reloading = true;
    const isStale = (key: string | null) => key !== null && launchFingerprint(this.cfg, key) !== launchFingerprint(next, key);
    const hasStale = (d: DeviceRuntime) => [...d.slot.residents.keys()].some((k) => isStale(k));
    const stale = new Set<string>();
    const paused = new Set<DeviceRuntime>();
    try {
      // Freeze admission for every old engine key that disappears or changes launch fingerprint
      // BEFORE any asynchronous drain/stop wait, so idle or unrelated devices cannot start a stale
      // engine mid-reload while unrelated unchanged work continues uninterrupted.
      this.reloadingKeys.clear();
      for (const id of Object.keys(this.cfg.runtimes)) {
        const k = `runtime:${id}`;
        if (isStale(k)) this.reloadingKeys.add(k);
      }
      for (const e of Object.values(this.cfg.enabled)) {
        if (e.adapter === "llama" || e.adapter === "http" || e.adapter === "cli") {
          const k = `${e.adapter}:${e.id}`;
          if (isStale(k)) this.reloadingKeys.add(k);
        }
      }
      for (const d of this.devs.values()) {
        for (const k of d.slot.residents.keys()) {
          if (isStale(k)) this.reloadingKeys.add(k);
        }
      }

      for (;;) {
        const batch = [...this.devs.values()].filter(
          (d) => !paused.has(d) && (hasStale(d) || d.slot.transitioning),
        );
        if (!batch.length) break;
        for (const d of batch) {
          d.reloading = true;
          paused.add(d);
        }
        await Promise.all(
          batch.map(async (d) => {
            this.clearWaitTimers(d.slot.id);
            const deadline = this.now() + this.cfg.policy.timeouts.drainTimeoutMs;
            while ((d.running.size > 0 || d.slot.transitioning) && this.now() < deadline) await sleep(50);
            if (d.running.size > 0) this.log("scheduler.reload_timeout", { device: d.slot.id, key: d.slot.currentKey, running: [...d.running.values()] });
            const transDeadline = this.now() + this.cfg.policy.timeouts.drainTimeoutMs;
            while (d.slot.transitioning && this.now() < transDeadline) await sleep(50);
            if (d.slot.transitioning) {
              this.log("scheduler.reload_transition_timeout", { device: d.slot.id, key: d.slot.currentKey });
              throw new RejectedError(503, `${d.slot.id} is still transitioning; retry reload`, 5000);
            }
          }),
        );
      }

      const stoppedKeys = new Set<string>();
      const toStop: { dev: DeviceRuntime; key: string }[] = [];
      for (const d of paused) {
        for (const key of d.slot.residents.keys()) {
          if (!isStale(key) || stoppedKeys.has(key)) continue;
          stoppedKeys.add(key);
          toStop.push({ dev: d, key });
        }
      }

      // Check every stale CLI key against active leases across all devices BEFORE stopping any engine:
      // removing a CLI reservation cannot stop its running subprocess, so reject reload and preserve state.
      const busyCli: string[] = [];
      for (const { key } of toStop) {
        if (!key.startsWith("cli:")) continue;
        const activeDevs = [...this.devs.values()]
          .filter((d) => this.runningForKey(d, key) > 0)
          .map((d) => d.slot.id);
        if (activeDevs.length > 0) busyCli.push(`${key} on ${activeDevs.join("+")}`);
      }
      if (busyCli.length > 0) {
        throw new RejectedError(
          503,
          `cannot reload while stale CLI owner is still active (${busyCli.join(", ")}); retry reload`,
          5000,
        );
      }

      await Promise.all(
        toStop.map(async ({ dev, key }) => {
          stale.add(key);
          await this.pool.stopKey(key, true);
          this.log("scheduler.reload_stopped", { device: dev.slot.id, key });
        }),
      );

      this.cfg = next;
      this.pool.applyConfig(next);
      this.exclusivity.setPolicy(next.policy.exclusivity);
      this.pins.setPolicy(next.policy.pins);
      beforePump?.();

      const resolves = (key: string) => {
        try {
          return this.resolveKey(key);
        } catch {
          return null;
        }
      };

      // Update surviving residents' declared memMiB after online calibration, and prune vanished pins.
      for (const d of this.devs.values()) {
        for (const r of d.slot.residents.values()) {
          const info = resolves(r.key);
          const claim = info?.claims.find((c) => c.device === d.slot.id);
          if (claim && claim.memMiB !== undefined) r.memMiB = claim.memMiB;
          for (const mid of [...r.subModels.keys()]) {
            const m = next.enabled[mid];
            if (m?.adapter === "llama-router-model" && m.memMiB !== undefined) {
              r.subModels.set(mid, m.memMiB);
            }
          }
        }
      }
      this.pins.prune((p) => {
        const e = next.enabled[p.entryId];
        if (!e) return false;
        const r = resolves(p.key);
        return !!r && r.devices.join() === p.devices.join();
      });

      for (const d of this.devs.values()) {
        const lc = d.lastChat ? resolves(d.lastChat.key) : null;
        if (d.lastChat && (!lc || !lc.devices.includes(d.slot.id))) d.lastChat = null;
        const eg = d.eager ? resolves(d.eager.key) : null;
        if (d.eager) {
          if (!eg || !eg.devices.includes(d.slot.id)) d.eager = null;
          else d.eager = { ...d.eager, devices: eg.devices };
        }
        const pw = d.prewarm ? resolves(d.prewarm.key) : null;
        if (d.prewarm) {
          if (!pw || !pw.devices.includes(d.slot.id)) d.prewarm = null;
          else d.prewarm = { ...d.prewarm, devices: pw.devices, claims: pw.claims };
        }
        d.failedKeys.clear();
        if (d.slot.state === "blocked" && !d.slot.drained && d.slot.blockedReason?.startsWith("no return target")) {
          this.pool.unblock(d.slot);
        }
      }
      for (const [sid, s] of this.sessionKeys) {
        const r = resolves(s.key);
        if (!r) this.sessionKeys.delete(sid);
        else this.sessionKeys.set(sid, { key: s.key, devices: r.devices });
      }
      for (const t of [...this.tasks.values()]) {
        if (t.state !== "ready" && t.state !== "blocked") continue;
        const r = resolves(t.spec.key);
        const childEntry = t.spec.modelId ? next.enabled[t.spec.modelId] : null;
        const childInvalid =
          !!t.spec.modelId &&
          (!childEntry || childEntry.adapter !== "llama-router-model" || `runtime:${childEntry.runtime}` !== t.spec.key);
        if (!r || childInvalid || r.devices.join() !== t.devices.join() || !r.lanes.includes(t.lane)) {
          this.finish(t, "failed", new RejectedError(503, `${t.spec.modelId ?? t.spec.key} was removed or moved by a configuration reload; retry`, 1000));
        } else {
          t.claims = r.claims;
        }
      }
    } finally {
      this.reloading = false;
      this.reloadingKeys.clear();
      for (const d of paused) d.reloading = false;
      this.pump();
    }
    return { restarted: [...stale] };
  }

  async shutdown(): Promise<void> {
    this.closed = true;
    this.pins.shutdown();
    for (const t of this.timers.values()) clearTimeout(t);
    this.timers.clear();
    await Promise.all(
      [...this.devs.keys()].map((id) =>
        this.drain(id).catch((e) => this.log("scheduler.drain_failed", { device: id, error: String(e) })),
      ),
    );
  }

  status() {
    const now = this.now();
    return {
      exclusivity: this.exclusivity.status(),
      pins: this.pins.list(),
      devices: [...this.devs.values()].map((d) => {
        const queue = { chat: 0, interactive: 0, batch: 0 };
        for (const t of this.tasks.values()) {
          if (t.devices.includes(d.slot.id) && (t.state === "ready" || t.state === "blocked")) queue[t.spec.cls]++;
        }
        return {
          device: d.slot.id,
          kind: d.slot.spec.kind,
          sharing: d.slot.spec.sharing,
          ...(d.slot.spec.capacityMiB !== undefined ? { capacityMiB: d.slot.spec.capacityMiB } : {}),
          usedBudgetMiB: d.slot.usedBudgetMiB,
          state: d.slot.state,
          drained: d.slot.drained,
          foreign: d.slot.foreign,
          blockedReason: d.slot.blockedReason,
          degraded: d.slot.degraded,
          current: d.slot.currentKey,
          residents: [...d.slot.residents.values()].map((r) => ({
            key: r.key,
            sharing: r.sharing,
            memMiB: r.memMiB,
            pinned: this.pins.isEnginePinned(r.key),
            ...(r.subModels.size
              ? {
                  subModels: [...r.subModels.entries()].map(([id, memMiB]) => ({
                    id,
                    memMiB,
                    pinned: this.isStaticPinnedSubModel(r.key, id) || this.pins.isSubModelPinned(r.key, id),
                  })),
                }
              : {}),
          })),
          currentGroup: d.currentGroup,
          transitioning: d.slot.transitioning,
          running: [...d.running.values()].map((id) => {
            const t = this.tasks.get(id)!;
            return { id, key: t.spec.key, cls: t.spec.cls, lane: t.lane, label: t.spec.label, ms: now - (t.startedAt ?? now) };
          }),
          queue,
          lastChat: d.lastChat,
          eager: d.eager,
          prewarm: d.prewarm,
          returnTarget: this.returnTarget(d)?.key ?? null,
          decision: d.lastDecision,
          transitions: d.slot.transitions.slice(-10),
        };
      }),
    };
  }
}
