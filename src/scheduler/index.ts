import { randomUUID } from "node:crypto";
import { launchFingerprint, routerLanes } from "../config/loader.ts";
import type { Cls, ResolvedConfig } from "../config/types.ts";
import type { EngineManager, Instance } from "../engines/adapter.ts";
import { sleep } from "../engines/proc.ts";
import type { Log } from "../log.ts";
import { DeviceError, DevicePool, type DeviceSlot } from "./devices.ts";
import { ExclusivityGuard, RejectedError } from "./exclusivity.ts";
import { decideCluster, type Action, type ClusterView, type DeviceView, type TaskView } from "./rule.ts";

export { RejectedError } from "./exclusivity.ts";

/** Backoff between rechecks of a degraded device: 1, 2, 5, 10, then 30 s. */
export function recheckDelay(failures: number): number {
  return [1000, 2000, 5000, 10_000][failures - 1] ?? 30_000;
}

export interface TaskSpec {
  /** Engine key: "llama:<id>", "runtime:<id>", "http:<id>", or "cli:<id>". */
  key: string;
  /** Optional sub-group for batching within one resident engine (e.g. sd recipe id). */
  groupKey?: string;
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
  currentGroup: string | null;
  running: Map<string, string>; // lane -> task id
  /** Online reload is stopping this device's engine: queued work waits instead of being rejected. */
  reloading: boolean;
  lastChat: { key: string; endedAt: number; toolCalls: boolean } | null;
  eager: { key: string; devices: string[]; cls: Cls } | null;
  prewarm: { key: string; devices: string[]; cls: Cls; setAt: number } | null;
  idleSince: number;
  holdSince: number | null;
  failedKeys: Set<string>;
  lastDecision: string;
}

export class Scheduler {
  private cfg: ResolvedConfig;
  private readonly pool: DevicePool;
  private readonly exclusivity: ExclusivityGuard;
  private readonly log: Log;
  private readonly unavailable: Map<string, string>;
  private readonly now: () => number;
  private readonly tasks = new Map<string, Task>();
  private readonly devs = new Map<string, DeviceRuntime>();
  private readonly sessionKeys = new Map<string, { key: string; devices: string[] }>();
  private readonly timers = new Map<string, NodeJS.Timeout>();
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
    this.log = log;
    this.unavailable = unavailable;
    this.now = now;
    for (const slot of this.pool.slots.values()) {
      this.devs.set(slot.id, {
        slot,
        started: 0,
        switchOrdinal: 0,
        currentGroup: null,
        running: new Map(),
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
  }

  /** Resolve engine key to its claimed device list and valid lanes. */
  resolveKey(key: string): { devices: string[]; lanes: string[] } {
    const colon = key.indexOf(":");
    if (colon <= 0) throw new RejectedError(400, `invalid engine key "${key}"`);
    const kind = key.slice(0, colon);
    const id = key.slice(colon + 1);
    if (kind === "runtime") {
      const rt = this.cfg.runtimes[id];
      if (!rt) throw new RejectedError(400, `unknown runtime "${id}"`);
      return { devices: rt.devices, lanes: rt.adapter === "llama-router" ? routerLanes(this.cfg, rt.id) : ["0"] };
    }
    if (kind === "llama" || kind === "http" || kind === "cli") {
      const e = this.cfg.enabled[id];
      if (!e || e.adapter !== kind) throw new RejectedError(400, `"${id}" is not an enabled ${kind} entry`);
      return {
        devices: e.devices,
        lanes: e.adapter === "llama" ? Array.from({ length: e.slots.count }, (_, i) => String(i)) : ["0"],
      };
    }
    throw new RejectedError(400, `unsupported engine key "${key}"`);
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
    const active = [...this.devs.values()]
      .filter((d) => d.slot.currentKey && (!devices.length || devices.includes(d.slot.id)))
      .map((d) => `${d.slot.id}: ${d.slot.currentKey}`);
    return active.join(", ");
  }

  /** Fail fast on exclusivity before doing work for `client`; `key` scopes the check to that engine's devices. */
  checkClient(client: string, key?: string) {
    const devices = key ? this.resolveKey(key).devices : undefined;
    this.exclusivity.checkAndTouch(client, devices, (held) => this.describeHeld(held));
  }

  releaseClient(client?: string, force = false) {
    return this.exclusivity.release(client, force);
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
    const { devices } = this.resolveKey(key);
    const now = this.now();
    for (const id of devices) {
      const d = this.devs.get(id);
      if (!d || !d.slot.available) return false;
    }
    for (const id of devices) {
      this.devs.get(id)!.prewarm = { key, devices, cls, setAt: now };
    }
    this.pump();
    return true;
  }

  enqueue(spec: TaskSpec): TaskHandle {
    if (this.closed) throw new RejectedError(503, "model-service is shutting down", 10_000);
    const { devices, lanes } = this.resolveKey(spec.key);
    const lane = spec.lane ?? "0";
    if (!lanes.includes(lane)) throw new RejectedError(400, `${spec.key} has no lane "${lane}"`);
    for (const id of devices) this.admissible(this.devs.get(id)!);

    const endExclusivity = spec.client ? this.exclusivity.beginLease(spec.client, devices, (held) => this.describeHeld(held)) : () => {};

    let resolve!: (l: Lease) => void;
    let reject!: (e: Error) => void;
    const granted = new Promise<Lease>((res, rej) => ((resolve = res), (reject = rej)));
    granted.catch(() => {});

    const t: Task = {
      id: randomUUID(),
      spec,
      devices,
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

  private finish(t: Task, state: "done" | "failed" | "cancelled", error?: Error) {
    const wasRunning = t.state === "running";
    t.state = state;
    t.endExclusivity();
    if (error) t.reject(error);
    if (wasRunning) {
      for (const devId of t.devices) {
        const d = this.devs.get(devId)!;
        d.running.delete(t.lane);
        if (d.running.size === 0) d.idleSince = this.now();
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
    const inst = firstDev.slot.instance;
    t.state = "running";
    t.startedAt = this.now();
    for (const devId of t.devices) {
      const d = this.devs.get(devId)!;
      d.running.set(t.lane, t.id);
      d.started++;
      d.holdSince = null;
      if (t.spec.groupKey) d.currentGroup = t.spec.groupKey;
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

  private returnTarget(d: DeviceRuntime): { key: string; devices: string[] } | null {
    const candidates: ({ key: string; devices: string[] } | null)[] = [
      d.lastChat ? { key: d.lastChat.key, devices: this.resolveKey(d.lastChat.key).devices } : null,
      this.targetKey(d.slot.spec.home),
      this.targetKey(d.slot.spec.fallback),
    ];
    for (const c of candidates) {
      if (!c) continue;
      if (c.devices.some((id) => this.devs.get(id)?.failedKeys.has(c.key))) continue;
      return c;
    }
    return null;
  }

  private buildView(): ClusterView {
    const tasks: TaskView[] = [];
    for (const t of this.tasks.values()) {
      if (t.state !== "ready" && t.state !== "blocked") continue;
      let state: "ready" | "pending" = "ready";
      let remote = false;
      if (t.state === "blocked") {
        const deps = [...t.deps].map((id) => this.tasks.get(id));
        if (!deps.every((d) => d?.state === "ready" || d?.state === "running")) continue;
        state = "pending";
        const mySet = new Set(t.devices);
        remote = deps.every((d) => d!.devices.every((devId) => !mySet.has(devId)));
      }
      tasks.push({
        id: t.id,
        key: t.spec.key,
        ...(t.spec.groupKey ? { groupKey: t.spec.groupKey } : {}),
        devices: t.devices,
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
      const freeLanes = cur ? allLanes.filter((l) => !d.running.has(l)) : [];
      devices[d.slot.id] = {
        id: d.slot.id,
        available: d.slot.available && !d.reloading,
        transitioning: d.slot.transitioning,
        current: cur,
        currentGroup: d.currentGroup,
        freeLanes,
        running: d.running.size,
        started: d.started,
        switchOrdinal: d.switchOrdinal,
        lastChat: d.lastChat,
        returnTarget: this.returnTarget(d),
        eager: d.eager,
        prewarm: d.prewarm,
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
      if (d.eager && d.eager.key === s.currentKey) d.eager = null;
      if (d.prewarm && d.prewarm.key === s.currentKey) d.prewarm = null;
    }

    // Iterate pure decideCluster until no immediate runs remain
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
        } else if (a.do === "switch") {
          this.executeSwitch(a.key, a.devices, a.reason);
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
      if (d.slot.available && !d.slot.transitioning && d.slot.currentKey === null && hasConfiguredTarget && d.failedKeys.size > 0 && this.returnTarget(d) === null) {
        this.pool.block(d.slot, `no return target could start (${[...d.failedKeys].join(", ")})`);
        this.rejectWaitingOn(d.slot.id, new RejectedError(503, `${d.slot.id} is blocked: ${d.slot.blockedReason}`));
      }
    }
  }

  private noteAction(a: Action) {
    const s =
      a.do === "run" ? `run ${a.ids.length}` : a.do === "switch" ? `switch ${a.key}: ${a.reason}` : a.do === "unload" ? `unload ${a.key}: ${a.reason}` : `wait: ${a.reason}`;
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
      this.clearTimer(`wait:${id}`);
    }
    void this.pool.switchTo(key, devices).then(
      () => {
        const now = this.now();
        for (const id of devices) {
          const d = this.devs.get(id)!;
          d.failedKeys.delete(key);
          d.idleSince = now;
          d.switchOrdinal = d.started;
          d.currentGroup = null;
        }
        this.pump();
      },
      (e: unknown) => {
        const err = e instanceof DeviceError ? e : new DeviceError("start", String(e));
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

  /** Idle unload: forget lastChat (so the empty device is not reloaded at once) and stop the engine. */
  private executeUnload(key: string, devices: string[], reason: string) {
    const first = this.devs.get(devices[0]!);
    if (!first || first.slot.currentKey !== key || first.slot.transitioning) return;
    for (const id of devices) {
      const d = this.devs.get(id)!;
      d.holdSince = null;
      d.lastChat = null;
      if (d.eager?.key === key) d.eager = null;
      this.clearTimer(`wait:${id}`);
    }
    this.log("scheduler.unload", { devices, key, reason });
    void this.pool.stopDevice(first.slot.id, true).then(
      () => {
        const now = this.now();
        for (const id of devices) {
          const d = this.devs.get(id)!;
          d.idleSince = now;
          d.currentGroup = null;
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
    this.clearTimer(`recheck:${deviceId}`);
    this.clearTimer(`wait:${deviceId}`);
    this.rejectWaitingOn(deviceId, new RejectedError(503, `${deviceId} is drained by the owner`));
    const deadline = this.now() + this.cfg.policy.timeouts.drainTimeoutMs;
    while ((d.running.size > 0 || d.slot.transitioning) && this.now() < deadline) await sleep(50);
    if (d.running.size > 0) this.log("scheduler.drain_timeout", { device: deviceId, running: [...d.running.values()] });
    while (d.slot.transitioning) await sleep(50);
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
    const isStale = (key: string | null) => key !== null && launchFingerprint(this.cfg, key) !== launchFingerprint(next, key);
    const stale = new Set<string>();
    const paused = new Set<DeviceRuntime>();
    try {
      for (;;) {
        const batch = [...this.devs.values()].filter(
          (d) => !paused.has(d) && (isStale(d.slot.currentKey) || d.slot.transitioning),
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
            while (d.slot.transitioning) await sleep(50);
          }),
        );
        const stoppedInsts = new Set<Instance>();
        const toStop: { dev: DeviceRuntime; key: string }[] = [];
        for (const d of paused) {
          const key = d.slot.currentKey;
          if (!isStale(key)) continue;
          const inst = d.slot.instance;
          if (inst) {
            if (stoppedInsts.has(inst)) continue;
            stoppedInsts.add(inst);
          }
          toStop.push({ dev: d, key: key! });
        }
        await Promise.all(
          toStop.map(async ({ dev, key }) => {
            stale.add(key);
            await this.pool.stopDevice(dev.slot.id, true);
            this.log("scheduler.reload_stopped", { device: dev.slot.id, key });
          }),
        );
      }

      this.cfg = next;
      this.pool.applyConfig(next);
      this.exclusivity.setPolicy(next.policy.exclusivity);
      beforePump?.();

      const resolves = (key: string) => {
        try {
          return this.resolveKey(key);
        } catch {
          return null;
        }
      };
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
          else d.prewarm = { ...d.prewarm, devices: pw.devices };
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
        if (!r || r.devices.join() !== t.devices.join() || !r.lanes.includes(t.lane)) {
          this.finish(t, "failed", new RejectedError(503, `${t.spec.key} was removed or moved by a configuration reload; retry`, 1000));
        }
      }
    } finally {
      for (const d of paused) d.reloading = false;
    }
    this.pump();
    return { restarted: [...stale] };
  }

  async shutdown(): Promise<void> {
    this.closed = true;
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
      devices: [...this.devs.values()].map((d) => {
        const queue = { chat: 0, interactive: 0, batch: 0 };
        for (const t of this.tasks.values()) {
          if (t.devices.includes(d.slot.id) && (t.state === "ready" || t.state === "blocked")) queue[t.spec.cls]++;
        }
        return {
          device: d.slot.id,
          kind: d.slot.spec.kind,
          state: d.slot.state,
          drained: d.slot.drained,
          foreign: d.slot.foreign,
          blockedReason: d.slot.blockedReason,
          degraded: d.slot.degraded,
          current: d.slot.currentKey,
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
