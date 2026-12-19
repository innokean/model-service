import { CLASS_RANK, type Cls, type DeviceSharing, type SchedulerPolicy } from "../config/types.ts";

/**
 * Pure multi-device scheduling rule: given a snapshot of all devices, waiting tasks, time, and
 * policy constants, returns a set of non-overlapping actions (run, switch, start, stop,
 * load-model, unload-model, unload, reject, wait).
 *
 * Key invariants:
 * - Strict 1-engine-per-device on "exclusive" devices; VRAM/RAM-budgeted co-residency on opt-in
 *   "budget" devices; multi-device engines reserve & drain all claimed devices atomically.
 * - Strict class priority: chat > interactive > batch, FIFO within class.
 * - Active pins (static or dynamic client pins) are never evicted by normal traffic; provably
 *   unschedulable tasks fail fast with `reject` instead of wedging the queue.
 * - `maxStreak` bounds how long equal-class work of another job/group waits.
 * - `groupKey` keeps batch renders for the same sd-server recipe / PE model together.
 * - `prewarm` allows overlapping remote work (e.g., PE on gpu1/cpu) with switching gpu0 to sd.
 */

export interface TaskClaimView {
  device: string;
  sharing: DeviceSharing;
  memMiB?: number;
}

export interface TaskView {
  id: string;
  /** Engine key (e.g. "llama:qwen3.8", "runtime:sd-main", "cli:upscale"). */
  key: string;
  /** Optional sub-group within an engine (e.g. sd recipe id) for batch grouping without restarts. */
  groupKey?: string;
  /** Devices required simultaneously by this task's engine. */
  devices: string[];
  /** Per-device sharing claims (defaults to exclusive on all `devices`). */
  claims?: TaskClaimView[];
  /** For budgeted llama-router tasks: the sub-model that must be loaded before running. */
  subModel?: { id: string; memMiB: number; staticPinned?: boolean };
  /** For budgeted llama-router starts: total MiB of static pinned models loaded at startup. */
  startupMemMiB?: number;
  cls: Cls;
  lane: string;
  enqueuedAt: number;
  state: "ready" | "pending";
  /** Sum/max started count when the task became ready (for maxStreak). */
  readyOrdinal: number;
  jobId?: string;
  /** pending only: every unfinished dependency runs on devices disjoint from `devices`. */
  remote?: boolean;
}

export interface SubModelView {
  id: string;
  memMiB: number;
  running: number;
  /** True for static config residency:"pinned" OR active client pin. */
  pinned: boolean;
  idleSince: number;
  /** True when a client unpinned with onRelease:"immediate" and no other pin holds it. */
  immediateUnload?: boolean;
}

export interface ResidentView {
  key: string;
  sharing: DeviceSharing;
  /** Base MiB for budgeted llama-router, or full claim MiB for standalone. */
  memMiB: number;
  freeLanes: string[];
  running: number;
  /** All devices spanned by this resident. */
  devices: string[];
  /** True when held by an active client pin (standalone). */
  pinned: boolean;
  idleSince: number;
  /** True when a client unpinned with onRelease:"immediate" and no other pin holds it. */
  immediateUnload?: boolean;
  /** llama-router only: currently loaded sub-models. */
  subModels?: SubModelView[];
  /** llama-router only: unload idle unpinned sub-models after this long (0 = disabled). */
  swapIdleUnloadMs?: number;
}

export interface DeviceView {
  id: string;
  available: boolean;
  transitioning: boolean;
  /** Device sharing policy (defaults to "exclusive"). */
  sharing?: DeviceSharing;
  /** Total allocatable budget on a "budget" device. */
  capacityMiB?: number;
  /** Resident list on a "budget" device (falls back to `current` when omitted). */
  residents?: ResidentView[];
  /** Human-readable descriptions of active pins on this device (for 503 diagnostics). */
  pinDescriptions?: string[];
  /** Engine key currently resident on this device (or null if empty). */
  current: string | null;
  /** Last groupKey served by `current` (for sd recipe grouping). */
  currentGroup: string | null;
  /** `started` when `currentGroup` last changed (for recipe-group maxStreak fairness). */
  groupSwitchOrdinal?: number;
  /** Free lanes of `current` (meaningful when `current !== null`). */
  freeLanes: string[];
  /** Number of running tasks currently holding this device. */
  running: number;
  /** Tasks started on this device so far. */
  started: number;
  /** `started` when `current` was adopted. */
  switchOrdinal: number;
  lastChat: { key: string; endedAt: number; toolCalls: boolean } | null;
  /** Idle/boot return target for this device, with its full device list. */
  returnTarget: { key: string; devices: string[]; claims?: TaskClaimView[] } | null;
  eager: { key: string; devices: string[]; cls: Cls } | null;
  prewarm: { key: string; devices: string[]; claims?: TaskClaimView[]; cls: Cls; setAt: number } | null;
  idleSince: number;
  holdSince: number | null;
  /** Stop the resident engine after this long idle (0 = never). */
  idleUnloadMs: number;
}

export interface ClusterView {
  devices: Record<string, DeviceView>;
  tasks: TaskView[];
}

export type Action =
  | { do: "run"; key: string; devices: string[]; ids: string[]; groupKey?: string }
  | { do: "switch"; key: string; devices: string[]; reason: string }
  | { do: "start"; key: string; devices: string[]; reason: string }
  | { do: "stop"; key: string; devices: string[]; reason: string }
  | { do: "load-model"; key: string; modelId: string; devices: string[]; reason: string }
  | { do: "unload-model"; key: string; modelId: string; devices: string[]; reason: string }
  | { do: "unload"; key: string; devices: string[]; reason: string }
  | { do: "reject"; id: string; devices: string[]; reason: string }
  | { do: "wait"; devices: string[]; until: number | null; reason: string };

const byPriority = (a: TaskView, b: TaskView) => CLASS_RANK[a.cls] - CLASS_RANK[b.cls] || a.enqueuedAt - b.enqueuedAt;

const bySwitchOrder = (a: TaskView, b: TaskView) =>
  CLASS_RANK[a.cls] - CLASS_RANK[b.cls] || (a.state === b.state ? 0 : a.state === "ready" ? -1 : 1) || a.enqueuedAt - b.enqueuedAt;

function deviceResidents(dv: DeviceView): ResidentView[] {
  if (dv.residents !== undefined) return dv.residents;
  if (dv.current === null) return [];
  return [
    {
      key: dv.current,
      sharing: "exclusive",
      memMiB: dv.capacityMiB ?? 0,
      freeLanes: dv.freeLanes,
      running: dv.running,
      devices: [dv.id],
      pinned: false,
      idleSince: dv.idleSince,
    },
  ];
}

function isEngineResident(view: ClusterView, key: string, devices: string[]): boolean {
  return devices.every((d) => {
    const dv = view.devices[d];
    return !!dv && dv.available && !dv.transitioning && deviceResidents(dv).some((r) => r.key === key);
  });
}

function isTaskResident(view: ClusterView, t: TaskView): boolean {
  if (!isEngineResident(view, t.key, t.devices)) return false;
  if (!t.subModel) return true;
  const first = view.devices[t.devices[0]!]!;
  const res = deviceResidents(first).find((r) => r.key === t.key);
  return !!res?.subModels?.some((m) => m.id === t.subModel!.id);
}

function isResidentPinned(r: ResidentView): boolean {
  return r.pinned || !!r.subModels?.some((m) => m.pinned);
}

function residentUsedMiB(r: ResidentView): number {
  let n = r.memMiB;
  for (const m of r.subModels ?? []) n += m.memMiB;
  return n;
}

function residentBusy(view: ClusterView, r: ResidentView): boolean {
  if (r.running > 0) return true;
  for (const d of r.devices) {
    const dv = view.devices[d];
    if (!dv) continue;
    if (dv.transitioning) return true;
    const peer = deviceResidents(dv).find((x) => x.key === r.key);
    if (peer && peer.running > 0) return true;
  }
  return false;
}

function residentFreeLanes(dv: DeviceView, key: string): string[] {
  if (dv.residents !== undefined) return dv.residents.find((r) => r.key === key)?.freeLanes ?? [];
  return dv.current === key ? dv.freeLanes : [];
}

function allAvailable(view: ClusterView, devices: string[]): boolean {
  return devices.every((d) => {
    const dv = view.devices[d];
    return !!dv && dv.available;
  });
}

function anyTransitioning(view: ClusterView, devices: string[]): boolean {
  return devices.some((d) => view.devices[d]?.transitioning);
}

function anyRunning(view: ClusterView, devices: string[]): boolean {
  return devices.some((d) => (view.devices[d]?.running ?? 0) > 0);
}

function anyBudgetDevice(view: ClusterView, devices: string[]): boolean {
  return devices.some((d) => view.devices[d]?.sharing === "budget");
}

function touchesAny(devices: string[], set: Set<string>): boolean {
  return devices.some((d) => set.has(d));
}

function claimAll(devices: string[], set: Set<string>) {
  for (const d of devices) set.add(d);
}

/**
 * Idle-unload deadline for an exclusive resident on `dv`: every device it spans must opt in with
 * `idleUnloadMs`, be unclaimed, available, and idle; the deadline is the latest device's.
 */
function exclusiveIdleUnload(
  view: ClusterView,
  dv: DeviceView,
  claimed: Set<string>,
  runTouched: Set<string>,
): { devices: string[]; until: number } | null {
  if (dv.current === null || dv.idleUnloadMs <= 0) return null;
  const devSet = new Set<string>();
  const sole = deviceResidents(dv)[0];
  for (const id of sole?.devices ?? []) devSet.add(id);
  for (const d of Object.values(view.devices)) {
    if (d.current === dv.current || deviceResidents(d).some((r) => r.key === dv.current)) {
      devSet.add(d.id);
    }
  }
  const devIds = [...devSet];
  if (!devIds.length) return null;
  let until = 0;
  for (const id of devIds) {
    const d = view.devices[id];
    if (!d || d.idleUnloadMs <= 0 || !d.available || d.transitioning || d.running > 0 || claimed.has(d.id) || runTouched.has(d.id)) {
      return null;
    }
    const r = deviceResidents(d).find((x) => x.key === dv.current);
    if (r && (isResidentPinned(r) || r.running > 0)) return null;
    const idleSince = r ? r.idleSince : d.idleSince;
    until = Math.max(until, idleSince + d.idleUnloadMs);
  }
  return { devices: devIds, until };
}

export function decideCluster(view: ClusterView, now: number, k: SchedulerPolicy): Action[] {
  const actions: Action[] = [];
  /** Devices claimed by a state transition (or exclusive run) in this tick. */
  const claimed = new Set<string>();
  /** Budgeted devices that received a `run` in this tick (another co-resident may still run, but no transition may start). */
  const runTouched = new Set<string>();
  /** `(device\0key)` pairs already handled by a `run` in this tick. */
  const ranPairs = new Set<string>();
  /** Tasks already emitted as `reject` in this tick so they are not rejected twice. */
  const rejected = new Set<string>();

  const emitReject = (t: TaskView, reason: string) => {
    if (rejected.has(t.id)) return;
    rejected.add(t.id);
    actions.push({ do: "reject", id: t.id, devices: t.devices, reason });
  };

  /**
   * Compute eviction victims and locked devices for an exclusive switch of `devices` to `key`,
   * matching `DevicePool.switchTo`:
   * - Victims are residents currently on any target device (`devices`) whose key !== `key`.
   * - Locked devices are `devices` union every sibling device spanned by those victims.
   * - Pin conflicts are checked only on those victims (across every device each victim spans),
   *   never on unrelated co-residents sharing a budgeted sibling device.
   */
  const exclusiveSwitchPlan = (key: string, devices: string[]) => {
    const victims = new Map<string, { key: string; devices: Set<string> }>();
    const locked = new Set<string>(devices);
    for (const d of devices) {
      const dv = view.devices[d];
      if (!dv) continue;
      for (const r of deviceResidents(dv)) {
        if (r.key === key) continue;
        let v = victims.get(r.key);
        if (!v) {
          v = { key: r.key, devices: new Set<string>() };
          victims.set(r.key, v);
        }
        v.devices.add(d);
        for (const sibling of r.devices) {
          v.devices.add(sibling);
          locked.add(sibling);
        }
      }
    }
    let pinnedVictim: { key: string; device: string; pins: string[] } | null = null;
    for (const v of victims.values()) {
      for (const d of v.devices) {
        const dv = view.devices[d];
        if (!dv) continue;
        const r = deviceResidents(dv).find((x) => x.key === v.key);
        if (r && isResidentPinned(r)) {
          pinnedVictim = {
            key: v.key,
            device: d,
            pins: dv.pinDescriptions?.length ? dv.pinDescriptions : [v.key],
          };
          break;
        }
      }
      if (pinnedVictim) break;
    }
    const victimRunning = [...victims.values()].some((v) =>
      [...v.devices].some((d) => {
        const dv = view.devices[d];
        if (!dv) return false;
        const r = deviceResidents(dv).find((x) => x.key === v.key);
        return (r?.running ?? 0) > 0;
      }),
    );
    return { locked: [...locked], pinnedVictim, victimRunning };
  };

  const emitExclusiveSwitch = (key: string, devices: string[], reason: string) => {
    const plan = exclusiveSwitchPlan(key, devices);
    if (touchesAny(plan.locked, claimed) || touchesAny(plan.locked, runTouched)) return;
    if (plan.pinnedVictim) return;
    claimAll(plan.locked, claimed);
    if (anyTransitioning(view, plan.locked) || anyRunning(view, devices) || plan.victimRunning) {
      actions.push({ do: "wait", devices: plan.locked, until: null, reason: `draining for ${key}: ${reason}` });
    } else {
      actions.push({ do: "switch", key, devices, reason });
    }
  };

  /**
   * Plan and emit admission for a task `t` that is not yet fully resident.
   * Handles pure exclusive switches, pure budgeted co-resident starts/model-loads, tiered eviction
   * on budgeted devices, atomic mixed exclusive+budget multi-device tasks, and `reject` when pins
   * make admission provably impossible.
   */
  const admitTask = (t: TaskView, reason: string) => {
    if (rejected.has(t.id)) return;
    if (touchesAny(t.devices, claimed) || touchesAny(t.devices, runTouched)) return;

    // Fast path: pure exclusive devices (exact existing behavior, plus victim-scoped pin protection).
    if (!anyBudgetDevice(view, t.devices)) {
      const plan = exclusiveSwitchPlan(t.key, t.devices);
      if (touchesAny(plan.locked, claimed) || touchesAny(plan.locked, runTouched)) return;
      if (plan.pinnedVictim) {
        emitReject(
          t,
          `${plan.pinnedVictim.device} is held by pinned ${plan.pinnedVictim.key}; active pins: ${plan.pinnedVictim.pins.join(", ")}`,
        );
        return;
      }
      emitExclusiveSwitch(t.key, t.devices, reason);
      return;
    }

    if (anyTransitioning(view, t.devices)) {
      claimAll(t.devices, claimed);
      actions.push({ do: "wait", devices: t.devices, until: null, reason: `draining for ${t.key}: ${reason}` });
      return;
    }

    const stopEngines = new Map<string, string[]>(); // key -> devices
    const unloadSubModels: { key: string; modelId: string; devices: string[] }[] = [];
    const drainDevices = new Set<string>(t.devices);
    const startAffected = new Set<string>(t.devices);
    let needDrain = false;

    for (const devId of t.devices) {
      const dv = view.devices[devId]!;
      const claim = t.claims?.find((c) => c.device === devId) ?? { device: devId, sharing: "exclusive" as const };
      const res = deviceResidents(dv);

      if (claim.sharing === "exclusive" || dv.sharing !== "budget") {
        const others = res.filter((r) => r.key !== t.key);
        if (!others.length) continue;
        if (dv.sharing === "budget") {
          const pinnedOther = others.find((r) => isResidentPinned(r));
          if (pinnedOther) {
            const pins = dv.pinDescriptions?.length ? dv.pinDescriptions.join(", ") : pinnedOther.key;
            emitReject(t, `${devId} cannot grant exclusive claim to ${t.key}; active pins: ${pins}`);
            return;
          }
          for (const r of others) {
            if (residentBusy(view, r)) {
              needDrain = true;
              for (const d of r.devices) drainDevices.add(d);
            } else {
              stopEngines.set(r.key, r.devices);
            }
          }
        } else {
          // Exclusive device (e.g. gpu0 in a gpu0+gpu1 task): reject if pinned, drain if busy;
          // DevicePool.switchTo handles stopping an idle unpinned exclusive resident atomically during `start`.
          const pinnedOther = others.find((r) => isResidentPinned(r));
          if (pinnedOther) {
            const pins = dv.pinDescriptions?.length ? dv.pinDescriptions.join(", ") : pinnedOther.key;
            emitReject(t, `${devId} is held by pinned ${pinnedOther.key}; active pins: ${pins}`);
            return;
          }
          for (const r of others) for (const d of r.devices) startAffected.add(d);
          if (dv.running > 0 || others.some((r) => residentBusy(view, r))) {
            needDrain = true;
            for (const r of others) for (const d of r.devices) drainDevices.add(d);
          }
        }
        continue;
      }

      // Budgeted claim on a budgeted device.
      const cap = dv.capacityMiB ?? 0;
      const existing = res.find((r) => r.key === t.key);
      const subAlreadyLoaded = !t.subModel || !!existing?.subModels?.some((m) => m.id === t.subModel!.id);
      const needMiB = existing
        ? subAlreadyLoaded
          ? 0
          : t.subModel!.memMiB
        : (claim.memMiB ?? 0) + (t.startupMemMiB ?? 0) + (t.subModel && !t.subModel.staticPinned ? t.subModel.memMiB : 0);

      // An existing exclusive resident on this budgeted device must be vacated first.
      const excl = res.find((r) => r.sharing === "exclusive" && r.key !== t.key);
      if (excl) {
        if (isResidentPinned(excl)) {
          const pins = dv.pinDescriptions?.length ? dv.pinDescriptions.join(", ") : excl.key;
          emitReject(t, `${devId} is held exclusively by pinned ${excl.key}; active pins: ${pins}`);
          return;
        }
        if (residentBusy(view, excl)) {
          needDrain = true;
          for (const d of excl.devices) drainDevices.add(d);
        } else {
          stopEngines.set(excl.key, excl.devices);
        }
        continue;
      }

      const usedMiB = res.reduce((n, r) => n + residentUsedMiB(r), 0);
      if (usedMiB + needMiB <= cap) continue;

      const deficit = usedMiB + needMiB - cap;

      // Compute non-evictable MiB (all pinned residents/sub-models + our own runtime base if already resident).
      let pinnedMiB = 0;
      for (const r of res) {
        const pinnedSubSum = (r.subModels ?? []).filter((m) => m.pinned).reduce((n, m) => n + m.memMiB, 0);
        if (r.key === t.key || r.pinned || pinnedSubSum > 0) {
          pinnedMiB += r.memMiB + pinnedSubSum;
        }
      }
      const evictableTotal = usedMiB - pinnedMiB;
      if (evictableTotal < deficit) {
        const pinParts: string[] = [];
        if (dv.pinDescriptions?.length) {
          pinParts.push(...dv.pinDescriptions);
        } else {
          for (const r of res) {
            if (r.pinned) pinParts.push(`${r.key} (${r.memMiB} MiB)`);
            for (const m of r.subModels ?? []) {
              if (m.pinned) pinParts.push(`${m.id} (${m.memMiB} MiB)`);
            }
          }
        }
        const label = t.subModel ? t.subModel.id : t.key;
        const avail = Math.max(0, cap - pinnedMiB);
        const suffix = pinParts.length ? `; active pins: ${pinParts.join(", ")}` : "";
        emitReject(t, `${devId} needs ${needMiB} MiB for ${label}, only ${avail} MiB unpinned${suffix}`);
        return;
      }

      // Greedily pick idle unpinned eviction candidates in tiered order:
      //   Tier 1: idle unpinned router sub-models (cheapest, <1 s unload)
      //   Tier 2: idle unpinned single-device standalone engines
      //   Tier 3: idle unpinned multi-device engines (most expensive to reload)
      let freed = 0;
      const chosenSubs = new Map<string, { key: string; modelId: string; devices: string[]; memMiB: number }>();

      const tier1: { key: string; modelId: string; devices: string[]; memMiB: number; idleSince: number }[] = [];
      for (const r of res) {
        for (const sm of r.subModels ?? []) {
          if (sm.running === 0 && !sm.pinned) {
            tier1.push({ key: r.key, modelId: sm.id, devices: r.devices, memMiB: sm.memMiB, idleSince: sm.idleSince });
          }
        }
      }
      tier1.sort((a, b) => a.idleSince - b.idleSince);
      for (const c of tier1) {
        if (freed >= deficit) break;
        chosenSubs.set(`${c.key}\0${c.modelId}`, c);
        freed += c.memMiB;
      }

      if (freed < deficit) {
        const engineCandidates = res
          .filter((r) => r.key !== t.key && !isResidentPinned(r) && !residentBusy(view, r))
          .sort((a, b) => (a.devices.length - b.devices.length) || (a.idleSince - b.idleSince));
        for (const r of engineCandidates) {
          if (freed >= deficit) break;
          // Stopping `r` frees its base + all its sub-models; subtract any sub-models already counted in Tier 1.
          let alreadyCounted = 0;
          for (const [ck, c] of [...chosenSubs]) {
            if (c.key === r.key) {
              alreadyCounted += c.memMiB;
              chosenSubs.delete(ck);
            }
          }
          stopEngines.set(r.key, r.devices);
          freed += residentUsedMiB(r) - alreadyCounted;
        }
      }

      if (freed >= deficit) {
        for (const c of chosenSubs.values()) {
          unloadSubModels.push({ key: c.key, modelId: c.modelId, devices: c.devices });
        }
      } else {
        // Enough unpinned memory exists, but some candidates are currently running -> drain them.
        needDrain = true;
        for (const r of res) {
          if (r.key !== t.key && !isResidentPinned(r) && residentBusy(view, r)) {
            for (const d of r.devices) drainDevices.add(d);
          }
        }
      }
    }

    if (needDrain) {
      const ds = [...drainDevices];
      claimAll(ds, claimed);
      actions.push({ do: "wait", devices: ds, until: null, reason: `draining for ${t.subModel?.id ?? t.key}: ${reason}` });
      return;
    }

    if (unloadSubModels.length || stopEngines.size) {
      // Emit one eviction step at a time per device set so DeviceSlot.transitioning is never
      // contended by two simultaneous transitions on the same device. When the eviction completes,
      // Scheduler.pump() re-evaluates decideCluster for the next tier or start.
      if (unloadSubModels.length) {
        const u = unloadSubModels[0]!;
        const affected = new Set<string>([...t.devices, ...u.devices]);
        if (touchesAny([...affected], claimed) || touchesAny([...affected], runTouched)) return;
        claimAll([...affected], claimed);
        actions.push({
          do: "unload-model",
          key: u.key,
          modelId: u.modelId,
          devices: u.devices,
          reason: `freeing budget for ${t.subModel?.id ?? t.key}: ${reason}`,
        });
        return;
      }
      const [key, devices] = stopEngines.entries().next().value!;
      const affected = new Set<string>([...t.devices, ...devices]);
      if (touchesAny([...affected], claimed) || touchesAny([...affected], runTouched)) return;
      claimAll([...affected], claimed);
      actions.push({
        do: "stop",
        key,
        devices,
        reason: `freeing budget for ${t.subModel?.id ?? t.key}: ${reason}`,
      });
      return;
    }

    const affectedStart = [...startAffected];
    if (touchesAny(affectedStart, claimed) || touchesAny(affectedStart, runTouched)) return;
    if (anyTransitioning(view, affectedStart)) {
      claimAll(affectedStart, claimed);
      actions.push({ do: "wait", devices: affectedStart, until: null, reason: `draining for ${t.key}: ${reason}` });
      return;
    }
    claimAll(affectedStart, claimed);
    if (!isEngineResident(view, t.key, t.devices)) {
      actions.push({ do: "start", key: t.key, devices: t.devices, reason });
    } else if (t.subModel) {
      actions.push({ do: "load-model", key: t.key, modelId: t.subModel.id, devices: t.devices, reason });
    }
  };

  const ready = view.tasks.filter((t) => t.state === "ready" && allAvailable(view, t.devices)).sort(byPriority);
  const readyOther = ready.filter((t) => !isTaskResident(view, t));

  // Rule 1: Any ready chat task needing a switch/start/model-load preempts immediately on all its devices.
  for (const t of readyOther) {
    if (t.cls !== "chat") break;
    admitTask(t, "chat request");
  }

  // Rule 2: Already-resident engines with ready tasks — run unless preempted by higher-class,
  // maxStreak starvation, or higher-class eager return on any of their devices.
  const residentGroups = new Map<string, { key: string; devices: string[]; tasks: TaskView[] }>();
  for (const t of ready) {
    if (touchesAny(t.devices, claimed)) continue;
    if (!isTaskResident(view, t)) continue;
    let g = residentGroups.get(t.key);
    if (!g) {
      g = { key: t.key, devices: t.devices, tasks: [] };
      residentGroups.set(t.key, g);
    }
    g.tasks.push(t);
  }

  const residentList = [...residentGroups.values()].sort(
    (a, b) => byPriority(a.tasks[0]!, b.tasks[0]!),
  );

  for (const g of residentList) {
    if (touchesAny(g.devices, claimed)) continue;
    if (g.devices.some((d) => ranPairs.has(`${d}\0${g.key}`))) continue;
    const devSet = new Set(g.devices);
    const best = g.tasks[0]!;
    const overlappingOther = readyOther.filter(
      (t) => !touchesAny(t.devices, claimed) && t.devices.some((d) => devSet.has(d)),
    );

    // 2a. Strictly higher-class ready task waits on an overlapping device -> admit it.
    const higher = overlappingOther.find((t) => CLASS_RANK[t.cls] < CLASS_RANK[best.cls]);
    if (higher) {
      admitTask(higher, `higher-class ${higher.cls} task waits`);
      if (touchesAny(g.devices, claimed)) continue;
    }

    // 2b. maxStreak starvation for equal-class non-chat tasks of another job waiting on another key.
    const maxStarted = Math.max(...g.devices.map((d) => view.devices[d]!.started));
    const maxSwitchOrd = Math.max(...g.devices.map((d) => view.devices[d]!.switchOrdinal));
    const starved = overlappingOther.find(
      (t) =>
        t.cls === best.cls &&
        t.cls !== "chat" &&
        (t.jobId === undefined || t.jobId !== best.jobId) &&
        maxStarted - Math.max(t.readyOrdinal, maxSwitchOrd) >= k.maxStreak[t.cls as "interactive" | "batch"],
    );
    if (starved) {
      admitTask(starved, `${starved.cls} task waited through maxStreak`);
      if (touchesAny(g.devices, claimed)) continue;
    }

    // 2c. Eager return of strictly higher class on any device of this engine.
    const eagerHigher = g.devices
      .map((d) => view.devices[d]!.eager)
      .find(
        (e): e is NonNullable<DeviceView["eager"]> =>
          !!e &&
          e.key !== g.key &&
          CLASS_RANK[e.cls] < CLASS_RANK[best.cls] &&
          allAvailable(view, e.devices) &&
          !touchesAny(e.devices, claimed) &&
          !touchesAny(e.devices, runTouched),
      );
    if (eagerHigher) {
      emitExclusiveSwitch(eagerHigher.key, eagerHigher.devices, "eager return to the session's profile");
      continue;
    }

    // 2d. Grant ready tasks on free lanes! Keep equal-class tasks matching currentGroup together
    // until drained or starved by maxStreak.
    const firstDv = view.devices[g.devices[0]!]!;
    const curGroup = firstDv.currentGroup;
    const maxGroupSwitchOrd = Math.max(
      ...g.devices.map((d) => view.devices[d]!.groupSwitchOrdinal ?? view.devices[d]!.switchOrdinal),
    );
    const groupStarved =
      !!curGroup &&
      best.cls !== "chat" &&
      g.tasks.some(
        (t) =>
          t.cls === best.cls &&
          t.groupKey !== curGroup &&
          maxStarted - Math.max(t.readyOrdinal, maxGroupSwitchOrd) >= k.maxStreak[t.cls as "interactive" | "batch"],
      );
    const ordered = [...g.tasks].sort((a, b) => {
      const c = CLASS_RANK[a.cls] - CLASS_RANK[b.cls];
      if (c !== 0) return c;
      if (curGroup && a.groupKey !== b.groupKey) {
        if (groupStarved) {
          if (a.groupKey === curGroup) return 1;
          if (b.groupKey === curGroup) return -1;
        } else {
          if (a.groupKey === curGroup) return -1;
          if (b.groupKey === curGroup) return 1;
        }
      }
      return a.enqueuedAt - b.enqueuedAt;
    });
    const free = new Set(residentFreeLanes(firstDv, g.key));
    const ids: string[] = [];
    let chosenGroup: string | undefined;
    for (const t of ordered) {
      if (free.delete(t.lane)) {
        ids.push(t.id);
        chosenGroup ??= t.groupKey;
      }
    }
    for (const d of g.devices) {
      if (view.devices[d]!.sharing === "budget") {
        runTouched.add(d);
        ranPairs.add(`${d}\0${g.key}`);
      } else {
        claimed.add(d);
      }
    }
    if (ids.length) {
      actions.push({ do: "run", key: g.key, devices: g.devices, ids, ...(chosenGroup ? { groupKey: chosenGroup } : {}) });
    } else if (!anyBudgetDevice(view, g.devices)) {
      actions.push({ do: "wait", devices: g.devices, until: null, reason: "lanes busy" });
    }
  }

  // Rule 3: Hold for pending tasks on a resident key (holdMs, or holdRemoteMs if waiting only on remote devices).
  const allOther = view.tasks
    .filter((t) => allAvailable(view, t.devices) && !isTaskResident(view, t))
    .sort(bySwitchOrder);
  const pendingResident = new Map<string, { key: string; devices: string[]; tasks: TaskView[] }>();
  for (const t of view.tasks) {
    if (t.state !== "pending" || touchesAny(t.devices, claimed) || !isTaskResident(view, t)) continue;
    let g = pendingResident.get(t.key);
    if (!g) {
      g = { key: t.key, devices: t.devices, tasks: [] };
      pendingResident.set(t.key, g);
    }
    g.tasks.push(t);
  }
  const heldDevices = new Set<string>();
  for (const g of pendingResident.values()) {
    if (touchesAny(g.devices, claimed) || touchesAny(g.devices, runTouched)) continue;
    const devSet = new Set(g.devices);
    const hasReadyOther = readyOther.some((t) => !touchesAny(t.devices, claimed) && t.devices.some((d) => devSet.has(d)));
    const holdSince = g.devices.map((d) => view.devices[d]!.holdSince).find((h) => h !== null) ?? now;
    if (now < holdSince + k.holdMs) {
      claimAll(g.devices, claimed);
      actions.push({ do: "wait", devices: g.devices, until: holdSince + k.holdMs, reason: "hold" });
      continue;
    }
    if (g.tasks.every((t) => t.remote) && now < holdSince + k.holdRemoteMs && !hasReadyOther) {
      claimAll(g.devices, claimed);
      actions.push({ do: "wait", devices: g.devices, until: holdSince + k.holdRemoteMs, reason: "hold for dependencies on another device" });
      continue;
    }
    for (const d of g.devices) heldDevices.add(d);
  }

  // Rule 4: Eager return when no equal- or higher-class task waits on its devices.
  for (const dv of Object.values(view.devices)) {
    const e = dv.eager;
    if (!e || e.key === dv.current || touchesAny(e.devices, claimed) || touchesAny(e.devices, runTouched) || !allAvailable(view, e.devices)) continue;
    const devSet = new Set(e.devices);
    const blockedByWork = allOther.some((t) => t.devices.some((d) => devSet.has(d)) && CLASS_RANK[t.cls] <= CLASS_RANK[e.cls]);
    if (!blockedByWork) {
      emitExclusiveSwitch(e.key, e.devices, "eager return to the session's profile");
    }
  }

  // Rule 5: Switch / start / load-model for waiting ready/pending work (respecting chatLingerMs for batch after tool calls).
  for (const t of allOther) {
    if (touchesAny(t.devices, claimed) || touchesAny(t.devices, runTouched)) continue;
    if (t.state === "pending" && t.devices.some((d) => heldDevices.has(d))) continue;
    if (t.cls === "batch") {
      const lingerUntil = t.devices
        .map((d) => view.devices[d]!.lastChat)
        .filter((c): c is NonNullable<DeviceView["lastChat"]> => !!c && c.toolCalls)
        .map((c) => c.endedAt + k.chatLingerMs)
        .reduce((max, u) => Math.max(max, u), 0);
      if (lingerUntil > now) {
        claimAll(t.devices, claimed);
        actions.push({ do: "wait", devices: t.devices, until: lingerUntil, reason: "chat linger after a tool call" });
        continue;
      }
    }
    admitTask(t, `${t.state} ${t.cls} task`);
  }

  // Rule 5b: Remote prewarm overlap (e.g., PE running on gpu1/cpu -> prewarm sd-main on gpu0).
  if (k.overlapRemotePrewarm) {
    for (const dv of Object.values(view.devices)) {
      const p = dv.prewarm;
      if (!p || isEngineResident(view, p.key, p.devices) || now >= p.setAt + k.holdMs || touchesAny(p.devices, claimed) || touchesAny(p.devices, runTouched) || !allAvailable(view, p.devices)) continue;
      if (anyBudgetDevice(view, p.devices)) {
        admitTask(
          {
            id: `prewarm:${p.key}`,
            key: p.key,
            devices: p.devices,
            ...(p.claims ? { claims: p.claims } : {}),
            cls: p.cls,
            lane: "0",
            enqueuedAt: p.setAt,
            state: "ready",
            readyOrdinal: 0,
          },
          "remote prewarm overlap",
        );
      } else {
        emitExclusiveSwitch(p.key, p.devices, "remote prewarm overlap");
      }
    }
  }

  // Rule 6: Idle maintenance — run budgeted devices first (Pass 6a) so an exclusive device's
  // idle-return wait timer can never starve a budgeted device's immediateUnload or swapIdleUnloadMs.
  const handledResidents = new Set<string>();
  const allDevices = Object.values(view.devices);

  // Pass 6a: Budgeted device idle maintenance (sub-model immediate/swapIdle unload + per-resident idle unload + home).
  for (const dv of allDevices) {
    if (dv.sharing !== "budget") continue;
    if (!dv.available || dv.transitioning || claimed.has(dv.id) || runTouched.has(dv.id)) continue;

    const res = deviceResidents(dv);
    let nextUntil: number | null = null;
    let emitted = false;

    // Immediate pin-release unloads & router swapIdleUnloadMs.
    for (const r of res) {
      if (touchesAny(r.devices, claimed) || touchesAny(r.devices, runTouched)) continue;
      for (const sm of r.subModels ?? []) {
        if (sm.pinned || sm.running > 0) continue;
        if (sm.immediateUnload) {
          claimAll(r.devices, claimed);
          actions.push({ do: "unload-model", key: r.key, modelId: sm.id, devices: r.devices, reason: "pin released" });
          emitted = true;
          break;
        }
        if (r.swapIdleUnloadMs && r.swapIdleUnloadMs > 0) {
          const until = sm.idleSince + r.swapIdleUnloadMs;
          if (now >= until) {
            claimAll(r.devices, claimed);
            actions.push({ do: "unload-model", key: r.key, modelId: sm.id, devices: r.devices, reason: "swap idle unload" });
            emitted = true;
            break;
          }
          nextUntil = nextUntil === null ? until : Math.min(nextUntil, until);
        }
      }
      if (emitted) break;
    }
    if (emitted) continue;

    // Per-resident immediate pin-release unload or idleUnloadMs.
    for (const r of res) {
      if (handledResidents.has(r.key) || isResidentPinned(r)) continue;
      if (touchesAny(r.devices, claimed) || touchesAny(r.devices, runTouched)) continue;
      if (residentBusy(view, r)) continue;
      if (r.immediateUnload) {
        handledResidents.add(r.key);
        claimAll(r.devices, claimed);
        actions.push({ do: "unload", key: r.key, devices: r.devices, reason: "pin released" });
        emitted = true;
        break;
      }
      const allOptIn = r.devices.every((id) => {
        const d = view.devices[id];
        return !!d && d.available && !d.transitioning && d.idleUnloadMs > 0;
      });
      if (!allOptIn) continue;
      const until = Math.max(...r.devices.map((id) => r.idleSince + view.devices[id]!.idleUnloadMs));
      if (now >= until) {
        handledResidents.add(r.key);
        claimAll(r.devices, claimed);
        actions.push({ do: "unload", key: r.key, devices: r.devices, reason: "idle unload" });
        emitted = true;
        break;
      }
      nextUntil = nextUntil === null ? until : Math.min(nextUntil, until);
    }
    if (emitted) continue;

    // Home / returnTarget on an empty budgeted device (when configured).
    const ret = dv.returnTarget;
    if (
      ret !== null &&
      res.length === 0 &&
      !touchesAny(ret.devices, claimed) &&
      !touchesAny(ret.devices, runTouched) &&
      allAvailable(view, ret.devices) &&
      ret.devices.every((d) => deviceResidents(view.devices[d]!).length === 0 && !view.devices[d]!.transitioning)
    ) {
      claimAll(ret.devices, claimed);
      actions.push({ do: "start", key: ret.key, devices: ret.devices, reason: "empty device" });
      continue;
    }

    if (nextUntil !== null) {
      claimed.add(dv.id);
      actions.push({ do: "wait", devices: [dv.id], until: nextUntil, reason: "idle" });
    }
  }

  // Pass 6b: Exclusive device idle maintenance (exact existing behavior + standalone pin immediateUnload).
  for (const dv of allDevices) {
    if (dv.sharing === "budget") continue;
    if (!dv.available || dv.transitioning || claimed.has(dv.id) || runTouched.has(dv.id)) continue;

    if (dv.running > 0) {
      actions.push({ do: "wait", devices: [dv.id], until: null, reason: "running" });
      claimed.add(dv.id);
      continue;
    }
    const soleRes = deviceResidents(dv)[0];
    if (soleRes && soleRes.immediateUnload && !isResidentPinned(soleRes) && !residentBusy(view, soleRes)) {
      claimAll(soleRes.devices, claimed);
      actions.push({ do: "unload", key: soleRes.key, devices: soleRes.devices, reason: "pin released" });
      continue;
    }
    const unload = soleRes && isResidentPinned(soleRes) ? null : exclusiveIdleUnload(view, dv, claimed, runTouched);
    if (unload && now >= unload.until) {
      claimAll(unload.devices, claimed);
      actions.push({ do: "unload", key: dv.current!, devices: unload.devices, reason: "idle unload" });
      continue;
    }
    const ret = dv.returnTarget;
    const retSpansBudget = ret !== null && anyBudgetDevice(view, ret.devices);
    const returnable =
      ret !== null &&
      ret.key !== dv.current &&
      !(soleRes && isResidentPinned(soleRes)) &&
      !touchesAny(ret.devices, claimed) &&
      !touchesAny(ret.devices, runTouched) &&
      allAvailable(view, ret.devices) &&
      !ret.devices.some((d) => {
        const rd = view.devices[d];
        if (!rd || rd.transitioning) return true;
        return rd.sharing !== "budget" && rd.running > 0;
      });
    if (!returnable) {
      if (unload) {
        claimAll(unload.devices, claimed);
        actions.push({ do: "wait", devices: unload.devices, until: unload.until, reason: "idle" });
      }
      continue;
    }
    if (retSpansBudget) {
      // Return target spans a budgeted device (e.g. gpu0 exclusive + gpu1 budget): only return
      // when budgeted devices have free headroom without evicting co-residents, and never claim
      // the budgeted device during the idle-return wait window.
      const fitsBudget = ret.devices.every((d) => {
        const rd = view.devices[d]!;
        if (rd.sharing !== "budget") return true;
        const claim = ret.claims?.find((c) => c.device === d);
        if (!claim || claim.sharing === "exclusive") return deviceResidents(rd).length === 0;
        const used = deviceResidents(rd).reduce((n, r) => n + residentUsedMiB(r), 0);
        return used + (claim.memMiB ?? 0) <= (rd.capacityMiB ?? 0);
      });
      if (!fitsBudget) {
        if (unload) {
          claimAll(unload.devices, claimed);
          actions.push({ do: "wait", devices: unload.devices, until: unload.until, reason: "idle" });
        }
        continue;
      }
      const until = dv.idleSince + k.idleReturnMs;
      if (dv.current === null || now >= until) {
        claimAll(ret.devices, claimed);
        actions.push({ do: "start", key: ret.key, devices: ret.devices, reason: dv.current === null ? "empty device" : "idle return" });
      } else {
        claimed.add(dv.id);
        actions.push({ do: "wait", devices: [dv.id], until: unload ? Math.min(until, unload.until) : until, reason: "idle" });
      }
      continue;
    }
    if (ret.devices.every((d) => view.devices[d]!.current === null)) {
      emitExclusiveSwitch(ret.key, ret.devices, "empty device");
    } else {
      const until = Math.max(...ret.devices.map((d) => view.devices[d]!.idleSince)) + k.idleReturnMs;
      if (now >= until) {
        emitExclusiveSwitch(ret.key, ret.devices, "idle return");
      } else {
        claimAll(ret.devices, claimed);
        actions.push({ do: "wait", devices: ret.devices, until: unload ? Math.min(until, unload.until) : until, reason: "idle" });
      }
    }
  }

  return actions;
}
