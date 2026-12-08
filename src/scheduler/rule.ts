import { CLASS_RANK, type Cls, type SchedulerPolicy } from "../config/types.ts";

/**
 * Pure multi-device scheduling rule: given a snapshot of all devices, waiting tasks, time, and
 * policy constants, returns a set of non-overlapping actions (run, switch, wait).
 *
 * Key invariants:
 * - Strict 1-engine-per-device stability; multi-device engines reserve & drain all claimed devices
 *   atomically so 2-GPU or GPU+CPU models never deadlock or starve behind single-device traffic.
 * - Strict class priority: chat > interactive > batch, FIFO within class.
 * - `maxStreak` bounds how long equal-class work of another job/group waits.
 * - `groupKey` keeps batch renders for the same sd-server recipe together before switching recipes.
 * - `prewarm` allows overlapping remote work (e.g., PE on gpu1/cpu) with switching gpu0 to sd.
 */

export interface TaskView {
  id: string;
  /** Engine key (e.g. "llama:qwen3.8", "runtime:sd-main", "cli:upscale"). */
  key: string;
  /** Optional sub-group within an engine (e.g. sd recipe id) for batch grouping without restarts. */
  groupKey?: string;
  /** Devices required simultaneously by this task's engine. */
  devices: string[];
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

export interface DeviceView {
  id: string;
  available: boolean;
  transitioning: boolean;
  /** Engine key currently resident on this device (or null if empty). */
  current: string | null;
  /** Last groupKey served by `current` (for sd recipe grouping). */
  currentGroup: string | null;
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
  returnTarget: { key: string; devices: string[] } | null;
  eager: { key: string; devices: string[]; cls: Cls } | null;
  prewarm: { key: string; devices: string[]; cls: Cls; setAt: number } | null;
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
  | { do: "unload"; key: string; devices: string[]; reason: string }
  | { do: "wait"; devices: string[]; until: number | null; reason: string };

const byPriority = (a: TaskView, b: TaskView) => CLASS_RANK[a.cls] - CLASS_RANK[b.cls] || a.enqueuedAt - b.enqueuedAt;

const bySwitchOrder = (a: TaskView, b: TaskView) =>
  CLASS_RANK[a.cls] - CLASS_RANK[b.cls] || (a.state === b.state ? 0 : a.state === "ready" ? -1 : 1) || a.enqueuedAt - b.enqueuedAt;

function isResident(view: ClusterView, key: string, devices: string[]): boolean {
  return devices.every((d) => {
    const dv = view.devices[d];
    return !!dv && dv.available && !dv.transitioning && dv.current === key;
  });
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

function touchesAny(devices: string[], claimed: Set<string>): boolean {
  return devices.some((d) => claimed.has(d));
}

/**
 * Idle-unload deadline for the engine resident on `dv`: every device it spans must opt in with
 * `idleUnloadMs`, be unclaimed, available, and idle; the deadline is the latest device's.
 */
function idleUnload(view: ClusterView, dv: DeviceView, claimed: Set<string>): { devices: string[]; until: number } | null {
  if (dv.current === null || dv.idleUnloadMs <= 0) return null;
  const devices = Object.values(view.devices).filter((d) => d.current === dv.current);
  let until = 0;
  for (const d of devices) {
    if (d.idleUnloadMs <= 0 || !d.available || d.transitioning || d.running > 0 || claimed.has(d.id)) return null;
    until = Math.max(until, d.idleSince + d.idleUnloadMs);
  }
  return { devices: devices.map((d) => d.id), until };
}

function claimAll(devices: string[], claimed: Set<string>) {
  for (const d of devices) claimed.add(d);
}

export function decideCluster(view: ClusterView, now: number, k: SchedulerPolicy): Action[] {
  const actions: Action[] = [];
  const claimed = new Set<string>();

  const emitSwitch = (key: string, devices: string[], reason: string) => {
    claimAll(devices, claimed);
    if (anyTransitioning(view, devices) || anyRunning(view, devices)) {
      actions.push({ do: "wait", devices, until: null, reason: `draining for ${key}: ${reason}` });
    } else {
      actions.push({ do: "switch", key, devices, reason });
    }
  };

  const ready = view.tasks.filter((t) => t.state === "ready" && allAvailable(view, t.devices)).sort(byPriority);
  const readyOther = ready.filter((t) => !isResident(view, t.key, t.devices));

  // Rule 1: Any ready chat task needing a switch preempts immediately on all its devices.
  for (const t of readyOther) {
    if (t.cls !== "chat") break;
    if (touchesAny(t.devices, claimed)) continue;
    emitSwitch(t.key, t.devices, "chat request");
  }

  // Rule 2: Already-resident engines with ready tasks — run unless preempted by higher-class,
  // maxStreak starvation, or higher-class eager return on any of their devices.
  const residentGroups = new Map<string, { key: string; devices: string[]; tasks: TaskView[] }>();
  for (const t of ready) {
    if (touchesAny(t.devices, claimed)) continue;
    if (!isResident(view, t.key, t.devices)) continue;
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
    const devSet = new Set(g.devices);
    const best = g.tasks[0]!;
    const overlappingOther = readyOther.filter((t) => !touchesAny(t.devices, claimed) && t.devices.some((d) => devSet.has(d)));

    // 2a. Strictly higher-class ready task waits on an overlapping device -> drain & switch to it.
    const higher = overlappingOther.find((t) => CLASS_RANK[t.cls] < CLASS_RANK[best.cls]);
    if (higher) {
      emitSwitch(higher.key, higher.devices, `higher-class ${higher.cls} task waits`);
      continue;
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
      emitSwitch(starved.key, starved.devices, `${starved.cls} task waited through maxStreak`);
      continue;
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
          !touchesAny(e.devices, claimed),
      );
    if (eagerHigher) {
      emitSwitch(eagerHigher.key, eagerHigher.devices, "eager return to the session's profile");
      continue;
    }

    // 2d. Grant ready tasks on free lanes! When tasks carry groupKey (e.g. sd recipes), keep
    // equal-class tasks matching currentGroup together until drained or starved.
    const curGroup = view.devices[g.devices[0]!]!.currentGroup;
    const ordered = [...g.tasks].sort((a, b) => {
      const c = CLASS_RANK[a.cls] - CLASS_RANK[b.cls];
      if (c !== 0) return c;
      if (curGroup && a.groupKey !== b.groupKey) {
        if (a.groupKey === curGroup) return -1;
        if (b.groupKey === curGroup) return 1;
      }
      return a.enqueuedAt - b.enqueuedAt;
    });
    const free = new Set(view.devices[g.devices[0]!]!.freeLanes);
    const ids: string[] = [];
    let chosenGroup: string | undefined;
    for (const t of ordered) {
      if (free.delete(t.lane)) {
        ids.push(t.id);
        chosenGroup ??= t.groupKey;
      }
    }
    claimAll(g.devices, claimed);
    if (ids.length) {
      actions.push({ do: "run", key: g.key, devices: g.devices, ids, ...(chosenGroup ? { groupKey: chosenGroup } : {}) });
    } else {
      actions.push({ do: "wait", devices: g.devices, until: null, reason: "lanes busy" });
    }
  }

  // Rule 3: Hold for pending tasks on a resident key (holdMs, or holdRemoteMs if waiting only on remote devices).
  const allOther = view.tasks.filter((t) => allAvailable(view, t.devices) && !isResident(view, t.key, t.devices)).sort(bySwitchOrder);
  const pendingResident = new Map<string, { key: string; devices: string[]; tasks: TaskView[] }>();
  for (const t of view.tasks) {
    if (t.state !== "pending" || touchesAny(t.devices, claimed) || !isResident(view, t.key, t.devices)) continue;
    let g = pendingResident.get(t.key);
    if (!g) {
      g = { key: t.key, devices: t.devices, tasks: [] };
      pendingResident.set(t.key, g);
    }
    g.tasks.push(t);
  }
  const heldDevices = new Set<string>();
  for (const g of pendingResident.values()) {
    if (touchesAny(g.devices, claimed)) continue;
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
    if (!e || e.key === dv.current || touchesAny(e.devices, claimed) || !allAvailable(view, e.devices)) continue;
    const devSet = new Set(e.devices);
    const blockedByWork = allOther.some((t) => t.devices.some((d) => devSet.has(d)) && CLASS_RANK[t.cls] <= CLASS_RANK[e.cls]);
    if (!blockedByWork) {
      emitSwitch(e.key, e.devices, "eager return to the session's profile");
    }
  }

  // Rule 5: Switch to waiting ready/pending work (respecting chatLingerMs for batch after tool calls).
  for (const t of allOther) {
    if (touchesAny(t.devices, claimed)) continue;
    // While current key has expired pending tasks, only ready work elsewhere warrants switching.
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
    emitSwitch(t.key, t.devices, `${t.state} ${t.cls} task`);
  }

  // Rule 5b: Remote prewarm overlap (e.g., PE running on gpu1/cpu -> prewarm sd-main on gpu0).
  if (k.overlapRemotePrewarm) {
    for (const dv of Object.values(view.devices)) {
      const p = dv.prewarm;
      if (!p || p.key === dv.current || now >= p.setAt + k.holdMs || touchesAny(p.devices, claimed) || !allAvailable(view, p.devices)) continue;
      emitSwitch(p.key, p.devices, "remote prewarm overlap");
    }
  }

  // Rule 6: Idle return to lastChat / home / fallback on unclaimed devices, or idle unload
  // (per-device `idleUnloadMs`): once every device of the resident engine has been idle that long,
  // stop it and leave the devices empty until the next request.
  for (const dv of Object.values(view.devices)) {
    if (!dv.available || dv.transitioning || claimed.has(dv.id)) continue;
    if (dv.running > 0) {
      actions.push({ do: "wait", devices: [dv.id], until: null, reason: "running" });
      claimed.add(dv.id);
      continue;
    }
    const unload = idleUnload(view, dv, claimed);
    if (unload && now >= unload.until) {
      claimAll(unload.devices, claimed);
      actions.push({ do: "unload", key: dv.current!, devices: unload.devices, reason: "idle unload" });
      continue;
    }
    const ret = dv.returnTarget;
    const returnable =
      ret !== null &&
      ret.key !== dv.current &&
      !touchesAny(ret.devices, claimed) &&
      allAvailable(view, ret.devices) &&
      !ret.devices.some((d) => (view.devices[d]?.running ?? 0) > 0 || view.devices[d]?.transitioning);
    if (!returnable) {
      if (unload) {
        claimAll(unload.devices, claimed);
        actions.push({ do: "wait", devices: unload.devices, until: unload.until, reason: "idle" });
      }
      continue;
    }
    if (ret.devices.every((d) => view.devices[d]!.current === null)) {
      emitSwitch(ret.key, ret.devices, "empty device");
    } else {
      const until = Math.max(...ret.devices.map((d) => view.devices[d]!.idleSince)) + k.idleReturnMs;
      if (now >= until) {
        emitSwitch(ret.key, ret.devices, "idle return");
      } else {
        claimAll(ret.devices, claimed);
        actions.push({ do: "wait", devices: ret.devices, until: unload ? Math.min(until, unload.until) : until, reason: "idle" });
      }
    }
  }

  return actions;
}
