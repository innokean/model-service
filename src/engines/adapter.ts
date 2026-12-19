import { spawn } from "node:child_process";
import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { Blobs } from "../blobs.ts";
import type {
  DeviceSpec,
  IsolationSpec,
  ResolvedConfig,
} from "../config/types.ts";
import type { Log } from "../log.ts";
import type { Store } from "../store.ts";
import {
  buildLaunch,
  ownerMarker,
  stopIsolated,
  type Mount,
  type OwnerMarker,
} from "./isolation.ts";
import type { GpuProbe } from "./nvidia.ts";
import {
  backoffDelay,
  groupAlive,
  logTail,
  sleep,
  spawnGroup,
  type ProcRecord,
} from "./proc.ts";

export type EngineKind = "llama" | "llama-router" | "sd" | "http";

export class StartError extends Error {}
export class EngineHungError extends Error {}

export interface Instance {
  /** Stable scheduler key, e.g. "llama:qwen3.8", "runtime:sd-main", "runtime:audio-cpu", "http:whisper". */
  key: string;
  kind: EngineKind;
  /** Enabled entry id or runtime id. */
  targetId: string;
  /** Claimed device ids. */
  devices: string[];
  baseUrl: string;
  headers: Record<string, string>;
  proc: ProcRecord;
  exited: Promise<string>;
  /** llama only: slot-file fingerprint of this start. */
  fingerprint?: string;
  /** llama only: slots written since the last save/restore (used for skipIfClean). */
  dirtySlots?: Set<number>;
  /** Optional lifecycle hook invoked when a request targets `lane` (e.g. marks llama slot dirty). */
  onRequest?: (lane: string) => void;
}

export interface SaveResult {
  tokens: number;
  skipped?: boolean;
}

export interface CliRunResult {
  outputs: Record<
    string,
    | { kind: "blob"; sha: string; bytes: number }
    | { kind: "json"; value: unknown }
    | { kind: "text"; value: string }
  >;
  durationMs: number;
  logTail?: string;
}

export interface MemoryState {
  usedMiB: number;
  /** Total device memory when known (GPU nvidia-smi totalMiB or CPU MemTotal). */
  totalMiB?: number;
  /** Free device memory when known (GPU totalMiB - usedMiB or CPU MemAvailable). */
  freeMiB?: number;
  foreignPids: number[];
  ownPids: number[];
  /** Per-engine-key PID attribution when one or more instances are resident. */
  pidsByKey?: Record<string, number[]>;
  note?: string;
}

export interface EngineManager {
  start(key: string): Promise<Instance>;
  stop(inst: Instance): Promise<void>;
  saveState(inst: Instance): Promise<SaveResult>;
  restoreState(inst: Instance): Promise<number>;
  loadModel?(inst: Instance, modelId: string): Promise<void>;
  unloadModel(inst: Instance, modelId: string): Promise<void>;
  runCli(
    entryId: string,
    inputs: Record<string, unknown>,
    signal?: AbortSignal,
  ): Promise<CliRunResult>;
  memory(
    device: DeviceSpec,
    own: Instance | Instance[] | null,
  ): Promise<MemoryState>;
  warmPageCache(files: string[]): void;
}

export interface AdapterContext {
  cfg: ResolvedConfig;
  store: Store;
  blobs: Blobs;
  log: Log;
  logDir: string;
  slotDir: string;
}

/** Deep-search for a numeric field such as n_ctx_train; /props shapes vary across llama.cpp builds. */
export function findNumber(o: unknown, key: string, depth = 0): number | null {
  if (depth > 5 || o == null || typeof o !== "object") return null;
  for (const [k, v] of Object.entries(o as Record<string, unknown>)) {
    if (k === key && typeof v === "number") return v;
    const n = findNumber(v, key, depth + 1);
    if (n != null) return n;
  }
  return null;
}

function pgidOf(pid: number): number | null {
  try {
    const stat = readFileSync(`/proc/${pid}/stat`, "utf8");
    return Number(stat.slice(stat.lastIndexOf(")") + 2).split(" ")[2]);
  } catch {
    return null;
  }
}

function cgroupOf(pid: number): string | null {
  try {
    return readFileSync(`/proc/${pid}/cgroup`, "utf8");
  } catch {
    return null;
  }
}

/**
 * Whether `pid` belongs to the engine described by `marker`. A PID that vanished between the
 * nvidia-smi snapshot and this check counts as own: it cannot block a device any more.
 */
export function ownsPid(
  marker: OwnerMarker | null,
  pid: number,
  read = { pgidOf, cgroupOf },
): boolean {
  if (!marker) return read.pgidOf(pid) === null;
  if (marker.kind === "pgid") {
    const pgid = read.pgidOf(pid);
    return pgid === null || pgid === marker.pgid;
  }
  const cg = read.cgroupOf(pid);
  if (cg === null) return true;
  return cg
    .split("\n")
    .some((line) =>
      line
        .split("/")
        .some(
          (seg) =>
            seg === marker.needle ||
            seg.endsWith(`-${marker.needle}`) ||
            seg.includes(`-${marker.needle}.`),
        ),
    );
}

/** MemAvailable from /proc/meminfo, in MiB. */
export function memAvailableMiB(
  meminfo = readFileSync("/proc/meminfo", "utf8"),
): number {
  const m = /^MemAvailable:\s+(\d+) kB/m.exec(meminfo);
  if (!m) throw new Error("/proc/meminfo has no MemAvailable");
  return Math.floor(Number(m[1]) / 1024);
}

/** MemTotal from /proc/meminfo, in MiB. */
export function memTotalMiB(
  meminfo = readFileSync("/proc/meminfo", "utf8"),
): number {
  const m = /^MemTotal:\s+(\d+) kB/m.exec(meminfo);
  if (!m) throw new Error("/proc/meminfo has no MemTotal");
  return Math.floor(Number(m[1]) / 1024);
}

export async function probeDeviceMemory(
  device: DeviceSpec,
  own: Instance | Instance[] | null,
  probe: GpuProbe,
): Promise<MemoryState> {
  const insts = own == null ? [] : Array.isArray(own) ? own : [own];
  if (device.kind === "cpu") {
    const avail = memAvailableMiB();
    const total = memTotalMiB();
    const short = avail < device.reserveMiB;
    const ownPids: number[] = [];
    const pidsByKey: Record<string, number[]> = {};
    for (const inst of insts) {
      if (groupAlive(inst.proc.pid)) {
        ownPids.push(inst.proc.pid);
        pidsByKey[inst.key] = [inst.proc.pid];
      }
    }
    return {
      usedMiB: short ? device.reserveMiB + 1 : 0,
      totalMiB: total,
      freeMiB: avail,
      foreignPids: [],
      ownPids,
      pidsByKey,
      ...(short
        ? {
            note: `only ${avail} MiB of host RAM available, below the ${device.reserveMiB} MiB reserve`,
          }
        : {}),
    };
  }
  const snap = (await probe.snapshot()).get(device.uuid);
  if (!snap)
    throw new Error(`nvidia-smi does not list ${device.id} (${device.uuid})`);
  const markers = await Promise.all(
    insts.map(async (inst) => ({
      key: inst.key,
      marker: await ownerMarker(inst.proc),
    })),
  );
  const ownPids: number[] = [];
  const foreignPids: number[] = [];
  const pidsByKey: Record<string, number[]> = {};
  for (const a of snap.apps) {
    const match = markers.find((m) => ownsPid(m.marker, a.pid));
    if (match) {
      ownPids.push(a.pid);
      (pidsByKey[match.key] ??= []).push(a.pid);
    } else if (!markers.length && ownsPid(null, a.pid)) {
      ownPids.push(a.pid);
    } else {
      foreignPids.push(a.pid);
    }
  }
  return {
    usedMiB: snap.usedMiB,
    totalMiB: snap.totalMiB,
    freeMiB: Math.max(0, snap.totalMiB - snap.usedMiB),
    foreignPids,
    ownPids,
    pidsByKey,
  };
}

export async function spawnAndWait(
  ctx: AdapterContext,
  o: {
    key: string;
    name: string;
    bin: string;
    args: string[];
    env: Record<string, string>;
    deviceIds: string[];
    isolation: IsolationSpec;
    mounts?: Mount[];
    /** Host paths the engine reads; container mode mounts those outside modelsDir (see `launchFiles`). */
    files?: string[];
    timeoutMs: number;
    baseUrl: string;
    ready: (baseUrl: string, signal: AbortSignal) => Promise<boolean>;
  },
): Promise<{ rec: ProcRecord; exited: Promise<string> }> {
  mkdirSync(ctx.logDir, { recursive: true });
  const logFile = join(ctx.logDir, `${o.name}.log`);
  const devices = o.deviceIds.map((id) => ctx.cfg.devices[id]!);
  const built = buildLaunch({
    name: o.name,
    bin: o.bin,
    args: o.args,
    env: o.env,
    devices,
    isolation: o.isolation,
    modelsDir: ctx.cfg.modelsDir,
    mounts: o.mounts,
    files: o.files,
  });
  const { rec, exited } = spawnGroup({
    name: o.name,
    cmd: built.cmd,
    env: built.env,
    logFile,
    cwd: ctx.cfg.dataRoot,
    scopeUnit: built.scopeUnit,
    container: built.container,
  });
  ctx.store.putEngine(o.key, o.deviceIds, rec);
  let exitReason: string | undefined;
  void exited.then((r) => (exitReason = r));

  const deadline = Date.now() + o.timeoutMs;
  const schedule = ctx.cfg.policy.scheduler.pollBackoffMs;
  let attempt = 0;
  while (Date.now() < deadline) {
    if (exitReason !== undefined) {
      ctx.store.dropEngine(o.key);
      throw new StartError(
        `${o.name} exited during startup (${exitReason}):\n${logTail(logFile)}`,
      );
    }
    const probeMs = Math.min(5000, Math.max(500, deadline - Date.now()));
    if (await o.ready(o.baseUrl, AbortSignal.timeout(probeMs)).catch(() => false)) {
      if (rec.container) {
        // Resolve the container ID while the --rm container is still alive so verifyFreed can
        // attribute any lingering GPU PIDs after `stop` removes it.
        await ownerMarker(rec);
        if (rec.container.id) ctx.store.putEngine(o.key, o.deviceIds, rec);
      }
      return { rec, exited };
    }
    await sleep(backoffDelay(attempt++, schedule));
  }
  await stopIsolated(rec).catch(() => {});
  ctx.store.dropEngine(o.key);
  throw new StartError(
    `${o.name} not ready after ${o.timeoutMs} ms:\n${logTail(logFile)}`,
  );
}

/** Fire-and-forget page-cache warming for home weights so restarts after swaps read from RAM. */
export function warmFilesInPageCache(files: string[]) {
  const existing = files.filter(Boolean);
  if (!existing.length) return;
  const child = spawn("cat", existing, { stdio: "ignore" });
  child.on("error", () => {});
  child.unref();
}
