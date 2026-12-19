import { spawn } from "node:child_process";
import { closeSync, fstatSync, openSync, readFileSync, readSync } from "node:fs";
import { createServer } from "node:net";

/**
 * Engine process groups: every engine runs in its own detached session/process group so stopping
 * reaches all children (including llama-router workers). Kernel start time (field 22 of /proc/<pid>/stat)
 * prevents signalling a recycled PID.
 */

export interface ProcRecord {
  name: string;
  pid: number;
  /** Field 22 of /proc/<pid>/stat (clock ticks since boot). */
  startTime: string;
  cmd: string[];
  startedAt: number;
  /** systemd-scope unit name when launched under systemd-run --user --scope. */
  scopeUnit?: string;
  /** Container coordinates when launched under podman/docker; `id` is resolved lazily from `inspect`. */
  container?: { runtime: "podman" | "docker"; name: string; id?: string };
}

export function procStartTime(pid: number): string | null {
  try {
    const stat = readFileSync(`/proc/${pid}/stat`, "utf8");
    const rest = stat.slice(stat.lastIndexOf(")") + 2).split(" ");
    return rest[19] ?? null;
  } catch {
    return null;
  }
}

export function isAlive(rec: Pick<ProcRecord, "pid" | "startTime">): boolean {
  return procStartTime(rec.pid) === rec.startTime;
}

export function groupAlive(pgid: number): boolean {
  try {
    process.kill(-pgid, 0);
    return true;
  } catch (e) {
    return (e as NodeJS.ErrnoException).code === "EPERM";
  }
}

export interface SpawnOptions {
  name: string;
  cmd: string[];
  env: Record<string, string>;
  logFile: string;
  cwd: string;
  scopeUnit?: string;
  container?: { runtime: "podman" | "docker"; name: string };
}

export interface Spawned {
  rec: ProcRecord;
  exited: Promise<string>;
}

export function spawnGroup(o: SpawnOptions): Spawned {
  if (!o.cmd.length) throw new Error(`${o.name}: empty command`);
  const out = openSync(o.logFile, "a");
  const child = spawn(o.cmd[0]!, o.cmd.slice(1), {
    env: { ...process.env, ...o.env },
    stdio: ["ignore", out, out],
    cwd: o.cwd,
    detached: true,
  });
  closeSync(out);
  let spawnError: Error | undefined;
  const exited = new Promise<string>((resolve) => {
    child.on("error", (e) => {
      spawnError = e;
      resolve(`spawn error: ${e.message}`);
    });
    child.on("exit", (code, signal) => resolve(signal ? `signal ${signal}` : `exit ${code}`));
  });
  if (child.pid === undefined) throw new Error(`${o.name}: spawn failed (${spawnError?.message ?? "no pid"})`);
  const startTime = procStartTime(child.pid) ?? "unknown";
  return {
    rec: {
      name: o.name,
      pid: child.pid,
      startTime,
      cmd: o.cmd,
      startedAt: Date.now(),
      ...(o.scopeUnit ? { scopeUnit: o.scopeUnit } : {}),
      ...(o.container ? { container: o.container } : {}),
    },
    exited,
  };
}

/**
 * SIGTERM to the process group, SIGKILL after graceMs, then wait until no member remains.
 * Never signals a recycled PID.
 */
export async function stopGroup(rec: ProcRecord, graceMs = 10_000): Promise<void> {
  const current = procStartTime(rec.pid);
  if (current !== null && current !== rec.startTime && rec.startTime !== "unknown") return;
  if (!groupAlive(rec.pid)) return;
  const signal = (s: NodeJS.Signals) => {
    try {
      process.kill(-rec.pid, s);
    } catch {
      /* already gone */
    }
  };
  signal("SIGTERM");
  const deadline = Date.now() + graceMs;
  while (groupAlive(rec.pid) && Date.now() < deadline) await sleep(50);
  if (groupAlive(rec.pid)) {
    signal("SIGKILL");
    const hard = Date.now() + 10_000;
    while (groupAlive(rec.pid) && Date.now() < hard) await sleep(50);
    if (groupAlive(rec.pid)) throw new Error(`${rec.name} (pgid ${rec.pid}) survived SIGKILL`);
  }
}

export function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const s = createServer();
    s.once("error", reject);
    s.listen(0, "127.0.0.1", () => {
      const port = (s.address() as { port: number }).port;
      s.close(() => resolve(port));
    });
  });
}

export const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

/** Step through a poll backoff schedule such as [25, 50, 100, 200] ms. */
export function backoffDelay(attempt: number, schedule: readonly number[] = [25, 50, 100, 200]): number {
  return schedule[Math.min(attempt, schedule.length - 1)] ?? 200;
}

const LOG_TAIL_MAX_BYTES = 64 * 1024;

export function logTail(file: string, lines = 15): string {
  let fd: number | null = null;
  try {
    fd = openSync(file, "r");
    const size = fstatSync(fd).size;
    const len = Math.min(size, LOG_TAIL_MAX_BYTES);
    if (len <= 0) return "";
    const buf = Buffer.allocUnsafe(len);
    const read = readSync(fd, buf, 0, len, size - len);
    return buf.subarray(0, read).toString("utf8").split("\n").slice(-lines).join("\n");
  } catch {
    return "";
  } finally {
    if (fd !== null) try { closeSync(fd); } catch {}
  }
}
