import { execFile } from "node:child_process";
import { randomBytes } from "node:crypto";
import { realpathSync, statSync } from "node:fs";
import { dirname } from "node:path";
import type { DeviceSpec, IsolationSpec } from "../config/types.ts";
import { stopGroup, type ProcRecord } from "./proc.ts";

/**
 * Engine isolation wrapper: builds argv + env for direct (taskset), systemd-scope (cgroup v2 via
 * systemd-run --user --scope), or container (podman/docker), and performs matching teardown.
 */

export interface LaunchInput {
  name: string;
  bin: string;
  args: string[];
  env: Record<string, string>;
  devices: DeviceSpec[];
  isolation: IsolationSpec;
  modelsDir: string;
  /** Additional bind mounts for container mode (e.g. slotDir or CLI workDir). */
  mounts?: Mount[];
  /**
   * Host files and directories the engine reads (model files, adapters, sd model dirs). Container
   * mode bind-mounts, read-only, the directories of those outside `modelsDir` and `mounts`.
   */
  files?: string[];
}

export interface Mount {
  host: string;
  container: string;
  readonly?: boolean;
}

export interface BuiltLaunch {
  cmd: string[];
  env: Record<string, string>;
  scopeUnit?: string;
  container?: { runtime: "podman" | "docker"; name: string };
}

function sanitizeUnitToken(name: string): string {
  return (
    name
      .replace(/[^A-Za-z0-9_.-]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 48) || "engine"
  );
}

const covers = (root: string, p: string) =>
  p === root || p.startsWith(root.endsWith("/") ? root : `${root}/`);

/**
 * Read-only mounts that make `files` visible inside a container whose `roots` are already mounted
 * at the same host paths. A file contributes its directory; a symlink also contributes its target's
 * directory, since the engine follows it inside the container. Missing paths are skipped (the
 * availability check reports them). Nested directories collapse into their outermost ancestor.
 */
export function fileMounts(roots: string[], files: string[]): Mount[] {
  const dirs = new Set<string>();
  for (const f of files) {
    for (const p of new Set([f, safeRealpath(f)])) {
      if (p === null) continue;
      let st;
      try {
        st = statSync(p);
      } catch {
        continue;
      }
      dirs.add(st.isDirectory() ? p : dirname(p));
    }
  }
  const out: Mount[] = [];
  for (const dir of [...dirs].sort()) {
    if (
      dir === "/" ||
      roots.some((r) => covers(r, dir)) ||
      out.some((m) => covers(m.host, dir))
    )
      continue;
    out.push({ host: dir, container: dir, readonly: true });
  }
  return out;
}

function safeRealpath(p: string): string | null {
  try {
    return realpathSync(p);
  } catch {
    return null;
  }
}

/** Merge CPU device defaults (cpus, memoryHighMiB, memoryMaxMiB) into isolation when unset. */
export function effectiveIsolation(
  isolation: IsolationSpec,
  devices: DeviceSpec[],
): IsolationSpec {
  const cpuDevs = devices.filter((d) => d.kind === "cpu");
  const cpuRanges = cpuDevs.map((d) => d.cpus).filter((x): x is string => !!x);
  const memHigh = cpuDevs
    .map((d) => d.memoryHighMiB)
    .filter((x): x is number => x !== undefined);
  const memMax = cpuDevs
    .map((d) => d.memoryMaxMiB)
    .filter((x): x is number => x !== undefined);
  return {
    ...isolation,
    ...(isolation.allowedCpus === undefined && cpuRanges.length
      ? { allowedCpus: cpuRanges.join(",") }
      : {}),
    ...(isolation.memoryHighMiB === undefined && memHigh.length
      ? { memoryHighMiB: Math.min(...memHigh) }
      : {}),
    ...(isolation.memoryMaxMiB === undefined && memMax.length
      ? { memoryMaxMiB: Math.min(...memMax) }
      : {}),
  };
}

/** CUDA_VISIBLE_DEVICES from claimed GPU devices ("" hides all CUDA devices on CPU-only launches). */
export function deviceEnv(
  devices: DeviceSpec[],
  extra: Record<string, string>,
): Record<string, string> {
  const uuids = devices.filter((d) => d.kind === "gpu").map((d) => d.uuid);
  return {
    ...extra,
    CUDA_DEVICE_ORDER: "PCI_BUS_ID",
    CUDA_VISIBLE_DEVICES: uuids.join(","),
  };
}

export function buildLaunch(
  input: LaunchInput,
  suffix = randomBytes(3).toString("hex"),
): BuiltLaunch {
  const iso = effectiveIsolation(input.isolation, input.devices);
  const env = deviceEnv(input.devices, input.env);

  if (iso.mode === "direct") {
    const cmd = iso.allowedCpus
      ? ["taskset", "-c", iso.allowedCpus, input.bin, ...input.args]
      : [input.bin, ...input.args];
    return { cmd, env };
  }

  if (iso.mode === "systemd-scope") {
    const scopeUnit = `model-service-${sanitizeUnitToken(input.name)}-${suffix}.scope`;
    const props: string[] = [];
    if (iso.allowedCpus) props.push("-p", `AllowedCPUs=${iso.allowedCpus}`);
    if (iso.cpuWeight !== undefined)
      props.push("-p", `CPUWeight=${iso.cpuWeight}`);
    if (iso.memoryHighMiB !== undefined)
      props.push("-p", `MemoryHigh=${iso.memoryHighMiB}M`);
    if (iso.memoryMaxMiB !== undefined)
      props.push("-p", `MemoryMax=${iso.memoryMaxMiB}M`);
    if (iso.ioWeight !== undefined)
      props.push("-p", `IOWeight=${iso.ioWeight}`);
    const cmd = [
      "systemd-run",
      "--user",
      "--scope",
      "--collect",
      "--unit",
      scopeUnit,
      ...props,
      "--",
      input.bin,
      ...input.args,
    ];
    return { cmd, env, scopeUnit };
  }

  // Container mode (podman or docker)
  const c = iso.container!;
  const containerName = `model-service-${sanitizeUnitToken(input.name)}-${suffix}`;
  const flags: string[] = [
    "run",
    "--rm",
    "--name",
    containerName,
    "--network",
    c.network ?? "host",
  ];

  const gpuUuids = input.devices
    .filter((d) => d.kind === "gpu")
    .map((d) => d.uuid);
  if (c.gpuPassthrough !== false && gpuUuids.length) {
    if (c.runtime === "docker") {
      flags.push("--gpus", `device=${gpuUuids.join(",")}`);
    } else {
      for (const uuid of gpuUuids)
        flags.push("--device", `nvidia.com/gpu=${uuid}`);
    }
  }
  if (iso.allowedCpus) flags.push("--cpuset-cpus", iso.allowedCpus);
  if (iso.memoryMaxMiB !== undefined)
    flags.push("--memory", `${iso.memoryMaxMiB}m`);
  if (iso.memoryHighMiB !== undefined && c.runtime === "podman")
    flags.push("--memory-reservation", `${iso.memoryHighMiB}m`);

  const mounts = [...(input.mounts ?? [])];
  mounts.push(
    ...fileMounts(
      [input.modelsDir, ...mounts.map((m) => m.host)],
      input.files ?? [],
    ),
  );
  flags.push("-v", `${input.modelsDir}:${input.modelsDir}:ro`);
  for (const m of mounts) {
    flags.push("-v", `${m.host}:${m.container}${m.readonly ? ":ro" : ""}`);
  }
  for (const [k, v] of Object.entries(env)) {
    flags.push("-e", `${k}=${v}`);
  }
  if (c.extraArgs?.length) flags.push(...c.extraArgs);
  flags.push(c.image, input.bin, ...input.args);

  return {
    cmd: [c.runtime, ...flags],
    env,
    container: { runtime: c.runtime, name: containerName },
  };
}

function execQuiet(
  bin: string,
  args: string[],
  timeoutMs = 15_000,
): Promise<void> {
  return new Promise((resolve) => {
    execFile(bin, args, { timeout: timeoutMs }, () => resolve());
  });
}

/**
 * Marker that tells engine processes apart from foreign ones in nvidia-smi output. Direct
 * launches share the engine's process group; a scope or container runs its processes in a
 * cgroup whose path names the unit or the container ID (`/proc/<pid>/cgroup` is world-readable,
 * unlike `/proc/<pid>/ns/pid` of a root-owned container process).
 */
export type OwnerMarker =
  { kind: "pgid"; pgid: number } | { kind: "cgroup"; needle: string };

export async function ownerMarker(rec: ProcRecord): Promise<OwnerMarker> {
  if (rec.container) {
    rec.container.id ??= await containerId(rec.container);
    if (rec.container.id) return { kind: "cgroup", needle: rec.container.id };
  }
  if (rec.scopeUnit) return { kind: "cgroup", needle: rec.scopeUnit };
  return { kind: "pgid", pgid: rec.pid };
}

function containerId(c: {
  runtime: "podman" | "docker";
  name: string;
}): Promise<string | undefined> {
  return new Promise((resolve) => {
    execFile(
      c.runtime,
      ["inspect", "--format", "{{.Id}}", c.name],
      { timeout: 10_000 },
      (err, stdout) => {
        const id = stdout?.trim();
        resolve(!err && /^[0-9a-f]{12,}$/.test(id) ? id : undefined);
      },
    );
  });
}

/**
 * Stop an isolated engine cleanly: stop container / cgroup scope if present, and ensure the
 * process group is completely gone.
 */
export async function stopIsolated(
  rec: ProcRecord,
  graceMs = 10_000,
): Promise<void> {
  if (rec.container) {
    const secs = Math.max(1, Math.ceil(graceMs / 1000));
    await execQuiet(
      rec.container.runtime,
      ["stop", "-t", String(secs), rec.container.name],
      graceMs + 5000,
    );
  }
  await stopGroup(rec, graceMs);
  if (rec.scopeUnit) {
    await execQuiet("systemctl", ["--user", "stop", rec.scopeUnit], 10_000);
  }
}
