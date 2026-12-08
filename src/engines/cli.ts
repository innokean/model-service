import { mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { join, resolve } from "node:path";
import { SHA } from "../blobs.ts";
import { expandCommand, launchFiles } from "../config/loader.ts";
import { inside } from "../config/paths.ts";
import type { CliInputDef, EnabledCli } from "../config/types.ts";
import type { AdapterContext, CliRunResult } from "./adapter.ts";
import { buildLaunch, stopIsolated } from "./isolation.ts";
import { logTail, spawnGroup } from "./proc.ts";

/**
 * One-shot CLI task adapter:
 * - Validates typed inputs (blob SHAs, strings, ints, numbers, booleans, enums, defaults).
 * - Passes immutable read-only blob paths directly on disk (zero base64 overhead).
 * - Runs inside the configured isolation (direct / systemd-scope / container) with timeout + abort.
 * - Ingests declared outputs inside {work} into Blobs/JSON/text before cleaning up {work}.
 */

export class CliInputError extends Error {}

export function validateCliInputs(
  defs: Record<string, CliInputDef>,
  raw: Record<string, unknown>,
  hasBlob: (sha: string) => boolean,
  blobPath: (sha: string) => string,
): Record<string, string> {
  const unknown = Object.keys(raw).filter((k) => !defs[k]);
  if (unknown.length) throw new CliInputError(`unknown input(s): ${unknown.join(", ")}`);

  const resolved: Record<string, string> = {};
  for (const [k, def] of Object.entries(defs)) {
    const val = raw[k] !== undefined ? raw[k] : def.default;
    if (val === undefined) {
      if (def.required) throw new CliInputError(`missing required input "${k}"`);
      continue;
    }
    if (def.kind === "blob") {
      if (typeof val !== "string" || !SHA.test(val)) throw new CliInputError(`input "${k}" must be a sha256 blob id`);
      if (!hasBlob(val)) throw new CliInputError(`input "${k}" blob ${val} has not been uploaded`);
      resolved[k] = blobPath(val);
    } else if (def.kind === "string") {
      if (typeof val !== "string") throw new CliInputError(`input "${k}" must be a string`);
      if (def.enum && !def.enum.includes(val)) throw new CliInputError(`input "${k}" must be one of ${def.enum.join(", ")}`);
      resolved[k] = val;
    } else if (def.kind === "integer") {
      if (typeof val !== "number" || !Number.isInteger(val)) throw new CliInputError(`input "${k}" must be an integer`);
      if (def.enum && !def.enum.includes(val)) throw new CliInputError(`input "${k}" must be one of ${def.enum.join(", ")}`);
      resolved[k] = String(val);
    } else if (def.kind === "number") {
      if (typeof val !== "number" || !Number.isFinite(val)) throw new CliInputError(`input "${k}" must be a finite number`);
      if (def.enum && !def.enum.includes(val)) throw new CliInputError(`input "${k}" must be one of ${def.enum.join(", ")}`);
      resolved[k] = String(val);
    } else if (def.kind === "boolean") {
      if (typeof val !== "boolean") throw new CliInputError(`input "${k}" must be a boolean`);
      if (def.enum && !def.enum.includes(val)) throw new CliInputError(`input "${k}" must be one of ${def.enum.join(", ")}`);
      resolved[k] = String(val);
    }
  }
  return resolved;
}

export async function runCliEntry(
  ctx: AdapterContext,
  entry: EnabledCli,
  rawInputs: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<CliRunResult> {
  const inputStrings = validateCliInputs(
    entry.inputs,
    rawInputs,
    (sha) => ctx.blobs.has(sha),
    (sha) => ctx.blobs.path(sha),
  );

  const workRoot = join(ctx.cfg.dataRoot, "work");
  mkdirSync(workRoot, { recursive: true });
  mkdirSync(ctx.logDir, { recursive: true });
  const workDir = mkdtempSync(join(workRoot, `${entry.id}-`));
  const logFile = join(ctx.logDir, `cli-${entry.id}.log`);
  const engineKey = `cli:${entry.id}`;

  const args = expandCommand(entry.command, {
    work: workDir,
    dataRoot: ctx.cfg.dataRoot,
    files: entry.files,
    inputs: inputStrings,
  });

  const mounts = [
    { host: workDir, container: workDir, readonly: false },
    { host: ctx.blobs.dir, container: ctx.blobs.dir, readonly: true },
  ];

  const devices = entry.devices.map((id) => ctx.cfg.devices[id]!);
  const built = buildLaunch({
    name: `cli-${entry.id}`,
    bin: entry.binaryPath,
    args,
    env: entry.env,
    devices,
    isolation: entry.isolation,
    modelsDir: ctx.cfg.modelsDir,
    mounts,
    files: launchFiles(ctx.cfg, engineKey),
  });

  const t0 = Date.now();
  const { rec, exited } = spawnGroup({
    name: `cli-${entry.id}`,
    cmd: built.cmd,
    env: built.env,
    logFile,
    cwd: workDir,
    scopeUnit: built.scopeUnit,
    container: built.container,
  });
  ctx.store.putEngine(engineKey, entry.devices, rec);

  let aborted: string | null = null;
  const stopNow = (reason: string) => {
    if (aborted) return;
    aborted = reason;
    void stopIsolated(rec, 5000).catch(() => {});
  };
  const timer = setTimeout(() => stopNow(`CLI "${entry.id}" exceeded timeout of ${entry.timeoutMs} ms`), entry.timeoutMs);
  const onAbort = () => stopNow(`CLI "${entry.id}" cancelled`);
  if (signal?.aborted) onAbort();
  else signal?.addEventListener("abort", onAbort, { once: true });

  try {
    const exitReason = await exited;
    if (aborted) throw new Error(aborted);
    if (exitReason !== "exit 0") {
      throw new Error(`CLI "${entry.id}" failed (${exitReason}):\n${logTail(logFile)}`);
    }

    const outputs: CliRunResult["outputs"] = {};
    for (const [k, def] of Object.entries(entry.outputs)) {
      const outPath = resolve(workDir, def.path.replaceAll("{work}", workDir));
      if (!inside(workDir, outPath)) throw new Error(`CLI "${entry.id}" output "${k}" escapes work directory`);
      const bytes = readFileSync(outPath);
      if (def.kind === "blob") {
        const sha = ctx.blobs.put(bytes);
        outputs[k] = { kind: "blob", sha, bytes: bytes.length };
      } else if (def.kind === "json") {
        outputs[k] = { kind: "json", value: JSON.parse(bytes.toString("utf8")) as unknown };
      } else {
        outputs[k] = { kind: "text", value: bytes.toString("utf8") };
      }
    }

    return { outputs, durationMs: Date.now() - t0 };
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
    ctx.store.dropEngine(engineKey);
    rmSync(workDir, { recursive: true, force: true });
  }
}
