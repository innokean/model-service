import { randomBytes } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, rmSync, statSync } from "node:fs";
import { join } from "node:path";
import { launchFiles, llamaArgs, slotFingerprint } from "../config/loader.ts";
import type { EnabledLlama } from "../config/types.ts";
import { findNumber, spawnAndWait, StartError, type AdapterContext, type Instance, type SaveResult } from "./adapter.ts";
import { stopIsolated } from "./isolation.ts";
import { freePort } from "./proc.ts";

/**
 * Single-model llama-server adapter:
 * - Opt-in slots (defaults to 1 slot, no -kvu, no --slot-save-path).
 * - Opt-in fingerprinted slot persistence with skipIfClean and maxMiB LRU eviction.
 * - Strict readiness verification (/props model_path + n_ctx_train, /slots count + n_ctx).
 */

function slotFileName(entryId: string, fingerprint: string, slot: number): string {
  return `${entryId}-${fingerprint}-slot${slot}.bin`;
}

function dropStaleSlots(slotDir: string, entryId: string, fingerprint: string, slot: number) {
  if (!existsSync(slotDir)) return;
  const keep = slotFileName(entryId, fingerprint, slot);
  for (const f of readdirSync(slotDir)) {
    if (f.startsWith(`${entryId}-`) && f.endsWith(`-slot${slot}.bin`) && f !== keep) {
      rmSync(join(slotDir, f), { force: true });
    }
  }
}

export async function startLlama(ctx: AdapterContext, entry: EnabledLlama): Promise<Instance> {
  const port = await freePort();
  const key = randomBytes(24).toString("hex");
  const persist = entry.slots.persist;
  if (persist !== "none") mkdirSync(ctx.slotDir, { recursive: true });
  const base = llamaArgs(entry, ctx.slotDir);
  const fingerprint = slotFingerprint(entry, base);
  if (persist !== "none") dropStaleSlots(ctx.slotDir, entry.id, fingerprint, persist.slot);

  const baseUrl = `http://127.0.0.1:${port}`;
  const headers = { Authorization: `Bearer ${key}` };
  const engineKey = `llama:${entry.id}`;

  const { rec, exited } = await spawnAndWait(ctx, {
    key: engineKey,
    name: `${entry.devices.join("+")}-llama-${entry.id}`,
    bin: entry.binaryPath,
    args: [...base, "--host", "127.0.0.1", "--port", String(port), "--api-key", key],
    env: entry.env,
    deviceIds: entry.devices,
    isolation: entry.isolation,
    files: launchFiles(ctx.cfg, engineKey),
    mounts: persist !== "none" ? [{ host: ctx.slotDir, container: ctx.slotDir }] : undefined,
    timeoutMs: entry.readyTimeoutMs,
    baseUrl,
    ready: async (u, signal) => (await fetch(`${u}/health`, { headers, signal })).ok,
  });

  const dirtySlots = new Set<number>();
  const inst: Instance = {
    key: engineKey,
    kind: "llama",
    targetId: entry.id,
    devices: [...entry.devices],
    baseUrl,
    headers,
    proc: rec,
    exited,
    fingerprint,
    dirtySlots,
    onRequest: (lane) => {
      const slot = Number(lane);
      if (Number.isInteger(slot) && slot >= 0) dirtySlots.add(slot);
    },
  };

  try {
    await verifyLlama(inst, entry);
  } catch (e) {
    await stopIsolated(rec).catch(() => {});
    ctx.store.dropEngine(engineKey);
    throw e;
  }
  return inst;
}

const VERIFY_TIMEOUT_MS = 10_000;
const SLOT_IO_TIMEOUT_MS = 120_000;

async function verifyLlama(inst: Instance, entry: EnabledLlama) {
  const propsRes = await fetch(`${inst.baseUrl}/props`, { headers: inst.headers, signal: AbortSignal.timeout(VERIFY_TIMEOUT_MS) });
  if (!propsRes.ok) throw new StartError(`${entry.id}: /props returned HTTP ${propsRes.status}`);
  const props = (await propsRes.json()) as Record<string, unknown>;
  const path = typeof props.model_path === "string" ? props.model_path : null;
  if (path !== null && path !== entry.model) {
    throw new StartError(`${entry.id}: server loaded ${path}, expected ${entry.model}`);
  }
  const want = entry.slots.window === "split" && entry.slots.count > 1 ? entry.slots.perSlot! : entry.context;
  const train = findNumber(props, "n_ctx_train");
  if (train !== null && want > train) {
    throw new StartError(`${entry.id}: slot window ${want} exceeds model training context ${train}`);
  }
  const slotsRes = await fetch(`${inst.baseUrl}/slots`, { headers: inst.headers, signal: AbortSignal.timeout(VERIFY_TIMEOUT_MS) });
  if (!slotsRes.ok) throw new StartError(`${entry.id}: /slots returned HTTP ${slotsRes.status}`);
  const slots = (await slotsRes.json()) as { id: number; n_ctx: number }[];
  if (slots.length !== entry.slots.count) {
    throw new StartError(`${entry.id}: server has ${slots.length} slots, expected ${entry.slots.count}`);
  }
  if (slots[0]!.n_ctx !== want) {
    throw new StartError(`${entry.id}: slot window is ${slots[0]!.n_ctx}, expected ${want}`);
  }
}

export async function saveLlamaSlot(ctx: AdapterContext, inst: Instance, entry: EnabledLlama): Promise<SaveResult> {
  const persist = entry.slots.persist;
  if (persist === "none" || !inst.fingerprint) return { tokens: 0, skipped: true };

  const filename = slotFileName(entry.id, inst.fingerprint, persist.slot);
  const fullPath = join(ctx.slotDir, filename);

  // Optimization: skip rewriting the slot file if nothing wrote to it since the last save/restore.
  if (persist.skipIfClean && !inst.dirtySlots?.has(persist.slot) && existsSync(fullPath)) {
    return { tokens: 0, skipped: true };
  }

  const r = await fetch(`${inst.baseUrl}/slots/${persist.slot}?action=save`, {
    method: "POST",
    headers: { ...inst.headers, "Content-Type": "application/json" },
    body: JSON.stringify({ filename }),
    signal: AbortSignal.timeout(SLOT_IO_TIMEOUT_MS),
  });
  if (!r.ok) throw new Error(`slot ${persist.slot} save: HTTP ${r.status} ${(await r.text()).slice(0, 200)}`);
  const tokens = ((await r.json()) as { n_saved?: number }).n_saved ?? 0;
  inst.dirtySlots?.delete(persist.slot);
  if (tokens === 0) {
    rmSync(fullPath, { force: true });
    return { tokens: 0 };
  }
  const kept = fitSlots(ctx, inst, entry.id, filename, tokens);
  return { tokens: kept };
}

function fitSlots(ctx: AdapterContext, inst: Instance, entryId: string, mine: string, tokens: number): number {
  const max = ctx.cfg.slots.maxMiB;
  if (max === undefined) return tokens;
  const budget = max * 1024 * 1024;
  const files = readdirSync(ctx.slotDir)
    .filter((f) => /-slot\d+\.bin$/.test(f))
    .map((f) => ({ f, ...statSync(join(ctx.slotDir, f)) }));
  const own = files.find((x) => x.f === mine);
  if (!own) return 0;
  if (own.size > budget) {
    rmSync(join(ctx.slotDir, mine), { force: true });
    ctx.log("slot.over_budget", { devices: inst.devices, id: entryId, tokens, mib: Math.round(own.size / 2 ** 20), maxMiB: max });
    return 0;
  }
  let total = files.reduce((n, x) => n + x.size, 0);
  for (const x of files.filter((x) => x.f !== mine).sort((a, b) => a.mtimeMs - b.mtimeMs)) {
    if (total <= budget) break;
    rmSync(join(ctx.slotDir, x.f), { force: true });
    total -= x.size;
    ctx.log("slot.evicted", { file: x.f, mib: Math.round(x.size / 2 ** 20), maxMiB: max });
  }
  return tokens;
}

export async function restoreLlamaSlot(ctx: AdapterContext, inst: Instance, entry: EnabledLlama): Promise<number> {
  const persist = entry.slots.persist;
  if (persist === "none" || !inst.fingerprint) return 0;
  const filename = slotFileName(entry.id, inst.fingerprint, persist.slot);
  const fullPath = join(ctx.slotDir, filename);
  if (!existsSync(fullPath)) return 0;

  const r = await fetch(`${inst.baseUrl}/slots/${persist.slot}?action=restore`, {
    method: "POST",
    headers: { ...inst.headers, "Content-Type": "application/json" },
    body: JSON.stringify({ filename }),
    signal: AbortSignal.timeout(SLOT_IO_TIMEOUT_MS),
  });
  if (!r.ok) {
    rmSync(fullPath, { force: true });
    ctx.log("slot.restore_failed", { devices: inst.devices, id: entry.id, status: r.status, body: (await r.text()).slice(0, 200) });
    return 0;
  }
  inst.dirtySlots?.delete(persist.slot);
  return ((await r.json()) as { n_restored?: number }).n_restored ?? 0;
}
