import { mkdirSync } from "node:fs";
import { join } from "node:path";
import type { Blobs } from "../blobs.ts";
import type { DeviceSpec, EnabledCli, EnabledHttp, EnabledLlama, ResolvedConfig } from "../config/types.ts";
import type { Log } from "../log.ts";
import type { Store } from "../store.ts";
import {
  probeDeviceMemory,
  StartError,
  warmFilesInPageCache,
  type AdapterContext,
  type CliRunResult,
  type EngineManager,
  type Instance,
  type MemoryState,
  type SaveResult,
} from "./adapter.ts";
import { runCliEntry } from "./cli.ts";
import { startHttp } from "./http.ts";
import { stopIsolated } from "./isolation.ts";
import { restoreLlamaSlot, saveLlamaSlot, startLlama } from "./llama.ts";
import { clientForRouter, startLlamaRouter } from "./llama-router.ts";
import type { GpuProbe } from "./nvidia.ts";
import { startSd } from "./sd.ts";

/**
 * Unified local engine manager: dispatches lifecycle operations to the 5 adapters (llama,
 * llama-router, sd, http, cli) using stable engine keys:
 *   - `llama:<enabled-id>`
 *   - `http:<enabled-id>`
 *   - `runtime:<runtime-id>` (sd or llama-router)
 */
export class LocalEngineManager implements EngineManager {
  private readonly ctx: AdapterContext;
  private readonly probe: GpuProbe;

  constructor(cfg: ResolvedConfig, store: Store, blobs: Blobs, probe: GpuProbe, log: Log) {
    const logDir = join(cfg.dataRoot, "logs");
    const slotDir = cfg.slots.dir;
    mkdirSync(logDir, { recursive: true });
    this.ctx = { cfg, store, blobs, log, logDir, slotDir };
    this.probe = probe;
  }

  /** Online reload: later starts, saves, and CLI runs resolve against `next`. */
  applyConfig(next: ResolvedConfig) {
    this.ctx.cfg = next;
  }

  async start(key: string): Promise<Instance> {
    const colon = key.indexOf(":");
    if (colon <= 0) throw new StartError(`invalid engine key "${key}"`);
    const kind = key.slice(0, colon);
    const id = key.slice(colon + 1);

    if (kind === "runtime") {
      const rt = this.ctx.cfg.runtimes[id];
      if (!rt) throw new StartError(`unknown runtime "${id}"`);
      return rt.adapter === "sd" ? startSd(this.ctx, rt) : startLlamaRouter(this.ctx, rt);
    }
    if (kind === "llama") {
      const entry = this.ctx.cfg.enabled[id];
      if (!entry || entry.adapter !== "llama") throw new StartError(`"${id}" is not a standalone llama entry`);
      return startLlama(this.ctx, entry as EnabledLlama);
    }
    if (kind === "http") {
      const entry = this.ctx.cfg.enabled[id];
      if (!entry || entry.adapter !== "http") throw new StartError(`"${id}" is not an http entry`);
      return startHttp(this.ctx, entry as EnabledHttp);
    }
    throw new StartError(`unsupported engine key "${key}"`);
  }

  async stop(inst: Instance): Promise<void> {
    await stopIsolated(inst.proc);
    this.ctx.store.dropEngine(inst.key);
  }

  async saveState(inst: Instance): Promise<SaveResult> {
    if (inst.kind !== "llama") return { tokens: 0, skipped: true };
    const entry = this.ctx.cfg.enabled[inst.targetId] as EnabledLlama | undefined;
    if (!entry) return { tokens: 0, skipped: true };
    return saveLlamaSlot(this.ctx, inst, entry);
  }

  async restoreState(inst: Instance): Promise<number> {
    if (inst.kind !== "llama") return 0;
    const entry = this.ctx.cfg.enabled[inst.targetId] as EnabledLlama | undefined;
    if (!entry) return 0;
    return restoreLlamaSlot(this.ctx, inst, entry);
  }

  async loadModel(inst: Instance, modelId: string): Promise<void> {
    if (inst.kind !== "llama-router") throw new Error(`cannot load model on ${inst.kind} instance`);
    await clientForRouter(this.ctx.cfg, inst).load(modelId);
  }

  async unloadModel(inst: Instance, modelId: string): Promise<void> {
    if (inst.kind !== "llama-router") throw new Error(`cannot unload model on ${inst.kind} instance`);
    await clientForRouter(this.ctx.cfg, inst).unload(modelId);
  }

  async runCli(entryId: string, inputs: Record<string, unknown>, signal?: AbortSignal): Promise<CliRunResult> {
    const entry = this.ctx.cfg.enabled[entryId];
    if (!entry || entry.adapter !== "cli") throw new Error(`"${entryId}" is not an enabled cli entry`);
    return runCliEntry(this.ctx, entry as EnabledCli, inputs, signal);
  }

  memory(device: DeviceSpec, own: Instance | Instance[] | null): Promise<MemoryState> {
    return probeDeviceMemory(device, own, this.probe);
  }

  warmPageCache(files: string[]): void {
    warmFilesInPageCache(files);
  }
}
