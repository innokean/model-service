import { randomBytes } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { launchFiles, routerIni, routerModels } from "../config/loader.ts";
import type { EnabledLlamaRouterModel, LlamaRouterRuntimeSpec, ResolvedConfig } from "../config/types.ts";
import { spawnAndWait, StartError, type AdapterContext, type Instance } from "./adapter.ts";
import { stopIsolated } from "./isolation.ts";
import { freePort, sleep } from "./proc.ts";

/**
 * Multi-model llama-server router adapter (--models-preset --no-models-autoload --models-max 0).
 * Supports multiple independent routers (e.g. audio-cpu on CPU and aux-gpu1 on GPU1).
 * Residency is controlled explicitly by model-service: pinned models load at startup and are
 * never evicted; swap models share one lane and unload any previously loaded swap model first.
 */

export type ModelState = "unloaded" | "loading" | "loaded" | "failed" | string;

export class RouterClient {
  private readonly inst: Instance;
  private readonly models: Record<string, EnabledLlamaRouterModel>;
  private readonly loadTimeoutMs: number;

  constructor(inst: Instance, models: EnabledLlamaRouterModel[], loadTimeoutMs: number) {
    this.inst = inst;
    this.models = Object.fromEntries(models.map((m) => [m.id, m]));
    this.loadTimeoutMs = loadTimeoutMs;
  }

  private async call(method: string, path: string, body?: unknown, timeoutMs = 10_000): Promise<unknown> {
    const r = await fetch(this.inst.baseUrl + path, {
      method,
      headers: { ...this.inst.headers, ...(body === undefined ? {} : { "Content-Type": "application/json" }) },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(timeoutMs),
    });
    const text = await r.text();
    if (!r.ok) throw new Error(`llama-router ${method} ${path}: HTTP ${r.status} ${text.slice(0, 300)}`);
    return text ? JSON.parse(text) : undefined;
  }

  async states(): Promise<Record<string, ModelState>> {
    const r = (await this.call("GET", "/models")) as { data?: { id: string; status?: { value?: string } }[] };
    return Object.fromEntries((r.data ?? []).map((m) => [m.id, m.status?.value ?? "unknown"]));
  }

  private async waitFor(model: string, want: ModelState, timeoutMs: number): Promise<void> {
    const t0 = Date.now();
    const deadline = t0 + timeoutMs;
    let seenLoading = false;
    for (;;) {
      const s = (await this.states())[model];
      if (s === want) return;
      seenLoading ||= s === "loading";
      if (s === "failed" || (want === "loaded" && s === "unloaded" && (seenLoading || Date.now() - t0 > 2000))) {
        throw new Error(`router model ${model} failed to load (state ${s})`);
      }
      if (Date.now() > deadline) throw new Error(`router model ${model} not ${want} after ${timeoutMs} ms (state ${s})`);
      await sleep(100);
    }
  }

  /** Load `model` without evicting other models (used by budgeted routers where the scheduler handles eviction). */
  async load(model: string): Promise<void> {
    const spec = this.models[model];
    if (!spec) throw new Error(`no model "${model}" attached to router ${this.inst.targetId}`);
    const states = await this.states();
    if (states[model] === "loaded") return;
    if (states[model] !== "loading") await this.call("POST", "/models/load", { model });
    await this.waitFor(model, "loaded", this.loadTimeoutMs);
  }

  /** Ensure `model` is loaded; for exclusive routers, swap models unload any other loaded swap model first. */
  async ensure(model: string, opts: { manageSwap?: boolean } = {}): Promise<void> {
    const spec = this.models[model];
    if (!spec) throw new Error(`no model "${model}" attached to router ${this.inst.targetId}`);
    const states = await this.states();
    if (states[model] === "loaded") return;
    if (opts.manageSwap !== false && spec.residency === "swap") {
      for (const [id, s] of Object.entries(states)) {
        if (id !== model && this.models[id]?.residency === "swap" && (s === "loaded" || s === "loading")) {
          await this.unload(id);
        }
      }
    }
    if (states[model] !== "loading") await this.call("POST", "/models/load", { model });
    await this.waitFor(model, "loaded", this.loadTimeoutMs);
  }

  async unload(model: string): Promise<void> {
    await this.call("POST", "/models/unload", { model });
    await this.waitFor(model, "unloaded", 30_000);
  }
}

export function clientForRouter(cfg: ResolvedConfig, inst: Instance): RouterClient {
  const rt = cfg.runtimes[inst.targetId] as LlamaRouterRuntimeSpec;
  return new RouterClient(inst, routerModels(cfg, rt.id), rt.loadTimeoutMs);
}

export async function startLlamaRouter(ctx: AdapterContext, rt: LlamaRouterRuntimeSpec): Promise<Instance> {
  const attached = routerModels(ctx.cfg, rt.id);
  mkdirSync(ctx.cfg.dataRoot, { recursive: true });
  const ini = join(ctx.cfg.dataRoot, `router-${rt.id}.ini`);
  writeFileSync(ini, routerIni(ctx.cfg, rt.id));

  const port = await freePort();
  const key = randomBytes(24).toString("hex");
  const baseUrl = `http://127.0.0.1:${port}`;
  const headers = { Authorization: `Bearer ${key}` };
  const engineKey = `runtime:${rt.id}`;

  const { rec, exited } = await spawnAndWait(ctx, {
    key: engineKey,
    name: `${rt.devices.join("+")}-router-${rt.id}`,
    bin: rt.binaryPath,
    args: ["--models-preset", ini, "--no-models-autoload", "--models-max", "0", "--no-webui", "--host", "127.0.0.1", "--port", String(port), "--api-key", key],
    env: rt.env,
    deviceIds: rt.devices,
    isolation: rt.isolation,
    files: launchFiles(ctx.cfg, engineKey),
    mounts: [{ host: ini, container: ini, readonly: true }],
    timeoutMs: rt.readyTimeoutMs,
    baseUrl,
    ready: async (u, signal) => (await fetch(`${u}/health`, { headers, signal })).ok,
  });

  const inst: Instance = {
    key: engineKey,
    kind: "llama-router",
    targetId: rt.id,
    devices: [...rt.devices],
    baseUrl,
    headers,
    proc: rec,
    exited,
  };

  try {
    const client = new RouterClient(inst, attached, rt.loadTimeoutMs);
    const listed = Object.keys(await client.states());
    const missing = attached.map((m) => m.id).filter((id) => !listed.includes(id));
    if (missing.length) {
      throw new StartError(`router ${rt.id} does not list ${missing.join(", ")} (listed: ${listed.join(", ")})`);
    }
    for (const m of attached) {
      if (m.residency === "pinned") await client.ensure(m.id);
    }
  } catch (e) {
    await stopIsolated(rec).catch(() => {});
    ctx.store.dropEngine(engineKey);
    throw e instanceof StartError ? e : new StartError((e as Error).message);
  }
  return inst;
}
