import { launchFiles, sdArgs } from "../config/loader.ts";
import type { SdRuntimeSpec } from "../config/types.ts";
import { EngineHungError, spawnAndWait, StartError, type AdapterContext, type Instance } from "./adapter.ts";
import { stopIsolated } from "./isolation.ts";
import { freePort, sleep } from "./proc.ts";

/** Client & adapter for sd-server's native async API with per-request model selection. */

export interface ImgGenRequest {
  prompt: string;
  width?: number;
  height?: number;
  seed?: number;
  batch_count?: number;
  strength?: number;
  init_image?: string;
  ref_images?: string[];
  sample_params?: Record<string, unknown>;
  output_format?: "png";
  model?: { recipe: string; models: Record<string, string> };
  /** Adapter list; `path` is relative to the runtime's `loras/` directory. */
  lora?: { path: string; multiplier: number }[];
}

export interface SdJob {
  id: string;
  status: "queued" | "generating" | "completed" | "failed" | "cancelled";
  result: { images?: { index: number; b64_json: string }[] } | null;
  error: { code?: string; message?: string } | null;
}

export class SdError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export class SdClient {
  readonly baseUrl: string;
  constructor(baseUrl: string) {
    this.baseUrl = baseUrl;
  }

  private async call<T>(method: string, path: string, body?: unknown, timeoutMs = 60_000): Promise<T> {
    const r = await fetch(this.baseUrl + path, {
      method,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(timeoutMs),
    }).catch((e: Error) => {
      if (e.name === "TimeoutError") throw new EngineHungError(`${method} ${path}: no answer from sd-server in ${timeoutMs} ms`);
      throw e;
    });
    const text = await r.text();
    if (!r.ok) throw new SdError(r.status, `${method} ${path}: HTTP ${r.status} ${text.slice(0, 300)}`);
    return (text ? JSON.parse(text) : undefined) as T;
  }

  capabilities() {
    return this.call<{ generation_model_selection?: boolean }>("GET", "/sdcpp/v1/capabilities");
  }

  submit(req: ImgGenRequest) {
    return this.call<{ id: string }>("POST", "/sdcpp/v1/img_gen", req);
  }

  job(id: string) {
    return this.call<SdJob>("GET", `/sdcpp/v1/jobs/${encodeURIComponent(id)}`);
  }

  cancel(id: string) {
    return this.call<unknown>("POST", `/sdcpp/v1/jobs/${encodeURIComponent(id)}/cancel`, {});
  }

  async wait(id: string, deadline: number, graceMs = 15_000, intervalMs = 250): Promise<SdJob> {
    const terminal = (j: SdJob) => j.status === "completed" || j.status === "failed" || j.status === "cancelled";
    for (;;) {
      const j = await this.job(id);
      if (terminal(j)) return j;
      if (Date.now() > deadline) break;
      await sleep(intervalMs);
    }
    await this.cancel(id).catch(() => {});
    const end = Date.now() + graceMs;
    while (Date.now() < end) {
      await sleep(intervalMs);
      if (terminal(await this.job(id))) throw new Error(`render ${id} exceeded its deadline and was cancelled`);
    }
    throw new EngineHungError(`render ${id} exceeded its deadline and sd-server did not cancel it within ${graceMs} ms`);
  }
}

export async function startSd(ctx: AdapterContext, rt: SdRuntimeSpec): Promise<Instance> {
  const port = await freePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const engineKey = `runtime:${rt.id}`;
  const { rec, exited } = await spawnAndWait(ctx, {
    key: engineKey,
    name: `${rt.devices.join("+")}-sd-${rt.id}`,
    bin: rt.binaryPath,
    args: [...sdArgs(rt), "--listen-ip", "127.0.0.1", "--listen-port", String(port)],
    env: rt.env,
    deviceIds: rt.devices,
    isolation: rt.isolation,
    files: launchFiles(ctx.cfg, engineKey),
    timeoutMs: rt.readyTimeoutMs,
    baseUrl,
    ready: async (u, signal) => (await fetch(`${u}/sdcpp/v1/models/status`, { signal })).ok,
  });

  const inst: Instance = {
    key: engineKey,
    kind: "sd",
    targetId: rt.id,
    devices: [...rt.devices],
    baseUrl,
    headers: {},
    proc: rec,
    exited,
  };

  const caps = await new SdClient(baseUrl).capabilities().catch(() => null);
  if (!caps?.generation_model_selection) {
    await stopIsolated(rec).catch(() => {});
    ctx.store.dropEngine(engineKey);
    throw new StartError(`${rt.binaryPath} does not support per-request model selection (generation_model_selection)`);
  }
  return inst;
}
