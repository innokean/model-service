import { randomUUID } from "node:crypto";
import type { IncomingMessage, ServerResponse } from "node:http";
import type { Blobs } from "./blobs.ts";
import { canServeImages, LoraRequestError, loraView, validateLoraSelection } from "./config/loader.ts";
import type { EnabledSdRecipe, LoraSelection, ResolvedConfig, SdRuntimeSpec } from "./config/types.ts";
import type { Log } from "./log.ts";
import { RejectedError } from "./scheduler/index.ts";
import type { Tasks } from "./tasks.ts";

/**
 * OpenAI-compatible image generation endpoint (POST /v1/images/generations).
 * Thin synchronous wrapper over the durable Tasks pipeline (kind: "sd"), reusing
 * scheduler leases, GPU swaps, retries, and content-addressed blob storage.
 */

type Json = Record<string, unknown>;

export interface ParsedImageRequest {
  publicId: string;
  entry: EnabledSdRecipe;
  prompt: string;
  n: number;
  width: number;
  height: number;
  responseFormat: "b64_json" | "url";
  seed?: number;
  lora?: LoraSelection[];
}

export function parseImageGenerationRequest(
  body: Json,
  cfg: ResolvedConfig,
  unavailable: Map<string, string>,
): ParsedImageRequest {
  const table = cfg.endpoints.openai.images;
  const ids = Object.keys(table);
  const publicId = body.model === undefined || body.model === null || body.model === "" ? ids[0] : String(body.model);
  const entryId = publicId === undefined ? undefined : table[publicId];
  if (!publicId || !entryId) {
    throw new RejectedError(
      404,
      ids.length
        ? `image model "${String(body.model)}" not found; available: ${ids.join(", ")}`
        : "no image model is configured in endpoints.openai.images",
    );
  }

  const rawEntry = Object.hasOwn(cfg.enabled, entryId) ? cfg.enabled[entryId] : undefined;
  if (!canServeImages(rawEntry)) {
    throw new RejectedError(
      501,
      `image model "${publicId}" targets adapter "${rawEntry?.adapter ?? "unknown"}"; /v1/images/generations currently supports sd-recipe targets only`,
    );
  }
  const entry = rawEntry;

  const why = unavailable.get(entry.id) ?? unavailable.get(`runtime:${entry.runtime}`);
  if (why) throw new RejectedError(503, `image model "${publicId}" is unavailable: ${why}`);

  if (body.stream === true) throw new RejectedError(400, "stream is not supported on /v1/images/generations");
  if (body.partial_images !== undefined) throw new RejectedError(400, "partial_images is not supported on /v1/images/generations");
  if (body.output_format !== undefined && body.output_format !== null && body.output_format !== "png") {
    throw new RejectedError(400, `output_format "${String(body.output_format)}" is not supported; only "png" is produced`);
  }

  const prompt = typeof body.prompt === "string" ? body.prompt.trim() : "";
  if (!prompt) throw new RejectedError(400, '"prompt" must be a non-empty string');

  const n = body.n === undefined || body.n === null ? 1 : body.n;
  if (typeof n !== "number" || !Number.isInteger(n) || n < 1 || n > 16) {
    throw new RejectedError(400, '"n" must be an integer from 1 to 16');
  }

  const rf = body.response_format === undefined || body.response_format === null ? "b64_json" : body.response_format;
  if (rf !== "b64_json" && rf !== "url") {
    throw new RejectedError(400, `response_format "${String(rf)}" must be "b64_json" or "url"`);
  }

  let width: number;
  let height: number;
  const sizeRaw = body.size === undefined || body.size === null || body.size === "" ? "auto" : body.size;
  if (typeof sizeRaw !== "string") throw new RejectedError(400, '"size" must be "auto" or "<width>x<height>"');
  if (sizeRaw === "auto") {
    const side = entry.limits.maxPixels >= 1024 * 1024 ? 1024 : Math.max(64, Math.floor(Math.sqrt(entry.limits.maxPixels) / 64) * 64);
    width = side;
    height = side;
  } else {
    const m = /^(\d+)x(\d+)$/i.exec(sizeRaw.trim());
    if (!m) throw new RejectedError(400, `size "${sizeRaw}" must be "auto" or "<width>x<height>"`);
    width = Number(m[1]);
    height = Number(m[2]);
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 64 || height < 64) {
      throw new RejectedError(400, `size "${sizeRaw}": width and height must be integers >= 64`);
    }
    if (width * height > entry.limits.maxPixels) {
      throw new RejectedError(400, `size "${sizeRaw}" (${width * height} px) exceeds ${publicId} limit of ${entry.limits.maxPixels} pixels`);
    }
  }

  let seed: number | undefined;
  if (body.seed !== undefined && body.seed !== null) {
    if (typeof body.seed !== "number" || !Number.isInteger(body.seed)) {
      throw new RejectedError(400, '"seed" must be an integer');
    }
    seed = body.seed;
  }

  let lora: LoraSelection[] | null;
  try {
    lora = validateLoraSelection(entry, body.lora, unavailable);
  } catch (e) {
    if (e instanceof LoraRequestError) throw new RejectedError(400, e.message);
    throw e;
  }

  return { publicId, entry, prompt, n, width, height, responseFormat: rf, ...(seed !== undefined ? { seed } : {}), ...(lora ? { lora } : {}) };
}

export class Images {
  private cfg: ResolvedConfig;
  private readonly tasks: Tasks;
  private readonly blobs: Blobs;
  private readonly unavailable: Map<string, string>;
  private readonly log: Log;

  constructor(cfg: ResolvedConfig, tasks: Tasks, blobs: Blobs, unavailable: Map<string, string>, log: Log) {
    this.cfg = cfg;
    this.tasks = tasks;
    this.blobs = blobs;
    this.unavailable = unavailable;
    this.log = log;
  }

  applyConfig(next: ResolvedConfig) {
    this.cfg = next;
  }

  models(): Json[] {
    return Object.entries(this.cfg.endpoints.openai.images).map(([publicId, entryId]) => {
      const e = this.cfg.enabled[entryId];
      const sd = e?.adapter === "sd-recipe" ? (e as EnabledSdRecipe) : undefined;
      const why = this.unavailable.get(entryId) ?? (sd ? this.unavailable.get(`runtime:${sd.runtime}`) : undefined);
      return {
        id: publicId,
        object: "model",
        created: 0,
        owned_by: "model-service",
        capabilities: ["image_generation"],
        ...(sd ? { max_pixels: sd.limits.maxPixels, modes: sd.modes, loras: loraView(sd, this.unavailable) } : {}),
        available: !why,
        ...(why ? { reason: why } : {}),
      };
    });
  }

  async generate(req: IncomingMessage, res: ServerResponse, body: Json, client: string): Promise<void> {
    const parsed = parseImageGenerationRequest(body, this.cfg, this.unavailable);

    const idemHeader = req.headers["idempotency-key"];
    let idempotencyKey: string;
    if (typeof idemHeader === "string" && idemHeader.trim()) {
      if (idemHeader.length > 180) throw new RejectedError(400, "Idempotency-Key must be at most 180 characters");
      idempotencyKey = `openai-images:${idemHeader.trim()}`;
    } else {
      idempotencyKey = `openai-images:${randomUUID()}`;
    }

    const rt = this.cfg.runtimes[parsed.entry.runtime] as SdRuntimeSpec;
    const submitted = await this.tasks.submit(
      client,
      {
        kind: "sd",
        idempotencyKey,
        recipe: parsed.entry.id,
        prompt: parsed.prompt,
        width: parsed.width,
        height: parsed.height,
        n: parsed.n,
        ...(parsed.seed !== undefined ? { seed: parsed.seed } : {}),
        ...(parsed.lora ? { lora: parsed.lora } : {}),
        priority: "interactive",
        label: `openai image ${parsed.publicId}`,
      },
      { allowRetryCancelled: true },
    );

    const taskId = String(submitted.task.id);
    const ownsTask = submitted.status === 202;
    let closed = false;
    const onClose = () => {
      if (!res.writableEnded) {
        closed = true;
        // Only cancel if this request created the task; an attached replay must not cancel another caller.
        if (ownsTask) this.tasks.cancel(taskId);
      }
    };
    res.on("close", onClose);

    const t0 = Date.now();
    const maxWaitMs =
      rt.readyTimeoutMs +
      rt.renderTimeoutMs * parsed.n +
      this.cfg.policy.timeouts.drainTimeoutMs +
      15_000;
    const deadline = t0 + maxWaitMs;

    try {
      let task = submitted.task;
      while (task.state === "accepted" || task.state === "running") {
        const remaining = deadline - Date.now();
        if (remaining <= 0) {
          this.tasks.cancel(taskId);
          throw new RejectedError(504, `image generation timed out after ${Math.round(maxWaitMs / 1000)}s (task ${taskId})`);
        }
        const next = await this.tasks.wait(taskId, Math.min(remaining, 30_000));
        if (!next) throw new RejectedError(500, `image task ${taskId} disappeared`);
        task = next;
        if (closed) return;
      }

      if (task.state === "cancelled") {
        if (closed || res.destroyed) return;
        throw new RejectedError(499, `image generation was cancelled (task ${taskId})`);
      }
      if (task.state !== "committed") {
        throw new RejectedError(500, `image generation failed (task ${taskId}): ${String(task.error ?? task.state)}`);
      }

      const result = task.result as { images?: { blob: string; seed: number }[] } | null;
      const images = result?.images ?? [];
      const host = req.headers.host ?? `${this.cfg.listen.host}:${this.cfg.listen.port}`;
      const data = images.map((img) =>
        parsed.responseFormat === "url"
          ? { url: `http://${host}/api/blobs/${img.blob}` }
          : { b64_json: this.blobs.read(img.blob).toString("base64") },
      );

      this.log("images.generated", {
        model: parsed.publicId,
        recipe: parsed.entry.id,
        task: taskId,
        n: data.length,
        size: `${parsed.width}x${parsed.height}`,
        format: parsed.responseFormat,
        ms: Date.now() - t0,
      });

      res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
      res.end(JSON.stringify({ created: Math.floor(Date.now() / 1000), data }));
    } finally {
      res.off("close", onClose);
    }
  }
}
