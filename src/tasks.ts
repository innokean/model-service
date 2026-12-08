import { randomInt, randomUUID } from "node:crypto";
import { readdirSync, rmSync, statfsSync, statSync } from "node:fs";
import { join } from "node:path";
import { SHA, sha256, type Blobs } from "./blobs.ts";
import { LoraRequestError, validateLoraSelection } from "./config/loader.ts";
import type { Cls, EnabledCli, EnabledSdRecipe, LoraSelection, ResolvedConfig, SdRuntimeSpec } from "./config/types.ts";
import { EngineHungError, type EngineManager } from "./engines/adapter.ts";
import { CliInputError, validateCliInputs } from "./engines/cli.ts";
import { SdClient } from "./engines/sd.ts";
import type { Log } from "./log.ts";
import { RejectedError, type Lease, type Scheduler, type TaskHandle } from "./scheduler/index.ts";
import type { DurableTaskRow, Store } from "./store.ts";

/**
 * Durable single-step async task runner (/api/tasks):
 * - kind: "sd"  — renders 1..16 images on an enabled sd-recipe via sd-server (stores raw PNG
 *                 blobs directly with zero redundant PNG re-encoding, grouped by recipe via groupKey).
 * - kind: "cli" — runs an enabled one-shot CLI recipe with direct read-only blob paths on disk.
 *
 * Replay-safe: idempotencyKey scoped by X-Client-Id; seeds resolved before SQLite insert;
 * blob outputs persisted before SQLite commit and before releasing the engine lease.
 */

export class TaskError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

/** sd-server addresses adapters relative to `loras/`, so strip the category from the link id. */
export function sdLoraPath(entry: EnabledSdRecipe, loraId: string): string {
  return entry.loras[loraId]!.modelId!.replace(/^loras\//, "");
}

export interface SdTaskBody {
  kind: "sd";
  idempotencyKey: string;
  recipe: string;
  prompt: string;
  width: number;
  height: number;
  n?: number;
  seed?: number;
  initImage?: string;
  strength?: number;
  references?: string[];
  sample?: Record<string, unknown>;
  /** Adapters by recipe `loras` id; strengths are filled in at submit so a replay renders the same image. */
  lora?: LoraSelection[];
  priority?: "interactive" | "batch";
  sessionId?: string;
  label?: string;
  deadlineMs?: number;
}

export interface CliTaskBody {
  kind: "cli";
  idempotencyKey: string;
  recipe: string;
  inputs: Record<string, unknown>;
  priority?: "interactive" | "batch";
  sessionId?: string;
  label?: string;
}

export type TaskBody = SdTaskBody | CliTaskBody;

interface RunningTask {
  cancelled: boolean;
  handle?: TaskHandle;
  ac: AbortController;
  sdJobs: Map<string, SdClient>;
  done: Promise<void>;
}

function mergeSample(base: Record<string, unknown>, overrides: Record<string, unknown> | undefined): Record<string, unknown> {
  const out = structuredClone(base) as Record<string, unknown> & { guidance?: Record<string, unknown> };
  if (!overrides) return out;
  const { txt_cfg, img_cfg, distilled_guidance, guidance: ovGuidance, ...rest } = overrides as Record<string, unknown> & {
    guidance?: Record<string, unknown>;
  };
  const guidance = {
    ...(out.guidance ?? {}),
    ...(ovGuidance && typeof ovGuidance === "object" ? ovGuidance : {}),
    ...(txt_cfg !== undefined ? { txt_cfg } : {}),
    ...(img_cfg !== undefined ? { img_cfg } : {}),
    ...(distilled_guidance !== undefined ? { distilled_guidance } : {}),
  };
  return { ...out, ...rest, ...(Object.keys(guidance).length ? { guidance } : {}) };
}

function hungOf(err: unknown): { failed: true; hung?: string } {
  const e = err as Error;
  if (e instanceof EngineHungError) return { failed: true, hung: e.message };
  if (e?.name === "TimeoutError") return { failed: true, hung: `no answer from engine: ${e.message}` };
  return { failed: true };
}

export class Tasks {
  private cfg: ResolvedConfig;
  private readonly store: Store;
  private readonly blobs: Blobs;
  private readonly engines: EngineManager;
  private readonly scheduler: Scheduler;
  private readonly log: Log;
  private readonly unavailable: Map<string, string>;
  private readonly maxAttempts: number;
  private readonly running = new Map<string, RunningTask>();
  private stopping = false;

  constructor(
    cfg: ResolvedConfig,
    store: Store,
    blobs: Blobs,
    engines: EngineManager,
    scheduler: Scheduler,
    log: Log,
    unavailable: Map<string, string>,
    maxAttempts = 2,
  ) {
    this.cfg = cfg;
    this.store = store;
    this.blobs = blobs;
    this.engines = engines;
    this.scheduler = scheduler;
    this.log = log;
    this.unavailable = unavailable;
    this.maxAttempts = maxAttempts;
  }

  validate(raw: unknown): TaskBody {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw new TaskError(400, "task body must be a JSON object");
    const o = raw as Record<string, unknown>;
    const idem = o.idempotencyKey;
    if (typeof idem !== "string" || !idem.trim() || idem.length > 200) throw new TaskError(400, "idempotencyKey must be a 1–200 char string");
    const priority = o.priority ?? "interactive";
    if (priority !== "interactive" && priority !== "batch") throw new TaskError(400, 'priority must be "interactive" or "batch"');

    if (o.kind === "sd") {
      if (typeof o.recipe !== "string") throw new TaskError(400, "sd task requires recipe string");
      const entry = this.cfg.enabled[o.recipe];
      if (!entry || entry.adapter !== "sd-recipe") {
        const valid = Object.values(this.cfg.enabled).filter((e) => e.adapter === "sd-recipe").map((e) => e.id);
        throw new TaskError(400, `unknown sd recipe "${o.recipe}"; valid: ${valid.join(", ") || "none"}`);
      }
      const why = this.unavailable.get(entry.id) ?? this.unavailable.get(`runtime:${entry.runtime}`);
      if (why) throw new TaskError(503, `recipe "${entry.id}" is unavailable: ${why}`);
      if (typeof o.prompt !== "string" || !o.prompt.trim()) throw new TaskError(400, "sd task requires non-empty prompt");
      if (typeof o.width !== "number" || !Number.isInteger(o.width) || o.width < 64) throw new TaskError(400, "width must be an integer >= 64");
      if (typeof o.height !== "number" || !Number.isInteger(o.height) || o.height < 64) throw new TaskError(400, "height must be an integer >= 64");
      if (o.width * o.height > entry.limits.maxPixels) {
        throw new TaskError(400, `${o.width}x${o.height} exceeds ${entry.id} limit of ${entry.limits.maxPixels} pixels`);
      }
      const n = o.n ?? 1;
      if (typeof n !== "number" || !Number.isInteger(n) || n < 1 || n > 16) throw new TaskError(400, "n must be an integer 1–16");
      const refs = o.references ?? [];
      if (!Array.isArray(refs) || refs.some((r) => typeof r !== "string" || !SHA.test(r))) {
        throw new TaskError(400, "references must be an array of sha256 blob ids");
      }
      if (o.initImage !== undefined && (typeof o.initImage !== "string" || !SHA.test(o.initImage))) {
        throw new TaskError(400, "initImage must be a sha256 blob id");
      }
      const totalImages = new Set([...refs, ...(o.initImage ? [o.initImage] : [])]).size;
      if (totalImages > entry.limits.maxInputImages) {
        throw new TaskError(400, `${totalImages} input images exceed ${entry.id} limit of ${entry.limits.maxInputImages}`);
      }
      for (const b of [...refs, ...(o.initImage ? [o.initImage] : [])]) {
        if (!this.blobs.has(b)) throw new TaskError(400, `blob ${b} has not been uploaded`);
      }
      let lora: LoraSelection[] | null;
      try {
        lora = validateLoraSelection(entry, o.lora, this.unavailable);
      } catch (e) {
        if (e instanceof LoraRequestError) throw new TaskError(400, e.message);
        throw e;
      }
      return {
        kind: "sd",
        idempotencyKey: idem,
        recipe: o.recipe,
        prompt: o.prompt,
        width: o.width,
        height: o.height,
        n,
        ...(typeof o.seed === "number" && Number.isInteger(o.seed) ? { seed: o.seed } : {}),
        ...(typeof o.initImage === "string" ? { initImage: o.initImage } : {}),
        ...(typeof o.strength === "number" ? { strength: o.strength } : {}),
        ...(refs.length ? { references: refs as string[] } : {}),
        ...(o.sample && typeof o.sample === "object" && !Array.isArray(o.sample) ? { sample: o.sample as Record<string, unknown> } : {}),
        ...(lora ? { lora } : {}),
        priority,
        ...(typeof o.sessionId === "string" ? { sessionId: o.sessionId } : {}),
        ...(typeof o.label === "string" ? { label: o.label } : {}),
        ...(typeof o.deadlineMs === "number" && Number.isInteger(o.deadlineMs) ? { deadlineMs: o.deadlineMs } : {}),
      };
    }

    if (o.kind === "cli") {
      if (typeof o.recipe !== "string") throw new TaskError(400, "cli task requires recipe string");
      const entry = this.cfg.enabled[o.recipe];
      if (!entry || entry.adapter !== "cli") {
        const valid = Object.values(this.cfg.enabled).filter((e) => e.adapter === "cli").map((e) => e.id);
        throw new TaskError(400, `unknown cli recipe "${o.recipe}"; valid: ${valid.join(", ") || "none"}`);
      }
      const why = this.unavailable.get(entry.id);
      if (why) throw new TaskError(503, `cli recipe "${entry.id}" is unavailable: ${why}`);
      const inputs = (o.inputs ?? {}) as Record<string, unknown>;
      if (typeof inputs !== "object" || Array.isArray(inputs)) throw new TaskError(400, "inputs must be an object");
      try {
        validateCliInputs(
          entry.inputs,
          inputs,
          (sha) => this.blobs.has(sha),
          (sha) => this.blobs.path(sha),
        );
      } catch (e) {
        throw new TaskError(400, e instanceof CliInputError ? e.message : String(e));
      }
      return {
        kind: "cli",
        idempotencyKey: idem,
        recipe: o.recipe,
        inputs,
        priority,
        ...(typeof o.sessionId === "string" ? { sessionId: o.sessionId } : {}),
        ...(typeof o.label === "string" ? { label: o.label } : {}),
      };
    }

    throw new TaskError(400, `unsupported task kind "${String(o.kind)}"; expected "sd" or "cli"`);
  }

  /** Online reload: new submissions validate against `next`; a running task keeps the entry it started with. */
  applyConfig(next: ResolvedConfig) {
    this.cfg = next;
  }

  check(raw: unknown): Record<string, unknown> {
    const body = this.validate(raw);
    return {
      ok: true,
      kind: body.kind,
      recipe: body.recipe,
      ...(body.kind === "sd" ? { renders: body.n ?? 1 } : {}),
    };
  }

  async submit(client: string, raw: unknown): Promise<{ status: number; task: Record<string, unknown> }> {
    const body = structuredClone(this.validate(raw));
    this.scheduler.checkClient(client, body.kind === "sd" ? `runtime:${(this.cfg.enabled[body.recipe] as EnabledSdRecipe).runtime}` : `cli:${body.recipe}`);
    const bodyHash = sha256(Buffer.from(JSON.stringify(raw)));
    const existing = this.store.taskByKey(client, body.idempotencyKey);
    if (existing) {
      if (existing.bodyHash !== bodyHash) {
        throw new TaskError(409, `idempotencyKey "${body.idempotencyKey}" was used for a different task (${existing.id})`);
      }
      return { status: 200, task: this.summary(existing) };
    }
    if (this.running.size >= this.cfg.policy.limits.maxQueuedTasks) {
      throw new TaskError(503, `${this.running.size} tasks queued/running; limit is ${this.cfg.policy.limits.maxQueuedTasks}`);
    }
    const free = statfsSync(this.cfg.dataRoot);
    const freeMiB = (free.bavail * free.bsize) / 2 ** 20;
    if (freeMiB < this.cfg.policy.limits.diskFloorMiB) {
      throw new TaskError(503, `${Math.round(freeMiB)} MiB free under ${this.cfg.dataRoot}, below ${this.cfg.policy.limits.diskFloorMiB} MiB floor`);
    }
    if (body.kind === "sd" && body.seed === undefined) body.seed = randomInt(0, 2 ** 32);
    const id = randomUUID();
    this.store.insertTask({ id, client, idem: body.idempotencyKey, bodyHash, body, createdAt: Date.now() });
    this.log("task.accepted", { task: id, client, kind: body.kind, recipe: body.recipe });
    this.start(id, client, body);
    return { status: 202, task: this.summary(this.store.task(id)!) };
  }

  async resumeAll() {
    for (const row of this.store.unfinishedTasks()) {
      try {
        const body = this.validate(row.body);
        this.log("task.resumed", { task: row.id });
        this.start(row.id, row.client, body);
      } catch (e) {
        this.store.setTask(row.id, "failed", null, `could not resume: ${(e as Error).message}`);
      }
    }
  }

  get(id: string): Record<string, unknown> | undefined {
    const row = this.store.task(id);
    return row && this.summary(row);
  }

  async wait(id: string, timeoutMs: number): Promise<Record<string, unknown> | undefined> {
    const r = this.running.get(id);
    if (r) {
      let timer: NodeJS.Timeout | undefined;
      await Promise.race([r.done, new Promise<void>((res) => (timer = setTimeout(res, timeoutMs)))]);
      clearTimeout(timer);
    }
    return this.get(id);
  }

  cancel(id: string): boolean {
    const r = this.running.get(id);
    if (!r) return false;
    r.cancelled = true;
    r.ac.abort(new Error("task cancelled"));
    r.handle?.cancel("task cancelled");
    for (const [sdJob, sd] of r.sdJobs) void sd.cancel(sdJob).catch(() => {});
    return true;
  }

  cancelClient(client: string): string[] {
    const ids = [...this.running.keys()].filter((id) => this.store.task(id)?.client === client);
    for (const id of ids) this.cancel(id);
    return ids;
  }

  ack(id: string): boolean {
    const row = this.store.task(id);
    if (!row || this.running.has(id)) return false;
    this.store.deleteTask(id);
    return true;
  }

  gc(now = Date.now()) {
    const cutoff = now - this.cfg.policy.limits.retentionDays * 86_400_000;
    for (const row of this.store.finishedBefore(cutoff)) this.store.deleteTask(row.id);
    const referenced = new Set<string>();
    for (const row of [...this.store.unfinishedTasks(), ...this.store.finishedBefore(Number.MAX_SAFE_INTEGER)]) {
      for (const m of JSON.stringify([row.body, row.result]).matchAll(/[0-9a-f]{64}/g)) referenced.add(m[0]);
    }
    let removed = 0;
    for (const dir of readdirSync(this.blobs.dir)) {
      for (const f of readdirSync(join(this.blobs.dir, dir))) {
        const p = join(this.blobs.dir, dir, f);
        if (!referenced.has(f) && statSync(p).mtimeMs < cutoff) {
          rmSync(p, { force: true });
          removed++;
        }
      }
    }
    if (removed) this.log("gc.blobs", { removed });
  }

  async shutdown() {
    this.stopping = true;
    await this.scheduler.shutdown();
    let timer: NodeJS.Timeout | undefined;
    await Promise.race([Promise.all([...this.running.values()].map((r) => r.done)), new Promise<void>((res) => (timer = setTimeout(res, 10_000)))]);
    clearTimeout(timer);
  }

  activeCount(): number {
    return this.running.size;
  }

  private summary(row: DurableTaskRow): Record<string, unknown> {
    return {
      id: row.id,
      state: row.state,
      client: row.client,
      kind: (row.body as TaskBody).kind,
      recipe: (row.body as TaskBody).recipe,
      label: (row.body as TaskBody).label,
      createdAt: row.createdAt,
      finishedAt: row.finishedAt,
      error: row.error,
      result: row.result,
    };
  }

  private start(id: string, client: string, body: TaskBody) {
    const r: RunningTask = { cancelled: false, ac: new AbortController(), sdJobs: new Map(), done: Promise.resolve() };
    this.running.set(id, r);
    r.done = this.run(id, client, body, r)
      .catch((e: unknown) => {
        if (this.stopping) return;
        const msg = String((e as Error).message ?? e);
        this.store.setTask(id, r.cancelled ? "cancelled" : "failed", null, msg);
        this.log("task.failed", { task: id, error: msg });
      })
      .finally(() => this.running.delete(id));
  }

  private async run(id: string, client: string, body: TaskBody, r: RunningTask) {
    if (body.kind === "sd") {
      await this.runSd(id, client, body, r);
    } else {
      await this.runCli(id, client, body, r);
    }
  }

  private async runSd(id: string, client: string, body: SdTaskBody, r: RunningTask) {
    const entry = this.cfg.enabled[body.recipe] as EnabledSdRecipe;
    const rt = this.cfg.runtimes[entry.runtime] as SdRuntimeSpec;
    const cls: Cls = body.priority ?? "interactive";
    const sample = mergeSample(entry.sample, body.sample);
    const n = body.n ?? 1;
    const baseSeed = body.seed ?? 0;

    for (;;) {
      let lease: Lease;
      try {
        r.handle = this.scheduler.enqueue({
          key: `runtime:${entry.runtime}`,
          groupKey: entry.id,
          cls,
          jobId: id,
          sessionId: body.sessionId,
          client,
          label: body.label ?? `sd ${entry.id}`,
        });
        lease = await r.handle.granted;
      } catch (err) {
        if (this.stopping) return;
        throw err;
      }
      const attempt = this.store.beginAttempt(id);
      try {
        if (attempt > this.maxAttempts) throw new Error(`attempts exhausted (${this.maxAttempts})`);
        const sd = new SdClient(lease.instance!.baseUrl);
        const refs = (body.references ?? []).map((sha) => this.blobs.read(sha).toString("base64"));
        const initB64 = body.initImage ? this.blobs.read(body.initImage).toString("base64") : undefined;
        const images: { seed: number; blob: string; renderMs: number }[] = [];

        for (let i = 0; i < n; i++) {
          if (r.cancelled) throw new Error("cancelled");
          const seed = (baseSeed + i) % 2 ** 32;
          const t0 = Date.now();
          const job0 = await sd.submit({
            prompt: body.prompt,
            width: body.width,
            height: body.height,
            seed,
            batch_count: 1,
            output_format: "png",
            sample_params: sample,
            ...(initB64 ? { init_image: initB64, ...(body.strength !== undefined ? { strength: body.strength } : {}) } : {}),
            ...(refs.length ? { ref_images: refs } : {}),
            model: { recipe: entry.sdRecipe, models: entry.models },
            ...(body.lora?.length ? { lora: body.lora.map((l) => ({ path: sdLoraPath(entry, l.id), multiplier: l.strength })) } : {}),
          });
          r.sdJobs.set(job0.id, sd);
          const timeout = Math.min(body.deadlineMs ?? rt.renderTimeoutMs, rt.renderTimeoutMs);
          const job = await sd.wait(job0.id, Date.now() + timeout, Math.min(15_000, timeout)).finally(() => r.sdJobs.delete(job0.id));
          if (job.status === "cancelled" || r.cancelled) throw new Error("cancelled");
          if (job.status !== "completed" || !job.result?.images?.[0]) throw new Error(job.error?.message ?? `render ${job.status}`);
          // Publish raw PNG blob directly without redundant decode/re-encode
          const pngBytes = Buffer.from(job.result.images[0].b64_json, "base64");
          const blob = this.blobs.put(pngBytes);
          images.push({ seed, blob, renderMs: Date.now() - t0 });
        }

        // Persist completion BEFORE releasing the engine lease (replay-safe invariant)
        this.store.setTask(id, "committed", { recipe: entry.id, width: body.width, height: body.height, sample, images });
        lease.release();
        this.log("task.committed", { task: id, kind: "sd", recipe: entry.id, images: images.length });
        return;
      } catch (err) {
        lease.release(hungOf(err));
        if (r.cancelled || this.stopping || attempt >= this.maxAttempts) throw err;
        this.log("task.retry", { task: id, error: String((err as Error).message ?? err) });
      }
    }
  }

  private async runCli(id: string, client: string, body: CliTaskBody, r: RunningTask) {
    const entry = this.cfg.enabled[body.recipe] as EnabledCli;
    const cls: Cls = body.priority ?? "interactive";
    let lease: Lease;
    try {
      r.handle = this.scheduler.enqueue({
        key: `cli:${entry.id}`,
        cls,
        jobId: id,
        sessionId: body.sessionId,
        client,
        label: body.label ?? `cli ${entry.id}`,
      });
      lease = await r.handle.granted;
    } catch (err) {
      if (this.stopping) return;
      throw err;
    }
    this.store.beginAttempt(id);
    try {
      const res = await this.engines.runCli(entry.id, body.inputs, r.ac.signal);
      this.store.setTask(id, "committed", { recipe: entry.id, outputs: res.outputs, durationMs: res.durationMs });
      lease.release();
      this.log("task.committed", { task: id, kind: "cli", recipe: entry.id, durationMs: res.durationMs });
    } catch (err) {
      lease.release({ failed: true });
      throw err;
    }
  }
}
