import { randomInt, randomUUID } from "node:crypto";
import { readdirSync, rmSync, statfsSync, statSync } from "node:fs";
import { join } from "node:path";
import { SHA, sha256, type Blobs } from "./blobs.ts";
import { entryAvailability, LoraRequestError, validateLoraSelection } from "./config/loader.ts";
import type { Cls, EnabledCli, EnabledSdRecipe, LoraSelection, ResolvedConfig, SdRuntimeSpec } from "./config/types.ts";
import { EngineHungError, type EngineManager } from "./engines/adapter.ts";
import { CliInputError, validateCliInputs } from "./engines/cli.ts";
import { SdClient, SdError } from "./engines/sd.ts";
import type { Log } from "./log.ts";
import { RejectedError, type Lease, type Scheduler, type TaskHandle, type TaskSpec } from "./scheduler/index.ts";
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
  const spec = Object.hasOwn(entry.loras, loraId) ? entry.loras[loraId] : undefined;
  if (!spec?.modelId) {
    throw new LoraRequestError(`unknown adapter "${loraId}" for "${entry.id}"`);
  }
  return spec.modelId.replace(/^loras\//, "");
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

/** Deterministic JSON serialization with sorted object keys for idempotency hashing. */
function canonicalJson(v: unknown): string {
  if (v === null || typeof v !== "object") return JSON.stringify(v);
  if (Array.isArray(v)) return `[${v.map(canonicalJson).join(",")}]`;
  const entries = Object.entries(v as Record<string, unknown>)
    .filter(([, val]) => val !== undefined)
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  return `{${entries.map(([k, val]) => `${JSON.stringify(k)}:${canonicalJson(val)}`).join(",")}}`;
}

function abortableSleep(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const onAbort = () => {
      clearTimeout(t);
      resolve();
    };
    const t = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

function isRetryableSdError(err: unknown): boolean {
  if (err instanceof LoraRequestError || err instanceof TaskError) return false;
  if (err instanceof SdError && err.status >= 400 && err.status < 500) return false;
  return true;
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
      const avail = entryAvailability(entry, this.unavailable);
      if (!avail.available) throw new TaskError(503, `recipe "${entry.id}" is unavailable: ${avail.reason}`);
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
      const avail = entryAvailability(entry, this.unavailable);
      if (!avail.available) throw new TaskError(503, `cli recipe "${entry.id}" is unavailable: ${avail.reason}`);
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

  async submit(
    client: string,
    raw: unknown,
    opts: { allowRetryCancelled?: boolean } = {},
  ): Promise<{ status: number; task: Record<string, unknown> }> {
    const rawObj = typeof raw === "object" && raw !== null && !Array.isArray(raw) ? (raw as Record<string, unknown>) : null;
    const rawIdem = typeof rawObj?.idempotencyKey === "string" ? rawObj.idempotencyKey.trim() : "";
    const legacyHash = sha256(Buffer.from(JSON.stringify(raw)));

    // Allow exact legacy replays of an existing committed/in-flight task even if recipe files or
    // defaults changed since submission.
    const preExisting = rawIdem ? this.store.taskByKey(client, rawIdem) : undefined;
    if (
      preExisting &&
      !(preExisting.state === "cancelled" && opts.allowRetryCancelled && !this.running.has(preExisting.id)) &&
      preExisting.bodyHash === legacyHash
    ) {
      return { status: 200, task: this.summary(preExisting) };
    }

    const body = structuredClone(this.validate(raw));
    const bodyHash = sha256(Buffer.from(canonicalJson(body)));
    const existing = this.store.taskByKey(client, body.idempotencyKey);
    let replaceCancelledId: string | null = null;
    if (existing) {
      const hashMatches = existing.bodyHash === bodyHash || existing.bodyHash === legacyHash;
      if (!hashMatches) {
        throw new TaskError(409, `idempotencyKey "${body.idempotencyKey}" was used for a different task (${existing.id})`);
      }
      if (existing.state === "cancelled" && opts.allowRetryCancelled && !this.running.has(existing.id)) {
        // Defer deletion until exclusivity, queue, and disk checks pass so a rejected retry never
        // destroys the original cancelled record.
        replaceCancelledId = existing.id;
      } else {
        return { status: 200, task: this.summary(existing) };
      }
    }
    this.scheduler.checkClient(
      client,
      body.kind === "sd" ? `runtime:${(this.cfg.enabled[body.recipe] as EnabledSdRecipe).runtime}` : `cli:${body.recipe}`,
    );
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
    if (replaceCancelledId) this.store.deleteTask(replaceCancelledId);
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
      if (!/^[0-9a-f]{2}$/.test(dir)) continue;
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
    // Abort running CLI subprocesses / in-flight sd renders FIRST so their leases release promptly
    // before scheduler.shutdown() drains devices (instead of waiting out drainTimeoutMs).
    for (const r of this.running.values()) {
      r.ac.abort(new Error("model-service shutting down"));
      r.handle?.cancel("model-service shutting down");
      for (const [sdJob, sd] of r.sdJobs) void sd.cancel(sdJob).catch(() => {});
    }
    let timer: NodeJS.Timeout | undefined;
    await Promise.race([Promise.all([...this.running.values()].map((r) => r.done)), new Promise<void>((res) => (timer = setTimeout(res, 10_000)))]);
    clearTimeout(timer);
    await this.scheduler.shutdown();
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

  /**
   * Acquire a scheduler lease, retrying transient device-availability 503 rejections that carry
   * `retryAfterMs` (no structured error code such as `insufficient_vram` or `resource_busy`)
   * up to `waitDeadline`. Permanent failures (4xx, blocked, drained, pin capacity) propagate immediately.
   */
  private async acquireLease(id: string, spec: TaskSpec, r: RunningTask, waitDeadline: number): Promise<Lease | null> {
    for (;;) {
      if (this.stopping) return null;
      if (r.cancelled) throw new Error("cancelled");
      try {
        r.handle = this.scheduler.enqueue(spec);
        return await r.handle.granted;
      } catch (err) {
        if (this.stopping) return null;
        if (r.cancelled) throw new Error("cancelled");
        if (
          err instanceof RejectedError &&
          err.status === 503 &&
          err.retryAfterMs &&
          !err.code &&
          Date.now() < waitDeadline
        ) {
          const delay = Math.min(err.retryAfterMs, 15_000, Math.max(0, waitDeadline - Date.now()));
          this.log("task.lease_retry", { task: id, key: spec.key, delayMs: delay, reason: err.message });
          await abortableSleep(delay, r.ac.signal);
          continue;
        }
        throw err;
      }
    }
  }

  private async runSd(id: string, client: string, body: SdTaskBody, r: RunningTask) {
    const cls: Cls = body.priority ?? "interactive";
    const n = body.n ?? 1;
    const baseSeed = body.seed ?? 0;
    const expectedSeeds = Array.from({ length: n }, (_, i) => (baseSeed + i) % 2 ** 32);
    const waitDeadline = Date.now() + Math.min(body.deadlineMs ?? 10 * 60_000, 10 * 60_000);

    const resolveLiveSd = () => {
      const entry = this.cfg.enabled[body.recipe] as EnabledSdRecipe | undefined;
      if (!entry || entry.adapter !== "sd-recipe") {
        throw new TaskError(400, `recipe "${body.recipe}" is no longer enabled`);
      }
      const rt = this.cfg.runtimes[entry.runtime] as SdRuntimeSpec | undefined;
      if (!rt || rt.adapter !== "sd") {
        throw new TaskError(400, `runtime "${entry.runtime}" is no longer enabled`);
      }
      const avail = entryAvailability(entry, this.unavailable);
      if (!avail.available) throw new TaskError(503, `recipe "${entry.id}" is unavailable: ${avail.reason}`);
      // Validate named adapters against the live catalogue + availability while keeping submit-frozen strengths.
      const lora = body.lora?.length ? validateLoraSelection(entry, body.lora, this.unavailable) : null;
      const sample = mergeSample(entry.sample, body.sample);
      const specHash = sha256(
        Buffer.from(
          canonicalJson({
            recipe: entry.id,
            sdRecipe: entry.sdRecipe,
            models: entry.models,
            sample,
            width: body.width,
            height: body.height,
            prompt: body.prompt,
            initImage: body.initImage ?? null,
            strength: body.strength ?? null,
            references: body.references ?? null,
            lora: lora?.map((l) => ({ path: sdLoraPath(entry, l.id), strength: l.strength })) ?? null,
          }),
        ),
      );
      return { entry, rt, sample, lora, specHash };
    };

    const initial = resolveLiveSd();
    const initialSpecHash = initial.specHash;

    // Resume from any already-rendered images persisted during an earlier attempt, keyed by
    // original index and verified against expected seed + recipe specHash so missing prefix/middle
    // blobs never produce duplicate seeds and recipe edits never mix two recipes in one result.
    type CheckpointImage = { index?: number; seed: number; blob: string; renderMs: number };
    const prevResult = this.store.task(id)?.result as { specHash?: string; images?: CheckpointImage[] } | null;
    if (prevResult?.specHash && prevResult.specHash !== initialSpecHash) {
      throw new TaskError(400, `recipe "${body.recipe}" changed since earlier partial render; cannot resume mixed outputs`);
    }
    const completed = new Map<number, { index: number; seed: number; blob: string; renderMs: number }>();
    if (Array.isArray(prevResult?.images)) {
      for (const img of prevResult.images) {
        if (!img || typeof img.blob !== "string" || !this.blobs.has(img.blob)) continue;
        let idx = typeof img.index === "number" && Number.isInteger(img.index) ? img.index : -1;
        if (idx < 0 || idx >= n || expectedSeeds[idx] !== img.seed) {
          idx = expectedSeeds.indexOf(img.seed);
        }
        if (idx >= 0 && idx < n && expectedSeeds[idx] === img.seed && !completed.has(idx)) {
          completed.set(idx, { index: idx, seed: img.seed, blob: img.blob, renderMs: img.renderMs });
        }
      }
    }

    const orderedCheckpoint = () =>
      [...completed.entries()]
        .sort(([a], [b]) => a - b)
        .map(([, img]) => img);
    const finalImages = () =>
      Array.from({ length: n }, (_, i) => {
        const img = completed.get(i)!;
        return { seed: img.seed, blob: img.blob, renderMs: img.renderMs };
      });

    for (;;) {
      const pre = resolveLiveSd();
      if (completed.size > 0 && pre.specHash !== initialSpecHash) {
        throw new TaskError(400, `recipe "${body.recipe}" changed during execution; refusing to mix outputs`);
      }

      if (completed.size >= n) {
        this.store.setTask(id, "committed", {
          recipe: pre.entry.id,
          width: body.width,
          height: body.height,
          sample: pre.sample,
          images: finalImages(),
        });
        this.log("task.committed", { task: id, kind: "sd", recipe: pre.entry.id, images: n });
        return;
      }
      const priorAttempts = this.store.task(id)?.attempt ?? 0;
      if (priorAttempts >= this.maxAttempts) {
        throw new Error(`attempts exhausted (${this.maxAttempts})`);
      }

      const lease = await this.acquireLease(
        id,
        {
          key: `runtime:${pre.entry.runtime}`,
          groupKey: pre.entry.id,
          cls,
          jobId: id,
          sessionId: body.sessionId,
          client,
          label: body.label ?? `sd ${pre.entry.id}`,
        },
        r,
        waitDeadline,
      );
      if (!lease) return;

      let released = false;
      const releaseOnce = (opts?: Parameters<Lease["release"]>[0]) => {
        if (released) return;
        released = true;
        lease.release(opts);
      };
      let attemptBegan = false;
      let attempt = 0;
      try {
        // Re-validate live recipe, runtime, availability, and LoRA selections inside the protected
        // block so any reload change releases the lane cleanly without submitting a render.
        const live = resolveLiveSd();
        if (live.entry.runtime !== pre.entry.runtime) {
          throw new TaskError(400, `recipe "${body.recipe}" moved to runtime "${live.entry.runtime}" during reload`);
        }
        if (completed.size > 0 && live.specHash !== initialSpecHash) {
          throw new TaskError(400, `recipe "${body.recipe}" changed during reload; refusing to mix outputs`);
        }

        attempt = this.store.beginAttempt(id);
        attemptBegan = true;

        const sd = new SdClient(lease.instance!.baseUrl);
        const refs = (body.references ?? []).map((sha) => this.blobs.read(sha).toString("base64"));
        const initB64 = body.initImage ? this.blobs.read(body.initImage).toString("base64") : undefined;

        for (let i = 0; i < n; i++) {
          if (completed.has(i)) continue;
          if (r.cancelled) throw new Error("cancelled");
          if (this.stopping) {
            this.store.revertAttempt(id);
            attemptBegan = false;
            releaseOnce();
            return;
          }
          const seed = expectedSeeds[i]!;
          const t0 = Date.now();
          const job0 = await sd.submit({
            prompt: body.prompt,
            width: body.width,
            height: body.height,
            seed,
            batch_count: 1,
            output_format: "png",
            sample_params: live.sample,
            ...(initB64 ? { init_image: initB64, ...(body.strength !== undefined ? { strength: body.strength } : {}) } : {}),
            ...(refs.length ? { ref_images: refs } : {}),
            model: { recipe: live.entry.sdRecipe, models: live.entry.models },
            ...(live.lora?.length ? { lora: live.lora.map((l) => ({ path: sdLoraPath(live.entry, l.id), multiplier: l.strength })) } : {}),
          });
          r.sdJobs.set(job0.id, sd);
          const timeout = Math.min(body.deadlineMs ?? live.rt.renderTimeoutMs, live.rt.renderTimeoutMs);
          const job = await sd.wait(job0.id, Date.now() + timeout, Math.min(15_000, timeout)).finally(() => r.sdJobs.delete(job0.id));
          if (this.stopping) {
            this.store.revertAttempt(id);
            attemptBegan = false;
            releaseOnce();
            return;
          }
          if (job.status === "cancelled" || r.cancelled) throw new Error("cancelled");
          if (job.status !== "completed" || !job.result?.images?.[0]) throw new Error(job.error?.message ?? `render ${job.status}`);
          // Publish raw PNG blob directly without redundant decode/re-encode
          const pngBytes = Buffer.from(job.result.images[0].b64_json, "base64");
          const blob = this.blobs.put(pngBytes);
          completed.set(i, { index: i, seed, blob, renderMs: Date.now() - t0 });
          // Checkpoint partial progress keyed by index so retries/restarts render only missing seeds.
          if (completed.size < n) {
            this.store.setTask(id, "running", {
              specHash: live.specHash,
              recipe: live.entry.id,
              width: body.width,
              height: body.height,
              sample: live.sample,
              images: orderedCheckpoint(),
            });
          }
        }

        // Persist completion BEFORE releasing the engine lease (replay-safe invariant)
        this.store.setTask(id, "committed", {
          recipe: live.entry.id,
          width: body.width,
          height: body.height,
          sample: live.sample,
          images: finalImages(),
        });
        releaseOnce();
        this.log("task.committed", { task: id, kind: "sd", recipe: live.entry.id, images: n });
        return;
      } catch (err) {
        if (this.stopping) {
          if (attemptBegan) this.store.revertAttempt(id);
          releaseOnce();
          return;
        }
        releaseOnce(attemptBegan ? hungOf(err) : undefined);
        if (r.cancelled || !attemptBegan || !isRetryableSdError(err) || attempt >= this.maxAttempts) throw err;
        this.log("task.retry", { task: id, error: String((err as Error).message ?? err) });
      } finally {
        releaseOnce();
      }
    }
  }

  private async runCli(id: string, client: string, body: CliTaskBody, r: RunningTask) {
    const entry = this.cfg.enabled[body.recipe] as EnabledCli | undefined;
    if (!entry || entry.adapter !== "cli") throw new TaskError(400, `cli recipe "${body.recipe}" is no longer enabled`);
    const cls: Cls = body.priority ?? "interactive";
    const lease = await this.acquireLease(
      id,
      {
        key: `cli:${entry.id}`,
        cls,
        jobId: id,
        sessionId: body.sessionId,
        client,
        label: body.label ?? `cli ${entry.id}`,
      },
      r,
      Date.now() + 10 * 60_000,
    );
    if (!lease) return;
    let released = false;
    const releaseOnce = (opts?: Parameters<Lease["release"]>[0]) => {
      if (released) return;
      released = true;
      lease.release(opts);
    };
    let attemptBegan = false;
    try {
      const liveEntry = this.cfg.enabled[body.recipe];
      if (!liveEntry || liveEntry.adapter !== "cli") {
        throw new TaskError(400, `cli recipe "${body.recipe}" was removed during reload`);
      }
      const avail = entryAvailability(liveEntry, this.unavailable);
      if (!avail.available) throw new TaskError(503, `cli recipe "${liveEntry.id}" is unavailable: ${avail.reason}`);
      this.store.beginAttempt(id);
      attemptBegan = true;
      const res = await this.engines.runCli(liveEntry.id, body.inputs, r.ac.signal);
      this.store.setTask(id, "committed", { recipe: liveEntry.id, outputs: res.outputs, durationMs: res.durationMs });
      releaseOnce();
      this.log("task.committed", { task: id, kind: "cli", recipe: liveEntry.id, durationMs: res.durationMs });
    } catch (err) {
      if (this.stopping) {
        if (attemptBegan) this.store.revertAttempt(id);
        releaseOnce();
        return;
      }
      releaseOnce(attemptBegan ? { failed: true } : undefined);
      throw err;
    } finally {
      releaseOnce();
    }
  }
}
