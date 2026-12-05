import { createHash } from "node:crypto";
import type { IncomingMessage, ServerResponse } from "node:http";
import { advertisedContext, routerLane } from "./config/loader.ts";
import type { Cls, EnabledHttp, EnabledLlama, EnabledLlamaRouterModel, ResolvedConfig } from "./config/types.ts";
import { clientForRouter } from "./engines/llama-router.ts";
import type { Log } from "./log.ts";
import { normalizeChat } from "./normalize.ts";
import { RejectedError, type Lease, type Scheduler } from "./scheduler/index.ts";

type Json = Record<string, unknown>;

/** Write a chunk waiting for drain; returns false if the client stops reading within `ms` or closes. */
export async function writeDrained(res: ServerResponse, chunk: Uint8Array | string, ms: number): Promise<boolean> {
  if (res.destroyed) return false;
  if (res.write(chunk)) return true;
  return new Promise((resolve) => {
    const done = (ok: boolean) => {
      clearTimeout(t);
      res.off("drain", onDrain);
      res.off("close", onClose);
      resolve(ok);
    };
    const onDrain = () => done(true);
    const onClose = () => done(false);
    const t = setTimeout(() => done(false), ms);
    res.on("drain", onDrain);
    res.on("close", onClose);
  });
}

/** Slot 0 ownership per llama entry with routing="tools-on-0". */
class SlotBook {
  owner: string | null = null;
  private readonly counts = new Map<string, number>();

  pick(session: string, hasTools: boolean, slots: number): { lane: string; claimed: boolean } {
    if (slots < 2) return { lane: "0", claimed: false };
    if (!hasTools) return { lane: "1", claimed: false };
    const n = (this.counts.get(session) ?? 0) + 1;
    this.counts.set(session, n);
    if (this.counts.size > 1000) this.counts.delete(this.counts.keys().next().value!);
    if (this.owner === session) return { lane: "0", claimed: false };
    if (this.owner === null || n === 2) {
      this.owner = session;
      return { lane: "0", claimed: true };
    }
    return { lane: "1", claimed: false };
  }
}

export function sessionOf(headers: IncomingMessage["headers"], body: Json): string {
  const h = headers["x-session-id"];
  if (typeof h === "string" && h) return h;
  const msgs = Array.isArray(body.messages) ? (body.messages as Json[]) : [];
  const sys = msgs.find((m) => m.role === "system" || m.role === "developer");
  const user = msgs.find((m) => m.role === "user");
  return "h:" + createHash("sha256").update(JSON.stringify([sys?.content ?? null, user?.content ?? null])).digest("hex").slice(0, 16);
}

/** Extract priority class from X-Priority header, body.priority, or model suffix (`model:batch`). */
export function parsePriorityAndModel(
  headers: IncomingMessage["headers"],
  body: Json,
  knownModels: Set<string>,
): { model: string; cls: Cls } {
  let model = typeof body.model === "string" ? body.model : "";
  let cls: Cls = "chat";

  const hdr = typeof headers["x-priority"] === "string" ? headers["x-priority"].trim().toLowerCase() : "";
  const bodyPrio = typeof body.priority === "string" ? body.priority.trim().toLowerCase() : "";
  const rawPrio = hdr || bodyPrio;
  if (rawPrio === "chat" || rawPrio === "interactive" || rawPrio === "batch") cls = rawPrio;

  if (!knownModels.has(model)) {
    const m = /^(.+):(chat|interactive|batch)$/.exec(model);
    if (m && knownModels.has(m[1]!)) {
      model = m[1]!;
      if (!rawPrio) cls = m[2] as Cls;
    }
  }
  return { model, cls };
}

export function openAiError(status: number, message: string, extra: Json = {}): Json {
  const type = typeof extra.type === "string" ? extra.type : status === 404 ? "invalid_request_error" : status >= 500 ? "server_error" : "invalid_request_error";
  const { type: _ignored, ...rest } = extra;
  return { error: { code: status, message, type, ...rest } };
}

export class Gateway {
  private readonly cfg: ResolvedConfig;
  private readonly scheduler: Scheduler;
  private readonly log: Log;
  private readonly unavailable: Map<string, string>;
  private readonly books = new Map<string, SlotBook>();
  private readonly keepAliveMs: number;

  constructor(cfg: ResolvedConfig, scheduler: Scheduler, log: Log, unavailable: Map<string, string>, keepAliveMs = 10_000) {
    this.cfg = cfg;
    this.scheduler = scheduler;
    this.log = log;
    this.unavailable = unavailable;
    this.keepAliveMs = keepAliveMs;
    for (const e of Object.values(cfg.enabled)) {
      if (e.adapter === "llama") this.books.set(e.id, new SlotBook());
    }
  }

  models(): Json {
    const data: Json[] = [];
    for (const [publicId, entryId] of Object.entries(this.cfg.endpoints.openai.chat)) {
      const e = this.cfg.enabled[entryId]!;
      const why = this.unavailable.get(e.id);
      if (e.adapter === "llama") {
        data.push({
          id: publicId,
          object: "model",
          created: 0,
          owned_by: "model-service",
          name: e.name,
          context_length: advertisedContext(e),
          input_modalities: e.input,
          tools: e.tools,
          thinking: e.thinking ? { switch: "chat_template_kwargs.enable_thinking", defaultBudgetTokens: e.thinking.budgetTokens } : null,
          available: !why,
          ...(why ? { reason: why } : {}),
        });
      } else if (e.adapter === "llama-router-model") {
        data.push({
          id: publicId,
          object: "model",
          created: 0,
          owned_by: "model-service",
          name: publicId,
          context_length: e.ctxSize,
          input_modalities: e.mmproj ? ["text", "image"] : ["text"],
          tools: false,
          thinking: null,
          available: !why,
          ...(why ? { reason: why } : {}),
        });
      } else {
        data.push({
          id: publicId,
          object: "model",
          created: 0,
          owned_by: "model-service",
          name: publicId,
          available: !why,
          ...(why ? { reason: why } : {}),
        });
      }
    }
    for (const [publicId, entryId] of Object.entries(this.cfg.endpoints.openai.embeddings)) {
      if (this.cfg.endpoints.openai.chat[publicId]) continue;
      const why = this.unavailable.get(entryId);
      data.push({
        id: publicId,
        object: "model",
        created: 0,
        owned_by: "model-service",
        capabilities: ["embeddings"],
        available: !why,
        ...(why ? { reason: why } : {}),
      });
    }
    return { object: "list", data };
  }

  slotOwners(): Record<string, string | null> {
    return Object.fromEntries([...this.books].map(([id, b]) => [id, b.owner]));
  }

  private resolvePrewarmHeader(headers: IncomingMessage["headers"], client: string) {
    const raw = headers["x-prewarm-target"];
    if (typeof raw !== "string" || !raw.trim()) return;
    const target = raw.trim();
    const key = this.cfg.runtimes[target]
      ? `runtime:${target}`
      : this.cfg.enabled[target] && "devices" in this.cfg.enabled[target]!
        ? `${this.cfg.enabled[target]!.adapter}:${target}`
        : target.includes(":")
          ? target
          : null;
    if (!key) return;
    try {
      this.scheduler.prewarm(key, "interactive", client);
    } catch {
      /* Prewarm is a best-effort hint. */
    }
  }

  async chat(req: IncomingMessage, res: ServerResponse, body: Json, client: string): Promise<void> {
    const send = (status: number, json: Json, headers: Record<string, string> = {}) => {
      res.writeHead(status, { "Content-Type": "application/json", ...headers });
      res.end(JSON.stringify(json));
    };
    const known = new Set(Object.keys(this.cfg.endpoints.openai.chat));
    const { model: publicId, cls } = parsePriorityAndModel(req.headers, body, known);
    const entryId = this.cfg.endpoints.openai.chat[publicId];
    if (!entryId) {
      const ids = [...known];
      return send(404, openAiError(404, `model "${String(body.model)}" not found; available: ${ids.join(", ")}`, { available: ids }));
    }
    const entry = this.cfg.enabled[entryId] as EnabledLlama | EnabledLlamaRouterModel | EnabledHttp;
    if (this.unavailable.has(entry.id)) {
      return send(503, openAiError(503, `model "${publicId}" is unavailable: ${this.unavailable.get(entry.id)}`));
    }

    const session = sessionOf(req.headers, body);
    const hasTools = Array.isArray(body.tools) && body.tools.length > 0;
    let engineKey: string;
    let lane = "0";

    if (entry.adapter === "llama") {
      engineKey = `llama:${entry.id}`;
      if (entry.slots.routing === "tools-on-0") {
        const picked = this.books.get(entry.id)!.pick(session, hasTools, entry.slots.count);
        lane = picked.lane;
        if (picked.claimed) this.log("gateway.slot0_owner", { id: entry.id, session });
      }
      if (lane === "0" && cls === "chat") this.scheduler.noteSession(session, engineKey);
    } else if (entry.adapter === "llama-router-model") {
      engineKey = `runtime:${entry.runtime}`;
      lane = routerLane(entry);
    } else {
      engineKey = `http:${entry.id}`;
    }

    const stream = body.stream === true;
    let handle;
    try {
      handle = this.scheduler.enqueue({ key: engineKey, cls, lane, client, label: `chat ${publicId} slot ${lane}` });
    } catch (e) {
      const r = e as RejectedError;
      const extra: Json = {
        ...(r.code ? { type: r.code } : {}),
        ...(r.retryAfterMs ? { retryAfterMs: r.retryAfterMs } : {}),
        ...(r.extra ?? {}),
      };
      const hdrs: Record<string, string> = r.retryAfterMs ? { "Retry-After": String(Math.ceil(r.retryAfterMs / 1000)) } : {};
      return send(r.status ?? 500, openAiError(r.status ?? 500, r.message, extra), hdrs);
    }

    // Trigger optional remote prewarm overlap once the request is admitted.
    this.resolvePrewarmHeader(req.headers, client);

    let sse = false;
    let finished = false;
    let lease: Lease | null = null;
    const ac = new AbortController();
    const startSse = () => {
      if (sse) return;
      sse = true;
      res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-cache", Connection: "keep-alive" });
    };
    const fail = (status: number, message: string, extra: Json = {}) => {
      finished = true;
      if (res.writableEnded || res.destroyed) return;
      if (!sse) return send(status, openAiError(status, message, extra));
      res.write(`data: ${JSON.stringify(openAiError(status, message, extra))}\n\n`);
      res.end();
    };
    res.on("close", () => {
      if (finished) return;
      finished = true;
      ac.abort();
      handle.cancel("client closed the request");
      lease?.release({ failed: true });
    });

    let keepAlive: NodeJS.Timeout | undefined;
    if (stream) {
      const tick = () => {
        startSse();
        res.write(": waiting for device\n\n");
        keepAlive = setTimeout(tick, this.keepAliveMs);
      };
      keepAlive = setTimeout(tick, this.keepAliveMs);
    }
    try {
      lease = await handle.granted;
    } catch (e) {
      clearTimeout(keepAlive);
      const r = e as RejectedError;
      return fail(r.status && r.status !== 499 ? r.status : 503, r.message, r.retryAfterMs ? { retryAfterMs: r.retryAfterMs } : {});
    }
    clearTimeout(keepAlive);
    if (finished) return lease.release({ failed: true });

    const inst = lease.instance!;
    let payload: Json;
    if (entry.adapter === "llama") {
      const norm = normalizeChat(body, entry, lane);
      payload = norm.payload;
      if (norm.changes.length) this.log("gateway.normalized", { model: publicId, changes: norm.changes });
      if (entry.slots.persist !== "none" && Number(lane) === entry.slots.persist.slot) {
        inst.dirtySlots?.add(entry.slots.persist.slot);
      }
    } else if (entry.adapter === "llama-router-model") {
      payload = { ...body, model: entry.id };
    } else {
      payload = { ...body };
    }

    let hung: string | undefined;
    const trip = (why: string) => {
      hung = why;
      ac.abort(new Error(why));
    };
    const deadline = setTimeout(() => trip(`no answer within chat deadline of ${this.cfg.policy.timeouts.chatDeadlineMs} ms`), this.cfg.policy.timeouts.chatDeadlineMs);
    let stall: NodeJS.Timeout | undefined;
    const alive = () => {
      clearTimeout(stall);
      if (stream) stall = setTimeout(() => trip(`nothing from engine for ${this.cfg.policy.timeouts.chatStallMs} ms`), this.cfg.policy.timeouts.chatStallMs);
    };
    alive();

    const t0 = Date.now();
    let finishReason: string | null = null;
    let timings: Json | undefined;
    try {
      if (entry.adapter === "llama-router-model") {
        await clientForRouter(this.cfg, inst).ensure(entry.id);
      }
      const upstream = await fetch(`${inst.baseUrl}/v1/chat/completions`, {
        method: "POST",
        headers: { ...inst.headers, "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: ac.signal,
      });
      if (!upstream.ok) {
        const text = await upstream.text();
        lease.release();
        let json: Json;
        try {
          json = JSON.parse(text) as Json;
        } catch {
          json = openAiError(upstream.status, text.slice(0, 500));
        }
        finished = true;
        if (!sse) return send(upstream.status, json);
        res.write(`data: ${JSON.stringify(json)}\n\n`);
        return void res.end();
      }
      if (!stream) {
        const json = (await upstream.json()) as Json;
        json.model = publicId;
        finishReason = ((json.choices as Json[] | undefined)?.[0]?.finish_reason as string | undefined) ?? null;
        timings = json.timings as Json | undefined;
        lease.release({ chat: cls === "chat" ? { toolCalls: finishReason === "tool_calls" } : undefined });
        finished = true;
        return send(200, json);
      }
      startSse();
      const reader = upstream.body!.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        alive();
        buf += decoder.decode(value, { stream: true });
        let nl: number;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl);
          buf = buf.slice(nl + 1);
          if (!(await writeDrained(res, this.rewriteLine(line, publicId, (r) => (finishReason = r), (t) => (timings = t)) + "\n", this.cfg.policy.timeouts.chatStallMs))) {
            throw new Error("the client stopped reading");
          }
        }
      }
      if (buf) res.write(this.rewriteLine(buf, publicId, (r) => (finishReason = r), (t) => (timings = t)));
      lease.release({ chat: cls === "chat" ? { toolCalls: finishReason === "tool_calls" } : undefined });
      finished = true;
      res.end();
    } catch (e) {
      const modelOpt = entry.adapter === "llama-router-model" ? { model: entry.id } : {};
      lease.release(hung ? { failed: true, hung, ...modelOpt } : { failed: true });
      if (!finished) {
        fail(503, hung ? `the engine stopped answering (${hung}); it is being restarted` : `the engine failed during the request: ${(e as Error).message}`);
      }
    } finally {
      clearTimeout(deadline);
      clearTimeout(stall);
      this.log("gateway.chat", {
        model: publicId,
        client,
        session,
        lane,
        cls,
        stream,
        finishReason,
        ms: Date.now() - t0,
        ...(timings ? { cacheN: timings.cache_n, promptN: timings.prompt_n, predictedN: timings.predicted_n } : {}),
      });
    }
  }

  async embeddings(req: IncomingMessage, res: ServerResponse, body: Json, client: string): Promise<void> {
    const known = new Set(Object.keys(this.cfg.endpoints.openai.embeddings));
    const { model: publicId, cls } = parsePriorityAndModel(req.headers, body, known);
    const entryId = this.cfg.endpoints.openai.embeddings[publicId];
    if (!entryId) {
      throw new RejectedError(404, `embedding model "${String(body.model)}" not found; available: ${[...known].join(", ")}`);
    }
    const entry = this.cfg.enabled[entryId] as EnabledLlama | EnabledLlamaRouterModel | EnabledHttp;
    if (this.unavailable.has(entry.id)) {
      throw new RejectedError(503, `embedding model "${publicId}" is unavailable: ${this.unavailable.get(entry.id)}`);
    }
    const engineKey =
      entry.adapter === "llama" ? `llama:${entry.id}` : entry.adapter === "llama-router-model" ? `runtime:${entry.runtime}` : `http:${entry.id}`;
    const lane = entry.adapter === "llama-router-model" ? routerLane(entry) : "0";
    const handle = this.scheduler.enqueue({ key: engineKey, cls: cls === "chat" ? "interactive" : cls, lane, client, label: `embed ${publicId}` });
    const lease = await handle.granted;
    const inst = lease.instance!;
    try {
      if (entry.adapter === "llama-router-model") await clientForRouter(this.cfg, inst).ensure(entry.id);
      const up = await fetch(`${inst.baseUrl}/v1/embeddings`, {
        method: "POST",
        headers: { ...inst.headers, "Content-Type": "application/json" },
        body: JSON.stringify({ ...body, ...(entry.adapter === "llama-router-model" ? { model: entry.id } : {}) }),
        signal: AbortSignal.timeout(120_000),
      });
      const text = await up.text();
      lease.release();
      res.writeHead(up.status, { "Content-Type": "application/json" });
      res.end(text);
    } catch (e) {
      lease.release({ failed: true });
      throw e;
    }
  }

  private rewriteLine(line: string, publicId: string, onFinish: (r: string) => void, onTimings: (t: Json) => void): string {
    if (!line.startsWith("data: ") || line === "data: [DONE]") return line;
    try {
      const chunk = JSON.parse(line.slice(6)) as Json;
      if ("model" in chunk) chunk.model = publicId;
      const r = (chunk.choices as Json[] | undefined)?.[0]?.finish_reason;
      if (typeof r === "string") onFinish(r);
      if (chunk.timings && typeof chunk.timings === "object") onTimings(chunk.timings as Json);
      return `data: ${JSON.stringify(chunk)}`;
    } catch {
      return line;
    }
  }
}
