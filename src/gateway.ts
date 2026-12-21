import { createHash } from "node:crypto";
import type { IncomingMessage, ServerResponse } from "node:http";
import {
  advertisedContext,
  entryAvailability,
  isBudgetedRuntime,
  listOperationBindings,
  loraIndex,
  LoraRequestError,
  loraView,
  resolveOperationBinding,
  routerLane,
  validateLoraSelection,
} from "./config/loader.ts";
import type { Cls, EnabledHttp, EnabledLlama, EnabledLlamaRouterModel, ResolvedConfig } from "./config/types.ts";
import { clientForRouter } from "./engines/llama-router.ts";
import { writeDrained } from "./http-util.ts";
import type { Log } from "./log.ts";
import { normalizeChat } from "./normalize.ts";
import { RejectedError, type Scheduler } from "./scheduler/index.ts";
import { withLease } from "./scheduler/lease.ts";

export { writeDrained };

type Json = Record<string, unknown>;

/** Scheduler grouping for router models that are swapped in and out of a shared runtime. */
function swapGroup(entry: EnabledLlama | EnabledLlamaRouterModel | EnabledHttp): { groupKey?: string } {
  return entry.adapter === "llama-router-model" && entry.residency === "swap" ? { groupKey: entry.id } : {};
}

/**
 * Rebuilds a non-streaming chat completion from llama-server's OpenAI stream chunks, so the gateway
 * can stream upstream (and watch for stalls) while the client asked for one JSON answer.
 */
export class ChatAggregate {
  error: Json | undefined;
  timings: Json | undefined;
  private head: Json | undefined;
  private usage: Json | undefined;
  private readonly choices = new Map<number, { message: Json; finishReason: string | null; toolCalls: Map<number, Json> }>();

  add(line: string): void {
    if (!line.startsWith("data: ") || line === "data: [DONE]") return;
    let chunk: Json;
    try {
      chunk = JSON.parse(line.slice(6)) as Json;
    } catch {
      return;
    }
    if (chunk.error) {
      this.error = chunk;
      return;
    }
    this.head ??= { id: chunk.id, created: chunk.created, system_fingerprint: chunk.system_fingerprint };
    if (chunk.usage && typeof chunk.usage === "object") this.usage = chunk.usage as Json;
    if (chunk.timings && typeof chunk.timings === "object") this.timings = chunk.timings as Json;
    for (const c of (chunk.choices as Json[] | undefined) ?? []) {
      const idx = typeof c.index === "number" ? c.index : 0;
      let ch = this.choices.get(idx);
      if (!ch) {
        ch = { message: { role: "assistant", content: "" }, finishReason: null, toolCalls: new Map() };
        this.choices.set(idx, ch);
      }
      const d = (c.delta as Json | undefined) ?? {};
      if (typeof d.role === "string") ch.message.role = d.role;
      if (typeof d.content === "string") ch.message.content = (ch.message.content as string) + d.content;
      if (typeof d.reasoning_content === "string") {
        ch.message.reasoning_content = ((ch.message.reasoning_content as string | undefined) ?? "") + d.reasoning_content;
      }
      for (const tc of (d.tool_calls as Json[] | undefined) ?? []) {
        const ti = typeof tc.index === "number" ? tc.index : ch.toolCalls.size;
        let cur = ch.toolCalls.get(ti);
        if (!cur) {
          cur = { type: "function", function: { name: "", arguments: "" } };
          ch.toolCalls.set(ti, cur);
        }
        if (typeof tc.id === "string") cur.id = tc.id;
        if (typeof tc.type === "string") cur.type = tc.type;
        const f = tc.function as Json | undefined;
        const cf = cur.function as Json;
        if (typeof f?.name === "string") cf.name = (cf.name as string) + f.name;
        if (typeof f?.arguments === "string") cf.arguments = (cf.arguments as string) + f.arguments;
      }
      if (typeof c.finish_reason === "string") ch.finishReason = c.finish_reason;
    }
  }

  finishReason(): string | null {
    return this.choices.get(0)?.finishReason ?? null;
  }

  toJson(model: string): Json {
    const byIndex = <T>(m: Map<number, T>) => [...m].sort((a, b) => a[0] - b[0]);
    return {
      ...this.head,
      object: "chat.completion",
      model,
      choices: byIndex(this.choices).map(([index, ch]) => ({
        index,
        message: { ...ch.message, ...(ch.toolCalls.size ? { tool_calls: byIndex(ch.toolCalls).map(([, t]) => t) } : {}) },
        finish_reason: ch.finishReason,
      })),
      ...(this.usage ? { usage: this.usage } : {}),
      ...(this.timings ? { timings: this.timings } : {}),
    };
  }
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
  private cfg: ResolvedConfig;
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
    this.syncBooks();
  }

  private syncBooks() {
    for (const e of Object.values(this.cfg.enabled)) {
      if (e.adapter === "llama" && !this.books.has(e.id)) this.books.set(e.id, new SlotBook());
    }
    for (const id of this.books.keys()) {
      if (this.cfg.enabled[id]?.adapter !== "llama") this.books.delete(id);
    }
  }

  /** Online reload: slot books survive for entries that still exist, so sessions keep their slots. */
  applyConfig(next: ResolvedConfig) {
    this.cfg = next;
    this.syncBooks();
  }

  models(): Json {
    const data: Json[] = [];
    for (const { id: publicId, entry: e } of listOperationBindings(this.cfg, "chat")) {
      const { available, reason: why } = entryAvailability(e, this.unavailable);
      const capabilities = ["chat", ...(resolveOperationBinding(this.cfg, "embeddings", publicId) ? ["embeddings"] : [])];
      const meta = { ...(e.description ? { description: e.description } : {}), tags: e.tags };
      if (e.adapter === "llama") {
        data.push({
          id: publicId,
          object: "model",
          created: 0,
          owned_by: "model-service",
          capabilities,
          ...meta,
          name: e.name,
          context_length: advertisedContext(e),
          input_modalities: e.input,
          tools: e.tools,
          thinking: e.thinking ? { switch: "chat_template_kwargs.enable_thinking", defaultBudgetTokens: e.thinking.budgetTokens } : null,
          loras: loraView(e, this.unavailable),
          available,
          ...(why ? { reason: why } : {}),
        });
      } else if (e.adapter === "llama-router-model") {
        data.push({
          id: publicId,
          object: "model",
          created: 0,
          owned_by: "model-service",
          capabilities,
          ...meta,
          name: publicId,
          context_length: e.ctxSize,
          input_modalities: e.mmproj ? ["text", "image"] : ["text"],
          tools: false,
          thinking: null,
          loras: loraView(e, this.unavailable),
          available,
          ...(why ? { reason: why } : {}),
        });
      } else {
        data.push({
          id: publicId,
          object: "model",
          created: 0,
          owned_by: "model-service",
          capabilities,
          ...meta,
          name: publicId,
          ...(e.context !== undefined ? { context_length: e.context } : {}),
          ...(e.input ? { input_modalities: [...e.input] } : {}),
          available,
          ...(why ? { reason: why } : {}),
        });
      }
    }
    for (const { id: publicId, entry: e } of listOperationBindings(this.cfg, "embeddings")) {
      if (resolveOperationBinding(this.cfg, "chat", publicId)) continue;
      const { available, reason: why } = entryAvailability(e, this.unavailable);
      data.push({
        id: publicId,
        object: "model",
        created: 0,
        owned_by: "model-service",
        capabilities: ["embeddings"],
        ...(e.description ? { description: e.description } : {}),
        tags: e.tags,
        available,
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
    const binding = resolveOperationBinding(this.cfg, "chat", publicId);
    if (!binding) {
      const ids = [...known];
      return send(404, openAiError(404, `model "${String(body.model)}" not found; available: ${ids.join(", ")}`, { available: ids }));
    }
    const { entry } = binding;
    const avail = entryAvailability(entry, this.unavailable);
    if (!avail.available) {
      return send(503, openAiError(503, `model "${publicId}" is unavailable: ${avail.reason}`));
    }

    // Validate adapters upfront for immediate 400s, but keep named selections until grant so an
    // online reload that reorders or edits the adapter catalogue cannot bind the wrong index.
    const rawLora = body.lora;
    if (rawLora !== undefined && entry.adapter !== "http") {
      try {
        validateLoraSelection(entry, rawLora, this.unavailable);
      } catch (e) {
        if (e instanceof LoraRequestError) return send(400, openAiError(400, e.message));
        throw e;
      }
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
      lane = routerLane(entry, this.cfg);
    } else {
      engineKey = `http:${entry.id}`;
    }

    const stream = body.stream === true;
    let sse = false;
    const startSse = () => {
      if (sse) return;
      sse = true;
      res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-cache", Connection: "keep-alive" });
    };
    const fail = (status: number, message: string, extra: Json = {}, hdrs: Record<string, string> = {}) => {
      if (res.writableEnded || res.destroyed) return;
      if (!sse) return send(status, openAiError(status, message, extra), hdrs);
      res.write(`data: ${JSON.stringify(openAiError(status, message, extra))}\n\n`);
      res.end();
    };

    try {
      await withLease(
        this.scheduler,
        {
          key: engineKey,
          ...(entry.adapter === "llama-router-model" ? { modelId: entry.id } : {}),
          cls,
          lane,
          client,
          label: `chat ${publicId} slot ${lane}`,
          ...swapGroup(entry),
        },
        res,
        {
          onAdmitted: () => this.resolvePrewarmHeader(req.headers, client),
          ...(stream
            ? {
                keepAlive: {
                  ms: this.keepAliveMs,
                  onTick: () => {
                    startSse();
                    res.write(": waiting for device\n\n");
                  },
                },
              }
            : {}),
        },
        async (ctx) => {
          const inst = ctx.lease.instance!;
          inst.onRequest?.(lane);

          // Re-resolve the binding against the live config generation after grant so an online
          // reload while queued cannot send stale adapter indices, defaults, or removed bindings.
          const liveBinding = resolveOperationBinding(this.cfg, "chat", publicId);
          const liveEntry = liveBinding?.entry;
          const liveKey =
            liveEntry?.adapter === "llama"
              ? `llama:${liveEntry.id}`
              : liveEntry?.adapter === "llama-router-model"
                ? `runtime:${liveEntry.runtime}`
                : liveEntry?.adapter === "http"
                  ? `http:${liveEntry.id}`
                  : null;
          if (
            !liveEntry ||
            liveEntry.adapter !== entry.adapter ||
            liveKey !== engineKey ||
            (liveEntry.adapter === "llama-router-model" && liveEntry.id !== entry.id) ||
            !entryAvailability(liveEntry, this.unavailable).available
          ) {
            ctx.release();
            return fail(
              503,
              `model "${publicId}" changed or became unavailable during reload; retry`,
              { retryAfterMs: 1000 },
              { "Retry-After": "1" },
            );
          }

          let reqBody = body;
          if (rawLora !== undefined && liveEntry.adapter !== "http") {
            try {
              const picked = validateLoraSelection(liveEntry, rawLora, this.unavailable);
              if (picked) {
                reqBody = { ...body, lora: picked.map((l) => ({ id: loraIndex(liveEntry.loras, l.id), scale: l.strength })) };
              } else {
                const { lora: _drop, ...rest } = body;
                reqBody = rest;
              }
            } catch (e) {
              ctx.release();
              if (e instanceof LoraRequestError) {
                return fail(503, `adapter selection for "${publicId}" changed during reload (${e.message}); retry`, { retryAfterMs: 1000 }, { "Retry-After": "1" });
              }
              throw e;
            }
          }

          let payload: Json;
          if (liveEntry.adapter === "llama") {
            const norm = normalizeChat(reqBody, liveEntry, lane);
            payload = norm.payload;
            if (norm.changes.length) this.log("gateway.normalized", { model: publicId, changes: norm.changes });
          } else if (liveEntry.adapter === "llama-router-model") {
            payload = { ...reqBody, model: liveEntry.id };
          } else {
            payload = { ...reqBody };
          }
          // llama-server sends nothing until a non-streaming answer is complete, so the stall watchdog
          // only works on a token stream: ask llama/router engines to stream and rebuild the JSON answer
          // for non-streaming clients. Plain http entries are passed through untouched.
          const aggregate = !stream && liveEntry.adapter !== "http" ? new ChatAggregate() : null;
          if (aggregate) {
            payload = { ...payload, stream: true, stream_options: { ...(payload.stream_options as Json | undefined), include_usage: true } };
          }

          const t0 = Date.now();
          let finishReason: string | null = null;
          let timings: Json | undefined;
          let clientSlow = false;
          try {
            if (liveEntry.adapter === "llama-router-model") {
              await clientForRouter(this.cfg, inst).ensure(liveEntry.id, { manageSwap: !isBudgetedRuntime(this.cfg, liveEntry.runtime) });
            }
            ctx.armDeadline(
              this.cfg.policy.timeouts.chatDeadlineMs,
              `no answer within chat deadline of ${this.cfg.policy.timeouts.chatDeadlineMs} ms`,
            );
            const touchStall = () => {
              if (stream || aggregate) {
                ctx.touchStall(
                  this.cfg.policy.timeouts.chatStallMs,
                  `nothing from engine for ${this.cfg.policy.timeouts.chatStallMs} ms`,
                );
              }
            };
            touchStall();

            const upstream = await fetch(`${inst.baseUrl}/v1/chat/completions`, {
              method: "POST",
              headers: { ...inst.headers, "Content-Type": "application/json" },
              body: JSON.stringify(payload),
              signal: ctx.signal,
            });
            if (!upstream.ok) {
              const text = await upstream.text();
              ctx.release();
              let json: Json;
              try {
                json = JSON.parse(text) as Json;
              } catch {
                json = openAiError(upstream.status, text.slice(0, 500));
              }
              if (!sse) return send(upstream.status, json);
              res.write(`data: ${JSON.stringify(json)}\n\n`);
              return void res.end();
            }
            if (!stream && !aggregate) {
              const json = (await upstream.json()) as Json;
              json.model = publicId;
              finishReason = ((json.choices as Json[] | undefined)?.[0]?.finish_reason as string | undefined) ?? null;
              timings = json.timings as Json | undefined;
              ctx.release({ chat: cls === "chat" ? { toolCalls: finishReason === "tool_calls" } : undefined });
              return send(200, json);
            }
            if (!aggregate) startSse();
            const reader = upstream.body!.getReader();
            const decoder = new TextDecoder();
            let buf = "";
            const forward = async (line: string) => {
              if (aggregate) return aggregate.add(line);
              // Pause engine stall timer while waiting on downstream client drain so a slow client
              // does not falsely mark a healthy engine as hung.
              ctx.pauseStall();
              const ok = await writeDrained(
                res,
                this.rewriteLine(line, publicId, (r) => (finishReason = r), (t) => (timings = t)) + "\n",
                this.cfg.policy.timeouts.chatStallMs,
              );
              if (!ok) {
                clientSlow = true;
                await reader.cancel().catch(() => {});
                if (!res.destroyed && !res.writableEnded) res.destroy();
                throw new Error("the client stopped reading");
              }
              touchStall();
            };
            for (;;) {
              const { done, value } = await reader.read();
              if (done) break;
              touchStall();
              buf += decoder.decode(value, { stream: true });
              let start = 0;
              let nl: number;
              while ((nl = buf.indexOf("\n", start)) >= 0) {
                const line = buf.slice(start, nl);
                start = nl + 1;
                await forward(line);
              }
              if (start > 0) buf = buf.slice(start);
            }
            if (buf) await forward(buf);
            if (aggregate) {
              finishReason = aggregate.finishReason();
              timings = aggregate.timings;
            }
            ctx.release({ chat: cls === "chat" ? { toolCalls: finishReason === "tool_calls" } : undefined });
            if (!aggregate) return void res.end();
            if (aggregate.error) {
              const err = aggregate.error.error as Json | undefined;
              const status = typeof err?.code === "number" ? err.code : 500;
              return send(status, aggregate.error);
            }
            send(200, aggregate.toJson(publicId));
          } catch (e) {
            const modelOpt = liveEntry.adapter === "llama-router-model" ? { model: liveEntry.id } : {};
            ctx.release(!clientSlow && ctx.hung ? { failed: true, hung: ctx.hung, ...modelOpt } : { failed: true });
            if (!ctx.closed && !clientSlow) {
              fail(503, ctx.hung ? `the engine stopped answering (${ctx.hung}); it is being restarted` : `the engine failed during the request: ${(e as Error).message}`);
            }
          } finally {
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
        },
      );
    } catch (e) {
      const r = e as RejectedError;
      const status = r.status && r.status !== 499 ? r.status : 503;
      const extra: Json = {
        ...(r.code ? { type: r.code } : {}),
        ...(r.retryAfterMs ? { retryAfterMs: r.retryAfterMs } : {}),
        ...(r.extra ?? {}),
      };
      const hdrs: Record<string, string> = r.retryAfterMs ? { "Retry-After": String(Math.ceil(r.retryAfterMs / 1000)) } : {};
      return fail(status, r.message, extra, hdrs);
    }
  }

  async embeddings(req: IncomingMessage, res: ServerResponse, body: Json, client: string): Promise<void> {
    const known = new Set(Object.keys(this.cfg.endpoints.openai.embeddings));
    const { model: publicId, cls } = parsePriorityAndModel(req.headers, body, known);
    const binding = resolveOperationBinding(this.cfg, "embeddings", publicId);
    if (!binding) {
      throw new RejectedError(404, `embedding model "${String(body.model)}" not found; available: ${[...known].join(", ")}`);
    }
    const { entry } = binding;
    const avail = entryAvailability(entry, this.unavailable);
    if (!avail.available) {
      throw new RejectedError(503, `embedding model "${publicId}" is unavailable: ${avail.reason}`);
    }
    const engineKey =
      entry.adapter === "llama" ? `llama:${entry.id}` : entry.adapter === "llama-router-model" ? `runtime:${entry.runtime}` : `http:${entry.id}`;
    const lane = entry.adapter === "llama-router-model" ? routerLane(entry, this.cfg) : "0";
    await withLease(
      this.scheduler,
      {
        key: engineKey,
        ...(entry.adapter === "llama-router-model" ? { modelId: entry.id } : {}),
        cls: cls === "chat" ? "interactive" : cls,
        lane,
        client,
        label: `embed ${publicId}`,
        ...swapGroup(entry),
      },
      res,
      {},
      async (ctx) => {
        const inst = ctx.lease.instance!;
        try {
          if (entry.adapter === "llama-router-model") {
            await clientForRouter(this.cfg, inst).ensure(entry.id, { manageSwap: !isBudgetedRuntime(this.cfg, entry.runtime) });
          }
          ctx.armDeadline(120_000, "embedding engine did not answer within 120000 ms");
          const up = await fetch(`${inst.baseUrl}/v1/embeddings`, {
            method: "POST",
            headers: { ...inst.headers, "Content-Type": "application/json" },
            body: JSON.stringify({ ...body, ...(entry.adapter === "llama-router-model" ? { model: entry.id } : {}) }),
            signal: ctx.signal,
          });
          const text = await up.text();
          ctx.release();
          res.writeHead(up.status, { "Content-Type": "application/json" });
          res.end(text);
        } catch (e) {
          const modelOpt = entry.adapter === "llama-router-model" ? { model: entry.id } : {};
          ctx.release(ctx.hung ? { failed: true, hung: ctx.hung, ...modelOpt } : { failed: true });
          if (ctx.closed || res.destroyed) return;
          throw e;
        }
      },
    );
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
