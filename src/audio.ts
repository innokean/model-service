import type { IncomingMessage, ServerResponse } from "node:http";
import { isBudgetedRuntime, routerLane } from "./config/loader.ts";
import type { EnabledHttp, EnabledLlamaRouterModel, ResolvedConfig } from "./config/types.ts";
import { clientForRouter } from "./engines/llama-router.ts";
import { openAiError } from "./gateway.ts";
import { bufferView, readBody, writeDrained } from "./http-util.ts";
import type { Log } from "./log.ts";
import { RejectedError, type Scheduler } from "./scheduler/index.ts";
import { withLease } from "./scheduler/lease.ts";

/**
 * OpenAI-compatible speech endpoints (POST /v1/audio/transcriptions, POST /v1/audio/speech).
 * Supports both llama-router-model entries and generic http engines declaring openai-stt/openai-tts.
 * Audio stays strictly in memory: never written to disk or logged.
 */

type Json = Record<string, unknown>;

export const MAX_AUDIO_BYTES = 32 * 1024 * 1024;

export interface AudioTimings {
  ttsStallMs: number;
  baseDeadlineMs: number;
}

export function wavSeconds(b: Buffer): number | null {
  if (b.length < 44 || b.toString("latin1", 0, 4) !== "RIFF" || b.toString("latin1", 8, 12) !== "WAVE") return null;
  let off = 12;
  let byteRate = 0;
  while (off + 8 <= b.length) {
    const id = b.toString("latin1", off, off + 4);
    const size = b.readUInt32LE(off + 4);
    if (id === "fmt " && off + 16 <= b.length) byteRate = b.readUInt32LE(off + 16);
    if (id === "data") {
      if (!byteRate) return null;
      const bytes = Math.min(size, b.length - off - 8);
      return bytes / byteRate;
    }
    off += 8 + size + (size % 2);
  }
  return null;
}

export function audioFormat(b: Buffer): "wav" | "mp3" | null {
  if (wavSeconds(b) !== null) return "wav";
  if (b.length >= 3 && b.toString("latin1", 0, 3) === "ID3") return "mp3";
  if (b.length >= 2 && b[0] === 0xff && (b[1]! & 0xe0) === 0xe0) return "mp3";
  return null;
}

export class Audio {
  private cfg: ResolvedConfig;
  private readonly scheduler: Scheduler;
  private readonly log: Log;
  private readonly unavailable: Map<string, string>;
  private readonly t: AudioTimings;

  constructor(cfg: ResolvedConfig, scheduler: Scheduler, log: Log, unavailable: Map<string, string>, timings: Partial<AudioTimings> = {}) {
    this.cfg = cfg;
    this.scheduler = scheduler;
    this.log = log;
    this.unavailable = unavailable;
    this.t = { ttsStallMs: 10_000, baseDeadlineMs: 15_000, ...timings };
  }

  applyConfig(next: ResolvedConfig) {
    this.cfg = next;
  }

  models(): Json[] {
    const ids = new Set([...Object.keys(this.cfg.endpoints.openai.stt), ...Object.keys(this.cfg.endpoints.openai.tts)]);
    return [...ids].map((publicId) => {
      const sttId = this.cfg.endpoints.openai.stt[publicId];
      const ttsId = this.cfg.endpoints.openai.tts[publicId];
      const sttEntry = sttId ? (this.cfg.enabled[sttId] as EnabledLlamaRouterModel | EnabledHttp) : undefined;
      const ttsEntry = ttsId ? (this.cfg.enabled[ttsId] as EnabledLlamaRouterModel | EnabledHttp) : undefined;
      const sttCap = sttEntry?.adapter === "llama-router-model" ? sttEntry.capabilities.stt : undefined;
      const ttsCap = ttsEntry?.adapter === "llama-router-model" ? ttsEntry.capabilities.tts : undefined;
      const why = (sttId && this.unavailable.get(sttId)) || (ttsId && this.unavailable.get(ttsId)) || undefined;
      return {
        id: publicId,
        object: "model",
        created: 0,
        owned_by: "model-service",
        capabilities: [...(sttEntry ? ["stt"] : []), ...(ttsEntry ? ["tts"] : [])],
        ...(sttCap ? { max_seconds: sttCap.maxSeconds } : {}),
        ...(ttsCap
          ? {
              voices: ttsCap.voices,
              default_voice: ttsCap.defaultVoice ?? ttsCap.voices[0] ?? null,
              max_chars: ttsCap.maxChars,
              sample_rate: ttsCap.sampleRate,
              streaming: ttsCap.streaming,
            }
          : {}),
        available: !why,
        ...(why ? { reason: why } : {}),
      };
    });
  }

  private pick(table: Record<string, string>, model: unknown, what: string): { publicId: string; entry: EnabledLlamaRouterModel | EnabledHttp } {
    const ids = Object.keys(table);
    const publicId = model === undefined || model === null || model === "" ? ids[0] : String(model);
    const entryId = publicId === undefined ? undefined : table[publicId];
    if (!publicId || !entryId) {
      throw new RejectedError(404, ids.length ? `${what} model "${String(model)}" not found; available: ${ids.join(", ")}` : `no ${what} model is configured`);
    }
    const why = this.unavailable.get(entryId);
    if (why) throw new RejectedError(503, `${what} model "${publicId}" is unavailable: ${why}`);
    return { publicId, entry: this.cfg.enabled[entryId] as EnabledLlamaRouterModel | EnabledHttp };
  }

  private leaseSpec(entry: EnabledLlamaRouterModel | EnabledHttp, label: string, client: string) {
    return {
      key: entry.adapter === "llama-router-model" ? `runtime:${entry.runtime}` : `http:${entry.id}`,
      ...(entry.adapter === "llama-router-model" ? { modelId: entry.id } : {}),
      cls: "chat" as const,
      lane: entry.adapter === "llama-router-model" ? routerLane(entry, this.cfg) : "0",
      client,
      label,
    };
  }

  private normalizeLeaseError(e: unknown): never {
    const r = e as RejectedError;
    throw new RejectedError(r.status && r.status !== 499 ? r.status : 503, r.message, {
      retryAfterMs: r.retryAfterMs,
      code: r.code,
      extra: r.extra,
    });
  }

  async transcribe(req: IncomingMessage, res: ServerResponse, url: URL, client: string): Promise<void> {
    const ct = String(req.headers["content-type"] ?? "").split(";")[0]!.trim().toLowerCase();
    const raw = await readBody(req, MAX_AUDIO_BYTES + 1024 * 1024);
    let audio: Buffer;
    let params: Record<string, string | undefined>;
    if (ct === "multipart/form-data") {
      const form = await new Response(bufferView(raw), { headers: { "Content-Type": String(req.headers["content-type"]) } }).formData().catch(() => {
        throw new RejectedError(400, "malformed multipart body");
      });
      const file = form.get("file");
      if (!(file instanceof Blob)) throw new RejectedError(400, 'the form needs an audio "file"');
      audio = Buffer.from(await file.arrayBuffer());
      const field = (k: string) => (typeof form.get(k) === "string" ? (form.get(k) as string) : undefined);
      params = { model: field("model"), language: field("language"), prompt: field("prompt"), response_format: field("response_format") };
    } else {
      audio = raw;
      params = Object.fromEntries(["model", "language", "prompt", "response_format"].map((k) => [k, url.searchParams.get(k) ?? undefined]));
    }
    const { publicId, entry } = this.pick(this.cfg.endpoints.openai.stt, params.model, "transcription");
    const maxSeconds = entry.adapter === "llama-router-model" ? (entry.capabilities.stt?.maxSeconds ?? 600) : 600;
    const format = params.response_format ?? "json";
    if (!["json", "text", "verbose_json"].includes(format)) throw new RejectedError(400, `response_format "${format}": json, text or verbose_json`);
    if (audio.length === 0) throw new RejectedError(400, "the audio is empty");
    if (audio.length > MAX_AUDIO_BYTES) throw new RejectedError(413, `audio larger than ${MAX_AUDIO_BYTES} bytes`);
    const kind = audioFormat(audio);
    if (!kind) throw new RejectedError(415, "audio must be WAV (PCM) or MP3; convert other formats before sending");
    const seconds = kind === "wav" ? wavSeconds(audio)! : audio.length / 16_000;
    if (kind === "wav" && seconds > maxSeconds) throw new RejectedError(413, `the audio is ${Math.round(seconds)} s long, above the ${maxSeconds} s limit of ${publicId}`);

    const deadlineMs = this.t.baseDeadlineMs + seconds * 500;
    try {
      await withLease(this.scheduler, this.leaseSpec(entry, `stt ${publicId}`, client), res, {}, async (ctx) => {
        const inst = ctx.lease.instance!;
        const t0 = Date.now();
        try {
          if (entry.adapter === "llama-router-model") {
            await clientForRouter(this.cfg, inst).ensure(entry.id, { manageSwap: !isBudgetedRuntime(this.cfg, entry.runtime) });
          }
          // Arm inference deadline AFTER router model load completes (load has its own loadTimeoutMs).
          ctx.armDeadline(deadlineMs, `no transcript within ${Math.round(deadlineMs)} ms`);
          const form = new FormData();
          form.set("file", new Blob([bufferView(audio)], { type: kind === "wav" ? "audio/wav" : "audio/mpeg" }), `audio.${kind}`);
          form.set("model", entry.id);
          form.set("response_format", "json");
          if (params.language) form.set("language", params.language);
          if (params.prompt) form.set("prompt", params.prompt);
          const up = await fetch(`${inst.baseUrl}/v1/audio/transcriptions`, { method: "POST", headers: inst.headers, body: form, signal: ctx.signal });
          const text = await up.text();
          if (!up.ok) {
            ctx.release({ failed: true });
            res.writeHead(up.status >= 500 ? 502 : up.status, { "Content-Type": "application/json" });
            return void res.end(text.startsWith("{") ? text : JSON.stringify(openAiError(up.status, text.slice(0, 500))));
          }
          ctx.release();
          const transcript = String((JSON.parse(text) as { text?: unknown }).text ?? "").trim();
          this.log("audio.transcribed", { model: publicId, seconds: Math.round(seconds * 10) / 10, ms: Date.now() - t0 });
          if (format === "text") {
            res.writeHead(200, { "Content-Type": "text/plain; charset=utf-8" });
            return void res.end(transcript);
          }
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify(format === "verbose_json" ? { text: transcript, duration: seconds, model: publicId } : { text: transcript }));
        } catch (e) {
          const modelOpt = entry.adapter === "llama-router-model" ? { model: entry.id } : {};
          ctx.release(ctx.hung ? { failed: true, hung: ctx.hung, ...modelOpt } : { failed: true });
          if (ctx.closed || res.destroyed) return;
          throw new RejectedError(503, ctx.hung ? `the transcription engine stopped answering (${ctx.hung}); it is being reloaded` : `transcription failed: ${(e as Error).message}`);
        }
      });
    } catch (e) {
      this.normalizeLeaseError(e);
    }
  }

  async speech(_req: IncomingMessage, res: ServerResponse, body: Json, client: string): Promise<void> {
    const { publicId, entry } = this.pick(this.cfg.endpoints.openai.tts, body.model, "speech");
    const cap = entry.adapter === "llama-router-model" ? entry.capabilities.tts! : { voices: [], maxChars: 600, sampleRate: 24000, streaming: true, request: {} };
    const input = typeof body.input === "string" ? body.input.trim() : "";
    if (!input) throw new RejectedError(400, '"input" must be a non-empty string');
    if (input.length > cap.maxChars) throw new RejectedError(413, `"input" has ${input.length} characters, above the ${cap.maxChars} limit of ${publicId}`);
    const voice = body.voice === undefined || body.voice === null ? cap.defaultVoice ?? cap.voices[0] : String(body.voice);
    if (cap.voices.length && (voice === undefined || !cap.voices.includes(voice))) {
      throw new RejectedError(400, `voice "${String(body.voice)}" is not one of ${cap.voices.join(", ")}`);
    }
    const fmt = String(body.response_format ?? "wav");
    if (!["wav", "pcm", "pcm16"].includes(fmt)) throw new RejectedError(400, `response_format "${fmt}": wav, pcm or pcm16`);
    const stream = body.stream === true;
    if (stream && fmt === "wav") throw new RejectedError(400, 'streaming needs response_format "pcm16" (or "pcm")');

    const deadlineMs = this.t.baseDeadlineMs + input.length * 100;
    try {
      await withLease(this.scheduler, this.leaseSpec(entry, `tts ${publicId}`, client), res, {}, async (ctx) => {
        const inst = ctx.lease.instance!;
        const t0 = Date.now();
        let bytes = 0;
        let firstMs: number | null = null;
        try {
          if (entry.adapter === "llama-router-model") {
            await clientForRouter(this.cfg, inst).ensure(entry.id, { manageSwap: !isBudgetedRuntime(this.cfg, entry.runtime) });
          }
          // Arm deadline & stall timers AFTER router model load completes.
          ctx.armDeadline(deadlineMs, `no complete audio within ${deadlineMs} ms`);
          ctx.touchStall(this.t.ttsStallMs, `no audio from engine for ${this.t.ttsStallMs} ms`);
          const upstreamPath = entry.adapter === "llama-router-model" ? "/tts" : "/v1/audio/speech";
          const up = await fetch(`${inst.baseUrl}${upstreamPath}`, {
            method: "POST",
            headers: { ...inst.headers, "Content-Type": "application/json" },
            body: JSON.stringify({
              ...cap.request,
              model: entry.id,
              input,
              ...(voice !== undefined ? { voice } : {}),
              response_format: fmt === "wav" ? "wav" : "pcm16",
              stream,
              ...(typeof body.seed === "number" ? { seed: body.seed } : {}),
              ...(typeof body.speed === "number" ? { speed: body.speed } : {}),
            }),
            signal: ctx.signal,
          });
          if (!up.ok) {
            const text = await up.text();
            ctx.release({ failed: true });
            res.writeHead(up.status >= 500 ? 502 : up.status, { "Content-Type": "application/json" });
            return void res.end(text.startsWith("{") ? text : JSON.stringify(openAiError(up.status, text.slice(0, 500))));
          }
          res.writeHead(200, {
            "Content-Type": fmt === "wav" ? "audio/wav" : `audio/pcm;rate=${cap.sampleRate};encoding=signed-int;bits=16`,
            "Cache-Control": "no-store",
            "X-Sample-Rate": String(cap.sampleRate),
          });
          const reader = up.body!.getReader();
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            firstMs ??= Date.now() - t0;
            bytes += value.length;
            ctx.pauseStall();
            if (!(await writeDrained(res, value, this.t.ttsStallMs))) {
              await reader.cancel().catch(() => {});
              if (!res.destroyed && !res.writableEnded) res.destroy();
              ctx.release({ failed: true });
              return;
            }
            ctx.touchStall(this.t.ttsStallMs, `no audio from engine for ${this.t.ttsStallMs} ms`);
          }
          ctx.release(ctx.closed ? { failed: true } : {});
          res.end();
        } catch (e) {
          const modelOpt = entry.adapter === "llama-router-model" ? { model: entry.id } : {};
          ctx.release(ctx.hung ? { failed: true, hung: ctx.hung, ...modelOpt } : { failed: true });
          if (ctx.closed || res.destroyed) return;
          const msg = ctx.hung ? `the speech engine stopped answering (${ctx.hung}); it is being reloaded` : `speech failed: ${(e as Error).message}`;
          if (!res.headersSent) throw new RejectedError(503, msg);
          res.destroy(new Error(msg));
        } finally {
          this.log("audio.spoken", {
            model: publicId,
            chars: input.length,
            stream,
            bytes,
            firstMs,
            ms: Date.now() - t0,
            ...(ctx.hung ? { hung: ctx.hung } : {}),
            ...(ctx.closed ? { closed: ctx.closed } : {}),
          });
        }
      });
    } catch (e) {
      this.normalizeLeaseError(e);
    }
  }
}
