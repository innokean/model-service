import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { hostname, networkInterfaces } from "node:os";
import type { Audio } from "./audio.ts";
import { BlobError, SHA, type Blobs } from "./blobs.ts";
import { advertisedContext, entryAvailability, listOperationBindings, loraView } from "./config/loader.ts";
import type { EnabledCli, EnabledHttp, EnabledLlama, EnabledLlamaRouterModel, EnabledSdRecipe, ResolvedConfig } from "./config/types.ts";
import { apiIndex, openApiSpec, operationsView } from "./discovery.ts";
import { openAiError, type Gateway } from "./gateway.ts";
import { readBody } from "./http-util.ts";
import type { Images } from "./images.ts";
import type { Log } from "./log.ts";
import type { PinReleaseMode } from "./scheduler/index.ts";
import { RejectedError, type Scheduler } from "./scheduler/index.ts";
import { TaskError, type Tasks } from "./tasks.ts";
import { proxyUpstream } from "./upstream.ts";

export function allowedHosts(extra: string[]): Set<string> {
  const names = new Set(["localhost", "127.0.0.1", "::1", hostname(), ...extra].map((h) => h.toLowerCase()));
  for (const addrs of Object.values(networkInterfaces())) {
    for (const a of addrs ?? []) names.add(a.address.toLowerCase());
  }
  return names;
}

function hostOnly(host: string): string {
  if (host.startsWith("[")) return host.slice(1, host.indexOf("]")).toLowerCase();
  const i = host.lastIndexOf(":");
  return (i >= 0 && host.indexOf(":") === i ? host.slice(0, i) : host).toLowerCase();
}

export const isLoopback = (addr: string | undefined) => !!addr && (addr === "::1" || addr.startsWith("127.") || addr.startsWith("::ffff:127."));

export function guard(
  req: Pick<IncomingMessage, "method" | "headers" | "url"> & { remoteAddress?: string },
  hosts: Set<string>,
  origins: string[],
  token?: string,
): [number, string] | null {
  const host = req.headers.host;
  if (!host || !hosts.has(hostOnly(host))) return [421, `host "${host ?? ""}" is not this server`];
  const origin = req.headers.origin;
  if (origin !== undefined && !origins.includes(origin)) return [403, `origin "${origin}" is not allowed`];
  if (req.method === "OPTIONS") return [405, "no cross-origin access"];
  const path = (req.url ?? "").split("?")[0] ?? "";
  if (req.method !== "GET" && req.method !== "HEAD" && !path.startsWith("/upstream/")) {
    const ct = (req.headers["content-type"] ?? "").split(";")[0]!.trim().toLowerCase();
    const multipartOk = ct === "multipart/form-data" && path === "/v1/audio/transcriptions";
    const emptyBodyOk =
      !ct &&
      (path.startsWith("/admin/") ||
        path === "/api/client/release" ||
        /^\/api\/tasks\/[^/]+\/(cancel|ack)$/.test(path) ||
        path === "/api/tasks/cancel" ||
        /^\/api\/pins\/[^/]+(\/renew)?$/.test(path));
    if (ct !== "application/json" && ct !== "application/octet-stream" && !multipartOk && !emptyBodyOk) {
      return [415, "the body must be application/json or application/octet-stream"];
    }
  }
  if (token && !isLoopback(req.remoteAddress) && req.headers.authorization !== `Bearer ${token}`) {
    return [401, "a bearer token is required from other hosts"];
  }
  if (path.startsWith("/admin/") && !isLoopback(req.remoteAddress)) {
    return [403, "admin operations are local to the host"];
  }
  return null;
}

/** Identify client for single-client exclusivity: explicit X-Client-Id, else sanitized User-Agent product. */
export function clientIdOf(req: Pick<IncomingMessage, "headers">): string {
  const h = req.headers["x-client-id"];
  if (typeof h === "string" && /^[\w.@:-]{1,64}$/.test(h)) return h;
  const ua = typeof req.headers["user-agent"] === "string" ? req.headers["user-agent"].split(/[\s/]/)[0] : "";
  const clean = ua ? ua.replace(/[^A-Za-z0-9_.@:-]/g, "").slice(0, 48) : "";
  return clean ? `ua:${clean}` : "anonymous";
}

async function readJson(req: IncomingMessage, limit = 64 * 1024 * 1024): Promise<Record<string, unknown>> {
  const buf = await readBody(req, limit);
  const text = buf.toString("utf8");
  if (!text) return {};
  try {
    const v = JSON.parse(text);
    if (v === null || typeof v !== "object" || Array.isArray(v)) throw new Error("not an object");
    return v as Record<string, unknown>;
  } catch (e) {
    throw new RejectedError(400, `invalid JSON body: ${(e as Error).message}`);
  }
}

export interface HttpDeps {
  cfg: ResolvedConfig;
  scheduler: Scheduler;
  gateway: Gateway;
  audio: Audio;
  images: Images;
  tasks: Tasks;
  blobs: Blobs;
  unavailable: Map<string, string>;
  token?: string;
  log: Log;
  status: () => Record<string, unknown>;
  shutdown: () => void;
  /** Online config reload; rejects with RejectedError when the new config cannot be applied. */
  reload?: (trigger: string) => Promise<unknown>;
}

export function createHttpServer(d: HttpDeps): Server {
  const hosts = allowedHosts(d.cfg.listen.extraHosts);
  return createServer((req, res) => {
    void handle(d, hosts, req, res).catch((e: unknown) => {
      const r =
        e instanceof RejectedError
          ? e
          : e instanceof TaskError || e instanceof BlobError
            ? new RejectedError(e.status, e.message)
            : new RejectedError(500, (e as Error).message);
      if (r.status === 500) d.log("http.error", { url: req.url, error: String(e) });
      if (!res.headersSent) {
        const hdrs: Record<string, string> = { "Content-Type": "application/json" };
        if (r.retryAfterMs) hdrs["Retry-After"] = String(Math.ceil(r.retryAfterMs / 1000));
        res.writeHead(r.status, hdrs);
        res.end(
          JSON.stringify(
            openAiError(r.status, r.message, {
              ...(r.code ? { type: r.code } : {}),
              ...(r.retryAfterMs ? { retryAfterMs: r.retryAfterMs } : {}),
              ...(r.extra ?? {}),
            }),
          ),
        );
      } else {
        res.end();
      }
    });
  });
}

async function handle(d: HttpDeps, hosts: Set<string>, req: IncomingMessage, res: ServerResponse) {
  const refused = guard(
    { method: req.method, headers: req.headers, url: req.url, remoteAddress: req.socket.remoteAddress },
    hosts,
    d.cfg.listen.allowedOrigins,
    d.token,
  );
  if (refused) {
    d.log("http.refused", { url: req.url, status: refused[0], reason: refused[1], from: req.socket.remoteAddress });
    res.writeHead(refused[0], { "Content-Type": "application/json" });
    return res.end(JSON.stringify(openAiError(refused[0], refused[1])));
  }

  const url = new URL(req.url ?? "/", "http://model-service");
  const json = (status: number, body: unknown) => {
    res.writeHead(status, { "Content-Type": "application/json" });
    res.end(JSON.stringify(body));
  };
  const found = (v: unknown, id: string) => (v ? json(200, v) : json(404, openAiError(404, `no task ${id}`)));
  const client = clientIdOf(req);
  const route = `${req.method} ${url.pathname}`;

  // Scheduled native passthrough: /upstream/<name>/*
  const upMatch = /^\/upstream\/([^/]+)(\/.*)?$/.exec(url.pathname);
  if (upMatch) {
    return proxyUpstream(d.cfg, d.scheduler, d.unavailable, req, res, upMatch[1]!, upMatch[2] || "/", url.search, client);
  }

  switch (route) {
    case "GET /":
    case "GET /api":
      return json(200, apiIndex(d.cfg, d.unavailable));
    case "GET /openapi.json":
      return json(200, openApiSpec(d.cfg, d.unavailable));
    case "GET /v1/models": {
      const m = d.gateway.models() as { data: unknown[] };
      return json(200, { ...m, data: [...m.data, ...d.images.models(), ...d.audio.models()] });
    }
    case "POST /v1/chat/completions":
      return d.gateway.chat(req, res, await readJson(req), client);
    case "POST /v1/embeddings":
      return d.gateway.embeddings(req, res, await readJson(req), client);
    case "POST /v1/images/generations":
      return d.images.generate(req, res, await readJson(req), client);
    case "POST /v1/audio/transcriptions":
      return d.audio.transcribe(req, res, url, client);
    case "POST /v1/audio/speech":
      return d.audio.speech(req, res, await readJson(req), client);
    case "GET /api/status":
      return json(200, d.status());
    case "GET /api/registry":
      return json(200, registryView(d.cfg, d.unavailable));
    case "POST /api/prewarm": {
      const body = await readJson(req);
      const target = typeof body.target === "string" ? body.target : "";
      if (!target) throw new RejectedError(400, '"target" is required');
      const key = d.cfg.runtimes[target]
        ? `runtime:${target}`
        : d.cfg.enabled[target] && "devices" in d.cfg.enabled[target]!
          ? `${d.cfg.enabled[target]!.adapter}:${target}`
          : target;
      const ok = d.scheduler.prewarm(key, body.priority === "batch" ? "batch" : "interactive", client);
      return json(200, { ok, key });
    }
    case "POST /api/client/release": {
      const explicit = req.headers["x-client-id"];
      const who = typeof explicit === "string" && explicit ? explicit : client;
      return json(200, d.scheduler.releaseClient(who, false));
    }
    case "GET /api/pins":
      return json(200, { pins: d.scheduler.listPins() });
    case "POST /api/pins": {
      const body = await readJson(req);
      const model = typeof body.model === "string" ? body.model : "";
      if (!model) throw new RejectedError(400, '"model" is required');
      const ttlMs = body.ttlMs === undefined ? undefined : Number(body.ttlMs);
      const onRelease = body.onRelease === undefined ? undefined : (String(body.onRelease) as PinReleaseMode);
      const pin = await d.scheduler.createPin({ model, client, ttlMs, onRelease });
      return json(201, pin);
    }
    case "POST /api/tasks": {
      const explicit = req.headers["x-client-id"];
      if (typeof explicit !== "string" || !/^[\w.@:-]{1,64}$/.test(explicit)) {
        throw new RejectedError(400, "header X-Client-Id is required (1–64 chars of [A-Za-z0-9_.@:-])");
      }
      const r = await d.tasks.submit(explicit, await readJson(req));
      return json(r.status, r.task);
    }
    case "POST /api/tasks/check":
      return json(200, d.tasks.check(await readJson(req)));
    case "POST /api/tasks/cancel": {
      const who = url.searchParams.get("client");
      if (!who) throw new RejectedError(400, "?client= is required");
      return json(200, { cancelled: d.tasks.cancelClient(who) });
    }
    case "POST /admin/drain":
    case "POST /admin/resume": {
      const body = await readJson(req);
      const device = String(body.device ?? body.gpu ?? url.searchParams.get("device") ?? url.searchParams.get("gpu") ?? "");
      if (!device) throw new RejectedError(400, '"device" is required');
      if (route === "POST /admin/drain") await d.scheduler.drain(device);
      else d.scheduler.resume(device);
      return json(200, { ok: true, device });
    }
    case "POST /admin/release": {
      const body = await readJson(req);
      const force = body.force === true;
      return json(200, d.scheduler.releaseClient(undefined, force));
    }
    case "POST /admin/reload":
      if (!d.reload) throw new RejectedError(501, "reload is not available");
      return json(200, await d.reload(`http:${client}`));
    case "POST /admin/shutdown":
      json(202, { ok: true });
      return d.shutdown();
    default: {
      const blob = /^\/api\/blobs\/([^/]+)$/.exec(url.pathname);
      if (blob) return blobRoute(d, req, res, blob[1]!);
      const pin = /^\/api\/pins\/([0-9a-f-]{36})(\/renew|\/hold)?$/.exec(url.pathname);
      if (pin) {
        const [, id, sub] = pin as unknown as [string, string, string | undefined];
        if (req.method === "DELETE" && !sub) {
          const body = await readJson(req);
          const rawMode = url.searchParams.get("unload") ?? (typeof body.onRelease === "string" ? body.onRelease : undefined);
          if (rawMode !== undefined && rawMode !== "idle" && rawMode !== "immediate") {
            throw new RejectedError(400, `unload/onRelease must be "idle" or "immediate", got "${rawMode}"`);
          }
          return json(200, d.scheduler.releasePin(id!, client, rawMode as PinReleaseMode | undefined));
        }
        if (req.method === "POST" && sub === "/renew") {
          const body = await readJson(req);
          const ttlMs = body.ttlMs === undefined ? undefined : Number(body.ttlMs);
          return json(200, d.scheduler.renewPin(id!, client, ttlMs));
        }
        if (req.method === "GET" && sub === "/hold") {
          return holdPinRoute(d, req, res, id!, client);
        }
      }
      const task = /^\/api\/tasks\/([0-9a-f-]{36})(\/wait|\/cancel|\/ack)?$/.exec(url.pathname);
      if (task) {
        const [, id, sub] = task as unknown as [string, string, string | undefined];
        if (req.method === "GET" && !sub) return found(d.tasks.get(id!), id!);
        if (req.method === "GET" && sub === "/wait") {
          const timeoutMs = Math.min(Math.max(Number(url.searchParams.get("timeoutMs") ?? 30_000) || 0, 0), 300_000);
          return found(await d.tasks.wait(id!, timeoutMs), id!);
        }
        if (req.method === "POST" && sub === "/cancel") return d.tasks.get(id!) ? json(200, { cancelled: d.tasks.cancel(id!) }) : found(undefined, id!);
        if (req.method === "POST" && sub === "/ack") return json(200, { acked: d.tasks.ack(id!) });
      }
      return json(404, openAiError(404, `no route ${route}`));
    }
  }
}

function holdPinRoute(d: HttpDeps, req: IncomingMessage, res: ServerResponse, id: string, client: string) {
  let hb: NodeJS.Timeout | undefined;
  let closed = false;
  const { pin, detach } = d.scheduler.attachPinHold(id, client, () => {
    closed = true;
    if (hb) clearInterval(hb);
    if (!res.writableEnded) {
      res.write("event: released\ndata: {}\n\n");
      res.end();
    }
  });
  res.writeHead(200, {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    Connection: "keep-alive",
  });
  res.write(`event: pinned\ndata: ${JSON.stringify(pin)}\n\n`);
  hb = setInterval(() => {
    if (!res.writableEnded) res.write(": keepalive\n\n");
  }, 30_000);
  hb.unref();
  const onDisconnect = () => {
    if (closed) return;
    closed = true;
    if (hb) clearInterval(hb);
    detach(true);
  };
  req.on("close", onDisconnect);
  res.on("close", onDisconnect);
}

async function blobRoute(d: HttpDeps, req: IncomingMessage, res: ServerResponse, sha: string) {
  if (!SHA.test(sha)) throw new RejectedError(400, "a blob is named by its lowercase hex sha256");
  if (req.method === "HEAD" || req.method === "GET") {
    const size = d.blobs.size(sha);
    if (size === null) {
      res.writeHead(404);
      return res.end();
    }
    d.blobs.touch(sha);
    res.writeHead(200, {
      "Content-Type": "application/octet-stream",
      "Content-Length": size,
      "Cache-Control": "public, max-age=31536000, immutable",
    });
    if (req.method === "HEAD") return res.end();
    const stream = d.blobs.stream(sha);
    const onClose = () => stream.destroy();
    res.on("close", onClose);
    try {
      await new Promise<void>((resolve, reject) => {
        stream.on("error", reject);
        res.on("finish", resolve);
        res.on("close", resolve);
        stream.pipe(res);
      });
    } finally {
      res.off("close", onClose);
    }
    return;
  }
  if (req.method !== "PUT") throw new RejectedError(405, `${req.method} is not supported on blobs`);
  const { bytes } = await d.blobs.putStream(req, {
    expected: sha,
    limit: d.cfg.policy.limits.blobMaxBytes,
    diskFloorMiB: d.cfg.policy.limits.diskFloorMiB,
  });
  res.writeHead(201, { "Content-Type": "application/json" });
  res.end(JSON.stringify({ sha, bytes }));
}

export function registryView(cfg: ResolvedConfig, unavailable: ReadonlyMap<string, string>) {
  const entryReason = (e: EnabledLlama | EnabledLlamaRouterModel | EnabledSdRecipe | EnabledCli | EnabledHttp) =>
    entryAvailability(e, unavailable).reason ?? null;
  const enabled = Object.values(cfg.enabled);
  const sdRecipes = enabled.filter((e): e is EnabledSdRecipe => e.adapter === "sd-recipe");
  const llamas = enabled.filter((e): e is EnabledLlama => e.adapter === "llama");
  const cliEntries = enabled.filter((e): e is EnabledCli => e.adapter === "cli");
  const httpEntries = enabled.filter((e): e is EnabledHttp => e.adapter === "http");
  const routerModels = enabled.filter((e): e is EnabledLlamaRouterModel => e.adapter === "llama-router-model");

  return {
    schemaVersion: 2,
    devices: Object.values(cfg.devices).map((d) => ({
      id: d.id,
      kind: d.kind,
      sharing: d.sharing,
      ...(d.capacityMiB !== undefined ? { capacityMiB: d.capacityMiB } : {}),
      home: d.home ?? null,
    })),
    runtimes: Object.values(cfg.runtimes).map((rt) => ({
      id: rt.id,
      adapter: rt.adapter,
      devices: rt.devices,
      deviceClaims: rt.deviceClaims,
      ...(rt.adapter === "llama-router" ? { swapIdleUnloadMs: rt.swapIdleUnloadMs } : {}),
      unavailable: unavailable.get(`runtime:${rt.id}`) ?? null,
    })),
    profiles: llamas.map((e) => ({
      id: e.id,
      name: e.name,
      devices: e.devices,
      deviceClaims: e.deviceClaims,
      context: advertisedContext(e),
      slots: e.slots.count,
      persist: e.slots.persist !== "none",
      loras: loraView(e, unavailable),
      unavailable: entryReason(e),
    })),
    /** Models hosted inside llama-router runtimes (e.g. enhancers on an aux GPU); additive next to `profiles`. */
    routerModels: routerModels.map((m) => ({
      id: m.id,
      runtime: m.runtime,
      devices: cfg.runtimes[m.runtime]?.devices ?? [],
      residency: m.residency,
      ...(m.memMiB !== undefined ? { memMiB: m.memMiB } : {}),
      chat: m.capabilities.chat,
      embeddings: m.capabilities.embeddings === true,
      context: m.ctxSize,
      loras: loraView(m, unavailable),
      unavailable: entryReason(m),
    })),
    recipes: sdRecipes.map((r) => ({
      id: r.id,
      runtime: r.runtime,
      generate: r.modes.includes("generate"),
      edit: r.modes.includes("edit"),
      family: r.enhancer.family,
      enhanceDefault: r.enhancer.default,
      maxPixels: r.limits.maxPixels,
      maxInputImages: r.limits.maxInputImages,
      sample: r.sample,
      loras: loraView(r, unavailable),
      unavailable: entryReason(r),
    })),
    cli: cliEntries.map((c) => ({
      id: c.id,
      devices: c.devices,
      deviceClaims: c.deviceClaims,
      inputs: c.inputs,
      outputs: c.outputs,
      unavailable: entryReason(c),
    })),
    http: httpEntries.map((h) => ({
      id: h.id,
      devices: h.devices,
      deviceClaims: h.deviceClaims,
      protocols: h.protocols,
      unavailable: entryReason(h),
    })),
    audio: {
      stt: listOperationBindings(cfg, "stt").map(({ id, entry }) => {
        const maxSeconds = entry.adapter === "llama-router-model" ? (entry.capabilities.stt?.maxSeconds ?? 600) : 600;
        return { id, maxSeconds, unavailable: entryReason(entry) };
      }),
      tts: listOperationBindings(cfg, "tts").map(({ id, entry }) => {
        const cap = entry.adapter === "llama-router-model" ? entry.capabilities.tts! : { voices: [], maxChars: 600, sampleRate: 24000, streaming: true };
        return {
          id,
          voices: cap.voices,
          defaultVoice: ("defaultVoice" in cap ? cap.defaultVoice : undefined) ?? cap.voices[0] ?? null,
          maxChars: cap.maxChars,
          sampleRate: cap.sampleRate,
          streaming: cap.streaming,
          unavailable: entryReason(entry),
        };
      }),
    },
    operations: operationsView(cfg, unavailable),
    endpoints: cfg.endpoints,
    limits: cfg.policy.limits,
    exclusivity: { mode: cfg.policy.exclusivity.mode, idleReleaseMs: cfg.policy.exclusivity.idleReleaseMs },
  };
}
