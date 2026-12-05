import type { IncomingMessage, ServerResponse } from "node:http";
import type { Cls, ResolvedConfig } from "./config/types.ts";
import { RejectedError, type Scheduler } from "./scheduler/index.ts";

/**
 * Scheduled native HTTP passthrough (/upstream/<name>/*):
 * Acquires a scheduler lease for the target runtime/http/llama engine, loads/swaps it if needed,
 * proxies the raw HTTP request + response body directly, and releases the lease when done.
 */

const HOP_BY_HOP = new Set([
  "connection",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authorization",
  "te",
  "trailers",
  "transfer-encoding",
  "upgrade",
  "host",
]);

export async function proxyUpstream(
  cfg: ResolvedConfig,
  scheduler: Scheduler,
  unavailable: Map<string, string>,
  req: IncomingMessage,
  res: ServerResponse,
  name: string,
  subPath: string,
  search: string,
  client: string,
): Promise<void> {
  const target = cfg.endpoints.upstream[name];
  if (!target) throw new RejectedError(404, `unknown upstream "${name}"; available: ${Object.keys(cfg.endpoints.upstream).join(", ") || "none"}`);

  let engineKey: string;
  if (cfg.runtimes[target]) {
    const why = unavailable.get(`runtime:${target}`);
    if (why) throw new RejectedError(503, `upstream "${name}" is unavailable: ${why}`);
    engineKey = `runtime:${target}`;
  } else {
    const e = cfg.enabled[target];
    if (!e || (e.adapter !== "http" && e.adapter !== "llama")) throw new RejectedError(404, `upstream target "${target}" is not proxyable`);
    const why = unavailable.get(e.id);
    if (why) throw new RejectedError(503, `upstream "${name}" is unavailable: ${why}`);
    engineKey = `${e.adapter}:${e.id}`;
  }

  const hdrPrio = typeof req.headers["x-priority"] === "string" ? req.headers["x-priority"].trim().toLowerCase() : "";
  const cls: Cls = hdrPrio === "chat" || hdrPrio === "batch" ? hdrPrio : "interactive";

  const chunks: Buffer[] = [];
  if (req.method !== "GET" && req.method !== "HEAD") {
    let total = 0;
    const limit = cfg.policy.limits.blobMaxBytes;
    for await (const c of req) {
      total += (c as Buffer).length;
      if (total > limit) throw new RejectedError(413, `upstream request body exceeds ${limit} bytes`);
      chunks.push(c as Buffer);
    }
  }
  const bodyBuf = chunks.length ? Buffer.concat(chunks) : undefined;

  const handle = scheduler.enqueue({ key: engineKey, cls, client, label: `upstream ${name} ${req.method} ${subPath}` });
  const ac = new AbortController();
  let closed = false;
  res.on("close", () => {
    closed = true;
    handle.cancel("client closed upstream request");
    ac.abort();
  });

  const lease = await handle.granted;
  if (closed) {
    lease.release({ failed: true });
    return;
  }

  const inst = lease.instance!;
  const outHeaders: Record<string, string> = {};
  for (const [k, v] of Object.entries(req.headers)) {
    const low = k.toLowerCase();
    if (HOP_BY_HOP.has(low) || low === "authorization" || low === "x-client-id" || low === "x-priority") continue;
    if (typeof v === "string") outHeaders[k] = v;
  }
  Object.assign(outHeaders, inst.headers);

  try {
    const upstream = await fetch(`${inst.baseUrl}${subPath}${search}`, {
      method: req.method,
      headers: outHeaders,
      ...(bodyBuf ? { body: new Uint8Array(bodyBuf) } : {}),
      signal: ac.signal,
    });
    const respHeaders: Record<string, string> = {};
    upstream.headers.forEach((v, k) => {
      if (!HOP_BY_HOP.has(k.toLowerCase())) respHeaders[k] = v;
    });
    res.writeHead(upstream.status, respHeaders);
    if (upstream.body) {
      const reader = upstream.body.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (res.destroyed) break;
        res.write(value);
      }
    }
    lease.release();
    res.end();
  } catch (e) {
    lease.release({ failed: true });
    if (!closed && !res.headersSent) {
      throw new RejectedError(502, `upstream "${name}" failed: ${(e as Error).message}`);
    }
  }
}
