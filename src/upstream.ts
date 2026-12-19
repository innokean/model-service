import type { IncomingMessage, ServerResponse } from "node:http";
import type { Cls, ResolvedConfig } from "./config/types.ts";
import { bufferView, readBody, writeDrained } from "./http-util.ts";
import { RejectedError, type Scheduler } from "./scheduler/index.ts";
import { withLease } from "./scheduler/lease.ts";

/**
 * Scheduled native HTTP passthrough (/upstream/<name>/*):
 * Acquires a scheduler lease for the target runtime/http/llama engine, loads/swaps it if needed,
 * proxies the raw HTTP request + response body directly with backpressure and stall/deadline
 * watchdogs, and releases the lease when done.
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

/** Node fetch transparently decompresses responses; forwarding these would corrupt the client stream. */
const RESPONSE_STRIP = new Set([...HOP_BY_HOP, "content-encoding", "content-length"]);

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

  const bodyBuf = req.method !== "GET" && req.method !== "HEAD" ? await readBody(req, cfg.policy.limits.blobMaxBytes) : undefined;
  const deadlineMs = cfg.policy.timeouts.chatDeadlineMs;
  const stallMs = cfg.policy.timeouts.chatStallMs;

  await withLease(
    scheduler,
    { key: engineKey, cls, client, label: `upstream ${name} ${req.method} ${subPath}` },
    res,
    {},
    async (ctx) => {
      const inst = ctx.lease.instance!;
      inst.onRequest?.(ctx.lease.lane);

      const outHeaders: Record<string, string> = {};
      for (const [k, v] of Object.entries(req.headers)) {
        const low = k.toLowerCase();
        if (HOP_BY_HOP.has(low) || low === "authorization" || low === "x-client-id" || low === "x-priority") continue;
        if (typeof v === "string") outHeaders[k] = v;
      }
      Object.assign(outHeaders, inst.headers);

      ctx.armDeadline(deadlineMs, `upstream "${name}" did not finish within ${deadlineMs} ms`);
      ctx.touchStall(stallMs, `upstream "${name}" stalled for ${stallMs} ms`);

      try {
        const upstream = await fetch(`${inst.baseUrl}${subPath}${search}`, {
          method: req.method,
          headers: outHeaders,
          ...(bodyBuf && bodyBuf.length > 0 ? { body: bufferView(bodyBuf) } : {}),
          signal: ctx.signal,
        });
        ctx.touchStall(stallMs, `upstream "${name}" stalled for ${stallMs} ms`);
        const respHeaders: Record<string, string> = {};
        upstream.headers.forEach((v, k) => {
          if (!RESPONSE_STRIP.has(k.toLowerCase())) respHeaders[k] = v;
        });
        res.writeHead(upstream.status, respHeaders);
        if (upstream.body) {
          const reader = upstream.body.getReader();
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            ctx.pauseStall();
            if (!(await writeDrained(res, value, stallMs))) {
              await reader.cancel().catch(() => {});
              if (!res.destroyed && !res.writableEnded) res.destroy();
              ctx.release({ failed: true });
              return;
            }
            ctx.touchStall(stallMs, `upstream "${name}" stalled for ${stallMs} ms`);
          }
        }
        ctx.release();
        res.end();
      } catch (e) {
        ctx.release(ctx.hung ? { failed: true, hung: ctx.hung } : { failed: true });
        if (!ctx.closed && !res.headersSent) {
          if (ctx.hung) {
            throw new RejectedError(503, `upstream "${name}" stopped answering (${ctx.hung}); engine is being restarted`);
          }
          throw new RejectedError(502, `upstream "${name}" failed: ${(e as Error).message}`);
        }
        if (!ctx.closed && !res.writableEnded) res.destroy(e as Error);
      }
    },
  );
}
