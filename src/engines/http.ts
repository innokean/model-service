import { expandCommand, launchFiles } from "../config/loader.ts";
import type { EnabledHttp } from "../config/types.ts";
import { spawnAndWait, type AdapterContext, type Instance } from "./adapter.ts";
import { freePort } from "./proc.ts";

/**
 * Generic managed HTTP engine adapter (vLLM, whisper-server, audio.cpp, ComfyUI, embeddings, etc.).
 * Expands declarative {port} / {file:...} / {fileDir:...} / {dataRoot} argv placeholders safely
 * without shell interpolation and polls the configured health endpoint.
 */
export async function startHttp(ctx: AdapterContext, entry: EnabledHttp): Promise<Instance> {
  const port = await freePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const engineKey = `http:${entry.id}`;
  const args = expandCommand(entry.command, {
    port,
    dataRoot: ctx.cfg.dataRoot,
    files: entry.files,
  });
  const healthPath = entry.health.path.startsWith("/") ? entry.health.path : `/${entry.health.path}`;

  const { rec, exited } = await spawnAndWait(ctx, {
    key: engineKey,
    name: `${entry.devices.join("+")}-http-${entry.id}`,
    bin: entry.binaryPath,
    args,
    env: entry.env,
    deviceIds: entry.devices,
    isolation: entry.isolation,
    files: launchFiles(ctx.cfg, engineKey),
    timeoutMs: Math.min(entry.readyTimeoutMs, entry.health.timeoutMs),
    baseUrl,
    ready: async (u) => {
      const r = await fetch(`${u}${healthPath}`, { signal: AbortSignal.timeout(5000) });
      return r.status === entry.health.expectStatus;
    },
  });

  return {
    key: engineKey,
    kind: "http",
    targetId: entry.id,
    devices: [...entry.devices],
    baseUrl,
    headers: {},
    proc: rec,
    exited,
  };
}
