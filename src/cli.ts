import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { loadConfig } from "./config/loader.ts";
import { configPath } from "./config/paths.ts";

/**
 * modelctl: local owner CLI for model-service.
 *
 *   npm run modelctl -- status | registry | pins
 *   npm run modelctl -- drain <device> | resume <device>
 *   npm run modelctl -- release [--force]
 *   npm run modelctl -- reload
 *   npm run modelctl -- shutdown
 *   npm run modelctl -- clients [base-url]
 */

export interface ModelInfo {
  id: string;
  name?: string;
  description?: string;
  capabilities?: string[];
  context_length?: number;
  input_modalities?: ("text" | "image")[];
  thinking?: unknown;
}

/**
 * Hermes, pi, and OpenCode provider blocks for the chat models of `GET /v1/models`.
 *
 * `httpChat` names the public ids that model-service forwards to a generic HTTP engine. Such a server
 * receives the `model` string unchanged and may reject a `:interactive` suffix, so those models get no
 * consult entry: `X-Priority: interactive` with the exact id requests that priority instead.
 */
export function clientConfigs(base: string, models: ModelInfo[], httpChat: ReadonlySet<string>): string {
  const firstModel = models[0]?.id ?? "qwen3.8-27b";
  // A recipe that declares no context gets a modest window; an HTTP engine's own may be far larger.
  const ctx = (m: ModelInfo) => m.context_length ?? 32768;
  const hermes = `# hermes: ~/.hermes/config.yaml
model:
  default: ${firstModel}
  provider: custom
  base_url: ${base}/v1
  api_key: local`;

  const pi = {
    $schema: "https://pi.dev/schemas/models.schema.json",
    providers: {
      "model-service": {
        baseUrl: `${base}/v1`,
        api: "openai-completions",
        apiKey: "none",
        compat: { supportsDeveloperRole: false, supportsReasoningEffort: false, supportsStore: false, thinkingFormat: "qwen-chat-template" },
        models: models.map((m) => ({
          id: m.id,
          name: m.name ?? m.id,
          reasoning: m.thinking !== null && m.thinking !== undefined,
          input: m.input_modalities ?? ["text"],
          contextWindow: ctx(m),
          maxTokens: ctx(m) >= 65536 ? 16384 : 8192,
        })),
      },
    },
  };

  // OpenCode provider format (opencode.jsonc `provider.<id>`): one entry per chat model plus a
  // `<id>:interactive` entry for every secondary model, so a side consult (e.g. a medical question)
  // swaps the GPU briefly and the scheduler returns to the primary model afterwards. The shared
  // X-Client-Id keeps the main session and its consults in one exclusivity session.
  const ocModel = (m: ModelInfo, suffix = "") => ({
    name: `${m.name ?? m.id}${suffix}`,
    limit: { context: ctx(m), output: ctx(m) >= 65536 ? 16384 : 8192 },
    attachment: (m.input_modalities ?? []).includes("image"),
  });
  const passthrough = models.slice(1).filter((m) => httpChat.has(m.id));
  const opencode = {
    $schema: "https://opencode.ai/config.json",
    provider: {
      "model-service": {
        npm: "@ai-sdk/openai-compatible",
        name: "model-service",
        options: { baseURL: `${base}/v1`, timeout: false, headers: { "X-Client-Id": "opencode" } },
        models: Object.fromEntries([
          ...models.map((m) => [m.id, ocModel(m)]),
          ...models
            .slice(1)
            .filter((m) => !httpChat.has(m.id))
            .map((m) => [`${m.id}:interactive`, ocModel(m, " (consult)")]),
        ]),
      },
    },
  };
  const descriptions = models.filter((m) => m.description).map((m) => `#   ${m.id}: ${m.description}`);
  const consultNote = passthrough.length
    ? `# consults on ${passthrough.map((m) => m.id).join(", ")}: send X-Priority: interactive with the exact id; HTTP servers may reject a :interactive suffix\n`
    : "";

  return `${hermes}\n\n# pi: ~/.pi/agent/models.json\n${JSON.stringify(pi, null, 2)}\n\n# opencode: ~/.config/opencode/opencode.jsonc\n${descriptions.length ? `# models:\n${descriptions.join("\n")}\n` : ""}${consultNote}${JSON.stringify(opencode, null, 2)}\n`;
}

/** Public ids whose chat requests go to a generic HTTP engine; the model list alone cannot say which they are. */
export function httpChatIds(registry: { http: { id: string }[]; operations: { chat: { id: string; target: string }[] } }): Set<string> {
  const httpEntries = new Set(registry.http.map((h) => h.id));
  return new Set(registry.operations.chat.filter((c) => httpEntries.has(c.target)).map((c) => c.id));
}

/** One GET against the service; an error status is reported as such instead of being read as payload. */
const getFrom = (local: string) => async (path: string): Promise<unknown> => {
  const r = await fetch(`${local}${path}`, { headers: { "X-Client-Id": "modelctl" } });
  if (!r.ok) throw new Error(`${path} answered HTTP ${r.status}: ${(await r.text()).slice(0, 200)}`);
  return r.json();
};

export async function chatModels(local: string): Promise<{ models: ModelInfo[]; httpChat: Set<string> }> {
  const get = getFrom(local);
  const list = (await get("/v1/models")) as { data?: ModelInfo[] };
  const registry = (await get("/api/registry")) as Parameters<typeof httpChatIds>[0];
  return {
    models: (list.data ?? []).filter((m) => m.capabilities?.includes("chat")),
    httpChat: httpChatIds(registry),
  };
}

async function main() {
  const cfg = loadConfig(configPath());
  const local = `http://127.0.0.1:${cfg.listen.port}`;
  const [cmd, arg, flag] = process.argv.slice(2);
  const get = getFrom(local);
  const post = async (path: string, body: unknown) => {
    const r = await fetch(local + path, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Client-Id": "modelctl" },
      body: JSON.stringify(body),
    });
    process.stdout.write(`${r.status} ${await r.text()}\n`);
    if (!r.ok) process.exitCode = 1;
  };

  switch (cmd) {
    case "status":
      process.stdout.write(JSON.stringify(await get("/api/status"), null, 2) + "\n");
      break;
    case "registry":
      process.stdout.write(JSON.stringify(await get("/api/registry"), null, 2) + "\n");
      break;
    case "pins":
      process.stdout.write(JSON.stringify(await get("/api/pins"), null, 2) + "\n");
      break;
    case "drain":
    case "resume":
      await post(`/admin/${cmd}`, { device: arg ?? "gpu0" });
      break;
    case "release":
      await post("/admin/release", { force: arg === "--force" || flag === "--force" });
      break;
    case "reload":
      await post("/admin/reload", {});
      break;
    case "shutdown":
      await post("/admin/shutdown", {});
      break;
    case "clients": {
      const { models, httpChat } = await chatModels(local);
      process.stdout.write(clientConfigs(arg ?? local, models, httpChat));
      break;
    }
    default:
      process.stderr.write("usage: modelctl status | registry | pins | drain <device> | resume <device> | release [--force] | reload | shutdown | clients [base-url]\n");
      process.exitCode = 2;
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((e: unknown) => {
    console.error(`modelctl: ${(e as Error).message}`);
    process.exitCode = 1;
  });
}
