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

const cfg = loadConfig(configPath());
const local = `http://127.0.0.1:${cfg.listen.port}`;
const [cmd, arg, flag] = process.argv.slice(2);

async function post(path: string, body: unknown) {
  const r = await fetch(local + path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Client-Id": "modelctl" },
    body: JSON.stringify(body),
  });
  process.stdout.write(`${r.status} ${await r.text()}\n`);
  if (!r.ok) process.exitCode = 1;
}

interface ModelInfo {
  id: string;
  name?: string;
  description?: string;
  capabilities?: string[];
  context_length?: number;
  input_modalities?: ("text" | "image")[];
  thinking?: unknown;
}

async function clients(base: string) {
  const models = (((await (await fetch(`${local}/v1/models`, { headers: { "X-Client-Id": "modelctl" } })).json()) as { data: ModelInfo[] }).data ?? []).filter(
    (m) => m.capabilities?.includes("chat"),
  );
  const firstModel = models[0]?.id ?? "qwen3.8-27b";
  // http passthrough entries do not advertise a context length; assume a modest window for them.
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
  const opencode = {
    $schema: "https://opencode.ai/config.json",
    provider: {
      "model-service": {
        npm: "@ai-sdk/openai-compatible",
        name: "model-service",
        options: { baseURL: `${base}/v1`, timeout: false, headers: { "X-Client-Id": "opencode" } },
        models: Object.fromEntries([
          ...models.map((m) => [m.id, ocModel(m)]),
          ...models.slice(1).map((m) => [`${m.id}:interactive`, ocModel(m, " (consult)")]),
        ]),
      },
    },
  };
  const descriptions = models.filter((m) => m.description).map((m) => `#   ${m.id}: ${m.description}`);

  process.stdout.write(
    `${hermes}\n\n# pi: ~/.pi/agent/models.json\n${JSON.stringify(pi, null, 2)}\n\n# opencode: ~/.config/opencode/opencode.jsonc\n${descriptions.length ? `# models:\n${descriptions.join("\n")}\n` : ""}${JSON.stringify(opencode, null, 2)}\n`,
  );
}

switch (cmd) {
  case "status":
    process.stdout.write(JSON.stringify(await (await fetch(`${local}/api/status`, { headers: { "X-Client-Id": "modelctl" } })).json(), null, 2) + "\n");
    break;
  case "registry":
    process.stdout.write(JSON.stringify(await (await fetch(`${local}/api/registry`, { headers: { "X-Client-Id": "modelctl" } })).json(), null, 2) + "\n");
    break;
  case "pins":
    process.stdout.write(JSON.stringify(await (await fetch(`${local}/api/pins`, { headers: { "X-Client-Id": "modelctl" } })).json(), null, 2) + "\n");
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
  case "clients":
    await clients(arg ?? local);
    break;
  default:
    process.stderr.write("usage: modelctl status | registry | pins | drain <device> | resume <device> | release [--force] | reload | shutdown | clients [base-url]\n");
    process.exitCode = 2;
}
