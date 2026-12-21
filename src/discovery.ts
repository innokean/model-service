import {
  advertisedContext,
  entryAvailability,
  listOperationBindings,
  loraView,
  MAX_LORAS_PER_REQUEST,
} from "./config/loader.ts";
import type {
  AvailabilityReasonCode,
  EnabledCli,
  EnabledEntry,
  EnabledHttp,
  EnabledLlama,
  EnabledLlamaRouterModel,
  EnabledSdRecipe,
  OpenAiOperation,
  ResolvedConfig,
} from "./config/types.ts";

/**
 * Runtime self-description endpoints:
 * - GET / and GET /api: compact agent/human discovery index with live routes, headers, and capabilities.
 * - GET /api/registry -> operations: engine-independent operation discovery view shared with routing.
 * - GET /openapi.json: OpenAPI 3.1.0 specification reflecting the active config's models, recipes, and upstreams.
 */

export interface OperationLoraView {
  id: string;
  strength: number;
  range: [number, number];
  description?: string;
  available: boolean;
  reasonCode?: "adapter_unavailable";
}

export interface OperationRowBase {
  id: string;
  target: string;
  description?: string;
  tags: string[];
  available: boolean;
  reasonCode?: AvailabilityReasonCode;
}

export interface ChatOperationView extends OperationRowBase {
  roles: string[];
  context?: number;
  input?: ("text" | "image")[];
  tools?: boolean;
  thinking?: { defaultBudgetTokens: number };
  loras?: OperationLoraView[];
}

export interface EmbeddingsOperationView extends OperationRowBase {}

export interface ImageOperationView extends OperationRowBase {
  modes: ("generate" | "edit")[];
  maxPixels: number;
  maxInputImages: number;
  loras: OperationLoraView[];
}

export interface SttOperationView extends OperationRowBase {
  maxSeconds?: number;
}

export interface TtsOperationView extends OperationRowBase {
  voices?: string[];
  defaultVoice?: string | null;
  maxChars?: number;
  sampleRate?: number;
  streaming?: boolean;
}

export interface OperationsView {
  chat: ChatOperationView[];
  embeddings: EmbeddingsOperationView[];
  images: ImageOperationView[];
  stt: SttOperationView[];
  tts: TtsOperationView[];
}

function rolesByTarget(cfg: ResolvedConfig): Map<string, string[]> {
  const map = new Map<string, string[]>();
  for (const [role, target] of Object.entries(cfg.endpoints.roles)) {
    const list = map.get(target);
    if (list) list.push(role);
    else map.set(target, [role]);
  }
  return map;
}

function operationLoraView(
  entry: EnabledLlama | EnabledLlamaRouterModel | EnabledSdRecipe,
  unavailable: ReadonlyMap<string, string>,
): OperationLoraView[] {
  return loraView(entry, unavailable).map(({ reason: _reason, ...rest }) => ({
    ...rest,
    ...(rest.available ? {} : { reasonCode: "adapter_unavailable" as const }),
  }));
}

function baseOperationRow(
  id: string,
  target: string,
  entry: EnabledEntry,
  unavailable: ReadonlyMap<string, string>,
): OperationRowBase {
  const { available, reasonCode } = entryAvailability(entry, unavailable);
  return {
    id,
    target,
    ...(entry.description ? { description: entry.description } : {}),
    tags: [...entry.tags],
    available,
    ...(reasonCode ? { reasonCode } : {}),
  };
}

export function operationsView(
  cfg: ResolvedConfig,
  unavailable: ReadonlyMap<string, string>,
): OperationsView {
  const roles = rolesByTarget(cfg);
  return {
    chat: listOperationBindings(cfg, "chat").map(({ id, target, entry }) => {
      const base = baseOperationRow(id, target, entry, unavailable);
      const rowRoles = [...(roles.get(target) ?? [])];
      if (entry.adapter === "llama") {
        return {
          ...base,
          roles: rowRoles,
          context: advertisedContext(entry),
          input: [...entry.input],
          tools: entry.tools,
          ...(entry.thinking ? { thinking: { defaultBudgetTokens: entry.thinking.budgetTokens } } : {}),
          loras: operationLoraView(entry, unavailable),
        };
      }
      if (entry.adapter === "llama-router-model") {
        return {
          ...base,
          roles: rowRoles,
          context: entry.ctxSize,
          input: entry.mmproj ? ["text", "image"] : ["text"],
          loras: operationLoraView(entry, unavailable),
        };
      }
      return {
        ...base,
        roles: rowRoles,
        ...(entry.context !== undefined ? { context: entry.context } : {}),
        ...(entry.input ? { input: [...entry.input] } : {}),
      };
    }),
    embeddings: listOperationBindings(cfg, "embeddings").map(({ id, target, entry }) =>
      baseOperationRow(id, target, entry, unavailable),
    ),
    images: listOperationBindings(cfg, "images").map(({ id, target, entry }) => ({
      ...baseOperationRow(id, target, entry, unavailable),
      modes: [...entry.modes],
      maxPixels: entry.limits.maxPixels,
      maxInputImages: entry.limits.maxInputImages,
      loras: operationLoraView(entry, unavailable),
    })),
    stt: listOperationBindings(cfg, "stt").map(({ id, target, entry }) => ({
      ...baseOperationRow(id, target, entry, unavailable),
      ...(entry.adapter === "llama-router-model" && entry.capabilities.stt
        ? { maxSeconds: entry.capabilities.stt.maxSeconds }
        : {}),
    })),
    tts: listOperationBindings(cfg, "tts").map(({ id, target, entry }) => {
      const base = baseOperationRow(id, target, entry, unavailable);
      if (entry.adapter === "llama-router-model" && entry.capabilities.tts) {
        const cap = entry.capabilities.tts;
        return {
          ...base,
          voices: [...cap.voices],
          defaultVoice: cap.defaultVoice ?? cap.voices[0] ?? null,
          maxChars: cap.maxChars,
          sampleRate: cap.sampleRate,
          streaming: cap.streaming,
        };
      }
      return base;
    }),
  };
}

export function apiIndex(cfg: ResolvedConfig, unavailable: ReadonlyMap<string, string>) {
  const enabled = Object.values(cfg.enabled);
  const sdRecipes = enabled.filter((e): e is EnabledSdRecipe => e.adapter === "sd-recipe");
  const cliRecipes = enabled.filter((e): e is EnabledCli => e.adapter === "cli");
  const httpEntries = enabled.filter((e): e is EnabledHttp => e.adapter === "http");
  const roles = rolesByTarget(cfg);

  const bindStatus = (op: OpenAiOperation, includeRoles = false) =>
    listOperationBindings(cfg, op).map(({ id, target, entry }) => {
      const { available, reason } = entryAvailability(entry, unavailable);
      return {
        id,
        target,
        ...(includeRoles ? { roles: [...(roles.get(target) ?? [])] } : {}),
        ...(entry.description ? { description: entry.description } : {}),
        tags: entry.tags,
        ...("loras" in entry ? { loras: loraView(entry, unavailable) } : {}),
        available,
        ...(reason ? { reason } : {}),
      };
    });

  return {
    service: "model-service",
    schemaVersion: cfg.schemaVersion,
    discovery: {
      index: "/api",
      openapi: "/openapi.json",
      models: "/v1/models",
      registry: "/api/registry",
      status: "/api/status",
    },
    exclusivity: {
      mode: cfg.policy.exclusivity.mode,
      idleReleaseMs: cfg.policy.exclusivity.idleReleaseMs,
      clientHeader: "X-Client-Id",
      notes:
        "Requests without X-Client-Id are identified by User-Agent. Mode single-client locks the whole host to one client; per-device locks only the devices a client's engines use. Pass the same X-Client-Id across related tools/subprocesses to share a session; only call POST /api/client/release when the entire client session is finished with model-service (not while your own LLM turns still use it).",
    },
    capabilities: {
      openai: {
        chat: bindStatus("chat", true),
        embeddings: bindStatus("embeddings"),
        images: bindStatus("images"),
        stt: bindStatus("stt"),
        tts: bindStatus("tts"),
      },
      sdRecipes: sdRecipes.map((r) => ({
        id: r.id,
        modes: r.modes,
        maxPixels: r.limits.maxPixels,
        maxInputImages: r.limits.maxInputImages,
        loras: loraView(r, unavailable),
        available: entryAvailability(r, unavailable).available,
      })),
      cliRecipes: cliRecipes.map((c) => ({
        id: c.id,
        inputs: c.inputs,
        outputs: c.outputs,
        available: entryAvailability(c, unavailable).available,
      })),
      httpEngines: httpEntries.map((h) => ({
        id: h.id,
        protocols: h.protocols,
        available: entryAvailability(h, unavailable).available,
      })),
      upstream: Object.entries(cfg.endpoints.upstream).map(([name, target]) => ({
        name,
        prefix: `/upstream/${name}/*`,
        target,
      })),
    },
    routes: [
      { method: "GET", path: "/api", summary: "This discovery index (also served at GET /)" },
      { method: "GET", path: "/openapi.json", summary: "OpenAPI 3.1 schema for all routes and live model/recipe IDs" },
      { method: "GET", path: "/api/status", summary: "Live scheduler, loaded engines, exclusivity owner, and active tasks" },
      { method: "GET", path: "/api/registry", summary: "Detailed device, runtime, profile, recipe, audio, and limit metadata" },
      { method: "GET", path: "/v1/models", summary: "OpenAI-compatible list of enabled chat, embedding, image, and audio models" },
      { method: "POST", path: "/v1/chat/completions", summary: "OpenAI chat completions (streaming or JSON)" },
      { method: "POST", path: "/v1/embeddings", summary: "OpenAI embeddings" },
      {
        method: "POST",
        path: "/v1/images/generations",
        summary: "OpenAI image generation (prompt, model?, n?, size?, response_format?: b64_json|url, seed?)",
        headers: ["Idempotency-Key (optional)", "X-Client-Id (optional)"],
      },
      { method: "POST", path: "/v1/audio/transcriptions", summary: "OpenAI speech-to-text (multipart/form-data or raw WAV/MP3)" },
      { method: "POST", path: "/v1/audio/speech", summary: "OpenAI text-to-speech (wav, pcm, pcm16; optional streaming)" },
      {
        method: "POST",
        path: "/api/tasks",
        summary: "Submit durable async sd (generate or edit) or cli task",
        headers: ["X-Client-Id (required)"],
      },
      { method: "POST", path: "/api/tasks/check", summary: "Validate an sd or cli task payload without running it" },
      { method: "GET", path: "/api/tasks/{id}", summary: "Inspect task state and result" },
      { method: "GET", path: "/api/tasks/{id}/wait", summary: "Long-poll task completion (?timeoutMs=30000)" },
      { method: "POST", path: "/api/tasks/{id}/cancel", summary: "Cancel a queued or running task" },
      { method: "POST", path: "/api/tasks/{id}/ack", summary: "Delete a completed task record" },
      { method: "PUT", path: "/api/blobs/{sha256}", summary: "Upload raw binary blob (application/octet-stream) addressed by sha256" },
      { method: "GET", path: "/api/blobs/{sha256}", summary: "Download stored output or input blob (HEAD also supported)" },
      { method: "POST", path: "/api/prewarm", summary: "Ask the scheduler to prewarm a runtime or entry ({\"target\": \"...\"})" },
      { method: "GET", path: "/api/pins", summary: "List active dynamic model residency pins" },
      { method: "POST", path: "/api/pins", summary: "Pin a model resident with TTL and optional onRelease (idle|immediate)" },
      { method: "POST", path: "/api/pins/{id}/renew", summary: "Extend a pin's TTL" },
      { method: "GET", path: "/api/pins/{id}/hold", summary: "Hold an SSE keepalive stream tied to a pin; disconnect releases it" },
      { method: "DELETE", path: "/api/pins/{id}", summary: "Release a pin (?unload=idle|immediate)" },
      { method: "POST", path: "/api/client/release", summary: "Release the caller's exclusivity lock and pins" },
      ...Object.keys(cfg.endpoints.upstream).map((name) => ({
        method: "*",
        path: `/upstream/${name}/*`,
        summary: `Scheduled native HTTP passthrough to "${name}"`,
      })),
    ],
  };
}

export function openApiSpec(cfg: ResolvedConfig, _unavailable: Map<string, string>) {
  const chatModels = Object.keys(cfg.endpoints.openai.chat);
  const imageModels = Object.keys(cfg.endpoints.openai.images);
  const sttModels = Object.keys(cfg.endpoints.openai.stt);
  const ttsModels = Object.keys(cfg.endpoints.openai.tts);
  const sdRecipes = Object.values(cfg.enabled)
    .filter((e) => e.adapter === "sd-recipe")
    .map((e) => e.id);
  const cliRecipes = Object.values(cfg.enabled)
    .filter((e) => e.adapter === "cli")
    .map((e) => e.id);

  const stringEnum = (vals: string[]) => (vals.length ? { type: "string", enum: vals } : { type: "string" });
  const loraSchema = {
    type: "array",
    maxItems: MAX_LORAS_PER_REQUEST,
    description: "Adapters to apply, by the ids a model lists under `loras` in /v1/models; omit for the base model",
    items: {
      type: "object",
      required: ["id"],
      properties: { id: { type: "string" }, strength: { type: "number", description: "Defaults to the adapter's declared strength" } },
    },
  };
  /** A public model id, optionally suffixed with a priority class (`<id>:chat|interactive|batch`). */
  const modelWithPriority = (vals: string[]) => ({
    type: "string",
    description: `One of ${vals.join(", ") || "the bound models"}; append :chat, :interactive or :batch to set the priority class (or send X-Priority)`,
    ...(vals.length ? { pattern: `^(${vals.map((v) => v.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})(:(chat|interactive|batch))?$` } : {}),
  });

  return {
    openapi: "3.1.0",
    info: {
      title: "model-service",
      version: "0.1.0",
      description:
        "Single-user, single-host local AI resource manager exposing OpenAI-compatible APIs, durable sd/cli tasks, content-addressed blobs, and scheduled upstream passthrough.",
    },
    paths: {
      "/api": {
        get: { summary: "Compact API discovery index (also at GET /)", responses: { "200": { description: "JSON index" } } },
      },
      "/openapi.json": {
        get: { summary: "This OpenAPI 3.1 document", responses: { "200": { description: "OpenAPI JSON" } } },
      },
      "/api/status": {
        get: { summary: "Live scheduler, devices, exclusivity owner, and active task count", responses: { "200": { description: "Status JSON" } } },
      },
      "/api/registry": {
        get: { summary: "Configured devices, runtimes, profiles, recipes, audio capabilities, and limits", responses: { "200": { description: "Registry JSON" } } },
      },
      "/v1/models": {
        get: { summary: "List enabled OpenAI-compatible models across chat, embeddings, images, and audio", responses: { "200": { description: "Model list" } } },
      },
      "/v1/chat/completions": {
        post: {
          summary: "OpenAI chat completions",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["messages"],
                  properties: {
                    model: modelWithPriority(chatModels),
                    messages: { type: "array", items: { type: "object" } },
                    stream: { type: "boolean" },
                    tools: { type: "array", items: { type: "object" } },
                    lora: loraSchema,
                  },
                },
              },
            },
          },
          responses: { "200": { description: "Chat completion JSON or SSE stream" }, "503": { description: "Unavailable or resource_busy" } },
        },
      },
      "/v1/embeddings": {
        post: {
          summary: "OpenAI embeddings",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: { type: "object", required: ["input"], properties: { model: modelWithPriority(Object.keys(cfg.endpoints.openai.embeddings)), input: {} } },
              },
            },
          },
          responses: { "200": { description: "Embeddings JSON" } },
        },
      },
      "/v1/images/generations": {
        post: {
          summary: "OpenAI image generation (synchronous wrapper over /api/tasks sd)",
          parameters: [
            { name: "Idempotency-Key", in: "header", required: false, schema: { type: "string" } },
            { name: "X-Client-Id", in: "header", required: false, schema: { type: "string" } },
          ],
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["prompt"],
                  properties: {
                    model: { ...stringEnum(imageModels), description: "Defaults to the first bound image model if omitted" },
                    prompt: { type: "string" },
                    n: { type: "integer", minimum: 1, maximum: 16, default: 1 },
                    size: { type: "string", default: "auto", description: '"auto" (1024x1024) or "<width>x<height>" within recipe maxPixels' },
                    response_format: { type: "string", enum: ["b64_json", "url"], default: "b64_json" },
                    seed: { type: "integer", description: "Optional extension for reproducible renders" },
                    lora: loraSchema,
                  },
                },
              },
            },
          },
          responses: {
            "200": {
              description: "Generated PNG image(s)",
              content: {
                "application/json": {
                  schema: {
                    type: "object",
                    properties: {
                      created: { type: "integer" },
                      data: { type: "array", items: { type: "object", properties: { b64_json: { type: "string" }, url: { type: "string" } } } },
                    },
                  },
                },
              },
            },
            "400": { description: "Invalid request" },
            "404": { description: "Unknown image model" },
            "503": { description: "Model unavailable or resource_busy" },
          },
        },
      },
      "/v1/audio/transcriptions": {
        post: {
          summary: "OpenAI speech-to-text (multipart/form-data with file or raw WAV/MP3)",
          requestBody: {
            required: true,
            content: {
              "multipart/form-data": {
                schema: {
                  type: "object",
                  required: ["file"],
                  properties: {
                    file: { type: "string", format: "binary" },
                    model: stringEnum(sttModels),
                    response_format: { type: "string", enum: ["json", "text", "verbose_json"] },
                  },
                },
              },
            },
          },
          responses: { "200": { description: "Transcript" } },
        },
      },
      "/v1/audio/speech": {
        post: {
          summary: "OpenAI text-to-speech",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["input"],
                  properties: {
                    model: stringEnum(ttsModels),
                    input: { type: "string" },
                    voice: { type: "string" },
                    response_format: { type: "string", enum: ["wav", "pcm", "pcm16"], default: "wav" },
                    stream: { type: "boolean", default: false },
                  },
                },
              },
            },
          },
          responses: { "200": { description: "Audio bytes (WAV or PCM16)" } },
        },
      },
      "/api/tasks": {
        post: {
          summary: "Submit a durable async sd (generate or edit) or cli task",
          parameters: [{ name: "X-Client-Id", in: "header", required: true, schema: { type: "string", pattern: "^[\\w.@:-]{1,64}$" } }],
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  oneOf: [
                    {
                      type: "object",
                      required: ["kind", "idempotencyKey", "recipe", "prompt", "width", "height"],
                      properties: {
                        kind: { const: "sd" },
                        idempotencyKey: { type: "string" },
                        recipe: stringEnum(sdRecipes),
                        prompt: { type: "string" },
                        width: { type: "integer", minimum: 64 },
                        height: { type: "integer", minimum: 64 },
                        n: { type: "integer", minimum: 1, maximum: 16 },
                        seed: { type: "integer" },
                        initImage: { type: "string", description: "sha256 of uploaded blob for image editing" },
                        strength: { type: "number" },
                        references: { type: "array", items: { type: "string" }, description: "sha256 blob IDs" },
                        lora: loraSchema,
                        priority: { type: "string", enum: ["interactive", "batch"], default: "interactive" },
                      },
                    },
                    {
                      type: "object",
                      required: ["kind", "idempotencyKey", "recipe", "inputs"],
                      properties: {
                        kind: { const: "cli" },
                        idempotencyKey: { type: "string" },
                        recipe: stringEnum(cliRecipes),
                        inputs: { type: "object" },
                        priority: { type: "string", enum: ["interactive", "batch"], default: "interactive" },
                      },
                    },
                  ],
                },
              },
            },
          },
          responses: { "202": { description: "Task queued" }, "200": { description: "Existing task returned for matching idempotencyKey" } },
        },
      },
      "/api/tasks/check": {
        post: { summary: "Validate a task body without executing it", responses: { "200": { description: "Validation summary" } } },
      },
      "/api/tasks/{id}": {
        get: {
          summary: "Inspect task state and result",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string", format: "uuid" } }],
          responses: { "200": { description: "Task record" }, "404": { description: "Not found" } },
        },
      },
      "/api/tasks/{id}/wait": {
        get: {
          summary: "Long-poll until task finishes or timeoutMs elapses",
          parameters: [
            { name: "id", in: "path", required: true, schema: { type: "string", format: "uuid" } },
            { name: "timeoutMs", in: "query", required: false, schema: { type: "integer", default: 30000, maximum: 300000 } },
          ],
          responses: { "200": { description: "Task record" } },
        },
      },
      "/api/tasks/{id}/cancel": {
        post: {
          summary: "Cancel a queued or running task",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string", format: "uuid" } }],
          responses: { "200": { description: "Cancellation result" } },
        },
      },
      "/api/tasks/{id}/ack": {
        post: {
          summary: "Acknowledge and delete a finished task record",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string", format: "uuid" } }],
          responses: { "200": { description: "Ack result" } },
        },
      },
      "/api/blobs/{sha256}": {
        put: {
          summary: "Upload raw binary blob verified against sha256",
          parameters: [{ name: "sha256", in: "path", required: true, schema: { type: "string", pattern: "^[0-9a-f]{64}$" } }],
          requestBody: { required: true, content: { "application/octet-stream": { schema: { type: "string", format: "binary" } } } },
          responses: { "201": { description: "Stored" } },
        },
        get: {
          summary: "Download stored blob",
          parameters: [{ name: "sha256", in: "path", required: true, schema: { type: "string", pattern: "^[0-9a-f]{64}$" } }],
          responses: { "200": { description: "Raw bytes" }, "404": { description: "Not found" } },
        },
      },
      "/api/prewarm": {
        post: {
          summary: "Prewarm an engine or runtime",
          requestBody: {
            required: true,
            content: { "application/json": { schema: { type: "object", required: ["target"], properties: { target: { type: "string" }, priority: { type: "string", enum: ["interactive", "batch"] } } } } },
          },
          responses: { "200": { description: "Prewarm result" } },
        },
      },
      "/api/pins": {
        get: { summary: "List active dynamic model pins", responses: { "200": { description: "Active pins" } } },
        post: {
          summary: "Pin a model resident (loads it if needed)",
          requestBody: {
            required: true,
            content: {
              "application/json": {
                schema: {
                  type: "object",
                  required: ["model"],
                  properties: {
                    model: { type: "string", description: "Published model id or enabled entry id" },
                    ttlMs: { type: "integer", minimum: 1000, description: "Pin TTL in ms (clamped to policy.pins.maxTtlMs)" },
                    onRelease: { type: "string", enum: ["idle", "immediate"], default: "idle" },
                  },
                },
              },
            },
          },
          responses: {
            "201": { description: "Pin created or refreshed" },
            "400": { description: "Invalid model or parameters" },
            "404": { description: "Unknown model" },
            "503": { description: "Unavailable, resource_busy, or insufficient_vram" },
          },
        },
      },
      "/api/pins/{id}": {
        delete: {
          summary: "Release a pin",
          parameters: [
            { name: "id", in: "path", required: true, schema: { type: "string", format: "uuid" } },
            { name: "unload", in: "query", required: false, schema: { type: "string", enum: ["idle", "immediate"] } },
          ],
          responses: { "200": { description: "Released" }, "403": { description: "Owned by another client" }, "404": { description: "Not found" } },
        },
      },
      "/api/pins/{id}/renew": {
        post: {
          summary: "Extend a pin's TTL",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string", format: "uuid" } }],
          responses: { "200": { description: "Updated pin" }, "403": { description: "Owned by another client" }, "404": { description: "Not found" } },
        },
      },
      "/api/pins/{id}/hold": {
        get: {
          summary: "Attach an SSE keepalive stream whose disconnect immediately releases the pin",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string", format: "uuid" } }],
          responses: { "200": { description: "text/event-stream keepalive" }, "403": { description: "Owned by another client" }, "404": { description: "Not found" } },
        },
      },
      "/api/client/release": {
        post: { summary: "Release the exclusivity lock and pins", responses: { "200": { description: "Release result" } } },
      },
    },
  };
}
