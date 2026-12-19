import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { EnabledLlama } from "./config/types.ts";
import { normalizeChat, sanitizeSchema } from "./normalize.ts";

function llamaEntry(patch: Partial<EnabledLlama> = {}): EnabledLlama {
  return {
    id: "qwen3.8",
    recipeId: "llm/qwen3.8-27b",
    adapter: "llama",
    binary: "llama",
    binaryPath: "/usr/bin/llama-server",
    name: "Qwen",
    devices: ["gpu0"],
    deviceClaims: [{ device: "gpu0", sharing: "exclusive" }],
    devicePolicy: "all",
    declaredDevices: ["gpu0"],
    files: {},
    fileRefs: {},
    model: "/m.gguf",
    context: 65536,
    ctxCheckpoints: 8,
    slots: { count: 2, window: "shared", sideReserve: 16384, routing: "tools-on-0", persist: { slot: 0, skipIfClean: true } },
    args: [],
    env: {},
    isolation: { mode: "direct" },
    readyTimeoutMs: 60000,
    input: ["text", "image"],
    tools: true,
    thinking: { budgetTokens: 1024, budgetMessage: "\nStop.\n" },
    embeddings: false,
    loras: {},
    tags: [],
    ...patch,
  };
}

describe("normalizeChat", () => {
  it("rewrites developer role, moves tool-result images, sanitizes boolean items, and sets slot/thinking", () => {
    const { payload, changes } = normalizeChat(
      {
        model: "qwen3.8-27b",
        messages: [
          { role: "developer", content: "sys" },
          { role: "tool", content: [{ type: "text", text: "ok" }, { type: "image_url", image_url: { url: "data:image/png;base64,AA==" } }] },
        ],
        tools: [{ type: "function", function: { parameters: { type: "array", items: false } } }],
      },
      llamaEntry(),
      "0",
    );
    const msgs = payload.messages as { role: string; content: unknown }[];
    assert.equal(msgs[0]!.role, "system");
    assert.equal(msgs[1]!.role, "tool");
    assert.equal(msgs[1]!.content, "ok");
    assert.equal(msgs[2]!.role, "user");
    assert.equal(payload.id_slot, 0);
    assert.equal(payload.thinking_budget_tokens, 1024);
    assert.equal((payload.tools as [{ function: { parameters: { maxItems: number; items?: unknown } } }])[0].function.parameters.maxItems, 0);
    assert.equal((payload.tools as [{ function: { parameters: { items?: unknown } } }])[0].function.parameters.items, undefined);
    assert.ok(changes.length >= 4);
  });

  it("omits id_slot for single-slot non-persistent llama entries and respects enable_thinking:false", () => {
    const eph = llamaEntry({ slots: { count: 1, window: "shared", sideReserve: 0, routing: "none", persist: "none" } });
    const { payload } = normalizeChat(
      { model: "pe", messages: [{ role: "user", content: "hi" }], chat_template_kwargs: { enable_thinking: false } },
      eph,
      "0",
    );
    assert.equal("id_slot" in payload, false);
    assert.equal("thinking_budget_tokens" in payload, false);
  });

  it("sanitizeSchema preserves prefixItems when dropping boolean items", () => {
    const changes: string[] = [];
    const out = sanitizeSchema({ type: "array", prefixItems: [{ type: "number" }], items: false }, "root", changes) as Record<string, unknown>;
    assert.equal("items" in out, false);
    assert.equal("maxItems" in out, false);
    assert.ok(Array.isArray(out.prefixItems));
  });
});
