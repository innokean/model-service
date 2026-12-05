import type { EnabledLlama } from "./config/types.ts";

/**
 * Request normalization for llama-server:
 * - Maps `developer` role to `system`.
 * - Moves tool-result images to a following `user` message (llama.cpp rejects images in `tool`).
 * - Strips boolean `items` from JSON Schemas in tool definitions.
 * - Injects default thinking budget when configured and thinking is not disabled.
 * - Sets `id_slot` when multiple slots or slot persistence are configured.
 */

type Json = Record<string, unknown>;

interface Part {
  type: string;
  text?: string;
  image_url?: unknown;
}

export function sanitizeSchema(node: unknown, path: string, changes: string[]): unknown {
  if (Array.isArray(node)) return node.map((n, i) => sanitizeSchema(n, `${path}/${i}`, changes));
  if (node === null || typeof node !== "object") return node;
  const out: Json = {};
  for (const [k, v] of Object.entries(node as Json)) {
    if (k === "items" && typeof v === "boolean") {
      changes.push(`dropped boolean items at ${path}`);
      if (v === false && !("prefixItems" in (node as Json))) out.maxItems = 0;
      continue;
    }
    out[k] = sanitizeSchema(v, `${path}/${k}`, changes);
  }
  return out;
}

function moveToolImages(messages: Json[], changes: string[]): Json[] {
  const out: Json[] = [];
  let pending: Part[] = [];
  const flush = () => {
    if (pending.length === 0) return;
    out.push({ role: "user", content: [{ type: "text", text: "Images from the tool results above:" }, ...pending] });
    changes.push(`moved ${pending.length} tool-result image(s) to a user message`);
    pending = [];
  };
  for (const m of messages) {
    if (m.role !== "tool") flush();
    if (m.role === "tool" && Array.isArray(m.content)) {
      const parts = m.content as Part[];
      const images = parts.filter((p) => p.type === "image_url");
      if (images.length > 0) {
        const text = parts
          .filter((p) => p.type === "text")
          .map((p) => p.text ?? "")
          .join("\n");
        out.push({ ...m, content: text || "(image result attached below)" });
        pending.push(...images);
        continue;
      }
    }
    out.push(m);
  }
  flush();
  return out;
}

export function normalizeChat(body: Json, entry: EnabledLlama, lane: string): { payload: Json; changes: string[] } {
  const changes: string[] = [];
  const payload: Json = { ...body };
  if (Array.isArray(body.messages)) {
    let messages = (body.messages as Json[]).map((m) => {
      if (m.role !== "developer") return m;
      changes.push("developer role sent as system");
      return { ...m, role: "system" };
    });
    messages = moveToolImages(messages, changes);
    payload.messages = messages;
  }
  if (Array.isArray(body.tools)) payload.tools = sanitizeSchema(body.tools, "tools", changes);
  if (entry.thinking) {
    const kwargs = body.chat_template_kwargs as { enable_thinking?: boolean } | undefined;
    if (kwargs?.enable_thinking !== false && body.thinking_budget_tokens === undefined) {
      payload.thinking_budget_tokens = entry.thinking.budgetTokens;
      payload.reasoning_budget_message = entry.thinking.budgetMessage;
      changes.push(`thinking budget ${entry.thinking.budgetTokens}`);
    }
  }
  if (entry.slots.count > 1 || entry.slots.persist !== "none") {
    payload.id_slot = Number(lane);
  }
  payload.cache_prompt = true;
  return { payload, changes };
}
