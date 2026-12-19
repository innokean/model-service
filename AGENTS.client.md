# Using `model-service` (Agent Client Guide)

Include or reference this file in your agent harness (such as OpenCode or Hermes) when the agent calls a running `model-service` instance (default `http://127.0.0.1:8095`).

## Session identity (`X-Client-Id`)

- Send header `X-Client-Id` on every HTTP request to `model-service`, including OpenAI routes, `/api/tasks`, `/api/blobs`, and `/upstream/*`.
- Use `$MODEL_SERVICE_CLIENT_ID` whenever that environment variable is set; your harness and child tools inherit it so they share one lock.
- When `$MODEL_SERVICE_CLIENT_ID` is not set and your own LLM turns run on `model-service`, read `exclusivity.activeClient` from `GET /api/status` once and pass that exact value as `X-Client-Id` on your tool requests so they share your harness's lock.
- When `$MODEL_SERVICE_CLIENT_ID` is not set and your LLM runs elsewhere (not on `model-service`), generate one session-specific ID at the start of the session (1–64 chars of `[A-Za-z0-9_.@:-]`, such as `agent-7f3a9c`) and reuse it on every request in the session. Do not use a shared static app name like `opencode` or `hermes`.
- When a request returns `503 resource_busy`, stop and report the owning `active_client` (and `devices`, when listed) to the user so they can close that app or release it. Never copy `active_client` from a `503` error and never call `/admin/*` to force-release another client.
- Do not call `POST /api/client/release` while your own harness session is still running on `model-service`; the idle timeout releases the lock after the session ends. Call `POST /api/client/release` only when your LLM runs elsewhere and you are done using `model-service`.
- On multi-turn chat requests (especially parallel or template-driven subagents that share a system prompt), send a unique per-conversation `X-Session-Id` header so separate conversations do not collide on llama KV slot ownership.

## Discovering capabilities and calling endpoints

- Query `GET /api` (or `GET /openapi.json`) and `GET /v1/models` before guessing routes, model names, or recipe limits. Query `GET /api/status` to inspect the active engine and exclusivity owner.
- Use `POST /v1/images/generations` for standard text-to-image generation (`prompt`, optional `model`, `n`, `size`, `response_format` of `"b64_json"` or `"url"`, optional `seed`). Check each image model's `max_pixels` in `GET /v1/models` or `GET /api/registry` before choosing `size`.
- Use `POST /api/tasks` for image editing (`initImage` / `references`), CLI recipes, or async jobs: upload binary inputs via `PUT /api/blobs/<sha256>` (`Content-Type: application/octet-stream`), submit the task with `X-Client-Id` and a unique `idempotencyKey`, long-poll `GET /api/tasks/<id>/wait?timeoutMs=300000`, and download outputs from `GET /api/blobs/<sha256>`.
- Pass header `Idempotency-Key` on `POST /v1/images/generations` (and reuse `idempotencyKey` on `POST /api/tasks`) when retrying after a timeout or disconnect so an in-flight render is not duplicated.
- Expect a 15–60 second engine swap when switching between LLM chat and image generation on a single-GPU host; wait for the response instead of cancelling and retrying early.
- Choose a model from `GET /v1/models`: each record carries `capabilities`, `description`, and `tags` (for example `["medical", "consult"]`) next to `context_length`, `input_modalities`, and `available`. Prefer the model whose tags match the task over guessing from the id; when `available` is false, `reason` says why.
- A model record's `loras` list names the LoRA adapters it can apply (`id`, default `strength`, allowed `range`, `available`). Send `lora: [{ "id": "<id>", "strength": 0.8 }]` on `POST /v1/chat/completions`, `POST /v1/images/generations`, or an sd task to switch them on for that request only; omit `strength` for the default, omit `lora` for the base model. Models with an empty `loras` list refuse the field.
- Set the priority class of a chat or embeddings call with the `X-Priority` header or a `:chat`, `:interactive`, or `:batch` suffix on `model` (for example `medgemma-2-26b-a4b:interactive`). `chat` is the default and makes that model the one the GPU returns to when idle; use `:interactive` for a one-off consult of another model so the GPU returns to your primary chat model afterwards; use `:batch` for background work that may wait behind everything else.
