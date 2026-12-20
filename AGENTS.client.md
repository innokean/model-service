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

- Discover routes with `GET /api` or `GET /openapi.json`. In `GET /api/registry`, choose an available row from `operations.chat`, `operations.embeddings`, `operations.images`, `operations.stt` or `operations.tts`. Send its `id` as `model`. The same name can have different targets and availability across operations; `GET /v1/models` can merge them.
- Use `roles` and `tags` to choose a chat alias. A role such as `judge` is a hint, not necessarily a public model name. Check `reasonCode` on unavailable rows. `available: true` does not guarantee free devices; inspect `GET /api/status` for live state.
- Use `POST /v1/images/generations` for text-to-image generation (`prompt`, `model`, optional `n`, `size`, `response_format` of `"b64_json"` or `"url"`, optional `seed`). Choose an image row with `generate` in `modes` and keep width × height within `maxPixels` (`max_pixels` in `GET /v1/models`).
- Use `POST /api/tasks` for image editing (`initImage` / `references`), CLI recipes, or async jobs: upload binary inputs via `PUT /api/blobs/<sha256>` (`Content-Type: application/octet-stream`), submit the task with `X-Client-Id` and a unique `idempotencyKey`, long-poll `GET /api/tasks/<id>/wait?timeoutMs=300000`, and download outputs from `GET /api/blobs/<sha256>`.
- Pass header `Idempotency-Key` on `POST /v1/images/generations` (and reuse `idempotencyKey` on `POST /api/tasks`) when retrying after a timeout or disconnect so an in-flight render is not duplicated.
- Expect a 15–60 second engine swap when switching between LLM chat and image generation on a single-GPU host; wait for the response instead of cancelling and retrying early.
- For service-managed LoRA, select an available adapter from the operation's `loras` list. Send `lora: [{ "id": "<id>", "strength": 0.8 }]` on chat, image generation or an SD task. Stay within `range`, omit `strength` for the default and omit `lora` for the base model. Generic HTTP chat does not advertise service-managed adapters.

## Switching between chat, image tools and a judge

- Leave primary turns at the default `chat` priority. Finish reading the stream and assemble tool-call arguments by index before waiting for work on the same GPU.
- For a render, send `kind: "sd"`, the enabled `recipe` ID (`target` on a published image row), `prompt`, `width`, `height`, `priority: "interactive"` and the main conversation's `sessionId` in the task body. Use a new idempotency key for each distinct render. After `committed`, save the image bytes and seed before `POST /api/tasks/<id>/ack`.
- For a one-off judge, keep the same `X-Client-Id`, use a separate `X-Session-Id` and send `X-Priority: interactive` with the exact published chat ID. This keeps the primary model as the preferred idle target. Generic HTTP servers receive the original model string and may reject a `:interactive` suffix. Use `X-Priority: batch` for background calls.
- Resume the primary chat directly with its original session, ordered history and tools. Include the assistant's tool call and the actual result as a `tool` message with matching `tool_call_id`. An HTTP session ID neither restores history nor guarantees KV cache reuse. Do not wait for the primary engine to reload before sending the next turn.
