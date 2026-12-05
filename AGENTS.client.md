# Using `model-service` (Agent Client Guide)

Include or reference this file in your agent harness (such as OpenCode or Hermes) when the agent calls a running `model-service` instance (default `http://127.0.0.1:8095`).

## Session identity (`X-Client-Id`)

- Send header `X-Client-Id` on every HTTP request to `model-service`, including OpenAI routes, `/api/tasks`, `/api/blobs`, and `/upstream/*`.
- Use `$MODEL_SERVICE_CLIENT_ID` whenever that environment variable is set; your harness and child tools inherit it so they share one lock.
- When `$MODEL_SERVICE_CLIENT_ID` is not set, generate one session-specific ID at the start of the session (1–64 chars of `[A-Za-z0-9_.@:-]`, such as `agent-7f3a9c`) and reuse that exact ID on every request and shell command in the session. Do not use a shared static name like `opencode` or `hermes`, because separate instances of the same app must have distinct IDs.
- Never copy `active_client` from a `503 resource_busy` response into your own `X-Client-Id`, and never call `/admin/*` to force-release another client. Stop and report the owning `active_client` to the user so they can close that app or release it.
- Call `POST /api/client/release` with your `X-Client-Id` when you finish a batch of work and no requests are in flight so another app does not have to wait out the idle timeout.

## Discovering capabilities and calling endpoints

- Query `GET /api` (or `GET /openapi.json`) and `GET /v1/models` before guessing routes, model names, or recipe limits. Query `GET /api/status` to inspect the active engine and exclusivity owner.
- Use `POST /v1/images/generations` for standard text-to-image generation (`prompt`, optional `model`, `n`, `size`, `response_format` of `"b64_json"` or `"url"`, optional `seed`). Check each image model's `max_pixels` in `GET /v1/models` or `GET /api/registry` before choosing `size`.
- Use `POST /api/tasks` for image editing (`initImage` / `references`), CLI recipes, or async jobs: upload binary inputs via `PUT /api/blobs/<sha256>` (`Content-Type: application/octet-stream`), submit the task with `X-Client-Id` and a unique `idempotencyKey`, long-poll `GET /api/tasks/<id>/wait?timeoutMs=300000`, and download outputs from `GET /api/blobs/<sha256>`.
- Pass header `Idempotency-Key` on `POST /v1/images/generations` (and reuse `idempotencyKey` on `POST /api/tasks`) when retrying after a timeout or disconnect so an in-flight render is not duplicated.
- Expect a 15–60 second engine swap when switching between LLM chat and image generation on a single-GPU host; wait for the response instead of cancelling and retrying early.
