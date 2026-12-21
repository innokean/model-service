# model-service

A single-user, single-host local AI resource manager for Linux. It owns GPUs and CPU inference pools, loads and unloads `llama.cpp`, `sd.cpp`, generic HTTP engines, and one-shot CLI tools from declarative recipes, and serves OpenAI-compatible, passthrough, and durable task APIs.

Motivation:
- agentic harnesses are very powerful interfaces able to solve a multitude of problems (coding, image generation, video creation)
- running models locally has many advantages but you are typically constrained by limited resources
- services like llama.cpp or sd.cpp are very efficient at what they are doing but lock your precious GPU resource

So the perpose of `model-serive` is juggle these service for you while minimizing the swapping overhead.

See [docs/config-v2.md](docs/config-v2.md) for the full configuration specification.

## Prerequisites

- Linux with **Node 24+** and `npm`.
- **NVIDIA GPU + `nvidia-smi`** (for GPU devices).
- **Operator-managed engine binaries** (`llama-server`, `sd-server`, or custom binaries) on `PATH` or configured via `.env` / host config. `model-service` never compiles or downloads native binaries.
- **`uv`** (recommended) to create the repo-local Hugging Face CLI venv (`tools/hf/.venv/bin/hf`) for downloading model weights. Alternatively, install `hf` globally on `PATH` or set `HF_BIN`.

## Quick start (fresh checkout)

`npm run bootstrap` is intended to be run **once** on a fresh checkout. Out of the box, `config/host.json` enables `qwen3.8` (Qwen 3.8 27B), `qwen-image-21`, and `qwen-image-21-turbo` on `gpu0`, plus `lfm3` audio on `cpu`.

```bash
npm install
cp .env.example .env    # optional: override MODEL_SERVICE_MODELS_DIR, binary paths, etc.
npm run bootstrap
```

What `npm run bootstrap` does:
- Initializes tools/hf/.venv (via uv if needed), checks binaries, downloads missing model weights.
- Installs `~/.config/systemd/user/model-service.service` and **starts** it for the current session.
- Never overwrites an existing conflicting unit file.

It does **not** run `systemctl --user enable` (so it will not auto-start on login unless you opt in).
Enable auto-start on login and start the service:
```bash
systemctl --user enable model-service
systemctl --user start model-service
```

Finally, point your harness to the service. Here is an example configuration for Opencode:
```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "model-service": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Model Service",
      "options": { "baseURL": "http://127.0.0.1:8095/v1", "timeout": false },
      "models": {
        "qwen3.8-27b": { "name": "Qwen3.8-27B", "limit": { "context": 114688, "output": 16384 }, "attachment": true }
      }
    }
  }
}
```
Once the agent is running, ask it to read `AGENTS.client.md` and it should be able to figure out on its own how to use the API and generate images using diffusion models. 


## Configuration & updates

### `npm run setup`

After initial bootstrap, make all configuration, recipe, and systemd unit changes through `npm run setup`:

```bash
npm run setup -- init              # copy config/host.json -> ignored config/host.local.json
npm run setup -- hf                # create or sync tools/hf/.venv via uv
npm run setup -- check             # offline preflight: config, hf, nvidia-smi, binaries, models, systemd diff
npm run setup -- recipes           # list enabled recipes and available templates
npm run setup -- recipes enable pe-vl --recipe pe/qwen-vl-8b --devices gpu1,gpu0 --device-policy first-configured
npm run setup -- recipes publish pe-vl --chat pe      # bind an enabled entry under a public model id
npm run setup -- recipes unpublish pe                 # remove that binding (entry stays enabled)
npm run setup -- recipes disable pe-vl
npm run setup -- systemd --show    # print generated model-service.service unit
npm run setup -- systemd --diff    # diff installed unit vs current config/.env
npm run setup -- systemd --update  # safely update unit (requires service stopped) + daemon-reload
```

### Service management

Disable/Enable auto-start on login or manage the service directly:
```bash
systemctl --user stop model-service
systemctl --user disable model-service
systemctl --user enable model-service
systemctl --user start model-service
systemctl --user restart model-service
systemctl --user status model-service
journalctl --user -u model-service -f
```

### Adding new recipes

1. Add a template under `recipes/` (shared) or `recipes.local/` (gitignored local), or pick an existing template from `npm run setup -- recipes`. Give it a `description` and `tags` so clients can pick it from `GET /v1/models`. LoRA adapters go in the recipe's `loras` block (`{ "<id>": { "file": "hf://...", "strength": 0.8 } }`; GGUF for llama entries, any sd.cpp-supported format for `sd-recipe`); `models check/install` then covers them like any other file, and clients switch them on per request with `lora: [{ "id": "<id>", "strength": 0.8 }]`. See [docs/config-v2.md](docs/config-v2.md) §5 and §8.
2. Make sure you have a private host config: `npm run setup -- init` and set `MODEL_SERVICE_CONFIG=config/host.local.json` in `.env`. (`npm run setup -- recipes enable/disable/publish` refuse to edit tracked `config/host.json`.)
3. Enable the recipe (`npm run setup -- recipes enable ...` or edit `config/host.local.json` directly). A standalone `llama` entry is published under its own id by default (`--model-id` renames it, `--internal` skips it); router models, `http`, and `sd-recipe` entries are published explicitly with `recipes publish <id> --chat <public-id>` (or `--embeddings`, `--stt`, `--tts`, `--images`). An existing `enable.<id>` is never overwritten without `--force`.
4. Install missing model files and reload the running service (the installer only adds files, so the service may keep running):

```bash
npm run models -- install
npm run modelctl -- reload
curl -s http://127.0.0.1:8095/v1/models | jq '.data[] | {id, description, tags, available}'
```

`npm run setup -- check` prints non-fatal endpoint hints: chat-capable entries nobody can reach, `endpoints.roles` targets without a chat alias, and alias groups that share one entry. Re-point an alias (for example `medical`) to another entry with `recipes publish <entry> --chat medical --force`; clients keep calling `medical`.

### Updating `model-service` configuration or `.env`

- **Host JSON edits only** (`config/host.local.json` — recipes, parameters, endpoints, policy, device homes): `npm run modelctl -- reload` (or `POST /admin/reload`, or `kill -HUP`). Only engines whose launch changed restart; everything else keeps running. The reload refuses (with the list of blockers) when `listen`, `dataRoot`, `modelsDir`, `slots`, or a device's hardware identity changed, so those still need `systemctl --user restart model-service`.
- **`.env` / path / binary / device / `--config` changes** (values baked into the systemd unit):

```bash
systemctl --user stop model-service
npm run setup -- systemd --diff
npm run setup -- systemd --update
systemctl --user start model-service
```

## HTTP API

Explore the live server at any time without reading source code:

- `GET /` or `GET /api`: compact JSON index of routes, capabilities, enabled models/recipes (including chat `roles`), and `X-Client-Id` exclusivity metadata.
- `GET /openapi.json`: OpenAPI 3.1 schema populated with the active config's models and recipes.
- `GET /api/registry`: choose a public `id` from `operations.chat`, `embeddings`, `images`, `stt`, or `tts`. The same name can point to different engines for different operations. Check `available` on that row; use `GET /api/status` for residency, queues and client ownership. See [endpoint bindings and discovery](docs/config-v2.md#8-endpoints--extensions).
- OpenAI-compatible endpoints: `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/embeddings`, `POST /v1/images/generations`, `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`. Set `X-Priority` on chat or embeddings calls (`chat`, `interactive`, `batch`). Where the operation advertises `loras`, select adapters per request with `lora`.
- Publish router models through supported OpenAI operations on the hosted child. Raw `/upstream` routes cannot select a router child. The OpenAI images endpoint requires an SD recipe; expose other HTTP image servers through an explicit `/upstream` binding.
- Durable async tasks, blobs, and residency pins: `POST /api/tasks` (image generate/edit and CLI recipes; requires `X-Client-Id`), `GET /api/tasks/{id}/wait`, `PUT`/`GET /api/blobs/{sha256}`, `/api/pins` (TTL/SSE-held residency pins), plus scheduled `/upstream/<name>/*` passthrough.

### Agent harnesses (OpenCode, Hermes, etc.)

Give agent clients [AGENTS.client.md](AGENTS.client.md) so they discover the API cleanly and send a consistent per-session `X-Client-Id`. To isolate multiple instances of the same harness while letting each instance's child tools share its lock, launch each instance with a unique `MODEL_SERVICE_CLIENT_ID` (for example `MODEL_SERVICE_CLIENT_ID="opencode-$$" exec opencode "$@"`) and configure the provider's custom headers to send `X-Client-Id` from that variable.

`npm run modelctl -- clients` prints ready-made Hermes, pi, and OpenCode provider blocks from the live `GET /v1/models` list (chat-capable models only, with their descriptions). Each model's `context` window and `input` modalities come from its recipe; an `http` recipe should declare both, or the blocks assume a modest text-only window. The OpenCode block adds an `<id>:interactive` consult entry only for models that are not served by a generic HTTP engine, which receives the model string unchanged; for those it prints a note to send `X-Priority: interactive` with the exact id instead.

### Multiple models in OpenCode

Set `MODEL_SERVICE_CLIENT_ID` before launching OpenCode as shown above. For OpenCode versions using the `provider`/`options` format, keep the primary model as the default and add a specialist (here `medgemma-2-26b-a4b`, published as `medical`) plus a client-side `:interactive` variant for consults:

```jsonc
// ~/.config/opencode/opencode.jsonc
{
  "provider": {
    "model-service": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "model-service",
      "options": { "baseURL": "http://127.0.0.1:8095/v1", "timeout": false, "headers": { "X-Client-Id": "{env:MODEL_SERVICE_CLIENT_ID}" } },
      "models": {
        "qwen3.8-27b": { "name": "Qwen3.8 27B", "limit": { "context": 65536, "output": 16384 } },
        "medical": { "name": "MedGemma", "limit": { "context": 32768, "output": 8192 } },
        "medical:interactive": { "name": "MedGemma (consult)", "limit": { "context": 32768, "output": 8192 } }
      }
    }
  }
}
```

- With Qwen as the last chat, selecting `medical` changes the preferred idle return target. Selecting `medical:interactive` preserves Qwen as the target, provided the host publishes only `medical`. An exact published name wins over suffix parsing.
- For a **strict HTTP upstream**, send `model: "medical"` and `X-Priority: interactive` on the consult alone. The gateway forwards the original model string to generic HTTP chat servers, which may reject `medical:interactive`. If the harness only supports provider-wide headers, keep the primary provider at its default priority and use a separate provider for consults with the same `X-Client-Id`.
- To let a different client use another device while the harness holds `gpu0`, set `policy.exclusivity.mode` to `"per-device"` (see `docs/config-v2.md` §7).
- Placement trade-off: a specialist placed on `gpu0` next to the primary model swaps it out (15–60 s each way); a small specialist attached to the `aux` router on a second GPU runs alongside it with no swap.

### Render, consult a judge, then resume coding

Keep one `X-Client-Id` across the harness and its tools. For example, with `primary` and `judge` published for chat and an enabled SD recipe:

1. Stream a normal `chat` turn on `primary` with `X-Session-Id: main-42`. Reassemble the tool call, including its ID and argument fragments, and finish reading the stream before waiting for the GPU.
2. Submit the requested image to `POST /api/tasks` with `kind: "sd"`, the enabled `recipe` ID, `prompt`, `width`, `height`, `priority: "interactive"`, `sessionId: "main-42"` and a new `idempotencyKey`. Wait for `committed`, download the image blob and save its seed before acknowledging the task.
3. Ask `judge` for feedback with `X-Priority: interactive` and a separate `X-Session-Id`. For visual review, supply the image in a format the judge accepts. A local blob ID alone does not send pixels. If needed, submit a revised render with a new key.
4. Resume `primary` on `main-42` with the original ordered messages and tools, the assistant's tool call and a `tool` message matching its `tool_call_id`. Include the actual result in that message.

The judge can claim multiple devices without becoming the preferred chat. A fresh HTTP chat session does not trigger an eager reload after each render. The next request can switch engines directly, or the scheduler can return to the preferred chat after `idleReturnMs`. The harness preserves history; a successful resume does not imply that the engine restored its KV cache.

## Other commands

```bash
npm run models -- list             # list enabled recipes and available templates
npm run models -- check            # offline read-only check of canonical files and hard links
npm run models -- install [id...]  # download missing files for all or selected enabled recipes
npm run modelctl -- status         # inspect running daemon (or: registry / drain / resume / release / reload / shutdown / clients)
npm test                           # CPU / fake-engine test suite
npm run typecheck                  # TypeScript strict check
```

## Testing as a different Linux user

When testing from a fresh account on the same host:
- **Stop any existing GPU owner first** (e.g., `studio-backend.service` or another user's `model-service.service`). The singleton socket `\0model-service` is kernel-wide and prevents two `model-service` instances from running simultaneously, while a different daemon (such as `studio-backend`) would compete for VRAM.
- **Use a real user systemd session** (`ssh testuser@localhost` or `machinectl shell testuser@`), not plain `su`/`sudo`, so `XDG_RUNTIME_DIR` and `systemd --user` exist.
- **Shared model directory caveat**: `sd-server` requires hard links under `MODEL_SERVICE_MODELS_DIR/derived/sdroot/`. With Linux `fs.protected_hardlinks=1` (default), a second user cannot hard-link files owned by another user. Either give the test user its own `MODEL_SERVICE_MODELS_DIR`, or share pre-created `derived/sdroot/` read-only while pointing `MODEL_SERVICE_DATA_DIR` to a user-writable directory.

## Configuration & storage layout

- `recipes/`: reusable recipe templates (`llm/`, `sd/`, `audio/`, `pe/`, `http/`, `cli/`).
- `recipes.local/`: ignored operator-local recipes.
- `config/host.json`: public default single-GPU + CPU host configuration (`qwen3.8`, `qwen-image-21`, `qwen-image-21-turbo`, `lfm3`).
- `config/host.local.json`: ignored private host config, selected via `--config` or `MODEL_SERVICE_CONFIG` (alias `BACKEND_CONFIG`).
- `tools/hf/pyproject.toml`: `uv`-managed project for the `hf` CLI (`tools/hf/.venv`, gitignored).
- `MODEL_SERVICE_MODELS_DIR` (default `./models`):
  - `hf/<org>/<repo>/<original-path>`: canonical Hugging Face downloads shared across recipes.
  - `local/`: conventional directory for manually supplied files (referenced by absolute path).
  - `derived/sdroot/`: generated category hard links required by `sd-server` (no payload copies).
