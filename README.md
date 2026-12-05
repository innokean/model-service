# model-service

A single-user, single-host local AI resource manager for Linux. It owns GPUs and CPU inference pools, loads and unloads `llama.cpp`, `sd.cpp`, generic HTTP engines, and one-shot CLI tools from declarative recipes, and serves OpenAI-compatible, passthrough, and durable task APIs.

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
cp .env.example .env          # optional: override MODEL_SERVICE_MODELS_DIR, binary paths, etc.
npm run bootstrap             # initializes tools/hf/.venv (via uv if needed), checks binaries,
                              # downloads missing weights, installs & starts model-service.service
```

What `npm run bootstrap` does — and does **not** do:
- Installs `~/.config/systemd/user/model-service.service` and **starts** it for the current session.
- Does **not** run `systemctl --user enable` (so it will not auto-start on login unless you opt in).
- Never overwrites an existing conflicting unit file.

To enable auto-start on login or manage the service directly:

```bash
systemctl --user enable model-service    # start automatically on login
systemctl --user start model-service
systemctl --user stop model-service
systemctl --user restart model-service
systemctl --user status model-service
journalctl --user -u model-service -f
```

## Ongoing configuration & updates (`npm run setup`)

After initial bootstrap, make all configuration, recipe, and systemd unit changes through `npm run setup`:

```bash
npm run setup -- init              # copy config/host.json -> ignored config/host.local.json
npm run setup -- hf                # create or sync tools/hf/.venv via uv
npm run setup -- check             # offline preflight: config, hf, nvidia-smi, binaries, models, systemd diff
npm run setup -- recipes           # list enabled recipes and available templates
npm run setup -- recipes enable pe-vl --recipe pe/qwen-vl-8b --devices gpu1,gpu0 --device-policy first-configured
npm run setup -- recipes disable pe-vl
npm run setup -- systemd --show    # print generated model-service.service unit
npm run setup -- systemd --diff    # diff installed unit vs current config/.env
npm run setup -- systemd --update  # safely update unit (requires service stopped) + daemon-reload
```

### Adding new recipes

1. Add a template under `recipes/` (shared) or `recipes.local/` (gitignored local), or pick an existing template from `npm run setup -- recipes`.
2. Make sure you have a private host config: `npm run setup -- init` and set `MODEL_SERVICE_CONFIG=config/host.local.json` in `.env`. (`npm run setup -- recipes enable/disable` refuses to edit tracked `config/host.json`.)
3. Enable the recipe (`npm run setup -- recipes enable ...` or edit `config/host.local.json` directly).
4. Stop the service, install missing model files, and start it again:

```bash
systemctl --user stop model-service
npm run models -- install
systemctl --user start model-service
```

### Updating `model-service` configuration or `.env`

- **Host JSON edits only** (`config/host.local.json` — recipes, parameters, endpoints): `systemctl --user restart model-service` (install any newly added weights while stopped first).
- **`.env` / path / binary / device / `--config` changes** (values baked into the systemd unit):

```bash
systemctl --user stop model-service
npm run setup -- systemd --diff
npm run setup -- systemd --update
systemctl --user start model-service
```

## HTTP API

Explore the live server at any time without reading source code:

- `GET /` or `GET /api`: compact JSON index of routes, capabilities, enabled models/recipes, and `X-Client-Id` exclusivity metadata.
- `GET /openapi.json`: OpenAPI 3.1 schema populated with the active config's models and recipes.
- `GET /api/registry` and `GET /api/status`: detailed device/runtime/recipe metadata and live scheduler state.
- OpenAI-compatible endpoints: `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/embeddings`, `POST /v1/images/generations`, `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`.
- Durable async tasks & blobs: `POST /api/tasks` (image generate/edit and CLI recipes; requires `X-Client-Id`), `GET /api/tasks/{id}/wait`, `PUT`/`GET /api/blobs/{sha256}`, plus scheduled `/upstream/<name>/*` passthrough.

## Other commands

```bash
npm run models -- list             # list enabled recipes and available templates
npm run models -- check            # offline read-only check of canonical files and hard links
npm run models -- install [id...]  # download missing files for all or selected enabled recipes
npm run ctl -- status              # inspect running daemon (or: start / stop / pin / unpin / tasks)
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
