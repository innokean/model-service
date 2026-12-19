# model-service

- Single-user, single-host local AI resource manager. Runs under Node 24 directly on TypeScript with explicit `.ts` imports and zero build step. `npm test` runs CPU/fake-engine checks; `npm run typecheck` runs `tsc --noEmit`.
- Configuration follows [docs/config-v2.md](docs/config-v2.md): reusable recipe templates live in `recipes/` (private ones in ignored `recipes.local/`); host setup lives in `config/host.json` (private configs selected via `--config`, `MODEL_SERVICE_CONFIG`, or `BACKEND_CONFIG`).
- Devices default to `"sharing": "exclusive"` (1 engine per device). A device may explicitly opt in to `"sharing": "budget"` with a declared `capacityMiB`, backed by live headroom checks, tiered eviction, and static/dynamic pins. Multi-device engines claim all required devices atomically.
- Engine binaries are operator-managed. Never compile, auto-download, or auto-upgrade native binaries.
- Model storage is human-readable: `hf/<org>/<repo>/<original-path>`, `local/`, and generated hard links in `derived/sdroot/`. Multiple recipes share canonical files. `npm run models -- check` is offline and read-only; installing downloads missing selected files only and never overwrites existing files without explicit approval.
- The user systemd unit is `model-service.service` (singleton abstract Unix socket `\0model-service`). `npm run bootstrap` is run-once on a fresh repo (installs/starts the unit without enabling it and never overwrites a conflicting unit); all subsequent config, recipe, `uv`-managed `hf` venv, and unit updates go through `npm run setup -- <subcommand>`.
- Keep local usernames, hostnames, GPU UUIDs, private model paths, tokens, and explicitly dated files (`20[0-9][0-9]-*`) out of tracked files.
- Keep GPU smoke tests behind an exclusive, explicitly approved hardware window. Never run a second GPU owner alongside an active backend.
