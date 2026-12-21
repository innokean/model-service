# `model-service` Configuration Design (v2)

**Status:** Draft specification  
**Target:** Single-user, single-host (Linux-first) local AI resource manager supporting `llama.cpp`, `sd.cpp`, generic managed HTTP engines, and one-shot CLI tools across GPUs and CPUs.

---

## 1. Design Principles

1. **Separate reusable recipes from host setup.** Recipe files describe a model or engine's files, flags, capabilities, and defaults. A machine's `host.json` describes hardware, binaries, isolation, policy, and which recipes are enabled and where they run.
2. **Stability by default, opt-in budgeted sharing.** Every device defaults to `"sharing": "exclusive"` (strict 1-engine-per-device ownership). A device may explicitly opt in to `"sharing": "budget"` with a declared `capacityMiB` so compatible engines (for example a vision sidecar alongside a `llama-router` runtime) can co-reside within a declared memory budget backed by live pre-launch headroom checks.
3. **Single demanding active application.** The host is designed for one user running one demanding client at a time (e.g., Studio *or* Hermes *or* batch `art`), with explicit conflict signalling so a second app fails fast with a clear message instead of thrashing RAM/VRAM.
4. **Opt-in slots and KV persistence.** `llama.cpp` recipes default to `slots: 1` with no KV saving. Multi-slot routing (`SlotBook`) and tmpfs slot-0 persistence are enabled only on interactive/orchestrator profiles that need them.
5. **Operator-managed binaries and human-readable model storage.** `model-service` never compiles engines, auto-updates weights, prunes models, or uses content-addressed model filenames. Model storage remains:
   - `<modelsDir>/hf/<org>/<repo>/<original-path>`
   - `<modelsDir>/local/` (referenced by absolute path)
   - `<modelsDir>/derived/sdroot/` (generated hard links for `sd-server`)
6. **No silent substitution.** Every device placement, fallback preference, and model selection is explicit in configuration. Missing files or conflicting links mark only the affected recipe unavailable with an actionable reason.
7. **Zero machine specifics in public defaults.** Local usernames, hostnames, GPU UUIDs, private model paths, and tokens live only in ignored `config/host.local.json`, `recipes.local/`, or `.env`.

---

## 2. Repository & Configuration Layout

```text
model-service/
├── config/
│   ├── host.json               # Public default host config (single GPU + CPU)
│   └── host.local.json         # Ignored private host config (selected via BACKEND_CONFIG / --config)
├── recipes/                    # Shipped reusable recipe templates
│   ├── llm/
│   │   ├── qwen3.8-27b.json
│   │   └── qwen3.8-27b-moe.json
│   ├── sd/
│   │   ├── qwen-image-21.json
│   │   └── qwen-image-21-turbo.json
│   ├── audio/
│   │   └── lfm3-audio.json
│   ├── pe/
│   │   └── qwen-enhancer.json
│   ├── http/
│   │   └── whisper-server.json
│   └── cli/
│       └── realesrgan-x4.json
├── recipes.local/              # Ignored private/experimental recipes
└── docs/
    └── config-v2.md
```

**Configuration selection precedence:**
1. CLI flag `--config <path>`
2. Environment variable `MODEL_SERVICE_CONFIG` (or `BACKEND_CONFIG` alias)
3. Default `config/host.json` relative to repository root

Config files are **complete host definitions**, not layered overlays on `host.json`. Composition happens through `enable` referencing reusable recipe templates from `recipeDirs`.

---

## 3. Host Configuration (`config/host.json`)

### 3.1 Single-GPU + CPU Example (Public Default)

```json
{
  "schemaVersion": 2,
  "dataRoot": "data/model-service",
  "modelsDir": "models",
  "recipeDirs": ["recipes", "recipes.local"],

  "listen": {
    "host": "127.0.0.1",
    "port": 8095,
    "extraHosts": [],
    "allowedOrigins": []
  },

  "binaries": {
    "llama": "llama-server",
    "sd": "sd-server",
    "realesrgan": "realesrgan-ncnn-vulkan"
  },

  "slots": {
    "dir": "/dev/shm/model-service/slots",
    "maxMiB": 8192
  },

  "isolation": {
    "mode": "systemd-scope",
    "defaults": {
      "ioWeight": 100
    }
  },

  "devices": {
    "gpu0": {
      "kind": "gpu",
      "uuid": "0",
      "reserveMiB": 512,
      "home": "qwen3.8",
      "fallback": null,
      "freedMs": 10000,
      "freeMs": 5000
    },
    "cpu": {
      "kind": "cpu",
      "reserveMiB": 8192,
      "cpus": "12-19",
      "memoryHighMiB": 24576,
      "home": "audio-cpu",
      "freedMs": 10000,
      "freeMs": 5000
    }
  },

  "policy": {
    "exclusivity": {
      "mode": "single-client",
      "onConflict": "reject",
      "idleReleaseMs": 120000,
      "exemptClients": ["modelctl", "healthcheck"]
    },
    "scheduler": {
      "holdMs": 15000,
      "holdRemoteMs": 600000,
      "overlapRemotePrewarm": true,
      "maxStreak": { "interactive": 8, "batch": 32 },
      "chatLingerMs": 5000,
      "idleReturnMs": 90000,
      "pollBackoffMs": [25, 50, 100, 200]
    },
    "timeouts": {
      "chatDeadlineMs": 1800000,
      "chatStallMs": 300000,
      "drainTimeoutMs": 120000
    },
    "limits": {
      "maxQueuedTasks": 64,
      "blobMaxBytes": 209715200,
      "maxImagePixels": 67108864,
      "retentionDays": 7,
      "diskFloorMiB": 20480
    }
  },

  "runtimes": {
    "sd-main": {
      "adapter": "sd",
      "binary": "sd",
      "devices": ["gpu0"],
      "backend": "cuda0",
      "readyTimeoutMs": 120000,
      "renderTimeoutMs": 600000,
      "args": []
    },
    "audio-cpu": {
      "adapter": "llama-router",
      "binary": "llama",
      "devices": ["cpu"],
      "readyTimeoutMs": 60000,
      "loadTimeoutMs": 120000
    }
  },

  "enable": {
    "qwen3.8": {
      "recipe": "llm/qwen3.8-27b",
      "devices": ["gpu0"],
      "slots": {
        "count": 2,
        "window": "shared",
        "sideReserve": 16384,
        "routing": "tools-on-0",
        "persist": { "slot": 0, "skipIfClean": true }
      }
    },
    "qwen-image-21": {
      "recipe": "sd/qwen-image-21",
      "runtime": "sd-main"
    },
    "qwen-image-21-turbo": {
      "recipe": "sd/qwen-image-21-turbo",
      "runtime": "sd-main"
    },
    "lfm3": {
      "recipe": "audio/lfm3-audio",
      "runtime": "audio-cpu",
      "residency": "pinned"
    },
    "pe-qwen": {
      "recipe": "pe/qwen-enhancer",
      "devices": ["gpu1", "gpu0"],
      "devicePolicy": "first-configured",
      "slots": { "count": 1, "persist": "none" }
    }
  },

  "endpoints": {
    "openai": {
      "chat": {
        "qwen3.8-27b": "qwen3.8",
        "pe-qwen": "pe-qwen"
      },
      "stt": { "lfm3": "lfm3" },
      "tts": { "lfm3": "lfm3" }
    },
    "upstream": {
      "sd": "sd-main"
    },
    "roles": {
      "judge": "qwen3.8",
      "ground": "qwen3.8"
    }
  }
}
```

### 3.2 Two-GPU Delta (How a User Moves Audio + PE to `gpu1`)

On a 2-GPU machine, the user adds `gpu1` under `devices`, attaches an `aux-gpu1` runtime to `gpu1`, and points `lfm3` and `pe-qwen` at it—without touching any recipe file:

```json
"devices": {
  "gpu0": { "kind": "gpu", "uuid": "GPU-...", "reserveMiB": 512, "home": "qwen3.8" },
  "gpu1": { "kind": "gpu", "uuid": "GPU-...", "reserveMiB": 512, "home": "aux-gpu1" }
},
"runtimes": {
  "sd-main": { "adapter": "sd", "binary": "sd", "devices": ["gpu0"], "backend": "cuda0" },
  "aux-gpu1": { "adapter": "llama-router", "binary": "llama", "devices": ["gpu1"] }
},
"enable": {
  "lfm3": { "recipe": "audio/lfm3-audio", "runtime": "aux-gpu1", "residency": "pinned" },
  "pe-qwen": { "recipe": "pe/qwen-enhancer", "runtime": "aux-gpu1", "residency": "swap" }
}
```

### 3.3 Large CPU-Offloaded MoE Model Delta

To prevent a CPU-offloaded MoE model from colliding with CPU audio or OOM-ing host RAM, the enabled entry claims both `gpu0` and `cpu` (or declares explicit cgroup bounds):

```json
"big-moe": {
  "recipe": "llm/qwen3.8-27b-moe",
  "devices": ["gpu0", "cpu"],
  "devicePolicy": "all",
  "isolation": {
    "mode": "systemd-scope",
    "allowedCpus": "0-15",
    "memoryHighMiB": 49152,
    "memoryMaxMiB": 57344
  },
  "args": ["--n-cpu-moe", "24"],
  "slots": { "count": 1, "persist": "none" }
}
```

Because `big-moe` claims `["gpu0", "cpu"]`, the scheduler stops any engine running on `gpu0` **and** `audio-cpu` on `cpu` before starting `big-moe`, and enforces `MemoryHigh`/`MemoryMax` via cgroup v2.

---

## 4. Placement Semantics (`devices` & `devicePolicy`)

Every standalone engine (under `runtimes` or `enable`) declares:

- `devices`: either an array shorthand of device IDs (all `"exclusive"`), or a uniform per-device claim map:
  ```json
  "devices": {
    "gpu0": { "sharing": "exclusive", "memMiB": 31500 },
    "gpu1": { "sharing": "budget", "memMiB": 2200 }
  }
  ```
  - Each `host.devices.<id>` declares `"sharing": "exclusive" | "budget"` (default `"exclusive"`) and optional `"capacityMiB"` (required when `"sharing": "budget"`). Startup validates `capacityMiB + reserveMiB` against reported GPU VRAM (`nvidia-smi`) or host RAM (`MemTotal`).
  - A `"budget"` claim requires the target device to have `"sharing": "budget"` and a positive `memMiB <= capacityMiB`. An `"exclusive"` claim works on either device mode (on a `"budget"` device it drains and stops all co-residents first, or rejects with `503 insufficient_vram` if an active pin blocks it); `memMiB` is optional on `"exclusive"` claims.
  - Budgeted devices support co-resident engines running concurrently. When free budget is insufficient, the scheduler evicts idle unpinned residents one step at a time in tiered order: (1) router swap sub-models, (2) single-device standalone engines, (3) multi-device engines. Active pins (static `residency: "pinned"` on budgeted routers and dynamic `/api/pins`) are never evicted; over-subscribed requests fail fast with `503 insufficient_vram` naming the active pins.
- `devicePolicy`:
  - `"all"` *(default)*: every listed device must exist in `host.devices`, and the engine claims all of them atomically (for 2-GPU tensor splits, GPU+CPU MoE models, or `gpu0` exclusive + `gpu1` budgeted vision sidecars).
  - `"first-configured"`: requires array shorthand; resolves at startup to the first listed device that exists in `host.devices` (e.g., `["gpu1", "gpu0"]` resolves to `gpu1` on a 2-GPU host and `gpu0` on a 1-GPU host). Startup logs the resolved binding explicitly.

**Device return targets:** each `host.devices.<id>` may name a `home` (the engine the device returns to when idle, started at boot) and a `fallback` (used when the home is unavailable). Both are optional; a device without a home starts nothing at boot and loads engines on demand only. Such a device may set `idleUnloadMs` (default `0`, off): after its resident engine has been idle that long on every device it spans, the scheduler saves persisted slots, stops the engine, forgets `lastChat`, and leaves the device empty until the next request. `idleUnloadMs` is rejected together with `home` or `fallback`, because an empty device would reload them at once.

**Logical CPU partitioning:** An operator with enough cores and RAM may declare multiple disjoint CPU devices (e.g., `cpu-llm` with `cpus: "0-11"` and `cpu-audio` with `cpus: "12-19"`). Startup validates that disjoint CPU devices do not share core indices, and warns if a GPU profile's `--cpu-range` / `allowedCpus` overlaps another CPU device.

---

## 5. Recipe Schemas (5 Adapter Archetypes)

All recipes share these common fields:
- `adapter`: `"llama" | "llama-router-model" | "sd-recipe" | "http" | "cli"`
- `files`: map of logical file keys → `ModelRef` (`"hf://org/repo/exact-file"`, `{ "source": "...", "revision": "...", "companions": [...], "name": "..." }`, or absolute local path in private recipes).
- `requires` *(optional)*: list of other recipe keys needed by this recipe.
- `description` *(optional string)* and `tags` *(optional string[])*: discovery metadata surfaced on `GET /v1/models` and `GET /api` records. `enable.<id>` may override either.
- `loras` *(optional, `llama`, `llama-router-model`, `sd-recipe`)*: LoRA adapters a request may switch on, keyed by a short id:

  ```json
  "loras": {
    "painterly": { "file": "hf://org/repo/painterly.safetensors", "strength": 0.8, "description": "Oil-paint look" },
    "medical":   { "file": "hf://org/repo/med-lora.gguf" }
  }
  ```

  `file` is a `ModelRef` like any `files` entry (so `npm run models -- check/install` covers adapters and shares canonical files); `strength` is the default applied when a request names the adapter without one (`1` if omitted; sd allows `[-2, 2]`, llama `[0, 2]`). Adapters are recipe-level only (`enable.<id>` cannot add or override them) and never become part of the base model: a request without `lora` always runs the plain model.
  - **sd**: each adapter is hard-linked under `derived/sdroot/loras/` and passed to `sd-server` per request as `lora: [{ path, multiplier }]`. A missing adapter file disables only that adapter (`available: false` with a reason in discovery), not the recipe.
  - **llama / llama-router-model**: every adapter is loaded at startup at scale 0 (`--lora-scaled a:0,b:0`, or `lora-scaled = ...` in the router preset) and activated per request; files must be GGUF (convert with `convert_lora_to_gguf.py` by hand) and a missing adapter marks the whole entry unavailable. Adapters cannot be combined with `slots.persist` (a saved KV cache does not record which adapters produced it); `--lora`, `--lora-scaled`, and `--lora-init-without-apply` are owned flags.

### 5.1 `llama` (Single-Model `llama-server`)

```json
{
  "adapter": "llama",
  "binary": "llama",
  "name": "Qwen3.8-27B",
  "files": {
    "model": "hf://ggml-org/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf",
    "mmproj": "hf://ggml-org/Qwen3.8-27B-GGUF/mmproj-Qwen3.8-27B-BF16.gguf"
  },
  "context": 65536,
  "ctxCheckpoints": 8,
  "args": ["-ngl", "99", "--jinja"],
  "input": ["text", "image"],
  "tools": true,
  "thinking": {
    "budgetTokens": 1024,
    "budgetMessage": "\nTime is up. Give the final answer now.\n"
  },
  "defaults": {
    "slots": { "count": 1, "persist": "none" },
    "readyTimeoutMs": 120000
  }
}
```

`embeddings: true` (recipe or `enable.<id>`) starts the server with `--embeddings`: the entry then serves `/v1/embeddings` only and is refused as a chat or role target (`--embeddings` is an owned flag and may not appear in `args`).

**Slot & KV persistence options (overridable in `host.json` under `enable.<id>.slots`):**
- `count`: integer ≥ 1 (default `1`).
- `window`: `"shared"` (`-kvu --no-cache-idle-slots`, default when `count > 1`) or `"split"` (`--kv-unified-per-slot <perSlot>`).
- `sideReserve`: tokens subtracted from advertised context when `window: "shared"` and `count > 1`.
- `perSlot`: required when `window: "split"`.
- `routing`: `"none"` (default when `count === 1`) or `"tools-on-0"` (`SlotBook`: tool-bearing session owns slot 0; side/judge/no-tool calls run on slot 1).
- `persist`: `"none"` (default — no `--slot-save-path`, nothing written on stop) **or** `{ "slot": 0, "skipIfClean": true }`.
  - When `skipIfClean: true`, the adapter skips `saveSlot0` if no generation touched slot 0 since its last save or restore.
  - Slot files are fingerprinted by `(model, mmproj, binary, effective args)` so stale files are never restored.

### 5.2 `llama-router-model` (Model Inside a `llama-router` Runtime)

```json
{
  "adapter": "llama-router-model",
  "files": {
    "model": "hf://LiquidAI/LFM3-Audio-2B-GGUF/LFM3-Audio-2B-Q4_K_M.gguf",
    "mmproj": "hf://LiquidAI/LFM3-Audio-2B-GGUF/mmproj-LFM3-Audio-2B-Q8_0.gguf"
  },
  "ctxSize": 8192,
  "capabilities": {
    "chat": false,
    "stt": { "maxSeconds": 300 },
    "tts": {
      "voices": ["female", "male"],
      "defaultVoice": "female",
      "maxChars": 400,
      "sampleRate": 24000,
      "streaming": true,
      "request": { "lang": "en" }
    }
  }
}
```

Attached in `host.json` with `"runtime": "<llama-router-id>"` and `"residency": "pinned" | "swap"` (plus required `"memMiB"` when the router runs on a `"budget"` device).
- Multiple `llama-router` runtimes may exist on different devices (e.g., `audio-cpu` on `cpu` and `aux` on `gpu1`).
- Each router runs with `--no-models-autoload --models-max 0`; `model-service` controls load/unload explicitly so pinned models are never evicted.
- A `llama-router` runtime may set `"swapIdleUnloadMs"` (default `0`, off): unpinned loaded sub-models are unloaded automatically after that much idle time while the router process and any pinned models remain warm. On a `"budget"` device, the scheduler owns sub-model loading and eviction (each model gets its own lane and multiple swap models may coexist when the budget fits).
- `capabilities.embeddings: true` writes `embeddings = true` into the model's preset section (and makes it an `endpoints.openai.embeddings` target). `args` (recipe or `enable.<id>`, e.g. `["--flash-attn", "on", "--no-mmap"]`) are translated into per-model preset keys (`flash-attn = on`, `no-mmap = true`); owned flags and bare values are refused.
- A `llama` recipe may be attached to a `llama-router` runtime (`enable.<id>.runtime`): `files`, `context` (as `ctxSize`), `embeddings`, `description`/`tags`, and `args` carry over; `env` and `thinking` cannot be expressed per model in a preset and are refused.

### 5.3 `sd-recipe` (Diffusion Recipe Inside an `sd` Runtime)

```json
{
  "adapter": "sd-recipe",
  "sdRecipe": "qwen-image-21",
  "files": {
    "diffusion_model": "hf://Comfy-Org/Qwen-Image-2.1/diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
    "llm": "hf://Qwen/Qwen3-VL-8B-Instruct-GGUF/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
    "llm_vision": "hf://Qwen/Qwen3-VL-8B-Instruct-GGUF/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
    "vae": "hf://Comfy-Org/Qwen-Image-2.1/vae/qwen_image_2.1_vae_bf16.safetensors"
  },
  "sample": { "sample_method": "euler", "sample_steps": 40, "guidance": { "txt_cfg": 6 } },
  "limits": { "maxPixels": 1048576, "maxInputImages": 10 },
  "modes": ["generate", "edit"],
  "enhancer": { "family": "qwen", "default": false }
}
```

All `sd-recipe` entries sharing one `sd` runtime reuse the same running `sd-server` process (0 ms process switch between recipes).

### 5.4 `http` (Generic Managed HTTP Engine)

For any local HTTP inference server (vLLM, whisper-server, audio.cpp, ComfyUI, embedding/rerank servers, custom Python FastAPI services):

```json
{
  "adapter": "http",
  "binary": "whisper-server",
  "files": {
    "model": "hf://ggerganov/whisper.cpp/ggml-large-v3-turbo.bin"
  },
  "command": ["--model", "{file:model}", "--host", "127.0.0.1", "--port", "{port}"],
  "env": {},
  "health": {
    "path": "/health",
    "expectStatus": 200,
    "timeoutMs": 60000
  },
  "protocols": ["upstream", "openai-stt"],
  "readyTimeoutMs": 60000
}
```

- Substitutes `{port}`, `{file:<key>}`, `{fileDir:<key>}`, `{dataRoot}` safely (argv array, never shell-interpolated).
- `context` and `input` *(optional, same meaning as on `llama`)*: what the engine's own command already decides, declared so `GET /v1/models` and `operations.chat` can advertise it. `context` is the window in tokens (integer ≥ 512); `input` lists the accepted modalities, `"text"` and `"image"`. The service cannot derive either for a generic server, so an undeclared recipe advertises neither and clients fall back to a modest text-only window. Declare both on chat engines whose window or vision support differs from that assumption. The service cannot check them against the engine, so keep them in step with its configuration; an engine started with a different window needs its own recipe.
- Reachable raw at `/upstream/<name>/*` only when explicitly bound under `endpoints.upstream.<name>` (a recipe's `"upstream"` protocol declaration alone does not create a public route), plus any declared supported OpenAI protocol translator bound under `endpoints.openai.*` (`openai-chat`, `openai-embeddings`, `openai-stt`, `openai-tts`). `openai-images` is accepted as a recipe protocol declaration, **but `POST /v1/images/generations` (`endpoints.openai.images`) currently supports `sd-recipe` targets only**: binding an `http` entry under `endpoints.openai.images` is rejected at configuration load, so publish HTTP image servers via `endpoints.upstream` instead.

### 5.5 `cli` (One-Shot Task CLI Engine)

For standalone tools that do not run as HTTP daemons (upscalers, video generators, OCR, Python/`uv` scripts):

```json
{
  "adapter": "cli",
  "binary": "realesrgan",
  "files": {
    "weights": "hf://.../realesrgan-x4plus.bin"
  },
  "inputs": {
    "image": { "kind": "blob", "required": true },
    "scale": { "kind": "integer", "enum": [2, 4], "default": 4 }
  },
  "outputs": {
    "image": { "kind": "blob", "path": "{work}/out.png" }
  },
  "command": [
    "-i", "{input:image}",
    "-o", "{work}/out.png",
    "-s", "{input:scale}",
    "-m", "{fileDir:weights}"
  ],
  "timeoutMs": 120000
}
```

- Runs under a device lease via `POST /api/tasks`.
- Blob inputs are passed as **immutable read-only filesystem paths** (no base64 encoding/decoding overhead).
- Outputs written inside `{work}` are ingested into the content-addressed blob store before releasing the device lease; `{work}` is deleted afterward.

---

## 6. Isolation Modes (`direct`, `systemd-scope`, `container`)

Configured globally under `isolation` in `host.json` and overridable per `runtime` or `enable` entry.

| Mode | Fields | Behavior |
|---|---|---|
| `"direct"` | `allowedCpus` (via `taskset -c`) | Spawns in a detached process group (`proc.ts`) with kernel start-time PID identity. Zero systemd/container requirement; ideal for tests. |
| `"systemd-scope"` *(recommended)* | `allowedCpus`, `cpuWeight`, `memoryHighMiB`, `memoryMaxMiB`, `ioWeight` | Launches via `systemd-run --user --scope --unit=model-service-<id> ...`. Enforces cgroup v2 CPU/RAM ceilings (preventing desktop OOMs during CPU-offloaded MoE runs) and guarantees full cgroup teardown on stop. |
| `"container"` | `runtime` (`"podman"` \| `"docker"`), `image`, `network` (`"none"` \| `"host"` \| port map), `mounts`, `gpuPassthrough`, `memoryMaxMiB`, `cpus` | Runs engine inside an isolated container with `<modelsDir>` mounted read-only, passing only the assigned GPU UUIDs (`--gpus device=<uuid>`). Model files, companions, and adapters outside `modelsDir` (absolute `local` sources, `sdRoot`, upscalers), and the targets of symlinks among them, get their directories bind-mounted read-only as well, so a recipe needs no `mounts` entry for them. GPU processes are attributed to the engine by the container's cgroup (`/proc/<pid>/cgroup` names the container ID), not by process group. Ideal for messy Python/CUDA stacks without polluting the host. |

---

## 7. Client Exclusivity Policy

Configured under `policy.exclusivity`:

- `mode: "single-client" | "per-device" | "shared"`
  - `single-client` (default): one client owns the whole host; any other client gets `503 resource_busy` until the owner releases or idles out.
  - `per-device`: each exclusive device has its own owner, so a second client may use devices the first one is not holding (e.g. STT/embeddings on `cpu` or `gpu1` while a harness session owns `gpu0`). Devices with `"sharing": "budget"` are shared across clients under `per-device` mode. A request claims every exclusive device of its engine atomically and conflicts when any of them is owned by another client; the `503` lists the conflicting `devices`. `GET /api/status` adds `exclusivity.devices` (owner per device) and keeps `activeClient` as the most recently active owner.
  - `shared`: no ownership; every client is admitted.
- `onConflict: "reject"` (returns HTTP `503` in standard OpenAI error shape naming the active client, held devices, and idle age)
- `idleReleaseMs`: automatic release after inactivity (default `120000` ms)
- `exemptClients`: admin/monitoring clients that never claim or conflict with exclusivity

**Client identification precedence:**
1. Explicit `X-Client-Id` header (used by Studio, `art`, `studio-run`),
2. Client name bound to a configured bearer token (e.g., distinct local token per harness such as `hermes` vs `studio`),
3. Fallback `"anonymous:<client-hint>"`.

**Explicit release:**
- `POST /api/client/release` (called by Studio on graceful shutdown; releases both exclusivity ownership and any dynamic pins held by that client), or
- `modelctl release` from the terminal.

**Dynamic model pins (`policy.pins` & `/api/pins`):**
Configured under `policy.pins` (`defaultTtlMs`, default `120000`; `maxTtlMs`, default `600000`). Clients may dynamically pin any enabled chat, embedding, audio, or HTTP model resident—both for an app's full lifetime and for mid-run feature toggles (e.g. turning audio on or off):
- `POST /api/pins` `{ "model": "<id>", "ttlMs"?: 120000, "onRelease"?: "idle" | "immediate" }` — loads the model if needed and pins it (idempotent per `(client, model)`, reference-counted across clients). Fails fast with `503 insufficient_vram` when existing pins leave too little budget.
- `GET /api/pins` (or `npm run modelctl -- pins`) — lists active pins.
- `POST /api/pins/:id/renew` — extends TTL; normal API activity from the owning client also auto-renews its pins.
- `GET /api/pins/:id/hold` — opens an SSE keepalive stream; while open, TTL expiry is paused, and if the client crashes or disconnects, the pin releases immediately.
- `DELETE /api/pins/:id[?unload=idle|immediate]` — releases the pin (`immediate` unloads the model/sub-model as soon as no other pin or active request holds it; `idle` falls back to `swapIdleUnloadMs` / `idleUnloadMs`).

---

## 8. Endpoints & Extensions

The `endpoints` block decouples public API names from internal enabled recipe IDs:

- `endpoints.openai.chat`: maps OpenAI `model` IDs (and optional aliases) → enabled standalone `llama` (without `embeddings: true`), `llama-router-model` with `capabilities.chat: true`, or `http` declaring `openai-chat`.
- `endpoints.openai.embeddings`: maps embedding model IDs → enabled standalone `llama` (`embeddings: true`), `llama-router-model` with `capabilities.embeddings: true`, or `http` declaring `openai-embeddings`.
- `endpoints.openai.stt` / `tts`: maps audio IDs → enabled `llama-router-model` (with `stt` / `tts` capability) or `http` declaring `openai-stt` / `openai-tts`.
- `endpoints.openai.images`: OpenAI `POST /v1/images/generations` bindings → enabled `sd-recipe` IDs (listed in `GET /v1/models` with `capabilities: ["image_generation"]`). Accepts `prompt` (required), `model` (defaults to first binding), `n` (1–16), `size` (`"auto"` or `"<W>x<H>"` within recipe `limits.maxPixels`), `response_format` (`"b64_json"` default or `"url"`), optional `seed` and `lora` extensions, and optional `Idempotency-Key` header; delegates synchronously to `/api/tasks`.
  - *Exception & migration:* HTTP entries (even those declaring `openai-images`) are rejected at validation under `endpoints.openai.images`. Remove any `endpoints.openai.images` binding pointing to an `http` entry and route raw requests through `endpoints.upstream` instead; valid `chat` or `upstream` bindings on a multi-protocol HTTP entry remain usable. (Edit-only `sd-recipe` bindings with `modes: ["edit"]` remain loadable for now.)
- Service-managed `lora` applies to standalone and router-hosted llama chat, `POST /v1/images/generations` and `POST /api/tasks` with `kind: "sd"`. Select up to four IDs from the model's `loras` list: `[{ "id": "<adapter id>", "strength": 0.8 }]` (chat also accepts `scale`). Omitted `strength` uses the recipe default; `[]` or an absent field means the base model. Unknown or unavailable IDs and out-of-range strengths return 400. The gateway converts llama selections to positional `[{ id: <index>, scale }]`; SD tasks store resolved strengths for replay. Generic `http` chat forwards a caller-supplied `lora` field without service-side validation or translation.
- Runtime discovery: `GET /` and `GET /api` return a compact JSON index of live routes, capabilities, and `X-Client-Id` exclusivity metadata; `GET /openapi.json` serves an OpenAPI 3.1.0 schema populated with the active config's model and recipe IDs.
- `endpoints.upstream`: maps `/upstream/<name>/*` → `sd` runtime, standalone `llama`, or `http` IDs (acquires scheduler lease, loads engine if needed, proxies raw HTTP).
  - *Exception & migration:* `llama-router` runtimes and `llama-router-model` child entries are rejected at validation because raw passthrough supplies no child ID or router lane (`swap` or child ID). Publish a supported OpenAI operation (`endpoints.openai.chat`, `embeddings`, `stt`, or `tts`) mapped to the hosted child entry instead.
- `endpoints.roles`: app-specific role hints (e.g., `judge`, `enhance:qwen-t2i`) advertised via `GET /api/registry`; every target must be an enabled chat-capable entry (same predicate as `endpoints.openai.chat`). `npm run setup -- check` warns when a role target has no chat alias.
- `GET /api/registry` lists standalone `llama` entries under `profiles` and router-hosted models under `routerModels` (`id`, `runtime`, `devices`, `residency`, `chat`, `embeddings`, `context`, `unavailable`), plus an additive engine-independent `operations` view (see §8.1).
- `npm run setup -- recipes publish <entry> --chat <public-id>` (or `--embeddings|--stt|--tts|--images`) writes one `endpoints.openai.*` binding without touching `enable`; `--force` re-points an id that already maps elsewhere; `recipes unpublish <public-id>` removes it.
- Single-step async tasks (`POST /api/tasks`) use the enabled `sd-recipe` or `cli` ID as `recipe`, even when the public `model` alias differs. Tasks persist in SQLite and support idempotency keys, blob inputs/outputs and optional `sessionId` (see §8.2).
- **Future extensibility (no breaking changes):** Multi-step server-side DAGs (`POST /api/dags`) can be added later as a purely additive module layered over `Scheduler` (which retains internal `deps?: string[]`), `Blobs`, and `Store`.

### 8.1 Operation Discovery (`GET /api/registry` → `operations`)

`GET /api/registry` keeps `schemaVersion: 2` and all existing top-level sections, and adds `operations` with five always-present arrays (`chat`, `embeddings`, `images`, `stt`, `tts`), ordered by the corresponding `endpoints.openai.*` table. One row is emitted per published alias per operation.

```json
{
  "operations": {
    "chat": [
      { "id": "work", "target": "main-http", "roles": ["coding"], "tags": [], "available": true },
      { "id": "review", "target": "judge-child", "roles": ["judge"], "tags": [], "available": false, "reasonCode": "runtime_unavailable", "context": 16384, "input": ["text", "image"], "loras": [] }
    ],
    "embeddings": [
      { "id": "work", "target": "embed-only", "tags": [], "available": true }
    ],
    "images": [],
    "stt": [],
    "tts": []
  }
}
```

- **Operation-scoped identity:** A published binding is identified by `(operation, publicId)`, not by `publicId` alone. The same public ID may deliberately target different enabled entries across operations (for example `work` in `chat` vs `embeddings`, or one ID across `stt` and `tts`), and multiple aliases may target the same entry. Clients submit `id` and treat `target` as an opaque enabled entry ID.
- **Field semantics and omission:** Omitting an optional field means unknown or inapplicable; capabilities are never inferred from engine ancestry or client defaults.
  - Common fields: `id`, `target`, `tags` (configured order), optional nonempty `description`, `available` (known config/file availability, not residency or admission), and `reasonCode` (`"entry_unavailable"` or `"runtime_unavailable"`, omitted when available). `operations` rows and their nested `loras` never include human-readable `reason` strings, filesystem paths, device lists, or native adapter indices.
  - `chat`: always includes `roles` (configured role keys targeting `target`, in order, attached to every chat alias; unaliased role targets stay in `endpoints.roles` only). Standalone `llama` includes `context` (`advertisedContext`), `input`, configured `tools` boolean (preserving `false`), optional `thinking: { defaultBudgetTokens }`, and `loras`. `llama-router-model` includes `context` (`ctxSize`), `input` (`["text", "image"]` when `mmproj` is configured, else `["text"]`), and `loras` (omitting `tools` and `thinking`). Generic `http` includes the `context` and `input` its recipe declares, omitting either when undeclared (unknown), and always omits `tools`, `thinking`, and `loras`.
  - `embeddings`: common fields only.
  - `images`: common fields plus SD recipe `modes`, `maxPixels`, `maxInputImages`, and `loras`.
  - `stt`: common fields plus `maxSeconds` when declared on a router capability (omitted for generic `http`).
  - `tts`: common fields plus `voices`, `defaultVoice` (same fallback to `voices[0] ?? null` as legacy `audio.tts`), `maxChars`, `sampleRate`, and `streaming` when declared on a router capability (all omitted for generic `http`).
  - `loras`: `{ id, strength, range, description?, available, reasonCode? }` with `reasonCode: "adapter_unavailable"` only when unavailable; empty array means no configured adapters.
- **Availability precedence:** Discovery and request dispatch (including `POST /v1/chat/completions` post-grant revalidation) share one lookup order: check `unavailable.get(entry.id)` first (`"entry_unavailable"`), then `unavailable.get("runtime:" + entry.runtime)` (`"runtime_unavailable"`) for runtime-backed entries (`llama-router-model`, `sd-recipe`). A missing optional SD adapter marks only that adapter unavailable and does not disable the base recipe.
- **Compatibility:** Existing discovery surfaces remain backward-compatible. `GET /` and `GET /api` keep `capabilities.openai` with human-readable `reason` diagnostics; `GET /openapi.json` keeps enumerating configured public IDs; `GET /v1/models` preserves legacy ordering, `modelctl clients` metadata, merged chat/embeddings rows (chat availability wins), and combined STT/TTS audio rows (first STT failure, then TTS). Legacy `GET /api/registry` sections (`profiles`, `routerModels`, `recipes`, `http`, `audio`, etc.) keep their existing fields and diagnostic strings, with `audio.stt` and `audio.tts` now also honoring runtime-only unavailability.

### 8.2 Priority and return after a tool call

Chat and embeddings resolve the exact published model name first. If only `judge` is published, `judge:interactive` selects it with interactive priority. If `judge:interactive` itself is published, it is a literal model name with default priority `chat`. For valid priorities, `X-Priority` overrides body `priority`, which overrides a recognized suffix.

Generic `http` chat forwards the original `model` and any body `priority` to the server. Publish a name the server accepts and use `X-Priority: interactive` with that exact name for a one-off consult. This preserves the primary chat as the preferred idle return target. Use `batch` for background calls.

Durable tasks accept `priority: "interactive"` (default) or `"batch"`. After a chat turn ends in tool calls, `chatLingerMs` delays conflicting batch switches, not interactive renders. A render still needs its devices and must wait for active leases to drain.

Only standalone `llama` requests on lane 0 with class `chat` register a session for eager return. Set the task's `sessionId` to that turn's `X-Session-Id` to request return when the job finishes and has no remaining work on those devices. A fresh HTTP-only session does not register. The primary HTTP model can return on demand or after `idleReturnMs` when eligible. See the [coding harness example](../README.md#render-consult-a-judge-then-resume-coding).

---

## 9. Validation & Startup Safety Rules

1. **Structural validation (hard fail at startup):**
   - `schemaVersion === 2`; unknown top-level keys rejected.
   - Every `enable.<id>.recipe` resolves in `recipeDirs`; every `runtime` and `endpoints.*` target exists in `runtimes`/`enable`.
   - `devicePolicy: "all"` requires every listed device to exist in `devices`; `"first-configured"` requires at least one to exist.
   - Owned flags (`--port`, `--host`, `--api-key`, `--slot-save-path`, `-np`, `-m`, `--model-dir`, `--auto-fit`, etc.) are rejected if supplied in user `args`.
   - `slots.routing: "tools-on-0"` requires `slots.count >= 2`.
   - `isolation.mode: "systemd-scope"` verifies `systemd-run --user` availability at startup; `"container"` verifies the configured container runtime.
2. **Machine availability checks (per-recipe degraded marking, never crashes startup):**
   - Binary executability, canonical model files, HF 40-char commit-pin provenance checks, and `derived/sdroot/` hard-link integrity are verified offline per enabled recipe.
   - Missing or conflicting files mark *only* the affected enabled IDs unavailable in `GET /v1/models` and `GET /api/registry` with the exact remediation command (`model-service models check <id>`). A missing sd adapter marks only that adapter (`lora:<entry>:<adapter>`) unavailable.
3. **Model installer integration:**
   - `npm run models -- list` lists all enabled recipes (and available templates in `recipes/`).
   - `npm run models -- check` / `install` defaults to all entries in `host.json`'s `enable` block (replacing the separate `install` array, while still accepting explicit IDs on the command line).
   - Preserves `.model-install.lock`, cross-filesystem hard-link preflight, and zero automatic overwrites. The installer only ever adds canonical files and links, so it may run beside a running service; `npm run modelctl -- reload` (or `POST /admin/reload`) makes the service pick the new files up.
4. **Online reload (`POST /admin/reload`, `npm run modelctl -- reload`, or `SIGHUP`):**
   - Re-reads the host config and recipes and re-runs the availability checks. A config that fails validation is rejected with `400` and the running configuration stays active; nothing is applied half-way.
   - Differences that need a restart are rejected with `409` and listed in `blockers`: `dataRoot`, `modelsDir`, `sdRoot`, `listen`, `slots`, and a device's `kind`, `uuid`, `cpus`, or `sharing` (devices cannot be added, removed, or switched between `"exclusive"` and `"budget"` online). Anything else applies online: `enable`, `endpoints` (aliases, roles, publishes), `runtimes`, `policy` (including `pins`), `memMiB`, `capacityMiB`, `swapIdleUnloadMs`, recipe parameters, LoRA adapters, and a device's `home`, `fallback`, `idleUnloadMs`, and thresholds.
   - Only engines whose launch fingerprint changed restart: binary, effective args (`llama-server` flags, the router preset, `sd-server` flags), env, devices (and per-device sharing mode), or isolation. Tuning `memMiB` or `swapIdleUnloadMs` applies online without restarting running engines. The reload waits for stale engines' in-flight requests (up to `policy.timeouts.drainTimeoutMs`), saves persisted slots, stops them, prunes pins for removed or moved entries, and lets the scheduler start the new home on the next request or idle return. Queued work on those devices waits instead of being rejected; a queued request whose entry was removed or moved to other devices gets a `503` asking it to retry. Every other engine, session, and slot assignment survives. The response lists `restarted` keys, the new `unavailable` map, and CPU-overlap `warnings`.
