# model-service architecture

This document explains how model-service works: first the idea in plain words, then the moving parts, then every rule and decision that shapes its behaviour. It is written for someone who wants to understand or operate the service, not for someone reading the source; there are no code references here.

## 1. The problem in one paragraph

One machine, a few GPUs and a CPU, and more models than fit at once. Several programs want to use those models at the same time: a coding harness that chats with a large model and occasionally needs a medical or embedding model, an art studio that renders images and enhances prompts, a translation tool, ad hoc scripts. Devices default to hosting one engine at a time to avoid memory thrash (with opt-in budgeted co-residency where explicitly configured), engines take seconds to start and stop, and nobody wants to stop and restart servers by hand. model-service sits between the programs and the hardware. It owns the devices, starts and stops engines on demand, decides which waiting request deserves the GPU next, and shows every client the same OpenAI-compatible API so that the programs never need to know which binary, file, or GPU serves them.

## 2. The picture

```diagram
┌──────────────┐  ┌──────────────┐  ┌───────────────┐  ┌──────────────┐
│ coding       │  │ art-studio   │  │ translate-    │  │ scripts /    │
│ harness      │  │              │  │ studio        │  │ modelctl     │
└──────┬───────┘  └──────┬───────┘  └──────┬────────┘  └──────┬───────┘
       │ OpenAI API      │ tasks + API     │ OpenAI API       │ admin
       ▼                 ▼                 ▼                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│ HTTP front door                                                     │
│  discovery ─ OpenAI gateway ─ durable tasks ─ blobs ─ upstream ─ admin│
└───────────────────────────────┬─────────────────────────────────────┘
                                │ "run this on engine X, class C, lane L"
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│ Scheduler                                                           │
│  queue per class ─ pure decision rule ─ leases ─ client exclusivity │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ "switch gpu0 to engine X" / "stop"
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│ Device pool   exclusive or budgeted ownership, verified transitions │
│  ┌─────────┐   ┌─────────┐   ┌─────────┐                            │
│  │ gpu0    │   │ gpu1    │   │ cpu     │                            │
│  │ llama   │   │ sd      │   │ llama   │   ← engine processes       │
│  │ qwen    │   │ runtime │   │ translate│     (isolated, supervised) │
│  └─────────┘   └─────────┘   └─────────┘                            │
└─────────────────────────────────────────────────────────────────────┘
```

Requests enter at the top, are translated into a scheduling demand ("I need engine X on its devices"), wait for the scheduler to make that engine resident, run under a lease, and release the lease when done. The scheduler never talks to a model; it only decides which engine should own which device at this moment. The device pool never decides anything; it only executes switches safely.

## 3. Vocabulary

A short set of words is used consistently throughout the service, its configuration, and its API.

| Word | Meaning |
| --- | --- |
| **Device** | A schedulable resource: one GPU (identified by its UUID) or the CPU. Devices are declared in the host configuration. |
| **Engine** | One running server process (or a one-shot process) bound to one or more devices. By default at most one engine owns a device; devices opted into budgeted sharing may host co-resident engines within a declared memory budget. |
| **Engine key** | The scheduler's name for an engine: `llama:<id>`, `runtime:<id>`, `http:<id>`, `cli:<id>`. |
| **Recipe** | A reusable description of a model: which adapter runs it, which files it needs, how to launch it, what it can do, and human-readable metadata. Recipes do not say where they run. |
| **Enabled entry** | A recipe placed on this host: the recipe plus the device(s) it may use, overrides, and per-host options. The set of enabled entries is the set of things the scheduler can start. |
| **Runtime** | A long-lived engine that hosts several enabled entries at once (an image server hosting several checkpoints, or a multi-model chat router). Switching between its entries happens inside the process, not by restarting it. |
| **Lane** | A unit of concurrency inside an engine: a chat server slot, a router's pinned model or shared swap lane, or the single lane of a one-at-a-time engine. A lease holds one lane. |
| **Published id** | A name clients see in the API (`qwen`, `medical`, `embed`). It maps to one enabled entry; many ids may map to the same entry. |
| **Role** | An application-level hint (`enhance:<style>`, `pe`) that tells a client which published entry to use for a job. The service validates roles and lists them; it never interprets them when routing. |
| **Class** | A request's priority class: `chat`, `interactive`, or `batch`. |
| **Lease** | The right to use one lane of a resident engine for one request or task. Leases are granted by the scheduler and released by the caller. |
| **Client** | The program making requests, identified by a header. Exclusivity policy is enforced per client. |
| **Session** | A conversation inside a client, used to keep tool-bearing conversations on the same slot and to return a device to that conversation's model after side work. |
| **Task** | A durable, asynchronous unit of work (an image render or a one-shot CLI run) whose inputs and outputs are stored and survive restarts. |
| **Blob** | A content-addressed file (input image, rendered PNG, CLI output) stored by hash. |

## 4. Configuration model

The configuration is split into two layers on purpose: what a model *is* versus where it *runs* on this host. The first is shareable and lives in version control; the second is private to a machine.

```diagram
recipes/            (shared, versioned)       recipes.local/    (private, ignored)
┌───────────────────────┐                     ┌──────────────────────┐
│ qwen-chat.json        │                     │ medgemma.json        │
│ sd-main.json          │                     │ my-finetune.json     │
│ translate-cpu.json    │                     └──────────────────────┘
│ ...                   │
└──────────┬────────────┘                                │
           └──────────────────┬──────────────────────────┘
                              ▼
                   config/host.json  (or a private host file)
                   ┌───────────────────────────────────────┐
                   │ devices     gpu0, gpu1, cpu           │
                   │ binaries    where engines live        │
                   │ isolation   direct / scope / container│
                   │ policy      exclusivity, scheduler    │
                   │ runtimes    sd-main on gpu1, router…  │
                   │ enable      which recipes, on which   │
                   │             devices, with what opts   │
                   │ endpoints   published ids, roles,     │
                   │             upstream passthrough      │
                   └───────────────────────────────────────┘
```

### 4.1 Recipes

A recipe has a stable id and an adapter type. The adapter type decides which engine family runs it and which fields are meaningful:

- **llama**: a standalone chat/embedding/speech server loading one model (plus optional projector for vision). Needs model files, launch flags, context size, and capability flags. Can declare LoRA adapters.
- **llama-router-model**: a model hosted inside a multi-model chat router runtime. Same file and capability fields; residency is decided by the runtime (pinned or swappable).
- **sd-recipe**: a checkpoint and companions (VAE, text encoders, LoRAs) hosted inside an image-generation runtime. Describes supported sizes, steps, samplers.
- **http**: any local HTTP inference server, launched from a command template with a health probe. Declares which standard protocols it speaks; always reachable raw through passthrough.
- **cli**: a one-shot command line run per task. Inputs are substituted from blobs and parameters; outputs are collected into blobs.

Every recipe also carries discovery metadata: a human description and tags. That metadata is what clients see when they ask what is available, so recipes are the single source of truth for both "how to run" and "how to describe".

Model files are referenced as `hf://org/repo/path` or as absolute local paths. The storage layout mirrors those references so a human can find a file without a database: Hugging Face files live under `hf/<org>/<repo>/<original path>`, local files under `local/`, and the image runtime's expected tree is produced as hard links under a derived root, so one canonical download serves every recipe that mentions it.

### 4.2 Host configuration

The host file declares the physical world and the policy:

- **Devices**: ids and identities (GPU UUIDs, or the CPU with a core set). The scheduler only knows these ids.
- **Binaries**: paths to operator-installed engine binaries. The service never compiles, downloads, or upgrades them.
- **Isolation**: how engine processes are confined (see §9).
- **Policy**: exclusivity mode and timeouts, scheduler timings, watchdog deadlines, task limits.
- **Runtimes**: long-lived multi-model engines, each placed on devices, with their hosted entries.
- **Enable**: which recipes become enabled entries, on which device(s), with overrides (flags, context, slots, slot persistence).
- **Endpoints**: what is published to clients and under which names (see §4.4).

Validation is strict and happens before anything starts: unknown keys, a published id pointing at a disabled entry, a role pointing at a non-chat entry, a runtime hosting an entry of the wrong adapter type, or two enabled entries using incompatible placements are all rejected with a message naming the offending key. The error that originally motivated this design ("endpoints.roles.enhance:… must be an enabled llama entry") is an example: the configuration mentioned a role whose target was not enabled. The rule is deliberate: it is better to refuse to start than to publish names that cannot be served.

### 4.3 Placement: standalone engines versus runtimes

There are two ways to make a model available on a device.

A **standalone engine** is one process for one model. Switching from model A to model B on the same device means stopping A and starting B. It is simple and isolates failures, but each switch costs a process restart plus model load.

A **runtime** is one process that hosts several models. The image runtime loads checkpoints on demand and switches between them without restarting; the chat router keeps some models pinned in memory and swaps others through a shared lane. Switching inside a runtime is cheap, but all hosted models share the same process, memory budget, and failure domain.

The scheduler treats both the same way: an engine key owns devices. The difference is only visible in lanes. A standalone chat engine exposes numbered slots; the router exposes one lane per pinned model plus one shared `swap` lane; the image runtime exposes a single lane because it renders one job at a time.

A device can be given a **home** entry (what it returns to when idle) and a **fallback** (what it returns to when the home is unavailable). This is how "the coding harness's default model is always ready on gpu0" is expressed.

A device without a home starts nothing at boot and loads engines only on demand. Such a device can instead carry an **idleUnloadMs** budget: once nothing has used its resident engine for that long, the engine is stopped (persisted slots saved first) and the device goes empty, so a remote harness that occasionally renders an image or runs a translation does not keep a large chat model resident between uses. The two are exclusive by validation: an empty device with a home would reload it immediately, defeating the unload.

### 4.4 Enabled versus published

Enabling a recipe makes it startable. Publishing gives it a client-visible name. They are separate steps for three reasons:

1. **Aliases**: `medical` and `medgemma` may both point at the same entry. A client written against a role-like name keeps working when the underlying model changes; only the host file changes.
2. **Capabilities are namespaced**: an entry is published under `chat`, `embeddings`, `stt`, `tts`, or `images`, so the same name can mean different entries in different APIs and a client cannot accidentally send a chat request to an embedding-only model.
3. **Private entries**: an entry may be enabled for internal use (a prompt enhancer used only through a role) without appearing in the chat list.

```diagram
endpoints.openai.chat          enabled entries
  qwen        ──────────────▶  qwen-chat          (llama, gpu0, home)
  medical     ──┐
  medgemma    ──┴───────────▶  medgemma           (llama, gpu0)
  translate   ──────────────▶  translate-cpu      (llama, cpu)
endpoints.openai.embeddings
  embed       ──────────────▶  embed-small        (llama, cpu)
endpoints.openai.images
  sd          ──────────────▶  sd-main            (sd-recipe, runtime on gpu1)
endpoints.roles
  enhance:qwen-t2i ─────────▶  qwen-pe-t2i        (must be an enabled chat entry)
```

### 4.5 Roles

A role such as `enhance:<style>` maps to an enabled chat-capable entry. The client finds the role in `GET /api/registry` under `operations.chat[].roles` and sends the row's public `id` as `model`. A role alone does not publish an endpoint. If the entry has no chat alias, the role appears only in `endpoints.roles`.

The service deliberately does not route by role. If it did, every application's notion of a role would have to be encoded in the service, and the service would become an application-specific router. Keeping roles as validated metadata keeps the service general: a new application can define new roles in the host file and read them back without any code change.

### 4.6 What a client sees

Discovery is derived entirely from the configuration and from an offline availability check:

- The index lists every route with its purpose, the exclusivity mode, and which capabilities are configured.
- `GET /v1/models` keeps a compatibility view that can merge several operations under one name. For example, a shared chat and embedding ID shows chat availability.
- `GET /api/registry` lists enabled entries, runtimes, roles and upstreams. Its `operations` arrays expose each published alias separately per operation. Configuration validation checks whether the target supports that route. Discovery and dispatch then check the entry's availability first and its backing runtime's second. A positive result does not reserve devices or guarantee admission. See [endpoint rules and discovery](docs/config-v2.md#8-endpoints--extensions).
- The OpenAPI document reflects the active configuration, so a generated client knows the real model names and parameters.
- Status shows live state: which engine owns which device, what is queued, which client holds what.

Availability is computed without touching the GPU, so a client can learn that a model is configured but not yet installed and act accordingly (for instance, by not offering it).

## 5. The life of a request

The clearest way to understand the service is to follow one chat request from arrival to completion.

```diagram
client ──POST /v1/chat/completions {model:"medical:interactive"}──▶ gateway
                                                                      │
   1. identify client (X-Client-Id / User-Agent / anonymous)          │
   2. resolve "medical" → enabled entry medgemma → key llama:medgemma  │
   3. check capability (chat) and availability (files, binary)        │
   4. class from suffix ":interactive" (or header, or body field)     │
   5. choose lane (tool-bearing session → slot 0, otherwise slot 1)   │
   6. exclusivity check: may this client use gpu0 right now?          │
   7. enqueue {key, devices:[gpu0], class, lane, client, session}     │
                                                                      ▼
                                                                 scheduler
   8. the rule decides: gpu0 is running qwen, nothing else waits,     │
      the request is interactive → switch gpu0 to medgemma            │
   9. device pool: save qwen's KV slot (if enabled), stop qwen,       │
      verify memory freed, start medgemma, wait until it answers      │
  10. grant lease (gpu0, lane 1) to the request                       │
                                                                      ▼
  11. gateway proxies the request to medgemma, streams the answer     │
  12. release lease; note lastChat only if class was chat             │
  13. idle return: after idleReturnMs with no demand, gpu0 goes       │
      back to lastChat → home → fallback (qwen)                       │
```

Each numbered step corresponds to a part of the service that has one job, and the order matters:

- Steps 1–6 happen before anything is queued, so a bad request (unknown model, wrong capability, unavailable files, conflicting client) fails instantly with a precise error instead of waiting behind other work.
- Step 7 turns an HTTP request into a *demand*: an engine key, its devices, a class, and a lane. From here the scheduler does not know or care that it is a chat request.
- Steps 8–10 are the scheduler and device pool. The decision ("switch") and the execution ("stop, verify, start") are separate so the decision can be reasoned about and tested without hardware.
- Steps 11–13 are the gateway again. The lease is held for the whole stream so the engine cannot be taken away mid-answer, and the release is what lets the next decision happen.

Non-streaming chat requests are still streamed from the engine internally and reassembled before being returned. This is not an optimisation; it is how the service notices a stalled engine (no token for a long time) even when the client asked for a single JSON answer.

Durable tasks (image renders, one-shot CLI runs) follow the same path with two differences: the request is recorded in a database before it is queued, so it survives a service restart, and the client polls or waits for the result instead of holding the connection.

## 6. Resource locks

There are four kinds of locking in the service, at four different levels. Keeping them distinct is what makes the behaviour predictable.

```diagram
┌──────────────────────────────────────────────────────────────┐
│ Level 0  host singleton: one model-service per machine       │
│ ┌──────────────────────────────────────────────────────────┐ │
│ │ Level 1  device ownership: exclusive or budgeted         │ │
│ │ ┌──────────────────────────────────────────────────────┐ │ │
│ │ │ Level 2  leases: one request per lane of an engine    │ │ │
│ │ └──────────────────────────────────────────────────────┘ │ │
│ └──────────────────────────────────────────────────────────┘ │
│ Level 3  client exclusivity: which program may use a device   │
│          (a policy over level 1, enforced before enqueue)     │
└──────────────────────────────────────────────────────────────┘
```

### 6.1 Level 0: one service per host

On start the service binds an abstract Unix socket whose name is fixed. If another instance already holds it, the new one exits. This prevents the most damaging failure in a GPU host: two managers each believing they own the devices.

### 6.2 Level 1: device ownership

**Exclusive by default, opt-in budgeted co-residency.** Every device defaults to `"sharing": "exclusive"` (at most one engine owns the device at a time). An operator may opt a device into `"sharing": "budget"` with a declared `capacityMiB` so multiple engines (such as a vision sidecar alongside a `llama-router` runtime) can share that device within an explicit memory budget, backed by union PID attribution and pre-launch `freeMiB >= needMiB + reserveMiB` headroom checks. When a budgeted device is full, the scheduler evicts idle unpinned residents one step at a time in tiered order (router swap sub-models, then single-device engines, then multi-device engines) and fails fast with `503 insufficient_vram` when active pins (static or via `/api/pins`) leave too little room.

**Multi-device engines claim atomically.** An engine declared on two GPUs either gets both or waits. The scheduler never leaves a device half-claimed.

**Device states.** Each device is in one of: *empty* (no engine), *starting*, *ready*, *stopping*, or *blocked*. Independently it may be flagged *drained* (an operator asked that nothing be started on it), *foreign* (processes not started by the service are using the GPU), or *degraded* (the resident engine fails health probes).

**A switch is a verified transaction.** Replacing engine A with engine B on a device is never "kill and start":

```diagram
   ready(A) ──▶ stopping ──▶ empty ──▶ starting(B) ──▶ ready(B)
     │             │           │           │
     │             │           │           └─ probe until B answers;
     │             │           │              on failure retry once,
     │             │           │              then mark B failed on
     │             │           │              this device
     │             │           └─ wait until GPU memory is actually
     │             │              released (freedMs) and no foreign
     │             │              process appeared (freeMs, reserveMiB)
     │             └─ drain running leases, save A's KV slot if
     │                opted in, send stop, wait for exit
     └─ decided by the scheduler, never by a request
```

Waiting for memory to be freed is what makes model loads reliable: the driver releases memory slightly after the process exits, and starting B immediately would sometimes fail or load partially on the CPU. The reserve threshold also catches a foreign process that grabbed memory in the gap; the device is then flagged foreign and nothing is started until it is clear.

**Failure handling.** If B fails to start twice, the pair (device, B) is recorded as failed so the scheduler does not loop on it, and the queued requests for B are rejected with a clear reason. A device that has no startable return target (home and fallback both failed) becomes *blocked*: it serves nothing until an operator resumes it or a reload fixes the configuration. A resident engine that fails probes becomes *degraded* and is rechecked with increasing delays; after repeated failures its device is blocked.

**One-shot processes also own the device.** A CLI task runs as a process that owns its device for the duration of the task. It takes the device through the same switch path (the resident engine is stopped first), so a CLI run never competes with a server for GPU memory.

**Processes are supervised, not trusted.** Engines run in their own process group and are identified by PID plus start time, so a recycled PID cannot be mistaken for a live engine. On boot the service reads the engines it previously recorded, stops any that still exist, and only then starts fresh. Within isolation modes that use cgroups or containers, GPU processes are attributed to engines by cgroup rather than by PID, which is how "foreign" is distinguished from "ours".

### 6.3 Level 2: leases

A lease is the scheduler's promise that a specific engine is resident on its devices and that one lane of it belongs to the holder until released. While any lease on a device is active the scheduler will not switch that device; a decision to switch turns into *draining*: no new leases are granted to the resident engine, and the switch happens the moment the last running lease is released. Running work is never killed to make room, only prevented from being followed by more of the same. Leases are what make a long streaming answer safe and what makes "drain" meaningful.

Lanes bound concurrency. A chat engine with two slots can hold two leases; the image runtime holds one; the router holds one per pinned model plus one on the shared swap lane. A request for a lane that is busy waits even though the engine is resident.

**Slot routing.** Standalone `llama` entries can opt into `tools-on-0`. With multiple slots, the gateway favors the owning tool conversation on slot 0 and sends requests without tools to slot 1. It identifies the conversation by `X-Session-Id`, falling back to a hash of the first system or developer message and the first user message. Slot routing promotes cache reuse; saving slot 0 across switches is a separate opt-in.

**Managed HTTP chat.** The scheduler still leases the configured devices, but the upstream controls its own KV cache. The gateway preserves the caller's streaming choice and does not inject `id_slot` or `cache_prompt` or forward `X-Session-Id`. The harness must supply the conversation on each turn, even when the same engine returns.

### 6.4 Level 3: client exclusivity

Device ownership says which *engine* holds a device. Exclusivity says which *program* is allowed to make demands on it. It is a policy enforced before a request is queued, so a client that would conflict is told immediately.

**Identification.** A client is the value of the client-id header; if absent, the product name of the user agent; if absent, "anonymous". A harness and its subprocesses share the lock by sending the same client id; two unrelated programs with the same user agent are treated as one client, which is the accepted cost of a header-free default.

**Modes.**

| Mode | Meaning | Typical use |
| --- | --- | --- |
| `single-client` | One client owns the whole host at a time. | A coding harness that must never be slowed by anything else. |
| `per-device` | One client per device; a request claims all devices of its engine atomically. | Art-studio on gpu1 while a harness owns gpu0 and translation runs on the CPU. |
| `shared` | No client locking; only the scheduler's class rules arbitrate. | A single trusted user juggling scripts. |

**Release.** Ownership ends when the client has been idle for `idleReleaseMs` (default two minutes), when the client releases explicitly, or when the operator releases it. Some clients (the admin tool, health checks) are exempt and never take ownership.

**Conflict.** A conflicting request receives `503 resource_busy` with the active client, the devices it holds, and how long it has been idle. The response is designed to be actionable: a client can decide to wait, to retry after the idle window, or to tell the user who is in the way. There is no queuing across clients in exclusive modes, by design: a lock that silently queues is indistinguishable from a hang.

```diagram
per-device, two clients:

  gpu0 ─ owned by "opencode"      gpu1 ─ owned by "art-studio"     cpu ─ free
  ┌──────────────────────┐        ┌──────────────────────┐
  │ qwen (chat)          │        │ sd runtime           │
  └──────────────────────┘        └──────────────────────┘

  art-studio asks for a chat on qwen-pe placed on gpu0 → 503 resource_busy
      (active client "opencode", devices [gpu0], idle 12 s)
  art-studio asks for a chat on qwen-pe placed on cpu  → granted; cpu now owned by art-studio
```

This example shows why placement and exclusivity interact: if the art studio's prompt enhancer must run while the harness owns gpu0, the enhancer is enabled on a different device. The service makes the conflict explicit instead of silently sharing.

## 7. Scheduling

The scheduler answers one question repeatedly: *given what is resident, what is running, and what is waiting, which device should switch to which engine, if any?* The answer is produced by a pure rule, a function from a snapshot of the cluster to a list of switch actions, with no clocks, no sockets, and no side effects. The runtime around it collects the snapshot, applies the actions through the device pool, grants leases, and re-runs the rule whenever anything changes (an arrival, a completion, a timer). The pure rule is what makes the behaviour testable and explainable; every decision is reproducible from the snapshot.

### 7.1 Classes

Every demand has a class: `chat` (a person is waiting for an answer), `interactive` (a person is waiting but a short delay is acceptable), or `batch` (nobody is waiting). Higher classes beat lower ones; within a class, first come first served. The class comes from a header, a body field, or a suffix on the model name (`medical:interactive`), the last being useful for clients whose configuration can name a model but not set headers.

Only `chat` requests record the device's *last chat* engine. This is the mechanism that keeps the harness's default model as the thing a device returns to: an interactive detour to the medical model does not become the new default, while an explicit chat on the medical model does.

### 7.2 The rule, in order

The rule evaluates each clause in order and the first applicable one wins per device. The ordering encodes the service's priorities.

```diagram
 1. Preempt      a ready CHAT demand needs an engine not resident on its
                 devices → switch as soon as the device is free: stop
                 granting leases to the resident engine, let running
                 work finish, then switch (queued batch work stays queued)

 2. Stay         the resident engine has ready work and a free lane → run it,
                 unless: a higher class is waiting for a different engine,
                 the current class has exceeded its streak (interactive 8,
                 batch 32), or an eager return is due.
                 Image batch work is grouped by checkpoint so the runtime
                 does not alternate between checkpoints job by job.

 3. Hold         the resident engine has pending work (blocked on dependencies
                 that are ready or running) → keep it resident for holdMs
                 (15 s), or holdRemoteMs (10 min) if every dependency runs on
                 other devices, rather than switching away and back.

 4. Eager return a job finished for a registered session with no more
                 work for that job on the session's devices → request
                 return without waiting for the idle timer. Only a
                 standalone llama chat on lane 0 registers a session.

 5. Switch       waiting work needs a different engine → switch to the
                 highest-class, oldest waiting demand. Batch work waits
                 chatLingerMs (5 s) after a chat that made tool calls,
                 because a tool result usually comes straight back.

 5b. Prewarm     a client announced it will need engine X next (header or
                 explicit call) while its current work runs elsewhere →
                 switch the idle device to X now so the hand-off is instant.

 6. Idle return  nothing waits and the device has been idle for idleReturnMs
                 (90 s; immediately if the device is empty) → return to
                 lastChat, else home, else fallback.

 6b. Idle unload the device has idleUnloadMs set and its resident engine
                 (every device it spans) has been idle that long → save
                 persisted slots, stop the engine, forget lastChat, leave
                 the device empty until the next request.
```

Some consequences worth spelling out:

- **A chat request waits for at most one batch job, never for the queue.** Rule 1 fires before rule 2 can hand the resident engine its next batch job, so the chat waits only for the render already in flight. Killing in-flight work was rejected: a render that is seconds from finishing is worth more than the seconds saved, and the chat still arrives ahead of everything queued.
- **Batch work is not starved either.** The streak limits in rule 2 force a device to look at other classes after a bounded number of consecutive jobs, and rule 5 picks the oldest waiting demand per class.
- **Switching is expensive, so the rule is biased against it.** Rules 2 and 3 keep the resident engine whenever there is a plausible reason to; rule 5 only switches when something is genuinely waiting; rule 6 waits 90 s before going home, in case the detour continues.
- **Return targets are a chain, not a single value.** lastChat captures "what the person was using"; home captures "what this device is for"; fallback captures "something that at least works". Each is skipped if it is unavailable or has failed on this device.

### 7.3 Dependencies, hold, and prewarm

The scheduler understands a demand that depends on other demands (a render that must wait for a prompt enhancement). A dependent demand is *pending* until its dependencies are running or ready, and the hold rule keeps its engine resident while they finish. When the dependencies run on *other* devices the hold is long, because the right thing is usually to keep the renderer loaded while the enhancer works elsewhere, and prewarm goes one step further by loading the renderer before its input is ready. Today the public task API submits independent tasks; dependency chains are a scheduler capability used for pipelines and ready for clients that need them.

### 7.4 Watchdogs

An engine that accepted a request and stopped producing output is a hung engine, and a hung engine holds a device forever. Two timers guard against this: a per-request deadline (30 minutes for chat) and a stall timeout (5 minutes without a token). When either fires, the request is failed and the engine is recycled: a standalone engine is stopped and restarted on next demand; a router unloads only the model that hung. The stall detector is why even non-streaming requests are streamed internally.

### 7.5 Operator controls

`drain` stops granting leases on a device, waits for running work, stops the engine, and leaves the device empty until `resume` (returning retryable `503` while keeping admission closed if an in-flight transition or active CLI process has not settled before timeout). `release` clears a client's ownership. `shutdown` drains everything with a bounded wait. These are loopback-only routes, exercised through a small admin command, so that a remote client can never take a device away from a local user.

## 8. Engines

Every engine family is wrapped by an adapter that gives the rest of the service the same small interface: start on these devices, report readiness, serve a request on a lane, stop. What differs is what happens inside.

### 8.1 Standalone chat engine

One model per process, launched with the recipe's files and flags plus device binding. It exposes numbered slots; the number of slots is a host-level choice because it trades memory for concurrency.

**KV slot persistence** is an opt-in per entry. When a device switches away from a persisted engine, the contents of its slots (the conversation's attention cache) are saved to a fast local directory; when the engine comes back, they are restored, so a conversation that was interrupted by a detour to another model resumes without re-reading its whole history. Saved slots are keyed by a fingerprint of the model file, projector, binary, and launch arguments, so a changed configuration never restores a cache that no longer matches. The directory has a size budget with least-recently-used eviction, and a clean slot (nothing processed since the last save) is skipped to avoid pointless writes.

### 8.2 Chat router runtime

One process hosting several chat models. Models marked *pinned* are loaded once and stay; the others share a single *swap* lane and are loaded on demand, evicting the previous swappable model. Since all of this happens inside one process, the device does not go through a stop/verify/start cycle to move between hosted models; only moving between the router and a different engine does.

The router is the right tool when several small models must be instantly available together (an embedding model pinned next to a chat model) and the standalone engine is the right tool when a model needs the whole device or a different binary build.

### 8.3 Image runtime

One process hosting several checkpoints with their companion files, rendering one job at a time. Switching checkpoints is an internal reload, which is why image batch work is grouped by checkpoint in the scheduling rule: once the runtime has a checkpoint loaded, finishing that checkpoint's queue before moving on avoids repeated reloads. LoRA adapters are applied per request, so a style change does not require a reload.

### 8.4 Generic HTTP engines

Any local inference server that speaks HTTP (a speech recogniser, a Python serving framework, a node-graph image tool, an embedding or rerank server) can be an engine without a dedicated adapter. The recipe gives the binary, the files, a command template with placeholders for the port and file paths (expanded as an argument list, never through a shell), and a health probe. The service launches it, waits for the probe, and treats it like any other engine: one device owner, leases, exclusivity, isolation, watchdogs.

What the service can translate for it depends on the protocols the recipe declares: a server that speaks a supported OpenAI-shaped protocol (`openai-chat`, `openai-embeddings`, `openai-stt`, `openai-tts`) can be published under the matching capability, and an HTTP engine is reachable raw through the upstream passthrough when explicitly bound in `endpoints.upstream` (a protocol declaration alone does not create a route), where the service acquires the lease and forwards the request untouched (HTTP image generation uses passthrough until an OpenAI images translator exists). This is the extension point for "a new kind of server": as long as the server has a health endpoint and a port, no code is needed.

### 8.5 One-shot CLI engines

A `cli` recipe is a command template. A task provides inputs: blobs are made available as read-only paths, parameters are substituted into arguments, and the command runs in a private working directory. Declared output paths are collected into blobs when it exits. The process reserves its device under a lease exactly like a server would, so the resident engine is stopped before it starts and restored after it finishes. This is how a medical pipeline, a batch transcription, or any tool with a binary and no server mode joins the same scheduling world without a dedicated adapter.

### 8.6 Lanes, per family

```diagram
standalone chat     slots 0..n-1    (tools-on-0 routing)
router              <pinned id>…    one lane per pinned model
                    swap            one shared lane for swappable models
image runtime       0               one render at a time
http                0               one request at a time per device
cli                 0               one process at a time
```

## 9. Isolation

An engine process is confined according to the host's isolation mode. The choice affects safety and attribution, not scheduling.

- **direct**: the process runs as the service's user, pinned to its device (CPU affinity for the CPU device, device visibility for GPUs). Simplest; relies on the engines being well behaved.
- **systemd scope**: each engine runs in its own transient scope, which gives it a cgroup with memory and CPU limits and makes "kill everything belonging to this engine" exact.
- **container**: each engine runs in a container with the model directory and only the directories of its referenced files mounted read-only, the specific GPU passed through by UUID, and nothing else. GPU processes are attributed to engines by cgroup, which is what lets the foreign-process detection work inside containers.

In all modes the engine runs in its own process group, is recorded with its PID and start time, and is reaped on the next boot if the service crashed. Isolation never changes what a recipe looks like; the same recipe runs under any mode.

## 10. Durable tasks and blobs

Chat is synchronous: the client waits on the connection. Renders and CLI runs are not: they may take minutes, the client may be a script that exits, and a service restart should not lose them. Tasks give them a durable life.

```diagram
client ─PUT /api/blobs/{sha}─▶ blob store (content-addressed, dedup)
client ─POST /api/tasks {kind, recipe, inputs, idempotencyKey}─▶
        │
        ▼
   validate → resolve seed → write row (queued) → enqueue demand
        │
        ▼  lease granted
   run on engine → store outputs as blobs → mark done → release lease
        │
        ▼
client ─GET /api/tasks/{id}─▶ state, outputs (blob hashes)
client ─GET /api/tasks/{id}/wait─▶ blocks until done or timeout
client ─POST /api/tasks/{id}/ack─▶ record deleted; GC otherwise after retention
```

Decisions behind this shape:

- **Idempotency keys are scoped by client.** A client retrying a submission after a network hiccup gets the same task back, and two clients cannot collide on a key.
- **Seeds are resolved before the row is written.** A render that is retried after a crash produces the same image, because the random seed became part of the durable request before anything ran.
- **Outputs are stored before the lease is released and before the row is marked done.** A crash between those steps leaves a task that re-runs, never one that claims an output it does not have.
- **Blobs are content-addressed.** The same input image uploaded by two tools is stored once; outputs are referenced by hash so a client can verify what it downloaded.
- **Tasks resume on boot.** Unfinished rows are re-queued when the service starts, so a reboot in the middle of a batch continues it.
- **Garbage collection is bounded by both time and space.** Finished tasks and unreferenced blobs are removed after a retention period, and earlier if free disk drops below a floor. Acknowledging a task removes it immediately.
- **Limits are explicit.** A maximum queue depth, a maximum blob size, and a maximum image pixel count prevent a runaway client from filling memory or disk.

The task `check` route validates a body without running it, so a client can discover a bad parameter before uploading inputs. The `cancel` route aborts a queued or running task; a render in flight is interrupted at the engine.

## 11. LoRA adapters

A LoRA is a small file that modifies a base model's behaviour at request time. The service treats adapters as part of a recipe, not as separate models, because an adapter is meaningless without its base.

**Declaration.** A recipe lists its adapters by id with their files. The files are installed and linked like any other model file. Availability differs by engine family because of how each loads adapters: for the image runtime, adapters are applied per request, so a missing adapter disables only that adapter while the base entry stays available for plain requests; for chat entries (`llama` and `llama-router-model`), every declared adapter is loaded when the model starts, so a missing adapter marks the entry itself unavailable (and can prevent a router from starting if the entry is startup-pinned).

**Discovery.** The models list shows each entry's adapters, so a client can offer them without a separate catalogue.

**Activation.** A request names adapters by id with a scale. The service validates the ids against the entry and translates them for the engine:

- A chat engine loads all declared adapters at start with zero scale and the request sets the per-adapter scale, so changing adapters between requests never restarts the engine.
- The image runtime takes adapter paths and multipliers per render request.

**Constraint.** Chat entries that declare adapters cannot also use KV slot persistence. The saved attention cache depends on the adapter scales in effect when it was computed, and restoring it under different scales would silently corrupt answers. The configuration rejects the combination rather than trusting a fingerprint to cover every case.

Adding an adapter is a recipe edit and an install; no code changes and no restart beyond a reload.

## 12. Online reload

Configuration changes should not require stopping the service, because stopping it stops every engine and every client. A reload re-reads recipes and the host file and applies the difference.

```diagram
reload requested (admin route, admin command, or SIGHUP)
   │
   ├─ parse + validate the new configuration
   │     invalid → 400, keep running the old configuration unchanged
   │
   ├─ compare with the running configuration
   │     a blocker changed (listen address, data root, models root,
   │     derived root, slot directory, device identities) → 409,
   │     keep the old configuration; a restart is required
   │
   ├─ for each running engine, compare its launch fingerprint
   │     unchanged → keep running, requests continue untouched
   │     changed or entry removed → drain, stop, let the scheduler
   │                                 start the new version on demand
   │
   └─ swap the published tables, roles, policy, and discovery
```

The launch fingerprint (binary, files, flags, devices, isolation settings) is the key idea: an engine whose fingerprint is unchanged is provably the same thing the new configuration would start, so it stays. While a reload is in flight, admission is frozen for stale or removed engine keys so idle devices cannot launch an outgoing configuration mid-reload; if a stale CLI process is still active past the drain timeout, the reload rejects with retryable `503` without swapping configuration. Everything that is only metadata (descriptions, tags, aliases, roles, scheduler timings) applies instantly. Work queued for a restarted engine waits rather than failing, while work queued for a removed or moved entry fails cleanly with retryable `503`.

Installing model files is likewise an online operation: the installer only ever adds files and links, never overwrites, so it can run while engines serve; a reload afterwards makes the new entries available.

## 13. Operations

- **Bootstrap** is a one-time action on a fresh checkout: it installs and starts the user service unit without enabling it at boot and refuses to overwrite an existing, different unit.
- **Setup** is the home of every later change: checking the configuration, updating the unit, managing the Hugging Face download environment.
- **Models** checks what is installed versus what enabled recipes need (offline and read-only) and installs the missing selected files.
- **modelctl** is the admin client: status, drain, resume, release, reload, shutdown, all over loopback.
- **Logs** are structured events (one line per event with a name and fields), so a question such as "why did gpu0 switch at 14:02" is answered by filtering on the switch reason the rule recorded.

Three safety rules are absolute: the service never compiles, downloads, or upgrades an engine binary; GPU smoke tests run only in an explicitly approved exclusive window; and no second GPU owner is ever run alongside an active backend.

## 14. Scenarios

How the intended uses map onto the pieces above.

**Coding harness with a default model and a medical detour.** The harness is a client with its own id. `qwen` is the home of gpu0 and has slot persistence. The harness sends its normal chat to `qwen`. For a medical question it sends a request to `medical:interactive`. The rule switches gpu0 to the medical model (saving qwen's slots), serves the answer, and since the class was interactive does not record it as lastChat; 90 s later, or immediately when the next `qwen` chat arrives, gpu0 is back on qwen with its cache restored. No service configuration mentions the harness; the harness only needed to know the two published names, which it read from discovery.

**Art studio.** The studio selects an `enhance:<style>` chat alias and submits durable renders on gpu1. With an HTTP enhancer, a matching task `sessionId` alone does not bring the enhancer back after every image. The next render can reuse the resident image engine. A new chat request can switch back on demand, or the scheduler can return to `lastChat` after the idle delay. Under `per-device` exclusivity a separate harness can hold gpu0 while the studio uses gpu1.

**Translation studio.** Translation runs on the CPU device as a standalone chat engine, published as `translate`. It never competes with the GPUs and under `per-device` it can be owned by its own client.

**Ad hoc auxiliary models with a remote harness.** The remote harness does not touch the local service; local scripts call embedding, translation, medical, or diffusion entries by published name, with class suffixes to express urgency. Exclusivity in `shared` mode lets the scheduler arbitrate purely by class.

**Adding a service.** A new model is a recipe plus an enable entry plus a published name. A new server kind is an `http` recipe with a command template and health probe; if it speaks a supported OpenAI-shaped protocol (`openai-chat`, `openai-embeddings`, `openai-stt`, `openai-tts`) it is published under that capability, otherwise clients reach it raw through passthrough. A new tool with no server is a `cli` recipe. Only a genuinely new translated wire protocol needs code.

## 15. Design decisions and rejected alternatives

| Decision | Alternative considered | Why this way |
| --- | --- | --- |
| Exclusive by default with opt-in `sharing: "budget"` | Unrestricted co-residency everywhere | Primary GPUs stay simple single-owner units; secondary GPUs or CPUs can opt into explicit `capacityMiB`/`memMiB` budgets with tiered eviction and live headroom checks. |
| Dynamic pins via TTL + SSE `/hold` | Track client OS PIDs | Avoids PID reuse and namespace/remote fragility; active requests auto-renew pins and SSE disconnect cleans up immediately on crash. |
| Pure scheduling rule over a snapshot | Event-driven decisions inside the device pool | A pure function is testable without hardware and every decision is explainable from its inputs. |
| Draining instead of killing on preemption | Abort batch work for chat | A nearly finished render is worth more than seconds of latency; chat still skips the queue. |
| Verified switches (memory freed, no foreign PIDs) | Stop then start immediately | Avoids half-loaded models and silent CPU fallback after the driver's delayed release. |
| Published ids are aliases to enabled entries | A separate registry or request-time fallback | One source of truth; unknown names fail loudly instead of quietly landing on the wrong model. |
| Roles are validated hints, not routing | The service resolves roles per application | Keeps the service general; each application defines and reads its own roles. |
| Class from header, body, or model suffix | Header only | Many clients can configure a model name but not headers. |
| Only `chat` sets lastChat | Any request sets it | A detour must not change what the device returns to. |
| Exclusivity rejects with 503 | Queue across clients | A visible conflict is actionable; a silent queue looks like a hang. |
| Client id from header, then user agent | Require a header | Works for unmodified clients while allowing precise ownership for those that set it. |
| Tasks durable in SQLite with content-addressed blobs | In-memory queue | Restarts and crashes must not lose renders; dedup across tools. |
| LoRA excluded with slot persistence | Fingerprint the scales | The cache is a function of the scales in effect; refusing is safer than trusting a fingerprint. |
| Reload keeps engines with unchanged fingerprint | Restart everything on reload | Metadata changes are instant; only engines whose launch would differ are restarted. |
| Operator-managed binaries | Auto-download or build | Native binaries are a security and stability boundary the service should not cross on its own. |
| Human-readable model storage with hard links | Opaque cache | Files can be found, audited, and shared across recipes without a database. |

## 16. Glossary of timings

| Setting | Default | Meaning |
| --- | --- | --- |
| idleReturnMs | 90 s | Idle time before a device returns to lastChat / home / fallback (immediate when the device is empty). |
| idleUnloadMs (per device) | off | Idle time before a device without a home stops its resident engine and forgets lastChat. |
| swapIdleUnloadMs (per `llama-router`) | off | Idle time before unpinned swap sub-models unload while the router and pinned models remain warm. |
| pins.defaultTtlMs / maxTtlMs | 2 min / 10 min | Default and maximum TTL for dynamic `/api/pins` reservations (auto-renewed on client activity, paused while `/hold` SSE is open). |
| chatLingerMs | 5 s | After a chat with tool calls, batch work waits this long before taking the device. |
| holdMs | 15 s | How long a resident engine is held for pending dependent work on the same devices. |
| holdRemoteMs | 10 min | Same, when every dependency runs on other devices. |
| maxStreak | 8 interactive / 32 batch | Consecutive same-class jobs before another waiting class gets the device. |
| idleReleaseMs | 2 min | Idle time before a client's exclusivity ownership lapses. |
| chatDeadlineMs | 30 min | Maximum duration of one chat request before the engine is recycled. |
| chatStallMs | 5 min | Maximum silence from the engine before it is considered hung. |
| drainTimeoutMs | 2 min | Maximum wait for running work when draining a device. |
| retentionDays | 7 | How long finished tasks and their blobs are kept unless acknowledged. |
| diskFloorMiB | 20 GiB | Free-disk floor below which garbage collection runs early. |
| maxQueuedTasks | 64 | Maximum queued durable tasks. |
