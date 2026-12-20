import assert from "node:assert/strict";
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { Audio } from "./audio.ts";
import { Blobs, sha256 } from "./blobs.ts";
import { configDiagnostics, loraKey, parseHostConfig } from "./config/loader.ts";
import type { EngineManager, Instance } from "./engines/adapter.ts";
import { LocalEngineManager } from "./engines/manager.ts";
import type { GpuProbe } from "./engines/nvidia.ts";
import { Gateway } from "./gateway.ts";
import { createHttpServer, guard, registryView } from "./http.ts";
import { Images } from "./images.ts";
import { noopLog } from "./log.ts";
import { computeUnavailable, Reloader } from "./reload.ts";
import { Scheduler } from "./scheduler/index.ts";
import { Store } from "./store.ts";
import { Tasks } from "./tasks.ts";

// Never let ambient shell overrides hijack fake-engine subprocess tests into launching real GPU servers.
for (const k of Object.keys(process.env)) {
  if (k === "LLAMA_SERVER_BIN" || k === "SD_SERVER_BIN" || k.startsWith("MODEL_SERVICE_")) delete process.env[k];
}

const fakeProbe: GpuProbe = {
  snapshot: async () => new Map([["GPU-0", { uuid: "GPU-0", usedMiB: 100, totalMiB: 24576, apps: [] }]]),
};

function makeScript(dir: string, name: string, body: string): string {
  const p = join(dir, name);
  writeFileSync(p, `#!${process.execPath}\n${body}\n`, "utf8");
  chmodSync(p, 0o755);
  return p;
}

function makeWav(seconds: number, sampleRate = 16000): Buffer {
  const dataBytes = Math.round(seconds * sampleRate * 2);
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write("RIFF", 0, "latin1");
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write("WAVE", 8, "latin1");
  buf.write("fmt ", 12, "latin1");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20); // PCM
  buf.writeUInt16LE(1, 22); // mono
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28); // byteRate
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36, "latin1");
  buf.writeUInt32LE(dataBytes, 40);
  return buf;
}

describe("HTTP guard", () => {
  const hosts = new Set(["127.0.0.1", "localhost"]);
  it("enforces host, origin, OPTIONS, content-type, admin loopback, and remote token", () => {
    assert.equal(guard({ method: "GET", headers: { host: "evil.com" }, url: "/v1/models", remoteAddress: "127.0.0.1" }, hosts, [])?.[0], 421);
    assert.equal(guard({ method: "GET", headers: { host: "127.0.0.1:8095", origin: "https://evil.com" }, url: "/v1/models", remoteAddress: "127.0.0.1" }, hosts, [])?.[0], 403);
    assert.equal(guard({ method: "OPTIONS", headers: { host: "127.0.0.1:8095" }, url: "/v1/models", remoteAddress: "127.0.0.1" }, hosts, [])?.[0], 405);
    assert.equal(guard({ method: "POST", headers: { host: "127.0.0.1:8095", "content-type": "text/plain" }, url: "/v1/chat/completions", remoteAddress: "127.0.0.1" }, hosts, [])?.[0], 415);
    assert.equal(guard({ method: "POST", headers: { host: "127.0.0.1:8095", "content-type": "application/json" }, url: "/admin/shutdown", remoteAddress: "192.168.1.50" }, hosts, [])?.[0], 403);
    assert.equal(guard({ method: "GET", headers: { host: "127.0.0.1:8095" }, url: "/v1/models", remoteAddress: "192.168.1.50" }, hosts, [], "secret")?.[0], 401);
    assert.equal(guard({ method: "GET", headers: { host: "127.0.0.1:8095", authorization: "Bearer secret" }, url: "/v1/models", remoteAddress: "192.168.1.50" }, hosts, [], "secret"), null);
  });
});

describe("HTTP end-to-end (chat, exclusivity, audio, blobs, sd+cli tasks, upstream)", () => {
  it("serves OpenAI chat/audio, enforces single-client exclusivity, runs sd & cli tasks, and proxies /upstream", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-http-e2e-"));
    try {
      const mChat = join(tmp, "chat.gguf");
      const mAudio = join(tmp, "audio.gguf");
      const mDiff = join(tmp, "diff.safetensors");
      const mUpscale = join(tmp, "up.bin");
      const mStyleLora = join(tmp, "style.safetensors");
      const mMedLora = join(tmp, "med.gguf");
      for (const f of [mChat, mAudio, mDiff, mUpscale, mStyleLora, mMedLora]) writeFileSync(f, "weights");

      const recipesDir = join(tmp, "recipes");
      mkdirSync(join(recipesDir, "t"), { recursive: true });
      writeFileSync(
        join(recipesDir, "t/chat.json"),
        JSON.stringify({ adapter: "llama", binary: "llama", name: "Chat", description: "General chat", tags: ["general"], files: { model: mChat }, context: 8192 }),
      );
      writeFileSync(
        join(recipesDir, "t/chat-lora.json"),
        JSON.stringify({ adapter: "llama", binary: "llama", name: "Chat+LoRA", files: { model: mChat }, context: 8192, loras: { med: { file: mMedLora, strength: 0.75 } } }),
      );
      writeFileSync(
        join(recipesDir, "t/audio.json"),
        JSON.stringify({
          adapter: "llama-router-model",
          files: { model: mAudio },
          ctxSize: 4096,
          capabilities: { stt: { maxSeconds: 30 }, tts: { voices: ["female", "male"], defaultVoice: "female", maxChars: 200, sampleRate: 24000, streaming: true } },
        }),
      );
      writeFileSync(
        join(recipesDir, "t/sd.json"),
        JSON.stringify({
          adapter: "sd-recipe",
          sdRecipe: "demo-sd",
          files: { diffusion_model: mDiff },
          sample: { sample_steps: 4 },
          limits: { maxPixels: 1024 * 1024, maxInputImages: 4 },
          modes: ["generate", "edit"],
          loras: { style: { file: mStyleLora, strength: 0.8 } },
        }),
      );
      writeFileSync(
        join(recipesDir, "t/cli.json"),
        JSON.stringify({
          adapter: "cli",
          binary: "upscale",
          files: { weights: mUpscale },
          inputs: { image: { kind: "blob", required: true }, scale: { kind: "integer", enum: [2, 4], default: 2 } },
          outputs: { image: { kind: "blob", path: "{work}/out.png" } },
          command: ["-i", "{input:image}", "-o", "{work}/out.png", "-s", "{input:scale}"],
          timeoutMs: 5000,
        }),
      );

      const llamaBin = makeScript(
        tmp,
        "stub-llama",
        `
        const http = require("node:http");
        const fs = require("node:fs");
        const args = process.argv.slice(2);
        const arg = (k) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : undefined; };
        const port = Number(arg("--port"));
        const key = arg("--api-key");
        const preset = arg("--models-preset");
        const isRouter = !!preset;
        const loraNote = (body) => (body.lora ? " lora=" + JSON.stringify(body.lora) + " loaded=" + arg("--lora-scaled") : "");
        const states = {};
        if (isRouter) {
          const ini = fs.readFileSync(preset, "utf8");
          for (const m of ini.matchAll(/^\\[([^\\]*][^\\]]*)\\]$/gm)) states[m[1]] = "unloaded";
        }
        http.createServer((req, res) => {
          if (req.headers.authorization !== "Bearer " + key) { res.writeHead(401); return res.end(); }
          if (req.url === "/health") { res.writeHead(200); return res.end("ok"); }
          if (!isRouter && req.url === "/props") {
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify({ model_path: arg("-m"), n_ctx_train: 16384 }));
          }
          if (!isRouter && req.url === "/slots") {
            const np = Number(arg("-np"));
            const ctx = Number(arg("-c"));
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify(Array.from({ length: np }, (_, id) => ({ id, n_ctx: ctx }))));
          }
          if (!isRouter && req.url.startsWith("/slots/0?action=")) {
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify({ n_saved: 10, n_restored: 10 }));
          }
          if (isRouter && req.url === "/models") {
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify({ data: Object.entries(states).map(([id, value]) => ({ id, status: { value } })) }));
          }
          const chunks = [];
          req.on("data", (c) => chunks.push(c));
          req.on("end", () => {
            const raw = Buffer.concat(chunks);
            if (isRouter && (req.url === "/models/load" || req.url === "/models/unload")) {
              const { model } = JSON.parse(raw.toString("utf8"));
              states[model] = req.url.endsWith("/load") ? "loaded" : "unloaded";
              res.writeHead(200, { "Content-Type": "application/json" });
              return res.end("{}");
            }
            if (req.url === "/v1/audio/transcriptions") {
              res.writeHead(200, { "Content-Type": "application/json" });
              return res.end(JSON.stringify({ text: "hello from stt" }));
            }
            if (req.url === "/tts") {
              res.writeHead(200, { "Content-Type": "audio/pcm" });
              res.write(Buffer.from([1, 2, 3, 4]));
              return res.end(Buffer.from([5, 6, 7, 8]));
            }
            if (req.url === "/v1/chat/completions") {
              const body = JSON.parse(raw.toString("utf8"));
              if (body.stream) {
                res.writeHead(200, { "Content-Type": "text/event-stream" });
                res.write("data: " + JSON.stringify({ model: "internal", choices: [{ delta: { content: "slot=" + body.id_slot + loraNote(body) }, finish_reason: "stop" }] }) + "\\n\\n");
                return res.end("data: [DONE]\\n\\n");
              }
              res.writeHead(200, { "Content-Type": "application/json" });
              return res.end(JSON.stringify({ model: "internal", choices: [{ message: { content: "slot=" + body.id_slot + loraNote(body) }, finish_reason: "stop" }] }));
            }
            res.writeHead(404); res.end();
          });
        }).listen(port, "127.0.0.1");
        `,
      );

      const sdBin = makeScript(
        tmp,
        "stub-sd",
        `
        const http = require("node:http");
        const zlib = require("node:zlib");
        const args = process.argv.slice(2);
        const port = Number(args[args.indexOf("--listen-port") + 1]);
        const jobs = new Map();
        const counts = {};
        let seq = 0;
        http.createServer((req, res) => {
          if (req.url === "/sdcpp/v1/models/status") { res.writeHead(200); return res.end("{}"); }
          if (req.url === "/sdcpp/v1/capabilities") {
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify({ generation_model_selection: true, hello: "upstream" }));
          }
          if (req.url === "/gzip-test") {
            const gz = zlib.gzipSync(Buffer.from("compressed-payload"));
            res.writeHead(200, { "Content-Type": "text/plain", "Content-Encoding": "gzip", "Content-Length": String(gz.length) });
            return res.end(gz);
          }
          if (req.url === "/counts") {
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify(counts));
          }
          if (req.method === "POST" && req.url === "/sdcpp/v1/img_gen") {
            const chunks = [];
            req.on("data", (c) => chunks.push(c));
            req.on("end", () => {
              const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
              const k = body.prompt + ":" + body.seed;
              counts[k] = (counts[k] || 0) + 1;
              if (body.prompt === "fail-400") {
                res.writeHead(400, { "Content-Type": "application/json" });
                return res.end(JSON.stringify({ error: { message: "bad parameter" } }));
              }
              const id = "sd-" + (++seq) + "-" + body.seed;
              if (body.prompt === "flaky-second" && body.seed === 11 && counts[k] === 1) {
                jobs.set(id, { id, status: "failed", result: null, error: { message: "transient oom" } });
              } else {
                const lora = body.lora ? ":" + body.lora.map((l) => l.path + "@" + l.multiplier).join(",") : "";
                jobs.set(id, { id, status: "completed", result: { images: [{ index: 0, b64_json: Buffer.from("PNG:" + body.prompt + ":" + body.seed + lora).toString("base64") }] }, error: null });
              }
              res.writeHead(200, { "Content-Type": "application/json" });
              res.end(JSON.stringify({ id }));
            });
            return;
          }
          const m = /^\\/sdcpp\\/v1\\/jobs\\/([^/]+)$/.exec(req.url);
          if (m) {
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify(jobs.get(m[1])));
          }
          res.writeHead(404); res.end();
        }).listen(port, "127.0.0.1");
        `,
      );

      const cliBin = makeScript(
        tmp,
        "stub-cli",
        `
        const fs = require("node:fs");
        const args = process.argv.slice(2);
        const data = fs.readFileSync(args[args.indexOf("-i") + 1]);
        const scale = args[args.indexOf("-s") + 1];
        fs.writeFileSync(args[args.indexOf("-o") + 1], Buffer.concat([data, Buffer.from("+up" + scale)]));
        `,
      );

      const cfg = parseHostConfig(
        {
          schemaVersion: 2,
          dataRoot: join(tmp, "data"),
          modelsDir: join(tmp, "models"),
          recipeDirs: [recipesDir],
          binaries: { llama: llamaBin, sd: sdBin, upscale: cliBin },
          isolation: { mode: "direct" },
          devices: {
            gpu0: { kind: "gpu", uuid: "GPU-0", reserveMiB: 512, home: "qwen", freedMs: 500, freeMs: 0 },
            cpu: { kind: "cpu", reserveMiB: 1, home: "audio-cpu", freedMs: 500, freeMs: 0 },
          },
          policy: {
            exclusivity: { mode: "single-client", onConflict: "reject", idleReleaseMs: 60_000, exemptClients: ["modelctl"] },
            scheduler: { holdMs: 100, holdRemoteMs: 500, overlapRemotePrewarm: true, maxStreak: { interactive: 4, batch: 8 }, chatLingerMs: 50, idleReturnMs: 5000, pollBackoffMs: [5, 10] },
            limits: { maxQueuedTasks: 16, blobMaxBytes: 10 * 1024 * 1024, maxImagePixels: 16 * 1024 * 1024, retentionDays: 7, diskFloorMiB: 1 },
          },
          runtimes: {
            "sd-main": { adapter: "sd", binary: "sd", devices: ["gpu0"], backend: "cuda0" },
            "audio-cpu": { adapter: "llama-router", binary: "llama", devices: ["cpu"] },
          },
          enable: {
            qwen: { recipe: "t/chat", devices: ["gpu0"], slots: { count: 2, window: "shared", sideReserve: 1024, routing: "tools-on-0", persist: { slot: 0, skipIfClean: true } } },
            medgemma: { recipe: "t/chat-lora", devices: ["gpu0"], slots: { count: 1 }, description: "Medical specialist", tags: ["medical", "consult"] },
            "demo-sd": { recipe: "t/sd", runtime: "sd-main" },
            lfm3: { recipe: "t/audio", runtime: "audio-cpu", residency: "pinned" },
            upscale: { recipe: "t/cli", devices: ["gpu0"] },
          },
          endpoints: {
            openai: { chat: { "qwen-chat": "qwen", "medgemma-chat": "medgemma" }, images: { "demo-sd": "demo-sd" }, stt: { lfm3: "lfm3" }, tts: { lfm3: "lfm3" } },
            upstream: { sd: "sd-main" },
            roles: { judge: "qwen" },
          },
        },
        join(tmp, "host.json"),
        { rootDir: tmp },
      );

      const store = new Store(cfg.dataRoot);
      const blobs = new Blobs(cfg.dataRoot);
      const engines = new LocalEngineManager(cfg, store, blobs, fakeProbe, noopLog);
      const unavailable = new Map<string, string>();
      const scheduler = new Scheduler(cfg, engines, noopLog, unavailable);
      const gateway = new Gateway(cfg, scheduler, noopLog, unavailable);
      const audio = new Audio(cfg, scheduler, noopLog, unavailable);
      const tasks = new Tasks(cfg, store, blobs, engines, scheduler, noopLog, unavailable);
      const images = new Images(cfg, tasks, blobs, unavailable, noopLog);
      const server = createHttpServer({
        cfg,
        scheduler,
        gateway,
        audio,
        images,
        tasks,
        blobs,
        unavailable,
        log: noopLog,
        shutdown: () => {},
        status: () => ({ pid: process.pid, ...scheduler.status(), activeTasks: tasks.activeCount() }),
        reload: async (trigger) => ({ ok: true, trigger, restarted: [] }),
      });

      await new Promise<void>((res) => server.listen(0, "127.0.0.1", () => res()));
      const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;

      try {
        // 1. Discovery (GET /, GET /api, GET /openapi.json), Registry & Models
        const rootIndex = (await (await fetch(`${base}/`)).json()) as {
          service: string;
          capabilities: { openai: { images: { id: string }[]; chat: { id: string; loras?: { id: string }[] }[] } };
          routes: { method: string; path: string }[];
        };
        assert.equal(rootIndex.service, "model-service");
        assert.deepEqual(rootIndex.capabilities.openai.images.map((i) => i.id), ["demo-sd"]);
        assert.ok(rootIndex.routes.some((r) => r.method === "POST" && r.path === "/v1/images/generations"));
        assert.ok(rootIndex.routes.some((r) => r.method === "POST" && r.path === "/api/tasks"));

        const apiIdx = (await (await fetch(`${base}/api`)).json()) as {
          service: string;
          capabilities: { openai: { chat: { id: string; roles: string[]; description?: string; tags: string[] }[] } };
        };
        assert.equal(apiIdx.service, "model-service");
        // Discovery metadata: recipe values with enable overrides, plus roles targeting each entry.
        assert.deepEqual(
          apiIdx.capabilities.openai.chat.map((m) => [m.id, m.roles, m.description, m.tags]),
          [
            ["qwen-chat", ["judge"], "General chat", ["general"]],
            ["medgemma-chat", [], "Medical specialist", ["medical", "consult"]],
          ],
        );

        const oas = (await (await fetch(`${base}/openapi.json`)).json()) as {
          openapi: string;
          paths: Record<string, unknown>;
        };
        assert.equal(oas.openapi, "3.1.0");
        assert.ok(oas.paths["/v1/images/generations"]);
        assert.ok(oas.paths["/api/tasks"]);
        const chatModelSchema = (oas.paths["/v1/chat/completions"] as { post: { requestBody: { content: Record<string, { schema: { properties: { model: { pattern: string } } } }> } } }).post
          .requestBody.content["application/json"]!.schema.properties.model;
        assert.match("qwen-chat:batch", new RegExp(chatModelSchema.pattern));
        assert.doesNotMatch("qwen-chat:urgent", new RegExp(chatModelSchema.pattern));

        const reg = (await (await fetch(`${base}/api/registry`)).json()) as {
          schemaVersion: number;
          recipes: { id: string }[];
          profiles: { id: string }[];
          routerModels: { id: string; runtime: string; devices: string[]; residency: string; chat: boolean; unavailable: string | null }[];
        };
        assert.equal(reg.schemaVersion, 2);
        assert.equal(reg.recipes[0]!.id, "demo-sd");
        // Router-hosted models are listed next to standalone profiles with their runtime's devices.
        assert.deepEqual(reg.profiles.map((p) => p.id), ["qwen", "medgemma"]);
        assert.deepEqual(reg.routerModels, [
          { id: "lfm3", runtime: "audio-cpu", devices: ["cpu"], residency: "pinned", chat: false, embeddings: false, context: 4096, loras: [], unavailable: null },
        ]);
        assert.equal(registryView(cfg, new Map([["lfm3", "missing weights"]])).routerModels[0]!.unavailable, "missing weights");
        assert.equal(registryView(cfg, new Map([["runtime:audio-cpu", "no binary"]])).routerModels[0]!.unavailable, "no binary");

        const models = (await (await fetch(`${base}/v1/models`)).json()) as {
          data: { id: string; capabilities?: string[]; description?: string; tags?: string[]; loras?: unknown[] }[];
        };
        assert.deepEqual(models.data.map((m) => m.id).sort(), ["demo-sd", "lfm3", "medgemma-chat", "qwen-chat"]);
        assert.deepEqual(
          models.data.filter((m) => m.capabilities?.includes("chat")).map((m) => [m.id, m.description, m.tags]),
          [["qwen-chat", "General chat", ["general"]], ["medgemma-chat", "Medical specialist", ["medical", "consult"]]],
        );
        const imgModel = models.data.find((m) => m.id === "demo-sd");
        assert.deepEqual(imgModel?.capabilities, ["image_generation"]);
        assert.deepEqual(models.data.find((m) => m.id === "qwen-chat")?.capabilities, ["chat"]);
        // Adapters are discoverable per model with their default strength and engine range.
        assert.deepEqual(imgModel?.loras, [{ id: "style", strength: 0.8, range: [-2, 2], available: true }]);
        assert.deepEqual(models.data.find((m) => m.id === "medgemma-chat")?.loras, [{ id: "med", strength: 0.75, range: [0, 2], available: true }]);
        assert.deepEqual(models.data.find((m) => m.id === "qwen-chat")?.loras, []);
        assert.deepEqual(rootIndex.capabilities.openai.chat.find((c) => c.id === "medgemma-chat")?.loras?.map((l) => l.id), ["med"]);

        // 2. Chat with tools -> slot 0; side call without tools -> slot 1; streaming rewrites model id
        const rTool = (await (
          await fetch(`${base}/v1/chat/completions`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Client-Id": "studio", "X-Session-Id": "s1" },
            body: JSON.stringify({ model: "qwen-chat", messages: [{ role: "user", content: "hi" }], tools: [{ type: "function", function: { name: "t" } }] }),
          })
        ).json()) as { model: string; choices: [{ message: { content: string } }] };
        assert.equal(rTool.model, "qwen-chat");
        assert.equal(rTool.choices[0].message.content, "slot=0");

        const rSide = (await (
          await fetch(`${base}/v1/chat/completions`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Client-Id": "studio", "X-Session-Id": "s1" },
            body: JSON.stringify({ model: "qwen-chat", messages: [{ role: "user", content: "judge" }] }),
          })
        ).json()) as { choices: [{ message: { content: string } }] };
        assert.equal(rSide.choices[0].message.content, "slot=1");

        // 2b. Consult a second llama model on the same GPU and come back: one owner on gpu0 at a time,
        // and an `:interactive` consult leaves the idle return target on the primary chat model,
        // while a `chat`-class consult moves it to the consulted model.
        const gpu0 = () => scheduler.status().devices.find((d) => d.device === "gpu0")!;
        const ask = async (model: string) => {
          const r = await fetch(`${base}/v1/chat/completions`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Client-Id": "studio", "X-Session-Id": "s1" },
            body: JSON.stringify({ model, messages: [{ role: "user", content: "q" }] }),
          });
          assert.equal(r.status, 200, await r.clone().text());
          return ((await r.json()) as { model: string }).model;
        };
        assert.equal(gpu0().current, "llama:qwen");
        assert.equal(await ask("medgemma-chat:interactive"), "medgemma-chat");
        assert.equal(gpu0().current, "llama:medgemma");
        assert.equal(gpu0().returnTarget, "llama:qwen");
        assert.equal(await ask("qwen-chat"), "qwen-chat");
        assert.equal(gpu0().current, "llama:qwen");
        assert.equal(await ask("medgemma-chat"), "medgemma-chat");
        assert.equal(gpu0().returnTarget, "llama:medgemma");
        assert.equal(await ask("qwen-chat"), "qwen-chat");
        assert.equal(gpu0().current, "llama:qwen");
        assert.equal(gpu0().returnTarget, "llama:qwen");

        // 2c. Adapters on chat: ids become llama-server positions over the adapters loaded at scale 0;
        // a model without adapters refuses the field, and the base model answers when it is omitted.
        const chatLora = async (model: string, lora: unknown) =>
          fetch(`${base}/v1/chat/completions`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Client-Id": "studio", "X-Session-Id": "s1" },
            body: JSON.stringify({ model, messages: [{ role: "user", content: "q" }], ...(lora === undefined ? {} : { lora }) }),
          });
        const withMed = (await (await chatLora("medgemma-chat", [{ id: "med", scale: 0.5 }])).json()) as { choices: [{ message: { content: string } }] };
        assert.equal(withMed.choices[0].message.content, `slot=undefined lora=[{"id":0,"scale":0.5}] loaded=${mMedLora}:0`);
        const defaultMed = (await (await chatLora("medgemma-chat", [{ id: "med" }])).json()) as { choices: [{ message: { content: string } }] };
        assert.equal(defaultMed.choices[0].message.content, `slot=undefined lora=[{"id":0,"scale":0.75}] loaded=${mMedLora}:0`);
        const noLora = (await (await chatLora("medgemma-chat", [])).json()) as { choices: [{ message: { content: string } }] };
        assert.equal(noLora.choices[0].message.content, "slot=undefined");
        const badLora = await chatLora("medgemma-chat", [{ id: "nope" }]);
        assert.equal(badLora.status, 400);
        assert.match(await badLora.text(), /unknown adapter .*nope.*; declared: med/);
        const noneDeclared = await chatLora("qwen-chat", [{ id: "med" }]);
        assert.equal(noneDeclared.status, 400);
        assert.match(await noneDeclared.text(), /declares no adapters/);
        assert.equal(await ask("qwen-chat"), "qwen-chat");

        // 3. Exclusivity: hermes gets 503 resource_busy while studio owns the service
        const conflict = await fetch(`${base}/v1/chat/completions`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "hermes" },
          body: JSON.stringify({ model: "qwen-chat", messages: [{ role: "user", content: "yo" }] }),
        });
        assert.equal(conflict.status, 503);
        const conflictBody = (await conflict.json()) as { error: { type: string; active_client: string } };
        assert.equal(conflictBody.error.type, "resource_busy");
        assert.equal(conflictBody.error.active_client, "studio");

        // 4. Audio STT & streaming TTS (under studio)
        const wav = makeWav(0.2);
        const sttRes = (await (
          await fetch(`${base}/v1/audio/transcriptions?model=lfm3`, {
            method: "POST",
            headers: { "Content-Type": "application/octet-stream", "X-Client-Id": "studio" },
            body: new Uint8Array(wav),
          })
        ).json()) as { text: string };
        assert.equal(sttRes.text, "hello from stt");

        const ttsRes = await fetch(`${base}/v1/audio/speech`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "studio" },
          body: JSON.stringify({ model: "lfm3", input: "hello", response_format: "pcm16", stream: true }),
        });
        assert.equal(ttsRes.status, 200);
        assert.equal(ttsRes.headers.get("x-sample-rate"), "24000");
        assert.equal((await ttsRes.arrayBuffer()).byteLength, 8);

        // 5. Durable SD task + idempotency + blob GET
        const sdBody = { kind: "sd", idempotencyKey: "k1", recipe: "demo-sd", prompt: "red fox", width: 512, height: 512, seed: 7 };
        const t1 = await fetch(`${base}/api/tasks`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "studio" },
          body: JSON.stringify(sdBody),
        });
        assert.equal(t1.status, 202);
        const t1Json = (await t1.json()) as { id: string };

        // Replay returns 200 with same task id
        const t1Replay = await fetch(`${base}/api/tasks`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "studio" },
          body: JSON.stringify(sdBody),
        });
        assert.equal(t1Replay.status, 200);

        const doneSd = (await (await fetch(`${base}/api/tasks/${t1Json.id}/wait?timeoutMs=5000`)).json()) as {
          state: string;
          result: { images: [{ blob: string; seed: number }] };
        };
        assert.equal(doneSd.state, "committed");
        const renderedSha = doneSd.result.images[0].blob;
        const pngText = await (await fetch(`${base}/api/blobs/${renderedSha}`)).text();
        assert.equal(pngText, "PNG:red fox:7");

        // 5b. OpenAI POST /v1/images/generations (b64_json, url, Idempotency-Key replay, validation errors)
        const imgGenRes = await fetch(`${base}/v1/images/generations`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "studio", "Idempotency-Key": "oai-img-1" },
          body: JSON.stringify({ model: "demo-sd", prompt: "blue owl", size: "512x512", seed: 11, quality: "standard" }),
        });
        assert.equal(imgGenRes.status, 200);
        const imgGen = (await imgGenRes.json()) as { created: number; data: [{ b64_json: string }] };
        assert.equal(typeof imgGen.created, "number");
        assert.equal(Buffer.from(imgGen.data[0].b64_json, "base64").toString("utf8"), "PNG:blue owl:11");

        // Idempotency-Key replay returns the stored image without re-rendering
        const imgReplayRes = await fetch(`${base}/v1/images/generations`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "studio", "Idempotency-Key": "oai-img-1" },
          body: JSON.stringify({ model: "demo-sd", prompt: "blue owl", size: "512x512", seed: 11, quality: "standard" }),
        });
        assert.equal(imgReplayRes.status, 200);
        const imgReplay = (await imgReplayRes.json()) as { data: [{ b64_json: string }] };
        assert.equal(imgReplay.data[0].b64_json, imgGen.data[0].b64_json);

        const imgUrlRes = await fetch(`${base}/v1/images/generations`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "studio" },
          body: JSON.stringify({ prompt: "green frog", size: "512x512", seed: 19, response_format: "url" }),
        });
        assert.equal(imgUrlRes.status, 200);
        const imgUrl = (await imgUrlRes.json()) as { data: [{ url: string }] };
        assert.match(imgUrl.data[0].url, /\/api\/blobs\/[0-9a-f]{64}$/);
        assert.equal(await (await fetch(imgUrl.data[0].url)).text(), "PNG:green frog:19");

        // 5c. Adapters on images: ids become sd-server `lora` paths relative to loras/ with the
        // declared or requested multiplier; the durable task body stores the resolved strength.
        const imgLoraRes = await fetch(`${base}/v1/images/generations`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "studio" },
          body: JSON.stringify({ model: "demo-sd", prompt: "lora owl", size: "512x512", seed: 23, lora: [{ id: "style", strength: -0.5 }] }),
        });
        assert.equal(imgLoraRes.status, 200, await imgLoraRes.clone().text());
        const imgLora = (await imgLoraRes.json()) as { data: [{ b64_json: string }] };
        assert.equal(Buffer.from(imgLora.data[0].b64_json, "base64").toString("utf8"), "PNG:lora owl:23:local/style.safetensors@-0.5");
        const taskLoraRes = await fetch(`${base}/api/tasks`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "studio" },
          body: JSON.stringify({ kind: "sd", idempotencyKey: "k-lora", recipe: "demo-sd", prompt: "lora fox", width: 512, height: 512, seed: 29, lora: [{ id: "style" }] }),
        });
        assert.equal(taskLoraRes.status, 202, await taskLoraRes.clone().text());
        const taskLora = (await taskLoraRes.json()) as { id: string };
        const doneLora = (await (await fetch(`${base}/api/tasks/${taskLora.id}/wait?timeoutMs=5000`)).json()) as {
          state: string;
          body: { lora?: unknown };
          result: { images: [{ blob: string }] };
        };
        assert.equal(doneLora.state, "committed");
        assert.equal(await (await fetch(`${base}/api/blobs/${doneLora.result.images[0].blob}`)).text(), "PNG:lora fox:29:local/style.safetensors@0.8");
        const badStrength = await fetch(`${base}/v1/images/generations`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "studio" },
          body: JSON.stringify({ model: "demo-sd", prompt: "x", lora: [{ id: "style", strength: 9 }] }),
        });
        assert.equal(badStrength.status, 400);
        assert.match(await badStrength.text(), /\[-2, 2\]/);

        const badImgModel = await fetch(`${base}/v1/images/generations`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "studio" },
          body: JSON.stringify({ model: "nope", prompt: "x" }),
        });
        assert.equal(badImgModel.status, 404);
        assert.match(await badImgModel.text(), /available: demo-sd/);

        const missingPrompt = await fetch(`${base}/v1/images/generations`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "studio" },
          body: JSON.stringify({ model: "demo-sd" }),
        });
        assert.equal(missingPrompt.status, 400);

        // 6. Upstream scheduled passthrough (/upstream/sd/*)
        const up = (await (await fetch(`${base}/upstream/sd/sdcpp/v1/capabilities`, { headers: { "X-Client-Id": "studio" } })).json()) as { hello: string };
        assert.equal(up.hello, "upstream");

        // 7. Durable CLI task consuming blob from step 5 directly via disk path
        const cliRes = await fetch(`${base}/api/tasks`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "studio" },
          body: JSON.stringify({ kind: "cli", idempotencyKey: "cli1", recipe: "upscale", inputs: { image: renderedSha, scale: 4 } }),
        });
        assert.equal(cliRes.status, 202);
        const cliTask = (await cliRes.json()) as { id: string };
        const doneCli = (await (await fetch(`${base}/api/tasks/${cliTask.id}/wait?timeoutMs=5000`)).json()) as {
          state: string;
          result: { outputs: { image: { sha: string } } };
        };
        assert.equal(doneCli.state, "committed");
        const upBytes = await (await fetch(`${base}/api/blobs/${doneCli.result.outputs.image.sha}`)).text();
        assert.equal(upBytes, "PNG:red fox:7+up4");

        // 8. Blob PUT round-trip + Studio releases exclusivity -> Hermes succeeds!
        const sample = Buffer.from("custom-input");
        const sha = sha256(sample);
        const put = await fetch(`${base}/api/blobs/${sha}`, {
          method: "PUT",
          headers: { "Content-Type": "application/octet-stream", "X-Client-Id": "studio" },
          body: new Uint8Array(sample),
        });
        assert.equal(put.status, 201);

        // A blob a client just found (HEAD) or re-uploaded (deduplicated PUT) is kept by retention GC,
        // because the client may reference it from a task it submits next.
        const old = new Date(Date.now() - 30 * 86_400_000);
        utimesSync(blobs.path(sha), old, old);
        assert.equal((await fetch(`${base}/api/blobs/${sha}`, { method: "HEAD", headers: { "X-Client-Id": "studio" } })).status, 200);
        tasks.gc();
        assert.equal(blobs.has(sha), true, "HEAD must refresh the blob for GC");
        utimesSync(blobs.path(sha), old, old);
        blobs.put(sample);
        tasks.gc();
        assert.equal(blobs.has(sha), true, "deduplicated PUT must refresh the blob for GC");
        utimesSync(blobs.path(sha), old, old);
        tasks.gc();
        assert.equal(blobs.has(sha), false, "an untouched, unreferenced old blob is collected");

        const rel = await fetch(`${base}/api/client/release`, { method: "POST", headers: { "X-Client-Id": "studio" } });
        assert.equal(((await rel.json()) as { released: boolean }).released, true);

        // Owner-local reload route hands the trigger to the reloader
        const reloaded = await fetch(`${base}/admin/reload`, { method: "POST", headers: { "X-Client-Id": "modelctl" } });
        assert.equal(reloaded.status, 200);
        assert.deepEqual(await reloaded.json(), { ok: true, trigger: "http:modelctl", restarted: [] });

        const hermesOk = await fetch(`${base}/v1/chat/completions`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "hermes" },
          body: JSON.stringify({ model: "qwen-chat", messages: [{ role: "user", content: "now my turn" }], stream: true }),
        });
        assert.equal(hermesOk.status, 200);
        const sseText = await hermesOk.text();
        assert.match(sseText, /"model":"qwen-chat"/);
        assert.match(sseText, /\[DONE\]/);

        // Dynamic /api/pins: create, list, renew, 403 ownership, 503 insufficient_vram protection,
        // SSE /hold crash-cleanup on abort, and DELETE ?unload=immediate.
        const pinCreate = await fetch(`${base}/api/pins`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "hermes" },
          body: JSON.stringify({ model: "qwen-chat", ttlMs: 30_000, onRelease: "immediate" }),
        });
        assert.equal(pinCreate.status, 201);
        const createdPin = (await pinCreate.json()) as { id: string; client: string; entryId: string; expiresAt: number };
        assert.equal(createdPin.client, "hermes");
        assert.equal(createdPin.entryId, "qwen");

        const pinsList = (await (await fetch(`${base}/api/pins`, { headers: { "X-Client-Id": "modelctl" } })).json()) as { pins: { id: string }[] };
        assert.equal(pinsList.pins.length, 1);
        assert.equal(pinsList.pins[0]!.id, createdPin.id);

        // Renew by owner succeeds; renew/delete by another client is 403.
        const renewed = await fetch(`${base}/api/pins/${createdPin.id}/renew`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "hermes" },
          body: JSON.stringify({ ttlMs: 60_000 }),
        });
        assert.equal(renewed.status, 200);
        const wrongOwner = await fetch(`${base}/api/pins/${createdPin.id}`, {
          method: "DELETE",
          headers: { "X-Client-Id": "intruder" },
        });
        assert.equal(wrongOwner.status, 403);

        // While qwen is pinned on gpu0, requesting medgemma on gpu0 fails fast with 503 insufficient_vram.
        const blocked = await fetch(`${base}/v1/chat/completions`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "hermes" },
          body: JSON.stringify({ model: "medgemma-chat", messages: [{ role: "user", content: "evict?" }] }),
        });
        assert.equal(blocked.status, 503);
        const blockedBody = (await blocked.json()) as { error: { type?: string; message: string } };
        assert.equal(blockedBody.error.type, "insufficient_vram");

        // Attach SSE /hold stream, verify initial `event: pinned`, then abort (simulating client crash) -> instant release!
        const ac = new AbortController();
        const holdRes = await fetch(`${base}/api/pins/${createdPin.id}/hold`, {
          headers: { "X-Client-Id": "hermes" },
          signal: ac.signal,
        });
        assert.equal(holdRes.status, 200);
        const reader = holdRes.body!.getReader();
        const firstChunk = new TextDecoder().decode((await reader.read()).value);
        assert.match(firstChunk, /event: pinned/);
        ac.abort();
        reader.cancel().catch(() => {});
        await new Promise((r) => setTimeout(r, 80));
        const afterCrash = (await (await fetch(`${base}/api/pins`, { headers: { "X-Client-Id": "modelctl" } })).json()) as { pins: unknown[] };
        assert.equal(afterCrash.pins.length, 0, "aborting /hold SSE immediately releases the pin");

        // Explicit DELETE /api/pins/:id?unload=immediate
        const pin2 = (await (
          await fetch(`${base}/api/pins`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Client-Id": "hermes" },
            body: JSON.stringify({ model: "qwen-chat" }),
          })
        ).json()) as { id: string };
        const del2 = await fetch(`${base}/api/pins/${pin2.id}?unload=immediate`, {
          method: "DELETE",
          headers: { "X-Client-Id": "hermes" },
        });
        assert.equal(del2.status, 200);
        assert.equal(((await del2.json()) as { released: boolean }).released, true);

        // 9. Hardening checks: streaming blob errors & GC, gzip upstream header stripping,
        // canonical JSON idempotency, SD partial-seed resume, and non-retryable 4xx SdError.
        const badBlob = await fetch(`${base}/api/blobs/${"a".repeat(64)}`, {
          method: "PUT",
          headers: { "Content-Type": "application/octet-stream", "X-Client-Id": "hermes" },
          body: Buffer.from("wrong-hash-bytes"),
        });
        assert.equal(badBlob.status, 400);
        // Blob GC safely skips non-hex dirs like .tmp created by putStream.
        tasks.gc();

        // Upstream proxy strips content-encoding/content-length after undici decompresses gzip.
        const gzRes = await fetch(`${base}/upstream/sd/gzip-test`, { headers: { "X-Client-Id": "hermes" } });
        assert.equal(gzRes.status, 200);
        assert.equal(gzRes.headers.get("content-encoding"), null);
        assert.equal(await gzRes.text(), "compressed-payload");

        // Canonical JSON idempotency: reordered keys hit the existing task (200) instead of 409.
        const subA = await fetch(`${base}/api/tasks`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "hermes" },
          body: JSON.stringify({ kind: "sd", idempotencyKey: "canon-1", recipe: "demo-sd", prompt: "canon", width: 512, height: 512, seed: 42 }),
        });
        assert.equal(subA.status, 202);
        const taskA = (await subA.json()) as { id: string };
        const subB = await fetch(`${base}/api/tasks`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "hermes" },
          body: JSON.stringify({ seed: 42, height: 512, width: 512, prompt: "canon", recipe: "demo-sd", idempotencyKey: "canon-1", kind: "sd" }),
        });
        assert.equal(subB.status, 200);
        assert.equal(((await subB.json()) as { id: string }).id, taskA.id);
        const waitA = (await (await fetch(`${base}/api/tasks/${taskA.id}/wait?timeoutMs=5000`, { headers: { "X-Client-Id": "hermes" } })).json()) as { state: string };
        assert.equal(waitA.state, "committed");

        // Partial-seed checkpointing: seed 11 fails once; retry resumes at seed 11 without re-rendering seed 10.
        const flakySub = await fetch(`${base}/api/tasks`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "hermes" },
          body: JSON.stringify({ kind: "sd", idempotencyKey: "flaky-1", recipe: "demo-sd", prompt: "flaky-second", width: 512, height: 512, n: 2, seed: 10 }),
        });
        assert.equal(flakySub.status, 202);
        const flakyId = ((await flakySub.json()) as { id: string }).id;
        const flakyDone = (await (await fetch(`${base}/api/tasks/${flakyId}/wait?timeoutMs=5000`, { headers: { "X-Client-Id": "hermes" } })).json()) as {
          state: string;
          result: { images: { seed: number; blob: string }[] };
        };
        assert.equal(flakyDone.state, "committed");
        assert.deepEqual(flakyDone.result.images.map((i) => i.seed), [10, 11]);

        // Deterministic 4xx SdError fails immediately without burning retries.
        const badSdSub = await fetch(`${base}/api/tasks`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "hermes" },
          body: JSON.stringify({ kind: "sd", idempotencyKey: "bad-400", recipe: "demo-sd", prompt: "fail-400", width: 512, height: 512, seed: 1 }),
        });
        const badSdId = ((await badSdSub.json()) as { id: string }).id;
        const badSdDone = (await (await fetch(`${base}/api/tasks/${badSdId}/wait?timeoutMs=5000`, { headers: { "X-Client-Id": "hermes" } })).json()) as { state: string };
        assert.equal(badSdDone.state, "failed");

        const counts = (await (await fetch(`${base}/upstream/sd/counts`, { headers: { "X-Client-Id": "hermes" } })).json()) as Record<string, number>;
        assert.equal(counts["flaky-second:10"], 1, "completed seed 10 must not be re-rendered on retry");
        assert.equal(counts["flaky-second:11"], 2, "failed seed 11 retries once and succeeds");
        assert.equal(counts["fail-400:1"], 1, "4xx SdError must not be retried");

        // Owner replay succeeds even while another client holds exclusivity.
        await fetch(`${base}/api/client/release`, { method: "POST", headers: { "X-Client-Id": "hermes" } });
        await fetch(`${base}/upstream/sd/counts`, { headers: { "X-Client-Id": "other-client" } });
        const replayUnderOther = await fetch(`${base}/api/tasks`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "hermes" },
          body: JSON.stringify({ kind: "sd", idempotencyKey: "canon-1", recipe: "demo-sd", prompt: "canon", width: 512, height: 512, seed: 42 }),
        });
        assert.equal(replayUnderOther.status, 200);
        assert.equal(((await replayUnderOther.json()) as { id: string }).id, taskA.id);

        // 10. Astra review regressions: truncated blob self-healing, legacy idempotency hash,
        // transactional allowRetryCancelled, and indexed SD checkpoint resume without duplicates.
        await fetch(`${base}/api/client/release`, { method: "POST", headers: { "X-Client-Id": "other-client" } });
        const healBytes = Buffer.from("complete-blob-content-123456");
        const healSha = sha256(healBytes);
        // Simulate a pre-existing truncated file at the canonical path; putStream must overwrite it.
        const healPath = blobs.path(healSha);
        mkdirSync(join(blobs.dir, healSha.slice(0, 2)), { recursive: true });
        writeFileSync(healPath, Buffer.from("short"));
        const healPut = await fetch(`${base}/api/blobs/${healSha}`, {
          method: "PUT",
          headers: { "Content-Type": "application/octet-stream", "X-Client-Id": "hermes" },
          body: healBytes,
        });
        assert.equal(healPut.status, 201);
        assert.deepEqual(blobs.read(healSha), healBytes, "putStream must heal truncated existing blob");

        // Legacy idempotency hash compatibility: pre-patch raw JSON hash replays as 200.
        const legacyBody = { seed: 77, kind: "sd", idempotencyKey: "legacy-1", recipe: "demo-sd", prompt: "legacy", width: 512, height: 512 };
        const legacyHash = sha256(Buffer.from(JSON.stringify(legacyBody)));
        store.insertTask({ id: "00000000-0000-4000-8000-000000000001", client: "hermes", idem: "legacy-1", bodyHash: legacyHash, body: legacyBody, createdAt: Date.now() });
        store.setTask("00000000-0000-4000-8000-000000000001", "committed", { recipe: "demo-sd", images: [] });
        const legacyReplay = await fetch(`${base}/api/tasks`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "hermes" },
          body: JSON.stringify(legacyBody),
        });
        assert.equal(legacyReplay.status, 200);
        assert.equal(((await legacyReplay.json()) as { id: string }).id, "00000000-0000-4000-8000-000000000001");

        // Transactional allowRetryCancelled: different prompt on cancelled key returns 409 and keeps cancelled row.
        const cancelledId = "00000000-0000-4000-8000-000000000002";
        const origImgBody = { kind: "sd", idempotencyKey: "openai-images:retry-key", recipe: "demo-sd", prompt: "original", width: 512, height: 512, n: 1, priority: "interactive", label: "openai image demo-sd" };
        store.insertTask({ id: cancelledId, client: "hermes", idem: "openai-images:retry-key", bodyHash: sha256(Buffer.from(JSON.stringify(origImgBody))), body: origImgBody, createdAt: Date.now() });
        store.setTask(cancelledId, "cancelled", null, "cancelled");
        const badRetry = await fetch(`${base}/v1/images/generations`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "hermes", "Idempotency-Key": "retry-key" },
          body: JSON.stringify({ model: "demo-sd", prompt: "different prompt", size: "512x512" }),
        });
        assert.equal(badRetry.status, 409);
        assert.equal(store.task(cancelledId)?.state, "cancelled", "rejected retry must not delete cancelled row");

        // Indexed SD checkpoint resume: missing seed-0 blob + valid seed-1 blob must commit [20, 21, 22] with no duplicates.
        const seed21Blob = blobs.put(Buffer.from("PNG:resume-gap:21"));
        const gapTaskId = "00000000-0000-4000-8000-000000000003";
        const gapBody = { kind: "sd", idempotencyKey: "gap-1", recipe: "demo-sd", prompt: "resume-gap", width: 512, height: 512, n: 3, seed: 20 };
        store.insertTask({ id: gapTaskId, client: "hermes", idem: "gap-1", bodyHash: "gap-hash", body: gapBody, createdAt: Date.now() });
        store.setTask(gapTaskId, "running", {
          recipe: "demo-sd",
          images: [
            { index: 0, seed: 20, blob: "b".repeat(64), renderMs: 5 },
            { index: 1, seed: 21, blob: seed21Blob, renderMs: 5 },
          ],
        });
        await tasks.resumeAll();
        const gapDone = (await (await fetch(`${base}/api/tasks/${gapTaskId}/wait?timeoutMs=5000`, { headers: { "X-Client-Id": "hermes" } })).json()) as {
          state: string;
          result: { images: { seed: number; blob: string }[] };
        };
        assert.equal(gapDone.state, "committed");
        assert.deepEqual(gapDone.result.images.map((i) => i.seed), [20, 21, 22]);
        assert.equal(gapDone.result.images[1]!.blob, seed21Blob, "preserved existing seed 21 blob without re-rendering");
      } finally {
        server.close();
        await tasks.shutdown();
        store.close();
      }
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("releases SD lease cleanly when online reload removes or invalidates a queued task's LoRA", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-sd-reload-lora-"));
    const sdSubmits: Array<{ prompt: string; lora?: Array<{ path: string; multiplier: number }> }> = [];
    const sdJobs = new Map<string, { id: string; status: string; result: { images: { b64_json: string }[] } }>();
    let nextJob = 1;
    const sdServer = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        if (req.method === "POST" && req.url === "/sdcpp/v1/img_gen") {
          const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as {
            prompt: string;
            lora?: Array<{ path: string; multiplier: number }>;
          };
          sdSubmits.push({ prompt: body.prompt, lora: body.lora });
          const id = `job-${nextJob++}`;
          sdJobs.set(id, {
            id,
            status: "completed",
            result: { images: [{ b64_json: Buffer.from(`PNG:${body.prompt}`).toString("base64") }] },
          });
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ id, status: "queued" }));
          return;
        }
        if (req.method === "GET" && req.url?.startsWith("/sdcpp/v1/jobs/")) {
          const id = req.url.slice("/sdcpp/v1/jobs/".length);
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify(sdJobs.get(id) ?? { id, status: "failed" }));
          return;
        }
        res.writeHead(404);
        res.end();
      });
    });

    try {
      await new Promise<void>((res) => sdServer.listen(0, "127.0.0.1", () => res()));
      const sdBaseUrl = `http://127.0.0.1:${(sdServer.address() as AddressInfo).port}`;

      const recipesDir = join(tmp, "recipes");
      const modelsDir = join(tmp, "models");
      mkdirSync(join(recipesDir, "t"), { recursive: true });
      mkdirSync(modelsDir, { recursive: true });
      const modelFile = join(modelsDir, "m.gguf");
      const diffFile = join(modelsDir, "d.gguf");
      const loraFile = join(modelsDir, "style.safetensors");
      writeFileSync(modelFile, "m");
      writeFileSync(diffFile, "d");
      writeFileSync(loraFile, "l");

      const writeRecipes = (opts: { includeStyle: boolean; desc?: string }) => {
        writeFileSync(
          join(recipesDir, "t/chat.json"),
          JSON.stringify({ adapter: "llama", name: "chat", context: 4096, files: { model: modelFile } }),
        );
        writeFileSync(
          join(recipesDir, "t/sd.json"),
          JSON.stringify({
            adapter: "sd-recipe",
            ...(opts.desc ? { description: opts.desc } : {}),
            sdRecipe: "qwen_image_t2i",
            files: { diffusion_model: diffFile },
            ...(opts.includeStyle ? { loras: { style: { file: loraFile, strength: 0.6 } } } : {}),
            sample: { sample_steps: 4 },
            limits: { maxPixels: 1024 * 1024, maxInputImages: 4 },
            modes: ["generate"],
          }),
        );
      };

      const loadCfg = () =>
        parseHostConfig(
          {
            schemaVersion: 2,
            dataRoot: join(tmp, "data"),
            modelsDir,
            recipeDirs: [recipesDir],
            binaries: { llama: "/bin/true", sd: "/bin/true" },
            devices: { gpu0: { kind: "gpu", uuid: "GPU-0", freeMs: 20, freedMs: 100 } },
            policy: {
              exclusivity: { mode: "shared", onConflict: "reject", idleReleaseMs: 60_000 },
              scheduler: { holdMs: 20, idleReturnMs: 50, pollBackoffMs: [5, 10] },
              timeouts: { drainTimeoutMs: 1000 },
            },
            runtimes: { "sd-main": { adapter: "sd", binary: "sd", devices: ["gpu0"], backend: "cuda0" } },
            enable: {
              chat: { recipe: "t/chat", devices: ["gpu0"], slots: { count: 1, persist: "none" } },
              "demo-sd": { recipe: "t/sd", runtime: "sd-main" },
            },
            endpoints: { openai: { chat: { chat: "chat" } } },
          },
          join(tmp, "host.json"),
          { rootDir: tmp },
        );

      writeRecipes({ includeStyle: true });
      const cfg = loadCfg();
      const unavailable = new Map<string, string>();
      const fakeEngines: EngineManager = {
        async start(key): Promise<Instance> {
          const kind = key.startsWith("runtime:") ? "sd" : "llama";
          return {
            key,
            kind,
            targetId: key.slice(key.indexOf(":") + 1),
            devices: ["gpu0"],
            baseUrl: kind === "sd" ? sdBaseUrl : "http://127.0.0.1:1",
            headers: {},
            proc: { name: key, pid: 2001, startTime: "1", cmd: [key], startedAt: Date.now() },
            exited: new Promise<string>(() => {}),
            dirtySlots: new Set(),
          };
        },
        async stop() {},
        async saveState() {
          return { tokens: 0, skipped: true };
        },
        async restoreState() {
          return 0;
        },
        async unloadModel() {},
        async warmPageCache() {},
        async runCli() {
          return { outputs: {}, durationMs: 1 };
        },
        async memory() {
          return { usedMiB: 0, totalMiB: 24_000, freeMiB: 24_000, ownPids: [], foreignPids: [] };
        },
      };

      const store = new Store(join(tmp, "data/state.sqlite"));
      const blobs = new Blobs(join(tmp, "data/blobs"));
      const sched = new Scheduler(cfg, fakeEngines, noopLog, unavailable);
      const tasks = new Tasks(cfg, store, blobs, fakeEngines, sched, noopLog, unavailable, 2);
      sched.start();

      let chatLease: Awaited<ReturnType<Scheduler["enqueue"]>["granted"]> | null = null;
      try {
        // 1. Hold conflicting chat lease, queue SD task with "style", then remove "style" via real Scheduler.applyConfig.
        chatLease = await sched.enqueue({ key: "llama:chat", cls: "chat", client: "c1" }).granted;
        const sub1 = await tasks.submit("c1", {
          kind: "sd",
          idempotencyKey: "reload-remove-style",
          recipe: "demo-sd",
          prompt: "remove-style",
          width: 512,
          height: 512,
          lora: [{ id: "style", strength: 0.8 }],
        });
        const id1 = sub1.task.id as string;
        assert.equal(sub1.task.state, "accepted");
        await new Promise((r) => setTimeout(r, 15));
        assert.equal(sched.status().devices[0]!.queue.interactive, 1, "SD task must be queued behind chat lease");

        writeRecipes({ includeStyle: false });
        const nextNoStyle = loadCfg();
        const reloadDone = sched.applyConfig(nextNoStyle, () => {
          tasks.applyConfig(nextNoStyle);
        });
        chatLease.release();
        chatLease = null;
        await reloadDone;

        const row1 = await tasks.wait(id1, 3000);
        assert.equal(row1?.state, "failed");
        assert.match(String(row1?.error ?? ""), /style/, "failure must name the removed adapter");
        assert.equal(sdSubmits.length, 0, "must not submit an upstream render for removed adapter");
        assert.equal(sched.status().devices[0]!.running.length, 0, "SD lease must not leak after reload failure");

        // Subsequent plain render must complete without stalling on a leaked lane.
        const plain1 = await tasks.submit("c1", {
          kind: "sd",
          idempotencyKey: "plain-after-remove",
          recipe: "demo-sd",
          prompt: "plain-1",
          width: 512,
          height: 512,
        });
        const plainRow1 = await tasks.wait(plain1.task.id as string, 3000);
        assert.equal(plainRow1?.state, "committed");
        assert.equal(sdSubmits.length, 1);

        // 2. Restore "style", queue a task with it, then mark "style" unavailable during reload.
        writeRecipes({ includeStyle: true });
        const nextWithStyle = loadCfg();
        await sched.applyConfig(nextWithStyle, () => {
          tasks.applyConfig(nextWithStyle);
        });

        chatLease = await sched.enqueue({ key: "llama:chat", cls: "chat", client: "c1" }).granted;
        const sub2 = await tasks.submit("c1", {
          kind: "sd",
          idempotencyKey: "reload-unavail-style",
          recipe: "demo-sd",
          prompt: "unavail-style",
          width: 512,
          height: 512,
          lora: [{ id: "style", strength: 0.75 }],
        });
        const id2 = sub2.task.id as string;
        assert.equal(sub2.task.state, "accepted");
        await new Promise((r) => setTimeout(r, 15));
        assert.equal(sched.status().devices[0]!.queue.interactive, 1, "SD task must be queued behind chat lease");

        const nextUnavail = loadCfg();
        const reloadDone2 = sched.applyConfig(nextUnavail, () => {
          tasks.applyConfig(nextUnavail);
          unavailable.set(loraKey("demo-sd", "style"), "missing sd link: style");
        });
        chatLease.release();
        chatLease = null;
        await reloadDone2;

        const row2 = await tasks.wait(id2, 3000);
        assert.equal(row2?.state, "failed");
        assert.match(String(row2?.error ?? ""), /style/);
        assert.equal(sdSubmits.length, 1, "must not submit an upstream render for unavailable adapter");
        assert.equal(sched.status().devices[0]!.running.length, 0, "SD lease must not leak after unavailable adapter");

        const plain2 = await tasks.submit("c1", {
          kind: "sd",
          idempotencyKey: "plain-after-unavail",
          recipe: "demo-sd",
          prompt: "plain-2",
          width: 512,
          height: 512,
        });
        assert.equal((await tasks.wait(plain2.task.id as string, 3000))?.state, "committed");
        assert.equal(sdSubmits.length, 2);

        // 3. Control: unrelated recipe edit (description change) preserves queued task's frozen LoRA strength.
        unavailable.clear();
        chatLease = await sched.enqueue({ key: "llama:chat", cls: "chat", client: "c1" }).granted;
        const sub3 = await tasks.submit("c1", {
          kind: "sd",
          idempotencyKey: "reload-control-style",
          recipe: "demo-sd",
          prompt: "control-style",
          width: 512,
          height: 512,
          lora: [{ id: "style", strength: 0.85 }],
        });
        writeRecipes({ includeStyle: true, desc: "updated description" });
        const nextControl = loadCfg();
        const reloadDone3 = sched.applyConfig(nextControl, () => {
          tasks.applyConfig(nextControl);
        });
        chatLease.release();
        chatLease = null;
        await reloadDone3;

        const row3 = await tasks.wait(sub3.task.id as string, 3000);
        assert.equal(row3?.state, "committed");
        assert.equal(sdSubmits.length, 3);
        assert.equal(sdSubmits[2]!.lora?.[0]?.multiplier, 0.85, "must preserve strength frozen at submit");
      } finally {
        chatLease?.release();
        await tasks.shutdown();
        await sched.shutdown();
        store.close();
      }
    } finally {
      sdServer.close();
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});

describe("Change A: dispatch matrix, backstops, and lease cleanup", () => {
  it("enforces proxyUpstream raw-target backstop before body read, availability, or lease", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-up-backstop-"));
    try {
      const recipesDir = join(tmp, "recipes");
      mkdirSync(join(recipesDir, "t"), { recursive: true });
      const m = join(tmp, "m.gguf");
      const d = join(tmp, "d.safetensors");
      writeFileSync(m, "m");
      writeFileSync(d, "d");
      writeFileSync(join(recipesDir, "t/child.json"), JSON.stringify({
        adapter: "llama-router-model", files: { model: m }, ctxSize: 4096, capabilities: { chat: true },
      }));
      writeFileSync(join(recipesDir, "t/http.json"), JSON.stringify({
        adapter: "http", binary: "fake-http", files: { model: m }, command: ["--port", "{port}"],
        health: { path: "/health", expectStatus: 200 }, protocols: ["upstream"],
      }));
      writeFileSync(join(recipesDir, "t/sd.json"), JSON.stringify({
        adapter: "sd-recipe", sdRecipe: "demo", files: { diffusion_model: d }, modes: ["generate"],
      }));

      const cfg = parseHostConfig({
        schemaVersion: 2,
        dataRoot: join(tmp, "data"),
        modelsDir: join(tmp, "models"),
        recipeDirs: [recipesDir],
        binaries: { llama: "/bin/true", sd: "/bin/true", "fake-http": "/bin/true" },
        devices: { gpu0: { kind: "gpu", uuid: "GPU-0", freeMs: 0, freedMs: 100 }, cpu: { kind: "cpu", freeMs: 0, freedMs: 100 } },
        policy: { limits: { blobMaxBytes: 64 } },
        runtimes: {
          "sd-main": { adapter: "sd", binary: "sd", devices: ["gpu0"], backend: "cuda0" },
          "audio-cpu": { adapter: "llama-router", binary: "llama", devices: ["cpu"] },
        },
        enable: {
          "0": { recipe: "t/child", runtime: "audio-cpu", residency: "pinned" },
          "http-fallback": { recipe: "t/http", devices: ["cpu"] },
          "demo-sd": { recipe: "t/sd", runtime: "sd-main" },
        },
        endpoints: { upstream: { sd: "sd-main" } },
      }, join(tmp, "host.json"), { rootDir: tmp });

      // Bypass loader validation with synthetic raw mappings to disallowed targets,
      // including a same-named enabled HTTP entry to verify runtime match never falls through.
      cfg.enabled["audio-cpu"] = cfg.enabled["http-fallback"]!;
      cfg.endpoints.upstream.router = "audio-cpu";
      cfg.endpoints.upstream.child = "0";

      let upstreamCalls = 0;
      const stub = createServer((_req, res) => {
        upstreamCalls++;
        res.writeHead(200);
        res.end("ok");
      });
      await new Promise<void>((r) => stub.listen(0, "127.0.0.1", () => r()));
      const stubUrl = `http://127.0.0.1:${(stub.address() as AddressInfo).port}`;

      const fakeEngines: EngineManager = {
        async start(key): Promise<Instance> {
          return {
            key, kind: "sd", targetId: key.slice(key.indexOf(":") + 1), devices: ["gpu0"],
            baseUrl: stubUrl, headers: {},
            proc: { name: key, pid: 1, startTime: "1", cmd: [key], startedAt: Date.now() },
            exited: new Promise(() => {}),
          };
        },
        async stop() {},
        async saveState() { return { tokens: 0, skipped: true }; },
        async restoreState() { return 0; },
        async unloadModel() {},
        warmPageCache() {},
        async runCli() { return { outputs: {}, durationMs: 1 }; },
        async memory() { return { usedMiB: 0, totalMiB: 24_000, freeMiB: 24_000, ownPids: [], foreignPids: [] }; },
      };

      const store = new Store(join(tmp, "data/state.sqlite"));
      const blobs = new Blobs(join(tmp, "data/blobs"));
      const unavailable = new Map<string, string>();
      const sched = new Scheduler(cfg, fakeEngines, noopLog, unavailable);
      let enqueueCalls = 0;
      const origEnqueue = sched.enqueue.bind(sched);
      sched.enqueue = ((spec: Parameters<Scheduler["enqueue"]>[0]) => {
        enqueueCalls++;
        return origEnqueue(spec);
      }) as Scheduler["enqueue"];
      sched.start();
      const tasks = new Tasks(cfg, store, blobs, fakeEngines, sched, noopLog, unavailable);
      const server = createHttpServer({
        cfg, scheduler: sched,
        gateway: new Gateway(cfg, sched, noopLog, unavailable),
        audio: new Audio(cfg, sched, noopLog, unavailable),
        images: new Images(cfg, tasks, blobs, unavailable, noopLog),
        tasks, blobs, unavailable, log: noopLog, shutdown: () => {}, status: () => ({}),
      });
      await new Promise<void>((r) => server.listen(0, "127.0.0.1", () => r()));
      const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;

      try {
        // Disallowed llama-router runtime must return 404 even with a same-named http entry, child "0",
        // an oversized body (> blobMaxBytes: 64, which would be 413 if readBody ran), and an unavailable
        // runtime:audio-cpu key (404 before body read, availability check, or lease).
        unavailable.set("runtime:audio-cpu", "no binary");
        const rRouter = await fetch(`${base}/upstream/router/v1/models`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
          body: JSON.stringify({ payload: "x".repeat(256) }),
        });
        assert.equal(rRouter.status, 404);
        assert.match(await rRouter.text(), /not proxyable/);

        const rChild = await fetch(`${base}/upstream/child/health`, { headers: { "X-Client-Id": "c1" } });
        assert.equal(rChild.status, 404);
        assert.match(await rChild.text(), /not proxyable/);

        // Valid SD runtime marked unavailable still returns 503 with zero enqueues.
        unavailable.set("runtime:sd-main", "missing sd binary");
        const rSdUnavail = await fetch(`${base}/upstream/sd/sdcpp/v1/capabilities`, { headers: { "X-Client-Id": "c1" } });
        assert.equal(rSdUnavail.status, 503);
        assert.match(await rSdUnavail.text(), /missing sd binary/);

        assert.equal(enqueueCalls, 0, "rejected/unavailable upstream requests must never enqueue");
        assert.equal(upstreamCalls, 0, "rejected/unavailable upstream requests must never call upstream");

        // Positive raw SD control once available.
        unavailable.delete("runtime:sd-main");
        const rSdOk = await fetch(`${base}/upstream/sd/sdcpp/v1/capabilities`, { headers: { "X-Client-Id": "c1" } });
        assert.equal(rSdOk.status, 200);
        assert.equal(enqueueCalls, 1);
        assert.equal(upstreamCalls, 1);
      } finally {
        server.close();
        await tasks.shutdown();
        await sched.shutdown();
        store.close();
        stub.close();
      }
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("dispatches every supported operation cell and cleans up leases on failure and disconnect", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-matrix-"));
    try {
      const recipesDir = join(tmp, "recipes");
      mkdirSync(join(recipesDir, "t"), { recursive: true });
      const m = join(tmp, "m.gguf");
      const d = join(tmp, "d.safetensors");
      writeFileSync(m, "m");
      writeFileSync(d, "d");

      writeFileSync(join(recipesDir, "t/llama-chat.json"), JSON.stringify({
        adapter: "llama", name: "SoloChat", context: 4096, files: { model: m },
      }));
      writeFileSync(join(recipesDir, "t/llama-embed.json"), JSON.stringify({
        adapter: "llama", name: "SoloEmbed", context: 2048, embeddings: true, files: { model: m },
      }));
      writeFileSync(join(recipesDir, "t/router-child.json"), JSON.stringify({
        adapter: "llama-router-model", files: { model: m }, ctxSize: 4096,
        capabilities: {
          chat: true,
          embeddings: true,
          stt: { maxSeconds: 30 },
          tts: { voices: ["alice"], defaultVoice: "alice", maxChars: 200, sampleRate: 24000, streaming: true },
        },
      }));
      writeFileSync(join(recipesDir, "t/http-all.json"), JSON.stringify({
        adapter: "http", binary: "fake-http", files: { model: m }, command: ["--port", "{port}"],
        health: { path: "/health", expectStatus: 200 },
        protocols: ["upstream", "openai-chat", "openai-embeddings", "openai-stt", "openai-tts", "openai-images"],
      }));
      writeFileSync(join(recipesDir, "t/sd.json"), JSON.stringify({
        adapter: "sd-recipe", sdRecipe: "demo-sd", files: { diffusion_model: d },
        limits: { maxPixels: 1024 * 1024, maxInputImages: 4 }, modes: ["generate"],
      }));

      // Fake servers recording actual requests + supporting gated disconnects, failure injection, and SD job cancellation.
      const withTimeout = <T>(p: Promise<T>, ms: number, what: string): Promise<T> =>
        new Promise<T>((resolve, reject) => {
          const timer = setTimeout(() => reject(new Error(`timed out after ${ms}ms waiting for ${what}`)), ms);
          p.then(
            (v) => {
              clearTimeout(timer);
              resolve(v);
            },
            (e) => {
              clearTimeout(timer);
              reject(e);
            },
          );
        });

      const waitUntil = async (pred: () => boolean, ms: number, what: string) => {
        const deadline = Date.now() + ms;
        while (!pred()) {
          if (Date.now() >= deadline) throw new Error(`timed out after ${ms}ms waiting for ${what}`);
          await new Promise((r) => setTimeout(r, 10));
        }
      };

      const calls: Array<{ server: string; url: string; body?: any }> = [];
      let failNext: string | null = null;
      interface HttpGate {
        target: string;
        arrived: Promise<void>;
        closed: Promise<void>;
        release: () => void;
        _notifyArrived: () => void;
        _notifyClosed: () => void;
      }
      let gateNext: HttpGate | null = null;

      const maybeHold = async (server: string, reqUrl: string, res: import("node:http").ServerResponse): Promise<boolean> => {
        if (gateNext && gateNext.target === server) {
          const g = gateNext;
          gateNext = null;
          let unlocked!: () => void;
          const p = new Promise<void>((r) => (unlocked = r));
          g.release = unlocked;
          // Register upstream response-close observer BEFORE signalling arrival.
          res.on("close", () => {
            if (!res.writableEnded) g._notifyClosed();
          });
          g._notifyArrived();
          await p;
          if (res.destroyed || res.writableEnded) return true;
        }
        if (failNext === `${server}:${reqUrl}` || failNext === server) {
          failNext = null;
          res.writeHead(500, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ error: { message: `forced failure on ${server}` } }));
          return true;
        }
        return false;
      };

      const armGate = (target: string) => {
        let notifyArrived!: () => void;
        let notifyClosed!: () => void;
        const arrived = new Promise<void>((r) => (notifyArrived = r));
        const closed = new Promise<void>((r) => (notifyClosed = r));
        const g: HttpGate = {
          target,
          arrived,
          closed,
          release: () => {},
          _notifyArrived: notifyArrived,
          _notifyClosed: notifyClosed,
        };
        gateNext = g;
        return g;
      };

      const routerStates: Record<string, string> = { "child-pin": "loaded", "child-swap": "unloaded" };
      const makeFakeServer = (name: string) => createServer((req, res) => {
        if (name === "router" && req.url === "/models") {
          res.writeHead(200, { "Content-Type": "application/json" });
          return res.end(JSON.stringify({ data: Object.entries(routerStates).map(([id, value]) => ({ id, status: { value } })) }));
        }
        const chunks: Buffer[] = [];
        req.on("data", (c) => chunks.push(c));
        req.on("end", async () => {
          const raw = Buffer.concat(chunks);
          let body: any;
          try {
            if (raw.length && req.headers["content-type"]?.includes("application/json")) {
              body = JSON.parse(raw.toString("utf8"));
            }
          } catch { /* non-json */ }
          calls.push({ server: name, url: req.url ?? "", body });
          if (await maybeHold(name, req.url ?? "", res)) return;

          if (name === "router" && (req.url === "/models/load" || req.url === "/models/unload")) {
            routerStates[body.model] = req.url.endsWith("/load") ? "loaded" : "unloaded";
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end("{}");
          }

          if (req.url === "/v1/chat/completions") {
            if (body?.stream) {
              res.writeHead(200, { "Content-Type": "text/event-stream" });
              res.write(`data: ${JSON.stringify({ id: "c1", choices: [{ index: 0, delta: { content: `from:${name}:${body.model ?? ""}` }, finish_reason: "stop" }] })}\n\n`);
              return res.end("data: [DONE]\n\n");
            }
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify({ id: "c1", choices: [{ index: 0, message: { role: "assistant", content: `from:${name}:${body?.model ?? ""}` }, finish_reason: "stop" }] }));
          }
          if (req.url === "/v1/embeddings") {
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify({ object: "list", data: [{ index: 0, embedding: [1, 2], server: name, model: body?.model ?? null }] }));
          }
          if (req.url === "/v1/audio/transcriptions") {
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify({ text: `stt:${name}` }));
          }
          if (req.url === "/tts" || req.url === "/v1/audio/speech") {
            res.writeHead(200, { "Content-Type": "audio/wav" });
            return res.end(Buffer.from(`tts:${name}`));
          }
          if (req.url?.startsWith("/raw")) {
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify({ server: name, url: req.url }));
          }
          res.writeHead(404);
          res.end();
        });
      });

      const soloChatSrv = makeFakeServer("llama-chat");
      const soloEmbedSrv = makeFakeServer("llama-embed");
      const routerSrv = makeFakeServer("router");
      const httpSrv = makeFakeServer("http");
      const sdJobs = new Map<string, any>();
      interface SdHoldSpec {
        onPoll?: (jobId: string) => void;
        onCancel?: (jobId: string) => void;
        releaseTerminal?: Promise<"cancelled" | "completed">;
      }
      let nextSdHold: SdHoldSpec | null = null;
      const sdHoldByJob = new Map<string, SdHoldSpec>();
      let sdSeq = 0;
      const sdSrv = createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c) => chunks.push(c));
        req.on("end", async () => {
          calls.push({ server: "sd", url: req.url ?? "" });
          if (req.method === "POST" && req.url === "/sdcpp/v1/img_gen") {
            const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
            const id = `sd-${++sdSeq}`;
            if (nextSdHold) {
              const hold = nextSdHold;
              nextSdHold = null;
              sdHoldByJob.set(id, hold);
              sdJobs.set(id, { id, status: "generating", result: null, error: null });
              void hold.releaseTerminal?.then((terminalStatus) => {
                sdJobs.set(
                  id,
                  terminalStatus === "cancelled"
                    ? { id, status: "cancelled", result: null, error: null }
                    : { id, status: "completed", result: { images: [{ index: 0, b64_json: Buffer.from(`PNG:${body.prompt}`).toString("base64") }] }, error: null },
                );
              });
            } else {
              sdJobs.set(id, { id, status: "completed", result: { images: [{ index: 0, b64_json: Buffer.from(`PNG:${body.prompt}`).toString("base64") }] } });
            }
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify({ id }));
          }
          const cancelMatch = /^\/sdcpp\/v1\/jobs\/([^/]+)\/cancel$/.exec(req.url ?? "");
          if (req.method === "POST" && cancelMatch) {
            const id = decodeURIComponent(cancelMatch[1]!);
            sdHoldByJob.get(id)?.onCancel?.(id);
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end("{}");
          }
          const jobMatch = /^\/sdcpp\/v1\/jobs\/([^/]+)$/.exec(req.url ?? "");
          if (req.method === "GET" && jobMatch) {
            const id = decodeURIComponent(jobMatch[1]!);
            sdHoldByJob.get(id)?.onPoll?.(id);
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify(sdJobs.get(id)));
          }
          if (req.url?.startsWith("/raw")) {
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify({ server: "sd", url: req.url }));
          }
          res.writeHead(404);
          res.end();
        });
      });

      await Promise.all([
        new Promise<void>((r) => soloChatSrv.listen(0, "127.0.0.1", () => r())),
        new Promise<void>((r) => soloEmbedSrv.listen(0, "127.0.0.1", () => r())),
        new Promise<void>((r) => routerSrv.listen(0, "127.0.0.1", () => r())),
        new Promise<void>((r) => httpSrv.listen(0, "127.0.0.1", () => r())),
        new Promise<void>((r) => sdSrv.listen(0, "127.0.0.1", () => r())),
      ]);
      const urls: Record<string, string> = {
        "llama:solo-chat": `http://127.0.0.1:${(soloChatSrv.address() as AddressInfo).port}`,
        "llama:solo-embed": `http://127.0.0.1:${(soloEmbedSrv.address() as AddressInfo).port}`,
        "llama:role-only": `http://127.0.0.1:${(soloChatSrv.address() as AddressInfo).port}`,
        "runtime:aux": `http://127.0.0.1:${(routerSrv.address() as AddressInfo).port}`,
        "http:http-multi": `http://127.0.0.1:${(httpSrv.address() as AddressInfo).port}`,
        "runtime:sd-main": `http://127.0.0.1:${(sdSrv.address() as AddressInfo).port}`,
      };

      const cfg = parseHostConfig({
        schemaVersion: 2,
        dataRoot: join(tmp, "data"),
        modelsDir: join(tmp, "models"),
        recipeDirs: [recipesDir],
        binaries: { llama: "/bin/true", sd: "/bin/true", "fake-http": "/bin/true" },
        devices: { gpu0: { kind: "gpu", uuid: "GPU-0", freeMs: 0, freedMs: 100 }, cpu: { kind: "cpu", freeMs: 0, freedMs: 100 } },
        policy: {
          exclusivity: { mode: "shared", onConflict: "reject", idleReleaseMs: 60_000 },
          scheduler: { holdMs: 20, chatLingerMs: 20, idleReturnMs: 5000, pollBackoffMs: [5, 10] },
        },
        runtimes: {
          "sd-main": { adapter: "sd", binary: "sd", devices: ["gpu0"], backend: "cuda0" },
          aux: { adapter: "llama-router", binary: "llama", devices: ["cpu"] },
        },
        enable: {
          "solo-chat": { recipe: "t/llama-chat", devices: ["gpu0"], slots: { count: 1 } },
          "solo-embed": { recipe: "t/llama-embed", devices: ["gpu0"], slots: { count: 1 } },
          "role-only": { recipe: "t/llama-chat", devices: ["gpu0"], slots: { count: 1 } },
          "child-pin": { recipe: "t/router-child", runtime: "aux", residency: "pinned" },
          "child-swap": { recipe: "t/router-child", runtime: "aux", residency: "swap" },
          "http-multi": { recipe: "t/http-all", devices: ["gpu0"] },
          "demo-sd": { recipe: "t/sd", runtime: "sd-main" },
        },
        endpoints: {
          openai: {
            chat: { "solo-c": "solo-chat", "r-pin-c": "child-pin", "r-swap-c": "child-swap", "http-c": "http-multi" },
            embeddings: { "solo-e": "solo-embed", "r-pin-e": "child-pin", "http-e": "http-multi" },
            images: { "sd-i": "demo-sd" },
            stt: { "r-stt": "child-pin", "http-stt": "http-multi" },
            tts: { "r-tts": "child-pin", "http-tts": "http-multi" },
          },
          upstream: { sd: "sd-main", rawllama: "solo-chat", rawhttp: "http-multi" },
          roles: { enhance: "role-only" },
        },
      }, join(tmp, "host.json"), { rootDir: tmp });

      // Role target without chat alias preserves configDiagnostics warning.
      assert.ok(configDiagnostics(cfg).some((w) => w.includes('role "enhance" -> "role-only" has no endpoints.openai.chat binding')));

      const fakeEngines: EngineManager = {
        async start(key): Promise<Instance> {
          const kind = key === "runtime:sd-main" ? "sd" : key === "runtime:aux" ? "llama-router" : key.startsWith("http:") ? "http" : "llama";
          const targetId = key.slice(key.indexOf(":") + 1);
          const devices = kind === "llama-router" ? ["cpu"] : ["gpu0"];
          return {
            key, kind, targetId, devices, baseUrl: urls[key]!, headers: {},
            proc: { name: key, pid: 1, startTime: "1", cmd: [key], startedAt: Date.now() },
            exited: new Promise(() => {}),
            dirtySlots: new Set(),
          };
        },
        async stop() {},
        async saveState() { return { tokens: 0, skipped: true }; },
        async restoreState() { return 0; },
        async unloadModel() {},
        warmPageCache() {},
        async runCli() { return { outputs: {}, durationMs: 1 }; },
        async memory() { return { usedMiB: 0, totalMiB: 24_000, freeMiB: 24_000, ownPids: [], foreignPids: [] }; },
      };

      const store = new Store(join(tmp, "data/state.sqlite"));
      const blobs = new Blobs(join(tmp, "data/blobs"));
      const unavailable = new Map<string, string>();
      const sched = new Scheduler(cfg, fakeEngines, noopLog, unavailable);
      const enqueued: Array<{ key: string; lane?: string; groupKey?: string; modelId?: string }> = [];
      const origEnqueue = sched.enqueue.bind(sched);
      sched.enqueue = ((spec: Parameters<Scheduler["enqueue"]>[0]) => {
        enqueued.push({ key: spec.key, lane: spec.lane, groupKey: spec.groupKey, modelId: spec.modelId });
        return origEnqueue(spec);
      }) as Scheduler["enqueue"];
      sched.start();
      const tasks = new Tasks(cfg, store, blobs, fakeEngines, sched, noopLog, unavailable);
      const server = createHttpServer({
        cfg, scheduler: sched,
        gateway: new Gateway(cfg, sched, noopLog, unavailable),
        audio: new Audio(cfg, sched, noopLog, unavailable),
        images: new Images(cfg, tasks, blobs, unavailable, noopLog),
        tasks, blobs, unavailable, log: noopLog, shutdown: () => {}, status: () => ({}),
      });
      await new Promise<void>((r) => server.listen(0, "127.0.0.1", () => r()));
      const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;

      const totalRunningLeases = () => sched.status().devices.reduce((n, d) => n + d.running.length, 0);
      const assertNoRunningLeases = () => {
        for (const d of sched.status().devices) {
          assert.equal(d.running.length, 0, `leaked running lease on ${d.device}: ${JSON.stringify(d.running)}`);
        }
      };

      const assertHttpDisconnect = async (opts: {
        label: string;
        target: string;
        expectedKey: string;
        path: string;
        method?: string;
        headers?: Record<string, string>;
        body?: BodyInit;
        verifyRecovery: () => Promise<void>;
      }) => {
        const g = armGate(opts.target);
        const ac = new AbortController();
        const reqPromise = fetch(`${base}${opts.path}`, {
          method: opts.method ?? "POST",
          headers: { "X-Client-Id": "c1", ...(opts.headers ?? {}) },
          ...(opts.body !== undefined ? { body: opts.body } : {}),
          signal: ac.signal,
        });
        // Prevent unhandled rejection if an assertion fails before awaiting reqPromise.
        reqPromise.catch(() => {});
        try {
          await withTimeout(g.arrived, 1500, `${opts.label} upstream arrival`);
          const active = sched.status().devices.flatMap((d) => d.running);
          assert.ok(
            active.some((r) => r.key === opts.expectedKey),
            `${opts.label}: expected active lease for ${opts.expectedKey}, got ${JSON.stringify(active)}`,
          );

          ac.abort();
          await withTimeout(
            assert.rejects(reqPromise, (e: unknown) => e instanceof Error && e.name === "AbortError"),
            1500,
            `${opts.label} client abort`,
          );

          // Observe both upstream socket close and lease release BEFORE unlocking the gated upstream response.
          await Promise.all([
            withTimeout(g.closed, 1500, `${opts.label} upstream response close on disconnect`),
            waitUntil(() => totalRunningLeases() === 0, 1500, `${opts.label} lease release while gated`),
          ]);
        } finally {
          g.release();
        }
        assertNoRunningLeases();
        await opts.verifyRecovery();
      };

      try {
        // 1. All positive chat cells: standalone llama, router pinned child, router swap child, http.
        const postChat = (model: string) =>
          fetch(`${base}/v1/chat/completions`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
            body: JSON.stringify({ model, messages: [{ role: "user", content: "hi" }] }),
          });
        assert.match(((await (await postChat("solo-c")).json()) as any).choices[0].message.content, /^from:llama-chat:/);
        assert.match(((await (await postChat("r-pin-c")).json()) as any).choices[0].message.content, /^from:router:child-pin$/);
        assert.equal(enqueued.at(-1)!.lane, "child-pin");
        assert.match(((await (await postChat("r-swap-c")).json()) as any).choices[0].message.content, /^from:router:child-swap$/);
        assert.deepEqual({ lane: enqueued.at(-1)!.lane, groupKey: enqueued.at(-1)!.groupKey }, { lane: "swap", groupKey: "child-swap" });
        assert.match(((await (await postChat("http-c")).json()) as any).choices[0].message.content, /^from:http:http-c$/);

        // 2. All positive embeddings cells: standalone llama, router child, http.
        const postEmbed = (model: string) =>
          fetch(`${base}/v1/embeddings`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
            body: JSON.stringify({ model, input: "hello" }),
          });
        assert.equal(((await (await postEmbed("solo-e")).json()) as any).data[0].server, "llama-embed");
        const rPinEmbed = (await (await postEmbed("r-pin-e")).json()) as any;
        assert.equal(rPinEmbed.data[0].server, "router");
        assert.equal(rPinEmbed.data[0].model, "child-pin");
        assert.equal(enqueued.at(-1)!.lane, "child-pin");
        assert.equal(((await (await postEmbed("http-e")).json()) as any).data[0].server, "http");

        // 3. Images cell: sd-recipe via POST /v1/images/generations (with groupKey).
        const imgRes = (await (
          await fetch(`${base}/v1/images/generations`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
            body: JSON.stringify({ model: "sd-i", prompt: "fox", size: "512x512" }),
          })
        ).json()) as { data: [{ b64_json: string }] };
        assert.equal(Buffer.from(imgRes.data[0].b64_json, "base64").toString("utf8"), "PNG:fox");
        assert.equal(enqueued.at(-1)!.groupKey, "demo-sd");

        // 4. STT and TTS positive cells: router child AND http.
        const wav = makeWav(0.2);
        const postStt = (model: string) =>
          fetch(`${base}/v1/audio/transcriptions?model=${model}`, {
            method: "POST",
            headers: { "Content-Type": "application/octet-stream", "X-Client-Id": "c1" },
            body: new Uint8Array(wav),
          });
        assert.equal(((await (await postStt("r-stt")).json()) as any).text, "stt:router");
        assert.equal(((await (await postStt("http-stt")).json()) as any).text, "stt:http");

        const postTts = (model: string) =>
          fetch(`${base}/v1/audio/speech`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
            body: JSON.stringify({ model, input: "hi" }),
          });
        assert.equal(await (await postTts("r-tts")).text(), "tts:router");
        assert.equal(await (await postTts("http-tts")).text(), "tts:http");

        // 5. Upstream positive cells: sd runtime, standalone llama, multi-protocol http (with openai-images declared).
        assert.equal(((await (await fetch(`${base}/upstream/sd/raw`, { headers: { "X-Client-Id": "c1" } })).json()) as any).server, "sd");
        assert.equal(((await (await fetch(`${base}/upstream/rawllama/raw`, { headers: { "X-Client-Id": "c1" } })).json()) as any).server, "llama-chat");
        assert.equal(((await (await fetch(`${base}/upstream/rawhttp/raw`, { headers: { "X-Client-Id": "c1" } })).json()) as any).server, "http");

        // 6. Roles discovery without published alias + recorded call assertions.
        const reg = (await (await fetch(`${base}/api/registry`)).json()) as { endpoints: { roles: Record<string, string> } };
        assert.equal(reg.endpoints.roles.enhance, "role-only");
        assert.ok(calls.some((c) => c.server === "router" && c.url === "/v1/chat/completions" && c.body?.model === "child-pin"));
        assert.ok(calls.some((c) => c.server === "router" && c.url === "/v1/chat/completions" && c.body?.model === "child-swap"));
        assert.ok(calls.some((c) => c.server === "router" && c.url === "/v1/embeddings" && c.body?.model === "child-pin"));
        assert.ok(calls.some((c) => c.server === "router" && c.url === "/v1/audio/transcriptions"));
        assert.ok(calls.some((c) => c.server === "router" && c.url === "/tts"));
        assert.ok(calls.some((c) => c.server === "http" && c.url === "/v1/audio/speech"));
        assert.ok(calls.some((c) => c.server === "sd" && c.url === "/sdcpp/v1/img_gen"));
        assertNoRunningLeases();

        // 7. Wrong-protocol negatives at HTTP dispatch (chat model rejected on embeddings, embed model rejected on chat).
        assert.equal((await postChat("solo-e")).status, 404);
        assert.equal((await postEmbed("solo-c")).status, 404);
        assertNoRunningLeases();

        // 8. Failure and disconnect cleanup for every distinct lease path + subsequent re-acquisition.
        // 8a. Chat upstream error + gated client disconnect:
        failNext = "http";
        assert.equal((await postChat("http-c")).status, 500);
        assertNoRunningLeases();
        await assertHttpDisconnect({
          label: "chat",
          target: "http",
          expectedKey: "http:http-multi",
          path: "/v1/chat/completions",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: "http-c", messages: [{ role: "user", content: "abort" }] }),
          verifyRecovery: async () => assert.equal((await postChat("http-c")).status, 200),
        });

        // 8b. Embeddings upstream 500 + gated client disconnect:
        failNext = "http";
        assert.equal((await postEmbed("http-e")).status, 500);
        assertNoRunningLeases();
        await assertHttpDisconnect({
          label: "embeddings",
          target: "http",
          expectedKey: "http:http-multi",
          path: "/v1/embeddings",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: "http-e", input: "abort" }),
          verifyRecovery: async () => assert.equal((await postEmbed("http-e")).status, 200),
        });

        // 8c. STT failure + gated client disconnect:
        failNext = "http";
        assert.equal((await postStt("http-stt")).status, 502);
        assertNoRunningLeases();
        await assertHttpDisconnect({
          label: "stt",
          target: "http",
          expectedKey: "http:http-multi",
          path: "/v1/audio/transcriptions?model=http-stt",
          headers: { "Content-Type": "application/octet-stream" },
          body: new Uint8Array(wav),
          verifyRecovery: async () => assert.equal((await postStt("http-stt")).status, 200),
        });

        // 8d. TTS failure + gated client disconnect:
        failNext = "http";
        assert.equal((await postTts("http-tts")).status, 502);
        assertNoRunningLeases();
        await assertHttpDisconnect({
          label: "tts",
          target: "http",
          expectedKey: "http:http-multi",
          path: "/v1/audio/speech",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: "http-tts", input: "abort" }),
          verifyRecovery: async () => assert.equal((await postTts("http-tts")).status, 200),
        });

        // 8e. Durable SD image disconnect cancellation:
        // Wait for job registration (first GET /jobs/<id>), abort client, require POST /jobs/<id>/cancel
        // while keeping status nonterminal and verifying the SD lease remains held until terminal "cancelled".
        {
          let resolveTerminal!: (s: "cancelled" | "completed") => void;
          const releaseTerminal = new Promise<"cancelled" | "completed">((r) => (resolveTerminal = r));
          let notifyPolled!: (jobId: string) => void;
          const polled = new Promise<string>((r) => (notifyPolled = r));
          let notifyCancelled!: (jobId: string) => void;
          const cancelledAtSd = new Promise<string>((r) => (notifyCancelled = r));

          nextSdHold = {
            onPoll: (id) => notifyPolled(id),
            onCancel: (id) => notifyCancelled(id),
            releaseTerminal,
          };

          const acImg = new AbortController();
          const idemCancel = "img-cancel-owned-1";
          const pImgAbort = fetch(`${base}/v1/images/generations`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Client-Id": "c1", "Idempotency-Key": idemCancel },
            body: JSON.stringify({ model: "sd-i", prompt: "abort-img", size: "512x512" }),
            signal: acImg.signal,
          });
          pImgAbort.catch(() => {});

          try {
            const jobId = await withTimeout(polled, 2000, "sd job poll registration");
            const activeBeforeAbort = sched.status().devices.find((d) => d.device === "gpu0")!.running;
            assert.ok(activeBeforeAbort.some((r) => r.key === "runtime:sd-main"), "SD lease must be active while job is generating");

            acImg.abort();
            await withTimeout(
              assert.rejects(pImgAbort, (e: unknown) => e instanceof Error && e.name === "AbortError"),
              1500,
              "images client abort",
            );

            const cancelledJobId = await withTimeout(cancelledAtSd, 1500, `POST /sdcpp/v1/jobs/${jobId}/cancel`);
            assert.equal(cancelledJobId, jobId);
            assert.ok(
              calls.some((c) => c.server === "sd" && c.url === `/sdcpp/v1/jobs/${jobId}/cancel`),
              "recorded SD calls must include job cancel",
            );

            // While fake sd-server keeps the job nonterminal ("generating"), the SD lease must still protect gpu0.
            const activeDuringCancel = sched.status().devices.find((d) => d.device === "gpu0")!.running;
            assert.ok(
              activeDuringCancel.some((r) => r.key === "runtime:sd-main"),
              "SD lease must protect device until native job reaches terminal state",
            );

            resolveTerminal("cancelled");
            await waitUntil(
              () => store.taskByKey("c1", `openai-images:${idemCancel}`)?.state === "cancelled" && totalRunningLeases() === 0,
              2000,
              "durable SD task cancelled state and lease release",
            );
          } finally {
            resolveTerminal("cancelled");
          }
          assertNoRunningLeases();

          // Subsequent render succeeds on the same SD runtime.
          const afterCancelRes = await fetch(`${base}/v1/images/generations`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
            body: JSON.stringify({ model: "sd-i", prompt: "after-abort", size: "512x512" }),
          });
          assert.equal(afterCancelRes.status, 200);

          // Replay ownership control: an attached replay disconnecting must not cancel the owner's job.
          let resolveOwnerTerminal!: (s: "cancelled" | "completed") => void;
          const releaseOwnerTerminal = new Promise<"cancelled" | "completed">((r) => (resolveOwnerTerminal = r));
          let pollCount = 0;
          let notifyFirstPoll!: () => void;
          const firstPoll = new Promise<void>((r) => (notifyFirstPoll = r));
          let notifyPostAbortPoll!: () => void;
          let postAbortArmed = false;
          const postAbortPoll = new Promise<void>((r) => (notifyPostAbortPoll = r));
          let replayCancelSeen = false;

          nextSdHold = {
            onPoll: () => {
              pollCount++;
              if (pollCount === 1) notifyFirstPoll();
              if (postAbortArmed) notifyPostAbortPoll();
            },
            onCancel: () => {
              replayCancelSeen = true;
            },
            releaseTerminal: releaseOwnerTerminal,
          };

          const idemReplay = "img-replay-owned-1";
          const ownerReq = fetch(`${base}/v1/images/generations`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Client-Id": "c1", "Idempotency-Key": idemReplay },
            body: JSON.stringify({ model: "sd-i", prompt: "owner-keeps-running", size: "512x512" }),
          });
          try {
            await withTimeout(firstPoll, 2000, "owner SD job poll");
            const acReplay = new AbortController();
            const replayReq = fetch(`${base}/v1/images/generations`, {
              method: "POST",
              headers: { "Content-Type": "application/json", "X-Client-Id": "c1", "Idempotency-Key": idemReplay },
              body: JSON.stringify({ model: "sd-i", prompt: "owner-keeps-running", size: "512x512" }),
              signal: acReplay.signal,
            });
            replayReq.catch(() => {});
            // Give the replay HTTP request a brief moment to attach to tasks.wait before aborting.
            await new Promise((r) => setTimeout(r, 30));
            postAbortArmed = true;
            acReplay.abort();
            await withTimeout(
              assert.rejects(replayReq, (e: unknown) => e instanceof Error && e.name === "AbortError"),
              1500,
              "replay abort",
            );
            await withTimeout(postAbortPoll, 1500, "poll after replay disconnect");
            assert.equal(replayCancelSeen, false, "attached replay disconnect must not cancel owner's SD job");
            resolveOwnerTerminal("completed");
            const ownerRes = await withTimeout(ownerReq, 2000, "owner render completion");
            assert.equal(ownerRes.status, 200);
          } finally {
            resolveOwnerTerminal("completed");
          }
          assertNoRunningLeases();
        }

        // 8f. Upstream failure + gated client disconnect:
        failNext = "http";
        assert.equal((await fetch(`${base}/upstream/rawhttp/raw`, { headers: { "X-Client-Id": "c1" } })).status, 500);
        assertNoRunningLeases();
        await assertHttpDisconnect({
          label: "upstream",
          target: "http",
          expectedKey: "http:http-multi",
          path: "/upstream/rawhttp/raw",
          method: "GET",
          verifyRecovery: async () =>
            assert.equal((await fetch(`${base}/upstream/rawhttp/raw`, { headers: { "X-Client-Id": "c1" } })).status, 200),
        });
      } finally {
        server.close();
        await tasks.shutdown();
        await sched.shutdown();
        store.close();
        soloChatSrv.close();
        soloEmbedSrv.close();
        routerSrv.close();
        httpSrv.close();
        sdSrv.close();
      }
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});

describe("Change B: operation discovery, per-operation routing, and reload", () => {
  const makeWav = () => {
    const pcm = Buffer.alloc(1600);
    const hdr = Buffer.alloc(44);
    hdr.write("RIFF", 0);
    hdr.writeUInt32LE(36 + pcm.length, 4);
    hdr.write("WAVEfmt ", 8);
    hdr.writeUInt32LE(16, 16);
    hdr.writeUInt16LE(1, 20);
    hdr.writeUInt16LE(1, 22);
    hdr.writeUInt32LE(16000, 24);
    hdr.writeUInt32LE(32000, 28);
    hdr.writeUInt16LE(2, 32);
    hdr.writeUInt16LE(16, 34);
    hdr.write("data", 36);
    hdr.writeUInt32LE(pcm.length, 40);
    return Buffer.concat([hdr, pcm]);
  };

  it("enforces per-operation identity, runtime-only pre-lease rejection, default order without fallback, and stable zero-side-effect discovery", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-changeb-http-"));
    try {
      mkdirSync(join(tmp, "recipes/t"), { recursive: true });
      mkdirSync(join(tmp, "data"), { recursive: true });
      const hits: string[] = [];

      const startFake = (handler: (url: string, body: string) => { status?: number; ct?: string; body: string | Buffer }) => {
        const srv = createServer((req, res) => {
          const chunks: Buffer[] = [];
          req.on("data", (c) => chunks.push(c as Buffer));
          req.on("end", () => {
            const out = handler(req.url ?? "/", Buffer.concat(chunks).toString("utf8"));
            res.writeHead(out.status ?? 200, { "Content-Type": out.ct ?? "application/json" });
            res.end(out.body);
          });
        });
        return new Promise<{ srv: ReturnType<typeof createServer>; url: string }>((resolve) =>
          srv.listen(0, "127.0.0.1", () => resolve({ srv, url: `http://127.0.0.1:${(srv.address() as AddressInfo).port}` })),
        );
      };

      const httpChat = await startFake((url) => {
        hits.push(`chat-http:${url}`);
        return {
          body: JSON.stringify({
            id: "hc1",
            object: "chat.completion",
            created: 1,
            model: "work",
            choices: [{ index: 0, message: { role: "assistant", content: "from-chat-http" }, finish_reason: "stop" }],
          }),
        };
      });
      const embedSolo = await startFake((url) => {
        hits.push(`embed-solo:${url}`);
        return { body: JSON.stringify({ object: "list", data: [{ object: "embedding", index: 0, embedding: [0.42] }] }) };
      });
      const routerStt = await startFake((url) => {
        hits.push(`router-stt:${url}`);
        if (url === "/models") return { body: JSON.stringify({ data: [{ id: "stt-child", status: { value: "loaded" } }] }) };
        return { body: JSON.stringify({ text: "from-router-stt" }) };
      });
      const routerTts = await startFake((url) => {
        hits.push(`router-tts:${url}`);
        if (url === "/models") return { body: JSON.stringify({ data: [{ id: "tts-child", status: { value: "loaded" } }] }) };
        return { ct: "audio/wav", body: makeWav() };
      });
      const routerChat = await startFake((url) => {
        hits.push(`router-chat:${url}`);
        if (url === "/models") return { body: JSON.stringify({ data: [{ id: "rev-child", status: { value: "loaded" } }] }) };
        if (url === "/v1/embeddings") return { body: JSON.stringify({ object: "list", data: [{ embedding: [0.99] }] }) };
        return {
          ct: "text/event-stream",
          body: `data: ${JSON.stringify({ id: "rc1", choices: [{ index: 0, delta: { role: "assistant", content: "from-router-chat" }, finish_reason: "stop" }] })}\n\ndata: [DONE]\n\n`,
        };
      });
      const sdSrv = await startFake((url) => {
        hits.push(`sd:${url}`);
        return { body: JSON.stringify({ status: "ok" }) };
      });

      writeFileSync(
        join(tmp, "recipes/t/http-chat.json"),
        JSON.stringify({
          adapter: "http",
          binary: "fake-http",
          description: "HTTP chat + stt",
          tags: ["http"],
          command: ["--port", "{port}"],
          health: { path: "/health", expectStatus: 200 },
          protocols: ["openai-chat", "openai-stt"],
        }),
      );
      writeFileSync(
        join(tmp, "recipes/t/llama-chat.json"),
        JSON.stringify({
          adapter: "llama",
          name: "Solo Llama",
          description: "Primary llama",
          tags: ["solo"],
          files: { model: "/tmp/solo.gguf" },
          context: 65536,
          input: ["text", "image"],
          tools: true,
          thinking: { budgetTokens: 1024, budgetMessage: "stop" },
        }),
      );
      writeFileSync(
        join(tmp, "recipes/t/llama-embed.json"),
        JSON.stringify({
          adapter: "llama",
          name: "Solo Embed",
          files: { model: "/tmp/emb.gguf" },
          context: 4096,
          embeddings: true,
        }),
      );
      writeFileSync(
        join(tmp, "recipes/t/router-child.json"),
        JSON.stringify({
          adapter: "llama",
          name: "Router Child",
          files: { model: "/tmp/child.gguf" },
          context: 8192,
        }),
      );
      writeFileSync(
        join(tmp, "recipes/t/sd.json"),
        JSON.stringify({
          adapter: "sd-recipe",
          sdRecipe: "demo",
          files: { diffusion_model: "/tmp/sd.safetensors" },
          sample: { steps: 4 },
          limits: { maxPixels: 1_048_576, maxInputImages: 1 },
          modes: ["generate"],
          enhancer: { family: null, default: false },
        }),
      );

      const cfg = parseHostConfig(
        {
          schemaVersion: 2,
          dataRoot: "data",
          modelsDir: "models",
          recipeDirs: ["recipes"],
          binaries: { llama: "/usr/bin/llama-server", sd: "/usr/bin/sd-server", "fake-http": "/usr/bin/fake-http" },
          isolation: { mode: "direct" },
          devices: {
            gpu0: { kind: "gpu", uuid: "GPU-0", reserveMiB: 512 },
            cpu: { kind: "cpu", reserveMiB: 2048 },
          },
          policy: { exclusivity: { mode: "shared" } },
          runtimes: {
            "sd-main": { adapter: "sd", binary: "sd", devices: ["gpu0"], backend: "cuda0" },
            "router-stt": { adapter: "llama-router", binary: "llama", devices: ["cpu"] },
            "router-tts": { adapter: "llama-router", binary: "llama", devices: ["cpu"] },
            "router-chat": { adapter: "llama-router", binary: "llama", devices: ["cpu"] },
          },
          enable: {
            "chat-http": { recipe: "t/http-chat", devices: ["gpu0"] },
            "solo-llama": {
              recipe: "t/llama-chat",
              devices: ["gpu0"],
              slots: { count: 2, window: "shared", sideReserve: 16384, routing: "tools-on-0", persist: "none" },
            },
            "embed-solo": { recipe: "t/llama-embed", devices: ["gpu0"], slots: { count: 1, persist: "none" } },
            "stt-child": {
              recipe: "t/router-child",
              runtime: "router-stt",
              residency: "pinned",
              capabilities: { chat: false, stt: { maxSeconds: 120 } },
            },
            "tts-child": {
              recipe: "t/router-child",
              runtime: "router-tts",
              residency: "pinned",
              capabilities: { chat: false, tts: { voices: ["v1"], maxChars: 300, sampleRate: 24000, streaming: true } },
            },
            "rev-child": {
              recipe: "t/router-child",
              runtime: "router-chat",
              residency: "pinned",
              capabilities: { chat: true, embeddings: true },
            },
            "sd-a": { recipe: "t/sd", runtime: "sd-main" },
            "sd-b": { recipe: "t/sd", runtime: "sd-main" },
          },
          endpoints: {
            openai: {
              chat: { work: "chat-http", solo: "solo-llama", review: "rev-child" },
              embeddings: { work: "embed-solo", "rev-emb": "rev-child" },
              stt: { voice: "stt-child", "fallback-stt": "chat-http" },
              tts: { voice: "tts-child" },
              images: { "img-first": "sd-a", "img-second": "sd-b" },
            },
            roles: { coding: "chat-http", judge: "rev-child" },
          },
        },
        join(tmp, "host.json"),
        { rootDir: tmp },
      );

      let engineStarts = 0;
      const urlForKey: Record<string, string> = {
        "http:chat-http": httpChat.url,
        "llama:solo-llama": httpChat.url,
        "llama:embed-solo": embedSolo.url,
        "runtime:router-stt": routerStt.url,
        "runtime:router-tts": routerTts.url,
        "runtime:router-chat": routerChat.url,
        "runtime:sd-main": sdSrv.url,
      };
      const fakeEngines: EngineManager = {
        async start(key): Promise<Instance> {
          engineStarts++;
          const kind = key.startsWith("runtime:sd")
            ? "sd"
            : key.startsWith("runtime:")
              ? "llama-router"
              : key.startsWith("http:")
                ? "http"
                : "llama";
          return {
            key,
            kind,
            targetId: key.slice(key.indexOf(":") + 1),
            devices: key.includes("router") ? ["cpu"] : ["gpu0"],
            baseUrl: urlForKey[key]!,
            headers: {},
            proc: { name: key, pid: 5000 + engineStarts, startTime: "1", cmd: [key], startedAt: Date.now() },
            exited: new Promise<string>(() => {}),
            dirtySlots: new Set(),
          };
        },
        async stop() {},
        async saveState() {
          return { tokens: 0, skipped: true };
        },
        async restoreState() {
          return 0;
        },
        async unloadModel() {},
        async warmPageCache() {},
        async runCli() {
          return { outputs: {}, durationMs: 1 };
        },
        async memory() {
          return { usedMiB: 0, totalMiB: 24_000, freeMiB: 24_000, ownPids: [], foreignPids: [] };
        },
      };

      const unavailable = new Map<string, string>();
      const store = new Store(join(tmp, "data/state.sqlite"));
      const blobs = new Blobs(join(tmp, "data/blobs"));
      const sched = new Scheduler(cfg, fakeEngines, noopLog, unavailable);
      const gateway = new Gateway(cfg, sched, noopLog, unavailable);
      const audio = new Audio(cfg, sched, noopLog, unavailable);
      const tasks = new Tasks(cfg, store, blobs, fakeEngines, sched, noopLog, unavailable);
      const images = new Images(cfg, tasks, blobs, unavailable, noopLog);
      const server = createHttpServer({
        cfg,
        scheduler: sched,
        gateway,
        audio,
        images,
        tasks,
        blobs,
        unavailable,
        log: noopLog,
        shutdown: () => {},
        status: () => sched.status(),
      });
      await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
      const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;

      try {
        // 1. Repeated discovery with no residents: stable JSON, zero starts/leases/upstream requests.
        const [api1, api2, reg1, reg2, mod1, mod2, oas1] = await Promise.all([
          fetch(`${base}/api`).then((r) => r.json()),
          fetch(`${base}/api`).then((r) => r.json()),
          fetch(`${base}/api/registry`).then((r) => r.json()),
          fetch(`${base}/api/registry`).then((r) => r.json()),
          fetch(`${base}/v1/models`).then((r) => r.json()),
          fetch(`${base}/v1/models`).then((r) => r.json()),
          fetch(`${base}/openapi.json`).then((r) => r.json()),
        ]);
        assert.deepEqual(api1, api2);
        assert.deepEqual(reg1, reg2);
        assert.deepEqual(mod1, mod2);
        assert.equal((reg1 as { schemaVersion: number }).schemaVersion, 2);
        assert.equal((oas1 as { openapi: string }).openapi, "3.1.0");
        assert.equal(engineStarts, 0, "discovery must not start engines");
        assert.equal(hits.length, 0, "discovery must not make upstream requests");

        // Verify /v1/models retains exact modelctl clients fields (order, context_length, input_modalities, thinking, description).
        const chatModels = (mod1 as { data: Record<string, unknown>[] }).data.filter((m) =>
          (m.capabilities as string[] | undefined)?.includes("chat"),
        );
        assert.deepEqual(
          chatModels.map((m) => [m.id, m.context_length ?? null, m.input_modalities ?? null, m.thinking ? true : false]),
          [
            ["work", null, null, false],
            ["solo", 49152, ["text", "image"], true],
            ["review", 8192, ["text"], false],
          ],
        );

        // 2. Same public ID "work" routes to distinct chat and embedding targets.
        const chatWork = await fetch(`${base}/v1/chat/completions`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
          body: JSON.stringify({ model: "work", messages: [{ role: "user", content: "hi" }] }),
        });
        assert.equal(chatWork.status, 200);
        assert.equal(((await chatWork.json()) as { choices: [{ message: { content: string } }] }).choices[0].message.content, "from-chat-http");

        const embWork = await fetch(`${base}/v1/embeddings`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
          body: JSON.stringify({ model: "work", input: "hello" }),
        });
        assert.equal(embWork.status, 200);
        assert.deepEqual(((await embWork.json()) as { data: [{ embedding: number[] }] }).data[0].embedding, [0.42]);

        // Disable ONLY embeddings target "embed-solo": chat "work" stays 200, embeddings "work" returns 503 before leasing.
        unavailable.set("embed-solo", "missing embed weights");
        const hitsBefore = hits.length;
        const embFail = await fetch(`${base}/v1/embeddings`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
          body: JSON.stringify({ model: "work", input: "hello" }),
        });
        assert.equal(embFail.status, 503);
        assert.equal(hits.length, hitsBefore);
        const chatStillOk = await fetch(`${base}/v1/chat/completions`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
          body: JSON.stringify({ model: "work", messages: [{ role: "user", content: "still ok" }] }),
        });
        assert.equal(chatStillOk.status, 200);
        const modMerged = (await (await fetch(`${base}/v1/models`)).json()) as { data: { id: string; available: boolean; capabilities: string[] }[] };
        const mergedWork = modMerged.data.find((m) => m.id === "work")!;
        assert.deepEqual(mergedWork.capabilities, ["chat", "embeddings"]);
        assert.equal(mergedWork.available, true, "legacy merged /v1/models chat row must keep chat availability");
        unavailable.delete("embed-solo");

        // 3. Same public ID "voice" for STT and TTS with ONLY runtime:router-stt unavailable.
        unavailable.set("runtime:router-stt", "stt runtime binary missing");
        const startsBeforeAudio = engineStarts;
        const sttFail = await fetch(`${base}/v1/audio/transcriptions?model=voice`, {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream", "X-Client-Id": "c1" },
          body: makeWav(),
        });
        assert.equal(sttFail.status, 503);
        assert.match(await sttFail.text(), /stt runtime binary missing/);
        assert.equal(engineStarts, startsBeforeAudio, "runtime-unavailable STT must reject before leasing/starting");

        // Default STT with omitted model picks first entry ("voice"), returning 503 with NO fallback to "fallback-stt".
        const sttDefaultFail = await fetch(`${base}/v1/audio/transcriptions`, {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream", "X-Client-Id": "c1" },
          body: makeWav(),
        });
        assert.equal(sttDefaultFail.status, 503);
        const sttDefaultBody = (await sttDefaultFail.json()) as { error: { message: string } };
        assert.match(sttDefaultBody.error.message, /"voice" is unavailable/);

        // Explicit second STT alias still works.
        const sttSecondOk = await fetch(`${base}/v1/audio/transcriptions?model=fallback-stt`, {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream", "X-Client-Id": "c1" },
          body: makeWav(),
        });
        assert.equal(sttSecondOk.status, 200);

        // TTS side of "voice" still dispatches cleanly!
        const ttsOk = await fetch(`${base}/v1/audio/speech`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
          body: JSON.stringify({ model: "voice", input: "hello" }),
        });
        assert.equal(ttsOk.status, 200);
        const modAudio = (await (await fetch(`${base}/v1/models`)).json()) as { data: { id: string; available: boolean; reason?: string }[] };
        assert.equal(modAudio.data.find((m) => m.id === "voice")!.available, false);
        assert.equal(modAudio.data.find((m) => m.id === "voice")!.reason, "stt runtime binary missing");
        unavailable.delete("runtime:router-stt");

        // 4. Runtime-only unavailability blocks router chat, router embeddings, and SD images before leasing, while unrelated targets work.
        unavailable.set("runtime:router-chat", "router-chat offline");
        unavailable.set("sd-a", "first sd weights missing");
        const startsBeforeRt = engineStarts;
        assert.equal(
          (
            await fetch(`${base}/v1/chat/completions`, {
              method: "POST",
              headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
              body: JSON.stringify({ model: "review", messages: [{ role: "user", content: "hi" }] }),
            })
          ).status,
          503,
        );
        assert.equal(
          (
            await fetch(`${base}/v1/embeddings`, {
              method: "POST",
              headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
              body: JSON.stringify({ model: "rev-emb", input: "hi" }),
            })
          ).status,
          503,
        );
        // Omitted image model picks first binding ("img-first") and returns 503 with NO fallback to "img-second".
        const imgDefaultFail = await fetch(`${base}/v1/images/generations`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
          body: JSON.stringify({ prompt: "no fallback" }),
        });
        assert.equal(imgDefaultFail.status, 503);
        const imgDefaultBody = (await imgDefaultFail.json()) as { error: { message: string } };
        assert.match(imgDefaultBody.error.message, /"img-first" is unavailable/);
        assert.equal(engineStarts, startsBeforeRt, "unavailable targets must fail before starting any engine");
        assert.equal(
          (
            await fetch(`${base}/v1/chat/completions`, {
              method: "POST",
              headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
              body: JSON.stringify({ model: "work", messages: [{ role: "user", content: "unrelated ok" }] }),
            })
          ).status,
          200,
        );
      } finally {
        server.close();
        await tasks.shutdown();
        await sched.shutdown();
        store.close();
        httpChat.srv.close();
        embedSolo.srv.close();
        routerStt.srv.close();
        routerTts.srv.close();
        routerChat.srv.close();
        sdSrv.srv.close();
      }
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("updates operations, legacy discovery, and routing atomically on successful reload and preserves prior state on rejected reload", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-changeb-reload-"));
    try {
      mkdirSync(join(tmp, "recipes/t"), { recursive: true });
      mkdirSync(join(tmp, "models"), { recursive: true });
      mkdirSync(join(tmp, "data"), { recursive: true });
      const fakeBin = makeScript(tmp, "fake-bin.js", "process.exit(0);");
      const chatFile = join(tmp, "models/chat.bin");
      const embFile = join(tmp, "models/emb.bin");
      writeFileSync(chatFile, "chat-weights");
      // embFile is intentionally absent initially so embed-entry starts unavailable.

      writeFileSync(
        join(tmp, "recipes/t/http-chat.json"),
        JSON.stringify({
          adapter: "http",
          binary: "fake",
          description: "Reloadable HTTP",
          tags: ["v1"],
          files: { weights: chatFile },
          command: ["--port", "{port}"],
          health: { path: "/health", expectStatus: 200 },
          protocols: ["openai-chat", "openai-images"],
        }),
      );
      writeFileSync(
        join(tmp, "recipes/t/http-emb.json"),
        JSON.stringify({
          adapter: "http",
          binary: "fake",
          description: "Reloadable Embed",
          tags: ["emb"],
          files: { weights: embFile },
          command: ["--port", "{port}"],
          health: { path: "/health", expectStatus: 200 },
          protocols: ["openai-embeddings"],
        }),
      );

      const hostPath = join(tmp, "host.json");
      const writeHost = (opts: { chatAlias: string; roles: Record<string, string>; invalidImage?: boolean }) => {
        writeFileSync(
          hostPath,
          JSON.stringify({
            schemaVersion: 2,
            dataRoot: "data",
            modelsDir: "models",
            recipeDirs: ["recipes"],
            binaries: { fake: fakeBin },
            isolation: { mode: "direct" },
            devices: { gpu0: { kind: "gpu", uuid: "GPU-0", reserveMiB: 512 } },
            policy: { exclusivity: { mode: "shared" } },
            enable: {
              "chat-entry": { recipe: "t/http-chat", devices: ["gpu0"] },
              "emb-entry": { recipe: "t/http-emb", devices: ["gpu0"] },
            },
            endpoints: {
              openai: {
                chat: { [opts.chatAlias]: "chat-entry" },
                embeddings: { work: "emb-entry" },
                ...(opts.invalidImage ? { images: { bad: "chat-entry" } } : {}),
              },
              roles: opts.roles,
            },
          }),
        );
      };

      writeHost({ chatAlias: "work", roles: { coding: "chat-entry" } });
      const load = async () => parseHostConfig(JSON.parse(readFileSync(hostPath, "utf8")), hostPath, { rootDir: tmp });
      const initialCfg = await load();
      const unavailable = computeUnavailable(initialCfg);

      const upstreamSrv = createServer((req, res) => {
        res.writeHead(200, { "Content-Type": "application/json" });
        if (req.url === "/v1/embeddings") {
          return void res.end(JSON.stringify({ object: "list", data: [{ object: "embedding", index: 0, embedding: [1] }] }));
        }
        res.end(
          JSON.stringify({
            id: "c-rel",
            object: "chat.completion",
            created: 1,
            model: "ok",
            choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
          }),
        );
      });
      await new Promise<void>((resolve) => upstreamSrv.listen(0, "127.0.0.1", resolve));
      const upUrl = `http://127.0.0.1:${(upstreamSrv.address() as AddressInfo).port}`;

      const fakeEngines: EngineManager = {
        async start(key): Promise<Instance> {
          return {
            key,
            kind: "http",
            targetId: key.slice(key.indexOf(":") + 1),
            devices: ["gpu0"],
            baseUrl: upUrl,
            headers: {},
            proc: { name: key, pid: 6001, startTime: "1", cmd: [key], startedAt: Date.now() },
            exited: new Promise<string>(() => {}),
            dirtySlots: new Set(),
          };
        },
        async stop() {},
        async saveState() {
          return { tokens: 0, skipped: true };
        },
        async restoreState() {
          return 0;
        },
        async unloadModel() {},
        async warmPageCache() {},
        async runCli() {
          return { outputs: {}, durationMs: 1 };
        },
        async memory() {
          return { usedMiB: 0, totalMiB: 24_000, freeMiB: 24_000, ownPids: [], foreignPids: [] };
        },
      };

      const store = new Store(join(tmp, "data/state.sqlite"));
      const blobs = new Blobs(join(tmp, "data/blobs"));
      const sched = new Scheduler(initialCfg, fakeEngines, noopLog, unavailable);
      const gateway = new Gateway(initialCfg, sched, noopLog, unavailable);
      const audio = new Audio(initialCfg, sched, noopLog, unavailable);
      const tasks = new Tasks(initialCfg, store, blobs, fakeEngines, sched, noopLog, unavailable);
      const images = new Images(initialCfg, tasks, blobs, unavailable, noopLog);

      const deps = {
        cfg: initialCfg,
        scheduler: sched,
        gateway,
        audio,
        images,
        tasks,
        blobs,
        unavailable,
        log: noopLog,
        shutdown: () => {},
        status: () => sched.status(),
        reload: (trigger: string) => reloader.reload(trigger),
      };
      const reloader = new Reloader({
        current: initialCfg,
        load,
        scheduler: sched,
        components: [gateway, audio, tasks, images, { applyConfig: (next) => (deps.cfg = next) }],
        unavailable,
        log: noopLog,
      });
      const server = createHttpServer(deps);
      await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
      const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;

      try {
        // Before reload: chat "work" available with role ["coding"]; embeddings "work" unavailable.
        const regBefore = (await (await fetch(`${base}/api/registry`)).json()) as {
          operations: {
            chat: { id: string; roles: string[]; available: boolean; reasonCode?: string }[];
            embeddings: { id: string; available: boolean; reasonCode?: string }[];
          };
        };
        assert.deepEqual(regBefore.operations.chat.map((r) => [r.id, r.roles, r.available]), [["work", ["coding"], true]]);
        assert.deepEqual(regBefore.operations.embeddings.map((r) => [r.id, r.available, r.reasonCode]), [
          ["work", false, "entry_unavailable"],
        ]);
        assert.equal(
          (
            await fetch(`${base}/v1/embeddings`, {
              method: "POST",
              headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
              body: JSON.stringify({ model: "work", input: "x" }),
            })
          ).status,
          503,
        );

        // Install missing file, change alias & roles, and reload.
        writeFileSync(embFile, "emb-weights");
        writeHost({ chatAlias: "work-v2", roles: { coding: "chat-entry", judge: "chat-entry" } });
        const reloadOk = await fetch(`${base}/admin/reload`, { method: "POST" });
        assert.equal(reloadOk.status, 200, await reloadOk.clone().text());

        const regAfter = (await (await fetch(`${base}/api/registry`)).json()) as {
          operations: {
            chat: { id: string; roles: string[]; available: boolean; reasonCode?: string }[];
            embeddings: { id: string; available: boolean; reasonCode?: string }[];
          };
        };
        assert.deepEqual(regAfter.operations.chat.map((r) => [r.id, r.roles, r.available]), [
          ["work-v2", ["coding", "judge"], true],
        ]);
        assert.deepEqual(regAfter.operations.embeddings.map((r) => [r.id, r.available, "reasonCode" in r]), [
          ["work", true, false],
        ]);
        const [apiAfter, modAfter, oasAfter] = await Promise.all([
          fetch(`${base}/api`).then((r) => r.json()) as Promise<{
            capabilities: { openai: { chat: { id: string; roles: string[]; available: boolean }[]; embeddings: { id: string; available: boolean }[] } };
          }>,
          fetch(`${base}/v1/models`).then((r) => r.json()) as Promise<{ data: { id: string; capabilities: string[]; available: boolean }[] }>,
          fetch(`${base}/openapi.json`).then((r) => r.json()) as Promise<{
            paths: Record<string, { post: { requestBody: { content: Record<string, { schema: { properties: { model: { pattern: string } } } }> } } }>;
          }>,
        ]);
        assert.deepEqual(apiAfter.capabilities.openai.chat.map((r) => [r.id, r.roles, r.available]), [
          ["work-v2", ["coding", "judge"], true],
        ]);
        assert.deepEqual(apiAfter.capabilities.openai.embeddings.map((r) => [r.id, r.available]), [["work", true]]);
        assert.deepEqual(
          modAfter.data.map((m) => [m.id, m.capabilities, m.available]),
          [
            ["work-v2", ["chat"], true],
            ["work", ["embeddings"], true],
          ],
        );
        assert.match(
          "work-v2",
          new RegExp(oasAfter.paths["/v1/chat/completions"]!.post.requestBody.content["application/json"]!.schema.properties.model.pattern),
        );
        // Live routing agrees with discovery: old chat alias 404, new chat alias 200, newly available embeddings 200.
        assert.equal(
          (
            await fetch(`${base}/v1/chat/completions`, {
              method: "POST",
              headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
              body: JSON.stringify({ model: "work", messages: [{ role: "user", content: "old" }] }),
            })
          ).status,
          404,
        );
        assert.equal(
          (
            await fetch(`${base}/v1/chat/completions`, {
              method: "POST",
              headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
              body: JSON.stringify({ model: "work-v2", messages: [{ role: "user", content: "new" }] }),
            })
          ).status,
          200,
        );
        assert.equal(
          (
            await fetch(`${base}/v1/embeddings`, {
              method: "POST",
              headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
              body: JSON.stringify({ model: "work", input: "now-available" }),
            })
          ).status,
          200,
        );

        // Rejected reload leaves discovery and routing unchanged.
        writeHost({ chatAlias: "broken", roles: {}, invalidImage: true });
        const reloadBad = await fetch(`${base}/admin/reload`, { method: "POST" });
        assert.equal(reloadBad.status, 400);
        const regAfterBad = (await (await fetch(`${base}/api/registry`)).json()) as {
          operations: { chat: { id: string; roles: string[]; available: boolean }[]; embeddings: { id: string; available: boolean }[] };
        };
        assert.deepEqual(regAfterBad.operations, regAfter.operations);
        assert.equal(
          (
            await fetch(`${base}/v1/chat/completions`, {
              method: "POST",
              headers: { "Content-Type": "application/json", "X-Client-Id": "c1" },
              body: JSON.stringify({ model: "work-v2", messages: [{ role: "user", content: "still-works" }] }),
            })
          ).status,
          200,
        );
      } finally {
        server.close();
        await tasks.shutdown();
        await sched.shutdown();
        store.close();
        upstreamSrv.close();
      }
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});

describe("Change C: HTTP coding -> SD image -> judge switching contract", () => {
  interface CapturedHttpReq {
    url: string;
    headers: Record<string, string | string[] | undefined>;
    body: Record<string, unknown>;
  }

  interface ReconstructedToolCall {
    id: string;
    type: string;
    function: { name: string; arguments: string };
  }

  async function withTimeout<T>(promise: Promise<T>, ms: number, label: string): Promise<T> {
    let timer: NodeJS.Timeout | undefined;
    try {
      return await Promise.race([
        promise,
        new Promise<never>((_, rej) => {
          timer = setTimeout(() => rej(new Error(`timed out after ${ms} ms waiting for ${label}`)), ms);
        }),
      ]);
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  function parseStreamedToolCall(sseText: string): { toolCalls: ReconstructedToolCall[]; finishReason: string | null } {
    const byIdx = new Map<number, ReconstructedToolCall>();
    let finishReason: string | null = null;
    for (const rawLine of sseText.split(/\r?\n/)) {
      if (!rawLine.startsWith("data: ")) continue;
      const payload = rawLine.slice(6).trim();
      if (payload === "[DONE]") break;
      const chunk = JSON.parse(payload) as {
        choices?: {
          delta?: {
            tool_calls?: { index?: number; id?: string; type?: string; function?: { name?: string; arguments?: string } }[];
          };
          finish_reason?: string | null;
        }[];
      };
      const ch = chunk.choices?.[0];
      if (!ch) continue;
      if (typeof ch.finish_reason === "string") finishReason = ch.finish_reason;
      for (const tc of ch.delta?.tool_calls ?? []) {
        const idx = typeof tc.index === "number" ? tc.index : 0;
        const cur = byIdx.get(idx) ?? { id: "", type: "", function: { name: "", arguments: "" } };
        if (typeof tc.id === "string") cur.id += tc.id;
        if (typeof tc.type === "string") cur.type = tc.type;
        if (typeof tc.function?.name === "string") cur.function.name += tc.function.name;
        if (typeof tc.function?.arguments === "string") cur.function.arguments += tc.function.arguments;
        byIdx.set(idx, cur);
      }
    }
    const toolCalls = [...byIdx.entries()].sort((a, b) => a[0] - b[0]).map(([, tc]) => tc);
    return { toolCalls, finishReason };
  }

  async function waitUntil(pred: () => boolean, ms: number, label: string): Promise<void> {
    const deadline = Date.now() + ms;
    while (!pred()) {
      if (Date.now() >= deadline) throw new Error(`timed out waiting for ${label}`);
      await new Promise((r) => setTimeout(r, 5));
    }
  }

  async function withChangeCHttpFixture<T>(
    opts: { literalSuffixAlias?: boolean },
    fn: (ctx: {
      base: string;
      sdUrl: string;
      sched: Scheduler;
      events: string[];
      primaryReqs: CapturedHttpReq[];
      judgeReqs: CapturedHttpReq[];
      permissiveReqs: CapturedHttpReq[];
      sdSubmissions: Record<string, unknown>[];
      sdIssuedJobIds: string[];
      sdPolledJobIds: string[];
      setJudgeGate: (gate: { arrived: () => void; onClose: () => void; release: Promise<void> } | null) => void;
    }) => Promise<T>,
  ): Promise<T> {
    const tmp = mkdtempSync(join(tmpdir(), "ms-changec-http-"));
    try {
      mkdirSync(join(tmp, "recipes/t"), { recursive: true });
      mkdirSync(join(tmp, "data"), { recursive: true });
      const primaryReqs: CapturedHttpReq[] = [];
      const judgeReqs: CapturedHttpReq[] = [];
      const permissiveReqs: CapturedHttpReq[] = [];
      const sdSubmissions: Record<string, unknown>[] = [];
      const sdIssuedJobIds: string[] = [];
      const sdPolledJobIds: string[] = [];
      const events: string[] = [];
      let judgeGate: { arrived: () => void; onClose: () => void; release: Promise<void> } | null = null;
      let primaryTurn = 0;

      const primarySrv = createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c) => chunks.push(c as Buffer));
        req.on("end", () => {
          const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>;
          primaryReqs.push({ url: req.url ?? "/", headers: { ...req.headers }, body });
          primaryTurn++;
          res.writeHead(200, { "Content-Type": "text/event-stream" });
          if (primaryTurn === 1) {
            res.write(
              `data: ${JSON.stringify({
                id: "p-turn-1",
                object: "chat.completion.chunk",
                created: 1,
                model: "primary",
                choices: [
                  {
                    index: 0,
                    delta: {
                      role: "assistant",
                      tool_calls: [{ index: 0, id: "call_img_1", type: "function", function: { name: "generate_image", arguments: '{"prompt":' } }],
                    },
                  },
                ],
              })}\n\n`,
            );
            res.write(
              `data: ${JSON.stringify({
                id: "p-turn-1",
                object: "chat.completion.chunk",
                created: 1,
                model: "primary",
                choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '"red fox"}' } }] }, finish_reason: "tool_calls" }],
              })}\n\n`,
            );
          } else {
            res.write(
              `data: ${JSON.stringify({
                id: `p-turn-${primaryTurn}`,
                object: "chat.completion.chunk",
                created: 2,
                model: "primary",
                choices: [{ index: 0, delta: { role: "assistant", content: "Rendered fox verified." }, finish_reason: "stop" }],
              })}\n\n`,
            );
          }
          res.write("data: [DONE]\n\n");
          res.end();
        });
      });

      const judgeSrv = createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c) => chunks.push(c as Buffer));
        req.on("end", () => {
          const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>;
          judgeReqs.push({ url: req.url ?? "/", headers: { ...req.headers }, body });
          // Strict HTTP server: accepts only its configured model ID "judge".
          if (body.model !== "judge") {
            res.writeHead(400, { "Content-Type": "application/json" });
            return void res.end(JSON.stringify({ error: { message: `unexpected model "${String(body.model)}"` } }));
          }
          const gate = judgeGate;
          if (gate) {
            res.on("close", () => {
              if (!res.writableEnded) gate.onClose();
            });
            gate.arrived();
            void gate.release.then(() => {
              if (res.destroyed || res.writableEnded) return;
              res.writeHead(200, { "Content-Type": "application/json" });
              res.end(
                JSON.stringify({
                  id: "j-gated",
                  object: "chat.completion",
                  created: 3,
                  model: "judge",
                  choices: [{ index: 0, message: { role: "assistant", content: "approved" }, finish_reason: "stop" }],
                }),
              );
            });
            return;
          }
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(
            JSON.stringify({
              id: "j-1",
              object: "chat.completion",
              created: 3,
              model: "judge",
              choices: [{ index: 0, message: { role: "assistant", content: "looks sharp" }, finish_reason: "stop" }],
            }),
          );
        });
      });

      const permissiveSrv = createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c) => chunks.push(c as Buffer));
        req.on("end", () => {
          const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>;
          permissiveReqs.push({ url: req.url ?? "/", headers: { ...req.headers }, body });
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(
            JSON.stringify({
              id: "perm-1",
              object: "chat.completion",
              created: 4,
              model: String(body.model ?? ""),
              choices: [{ index: 0, message: { role: "assistant", content: "literal-ok" }, finish_reason: "stop" }],
            }),
          );
        });
      });

      let sdJobSeq = 0;
      const sdJobs = new Map<string, Record<string, unknown>>();
      const sdSrv = createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c) => chunks.push(c as Buffer));
        req.on("end", () => {
          if (req.method === "GET" && req.url === "/sdcpp/v1/models/status") {
            res.writeHead(200, { "Content-Type": "application/json" });
            return void res.end(JSON.stringify({ loaded: true }));
          }
          if (req.method === "POST" && req.url === "/sdcpp/v1/img_gen") {
            const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>;
            sdSubmissions.push(body);
            const id = `sd-job-${++sdJobSeq}`;
            sdIssuedJobIds.push(id);
            const payload = Buffer.from(`PNG:${String(body.prompt ?? "")}:${String(body.seed ?? "")}`);
            sdJobs.set(id, {
              id,
              status: "completed",
              result: { images: [{ index: 0, b64_json: payload.toString("base64") }] },
              error: null,
            });
            res.writeHead(200, { "Content-Type": "application/json" });
            return void res.end(JSON.stringify({ id }));
          }
          const jobMatch = req.method === "GET" ? /^\/sdcpp\/v1\/jobs\/([^/]+)$/.exec(req.url ?? "") : null;
          if (jobMatch) {
            let jobId: string;
            try {
              jobId = decodeURIComponent(jobMatch[1]!);
            } catch {
              res.writeHead(400, { "Content-Type": "application/json" });
              return void res.end(JSON.stringify({ error: { message: "malformed job id" } }));
            }
            const job = jobId && jobId !== "undefined" ? sdJobs.get(jobId) : undefined;
            if (!job) {
              res.writeHead(404, { "Content-Type": "application/json" });
              return void res.end(JSON.stringify({ error: { message: `unknown job "${jobId}"` } }));
            }
            sdPolledJobIds.push(jobId);
            res.writeHead(200, { "Content-Type": "application/json" });
            return void res.end(JSON.stringify(job));
          }
          res.writeHead(404, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ error: { message: "not found" } }));
        });
      });

      await Promise.all([
        new Promise<void>((r) => primarySrv.listen(0, "127.0.0.1", r)),
        new Promise<void>((r) => judgeSrv.listen(0, "127.0.0.1", r)),
        new Promise<void>((r) => permissiveSrv.listen(0, "127.0.0.1", r)),
        new Promise<void>((r) => sdSrv.listen(0, "127.0.0.1", r)),
      ]);
      const pUrl = `http://127.0.0.1:${(primarySrv.address() as AddressInfo).port}`;
      const jUrl = `http://127.0.0.1:${(judgeSrv.address() as AddressInfo).port}`;
      const permUrl = `http://127.0.0.1:${(permissiveSrv.address() as AddressInfo).port}`;
      const sdUrl = `http://127.0.0.1:${(sdSrv.address() as AddressInfo).port}`;

      writeFileSync(
        join(tmp, "recipes/t/http-chat.json"),
        JSON.stringify({
          adapter: "http",
          binary: "fake-http",
          command: ["--port", "{port}"],
          health: { path: "/health", expectStatus: 200 },
          protocols: ["openai-chat"],
        }),
      );
      writeFileSync(
        join(tmp, "recipes/t/sd.json"),
        JSON.stringify({
          adapter: "sd-recipe",
          sdRecipe: "demo",
          files: { diffusion_model: "/tmp/sd.safetensors" },
          sample: { steps: 4 },
          limits: { maxPixels: 1_048_576, maxInputImages: 1 },
          modes: ["generate"],
          enhancer: { family: null, default: false },
        }),
      );
      writeFileSync(
        join(tmp, "recipes/t/audio.json"),
        JSON.stringify({
          adapter: "llama",
          name: "Aux Audio",
          files: { model: "/tmp/lfm3.gguf" },
          context: 4096,
        }),
      );

      const cfg = parseHostConfig(
        {
          schemaVersion: 2,
          dataRoot: "data",
          modelsDir: "models",
          recipeDirs: ["recipes"],
          binaries: { llama: "/usr/bin/llama-server", sd: "/usr/bin/sd-server", "fake-http": "/usr/bin/fake-http" },
          isolation: { mode: "direct" },
          devices: {
            gpu0: { kind: "gpu", uuid: "GPU-0", reserveMiB: 500, freedMs: 500, freeMs: 0, idleUnloadMs: 0 },
            gpu1: {
              kind: "gpu",
              uuid: "GPU-1",
              sharing: "budget",
              capacityMiB: 12_000,
              reserveMiB: 500,
              home: "aux",
              freedMs: 500,
              freeMs: 0,
              idleUnloadMs: 0,
            },
          },
          policy: {
            exclusivity: { mode: "per-device", onConflict: "reject", idleReleaseMs: 60_000, exemptClients: ["modelctl"] },
            scheduler: {
              holdMs: 50,
              holdRemoteMs: 500,
              overlapRemotePrewarm: false,
              maxStreak: { interactive: 8, batch: 32 },
              chatLingerMs: 5_000,
              idleReturnMs: 90_000,
              pollBackoffMs: [5, 10],
            },
          },
          runtimes: {
            "sd-main": { adapter: "sd", binary: "sd", devices: ["gpu0"], backend: "cuda0" },
            aux: { adapter: "llama-router", binary: "llama", devices: { gpu1: { sharing: "budget", memMiB: 500 } } },
          },
          enable: {
            primary: { recipe: "t/http-chat", devices: ["gpu0"] },
            judge: { recipe: "t/http-chat", devices: { gpu0: { sharing: "exclusive" }, gpu1: { sharing: "budget", memMiB: 7_000 } } },
            ...(opts.literalSuffixAlias ? { "judge-literal": { recipe: "t/http-chat", devices: ["gpu0"] } } : {}),
            "demo-sd": { recipe: "t/sd", runtime: "sd-main" },
            lfm3: { recipe: "t/audio", runtime: "aux", residency: "pinned", memMiB: 4_000, capabilities: { chat: false } },
          },
          endpoints: {
            openai: {
              chat: {
                primary: "primary",
                judge: "judge",
                ...(opts.literalSuffixAlias ? { "judge:interactive": "judge-literal" } : {}),
              },
              images: { sd: "demo-sd" },
            },
          },
        },
        join(tmp, "host.json"),
        { rootDir: tmp },
      );

      const running = new Map<string, Instance>();
      const urlForKey: Record<string, string> = {
        "http:primary": pUrl,
        "http:judge": jUrl,
        "http:judge-literal": permUrl,
        "runtime:sd-main": sdUrl,
        "runtime:aux": "http://127.0.0.1:1",
      };
      const gpu1BudgetMiB: Record<string, number> = { "runtime:aux": 4_500, "http:judge": 7_000 };
      const fakeEngines: EngineManager = {
        async start(key): Promise<Instance> {
          events.push(`start:${key}`);
          const kind = key === "runtime:sd-main" ? "sd" : key === "runtime:aux" ? "llama-router" : "http";
          const devices = key === "runtime:aux" ? ["gpu1"] : key === "http:judge" ? ["gpu0", "gpu1"] : ["gpu0"];
          const inst: Instance = {
            key,
            kind,
            targetId: key.slice(key.indexOf(":") + 1),
            devices,
            baseUrl: urlForKey[key]!,
            headers: {},
            proc: { name: key, pid: 7000 + events.length, startTime: "1", cmd: [key], startedAt: Date.now() },
            exited: new Promise<string>(() => {}),
            dirtySlots: new Set(),
          };
          running.set(key, inst);
          return inst;
        },
        async stop(inst) {
          events.push(`stop:${inst.key}`);
          running.delete(inst.key);
        },
        async saveState() {
          return { tokens: 0, skipped: true };
        },
        async restoreState() {
          return 0;
        },
        async unloadModel(inst, modelId) {
          events.push(`unload:${inst.key}:${modelId}`);
        },
        async warmPageCache() {},
        async runCli() {
          return { outputs: {}, durationMs: 1 };
        },
        async memory(device, own) {
          if (device.id === "gpu1") {
            const totalMiB = (device.capacityMiB ?? 12_000) + device.reserveMiB;
            let usedMiB = 0;
            for (const key of running.keys()) usedMiB += gpu1BudgetMiB[key] ?? 0;
            const ownList = Array.isArray(own) ? own : own ? [own] : [];
            return {
              usedMiB,
              totalMiB,
              freeMiB: Math.max(0, totalMiB - usedMiB),
              foreignPids: [],
              ownPids: ownList.filter((i) => running.has(i.key)).map((i) => i.proc.pid),
            };
          }
          return { usedMiB: 0, totalMiB: 24_000, freeMiB: 24_000, ownPids: [], foreignPids: [] };
        },
      };

      const clock = 10_000;
      const unavailable = new Map<string, string>();
      const store = new Store(join(tmp, "data/state.sqlite"));
      const blobs = new Blobs(join(tmp, "data/blobs"));
      const sched = new Scheduler(cfg, fakeEngines, noopLog, unavailable, () => clock);
      sched.start();
      const gateway = new Gateway(cfg, sched, noopLog, unavailable);
      const audio = new Audio(cfg, sched, noopLog, unavailable);
      const tasks = new Tasks(cfg, store, blobs, fakeEngines, sched, noopLog, unavailable);
      const images = new Images(cfg, tasks, blobs, unavailable, noopLog);
      const server = createHttpServer({
        cfg,
        scheduler: sched,
        gateway,
        audio,
        images,
        tasks,
        blobs,
        unavailable,
        log: noopLog,
        shutdown: () => {},
        status: () => sched.status(),
      });
      await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
      const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;

      try {
        await waitUntil(() => running.has("runtime:aux"), 1500, "aux boot on gpu1");
        return await fn({
          base,
          sdUrl,
          sched,
          events,
          primaryReqs,
          judgeReqs,
          permissiveReqs,
          sdSubmissions,
          sdIssuedJobIds,
          sdPolledJobIds,
          setJudgeGate: (g) => {
            judgeGate = g;
          },
        });
      } finally {
        judgeGate = null;
        server.closeAllConnections?.();
        server.close();
        primarySrv.closeAllConnections?.();
        primarySrv.close();
        judgeSrv.closeAllConnections?.();
        judgeSrv.close();
        permissiveSrv.closeAllConnections?.();
        permissiveSrv.close();
        sdSrv.closeAllConnections?.();
        sdSrv.close();
        try {
          await withTimeout(tasks.shutdown(), 3000, "tasks shutdown");
        } finally {
          store.close();
        }
      }
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  }

  it("runs real-HTTP P -> I -> P with exact counts, preserves conversation/payload integrity without injecting llama fields, and serves strict non-streaming J", async () => {
    await withChangeCHttpFixture(
      {},
      async ({ base, sdUrl, sched, events, primaryReqs, judgeReqs, sdSubmissions, sdIssuedJobIds, sdPolledJobIds }) => {
        const tools = [
          {
            type: "function",
            function: {
              name: "generate_image",
              description: "Render an image",
              parameters: { type: "object", properties: { prompt: { type: "string" } }, required: ["prompt"] },
            },
          },
        ];
        const prefixMessages = [
          { role: "system", content: "You are a coding harness." },
          { role: "user", content: "Generate an image of a red fox and inspect it." },
        ];

        // 1. Stream turn 1 on HTTP primary P -> reconstruct fragmented tool call deltas and finish_reason.
        const r1 = await fetch(`${base}/v1/chat/completions`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "harness", "X-Session-Id": "sess-main" },
          body: JSON.stringify({
            model: "primary",
            stream: true,
            temperature: 0.2,
            metadata: { turn: 1 },
            tools,
            messages: prefixMessages,
          }),
          signal: AbortSignal.timeout(5000),
        });
        assert.equal(r1.status, 200);
        const parsed1 = parseStreamedToolCall(await r1.text());
        assert.equal(parsed1.finishReason, "tool_calls");
        assert.equal(parsed1.toolCalls.length, 1);
        const toolCall = parsed1.toolCalls[0]!;
        assert.equal(toolCall.id, "call_img_1");
        assert.equal(toolCall.type, "function");
        assert.equal(toolCall.function.name, "generate_image");
        assert.equal(toolCall.function.arguments, '{"prompt":"red fox"}');
        const toolArgs = JSON.parse(toolCall.function.arguments) as { prompt?: unknown };
        assert.equal(toolArgs.prompt, "red fox");

        // Primary lease is released before waiting on I, and lastChat records toolCalls: true.
        const gpu0AfterP1 = sched.status().devices.find((d) => d.device === "gpu0")!;
        assert.equal(gpu0AfterP1.running.length, 0);
        assert.equal(gpu0AfterP1.lastChat?.key, "http:primary");
        assert.equal(gpu0AfterP1.lastChat?.toolCalls, true);

        // 2. Submit interactive durable SD task using the reconstructed prompt and deterministic seed.
        const sub = await fetch(`${base}/api/tasks`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "harness" },
          body: JSON.stringify({
            kind: "sd",
            idempotencyKey: "changec-render-1",
            recipe: "demo-sd",
            prompt: toolArgs.prompt,
            seed: 7,
            width: 512,
            height: 512,
            priority: "interactive",
            sessionId: "sess-main",
          }),
          signal: AbortSignal.timeout(5000),
        });
        assert.equal(sub.status, 202);
        const taskCreated = (await sub.json()) as { id: string };
        const waited = (await (
          await fetch(`${base}/api/tasks/${taskCreated.id}/wait?timeoutMs=5000`, {
            headers: { "X-Client-Id": "harness" },
            signal: AbortSignal.timeout(6000),
          })
        ).json()) as { state: string; result: { images: { blob: string; seed: number }[] } };
        assert.equal(waited.state, "committed");

        // Verify faithful SD upstream protocol: exact prompt & seed received, issued job ID polled, bogus IDs rejected.
        assert.equal(sdSubmissions.length, 1);
        assert.equal(sdSubmissions[0]!.prompt, "red fox");
        assert.equal(sdSubmissions[0]!.seed, 7);
        assert.deepEqual(sdIssuedJobIds, ["sd-job-1"]);
        assert.ok(sdPolledJobIds.includes("sd-job-1"), "real SD client must poll the issued job ID");
        assert.equal((await fetch(`${sdUrl}/sdcpp/v1/jobs/undefined`, { signal: AbortSignal.timeout(2000) })).status, 404);
        assert.equal((await fetch(`${sdUrl}/sdcpp/v1/jobs/no-such-job`, { signal: AbortSignal.timeout(2000) })).status, 404);
        assert.equal((await fetch(`${sdUrl}/sdcpp/v1/jobs/sd-job-1`, { method: "POST", signal: AbortSignal.timeout(2000) })).status, 404);

        const committedImg = waited.result.images[0]!;
        assert.equal(committedImg.seed, 7);
        const blobRes = await fetch(`${base}/api/blobs/${committedImg.blob}`, {
          headers: { "X-Client-Id": "harness" },
          signal: AbortSignal.timeout(5000),
        });
        assert.equal(blobRes.status, 200);
        assert.equal(await blobRes.text(), "PNG:red fox:7");
        const ackRes = await fetch(`${base}/api/tasks/${taskCreated.id}/ack`, {
          method: "POST",
          headers: { "X-Client-Id": "harness" },
          signal: AbortSignal.timeout(5000),
        });
        assert.equal(ackRes.status, 200);

        // Fresh HTTP session must not set an eager marker or prematurely restart P after durable task completion.
        sched.pump();
        await new Promise((r) => setImmediate(r));
        const gpu0AfterI = sched.status().devices.find((d) => d.device === "gpu0")!;
        assert.equal(gpu0AfterI.eager, null, "fresh HTTP session must not set eager return marker");
        assert.equal(gpu0AfterI.current, "runtime:sd-main", "HTTP P must not prematurely restart after session-bearing I");
        assert.equal(gpu0AfterI.lastChat?.key, "http:primary");
        assert.equal(events.filter((e) => e === "start:http:primary").length, 1);

        // 3. Resume primary P with the reconstructed assistant tool call and committed task result.
        const resumedMessages = [
          ...prefixMessages,
          { role: "assistant", content: "", tool_calls: [toolCall] },
          { role: "tool", tool_call_id: toolCall.id, content: JSON.stringify({ blob: committedImg.blob, seed: committedImg.seed }) },
        ];
        const r2 = await fetch(`${base}/v1/chat/completions`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Client-Id": "harness", "X-Session-Id": "sess-main" },
          body: JSON.stringify({
            model: "primary",
            stream: true,
            temperature: 0.2,
            metadata: { turn: 2 },
            tools,
            messages: resumedMessages,
          }),
          signal: AbortSignal.timeout(5000),
        });
        assert.equal(r2.status, 200);
        assert.match(await r2.text(), /Rendered fox verified/);

        // Exact short-path P -> I -> P transition sequence and counts before teardown (aux booted first on gpu1).
        assert.deepEqual(events, [
          "start:runtime:aux",
          "start:http:primary",
          "stop:http:primary",
          "start:runtime:sd-main",
          "stop:runtime:sd-main",
          "start:http:primary",
        ]);

        // Verify captured upstream payloads and headers on P (both turns) against independent expected values.
        assert.equal(primaryReqs.length, 2);
        for (const req of primaryReqs) {
          assert.equal(req.body.model, "primary");
          assert.equal(req.body.stream, true);
          assert.equal(req.body.temperature, 0.2);
          assert.deepEqual(req.body.tools, tools);
          assert.equal("id_slot" in req.body, false, "must not inject id_slot into generic HTTP chat");
          assert.equal("cache_prompt" in req.body, false, "must not inject cache_prompt into generic HTTP chat");
          assert.equal("x-session-id" in req.headers, false, "must not forward X-Session-Id to generic HTTP upstream");
          assert.equal("x-client-id" in req.headers, false, "must not forward X-Client-Id to generic HTTP upstream");
        }
        assert.deepEqual(primaryReqs[0]!.body.messages, prefixMessages);
        assert.deepEqual((primaryReqs[1]!.body.messages as unknown[]).slice(0, 2), prefixMessages);
        assert.deepEqual(primaryReqs[1]!.body.messages, [
          ...prefixMessages,
          {
            role: "assistant",
            content: "",
            tool_calls: [{ id: "call_img_1", type: "function", function: { name: "generate_image", arguments: '{"prompt":"red fox"}' } }],
          },
          { role: "tool", tool_call_id: "call_img_1", content: JSON.stringify({ blob: committedImg.blob, seed: 7 }) },
        ]);
        assert.deepEqual(primaryReqs[1]!.body.metadata, { turn: 2 });

        // 4. Separate non-streaming multi-device judge J with X-Priority: interactive and distinct session.
        const rJ = await fetch(`${base}/v1/chat/completions`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Client-Id": "harness",
            "X-Session-Id": "sess-judge",
            "X-Priority": "interactive",
          },
          body: JSON.stringify({
            model: "judge",
            stream: false,
            temperature: 0,
            messages: [{ role: "user", content: `Inspect blob ${committedImg.blob}` }],
          }),
          signal: AbortSignal.timeout(5000),
        });
        assert.equal(rJ.status, 200);
        const jBody = (await rJ.json()) as { model: string; choices: [{ message: { content: string } }] };
        assert.equal(jBody.model, "judge");
        assert.equal(jBody.choices[0].message.content, "looks sharp");
        assert.equal(judgeReqs.length, 1);
        assert.equal(judgeReqs[0]!.body.model, "judge");
        assert.equal(judgeReqs[0]!.body.stream, false);
        assert.equal("id_slot" in judgeReqs[0]!.body, false);
        assert.equal("cache_prompt" in judgeReqs[0]!.body, false);
        assert.equal("x-session-id" in judgeReqs[0]!.headers, false);
        // Preferred chat model remains P, protected R undisturbed, 0 running leases.
        assert.equal(sched.status().devices.find((d) => d.device === "gpu0")!.lastChat?.key, "http:primary");
        assert.equal(events.filter((e) => e === "stop:runtime:aux" || e === "unload:runtime:aux:lfm3").length, 0);
        assert.ok(sched.status().devices.every((d) => d.running.length === 0));
      },
    );
  });

  it("cancels gated multi-device judge cleanly on client abort, keeps preferred chat P and protected R, and allows subsequent acquisition", async () => {
    await withChangeCHttpFixture({}, async ({ base, sched, events, setJudgeGate }) => {
      // Establish P as preferred lastChat.
      const rP = await fetch(`${base}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Client-Id": "harness", "X-Session-Id": "sess-cancel" },
        body: JSON.stringify({ model: "primary", stream: true, messages: [{ role: "user", content: "hi" }] }),
        signal: AbortSignal.timeout(5000),
      });
      assert.equal(rP.status, 200);
      await rP.text();
      assert.equal(sched.status().devices.find((d) => d.device === "gpu0")!.lastChat?.key, "http:primary");

      let resolveArrived!: () => void;
      const arrived = new Promise<void>((r) => (resolveArrived = r));
      let resolveUpstreamClosed!: () => void;
      const upstreamClosed = new Promise<void>((r) => (resolveUpstreamClosed = r));
      let releaseGate!: () => void;
      const gatePromise = new Promise<void>((r) => (releaseGate = r));
      setJudgeGate({ arrived: resolveArrived, onClose: resolveUpstreamClosed, release: gatePromise });

      const ac = new AbortController();
      try {
        const reqP = fetch(`${base}/v1/chat/completions`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Client-Id": "harness",
            "X-Session-Id": "sess-judge-cancel",
            "X-Priority": "interactive",
          },
          body: JSON.stringify({ model: "judge", stream: false, messages: [{ role: "user", content: "judge slow" }] }),
          signal: ac.signal,
        });
        reqP.catch(() => {});

        await withTimeout(arrived, 1500, "judge arrival");
        // Both gpu0 and gpu1 hold active running leases for http:judge while gated.
        assert.ok(sched.status().devices.find((d) => d.device === "gpu0")!.running.some((r) => r.key === "http:judge"));
        assert.ok(sched.status().devices.find((d) => d.device === "gpu1")!.running.some((r) => r.key === "http:judge"));

        // Abort client while judge upstream response remains gated!
        ac.abort();
        await assert.rejects(reqP, (e: unknown) => e instanceof Error && e.name === "AbortError");

        // Upstream socket must close AND both device leases must clear while gate is STILL closed.
        await withTimeout(upstreamClosed, 1500, "judge upstream close");
        await waitUntil(() => sched.status().devices.every((d) => d.running.length === 0), 1500, "judge lease release while gated");
        assert.equal(sched.status().devices.find((d) => d.device === "gpu0")!.lastChat?.key, "http:primary");
        assert.equal(events.filter((e) => e === "stop:runtime:aux" || e === "unload:runtime:aux:lfm3").length, 0);
      } finally {
        ac.abort();
        setJudgeGate(null);
        releaseGate();
      }

      // Subsequent judge request acquires both resources cleanly, and P can resume afterwards.
      const rJ2 = await fetch(`${base}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Client-Id": "harness", "X-Priority": "interactive" },
        body: JSON.stringify({ model: "judge", stream: false, messages: [{ role: "user", content: "retry" }] }),
        signal: AbortSignal.timeout(5000),
      });
      assert.equal(rJ2.status, 200);
      const rP2 = await fetch(`${base}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Client-Id": "harness" },
        body: JSON.stringify({ model: "primary", stream: true, messages: [{ role: "user", content: "resume" }] }),
        signal: AbortSignal.timeout(5000),
      });
      assert.equal(rP2.status, 200);
      await rP2.text();
      assert.ok(sched.status().devices.every((d) => d.running.length === 0));
    });
  });

  it("characterizes generic HTTP suffix forwarding, body priority forwarding, and literal published :interactive aliases", async () => {
    // 1. Only "judge" published: judge:interactive resolves interactive locally, forwards suffix verbatim, strict 400 releases lease; body priority also forwards.
    await withChangeCHttpFixture({ literalSuffixAlias: false }, async ({ base, sched, judgeReqs }) => {
      const rP = await fetch(`${base}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Client-Id": "harness" },
        body: JSON.stringify({ model: "primary", stream: true, messages: [{ role: "user", content: "seed" }] }),
        signal: AbortSignal.timeout(5000),
      });
      assert.equal(rP.status, 200);
      await rP.text();

      const rSuffix = await fetch(`${base}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Client-Id": "harness" },
        body: JSON.stringify({ model: "judge:interactive", stream: false, messages: [{ role: "user", content: "strict" }] }),
        signal: AbortSignal.timeout(5000),
      });
      assert.equal(rSuffix.status, 400);
      assert.equal(judgeReqs[0]!.body.model, "judge:interactive");
      assert.ok(sched.status().devices.every((d) => d.running.length === 0), "strict 400 must release lease");
      assert.equal(sched.status().devices.find((d) => d.device === "gpu0")!.lastChat?.key, "http:primary");

      const rBodyPrio = await fetch(`${base}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Client-Id": "harness" },
        body: JSON.stringify({ model: "judge", priority: "interactive", stream: false, messages: [{ role: "user", content: "body-prio" }] }),
        signal: AbortSignal.timeout(5000),
      });
      assert.equal(rBodyPrio.status, 200);
      assert.equal(judgeReqs[1]!.body.model, "judge");
      assert.equal(judgeReqs[1]!.body.priority, "interactive");
      assert.equal(sched.status().devices.find((d) => d.device === "gpu0")!.lastChat?.key, "http:primary");
    });

    // 2. Literal published "judge:interactive" alias wins over suffix parsing and runs as exact chat binding.
    await withChangeCHttpFixture({ literalSuffixAlias: true }, async ({ base, sched, permissiveReqs }) => {
      const rLit = await fetch(`${base}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Client-Id": "harness" },
        body: JSON.stringify({ model: "judge:interactive", stream: false, messages: [{ role: "user", content: "exact" }] }),
        signal: AbortSignal.timeout(5000),
      });
      assert.equal(rLit.status, 200);
      assert.equal(permissiveReqs.length, 1);
      assert.equal(permissiveReqs[0]!.body.model, "judge:interactive");
      assert.equal(sched.status().devices.find((d) => d.device === "gpu0")!.lastChat?.key, "http:judge-literal");
    });
  });
});
