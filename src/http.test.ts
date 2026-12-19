import assert from "node:assert/strict";
import { chmodSync, mkdirSync, mkdtempSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { Audio } from "./audio.ts";
import { Blobs, sha256 } from "./blobs.ts";
import { loraKey, parseHostConfig } from "./config/loader.ts";
import type { EngineManager, Instance } from "./engines/adapter.ts";
import { LocalEngineManager } from "./engines/manager.ts";
import type { GpuProbe } from "./engines/nvidia.ts";
import { Gateway } from "./gateway.ts";
import { createHttpServer, guard, registryView } from "./http.ts";
import { Images } from "./images.ts";
import { noopLog } from "./log.ts";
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
