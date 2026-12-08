import assert from "node:assert/strict";
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { Blobs } from "../blobs.ts";
import { parseHostConfig } from "../config/loader.ts";
import { noopLog } from "../log.ts";
import { Store } from "../store.ts";
import { EngineHungError, ownsPid, StartError } from "./adapter.ts";
import { CliInputError } from "./cli.ts";
import { clientForRouter } from "./llama-router.ts";
import { LocalEngineManager } from "./manager.ts";
import type { GpuProbe } from "./nvidia.ts";
import { SdClient } from "./sd.ts";

// Never let ambient shell overrides hijack fake-engine subprocess tests into launching real GPU servers.
for (const k of Object.keys(process.env)) {
  if (
    k === "LLAMA_SERVER_BIN" ||
    k === "SD_SERVER_BIN" ||
    k.startsWith("MODEL_SERVICE_")
  )
    delete process.env[k];
}

const fakeProbe: GpuProbe = {
  snapshot: async () =>
    new Map([
      ["GPU-0", { uuid: "GPU-0", usedMiB: 100, totalMiB: 24576, apps: [] }],
    ]),
};

function makeExecutableScript(
  dir: string,
  name: string,
  jsBody: string,
): string {
  const path = join(dir, name);
  writeFileSync(path, `#!${process.execPath}\n${jsBody}\n`, "utf8");
  chmodSync(path, 0o755);
  return path;
}

describe("engine adapters (real local subprocesses)", () => {
  it("llama adapter verifies /props & /slots, honors persist:none vs skipIfClean, and evicts over maxMiB", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-llama-test-"));
    try {
      const modelFile = join(tmp, "model.gguf");
      writeFileSync(modelFile, "fake-gguf");
      const recipesDir = join(tmp, "recipes");
      mkdirSync(join(recipesDir, "llm"), { recursive: true });
      writeFileSync(
        join(recipesDir, "llm/test.json"),
        JSON.stringify({
          adapter: "llama",
          binary: "llama",
          name: "TestLlama",
          files: { model: modelFile },
          context: 4096,
          ctxCheckpoints: 2,
          args: [],
        }),
      );

      // Stub llama-server: parses --port, --api-key, -m, -c, -np, --slot-save-path
      const stubBin = makeExecutableScript(
        tmp,
        "fake-llama",
        `
        const http = require("node:http");
        const fs = require("node:fs");
        const path = require("node:path");
        const args = process.argv.slice(2);
        const arg = (k) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : undefined; };
        const port = Number(arg("--port"));
        const apiKey = arg("--api-key");
        const model = process.env.BAD_MODEL || arg("-m");
        const ctx = Number(arg("-c"));
        const np = Number(process.env.BAD_SLOTS || arg("-np"));
        const slotDir = arg("--slot-save-path");
        let saveCount = 0;
        const srv = http.createServer((req, res) => {
          if (req.headers.authorization !== "Bearer " + apiKey) { res.writeHead(401); return res.end(); }
          if (req.url === "/health") { res.writeHead(200); return res.end("ok"); }
          if (req.url === "/props") {
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify({ model_path: model, n_ctx_train: 8192, saveCount, hasSlotDir: !!slotDir }));
          }
          if (req.url === "/slots") {
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify(Array.from({ length: np }, (_, id) => ({ id, n_ctx: ctx }))));
          }
          if (req.url.startsWith("/slots/0?action=")) {
            const chunks = [];
            req.on("data", (c) => chunks.push(c));
            req.on("end", () => {
              const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
              if (req.url.includes("action=save")) {
                saveCount++;
                fs.writeFileSync(path.join(slotDir, body.filename), Buffer.alloc(600 * 1024, 1));
                res.writeHead(200, { "Content-Type": "application/json" });
                return res.end(JSON.stringify({ n_saved: 1234 }));
              }
              if (req.url.includes("action=restore")) {
                const ok = fs.existsSync(path.join(slotDir, body.filename));
                res.writeHead(ok ? 200 : 404, { "Content-Type": "application/json" });
                return res.end(JSON.stringify({ n_restored: ok ? 1234 : 0 }));
              }
            });
            return;
          }
          res.writeHead(404); res.end();
        });
        srv.listen(port, "127.0.0.1");
        `,
      );

      const host = {
        schemaVersion: 2,
        dataRoot: join(tmp, "data"),
        modelsDir: join(tmp, "models"),
        recipeDirs: [recipesDir],
        slots: { dir: join(tmp, "slots"), maxMiB: 1 },
        binaries: { llama: stubBin },
        isolation: { mode: "direct" },
        devices: { gpu0: { kind: "gpu", uuid: "GPU-0", reserveMiB: 512 } },
        enable: {
          main: {
            recipe: "llm/test",
            devices: ["gpu0"],
            slots: {
              count: 2,
              window: "shared",
              sideReserve: 1024,
              routing: "tools-on-0",
              persist: { slot: 0, skipIfClean: true },
            },
          },
          ephemeral: {
            recipe: "llm/test",
            devices: ["gpu0"],
            slots: { count: 1, persist: "none" },
          },
          broken: {
            recipe: "llm/test",
            devices: ["gpu0"],
            env: { BAD_SLOTS: "5" },
          },
        },
      };

      const cfg = parseHostConfig(host, join(tmp, "host.json"), {
        rootDir: tmp,
      });
      const store = new Store(cfg.dataRoot);
      const blobs = new Blobs(cfg.dataRoot);
      const mgr = new LocalEngineManager(cfg, store, blobs, fakeProbe, noopLog);

      // 1. Ephemeral (1-slot, persist:none) starts with no --slot-save-path and skips save/restore
      const eph = await mgr.start("llama:ephemeral");
      const ephProps = (await (
        await fetch(`${eph.baseUrl}/props`, { headers: eph.headers })
      ).json()) as { hasSlotDir: boolean };
      assert.equal(ephProps.hasSlotDir, false);
      assert.deepEqual(await mgr.saveState(eph), { tokens: 0, skipped: true });
      assert.equal(await mgr.restoreState(eph), 0);
      await mgr.stop(eph);

      // 2. Main (2-slot, persist.slot=0, skipIfClean=true) saves when dirty, skips when clean, evicts older slot files over maxMiB
      mkdirSync(cfg.slots.dir, { recursive: true });
      const oldOther = join(cfg.slots.dir, "other-0000000000000000-slot0.bin");
      writeFileSync(oldOther, Buffer.alloc(700 * 1024, 2)); // 700 KB + 600 KB = 1.3 MB > 1 MiB maxMiB

      const main = await mgr.start("llama:main");
      main.dirtySlots!.add(0);
      const s1 = await mgr.saveState(main);
      assert.deepEqual(s1, { tokens: 1234 });
      assert.equal(
        existsSync(oldOther),
        false,
        "older slot file should be evicted to stay within maxMiB",
      );

      // Second save while clean -> skipped!
      const s2 = await mgr.saveState(main);
      assert.deepEqual(s2, { tokens: 0, skipped: true });
      const propsAfter = (await (
        await fetch(`${main.baseUrl}/props`, { headers: main.headers })
      ).json()) as { saveCount: number };
      assert.equal(propsAfter.saveCount, 1);

      await mgr.stop(main);

      // Restart restores from fingerprinted slot file
      const main2 = await mgr.start("llama:main");
      assert.equal(await mgr.restoreState(main2), 1234);
      await mgr.stop(main2);

      // 3. Mismatched slot count fails verification and drops engine record
      await assert.rejects(() => mgr.start("llama:broken"), StartError);
      assert.equal(store.engines().length, 0);

      store.close();
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("llama-router adapter loads pinned models on start and swaps swap-models without evicting pinned ones", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-router-test-"));
    try {
      const m1 = join(tmp, "audio.gguf");
      const m2 = join(tmp, "pe1.gguf");
      const m3 = join(tmp, "pe2.gguf");
      for (const f of [m1, m2, m3]) writeFileSync(f, "weights");
      const recipesDir = join(tmp, "recipes");
      mkdirSync(join(recipesDir, "m"), { recursive: true });
      writeFileSync(
        join(recipesDir, "m/audio.json"),
        JSON.stringify({
          adapter: "llama-router-model",
          files: { model: m1 },
          ctxSize: 4096,
          capabilities: { stt: { maxSeconds: 60 } },
        }),
      );
      writeFileSync(
        join(recipesDir, "m/pe1.json"),
        JSON.stringify({
          adapter: "llama",
          binary: "llama",
          files: { model: m2 },
          context: 4096,
        }),
      );
      writeFileSync(
        join(recipesDir, "m/pe2.json"),
        JSON.stringify({
          adapter: "llama",
          binary: "llama",
          files: { model: m3 },
          context: 4096,
        }),
      );

      const stubBin = makeExecutableScript(
        tmp,
        "fake-router",
        `
        const http = require("node:http");
        const fs = require("node:fs");
        const args = process.argv.slice(2);
        const arg = (k) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : undefined; };
        const port = Number(arg("--port"));
        const apiKey = arg("--api-key");
        const ini = fs.readFileSync(arg("--models-preset"), "utf8");
        const states = {};
        for (const m of ini.matchAll(/^\\[([^\\]*][^\\]]*)\\]$/gm)) states[m[1]] = "unloaded";
        const srv = http.createServer((req, res) => {
          if (req.headers.authorization !== "Bearer " + apiKey) { res.writeHead(401); return res.end(); }
          if (req.url === "/health") { res.writeHead(200); return res.end("ok"); }
          if (req.url === "/models") {
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify({ data: Object.entries(states).map(([id, value]) => ({ id, status: { value } })) }));
          }
          const chunks = [];
          req.on("data", (c) => chunks.push(c));
          req.on("end", () => {
            const { model } = JSON.parse(Buffer.concat(chunks).toString("utf8"));
            if (req.url === "/models/load") states[model] = "loaded";
            if (req.url === "/models/unload") states[model] = "unloaded";
            res.writeHead(200, { "Content-Type": "application/json" });
            res.end(JSON.stringify({ ok: true }));
          });
        });
        srv.listen(port, "127.0.0.1");
        `,
      );

      const cfg = parseHostConfig(
        {
          schemaVersion: 2,
          dataRoot: join(tmp, "data"),
          modelsDir: join(tmp, "models"),
          recipeDirs: [recipesDir],
          binaries: { llama: stubBin },
          isolation: { mode: "direct" },
          devices: { gpu1: { kind: "gpu", uuid: "GPU-1", reserveMiB: 512 } },
          runtimes: {
            aux1: {
              adapter: "llama-router",
              binary: "llama",
              devices: ["gpu1"],
            },
          },
          enable: {
            audio: { recipe: "m/audio", runtime: "aux1", residency: "pinned" },
            pe1: { recipe: "m/pe1", runtime: "aux1", residency: "swap" },
            pe2: { recipe: "m/pe2", runtime: "aux1", residency: "swap" },
          },
        },
        join(tmp, "host.json"),
        { rootDir: tmp },
      );

      const store = new Store(cfg.dataRoot);
      const blobs = new Blobs(cfg.dataRoot);
      const mgr = new LocalEngineManager(cfg, store, blobs, fakeProbe, noopLog);

      const inst = await mgr.start("runtime:aux1");
      const client = clientForRouter(cfg, inst);
      assert.deepEqual(await client.states(), {
        audio: "loaded",
        pe1: "unloaded",
        pe2: "unloaded",
      });

      await client.ensure("pe1");
      assert.deepEqual(await client.states(), {
        audio: "loaded",
        pe1: "loaded",
        pe2: "unloaded",
      });

      // Swapping to pe2 unloads pe1 while keeping pinned audio loaded
      await client.ensure("pe2");
      assert.deepEqual(await client.states(), {
        audio: "loaded",
        pe1: "unloaded",
        pe2: "loaded",
      });

      await mgr.unloadModel(inst, "pe2");
      assert.deepEqual(await client.states(), {
        audio: "loaded",
        pe1: "unloaded",
        pe2: "unloaded",
      });

      await mgr.stop(inst);
      store.close();
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("sd adapter verifies generation_model_selection, completes jobs, and detects hung cancels", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-sd-test-"));
    try {
      const stubBin = makeExecutableScript(
        tmp,
        "fake-sd",
        `
        const http = require("node:http");
        const args = process.argv.slice(2);
        const port = Number(args[args.indexOf("--listen-port") + 1]);
        const jobs = new Map();
        let next = 1;
        const srv = http.createServer((req, res) => {
          if (req.url === "/sdcpp/v1/models/status") { res.writeHead(200); return res.end("{}"); }
          if (req.url === "/sdcpp/v1/capabilities") {
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify({ generation_model_selection: process.env.NO_CAPS !== "1" }));
          }
          if (req.method === "POST" && req.url === "/sdcpp/v1/img_gen") {
            const chunks = [];
            req.on("data", (c) => chunks.push(c));
            req.on("end", () => {
              const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
              const id = "j" + next++;
              jobs.set(id, body.prompt === "hang"
                ? { id, status: "generating", result: null, error: null }
                : { id, status: "completed", result: { images: [{ index: 0, b64_json: Buffer.from("png").toString("base64") }] }, error: null });
              res.writeHead(200, { "Content-Type": "application/json" });
              res.end(JSON.stringify({ id }));
            });
            return;
          }
          const jm = /^\\/sdcpp\\/v1\\/jobs\\/([^/]+)(\\/cancel)?$/.exec(req.url);
          if (jm) {
            if (jm[2]) { res.writeHead(200); return res.end("{}"); } // ignores cancel for hang test
            res.writeHead(200, { "Content-Type": "application/json" });
            return res.end(JSON.stringify(jobs.get(jm[1])));
          }
          res.writeHead(404); res.end();
        });
        srv.listen(port, "127.0.0.1");
        `,
      );

      const cfg = parseHostConfig(
        {
          schemaVersion: 2,
          dataRoot: join(tmp, "data"),
          modelsDir: join(tmp, "models"),
          recipeDirs: [join(tmp, "recipes")],
          binaries: { sd: stubBin },
          isolation: { mode: "direct" },
          devices: { gpu0: { kind: "gpu", uuid: "GPU-0", reserveMiB: 512 } },
          runtimes: {
            "sd-ok": {
              adapter: "sd",
              binary: "sd",
              devices: ["gpu0"],
              backend: "cuda0",
            },
            "sd-old": {
              adapter: "sd",
              binary: "sd",
              devices: ["gpu0"],
              backend: "cuda0",
              env: { NO_CAPS: "1" },
            },
          },
        },
        join(tmp, "host.json"),
        { rootDir: tmp },
      );

      const store = new Store(cfg.dataRoot);
      const blobs = new Blobs(cfg.dataRoot);
      const mgr = new LocalEngineManager(cfg, store, blobs, fakeProbe, noopLog);

      await assert.rejects(() => mgr.start("runtime:sd-old"), StartError);

      const inst = await mgr.start("runtime:sd-ok");
      const sd = new SdClient(inst.baseUrl);
      const { id } = await sd.submit({ prompt: "a fox" });
      const done = await sd.wait(id, Date.now() + 5000, 500, 20);
      assert.equal(done.status, "completed");
      assert.equal(
        Buffer.from(done.result!.images![0]!.b64_json, "base64").toString(
          "utf8",
        ),
        "png",
      );

      const hung = await sd.submit({ prompt: "hang" });
      await assert.rejects(
        () => sd.wait(hung.id, Date.now() + 40, 80, 20),
        EngineHungError,
      );

      await mgr.stop(inst);
      store.close();
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("http and cli adapters run real processes, pass blob paths directly, clean work dirs, and enforce timeouts", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-http-cli-test-"));
    try {
      const weights = join(tmp, "weights.bin");
      writeFileSync(weights, "w");
      const recipesDir = join(tmp, "recipes");
      mkdirSync(join(recipesDir, "custom"), { recursive: true });

      const httpBin = makeExecutableScript(
        tmp,
        "fake-http",
        `
        const http = require("node:http");
        const args = process.argv.slice(2);
        const port = Number(args[args.indexOf("--port") + 1]);
        const model = args[args.indexOf("--model") + 1];
        http.createServer((req, res) => {
          if (req.url === "/readyz") { res.writeHead(200); return res.end(model); }
          res.writeHead(404); res.end();
        }).listen(port, "127.0.0.1");
        `,
      );

      const cliBin = makeExecutableScript(
        tmp,
        "fake-cli",
        `
        const fs = require("node:fs");
        const args = process.argv.slice(2);
        const inp = args[args.indexOf("-i") + 1];
        const out = args[args.indexOf("-o") + 1];
        const meta = args[args.indexOf("-j") + 1];
        const scale = Number(args[args.indexOf("-s") + 1]);
        if (scale === 99) { setTimeout(() => {}, 60000); return; }
        const data = fs.readFileSync(inp);
        fs.writeFileSync(out, Buffer.concat([data, Buffer.from(":x" + scale)]));
        fs.writeFileSync(meta, JSON.stringify({ scale, inBytes: data.length }));
        `,
      );

      writeFileSync(
        join(recipesDir, "custom/http.json"),
        JSON.stringify({
          adapter: "http",
          binary: "fake-http",
          files: { model: weights },
          command: ["--model", "{file:model}", "--port", "{port}"],
          health: { path: "/readyz", expectStatus: 200, timeoutMs: 5000 },
          protocols: ["upstream"],
        }),
      );

      writeFileSync(
        join(recipesDir, "custom/cli.json"),
        JSON.stringify({
          adapter: "cli",
          binary: "fake-cli",
          files: { weights },
          inputs: {
            image: { kind: "blob", required: true },
            scale: { kind: "integer", enum: [2, 4, 99], default: 4 },
          },
          outputs: {
            image: { kind: "blob", path: "{work}/out.bin" },
            meta: { kind: "json", path: "{work}/meta.json" },
          },
          command: [
            "-i",
            "{input:image}",
            "-o",
            "{work}/out.bin",
            "-j",
            "{work}/meta.json",
            "-s",
            "{input:scale}",
          ],
          timeoutMs: 300,
        }),
      );

      const cfg = parseHostConfig(
        {
          schemaVersion: 2,
          dataRoot: join(tmp, "data"),
          modelsDir: join(tmp, "models"),
          recipeDirs: [recipesDir],
          binaries: { "fake-http": httpBin, "fake-cli": cliBin },
          isolation: { mode: "direct" },
          devices: { gpu0: { kind: "gpu", uuid: "GPU-0", reserveMiB: 512 } },
          enable: {
            svc: { recipe: "custom/http", devices: ["gpu0"] },
            upscale: { recipe: "custom/cli", devices: ["gpu0"] },
          },
        },
        join(tmp, "host.json"),
        { rootDir: tmp },
      );

      const store = new Store(cfg.dataRoot);
      const blobs = new Blobs(cfg.dataRoot);
      const mgr = new LocalEngineManager(cfg, store, blobs, fakeProbe, noopLog);

      // HTTP adapter
      const h = await mgr.start("http:svc");
      const readyText = await (await fetch(`${h.baseUrl}/readyz`)).text();
      assert.equal(readyText, weights);
      await mgr.stop(h);

      // CLI adapter: input validation
      await assert.rejects(() => mgr.runCli("upscale", {}), CliInputError);
      const inSha = blobs.put(Buffer.from("hello-pixels"));
      await assert.rejects(
        () => mgr.runCli("upscale", { image: inSha, scale: 3 }),
        CliInputError,
      );

      // CLI adapter: real blob-in -> blob-out + json-out, work dir cleaned up
      const res = await mgr.runCli("upscale", { image: inSha, scale: 2 });
      assert.equal(res.outputs.image!.kind, "blob");
      const outSha = (res.outputs.image as { kind: "blob"; sha: string }).sha;
      assert.equal(blobs.read(outSha).toString("utf8"), "hello-pixels:x2");
      assert.deepEqual(res.outputs.meta, {
        kind: "json",
        value: { scale: 2, inBytes: 12 },
      });
      assert.deepEqual(readdirSync(join(cfg.dataRoot, "work")), []);

      // CLI adapter: timeout kills hanging process cleanly and cleans work dir
      await assert.rejects(
        () => mgr.runCli("upscale", { image: inSha, scale: 99 }),
        /exceeded timeout/,
      );
      assert.deepEqual(readdirSync(join(cfg.dataRoot, "work")), []);
      assert.equal(store.engines().length, 0);

      store.close();
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});

describe("GPU process attribution", () => {
  it("matches direct launches by process group and scopes or containers by cgroup path", () => {
    const procs: Record<number, { pgid: number; cgroup: string }> = {
      10: {
        pgid: 10,
        cgroup: "0::/user.slice/user-1000.slice/session-2.scope\n",
      },
      20: {
        pgid: 20,
        cgroup:
          "0::/user.slice/user-1000.slice/user@1000.service/app.slice/model-service-gpu0-llama-qwen-abc123.scope\n",
      },
      30: {
        pgid: 30,
        cgroup:
          "0::/system.slice/docker-0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef.scope\n",
      },
      31: {
        pgid: 31,
        cgroup:
          "12:memory:/docker/0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n",
      },
      40: {
        pgid: 40,
        cgroup:
          "0::/user.slice/user-1000.slice/user@1000.service/user.slice/libpod-fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210.scope/container\n",
      },
      41: {
        pgid: 41,
        cgroup:
          "0::/user.slice/libpod-fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210/container\n",
      },
    };
    const read = {
      pgidOf: (pid: number) => procs[pid]?.pgid ?? null,
      cgroupOf: (pid: number) => procs[pid]?.cgroup ?? null,
    };
    const dockerId =
      "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    assert.equal(ownsPid({ kind: "pgid", pgid: 10 }, 10, read), true);
    assert.equal(ownsPid({ kind: "pgid", pgid: 10 }, 20, read), false);
    assert.equal(
      ownsPid({ kind: "pgid", pgid: 10 }, 99, read),
      true,
      "a vanished pid cannot block the device",
    );
    assert.equal(
      ownsPid(null, 10, read),
      false,
      "without an own engine every live GPU process is foreign",
    );
    assert.equal(
      ownsPid(null, 99, read),
      true,
      "a vanished pid is not treated as foreign during checkFree",
    );

    const scope = {
      kind: "cgroup",
      needle: "model-service-gpu0-llama-qwen-abc123.scope",
    } as const;
    assert.equal(ownsPid(scope, 20, read), true);
    assert.equal(ownsPid(scope, 10, read), false);

    const docker = { kind: "cgroup", needle: dockerId } as const;
    assert.equal(ownsPid(docker, 30, read), true, "systemd cgroup driver");
    assert.equal(ownsPid(docker, 31, read), true, "cgroupfs driver");
    assert.equal(ownsPid(docker, 40, read), false, "another container");
    assert.equal(ownsPid(docker, 20, read), false);
    const podman = {
      kind: "cgroup",
      needle:
        "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210",
    } as const;
    assert.equal(ownsPid(podman, 40, read), true, "podman systemd cgroup");
    assert.equal(ownsPid(podman, 41, read), true, "podman cgroupfs without .scope");
  });
});
