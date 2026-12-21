import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { loraPlan, modelPlan } from "../models/index.ts";
import {
  advertisedContext,
  canServeChat,
  canServeEmbeddings,
  canServeImages,
  canServeStt,
  canServeTts,
  checkAvailability,
  ConfigError,
  configDiagnostics,
  cpuOverlaps,
  expandCommand,
  listRecipeTemplates,
  iniLinesFromArgs,
  llamaArgs,
  loadConfig,
  loraKey,
  parseHostConfig,
  resolveUpstreamTarget,
  routerIni,
  validateLoraSelection,
  routerLanes,
  sdArgs,
  slotFingerprint,
} from "./loader.ts";
import { repoRoot } from "./paths.ts";
import type { EnabledCli, EnabledHttp, EnabledLlama, EnabledLlamaRouterModel, EnabledSdRecipe, SdRuntimeSpec } from "./types.ts";

function baseHost() {
  return {
    schemaVersion: 2,
    dataRoot: "data/test",
    modelsDir: "models",
    recipeDirs: ["recipes"],
    binaries: { llama: "/usr/bin/llama-server", sd: "/usr/bin/sd-server", "whisper-server": "/usr/bin/whisper-server", realesrgan: "/usr/bin/realesrgan" },
    devices: {
      gpu0: { kind: "gpu", uuid: "0", reserveMiB: 512, home: "qwen3.8" },
      cpu: { kind: "cpu", reserveMiB: 8192, cpus: "12-19", home: "audio-cpu" },
    },
    runtimes: {
      "sd-main": { adapter: "sd", binary: "sd", devices: ["gpu0"], backend: "cuda0" },
      "audio-cpu": { adapter: "llama-router", binary: "llama", devices: ["cpu"] },
    },
    enable: {
      "qwen3.8": {
        recipe: "llm/qwen3.8-27b",
        devices: ["gpu0"],
        slots: { count: 2, window: "shared", sideReserve: 16384, routing: "tools-on-0", persist: { slot: 0, skipIfClean: true } },
      },
      "qwen-image-21": { recipe: "sd/qwen-image-21", runtime: "sd-main" },
      lfm3: { recipe: "audio/lfm3-audio", runtime: "audio-cpu", residency: "pinned" },
    },
    endpoints: {
      openai: { chat: { "qwen3.8-27b": "qwen3.8" }, stt: { lfm3: "lfm3" }, tts: { lfm3: "lfm3" } },
      upstream: { sd: "sd-main" },
      roles: { judge: "qwen3.8" },
    },
  };
}

describe("v2 config loader", () => {
  it("loads the shipped config/host.json and all shipped recipe templates cleanly", () => {
    const cfg = loadConfig(join(repoRoot, "config/host.json"));
    assert.equal(cfg.schemaVersion, 2);
    assert.deepEqual(Object.keys(cfg.enabled).sort(), ["lfm3", "qwen-image-21", "qwen-image-21-turbo", "qwen3.8"]);
    const qwen = cfg.enabled["qwen3.8"] as EnabledLlama;
    assert.equal(qwen.slots.count, 2);
    assert.equal(advertisedContext(qwen), 65536 - 16384);
    assert.deepEqual(qwen.slots.persist, { slot: 0, skipIfClean: true });

    const templates = listRecipeTemplates(cfg.recipeDirs).map((t) => t.id);
    assert.ok(templates.includes("llm/qwen3.8-27b"));
    assert.ok(templates.includes("pe/qwen-vl-8b"));
    assert.ok(templates.includes("sd/qwen-image-21"));
    assert.ok(templates.includes("audio/lfm3-audio"));
    assert.ok(templates.includes("http/whisper-server.example"));
    assert.ok(templates.includes("cli/realesrgan-x4.example"));
  });

  it("places PE on gpu0 via first-configured on a 1-GPU host, and on gpu1 when gpu1 exists", () => {
    const h1 = baseHost() as Record<string, unknown>;
    (h1.enable as Record<string, unknown>)["pe-qwen"] = {
      recipe: "pe/qwen-vl-8b",
      devices: ["gpu1", "gpu0"],
      devicePolicy: "first-configured",
    };
    const cfg1 = parseHostConfig(h1, "host1.json", { rootDir: repoRoot });
    const pe1 = cfg1.enabled["pe-qwen"] as EnabledLlama;
    assert.equal(pe1.adapter, "llama");
    assert.deepEqual(pe1.devices, ["gpu0"]);
    assert.equal(pe1.slots.count, 1);
    assert.equal(pe1.slots.persist, "none");
    // 1-slot non-persistent llama-server omits -kvu and --slot-save-path
    const args1 = llamaArgs(pe1, "/dev/shm/slots");
    assert.ok(!args1.includes("-kvu"));
    assert.ok(!args1.includes("--slot-save-path"));

    const h2 = baseHost() as Record<string, unknown>;
    (h2.devices as Record<string, unknown>).gpu1 = { kind: "gpu", uuid: "1", reserveMiB: 512 };
    (h2.enable as Record<string, unknown>)["pe-qwen"] = {
      recipe: "pe/qwen-vl-8b",
      devices: ["gpu1", "gpu0"],
      devicePolicy: "first-configured",
    };
    const cfg2 = parseHostConfig(h2, "host2.json", { rootDir: repoRoot });
    assert.deepEqual((cfg2.enabled["pe-qwen"] as EnabledLlama).devices, ["gpu1"]);
  });

  it("allows attaching a llama PE recipe to a llama-router runtime on gpu1", () => {
    const h = baseHost() as Record<string, unknown>;
    (h.devices as Record<string, unknown>).gpu1 = { kind: "gpu", uuid: "1", reserveMiB: 512, home: "aux-gpu1" };
    (h.runtimes as Record<string, unknown>)["aux-gpu1"] = { adapter: "llama-router", binary: "llama", devices: ["gpu1"] };
    (h.enable as Record<string, unknown>).lfm3 = { recipe: "audio/lfm3-audio", runtime: "aux-gpu1", residency: "pinned" };
    (h.enable as Record<string, unknown>)["pe-qwen"] = { recipe: "pe/qwen-vl-8b", runtime: "aux-gpu1", residency: "swap" };
    const cfg = parseHostConfig(h, "host-2gpu.json", { rootDir: repoRoot });
    const pe = cfg.enabled["pe-qwen"] as EnabledLlamaRouterModel;
    assert.equal(pe.adapter, "llama-router-model");
    assert.equal(pe.runtime, "aux-gpu1");
    assert.equal(pe.residency, "swap");
    assert.deepEqual(routerLanes(cfg, "aux-gpu1"), ["swap", "lfm3"]);
    const ini = routerIni(cfg, "aux-gpu1");
    assert.match(ini, /n-gpu-layers = 99/);
    assert.match(ini, /\[pe-qwen\]/);
    assert.match(ini, /\[lfm3\]/);
    // The recipe's args (["-ngl", "99", "--jinja"]) become per-model preset keys instead of being dropped.
    assert.deepEqual(pe.args, ["-ngl", "99", "--jinja"]);
    assert.match(ini, /\[pe-qwen\]\n(.*\n)*?ngl = 99\njinja = true/);
  });

  it("refuses env/thinking on a llama recipe attached to a router and translates args into preset keys", () => {
    const withRouter = (entry: Record<string, unknown>) => {
      const h = baseHost() as Record<string, unknown>;
      (h.devices as Record<string, unknown>).gpu1 = { kind: "gpu", uuid: "1", reserveMiB: 512, home: "aux-gpu1" };
      (h.runtimes as Record<string, unknown>)["aux-gpu1"] = { adapter: "llama-router", binary: "llama", devices: ["gpu1"] };
      (h.enable as Record<string, unknown>)["pe-qwen"] = { recipe: "pe/qwen-vl-8b", runtime: "aux-gpu1", ...entry };
      return parseHostConfig(h, "host-2gpu.json", { rootDir: repoRoot });
    };
    assert.throws(() => withRouter({ env: { X: "1" } }), /enable\.pe-qwen\.env: not supported/);
    assert.throws(() => withRouter({ thinking: { budgetTokens: 1, budgetMessage: "x" } }), /enable\.pe-qwen\.thinking: not supported/);
    assert.throws(() => withRouter({ args: ["--port", "1"] }), /owned by model-service/);
    assert.throws(() => iniLinesFromArgs(["99"], "x"), /not a flag/);
    assert.throws(() => withRouter({ args: ["--chat-template", "a;b"] }), /may not contain/);
    const cfg = withRouter({ args: ["--seed", "-1", "--flash-attn", "on", "--no-mmap"] });
    const ini = routerIni(cfg, "aux-gpu1");
    assert.match(ini, /seed = -1\nflash-attn = on\nno-mmap = true/);
    assert.deepEqual(iniLinesFromArgs(["-t", "8", "--verbose"], "x"), ["t = 8", "verbose = true"]);
  });

  it("wires embeddings: llama flag adds --embeddings and drops chat, router capability writes the preset key", () => {
    const h = baseHost() as Record<string, unknown>;
    (h.devices as Record<string, unknown>).gpu1 = { kind: "gpu", uuid: "1", reserveMiB: 512, home: "aux-gpu1" };
    (h.runtimes as Record<string, unknown>)["aux-gpu1"] = { adapter: "llama-router", binary: "llama", devices: ["gpu1"] };
    (h.enable as Record<string, unknown>)["embed-solo"] = { recipe: "pe/qwen-vl-8b", devices: ["gpu1"], embeddings: true };
    (h.enable as Record<string, unknown>)["embed-router"] = {
      recipe: "pe/qwen-vl-8b", runtime: "aux-gpu1", capabilities: { chat: false, embeddings: true },
    };
    (h.endpoints as Record<string, Record<string, unknown>>).openai!.embeddings = { solo: "embed-solo", router: "embed-router" };
    const cfg = parseHostConfig(h, "embed.json", { rootDir: repoRoot });
    const solo = cfg.enabled["embed-solo"] as EnabledLlama;
    assert.equal(solo.embeddings, true);
    assert.ok(llamaArgs(solo, "/tmp/slots").includes("--embeddings"));
    assert.equal(canServeChat(solo), false);
    assert.equal(canServeEmbeddings(solo), true);
    const router = cfg.enabled["embed-router"] as EnabledLlamaRouterModel;
    assert.equal(canServeChat(router), false);
    assert.equal(canServeEmbeddings(router), true);
    assert.match(routerIni(cfg, "aux-gpu1"), /\[embed-router\]\n(.*\n)*?embeddings = true/);
    // An embeddings entry cannot be published as chat.
    (h.endpoints as Record<string, Record<string, unknown>>).openai!.chat = { ...(h.endpoints as Record<string, Record<string, unknown>>).openai!.chat as object, e: "embed-solo" };
    assert.throws(() => parseHostConfig(h, "embed.json", { rootDir: repoRoot }), /endpoints\.openai\.chat\.e/);
    // The flag is owned: a recipe/enable may not pass it by hand.
    const byHand = baseHost() as Record<string, unknown>;
    (byHand.enable as Record<string, unknown>)["qwen3.8"] = { recipe: "llm/qwen3.8-27b", devices: ["gpu0"], args: ["--embeddings"], slots: { count: 2, routing: "tools-on-0" } };
    assert.throws(() => parseHostConfig(byHand, "embed.json", { rootDir: repoRoot }), /owned by model-service/);
  });

  it("carries description/tags from recipe with enable override and reports non-fatal diagnostics", () => {
    const h = baseHost() as Record<string, unknown>;
    (h.enable as Record<string, unknown>)["qwen3.8"] = {
      ...(h.enable as Record<string, Record<string, unknown>>)["qwen3.8"],
      description: "General coding model", tags: ["general", "code", "code"],
    };
    (h.enable as Record<string, unknown>)["qwen-image-21"] = { recipe: "sd/qwen-image-21", runtime: "sd-main", tags: ["t2i"] };
    const cfg = parseHostConfig(h, "meta.json", { rootDir: repoRoot });
    assert.equal((cfg.enabled["qwen3.8"] as EnabledLlama).description, "General coding model");
    assert.deepEqual((cfg.enabled["qwen3.8"] as EnabledLlama).tags, ["general", "code"]);
    assert.deepEqual((cfg.enabled["qwen-image-21"] as EnabledSdRecipe).tags, ["t2i"]);
    assert.deepEqual((cfg.enabled.lfm3 as EnabledLlamaRouterModel).tags, []);
    assert.equal((cfg.enabled.lfm3 as EnabledLlamaRouterModel).description, undefined);
    assert.deepEqual(configDiagnostics(cfg), []);

    // Diagnostics: an unpublished chat-capable entry, a role whose target has no chat alias, and alias groups.
    const d = baseHost() as Record<string, unknown>;
    (d.enable as Record<string, unknown>)["pe-solo"] = { recipe: "pe/qwen-vl-8b", devices: ["gpu0"] };
    (d.enable as Record<string, unknown>)["pe-role"] = { recipe: "pe/qwen-vl-8b", devices: ["gpu0"] };
    d.endpoints = {
      openai: { chat: { "qwen3.8-27b": "qwen3.8", coder: "qwen3.8" }, stt: { lfm3: "lfm3" }, tts: { lfm3: "lfm3" } },
      upstream: { sd: "sd-main" },
      roles: { enhance: "pe-role" },
    };
    const diag = configDiagnostics(parseHostConfig(d, "diag.json", { rootDir: repoRoot }));
    assert.equal(diag.length, 3, diag.join("\n"));
    assert.match(diag[0]!, /"pe-solo" is chat-capable but has no endpoints\.openai\.chat binding/);
    assert.match(diag[1]!, /role "enhance" -> "pe-role" has no endpoints\.openai\.chat binding/);
    assert.match(diag[2]!, /"qwen3.8-27b", "coder" all resolve to "qwen3.8"/);
  });

  it("supports multi-device GPU+CPU claims with systemd-scope isolation and detects CPU core overlaps", () => {
    const h = baseHost() as Record<string, unknown>;
    (h.enable as Record<string, unknown>)["big-moe"] = {
      recipe: "llm/qwen3.8-27b",
      devices: ["gpu0", "cpu"],
      devicePolicy: "all",
      isolation: { mode: "systemd-scope", allowedCpus: "0-15", memoryHighMiB: 49152, memoryMaxMiB: 57344 },
      args: ["--n-cpu-moe", "24"],
    };
    const cfg = parseHostConfig(h, "moe.json", { rootDir: repoRoot });
    const moe = cfg.enabled["big-moe"] as EnabledLlama;
    assert.deepEqual(moe.devices, ["gpu0", "cpu"]);
    assert.equal(moe.isolation.mode, "systemd-scope");
    assert.equal(moe.isolation.memoryMaxMiB, 57344);
    // Explicitly claims "cpu", so no overlap warning against "cpu"
    assert.deepEqual(cpuOverlaps(cfg), []);

    // A GPU-only profile with --cpu-range overlapping cpu (12-19) DOES trigger a warning
    (h.enable as Record<string, unknown>)["qwen3.8"] = {
      recipe: "llm/qwen3.8-27b",
      devices: ["gpu0"],
      args: ["--cpu-range", "10-14"],
      slots: { count: 2, routing: "tools-on-0" },
    };
    const cfgOverlap = parseHostConfig(h, "overlap.json", { rootDir: repoRoot });
    assert.ok(cpuOverlaps(cfgOverlap).some((w) => w.includes("12,13,14")));
  });

  it("loads http and cli recipes and safely expands command templates", () => {
    const h = baseHost() as Record<string, unknown>;
    (h.enable as Record<string, unknown>).whisper = { recipe: "http/whisper-server.example", devices: ["cpu"] };
    (h.enable as Record<string, unknown>).upscale = { recipe: "cli/realesrgan-x4.example", devices: ["gpu0"] };
    (h.endpoints as Record<string, unknown>).upstream = { sd: "sd-main", whisper: "whisper" };
    const cfg = parseHostConfig(h, "all5.json", { rootDir: repoRoot });

    const http = cfg.enabled.whisper as EnabledHttp;
    const httpCmd = expandCommand(http.command, { port: 19999, dataRoot: cfg.dataRoot, files: http.files });
    assert.deepEqual(httpCmd, ["--model", http.files.model!.path, "--host", "127.0.0.1", "--port", "19999"]);

    const cli = cfg.enabled.upscale as EnabledCli;
    const cliCmd = expandCommand(cli.command, {
      work: "/tmp/work-1",
      dataRoot: cfg.dataRoot,
      files: cli.files,
      inputs: { image: "/data/blobs/ab/abcd", scale: "4" },
    });
    assert.deepEqual(cliCmd, ["-i", "/data/blobs/ab/abcd", "-o", "/tmp/work-1/out.png", "-s", "4", "-m", "/opt/models/local"]);
  });

  it("lets an http recipe declare the context and inputs its engine serves, and rejects bad declarations", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-http-meta-"));
    try {
      mkdirSync(join(tmp, "recipes/t"), { recursive: true });
      const recipe = join(tmp, "recipes/t/chat.json");
      const base = {
        adapter: "http",
        binary: "whisper-server",
        command: ["--port", "{port}"],
        health: { path: "/health", expectStatus: 200 },
        protocols: ["openai-chat"],
      };
      const load = () => {
        const h = baseHost() as Record<string, unknown>;
        h.recipeDirs = [join(tmp, "recipes"), "recipes"];
        (h.enable as Record<string, unknown>).chat = { recipe: "t/chat", devices: ["cpu"] };
        const eps = h.endpoints as { openai: { chat: Record<string, string> } };
        eps.openai.chat = { ...eps.openai.chat, chat: "chat" };
        return parseHostConfig(h, "http-meta.json", { rootDir: repoRoot }).enabled.chat as EnabledHttp;
      };

      writeFileSync(recipe, JSON.stringify(base));
      assert.equal("context" in load(), false, "an undeclared context stays unknown");
      assert.equal("input" in load(), false, "undeclared inputs stay unknown");

      writeFileSync(recipe, JSON.stringify({ ...base, context: 262144, input: ["text", "image"] }));
      assert.equal(load().context, 262144);
      assert.deepEqual(load().input, ["text", "image"]);

      writeFileSync(recipe, JSON.stringify({ ...base, context: 0 }));
      assert.throws(load, /recipe t\/chat\.context: expected an integer >= 512/);
      writeFileSync(recipe, JSON.stringify({ ...base, input: ["text", "video"] }));
      assert.throws(load, /recipe t\/chat\.input: only "text" and "image"/);
      writeFileSync(recipe, JSON.stringify({ ...base, input: [] }));
      assert.throws(load, /recipe t\/chat\.input: expected at least "text"/);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("rejects invalid schema versions, unknown keys, owned flags, bad slot configs, and missing container blocks", () => {
    assert.throws(() => parseHostConfig({ ...baseHost(), schemaVersion: 1 }, "bad.json", { rootDir: repoRoot }), ConfigError);
    assert.throws(() => parseHostConfig({ ...baseHost(), extraTypo: true }, "bad.json", { rootDir: repoRoot }), ConfigError);

    const ownedFlag = baseHost() as Record<string, unknown>;
    (ownedFlag.enable as Record<string, unknown>)["qwen3.8"] = {
      recipe: "llm/qwen3.8-27b",
      devices: ["gpu0"],
      args: ["--port", "9999"],
      slots: { count: 2, routing: "tools-on-0" },
    };
    assert.throws(() => parseHostConfig(ownedFlag, "bad.json", { rootDir: repoRoot }), /owned by model-service/);

    const badSlot = baseHost() as Record<string, unknown>;
    (badSlot.enable as Record<string, unknown>)["qwen3.8"] = {
      recipe: "llm/qwen3.8-27b",
      devices: ["gpu0"],
      slots: { count: 1, routing: "tools-on-0" },
    };
    assert.throws(() => parseHostConfig(badSlot, "bad.json", { rootDir: repoRoot }), /slots\.count >= 2/);

    const badContainer = baseHost() as Record<string, unknown>;
    badContainer.isolation = { mode: "container" };
    assert.throws(() => parseHostConfig(badContainer, "bad.json", { rootDir: repoRoot }), /isolation\.container/);
  });

  it("validates chat and embeddings endpoints and roles with one chat-capability predicate", () => {
    const withAux = () => {
      const h = baseHost() as Record<string, unknown>;
      (h.devices as Record<string, unknown>).gpu1 = { kind: "gpu", uuid: "1", reserveMiB: 512, home: "aux-gpu1" };
      (h.runtimes as Record<string, unknown>)["aux-gpu1"] = { adapter: "llama-router", binary: "llama", devices: ["gpu1"] };
      (h.enable as Record<string, unknown>)["pe-router"] = { recipe: "pe/qwen-vl-8b", runtime: "aux-gpu1", residency: "swap" };
      (h.enable as Record<string, unknown>)["pe-solo"] = { recipe: "pe/qwen-vl-8b", devices: ["gpu1"] };
      (h.enable as Record<string, unknown>).whisper = { recipe: "http/whisper-server.example", devices: ["cpu"] };
      return h;
    };
    const parse = (h: Record<string, unknown>) => parseHostConfig(h, "roles.json", { rootDir: repoRoot });
    const roles = (h: Record<string, unknown>, roles: Record<string, string>) => {
      (h.endpoints as Record<string, unknown>).roles = roles;
      return h;
    };
    const openai = (h: Record<string, unknown>, extra: Record<string, unknown>) => {
      const ep = h.endpoints as Record<string, Record<string, unknown>>;
      ep.openai = { ...ep.openai, ...extra };
      return h;
    };

    // Roles accept any chat-capable entry: a chat-capable router model and a 1-slot standalone llama.
    assert.ok(canServeChat(parse(roles(withAux(), { enhance: "pe-router", judge: "pe-solo" })).enabled["pe-router"]));
    // Roles reject entries that cannot serve chat.
    assert.throws(() => parse(roles(withAux(), { enhance: "qwen-image-21" })), /endpoints\.roles\.enhance.*chat-capable/);
    assert.throws(() => parse(roles(withAux(), { enhance: "lfm3" })), /endpoints\.roles\.enhance.*chat-capable/);
    assert.throws(() => parse(roles(withAux(), { enhance: "whisper" })), /endpoints\.roles\.enhance.*chat-capable/);
    assert.throws(() => parse(roles(withAux(), { enhance: "nope" })), /endpoints\.roles\.enhance.*chat-capable/);

    // endpoints.openai.chat applies the same rule: a chat:false router model is refused.
    assert.throws(() => parse(openai(withAux(), { chat: { "qwen3.8-27b": "qwen3.8", audio: "lfm3" } })), /endpoints\.openai\.chat\.audio/);
    assert.throws(() => parse(openai(withAux(), { chat: { stt: "whisper" } })), /endpoints\.openai\.chat\.stt/);
    parse(openai(withAux(), { chat: { "qwen3.8-27b": "qwen3.8", pe: "pe-router" } }));

    // endpoints.openai.embeddings requires the protocol on http entries and the embeddings flag on llama entries.
    assert.throws(() => parse(openai(withAux(), { embeddings: { stt: "whisper" } })), /endpoints\.openai\.embeddings\.stt/);
    assert.throws(() => parse(openai(withAux(), { embeddings: { img: "qwen-image-21" } })), /endpoints\.openai\.embeddings\.img/);
    assert.throws(() => parse(openai(withAux(), { embeddings: { embed: "pe-solo" } })), /endpoints\.openai\.embeddings\.embed/);
    assert.throws(() => parse(openai(withAux(), { embeddings: { embed: "pe-router" } })), /endpoints\.openai\.embeddings\.embed/);
  });

  it("checkAvailability marks only missing entries unavailable and keeps slotFingerprint sensitive to args", () => {
    const cfg = parseHostConfig(baseHost(), "avail.json", { rootDir: repoRoot });
    const qwen = cfg.enabled["qwen3.8"] as EnabledLlama;
    const sd = cfg.enabled["qwen-image-21"] as EnabledSdRecipe;
    const sdRt = cfg.runtimes["sd-main"] as SdRuntimeSpec;
    assert.ok(sdArgs(sdRt).includes("--auto-fit"));

    const existingFiles = new Set([qwen.model, qwen.mmproj!]);
    const avail = checkAvailability(cfg, {
      executable: (p) => p === qwen.binaryPath,
      file: (p) => existingFiles.has(p),
    });
    assert.equal(avail.has("qwen3.8"), false);
    assert.equal(avail.has("qwen-image-21"), true);
    assert.equal(avail.has("lfm3"), true);
    assert.ok(sd.models.diffusion_model!.startsWith("diffusion_models/"));

    const fp1 = slotFingerprint(qwen, llamaArgs(qwen, cfg.slots.dir));
    const fp2 = slotFingerprint(qwen, [...llamaArgs(qwen, cfg.slots.dir), "--flash-attn"]);
    assert.notEqual(fp1, fp2);
  });

  it("declares LoRA adapters per recipe: sd links under loras/, llama loads them at scale 0, requests pick by id", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-lora-"));
    try {
      const rdir = join(tmp, "recipes", "t");
      mkdirSync(rdir, { recursive: true });
      const sdRecipe = {
        adapter: "sd-recipe",
        sdRecipe: "demo",
        files: { diffusion_model: "hf://org/base/base.safetensors" },
        loras: {
          style: { file: "hf://org/loras/style.safetensors", strength: 0.8, description: "Painterly" },
          local: { file: join(tmp, "local.safetensors"), strength: -1 },
        },
      };
      const llamaRecipe = {
        adapter: "llama",
        files: { model: "hf://org/llm/model.gguf" },
        context: 4096,
        loras: { med: { file: "hf://org/adapters/med.gguf" }, law: { file: "hf://org/adapters/law.gguf", strength: 0.5 } },
      };
      writeFileSync(join(rdir, "sd.json"), JSON.stringify(sdRecipe));
      writeFileSync(join(rdir, "llm.json"), JSON.stringify(llamaRecipe));
      const host = () => {
        const h = baseHost() as Record<string, unknown>;
        h.recipeDirs = [join(tmp, "recipes"), "recipes"];
        (h.enable as Record<string, unknown>)["demo-sd"] = { recipe: "t/sd", runtime: "sd-main" };
        (h.enable as Record<string, unknown>)["llm-solo"] = { recipe: "t/llm", devices: ["gpu0"] };
        (h.enable as Record<string, unknown>)["llm-router"] = { recipe: "t/llm", runtime: "audio-cpu" };
        return h;
      };
      const cfg = parseHostConfig(host(), "lora.json", { rootDir: repoRoot });

      // sd: adapters resolve to loras/ link ids and never join `models`.
      const sd = cfg.enabled["demo-sd"] as EnabledSdRecipe;
      assert.deepEqual(Object.keys(sd.loras), ["style", "local"]);
      assert.equal(sd.loras.style!.modelId, "loras/org/loras/style.safetensors");
      assert.equal(sd.loras.local!.modelId, "loras/local/local.safetensors");
      assert.equal(sd.loras.style!.strength, 0.8);
      assert.equal(sd.loras.style!.description, "Painterly");
      assert.equal(Object.keys(sd.models).includes("lora"), false);

      // llama: every adapter is loaded at scale 0 in declaration order, standalone and in the router preset.
      const solo = cfg.enabled["llm-solo"] as EnabledLlama;
      const args = llamaArgs(solo, "/tmp/slots");
      const scaled = args[args.indexOf("--lora-scaled") + 1]!;
      assert.equal(scaled, `${solo.loras.med!.file.path}:0,${solo.loras.law!.file.path}:0`);
      assert.equal(solo.loras.med!.strength, 1);
      const router = cfg.enabled["llm-router"] as EnabledLlamaRouterModel;
      assert.match(routerIni(cfg, "audio-cpu"), new RegExp(`\\[llm-router\\]\\n(.*\\n)*?lora-scaled = ${router.loras.med!.file.path}:0,`));

      // Model plan: adapters are part of `models check` but a startup check can leave sd adapters out.
      const planIds = modelPlan(cfg, ["demo-sd"]).map((r) => r.path);
      assert.ok(planIds.includes(sd.loras.style!.file.path));
      assert.equal(modelPlan(cfg, ["demo-sd"], { loras: false }).some((r) => r.path === sd.loras.style!.file.path), false);
      const onlyStyle = loraPlan(cfg, "demo-sd", "style");
      assert.equal(onlyStyle.length, 1);
      assert.deepEqual(onlyStyle[0]!.links, [join((cfg.runtimes["sd-main"] as SdRuntimeSpec).modelDir, "loras/org/loras/style.safetensors")]);
      assert.ok(modelPlan(cfg, ["llm-solo"]).some((r) => r.path === solo.loras.law!.file.path));

      // Availability: a missing sd adapter disables only itself; a missing llama adapter blocks the entry.
      const have = new Set([sd.files.diffusion_model!.path, solo.model, sd.loras.local!.file.path, join((cfg.runtimes["sd-main"] as SdRuntimeSpec).modelDir, sd.models.diffusion_model!), join((cfg.runtimes["sd-main"] as SdRuntimeSpec).modelDir, "loras/local/local.safetensors")]);
      const avail = checkAvailability(cfg, { executable: () => true, file: (p) => have.has(p) });
      assert.equal(avail.has("demo-sd"), false);
      assert.match(avail.get(loraKey("demo-sd", "style"))!, /missing\/unreadable adapter file/);
      assert.equal(avail.has(loraKey("demo-sd", "local")), false);
      assert.match(avail.get("llm-solo")!, /adapter med/);

      // Request selection: ids map to declared adapters, defaults fill strengths, ranges differ per engine.
      assert.deepEqual(validateLoraSelection(sd, [{ id: "local" }, { id: "style", strength: 1.5 }], new Map()), [
        { id: "local", strength: -1 },
        { id: "style", strength: 1.5 },
      ]);
      assert.equal(validateLoraSelection(sd, [], new Map()), null);
      assert.equal(validateLoraSelection(sd, undefined, new Map()), null);
      assert.throws(() => validateLoraSelection(sd, [{ id: "nope" }], new Map()), /unknown adapter "nope"/);
      assert.throws(() => validateLoraSelection(sd, [{ id: "style" }, { id: "style" }], new Map()), /listed twice/);
      assert.throws(() => validateLoraSelection(sd, [{ id: "style", strength: 3 }], new Map()), /\[-2, 2\]/);
      assert.throws(() => validateLoraSelection(sd, [{ id: "style" }], avail), /unavailable/);
      assert.deepEqual(validateLoraSelection(solo, [{ id: "law", scale: 0.25 }], new Map()), [{ id: "law", strength: 0.25 }]);
      assert.throws(() => validateLoraSelection(solo, [{ id: "med", strength: -0.1 }], new Map()), /\[0, 2\]/);
      assert.throws(() => validateLoraSelection(cfg.enabled["qwen3.8"] as EnabledLlama, [{ id: "x" }], new Map()), /declares no adapters/);

      // Config guards.
      const persisted = host();
      (persisted.enable as Record<string, unknown>)["llm-solo"] = { recipe: "t/llm", devices: ["gpu0"], slots: { persist: { slot: 0 } } };
      assert.throws(() => parseHostConfig(persisted, "lora.json", { rootDir: repoRoot }), /persisted slot/);
      const byHand = host();
      (byHand.enable as Record<string, unknown>)["llm-solo"] = { recipe: "t/llm", devices: ["gpu0"], args: ["--lora", "/x.gguf"] };
      assert.throws(() => parseHostConfig(byHand, "lora.json", { rootDir: repoRoot }), /owned by model-service/);
      writeFileSync(join(rdir, "bad-ext.json"), JSON.stringify({ ...llamaRecipe, loras: { med: { file: "hf://org/adapters/med.safetensors" } } }));
      const badExt = host();
      (badExt.enable as Record<string, unknown>)["llm-solo"] = { recipe: "t/bad-ext", devices: ["gpu0"] };
      assert.throws(() => parseHostConfig(badExt, "lora.json", { rootDir: repoRoot }), /must be GGUF/);
      writeFileSync(join(rdir, "bad-strength.json"), JSON.stringify({ ...sdRecipe, loras: { style: { file: "hf://org/loras/style.safetensors", strength: 5 } } }));
      const badStrength = host();
      (badStrength.enable as Record<string, unknown>)["demo-sd"] = { recipe: "t/bad-strength", runtime: "sd-main" };
      assert.throws(() => parseHostConfig(badStrength, "lora.json", { rootDir: repoRoot }), /strength: expected a number in \[-2, 2\]/);
      const hostOverride = host();
      (hostOverride.enable as Record<string, unknown>)["demo-sd"] = { recipe: "t/sd", runtime: "sd-main", loras: {} };
      assert.throws(() => parseHostConfig(hostOverride, "lora.json", { rootDir: repoRoot }), /loras: unknown configuration key/);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("validates device sharing modes, uniform device claims, budgeted llama-router, and pin policy", () => {
    const make = (patch: (h: Record<string, any>) => void = () => {}) => {
      const h = baseHost() as Record<string, any>;
      h.devices.gpu0 = { kind: "gpu", uuid: "0", sharing: "exclusive", capacityMiB: 31500, reserveMiB: 512 };
      h.devices.gpu1 = { kind: "gpu", uuid: "1", sharing: "budget", capacityMiB: 15500, reserveMiB: 512 };
      h.devices.cpu = { kind: "cpu", sharing: "budget", capacityMiB: 65536, reserveMiB: 8192, cpus: "12-19" };
      h.runtimes.aux = {
        adapter: "llama-router",
        binary: "llama",
        devices: { gpu1: { sharing: "budget", memMiB: 512 } },
        swapIdleUnloadMs: 120_000,
      };
      h.enable["qwen3.8"] = {
        recipe: "llm/qwen3.8-27b",
        devices: {
          gpu0: { sharing: "exclusive", memMiB: 31500 },
          gpu1: { sharing: "budget", memMiB: 2500 },
          cpu: { sharing: "budget", memMiB: 32768 },
        },
        slots: { count: 1, persist: "none" },
      };
      h.enable.lfm3 = { recipe: "audio/lfm3-audio", runtime: "aux", residency: "pinned", memMiB: 2300 };
      h.enable.pe = { recipe: "pe/qwen-vl-8b", runtime: "aux", residency: "swap", memMiB: 12688 }; // 512 + 2300 + 12688 === 15500
      h.enable["full-gpu1"] = { recipe: "pe/qwen-vl-8b", devices: { gpu1: { sharing: "exclusive" } } };
      patch(h);
      return parseHostConfig(h, "budget.json", { rootDir: repoRoot });
    };

    const cfg = make();
    assert.equal(cfg.devices.gpu0!.sharing, "exclusive");
    assert.equal(cfg.devices.gpu0!.capacityMiB, 31500);
    assert.equal(cfg.devices.gpu1!.sharing, "budget");
    assert.equal(cfg.devices.gpu1!.capacityMiB, 15500);
    assert.equal(cfg.devices.cpu!.sharing, "budget");
    assert.equal(cfg.devices.cpu!.capacityMiB, 65536);

    const qwen = cfg.enabled["qwen3.8"] as EnabledLlama;
    assert.deepEqual(qwen.devices, ["gpu0", "gpu1", "cpu"]);
    assert.deepEqual(qwen.deviceClaims, [
      { device: "gpu0", sharing: "exclusive", memMiB: 31500 },
      { device: "gpu1", sharing: "budget", memMiB: 2500 },
      { device: "cpu", sharing: "budget", memMiB: 32768 },
    ]);
    const full = cfg.enabled["full-gpu1"] as EnabledLlama;
    assert.deepEqual(full.deviceClaims, [{ device: "gpu1", sharing: "exclusive" }]);
    const aux = cfg.runtimes.aux!;
    assert.equal(aux.adapter, "llama-router");
    assert.equal(aux.swapIdleUnloadMs, 120_000);
    assert.deepEqual(aux.deviceClaims, [{ device: "gpu1", sharing: "budget", memMiB: 512 }]);
    assert.deepEqual(cfg.policy.pins, { defaultTtlMs: 120_000, maxTtlMs: 600_000 });

    // Exclusive shorthand still normalizes to exclusive claims.
    assert.deepEqual((cfg.runtimes["sd-main"] as SdRuntimeSpec).deviceClaims, [{ device: "gpu0", sharing: "exclusive" }]);

    // Device sharing validation.
    assert.throws(() => make((h) => { delete h.devices.gpu1.capacityMiB; }), /devices\.gpu1\.capacityMiB: required/);
    assert.throws(() => make((h) => { h.devices.gpu1.sharing = "shared"; }), /devices\.gpu1\.sharing: expected "exclusive" or "budget"/);

    // Compatibility matrix & claim boundaries.
    assert.throws(
      () => make((h) => { h.enable["qwen3.8"].devices = { gpu0: { sharing: "budget", memMiB: 4000 } }; }),
      /gpu0.*sharing "exclusive".*cannot accept a "budget" claim/,
    );
    assert.throws(
      () => make((h) => { h.enable["qwen3.8"].devices = { gpu1: { sharing: "budget" } }; }),
      /memMiB: required when sharing is "budget"/,
    );
    assert.throws(
      () => make((h) => { h.enable["qwen3.8"].devices = { gpu1: { sharing: "budget", memMiB: 15501 } }; }),
      /15501 exceeds gpu1\.capacityMiB \(15500\)/,
    );
    assert.throws(
      () => make((h) => { h.enable["qwen3.8"].devices = { gpu0: { sharing: "exclusive", memMiB: 31501 } }; }),
      /31501 exceeds gpu0\.capacityMiB \(31500\)/,
    );
    assert.throws(
      () => make((h) => { h.enable["full-gpu1"].devicePolicy = "first-configured"; }),
      /first-configured.*requires array shorthand/,
    );
    assert.throws(
      () => make((h) => { h.enable["full-gpu1"].devices = {}; }),
      /expected at least one device claim/,
    );
    assert.throws(
      () => make((h) => { h.enable["full-gpu1"].devices = { gpu9: { sharing: "exclusive" } }; }),
      /unknown device\(s\): gpu9/,
    );

    // Budgeted llama-router model validation (boundary at 15500 vs 15501).
    assert.throws(
      () => make((h) => { delete h.enable.pe.memMiB; }),
      /enable\.pe\.memMiB: required for models attached to budgeted runtime "aux"/,
    );
    assert.throws(
      () => make((h) => { h.enable.pe.memMiB = 12689; }),
      /enable\.pe\.memMiB:.*exceeds gpu1\.capacityMiB \(15500\)/,
    );
    assert.throws(
      () => make((h) => { h.enable.lfm3.memMiB = 14989; delete h.enable.pe; }),
      /runtimes\.aux: base memMiB \(512\) \+ pinned models \(14989\) exceeds gpu1\.capacityMiB \(15500\)/,
    );
    // An exclusive router on a budgeted device does not require per-model memMiB.
    const exclRouter = make((h) => {
      h.runtimes.aux.devices = ["gpu1"];
      delete h.enable.pe.memMiB;
      delete h.enable.lfm3.memMiB;
    });
    assert.deepEqual(exclRouter.runtimes.aux!.deviceClaims, [{ device: "gpu1", sharing: "exclusive" }]);

    // Pin policy validation.
    const customPins = make((h) => { h.policy = { pins: { defaultTtlMs: 30_000, maxTtlMs: 90_000 } }; });
    assert.deepEqual(customPins.policy.pins, { defaultTtlMs: 30_000, maxTtlMs: 90_000 });
    assert.throws(
      () => make((h) => { h.policy = { pins: { defaultTtlMs: 90_001, maxTtlMs: 90_000 } }; }),
      /policy\.pins\.defaultTtlMs.*cannot exceed/,
    );
  });

  it("rejects prototype keys such as constructor in validateLoraSelection", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-lora-proto-"));
    try {
      const recipesDir = join(tmp, "recipes");
      mkdirSync(join(recipesDir, "t"), { recursive: true });
      writeFileSync(
        join(recipesDir, "t/chat.json"),
        JSON.stringify({
          adapter: "llama",
          name: "chat",
          context: 4096,
          files: { model: join(tmp, "m.gguf") },
          loras: { style: { file: join(tmp, "style.gguf"), strength: 0.7 } },
        }),
      );
      const cfg = parseHostConfig(
        {
          schemaVersion: 2,
          dataRoot: join(tmp, "data"),
          modelsDir: join(tmp, "models"),
          recipeDirs: [recipesDir],
          binaries: { llama: "/bin/true" },
          devices: { gpu0: { kind: "gpu", uuid: "GPU-0" } },
          enable: { qwen: { recipe: "t/chat", devices: ["gpu0"], slots: { count: 1 } } },
          endpoints: { openai: { chat: { qwen: "qwen" } } },
        },
        join(tmp, "host.json"),
        { rootDir: tmp },
      );
      assert.throws(
        () => validateLoraSelection(cfg.enabled.qwen as any, [{ id: "constructor", strength: 1 }], new Map()),
        /unknown adapter "constructor"/,
      );
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("rejects HTTP openai-images publication and raw llama-router upstream while preserving valid bindings", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-ep-valid-"));
    try {
      const recipesDir = join(tmp, "recipes");
      mkdirSync(join(recipesDir, "t"), { recursive: true });
      const m = join(tmp, "m.gguf");
      const d = join(tmp, "d.safetensors");
      writeFileSync(m, "m");
      writeFileSync(d, "d");

      writeFileSync(
        join(recipesDir, "t/http-multi.json"),
        JSON.stringify({
          adapter: "http",
          binary: "fake-http",
          files: { model: m },
          command: ["--port", "{port}"],
          health: { path: "/health", expectStatus: 200 },
          protocols: ["upstream", "openai-chat", "openai-images"],
        }),
      );
      writeFileSync(
        join(recipesDir, "t/edit-only-sd.json"),
        JSON.stringify({
          adapter: "sd-recipe",
          sdRecipe: "edit-only",
          files: { diffusion_model: d },
          modes: ["edit"],
        }),
      );
      writeFileSync(
        join(recipesDir, "t/child.json"),
        JSON.stringify({
          adapter: "llama-router-model",
          files: { model: m },
          ctxSize: 4096,
          capabilities: { chat: true, embeddings: true, stt: { maxSeconds: 30 }, tts: { voices: ["a"], maxChars: 100, sampleRate: 24000, streaming: true } },
        }),
      );

      const makeHost = (patch: (h: Record<string, any>) => void = () => {}) => {
        const h: Record<string, any> = {
          schemaVersion: 2,
          dataRoot: join(tmp, "data"),
          modelsDir: join(tmp, "models"),
          recipeDirs: [recipesDir, join(repoRoot, "recipes")],
          binaries: { llama: "/usr/bin/llama-server", sd: "/usr/bin/sd-server", "fake-http": "/usr/bin/fake-http", realesrgan: "/usr/bin/realesrgan" },
          devices: { gpu0: { kind: "gpu", uuid: "0", reserveMiB: 512 }, cpu: { kind: "cpu", reserveMiB: 1024 } },
          runtimes: {
            "sd-main": { adapter: "sd", binary: "sd", devices: ["gpu0"], backend: "cuda0" },
            "aux-cpu": { adapter: "llama-router", binary: "llama", devices: ["cpu"] },
          },
          enable: {
            "qwen3.8": { recipe: "llm/qwen3.8-27b", devices: ["gpu0"], slots: { count: 1 } },
            "http-multi": { recipe: "t/http-multi", devices: ["gpu0"] },
            "sd-gen": { recipe: "sd/qwen-image-21", runtime: "sd-main" },
            "sd-edit": { recipe: "t/edit-only-sd", runtime: "sd-main" },
            "0": { recipe: "t/child", runtime: "aux-cpu", residency: "pinned" },
            upscale: { recipe: "cli/realesrgan-x4.example", devices: ["gpu0"] },
          },
          endpoints: {
            openai: {
              chat: { work: "qwen3.8", "http-chat": "http-multi", "router-chat": "0" },
              embeddings: { embed: "0" },
              images: { gen: "sd-gen", "edit-only": "sd-edit" },
              stt: { stt: "0" },
              tts: { tts: "0" },
            },
            upstream: { sd: "sd-main", rawhttp: "http-multi", rawllama: "qwen3.8" },
            roles: { judge: "http-multi" },
          },
        };
        patch(h);
        return h;
      };

      // Valid baseline: multi-protocol HTTP entry declaring openai-images loads cleanly when used via chat + upstream;
      // edit-only SD binding remains loadable (known limitation).
      const valid = parseHostConfig(makeHost(), "valid.json", { rootDir: repoRoot });
      assert.deepEqual((valid.enabled["http-multi"] as EnabledHttp).protocols, ["upstream", "openai-chat", "openai-images"]);
      assert.equal(canServeImages(valid.enabled["sd-gen"]), true);
      assert.equal(canServeImages(valid.enabled["http-multi"]), false);
      assert.equal(canServeStt(valid.enabled["0"]), true);
      assert.equal(canServeTts(valid.enabled["0"]), true);
      assert.deepEqual((valid.enabled["sd-edit"] as EnabledSdRecipe).modes, ["edit"]);

      // 1. Reject HTTP openai-images publication, naming the binding, target, and sd-recipe requirement.
      assert.throws(
        () => parseHostConfig(makeHost((h) => { h.endpoints.openai.images.bad = "http-multi"; }), "bad-img.json", { rootDir: repoRoot }),
        (e: unknown) =>
          e instanceof ConfigError &&
          /endpoints\.openai\.images\.bad/.test(e.message) &&
          /"http-multi"/.test(e.message) &&
          /sd-recipe/.test(e.message),
      );
      assert.throws(
        () => parseHostConfig(makeHost((h) => { h.endpoints.openai.images.missing = "nope"; }), "bad-img-unk.json", { rootDir: repoRoot }),
        (e: unknown) => e instanceof ConfigError && /endpoints\.openai\.images\.missing/.test(e.message) && /unknown target "nope"/.test(e.message),
      );

      // 2. Reject raw upstream targeting llama-router runtime (even with a child named "0") or a router child.
      assert.throws(
        () => parseHostConfig(makeHost((h) => { h.endpoints.upstream.r = "aux-cpu"; }), "bad-up-rt.json", { rootDir: repoRoot }),
        (e: unknown) =>
          e instanceof ConfigError &&
          /endpoints\.upstream\.r/.test(e.message) &&
          /"aux-cpu"/.test(e.message) &&
          /endpoints\.openai\./.test(e.message),
      );
      assert.throws(
        () => parseHostConfig(makeHost((h) => { h.endpoints.upstream.c = "0"; }), "bad-up-child.json", { rootDir: repoRoot }),
        (e: unknown) =>
          e instanceof ConfigError &&
          /endpoints\.upstream\.c/.test(e.message) &&
          /"0"/.test(e.message) &&
          /endpoints\.openai\./.test(e.message),
      );
      assert.throws(
        () => parseHostConfig(makeHost((h) => { h.endpoints.upstream.s = "sd-gen"; }), "bad-up-sd-recipe.json", { rootDir: repoRoot }),
        (e: unknown) => e instanceof ConfigError && /endpoints\.upstream\.s/.test(e.message) && /"sd-gen"/.test(e.message),
      );
      assert.throws(
        () => parseHostConfig(makeHost((h) => { h.endpoints.upstream.u = "nope"; }), "bad-up-unk.json", { rootDir: repoRoot }),
        (e: unknown) => e instanceof ConfigError && /endpoints\.upstream\.u/.test(e.message) && /unknown target "nope"/.test(e.message),
      );

      // Wrong-protocol negatives for STT/TTS.
      assert.throws(
        () => parseHostConfig(makeHost((h) => { h.endpoints.openai.stt.bad = "http-multi"; }), "bad-stt.json", { rootDir: repoRoot }),
        /endpoints\.openai\.stt\.bad/,
      );
      assert.throws(
        () => parseHostConfig(makeHost((h) => { h.endpoints.openai.tts.bad = "http-multi"; }), "bad-tts.json", { rootDir: repoRoot }),
        /endpoints\.openai\.tts\.bad/,
      );

      // Shared raw-target predicate never falls through from a disallowed runtime to a same-named enabled entry.
      const collisionEnabled = { ...valid.enabled, "aux-cpu": valid.enabled["http-multi"]! };
      assert.deepEqual(resolveUpstreamTarget(valid.runtimes, collisionEnabled, "aux-cpu"), {
        ok: false,
        reason: "llama-router",
        adapter: "llama-router",
      });
      assert.deepEqual(resolveUpstreamTarget(valid.runtimes, valid.enabled, "sd-main"), {
        ok: true,
        engineKey: "runtime:sd-main",
        unavailableKey: "runtime:sd-main",
      });
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});
