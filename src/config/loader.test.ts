import assert from "node:assert/strict";
import { join } from "node:path";
import { describe, it } from "node:test";
import {
  advertisedContext,
  canServeChat,
  checkAvailability,
  ConfigError,
  cpuOverlaps,
  expandCommand,
  listRecipeTemplates,
  llamaArgs,
  loadConfig,
  parseHostConfig,
  routerIni,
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

    // endpoints.openai.embeddings requires the protocol on http entries.
    assert.throws(() => parse(openai(withAux(), { embeddings: { stt: "whisper" } })), /endpoints\.openai\.embeddings\.stt/);
    assert.throws(() => parse(openai(withAux(), { embeddings: { img: "qwen-image-21" } })), /endpoints\.openai\.embeddings\.img/);
    parse(openai(withAux(), { embeddings: { embed: "pe-solo" } }));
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
});
