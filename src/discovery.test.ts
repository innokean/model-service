import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { Audio } from "./audio.ts";
import {
  checkAvailability,
  entryAvailability,
  listOperationBindings,
  loraKey,
  parseHostConfig,
  resolveOperationBinding,
} from "./config/loader.ts";
import type { ResolvedConfig } from "./config/types.ts";
import { apiIndex, openApiSpec, operationsView } from "./discovery.ts";
import { Gateway } from "./gateway.ts";
import { registryView } from "./http.ts";
import { Images, parseImageGenerationRequest } from "./images.ts";
import { noopLog } from "./log.ts";
import type { Scheduler } from "./scheduler/index.ts";
import type { Tasks } from "./tasks.ts";
import type { Blobs } from "./blobs.ts";

function withTmpFixture(fn: (dir: string) => void) {
  const dir = mkdtempSync(join(tmpdir(), "ms-discovery-"));
  try {
    mkdirSync(join(dir, "recipes/t"), { recursive: true });
    writeFileSync(
      join(dir, "recipes/t/llama-split.json"),
      JSON.stringify({
        adapter: "llama",
        name: "Split Llama",
        description: "Split-window chat",
        tags: ["coding", "local"],
        files: { model: "/tmp/split.gguf" },
        context: 65536,
        input: ["text", "image"],
        tools: false,
        loras: {
          coder: { file: "/tmp/coder.gguf", strength: 0.7, description: "Code adapter" },
        },
      }),
    );
    writeFileSync(
      join(dir, "recipes/t/llama-shared.json"),
      JSON.stringify({
        adapter: "llama",
        name: "Shared Llama",
        tags: ["primary"],
        files: { model: "/tmp/shared.gguf" },
        context: 65536,
        input: ["text"],
        tools: true,
        thinking: { budgetTokens: 2048, budgetMessage: "stop thinking" },
      }),
    );
    writeFileSync(
      join(dir, "recipes/t/llama-embed.json"),
      JSON.stringify({
        adapter: "llama",
        name: "Embed Llama",
        description: "Standalone embedder",
        tags: ["embed"],
        files: { model: "/tmp/embed.gguf" },
        context: 4096,
        embeddings: true,
      }),
    );
    writeFileSync(
      join(dir, "recipes/t/router-vision.json"),
      JSON.stringify({
        adapter: "llama",
        name: "Router Vision",
        description: "Vision judge",
        tags: ["judge", "vision"],
        files: { model: "/tmp/rvision.gguf", mmproj: "/tmp/rvision-mmproj.gguf" },
        context: 16384,
      }),
    );
    writeFileSync(
      join(dir, "recipes/t/router-audio.json"),
      JSON.stringify({
        adapter: "llama",
        name: "Router Audio",
        description: "Voice child",
        tags: ["voice"],
        files: { model: "/tmp/raudio.gguf" },
        context: 4096,
      }),
    );
    writeFileSync(
      join(dir, "recipes/t/http-multi.json"),
      JSON.stringify({
        adapter: "http",
        binary: "fake-http",
        description: "Generic HTTP server",
        tags: ["http-tag"],
        files: { weights: "/tmp/http.bin" },
        command: ["--port", "{port}"],
        health: { path: "/health", expectStatus: 200 },
        protocols: ["upstream", "openai-chat", "openai-embeddings", "openai-stt", "openai-tts", "openai-images"],
      }),
    );
    writeFileSync(
      join(dir, "recipes/t/sd-gen.json"),
      JSON.stringify({
        adapter: "sd-recipe",
        sdRecipe: "demo",
        description: "SD generator",
        tags: ["art"],
        files: { diffusion_model: "/tmp/sd-diff.safetensors" },
        loras: {
          style: { file: "/tmp/style.safetensors", strength: 0.8, description: "Style LoRA" },
        },
        sample: { steps: 4 },
        limits: { maxPixels: 2_097_152, maxInputImages: 4 },
        modes: ["generate", "edit"],
        enhancer: { family: "qwen", default: true },
      }),
    );
    writeFileSync(
      join(dir, "recipes/t/sd-edit-only.json"),
      JSON.stringify({
        adapter: "sd-recipe",
        sdRecipe: "demo-edit",
        tags: [],
        files: { diffusion_model: "/tmp/sd-edit.safetensors" },
        sample: { steps: 4 },
        limits: { maxPixels: 1_048_576, maxInputImages: 2 },
        modes: ["edit"],
        enhancer: { family: null, default: false },
      }),
    );
    fn(dir);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

function buildConfig(dir: string, patch: (raw: Record<string, any>) => void = {} as never): ResolvedConfig {
  const raw: Record<string, any> = {
    schemaVersion: 2,
    dataRoot: "data",
    modelsDir: "models",
    recipeDirs: ["recipes"],
    binaries: { llama: "/usr/bin/llama-server", sd: "/usr/bin/sd-server", "fake-http": "/usr/bin/fake-http" },
    isolation: { mode: "direct" },
    devices: {
      gpu0: { kind: "gpu", uuid: "GPU-0", reserveMiB: 512 },
      cpu: { kind: "cpu", reserveMiB: 4096 },
    },
    runtimes: {
      "sd-main": { adapter: "sd", binary: "sd", devices: ["gpu0"], backend: "cuda0" },
      "router-aux": { adapter: "llama-router", binary: "llama", devices: ["cpu"] },
      "router-tts": { adapter: "llama-router", binary: "llama", devices: ["cpu"] },
    },
    enable: {
      "split-chat": {
        recipe: "t/llama-split",
        devices: ["gpu0"],
        slots: { count: 2, window: "split", perSlot: 24576, routing: "none", persist: "none" },
      },
      "shared-chat": {
        recipe: "t/llama-shared",
        devices: ["gpu0"],
        slots: { count: 2, window: "shared", sideReserve: 16384, routing: "tools-on-0", persist: "none" },
      },
      "embed-only": {
        recipe: "t/llama-embed",
        devices: ["gpu0"],
        slots: { count: 1, persist: "none" },
      },
      "judge-child": {
        recipe: "t/router-vision",
        runtime: "router-aux",
        residency: "pinned",
        capabilities: { chat: true, embeddings: true },
      },
      "audio-stt": {
        recipe: "t/router-audio",
        runtime: "router-aux",
        residency: "pinned",
        capabilities: { chat: false, stt: { maxSeconds: 180 } },
      },
      "audio-tts": {
        recipe: "t/router-audio",
        runtime: "router-tts",
        residency: "pinned",
        capabilities: {
          chat: false,
          tts: { voices: ["nova", "alloy"], defaultVoice: "alloy", maxChars: 500, sampleRate: 22050, streaming: false },
        },
      },
      "audio-tts-first": {
        recipe: "t/router-audio",
        runtime: "router-tts",
        residency: "swap",
        capabilities: {
          chat: true,
          tts: { voices: ["first-voice", "second-voice"], maxChars: 300, sampleRate: 24000, streaming: true },
        },
      },
      "audio-tts-empty": {
        recipe: "t/router-audio",
        runtime: "router-tts",
        residency: "swap",
        capabilities: {
          chat: false,
          tts: { voices: [], maxChars: 200, sampleRate: 16000, streaming: true },
        },
      },
      "main-http": { recipe: "t/http-multi", devices: ["gpu0"] },
      "sd-gen": { recipe: "t/sd-gen", runtime: "sd-main" },
      "sd-edit": { recipe: "t/sd-edit-only", runtime: "sd-main" },
    },
    endpoints: {
      openai: {
        chat: {},
        embeddings: {},
        images: {},
        stt: {},
        tts: {},
      },
      upstream: {},
      roles: {},
    },
  };
  if (typeof patch === "function") patch(raw);
  return parseHostConfig(raw, join(dir, "host.json"), { rootDir: dir });
}

function legacyModels(cfg: ResolvedConfig, unavailable: Map<string, string>) {
  const sched = {} as Scheduler;
  const gw = new Gateway(cfg, sched, noopLog, unavailable);
  const imgs = new Images(cfg, {} as Tasks, {} as Blobs, unavailable, noopLog);
  const aud = new Audio(cfg, sched, noopLog, unavailable);
  const base = gw.models() as { object: string; data: Record<string, unknown>[] };
  return { ...base, data: [...base.data, ...imgs.models(), ...aud.models()] };
}

describe("Change B: operation bindings and discovery projections", () => {
  it("handles empty operation tables and an unaliased role without inventing a route", () => {
    withTmpFixture((dir) => {
      const cfg = buildConfig(dir, (raw) => {
        raw.endpoints.roles = { fallback: "shared-chat" };
      });
      const reg = registryView(cfg, new Map());
      assert.equal(reg.schemaVersion, 2);
      assert.deepEqual(reg.operations, {
        chat: [],
        embeddings: [],
        images: [],
        stt: [],
        tts: [],
      });
      assert.deepEqual(reg.endpoints.roles, { fallback: "shared-chat" });
      assert.deepEqual(legacyModels(cfg, new Map()).data, []);
    });
  });

  it("attaches matching roles in order to every chat alias of a target and omits roles on non-chat aliases", () => {
    withTmpFixture((dir) => {
      const cfg = buildConfig(dir, (raw) => {
        raw.endpoints.openai.chat = { review: "judge-child", "second-opinion": "judge-child" };
        raw.endpoints.openai.embeddings = { "judge-embed": "judge-child" };
        raw.endpoints.roles = { judge: "judge-child", "enhance:flux": "judge-child", unused: "shared-chat" };
      });
      const ops = operationsView(cfg, new Map());
      assert.deepEqual(
        ops.chat.map((r) => ({ id: r.id, target: r.target, roles: r.roles })),
        [
          { id: "review", target: "judge-child", roles: ["judge", "enhance:flux"] },
          { id: "second-opinion", target: "judge-child", roles: ["judge", "enhance:flux"] },
        ],
      );
      assert.equal("roles" in ops.embeddings[0]!, false);
      assert.equal(ops.chat.some((r) => r.target === "shared-chat"), false);
    });
  });

  it("resolves bindings by (operation, publicId) with independent availability and preserves legacy /v1/models aggregation", () => {
    withTmpFixture((dir) => {
      const cfg = buildConfig(dir, (raw) => {
        raw.endpoints.openai.chat = { work: "main-http" };
        raw.endpoints.openai.embeddings = { work: "embed-only" };
        raw.endpoints.openai.stt = { voice: "audio-stt" };
        raw.endpoints.openai.tts = { voice: "audio-tts" };
      });

      assert.equal(resolveOperationBinding(cfg, "chat", "work")?.target, "main-http");
      assert.equal(resolveOperationBinding(cfg, "embeddings", "work")?.target, "embed-only");
      assert.equal(resolveOperationBinding(cfg, "stt", "voice")?.target, "audio-stt");
      assert.equal(resolveOperationBinding(cfg, "tts", "voice")?.target, "audio-tts");
      assert.equal(resolveOperationBinding(cfg, "images", "work"), null);
      // Prototype keys never resolve.
      assert.equal(resolveOperationBinding(cfg, "chat", "constructor"), null);
      assert.equal(resolveOperationBinding(cfg, "chat", "toString"), null);

      // Disable embeddings target only; disable STT target only.
      const unavail = new Map([
        ["embed-only", "SYNTH_EMBED_MISSING:/private/embed.gguf"],
        ["audio-stt", "SYNTH_STT_MISSING:/private/stt.gguf"],
      ]);
      const ops = operationsView(cfg, unavail);
      assert.equal(ops.chat[0]!.id, "work");
      assert.equal(ops.chat[0]!.target, "main-http");
      assert.equal(ops.chat[0]!.available, true);
      assert.equal("reasonCode" in ops.chat[0]!, false);

      assert.equal(ops.embeddings[0]!.id, "work");
      assert.equal(ops.embeddings[0]!.target, "embed-only");
      assert.equal(ops.embeddings[0]!.available, false);
      assert.equal(ops.embeddings[0]!.reasonCode, "entry_unavailable");

      assert.equal(ops.stt[0]!.id, "voice");
      assert.equal(ops.stt[0]!.available, false);
      assert.equal(ops.stt[0]!.reasonCode, "entry_unavailable");

      assert.equal(ops.tts[0]!.id, "voice");
      assert.equal(ops.tts[0]!.available, true);
      assert.equal("reasonCode" in ops.tts[0]!, false);

      // Legacy /v1/models: merged chat row keeps chat availability; combined audio row reports STT failure first.
      const models = legacyModels(cfg, unavail);
      const workRow = models.data.find((m) => m.id === "work")!;
      assert.deepEqual(workRow.capabilities, ["chat", "embeddings"]);
      assert.equal(workRow.available, true);
      assert.equal("reason" in workRow, false);

      const voiceRow = models.data.find((m) => m.id === "voice")!;
      assert.deepEqual(voiceRow.capabilities, ["stt", "tts"]);
      assert.equal(voiceRow.available, false);
      assert.equal(voiceRow.reason, "SYNTH_STT_MISSING:/private/stt.gguf");
    });
  });

  it("applies entry-first, runtime-second availability consistently across operations, legacy registry audio, apiIndex, and /v1/models", () => {
    withTmpFixture((dir) => {
      const cfg = buildConfig(dir, (raw) => {
        raw.endpoints.openai.chat = { review: "judge-child", ok: "main-http" };
        raw.endpoints.openai.embeddings = { "rev-emb": "judge-child" };
        raw.endpoints.openai.stt = { "stt-r": "audio-stt" };
        raw.endpoints.openai.tts = { "tts-r": "audio-tts" };
        raw.endpoints.openai.images = { art: "sd-gen" };
      });

      // Synthetic runtime-only unavailability (no entry keys present).
      const runtimeOnly = new Map([
        ["runtime:router-aux", "SYNTH_RT_AUX_DOWN:/private/bin/llama"],
        ["runtime:router-tts", "SYNTH_RT_TTS_DOWN:/private/bin/llama"],
        ["runtime:sd-main", "SYNTH_RT_SD_DOWN:/private/bin/sd"],
      ]);

      const regRt = registryView(cfg, runtimeOnly);
      assert.equal(regRt.operations.chat[0]!.available, false);
      assert.equal(regRt.operations.chat[0]!.reasonCode, "runtime_unavailable");
      assert.equal(regRt.operations.chat[1]!.available, true);
      assert.equal("reasonCode" in regRt.operations.chat[1]!, false);
      assert.equal(regRt.operations.embeddings[0]!.available, false);
      assert.equal(regRt.operations.embeddings[0]!.reasonCode, "runtime_unavailable");
      assert.equal(regRt.operations.stt[0]!.available, false);
      assert.equal(regRt.operations.stt[0]!.reasonCode, "runtime_unavailable");
      assert.equal(regRt.operations.tts[0]!.available, false);
      assert.equal(regRt.operations.tts[0]!.reasonCode, "runtime_unavailable");
      assert.equal(regRt.operations.images[0]!.available, false);
      assert.equal(regRt.operations.images[0]!.reasonCode, "runtime_unavailable");

      // Legacy registry audio rows must also honor runtime-only failure and retain human diagnostic text.
      assert.equal(regRt.audio.stt[0]!.unavailable, "SYNTH_RT_AUX_DOWN:/private/bin/llama");
      assert.equal(regRt.audio.tts[0]!.unavailable, "SYNTH_RT_TTS_DOWN:/private/bin/llama");
      assert.equal(regRt.routerModels.find((m) => m.id === "judge-child")!.unavailable, "SYNTH_RT_AUX_DOWN:/private/bin/llama");

      // Legacy /v1/models and /api must also honor runtime-only failure.
      const modelsRt = legacyModels(cfg, runtimeOnly);
      assert.equal(modelsRt.data.find((m) => m.id === "review")!.available, false);
      assert.equal(modelsRt.data.find((m) => m.id === "review")!.reason, "SYNTH_RT_AUX_DOWN:/private/bin/llama");
      assert.equal(modelsRt.data.find((m) => m.id === "rev-emb")!.available, false);
      assert.equal(modelsRt.data.find((m) => m.id === "rev-emb")!.reason, "SYNTH_RT_AUX_DOWN:/private/bin/llama");
      assert.equal(modelsRt.data.find((m) => m.id === "stt-r")!.available, false);
      assert.equal(modelsRt.data.find((m) => m.id === "stt-r")!.reason, "SYNTH_RT_AUX_DOWN:/private/bin/llama");
      assert.equal(modelsRt.data.find((m) => m.id === "tts-r")!.available, false);
      assert.equal(modelsRt.data.find((m) => m.id === "tts-r")!.reason, "SYNTH_RT_TTS_DOWN:/private/bin/llama");
      assert.equal(modelsRt.data.find((m) => m.id === "ok")!.available, true);

      const apiRt = apiIndex(cfg, runtimeOnly);
      assert.equal(apiRt.capabilities.openai.chat[0]!.available, false);
      assert.equal(apiRt.capabilities.openai.chat[0]!.reason, "SYNTH_RT_AUX_DOWN:/private/bin/llama");

      // Entry wins over runtime when both keys exist.
      const both = new Map([
        ["judge-child", "SYNTH_ENTRY_MISSING:/private/judge.gguf"],
        ["runtime:router-aux", "SYNTH_RT_AUX_DOWN:/private/bin/llama"],
      ]);
      const avail = entryAvailability(cfg.enabled["judge-child"]!, both);
      assert.deepEqual(avail, {
        available: false,
        reason: "SYNTH_ENTRY_MISSING:/private/judge.gguf",
        reasonCode: "entry_unavailable",
      });
      const regBoth = registryView(cfg, both);
      assert.equal(regBoth.operations.chat[0]!.reasonCode, "entry_unavailable");
      assert.equal(regBoth.routerModels.find((m) => m.id === "judge-child")!.unavailable, "SYNTH_ENTRY_MISSING:/private/judge.gguf");
      assert.equal(legacyModels(cfg, both).data.find((m) => m.id === "review")!.reason, "SYNTH_ENTRY_MISSING:/private/judge.gguf");
    });
  });

  it("keeps human diagnostics in legacy fields while emitting only reasonCode (no reason/paths) in operations and nested loras", () => {
    withTmpFixture((dir) => {
      const cfg = buildConfig(dir, (raw) => {
        raw.endpoints.openai.chat = { split: "split-chat", review: "judge-child" };
        raw.endpoints.openai.images = { art: "sd-gen" };
      });
      const marker = "DISTINCTIVE_DIAG_9918:/secret/local/path/model.gguf";
      const rtMarker = "DISTINCTIVE_RT_7721:/secret/bin/llama-server";
      const loraMarker = "DISTINCTIVE_LORA_3344:/secret/loras/style.safetensors";
      const unavail = new Map([
        ["split-chat", marker],
        ["runtime:router-aux", rtMarker],
        [loraKey("sd-gen", "style"), loraMarker],
      ]);

      const reg = registryView(cfg, unavail);
      const api = apiIndex(cfg, unavail);
      const models = legacyModels(cfg, unavail);

      // Legacy surfaces preserve full human diagnostics.
      assert.equal(reg.profiles.find((p) => p.id === "split-chat")!.unavailable, marker);
      assert.equal(reg.routerModels.find((m) => m.id === "judge-child")!.unavailable, rtMarker);
      assert.equal(reg.recipes.find((r) => r.id === "sd-gen")!.loras[0]!.reason, loraMarker);
      assert.equal(api.capabilities.openai.chat[0]!.reason, marker);
      assert.equal(models.data.find((m) => m.id === "split")!.reason, marker);
      assert.equal((models.data.find((m) => m.id === "art")!.loras as { reason?: string }[])[0]!.reason, loraMarker);

      // New operations subtree never contains diagnostic strings or `reason` keys.
      const opsJson = JSON.stringify(reg.operations);
      assert.equal(opsJson.includes(marker), false);
      assert.equal(opsJson.includes(rtMarker), false);
      assert.equal(opsJson.includes(loraMarker), false);
      assert.equal(opsJson.includes("/secret/"), false);

      const splitRow = reg.operations.chat[0]!;
      assert.equal(splitRow.available, false);
      assert.equal(splitRow.reasonCode, "entry_unavailable");
      assert.equal("reason" in splitRow, false);

      const reviewRow = reg.operations.chat[1]!;
      assert.equal(reviewRow.available, false);
      assert.equal(reviewRow.reasonCode, "runtime_unavailable");
      assert.equal("reason" in reviewRow, false);

      const artRow = reg.operations.images[0]!;
      assert.equal(artRow.available, true);
      assert.equal("reasonCode" in artRow, false);
      assert.equal("reason" in artRow, false);
      assert.deepEqual(artRow.loras, [
        {
          id: "style",
          strength: 0.8,
          range: [-2, 2],
          description: "Style LoRA",
          available: false,
          reasonCode: "adapter_unavailable",
        },
      ]);
      assert.equal("reason" in artRow.loras[0]!, false);
    });
  });

  it("advertises the context and inputs an HTTP recipe declares on its operation row and legacy model row", () => {
    withTmpFixture((dir) => {
      writeFileSync(
        join(dir, "recipes/t/http-declared.json"),
        JSON.stringify({
          adapter: "http",
          binary: "fake-http",
          description: "Declared HTTP chat",
          files: { weights: "/tmp/http.bin" },
          command: ["--port", "{port}"],
          health: { path: "/health", expectStatus: 200 },
          protocols: ["upstream", "openai-chat"],
          context: 262144,
          input: ["text", "image"],
        }),
      );
      const cfg = buildConfig(dir, (raw) => {
        raw.enable["http-declared"] = { recipe: "t/http-declared", devices: ["gpu0"] };
        raw.endpoints.openai.chat = { plain: "main-http", declared: "http-declared" };
      });

      assert.deepEqual(operationsView(cfg, new Map()).chat, [
        { id: "plain", target: "main-http", description: "Generic HTTP server", tags: ["http-tag"], available: true, roles: [] },
        {
          id: "declared",
          target: "http-declared",
          description: "Declared HTTP chat",
          tags: [],
          available: true,
          roles: [],
          context: 262144,
          input: ["text", "image"],
        },
      ]);
      assert.deepEqual(
        legacyModels(cfg, new Map()).data.map((m) => [m.id, m.context_length ?? null, m.input_modalities ?? null]),
        [
          ["plain", null, null],
          ["declared", 262144, ["text", "image"]],
        ],
      );
    });
  });

  it("projects exact capability fields and omits unknown/inapplicable fields across standalone, router, HTTP, and SD entries", () => {
    withTmpFixture((dir) => {
      const cfg = buildConfig(dir, (raw) => {
        raw.endpoints.openai.chat = {
          split: "split-chat",
          shared: "shared-chat",
          vision: "judge-child",
          "text-router": "audio-tts-first",
          "http-chat": "main-http",
        };
        raw.endpoints.openai.embeddings = { "http-emb": "main-http", "llama-emb": "embed-only" };
        raw.endpoints.openai.images = { gen: "sd-gen", "edit-only": "sd-edit" };
        raw.endpoints.openai.stt = { "router-stt": "audio-stt", "http-stt": "main-http" };
        raw.endpoints.openai.tts = {
          "router-tts": "audio-tts",
          "router-tts-first": "audio-tts-first",
          "router-tts-empty": "audio-tts-empty",
          "http-tts": "main-http",
        };
        raw.endpoints.roles = { coding: "shared-chat" };
      });

      const ops = operationsView(cfg, new Map());

      // Standalone split-window llama: perSlot=24576, known tools:false survives, unset thinking omitted.
      assert.deepEqual(ops.chat[0], {
        id: "split",
        target: "split-chat",
        description: "Split-window chat",
        tags: ["coding", "local"],
        available: true,
        roles: [],
        context: 24576,
        input: ["text", "image"],
        tools: false,
        loras: [{ id: "coder", strength: 0.7, range: [0, 2], description: "Code adapter", available: true }],
      });
      assert.equal("thinking" in ops.chat[0]!, false);

      // Standalone shared-window llama: context - sideReserve = 49152, tools:true, thinking object, empty description omitted.
      assert.deepEqual(ops.chat[1], {
        id: "shared",
        target: "shared-chat",
        tags: ["primary"],
        available: true,
        roles: ["coding"],
        context: 49152,
        input: ["text"],
        tools: true,
        thinking: { defaultBudgetTokens: 2048 },
        loras: [],
      });
      assert.equal("description" in ops.chat[1]!, false);

      // Router child with mmproj: context=16384, input=["text","image"], NO legacy tools:false placeholder, NO thinking.
      assert.deepEqual(ops.chat[2], {
        id: "vision",
        target: "judge-child",
        description: "Vision judge",
        tags: ["judge", "vision"],
        available: true,
        roles: [],
        context: 16384,
        input: ["text", "image"],
        loras: [],
      });
      assert.equal("tools" in ops.chat[2]!, false);
      assert.equal("thinking" in ops.chat[2]!, false);

      // Router child without mmproj: input=["text"], no tools placeholder.
      assert.deepEqual(ops.chat[3], {
        id: "text-router",
        target: "audio-tts-first",
        description: "Voice child",
        tags: ["voice"],
        available: true,
        roles: [],
        context: 4096,
        input: ["text"],
        loras: [],
      });
      assert.equal("tools" in ops.chat[3]!, false);

      // Generic HTTP chat: omits context, input, tools, thinking, loras.
      assert.deepEqual(ops.chat[4], {
        id: "http-chat",
        target: "main-http",
        description: "Generic HTTP server",
        tags: ["http-tag"],
        available: true,
        roles: [],
      });
      for (const absent of ["context", "input", "tools", "thinking", "loras", "reasonCode", "reason"]) {
        assert.equal(absent in ops.chat[4]!, false, `http chat must omit ${absent}`);
      }

      // Embeddings: minimal shape only.
      assert.deepEqual(ops.embeddings, [
        { id: "http-emb", target: "main-http", description: "Generic HTTP server", tags: ["http-tag"], available: true },
        { id: "llama-emb", target: "embed-only", description: "Standalone embedder", tags: ["embed"], available: true },
      ]);

      // Images: includes modes, maxPixels, maxInputImages, loras; edit-only remains loadable with modes:["edit"].
      assert.deepEqual(ops.images, [
        {
          id: "gen",
          target: "sd-gen",
          description: "SD generator",
          tags: ["art"],
          available: true,
          modes: ["generate", "edit"],
          maxPixels: 2_097_152,
          maxInputImages: 4,
          loras: [{ id: "style", strength: 0.8, range: [-2, 2], description: "Style LoRA", available: true }],
        },
        {
          id: "edit-only",
          target: "sd-edit",
          tags: [],
          available: true,
          modes: ["edit"],
          maxPixels: 1_048_576,
          maxInputImages: 2,
          loras: [],
        },
      ]);

      // STT: router carries maxSeconds; HTTP omits maxSeconds.
      assert.deepEqual(ops.stt, [
        { id: "router-stt", target: "audio-stt", description: "Voice child", tags: ["voice"], available: true, maxSeconds: 180 },
        { id: "http-stt", target: "main-http", description: "Generic HTTP server", tags: ["http-tag"], available: true },
      ]);
      assert.equal("maxSeconds" in ops.stt[1]!, false);

      // TTS: router carries capability fields (including streaming:false and defaultVoice:null fallback); HTTP omits all five.
      assert.deepEqual(ops.tts, [
        {
          id: "router-tts",
          target: "audio-tts",
          description: "Voice child",
          tags: ["voice"],
          available: true,
          voices: ["nova", "alloy"],
          defaultVoice: "alloy",
          maxChars: 500,
          sampleRate: 22050,
          streaming: false,
        },
        {
          id: "router-tts-first",
          target: "audio-tts-first",
          description: "Voice child",
          tags: ["voice"],
          available: true,
          voices: ["first-voice", "second-voice"],
          defaultVoice: "first-voice",
          maxChars: 300,
          sampleRate: 24000,
          streaming: true,
        },
        {
          id: "router-tts-empty",
          target: "audio-tts-empty",
          description: "Voice child",
          tags: ["voice"],
          available: true,
          voices: [],
          defaultVoice: null,
          maxChars: 200,
          sampleRate: 16000,
          streaming: true,
        },
        { id: "http-tts", target: "main-http", description: "Generic HTTP server", tags: ["http-tag"], available: true },
      ]);
      for (const absent of ["voices", "defaultVoice", "maxChars", "sampleRate", "streaming"]) {
        assert.equal(absent in ops.tts[3]!, false, `http tts must omit ${absent}`);
      }
    });
  });

  it("keeps base SD recipe available when only an optional LoRA is missing, and marks entry unavailable when required weights are missing", () => {
    withTmpFixture((dir) => {
      const cfg = buildConfig(dir, (raw) => {
        raw.endpoints.openai.images = { art: "sd-gen" };
      });
      const sdEntry = cfg.enabled["sd-gen"]!;
      assert.equal(sdEntry.adapter, "sd-recipe");
      const styleLoraPath = sdEntry.loras.style!.file.path;
      const diffModelPath = sdEntry.files.diffusion_model!.path;

      // Case 1: Only the optional SD LoRA file is missing.
      const onlyLoraMissing = checkAvailability(cfg, {
        executable: () => true,
        file: (p) => p !== styleLoraPath && !p.includes("style.safetensors"),
      });
      const ops1 = operationsView(cfg, onlyLoraMissing);
      assert.equal(ops1.images[0]!.available, true);
      assert.equal("reasonCode" in ops1.images[0]!, false);
      assert.equal(ops1.images[0]!.loras[0]!.available, false);
      assert.equal(ops1.images[0]!.loras[0]!.reasonCode, "adapter_unavailable");
      assert.equal(JSON.stringify(ops1).includes(styleLoraPath), false);
      // Base render request still validates cleanly without the missing optional LoRA.
      const parsed = parseImageGenerationRequest({ model: "art", prompt: "a blue bird" }, cfg, onlyLoraMissing);
      assert.equal(parsed.entry.id, "sd-gen");
      // Requesting the missing LoRA explicitly still rejects with 400.
      assert.throws(
        () => parseImageGenerationRequest({ model: "art", prompt: "a blue bird", lora: [{ id: "style" }] }, cfg, onlyLoraMissing),
        (e: { status?: number; message?: string }) => e.status === 400 && /unavailable/.test(e.message ?? ""),
      );

      // Case 2: Required diffusion model file is missing.
      const modelMissing = checkAvailability(cfg, {
        executable: () => true,
        file: (p) => p !== diffModelPath,
      });
      const ops2 = operationsView(cfg, modelMissing);
      assert.equal(ops2.images[0]!.available, false);
      assert.equal(ops2.images[0]!.reasonCode, "entry_unavailable");
      assert.equal("reason" in ops2.images[0]!, false);
      assert.equal(JSON.stringify(ops2).includes(diffModelPath), false);
      assert.throws(
        () => parseImageGenerationRequest({ model: "art", prompt: "a blue bird" }, cfg, modelMissing),
        (e: { status?: number }) => e.status === 503,
      );
    });
  });

  it("enumerates bindings in configured order without mutating config and keeps OpenAPI model lists including unavailable names", () => {
    withTmpFixture((dir) => {
      const cfg = buildConfig(dir, (raw) => {
        raw.endpoints.openai.chat = { z: "shared-chat", a: "split-chat" };
        raw.endpoints.openai.images = { second: "sd-edit", first: "sd-gen" };
      });
      const unavail = new Map([["shared-chat", "offline"]]);
      assert.deepEqual(
        listOperationBindings(cfg, "chat").map((b) => b.id),
        ["z", "a"],
      );
      assert.deepEqual(
        listOperationBindings(cfg, "images").map((b) => b.id),
        ["second", "first"],
      );

      // Repeated projections are identical and do not mutate entry arrays.
      const first = registryView(cfg, unavail);
      first.operations.chat[0]!.tags.push("mutated-in-caller");
      const second = registryView(cfg, unavail);
      assert.deepEqual(second.operations.chat[0]!.tags, ["primary"]);

      const oas = openApiSpec(cfg, unavail);
      const chatPattern = oas.paths["/v1/chat/completions"].post.requestBody.content["application/json"].schema.properties.model.pattern!;
      assert.match("z", new RegExp(chatPattern));
      assert.match("a:interactive", new RegExp(chatPattern));
      assert.deepEqual(
        (oas.paths["/v1/images/generations"].post.requestBody.content["application/json"].schema.properties.model as { enum?: string[] }).enum,
        ["second", "first"],
      );
    });
  });
});
