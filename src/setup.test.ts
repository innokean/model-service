import assert from "node:assert/strict";
import { chmodSync, copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { loadConfig } from "./config/loader.ts";
import { repoRoot } from "./config/paths.ts";
import { resolveHfBin } from "./models/index.ts";
import { disableRecipeInConfig, enableRecipeInConfig, publishInConfig, unpublishInConfig } from "./setup.ts";

describe("setup helpers & hf venv resolution", () => {
  it("resolves hf with precedence: HF_BIN -> tools/hf/.venv/bin/hf -> PATH", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-hf-"));
    const prevHf = process.env.HF_BIN;
    const prevPath = process.env.PATH;
    try {
      const venvBinDir = join(tmp, "tools/hf/.venv/bin");
      const pathBinDir = join(tmp, "pathbin");
      const explicitDir = join(tmp, "explicit");
      mkdirSync(venvBinDir, { recursive: true });
      mkdirSync(pathBinDir, { recursive: true });
      mkdirSync(explicitDir, { recursive: true });

      const pathHf = join(pathBinDir, "hf");
      writeFileSync(pathHf, "#!/bin/sh\n");
      chmodSync(pathHf, 0o755);

      delete process.env.HF_BIN;
      process.env.PATH = pathBinDir;
      assert.equal(resolveHfBin(tmp), pathHf);

      const venvHf = join(venvBinDir, "hf");
      writeFileSync(venvHf, "#!/bin/sh\n");
      chmodSync(venvHf, 0o755);
      assert.equal(resolveHfBin(tmp), venvHf);

      const explicitHf = join(explicitDir, "my-hf");
      writeFileSync(explicitHf, "#!/bin/sh\n");
      chmodSync(explicitHf, 0o755);
      process.env.HF_BIN = explicitHf;
      assert.equal(resolveHfBin(tmp), explicitHf);
    } finally {
      if (prevHf === undefined) delete process.env.HF_BIN;
      else process.env.HF_BIN = prevHf;
      process.env.PATH = prevPath;
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("refuses to modify tracked config/host.json", () => {
    assert.throws(
      () =>
        enableRecipeInConfig({
          id: "pe",
          recipe: "pe/qwen-vl-8b",
          devices: ["gpu0"],
          configFile: join(repoRoot, "config/host.json"),
          rootDir: repoRoot,
        }),
      /refusing to modify tracked default/,
    );
  });

  it("enables and disables recipes in a local host config with strict validation", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-setup-"));
    try {
      const localCfg = join(tmp, "host.local.json");
      copyFileSync(join(repoRoot, "config/host.json"), localCfg);

      // Enable PE with fallback device policy and a public OpenAI chat model ID
      const enabled = enableRecipeInConfig({
        id: "pe-vl",
        recipe: "pe/qwen-vl-8b",
        devices: ["gpu1", "gpu0"],
        devicePolicy: "first-configured",
        modelId: "qwen-vl-pe",
        configFile: localCfg,
        rootDir: repoRoot,
      });
      assert.deepEqual(enabled, { chatId: "qwen-vl-pe", adapter: "llama" });

      // An existing entry is never overwritten silently.
      assert.throws(
        () => enableRecipeInConfig({ id: "pe-vl", recipe: "pe/qwen-vl-8b", devices: ["gpu0"], configFile: localCfg, rootDir: repoRoot }),
        /already enabled.*recipes publish pe-vl/,
      );

      const cfgAfterEnable = loadConfig(localCfg, { rootDir: repoRoot });
      const pe = cfgAfterEnable.enabled["pe-vl"];
      assert.ok(pe && "devices" in pe);
      assert.deepEqual(pe.devices, ["gpu0"]);
      assert.equal(cfgAfterEnable.endpoints.openai.chat["qwen-vl-pe"], "pe-vl");

      // Reject invalid recipe without corrupting the file on disk
      const beforeBad = readFileSync(localCfg, "utf8");
      assert.throws(
        () =>
          enableRecipeInConfig({
            id: "broken",
            recipe: "does/not-exist",
            devices: ["gpu0"],
            configFile: localCfg,
            rootDir: repoRoot,
          }),
        /recipe "does\/not-exist" not found/,
      );
      assert.equal(readFileSync(localCfg, "utf8"), beforeBad);

      // Refuse to disable a device's home target
      assert.throws(() => disableRecipeInConfig("qwen3.8", localCfg, repoRoot), /devices\.gpu0\.home/);

      // Disable pe-vl and confirm endpoint binding is cleaned up
      const { removedEndpoints } = disableRecipeInConfig("pe-vl", localCfg, repoRoot);
      assert.deepEqual(removedEndpoints, ["openai.chat.qwen-vl-pe"]);
      const cfgAfterDisable = loadConfig(localCfg, { rootDir: repoRoot });
      assert.equal(cfgAfterDisable.enabled["pe-vl"], undefined);
      assert.equal(cfgAfterDisable.endpoints.openai.chat["qwen-vl-pe"], undefined);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("publishes standalone llama entries by default, leaves others unpublished, and replaces only with force", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-setup-"));
    try {
      const localCfg = join(tmp, "host.local.json");
      copyFileSync(join(repoRoot, "config/host.json"), localCfg);
      const base = { configFile: localCfg, rootDir: repoRoot };
      const chat = () => loadConfig(localCfg, { rootDir: repoRoot }).endpoints.openai.chat;

      // Standalone llama: identity binding.
      assert.deepEqual(enableRecipeInConfig({ id: "pe-solo", recipe: "pe/qwen-vl-8b", devices: ["gpu0"], ...base }), { chatId: "pe-solo", adapter: "llama" });
      assert.equal(chat()["pe-solo"], "pe-solo");

      // --internal: no binding.
      assert.deepEqual(enableRecipeInConfig({ id: "pe-int", recipe: "pe/qwen-vl-8b", devices: ["gpu0"], internal: true, ...base }), { chatId: null, adapter: "llama" });
      assert.equal(chat()["pe-int"], undefined);

      // sd recipe and a router model: no default binding.
      assert.deepEqual(enableRecipeInConfig({ id: "turbo2", recipe: "sd/qwen-image-21-turbo", runtime: "sd-main", ...base }), { chatId: null, adapter: "sd-recipe" });
      assert.deepEqual(enableRecipeInConfig({ id: "pe-cpu", recipe: "pe/qwen-vl-8b", runtime: "audio-cpu", ...base }), { chatId: null, adapter: "llama-router-model" });
      assert.deepEqual(Object.keys(chat()).sort(), ["pe-solo", "qwen3.8-27b"]);

      // Collision: a public id already pointing elsewhere is refused.
      assert.throws(() => enableRecipeInConfig({ id: "pe-2", recipe: "pe/qwen-vl-8b", devices: ["gpu0"], modelId: "qwen3.8-27b", ...base }), /already maps to "qwen3.8"/);
      assert.equal(chat()["qwen3.8-27b"], "qwen3.8");

      // --force replaces the entry (a hand-edited field disappears).
      const raw = JSON.parse(readFileSync(localCfg, "utf8")) as { enable: Record<string, Record<string, unknown>> };
      raw.enable["pe-solo"]!.args = ["--verbose"];
      writeFileSync(localCfg, JSON.stringify(raw));
      enableRecipeInConfig({ id: "pe-solo", recipe: "pe/qwen-vl-8b", devices: ["gpu0"], force: true, ...base });
      const after = JSON.parse(readFileSync(localCfg, "utf8")) as { enable: Record<string, Record<string, unknown>> };
      assert.equal(after.enable["pe-solo"]!.args, undefined);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("publishes and unpublishes bindings without touching enable entries", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-setup-"));
    try {
      const localCfg = join(tmp, "host.local.json");
      copyFileSync(join(repoRoot, "config/host.json"), localCfg);
      const base = { configFile: localCfg, rootDir: repoRoot };
      enableRecipeInConfig({ id: "pe-int", recipe: "pe/qwen-vl-8b", devices: ["gpu0"], internal: true, ...base });
      const enableBefore = (JSON.parse(readFileSync(localCfg, "utf8")) as { enable: unknown }).enable;

      assert.deepEqual(publishInConfig({ entry: "pe-int", op: "chat", publicId: "medical", ...base }), { changed: true });
      assert.deepEqual(publishInConfig({ entry: "pe-int", op: "chat", publicId: "medical", ...base }), { changed: false });
      assert.equal(loadConfig(localCfg, { rootDir: repoRoot }).endpoints.openai.chat.medical, "pe-int");

      // Collision unless forced; --force re-points the alias.
      assert.throws(() => publishInConfig({ entry: "qwen3.8", op: "chat", publicId: "medical", ...base }), /already maps to "pe-int"/);
      assert.deepEqual(publishInConfig({ entry: "qwen3.8", op: "chat", publicId: "medical", force: true, ...base }), { changed: true });
      assert.equal(loadConfig(localCfg, { rootDir: repoRoot }).endpoints.openai.chat.medical, "qwen3.8");

      // Not enabled / not capable: refused by the shared predicates, file untouched.
      const before = readFileSync(localCfg, "utf8");
      assert.throws(() => publishInConfig({ entry: "nope", op: "chat", publicId: "x", ...base }), /not enabled/);
      assert.throws(() => publishInConfig({ entry: "qwen-image-21", op: "chat", publicId: "img", ...base }), /endpoints\.openai\.chat\.img/);
      assert.throws(() => publishInConfig({ entry: "pe-int", op: "embeddings", publicId: "embed", ...base }), /endpoints\.openai\.embeddings\.embed/);
      assert.throws(() => publishInConfig({ entry: "pe-int", op: "stt", publicId: "stt", ...base }), /endpoints\.openai\.stt\.stt/);
      assert.equal(readFileSync(localCfg, "utf8"), before);

      assert.deepEqual(unpublishInConfig("medical", "chat", localCfg, repoRoot), { entry: "qwen3.8" });
      assert.equal(loadConfig(localCfg, { rootDir: repoRoot }).endpoints.openai.chat.medical, undefined);
      assert.throws(() => unpublishInConfig("medical", "chat", localCfg, repoRoot), /not bound/);
      assert.deepEqual((JSON.parse(readFileSync(localCfg, "utf8")) as { enable: unknown }).enable, enableBefore);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});
