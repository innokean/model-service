import assert from "node:assert/strict";
import { chmodSync, copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { loadConfig } from "./config/loader.ts";
import { repoRoot } from "./config/paths.ts";
import { resolveHfBin } from "./models/index.ts";
import { disableRecipeInConfig, enableRecipeInConfig } from "./setup.ts";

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
      enableRecipeInConfig({
        id: "pe-vl",
        recipe: "pe/qwen-vl-8b",
        devices: ["gpu1", "gpu0"],
        devicePolicy: "first-configured",
        modelId: "qwen-vl-pe",
        configFile: localCfg,
        rootDir: repoRoot,
      });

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
});
