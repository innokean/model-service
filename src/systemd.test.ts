import assert from "node:assert/strict";
import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { loadConfig } from "./config/loader.ts";
import { repoRoot } from "./config/paths.ts";
import { diffUnits, SERVICE_NAME, serviceSettings, updateService, userUnit } from "./systemd.ts";

describe("systemd unit generation", () => {
  it("uses model-service.service and captures resolved binary paths in environment", () => {
    assert.equal(SERVICE_NAME, "model-service.service");
    const tmpBinDir = mkdtempSync(join(tmpdir(), "ms-bin-"));
    const fakeLlama = join(tmpBinDir, "llama-server");
    const fakeSd = join(tmpBinDir, "sd-server");
    writeFileSync(fakeLlama, "#!/bin/sh\n");
    writeFileSync(fakeSd, "#!/bin/sh\n");
    chmodSync(fakeLlama, 0o755);
    chmodSync(fakeSd, 0o755);

    const prevPath = process.env.PATH;
    const prevLlama = process.env.LLAMA_SERVER_BIN;
    const prevSd = process.env.SD_SERVER_BIN;
    try {
      delete process.env.LLAMA_SERVER_BIN;
      delete process.env.SD_SERVER_BIN;
      process.env.PATH = `${tmpBinDir}:${prevPath ?? ""}`;
      const cfg = loadConfig(join(repoRoot, "config/host.json"));
      const settings = serviceSettings(cfg);
      assert.equal(settings.environment.LLAMA_SERVER_BIN, fakeLlama);
      assert.equal(settings.environment.SD_SERVER_BIN, fakeSd);
      const unit = userUnit(settings);
      assert.match(unit, /Description=model-service local AI resource manager/);
      assert.match(unit, /ExecStart=.*src\/main\.ts".*--config/);
      assert.match(unit, new RegExp(`Environment="LLAMA_SERVER_BIN=${fakeLlama.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"`));
      assert.match(unit, new RegExp(`Environment="SD_SERVER_BIN=${fakeSd.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"`));
      assert.match(unit, /Environment="MODEL_SERVICE_MODELS_DIR=/);
      assert.match(unit, /Environment="MODEL_SERVICE_DATA_DIR=/);
      assert.match(unit, /Environment="MODEL_SERVICE_GPU0=0"/);
      assert.match(unit, /KillMode=mixed/);
    } finally {
      process.env.PATH = prevPath;
      if (prevLlama === undefined) delete process.env.LLAMA_SERVER_BIN;
      else process.env.LLAMA_SERVER_BIN = prevLlama;
      if (prevSd === undefined) delete process.env.SD_SERVER_BIN;
      else process.env.SD_SERVER_BIN = prevSd;
      rmSync(tmpBinDir, { recursive: true, force: true });
    }
  });

  it("diffs installed vs generated unit files and updates atomically when stopped", async () => {
    assert.equal(diffUnits("a\nb\n", "a\nb\n"), null);
    assert.equal(diffUnits(null, "a\nb\n"), "+ a\n+ b");
    assert.equal(diffUnits("a\nold\n", "a\nnew\n"), "- old\n+ new");

    const dir = mkdtempSync(join(tmpdir(), "ms-unit-"));
    try {
      const target = join(dir, "model-service.service");
      const cfg = loadConfig(join(repoRoot, "config/host.json"));
      const sock = `\0model-service-test-${process.pid}-${Date.now()}`;

      const first = await updateService(cfg, { targetPath: target, skipSystemctl: true, socketPath: sock });
      assert.equal(first.changed, true);
      assert.equal(readFileSync(target, "utf8"), userUnit(serviceSettings(cfg)));

      const second = await updateService(cfg, { targetPath: target, skipSystemctl: true, socketPath: sock });
      assert.equal(second.changed, false);
      assert.equal(second.diff, null);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("escapes % and $ in ExecStart and rejects newlines/NUL", () => {
    const unit = userUnit({
      root: "/srv/100%/model$service",
      executable: "/usr/bin/node",
      configPath: "/srv/100%/host$1.json",
      drainTimeoutMs: 120_000,
      environment: { FOO: "bar%baz$qux" },
      url: "http://127.0.0.1:8095",
    });
    assert.match(unit, /WorkingDirectory=\/srv\/100%%\/model\$service/);
    assert.match(unit, /model\$\$service\/src\/main\.ts/);
    assert.match(unit, /Environment="FOO=bar%%baz\$qux"/);
    assert.throws(() =>
      userUnit({
        root: "/srv/bad\npath",
        executable: "/usr/bin/node",
        configPath: "/srv/host.json",
        drainTimeoutMs: 120_000,
        environment: {},
        url: "http://127.0.0.1:8095",
      }),
    );
  });
});
