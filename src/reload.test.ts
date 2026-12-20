import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import {
  launchFiles,
  launchFingerprint,
  parseHostConfig,
  reloadBlockers,
} from "./config/loader.ts";
import { repoRoot } from "./config/paths.ts";
import type { ResolvedConfig } from "./config/types.ts";
import { noopLog } from "./log.ts";
import { Reloader } from "./reload.ts";
import { RejectedError } from "./scheduler/exclusivity.ts";

function makeConfig(
  patch: (raw: Record<string, any>) => void = () => {},
): ResolvedConfig {
  const raw: Record<string, any> = {
    schemaVersion: 2,
    dataRoot: "data/reload-test",
    modelsDir: "models",
    recipeDirs: ["recipes"],
    binaries: { llama: "/usr/bin/llama-server", sd: "/usr/bin/sd-server" },
    isolation: { mode: "direct" },
    devices: {
      gpu0: { kind: "gpu", uuid: "GPU-0", reserveMiB: 512, home: "qwen3.8" },
      cpu: { kind: "cpu", reserveMiB: 8192, cpus: "12-19" },
    },
    runtimes: {
      "sd-main": {
        adapter: "sd",
        binary: "sd",
        devices: ["gpu0"],
        backend: "cuda0",
      },
      "audio-cpu": {
        adapter: "llama-router",
        binary: "llama",
        devices: ["cpu"],
      },
    },
    enable: {
      "qwen3.8": {
        recipe: "llm/qwen3.8-27b",
        devices: ["gpu0"],
        slots: { count: 1, persist: "none" },
      },
      "qwen-image-21": { recipe: "sd/qwen-image-21", runtime: "sd-main" },
      lfm3: { recipe: "audio/lfm3-audio", runtime: "audio-cpu" },
    },
  };
  patch(raw);
  return parseHostConfig(raw, "reload-test.json", { rootDir: repoRoot });
}

describe("online reload", () => {
  it("fingerprints only what changes an engine's launch and lists restart-only differences", () => {
    const base = makeConfig();
    const metadata = makeConfig((raw) => {
      raw.enable["qwen3.8"].description = "primary";
      raw.enable["qwen-image-21"].tags = ["art"];
      raw.endpoints = { openai: { chat: { primary: "qwen3.8" } } };
      raw.devices.gpu0.home = "sd-main";
      raw.policy = { exclusivity: { mode: "per-device" } };
    });
    for (const key of [
      "llama:qwen3.8",
      "runtime:sd-main",
      "runtime:audio-cpu",
    ]) {
      assert.equal(
        launchFingerprint(metadata, key),
        launchFingerprint(base, key),
        key,
      );
    }
    assert.deepEqual(reloadBlockers(base, metadata), []);

    const args = makeConfig(
      (raw) => (raw.enable["qwen3.8"].args = ["--flash-attn", "on"]),
    );
    assert.notEqual(
      launchFingerprint(args, "llama:qwen3.8"),
      launchFingerprint(base, "llama:qwen3.8"),
    );
    assert.equal(
      launchFingerprint(args, "runtime:sd-main"),
      launchFingerprint(base, "runtime:sd-main"),
    );

    // Attaching a model to a router changes its preset; adding an sd recipe does not touch the sd server.
    const attached = makeConfig(
      (raw) => (raw.enable.lfm3.residency = "pinned"),
    );
    assert.notEqual(
      launchFingerprint(attached, "runtime:audio-cpu"),
      launchFingerprint(base, "runtime:audio-cpu"),
    );
    const removed = makeConfig((raw) => {
      delete raw.enable["qwen-image-21"];
      delete raw.enable["qwen3.8"];
      delete raw.devices.gpu0.home;
    });
    assert.equal(
      launchFingerprint(removed, "runtime:sd-main"),
      launchFingerprint(base, "runtime:sd-main"),
    );
    assert.equal(launchFingerprint(removed, "llama:qwen3.8"), null);

    const moved = makeConfig((raw) => {
      raw.listen = { port: 9999 };
      raw.devices.gpu0.uuid = "GPU-1";
      raw.devices.gpu1 = { kind: "gpu", uuid: "GPU-2", reserveMiB: 512 };
    });
    assert.deepEqual(reloadBlockers(base, moved), [
      "listen",
      "devices.gpu0",
      "devices.gpu1",
    ]);

    // Switching device sharing mode is a reload blocker; tuning capacityMiB, memMiB, or swapIdleUnloadMs reloads online.
    const budgeted = makeConfig((raw) => {
      raw.devices.gpu1 = { kind: "gpu", uuid: "GPU-1", sharing: "budget", capacityMiB: 15500, reserveMiB: 512 };
      raw.runtimes.aux = {
        adapter: "llama-router",
        binary: "llama",
        devices: { gpu1: { sharing: "budget", memMiB: 512 } },
        swapIdleUnloadMs: 60_000,
      };
      raw.enable.lfm3 = { recipe: "audio/lfm3-audio", runtime: "aux", memMiB: 2300 };
    });
    const tuned = makeConfig((raw) => {
      raw.devices.gpu1 = { kind: "gpu", uuid: "GPU-1", sharing: "budget", capacityMiB: 15000, reserveMiB: 512 };
      raw.runtimes.aux = {
        adapter: "llama-router",
        binary: "llama",
        devices: { gpu1: { sharing: "budget", memMiB: 600 } },
        swapIdleUnloadMs: 120_000,
      };
      raw.enable.lfm3 = { recipe: "audio/lfm3-audio", runtime: "aux", memMiB: 2500 };
    });
    assert.deepEqual(reloadBlockers(budgeted, tuned), []);
    assert.equal(
      launchFingerprint(tuned, "runtime:aux"),
      launchFingerprint(budgeted, "runtime:aux"),
      "calibrating memMiB / swapIdleUnloadMs must not restart a running engine",
    );

    const modeSwapped = makeConfig((raw) => {
      raw.devices.gpu1 = { kind: "gpu", uuid: "GPU-1", sharing: "budget", capacityMiB: 15500, reserveMiB: 512 };
      raw.runtimes.aux = {
        adapter: "llama-router",
        binary: "llama",
        devices: { gpu1: { sharing: "exclusive" } },
      };
      raw.enable.lfm3 = { recipe: "audio/lfm3-audio", runtime: "aux" };
    });
    assert.notEqual(
      launchFingerprint(modeSwapped, "runtime:aux"),
      launchFingerprint(budgeted, "runtime:aux"),
      "switching a claim between exclusive and budget must restart the engine",
    );

    const sharingChanged = makeConfig((raw) => {
      raw.devices.gpu0.sharing = "budget";
      raw.devices.gpu0.capacityMiB = 31500;
    });
    assert.deepEqual(reloadBlockers(base, sharingChanged), ["devices.gpu0"]);
  });

  it("lists the host paths each engine reads", () => {
    const cfg = makeConfig();
    const qwen = cfg.enabled["qwen3.8"]!;
    assert.ok(qwen.adapter === "llama");
    assert.deepEqual(
      launchFiles(cfg, "llama:qwen3.8"),
      Object.values(qwen.files).map((f) => f.path),
    );
    assert.ok(launchFiles(cfg, "llama:qwen3.8").includes(qwen.model));
    const sd = cfg.runtimes["sd-main"]!;
    assert.ok(sd.adapter === "sd");
    assert.deepEqual(launchFiles(cfg, "runtime:sd-main"), [sd.modelDir]);
    const lfm3 = cfg.enabled.lfm3!;
    assert.ok(lfm3.adapter === "llama-router-model");
    assert.deepEqual(
      launchFiles(cfg, "runtime:audio-cpu"),
      Object.values(lfm3.files).map((f) => f.path),
    );
    assert.deepEqual(launchFiles(cfg, "llama:nope"), []);
  });

  it("keeps the running config on a bad or restart-only file and swaps every component on success", async () => {
    const current = makeConfig();
    let next: () => ResolvedConfig = () => {
      throw new Error("enable.x: unknown recipe");
    };
    const applied: string[] = [];
    const unavailable = new Map([["stale", "gone"]]);
    const reloader = new Reloader({
      current,
      load: async () => next(),
      scheduler: {
        applyConfig: async (c, beforePump) => {
          applied.push(`scheduler:${c.configPath}`);
          beforePump?.();
          applied.push(`pump:avail=${!unavailable.has("stale")}`);
          return { restarted: ["llama:qwen3.8"] };
        },
      },
      components: [
        { applyConfig: (c) => applied.push(`gateway:${c.configPath}`) },
      ],
      unavailable,
      log: noopLog,
    });

    await assert.rejects(
      () => reloader.reload("test"),
      (e: unknown) =>
        e instanceof RejectedError &&
        e.status === 400 &&
        /unknown recipe/.test(e.message) &&
        /stays active/.test(e.message),
    );
    next = () => makeConfig((raw) => (raw.listen = { port: 9999 }));
    await assert.rejects(
      () => reloader.reload("test"),
      (e: unknown) =>
        e instanceof RejectedError &&
        e.status === 409 &&
        (e.extra?.blockers as string[])[0] === "listen",
    );
    assert.equal(reloader.config, current);
    assert.deepEqual(applied, []);
    assert.equal(unavailable.get("stale"), "gone");

    next = () =>
      makeConfig(
        (raw) => (raw.enable["qwen3.8"].args = ["--flash-attn", "on"]),
      );
    const [a, b] = await Promise.all([
      reloader.reload("one"),
      reloader.reload("two"),
    ]);
    assert.equal(a, b, "concurrent reloads share one run");
    assert.deepEqual(a.restarted, ["llama:qwen3.8"]);
    assert.deepEqual(applied, [
      "scheduler:reload-test.json",
      "gateway:reload-test.json",
      "pump:avail=true",
    ]);
    assert.notEqual(reloader.config, current);
    assert.equal(
      unavailable.has("stale"),
      false,
      "availability map is replaced in place",
    );
    assert.ok(
      unavailable.has("qwen3.8"),
      "missing model files are reported for the new config",
    );
  });

  it("keeps running config and valid routes when reload introduces HTTP openai-images or raw llama-router bindings", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-reload-ep-"));
    try {
      const recipesDir = join(tmp, "recipes");
      mkdirSync(join(recipesDir, "t"), { recursive: true });
      const m = join(tmp, "m.gguf");
      writeFileSync(m, "m");
      writeFileSync(
        join(recipesDir, "t/http-img.json"),
        JSON.stringify({
          adapter: "http",
          binary: "fake-http",
          files: { model: m },
          command: ["--port", "{port}"],
          health: { path: "/health", expectStatus: 200 },
          protocols: ["upstream", "openai-images"],
        }),
      );

      const makeLocal = (patch: (raw: Record<string, any>) => void = () => {}) =>
        makeConfig((raw) => {
          raw.recipeDirs = [recipesDir, "recipes"];
          raw.binaries["fake-http"] = "/usr/bin/fake-http";
          raw.enable["http-img"] = { recipe: "t/http-img", devices: ["cpu"] };
          raw.endpoints = {
            openai: { chat: { primary: "qwen3.8" } },
            upstream: { sd: "sd-main", rawimg: "http-img" },
          };
          patch(raw);
        });

      const current = makeLocal();
      let nextCfg: () => ResolvedConfig = () => current;
      const applied: string[] = [];
      const unavailable = new Map<string, string>([["qwen3.8", "missing weights"]]);
      const reloader = new Reloader({
        current,
        load: async () => nextCfg(),
        scheduler: {
          applyConfig: async (c, beforePump) => {
            applied.push(`scheduler:${c.configPath}`);
            beforePump?.();
            return { restarted: [] };
          },
        },
        components: [{ applyConfig: (c) => applied.push(`gateway:${c.configPath}`) }],
        unavailable,
        log: noopLog,
      });

      const assertUnchanged = () => {
        assert.equal(reloader.config, current);
        assert.equal(reloader.config.endpoints.upstream.rawimg, "http-img");
        assert.equal(reloader.config.endpoints.openai.images.bad, undefined);
        assert.equal(reloader.config.endpoints.upstream.badrouter, undefined);
        assert.equal(applied.length, 0, "scheduler and components must not be touched on rejected reload");
        assert.deepEqual([...unavailable], [["qwen3.8", "missing weights"]]);
      };

      // 1. Adding an HTTP openai-images binding on an otherwise valid config must fail 400.
      nextCfg = () =>
        makeLocal((raw) => {
          raw.endpoints.openai.images = { bad: "http-img" };
        });
      await assert.rejects(
        () => reloader.reload("bad-http-images"),
        (e: unknown) =>
          e instanceof RejectedError &&
          e.status === 400 &&
          /endpoints\.openai\.images\.bad/.test(e.message) &&
          /"http-img"/.test(e.message) &&
          /sd-recipe/.test(e.message) &&
          /stays active/.test(e.message),
      );
      assertUnchanged();

      // 2. Independently, adding a raw upstream binding to a llama-router runtime must fail 400.
      nextCfg = () =>
        makeLocal((raw) => {
          raw.endpoints.upstream.badrouter = "audio-cpu";
        });
      await assert.rejects(
        () => reloader.reload("bad-raw-router"),
        (e: unknown) =>
          e instanceof RejectedError &&
          e.status === 400 &&
          /endpoints\.upstream\.badrouter/.test(e.message) &&
          /"audio-cpu"/.test(e.message) &&
          /stays active/.test(e.message),
      );
      assertUnchanged();
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});
