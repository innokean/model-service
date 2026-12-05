import assert from "node:assert/strict";
import { linkSync, mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { describe, it } from "node:test";
import { loadConfig } from "../config/loader.ts";
import { repoRoot } from "../config/paths.ts";
import { checkModels, modelPlan, serviceStopped } from "./index.ts";

describe("models planner & checker", () => {
  it("deduplicates shared canonical files across qwen-image-21 and qwen-image-21-turbo", () => {
    const cfg = loadConfig(join(repoRoot, "config/host.json"));
    const plan = modelPlan(cfg, ["qwen-image-21", "qwen-image-21-turbo"]);
    // 2 distinct diffusion models + 3 shared (llm, llm_vision, vae) = 5 canonical files
    assert.equal(plan.length, 5);
    const sharedLlm = plan.find((f) => f.file?.includes("Qwen3VL-8B-Instruct-Q4_K_M.gguf"));
    assert.ok(sharedLlm);
    assert.deepEqual(sharedLlm.selections.sort(), ["qwen-image-21", "qwen-image-21-turbo"]);
    assert.equal(sharedLlm.links.length, 1);
  });

  it("checkModels verifies hard links and rejects missing, empty, stale-inode, or symlinked destinations", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ms-models-test-"));
    try {
      const cfg = loadConfig(join(repoRoot, "config/host.json"));
      const modelsDir = join(tmp, "models");
      const sdRoot = join(modelsDir, "derived/sdroot");
      const patched = { ...cfg, modelsDir, sdRoot };
      // Re-resolve paths into temp modelsDir
      const plan = modelPlan(loadConfig(join(repoRoot, "config/host.json")), ["qwen-image-21"]).map((r) => ({
        ...r,
        path: r.path.replace(cfg.modelsDir, modelsDir),
        links: r.links.map((l) => l.replace(cfg.sdRoot, sdRoot)),
      }));

      // Missing initially
      assert.equal(checkModels(plan, modelsDir, sdRoot).ok, false);

      // Populate canonical files and hard links
      for (const f of plan) {
        mkdirSync(dirname(f.path), { recursive: true });
        writeFileSync(f.path, "weights");
        for (const l of f.links) {
          mkdirSync(dirname(l), { recursive: true });
          linkSync(f.path, l);
        }
      }
      assert.equal(checkModels(plan, modelsDir, sdRoot).ok, true);

      // Replace one link with a separate copy (stale inode) -> must fail
      const targetLink = plan[0]!.links[0]!;
      rmSync(targetLink);
      writeFileSync(targetLink, "weights");
      const stale = checkModels(plan, modelsDir, sdRoot);
      assert.equal(stale.ok, false);
      assert.ok(stale.errors.some((e) => e.includes("stale inode")));

      // Replace with symlink -> must fail
      rmSync(targetLink);
      symlinkSync(plan[0]!.path, targetLink);
      const sym = checkModels(plan, modelsDir, sdRoot);
      assert.equal(sym.ok, false);
      assert.ok(sym.errors.some((e) => e.includes("symlink")));

      void patched;
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("serviceStopped fails when the singleton socket is listening and succeeds once closed", async () => {
    const sock = `\0model-service-test-${process.pid}-${Date.now()}`;
    await serviceStopped(sock);
    const server = createServer();
    await new Promise<void>((res) => server.listen({ path: sock }, () => res()));
    try {
      await assert.rejects(() => serviceStopped(sock), /model-service is running/);
    } finally {
      await new Promise<void>((res) => server.close(() => res()));
    }
    await serviceStopped(sock);
  });
});
