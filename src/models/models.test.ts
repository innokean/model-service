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
      const init = checkModels(plan, modelsDir, sdRoot);
      assert.equal(init.ok, false);
      assert.equal(init.missing.length, plan.length);

      // Populate canonical files and hard links; write HF metadata on the first file only
      const fakeSha = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";
      for (let i = 0; i < plan.length; i++) {
        const f = plan[i]!;
        mkdirSync(dirname(f.path), { recursive: true });
        writeFileSync(f.path, "weights");
        if (i === 0 && f.repo && f.file) {
          const meta = join(modelsDir, "hf", f.repo, ".cache/huggingface/download", `${f.file}.metadata`);
          mkdirSync(dirname(meta), { recursive: true });
          writeFileSync(meta, `${fakeSha}\netag123\n1700000000\n`);
        }
        for (const l of f.links) {
          mkdirSync(dirname(l), { recursive: true });
          linkSync(f.path, l);
        }
      }
      const present = checkModels(plan, modelsDir, sdRoot);
      assert.equal(present.ok, true);
      assert.equal(present.missing.length, 0);
      assert.ok(present.lines.some((l) => l.includes(`present (hf commit ${fakeSha.slice(0, 12)})`)));
      assert.ok(present.lines.some((l) => l.includes("present (untracked)")));

      // Pinned revision mismatch must still fail and must NOT be treated as missing (never suggest overwriting)
      const mismatched = checkModels([{ ...plan[0]!, revision: "0".repeat(40) }], modelsDir, sdRoot);
      assert.equal(mismatched.ok, false);
      assert.equal(mismatched.missing.length, 0);
      assert.ok(mismatched.errors.some((e) => e.includes("revision conflict")));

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
