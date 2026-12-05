import assert from "node:assert/strict";
import { join } from "node:path";
import { describe, it } from "node:test";
import { cpuList, requiredFiles, resolveFile, safeRelative, sdModelId } from "./paths.ts";

describe("paths", () => {
  it("safeRelative accepts clean paths and rejects traversal, flags, and metacharacters", () => {
    assert.equal(safeRelative("sub/model.gguf"), "sub/model.gguf");
    for (const bad of ["", "/abs/path", "../escape", "a/../b", "-flag", "a\\b", "a?b", "a*b", "a/./b", "a//b"]) {
      assert.throws(() => safeRelative(bad), `should reject ${JSON.stringify(bad)}`);
    }
  });

  it("resolveFile maps hf:// to canonical store and rejects relative local paths or local revisions", () => {
    const mdir = "/srv/models";
    const hf = resolveFile("hf://org/repo/dir/model.gguf", mdir);
    assert.equal(hf.path, join(mdir, "hf/org/repo/dir/model.gguf"));
    assert.equal(hf.repo, "org/repo");
    assert.equal(hf.file, "dir/model.gguf");

    const local = resolveFile("/opt/custom/foo.gguf", mdir);
    assert.equal(local.path, "/opt/custom/foo.gguf");
    assert.equal(local.repo, undefined);

    assert.throws(() => resolveFile("local/foo.gguf", mdir));
    assert.throws(() => resolveFile({ source: "/opt/custom/foo.gguf", revision: "abc123" }, mdir));
  });

  it("requiredFiles expands HF companions under the same repo and revision", () => {
    const rev = "a".repeat(40);
    const files = requiredFiles(
      { source: "hf://org/repo/part-1.gguf", revision: rev, companions: ["part-2.gguf"] },
      "/srv/models",
    );
    assert.equal(files.length, 2);
    assert.equal(files[1]!.path, "/srv/models/hf/org/repo/part-2.gguf");
    assert.equal(files[1]!.revision, rev);
  });

  it("sdModelId maps known categories and rejects unknown slots", () => {
    const id = sdModelId("diffusion_model", "hf://Org/Repo/sub/m.safetensors", "/srv/models");
    assert.equal(id, "diffusion_models/Org/Repo/sub/m.safetensors");
    const named = sdModelId("vae", { source: "/opt/local/v.safetensors", name: "custom/v.safetensors" }, "/srv/models");
    assert.equal(named, "vae/custom/v.safetensors");
    assert.throws(() => sdModelId("unknown_slot", "hf://Org/Repo/a.bin", "/srv/models"));
  });

  it("cpuList parses ranges and rejects reversed or negative ranges", () => {
    assert.deepEqual([...cpuList("0-3,6,8-9")], [0, 1, 2, 3, 6, 8, 9]);
    assert.throws(() => cpuList("8-4"));
    assert.throws(() => cpuList("-1"));
    assert.throws(() => cpuList("0-2-4"));
  });
});
