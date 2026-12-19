import assert from "node:assert/strict";
import {
  mkdirSync,
  mkdtempSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, describe, it } from "node:test";
import type { DeviceSpec } from "../config/types.ts";
import {
  buildLaunch,
  deviceEnv,
  effectiveIsolation,
  fileMounts,
} from "./isolation.ts";

const gpu0: DeviceSpec = {
  id: "gpu0",
  kind: "gpu",
  uuid: "GPU-aaaa",
  sharing: "exclusive",
  reserveMiB: 512,
  idleUnloadMs: 0,
  freedMs: 10000,
  freeMs: 5000,
};
const gpu1: DeviceSpec = {
  id: "gpu1",
  kind: "gpu",
  uuid: "GPU-bbbb",
  sharing: "exclusive",
  reserveMiB: 512,
  idleUnloadMs: 0,
  freedMs: 10000,
  freeMs: 5000,
};
const cpu: DeviceSpec = {
  id: "cpu",
  kind: "cpu",
  uuid: "",
  sharing: "exclusive",
  reserveMiB: 8192,
  idleUnloadMs: 0,
  cpus: "12-19",
  memoryHighMiB: 24576,
  freedMs: 10000,
  freeMs: 5000,
};

describe("isolation", () => {
  it("builds CUDA_VISIBLE_DEVICES for single-GPU, multi-GPU, and CPU-only launches", () => {
    assert.equal(deviceEnv([gpu0], {}).CUDA_VISIBLE_DEVICES, "GPU-aaaa");
    assert.equal(
      deviceEnv([gpu0, gpu1], {}).CUDA_VISIBLE_DEVICES,
      "GPU-aaaa,GPU-bbbb",
    );
    assert.equal(deviceEnv([cpu], {}).CUDA_VISIBLE_DEVICES, "");
    assert.equal(deviceEnv([gpu0, cpu], {}).CUDA_VISIBLE_DEVICES, "GPU-aaaa");
  });

  it("direct mode wraps with taskset only when CPUs are configured or inherited", () => {
    const plain = buildLaunch({
      name: "qwen",
      bin: "/usr/bin/llama-server",
      args: ["-m", "/m.gguf"],
      env: {},
      devices: [gpu0],
      isolation: { mode: "direct" },
      modelsDir: "/srv/models",
    });
    assert.deepEqual(plain.cmd, ["/usr/bin/llama-server", "-m", "/m.gguf"]);
    assert.equal(plain.scopeUnit, undefined);

    const onCpu = buildLaunch({
      name: "audio",
      bin: "/usr/bin/llama-server",
      args: ["--models-preset", "/a.ini"],
      env: {},
      devices: [cpu],
      isolation: { mode: "direct" },
      modelsDir: "/srv/models",
    });
    assert.deepEqual(onCpu.cmd, [
      "taskset",
      "-c",
      "12-19",
      "/usr/bin/llama-server",
      "--models-preset",
      "/a.ini",
    ]);
  });

  it("systemd-scope builds cgroup v2 properties inheriting CPU device defaults unless overridden", () => {
    const inherited = effectiveIsolation(
      { mode: "systemd-scope", ioWeight: 100 },
      [cpu],
    );
    assert.equal(inherited.allowedCpus, "12-19");
    assert.equal(inherited.memoryHighMiB, 24576);

    const built = buildLaunch(
      {
        name: "gpu0+cpu/big-moe",
        bin: "/usr/bin/llama-server",
        args: ["-c", "32768"],
        env: {},
        devices: [gpu0, cpu],
        isolation: {
          mode: "systemd-scope",
          allowedCpus: "0-15",
          memoryHighMiB: 49152,
          memoryMaxMiB: 57344,
          cpuWeight: 80,
          ioWeight: 100,
        },
        modelsDir: "/srv/models",
      },
      "abc123",
    );
    assert.equal(
      built.scopeUnit,
      "model-service-gpu0-cpu-big-moe-abc123.scope",
    );
    assert.deepEqual(built.cmd, [
      "systemd-run",
      "--user",
      "--scope",
      "--collect",
      "--unit",
      "model-service-gpu0-cpu-big-moe-abc123.scope",
      "-p",
      "AllowedCPUs=0-15",
      "-p",
      "CPUWeight=80",
      "-p",
      "MemoryHigh=49152M",
      "-p",
      "MemoryMax=57344M",
      "-p",
      "IOWeight=100",
      "--",
      "/usr/bin/llama-server",
      "-c",
      "32768",
    ]);
  });

  it("container mode emits docker --gpus and podman CDI --device flags with read-only models mount", () => {
    const docker = buildLaunch(
      {
        name: "vllm",
        bin: "python",
        args: ["-m", "vllm"],
        env: { FOO: "1" },
        devices: [gpu0, gpu1],
        isolation: {
          mode: "container",
          memoryMaxMiB: 32768,
          container: {
            runtime: "docker",
            image: "vllm/vllm:latest",
            network: "host",
          },
        },
        modelsDir: "/srv/models",
        mounts: [{ host: "/tmp/work", container: "/tmp/work" }],
      },
      "111222",
    );
    assert.deepEqual(docker.container, {
      runtime: "docker",
      name: "model-service-vllm-111222",
    });
    assert.equal(docker.cmd[0], "docker");
    assert.ok(docker.cmd.includes("--gpus"));
    assert.ok(docker.cmd.includes("device=GPU-aaaa,GPU-bbbb"));
    assert.ok(docker.cmd.includes("/srv/models:/srv/models:ro"));
    assert.ok(docker.cmd.includes("/tmp/work:/tmp/work"));
    assert.ok(docker.cmd.includes("FOO=1"));

    const podman = buildLaunch(
      {
        name: "vllm",
        bin: "python",
        args: [],
        env: {},
        devices: [gpu0],
        isolation: {
          mode: "container",
          memoryHighMiB: 16384,
          container: {
            runtime: "podman",
            image: "vllm:latest",
            network: "none",
          },
        },
        modelsDir: "/srv/models",
      },
      "333444",
    );
    assert.equal(podman.cmd[0], "podman");
    assert.ok(podman.cmd.includes("--device"));
    assert.ok(podman.cmd.includes("nvidia.com/gpu=GPU-aaaa"));
    assert.ok(podman.cmd.includes("--memory-reservation"));
    assert.ok(podman.cmd.includes("16384m"));
  });

  it("container mode mounts the directories of files outside modelsDir read-only, following symlinks", () => {
    const root = mkdtempSync(join(tmpdir(), "ms-iso-"));
    after(() => rmSync(root, { recursive: true, force: true }));
    const modelsDir = join(root, "models");
    const sdRoot = join(root, "sdroot");
    const extra = join(root, "extra", "loras");
    const target = join(root, "nfs", "big");
    for (const d of [
      join(modelsDir, "hf", "org", "repo"),
      join(sdRoot, "loras"),
      extra,
      target,
    ])
      mkdirSync(d, { recursive: true });
    writeFileSync(join(modelsDir, "hf", "org", "repo", "m.gguf"), "x");
    writeFileSync(join(extra, "a.safetensors"), "x");
    writeFileSync(join(extra, "b.safetensors"), "x");
    writeFileSync(join(target, "huge.gguf"), "x");
    symlinkSync(join(target, "huge.gguf"), join(root, "extra", "link.gguf"));

    const mounts = fileMounts(
      [modelsDir, join(root, "work")],
      [
        join(modelsDir, "hf", "org", "repo", "m.gguf"), // inside modelsDir: nothing to add
        join(extra, "a.safetensors"),
        join(extra, "b.safetensors"), // same directory: one mount
        join(root, "extra", "link.gguf"), // symlink: its own directory collapses into /extra, target dir is added
        join(root, "work", "out.png"), // under an explicit mount
        join(root, "missing", "m.gguf"), // skipped
        sdRoot, // a directory mounts itself
      ],
    );
    assert.deepEqual(mounts, [
      {
        host: join(root, "extra"),
        container: join(root, "extra"),
        readonly: true,
      },
      { host: target, container: target, readonly: true },
      { host: sdRoot, container: sdRoot, readonly: true },
    ]);

    const built = buildLaunch({
      name: "sd",
      bin: "sd-server",
      args: ["--model-dir", sdRoot],
      env: {},
      devices: [gpu0],
      isolation: {
        mode: "container",
        container: { runtime: "docker", image: "sd:latest" },
      },
      modelsDir,
      files: [sdRoot, join(extra, "a.safetensors")],
    });
    const volumes = built.cmd.filter((_, i) => built.cmd[i - 1] === "-v");
    assert.deepEqual(volumes, [
      `${modelsDir}:${modelsDir}:ro`,
      `${extra}:${extra}:ro`,
      `${sdRoot}:${sdRoot}:ro`,
    ]);
  });
});
