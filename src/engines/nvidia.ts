import { execFile } from "node:child_process";

/** GPU state read via nvidia-smi (~50 ms per call). */
export interface GpuSnapshot {
  uuid: string;
  usedMiB: number;
  totalMiB: number;
  apps: { pid: number; usedMiB: number }[];
}

export interface GpuProbe {
  snapshot(): Promise<Map<string, GpuSnapshot>>;
}

function run(args: string[]): Promise<string> {
  return new Promise((resolve, reject) => {
    execFile("nvidia-smi", args, { timeout: 10_000 }, (err, stdout, stderr) => {
      if (err) reject(new Error(`nvidia-smi ${args[0]}: ${err.message} ${stderr}`.trim()));
      else resolve(stdout);
    });
  });
}

const rows = (out: string) =>
  out
    .trim()
    .split("\n")
    .filter(Boolean)
    .map((l) => l.split(",").map((c) => c.trim()));

export class NvidiaSmi implements GpuProbe {
  async resolveDevices(
    gpus: Record<string, { uuid: string; capacityMiB?: number }>,
  ): Promise<void> {
    const available = rows(
      await run([
        "--query-gpu=index,uuid,memory.total",
        "--format=csv,noheader,nounits",
      ]),
    );
    const claimed = new Set<string>();
    for (const [id, gpu] of Object.entries(gpus)) {
      const matches = available.filter(
        ([index, uuid]) => gpu.uuid === index || gpu.uuid === uuid,
      );
      if (matches.length !== 1)
        throw new Error(
          `${id}: GPU selector ${gpu.uuid} did not identify exactly one GPU`,
        );
      const uuid = matches[0]![1]!;
      const totalMiB = Number(matches[0]![2]);
      if (claimed.has(uuid))
        throw new Error(`${id}: GPU ${uuid} is configured more than once`);
      if (
        gpu.capacityMiB !== undefined &&
        Number.isFinite(totalMiB) &&
        totalMiB > 0 &&
        gpu.capacityMiB > totalMiB
      ) {
        throw new Error(
          `${id}: capacityMiB (${gpu.capacityMiB}) exceeds GPU total memory (${totalMiB} MiB)`,
        );
      }
      claimed.add(uuid);
      gpu.uuid = uuid;
    }
  }

  async snapshot(): Promise<Map<string, GpuSnapshot>> {
    const [gpus, apps] = await Promise.all([
      run(["--query-gpu=uuid,memory.used,memory.total", "--format=csv,noheader,nounits"]),
      run(["--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"]),
    ]);
    const out = new Map<string, GpuSnapshot>();
    for (const [uuid, used, total] of rows(gpus)) {
      out.set(uuid!, { uuid: uuid!, usedMiB: Number(used), totalMiB: Number(total), apps: [] });
    }
    for (const [uuid, pid, used] of rows(apps)) {
      out.get(uuid!)?.apps.push({ pid: Number(pid), usedMiB: Number(used) || 0 });
    }
    return out;
  }
}
