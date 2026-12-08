import { spawn, spawnSync } from "node:child_process";
import {
  accessSync,
  constants,
  copyFileSync,
  existsSync,
  linkSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  rmSync,
  statfsSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { createConnection } from "node:net";
import { dirname, join, relative, resolve } from "node:path";
import { inside, repoRoot, requiredFiles, resolveExecutable, resolveFile, sdModelId } from "../config/paths.ts";
import type { ModelRef, Requirement, ResolvedConfig, ResolvedFile, SdRuntimeSpec } from "../config/types.ts";

export const SINGLETON_SOCKET = "\0model-service";

/**
 * Locate the Hugging Face CLI executable:
 * 1. Explicit HF_BIN override,
 * 2. Repo-local venv (<root>/tools/hf/.venv/bin/hf, initialized via `uv`),
 * 3. `hf` on PATH.
 * Returns null if none is executable.
 */
export function resolveHfBin(root = repoRoot): string | null {
  const isExec = (p: string) => {
    try {
      accessSync(p, constants.X_OK);
      return statSync(p).isFile();
    } catch {
      return false;
    }
  };
  if (process.env.HF_BIN !== undefined) {
    if (!process.env.HF_BIN.trim()) throw new Error("HF_BIN must not be empty");
    const p = resolveExecutable(process.env.HF_BIN, root);
    return isExec(p) ? p : null;
  }
  const venvBin = join(root, "tools/hf/.venv/bin/hf");
  if (isExec(venvBin)) return venvBin;
  const onPath = process.env.PATH?.split(":").map((dir) => join(dir, "hf")).find(isExec);
  return onPath ?? null;
}

/**
 * Initialize or sync the repo-local Hugging Face CLI venv under `tools/hf/.venv` using `uv`.
 * Uses `--locked` whenever `tools/hf/uv.lock` is present. Does not touch system Python.
 */
export function ensureHfVenv(root = repoRoot): string {
  const projectDir = resolve(root, "tools/hf");
  if (!existsSync(join(projectDir, "pyproject.toml"))) {
    throw new Error(`missing ${join(projectDir, "pyproject.toml")}`);
  }
  const uvCheck = spawnSync("uv", ["--version"], { stdio: "ignore", timeout: 10_000 });
  if (uvCheck.error || uvCheck.status !== 0) {
    throw new Error("uv is required to initialize tools/hf/.venv (install uv, or install hf on PATH / set HF_BIN)");
  }
  const args = ["sync", ...(existsSync(join(projectDir, "uv.lock")) ? ["--locked"] : []), "--project", projectDir];
  const sync = spawnSync("uv", args, { stdio: "inherit", timeout: 300_000 });
  if (sync.error || sync.status !== 0) {
    throw new Error(`uv ${args.join(" ")} failed (${sync.error?.message ?? `exit ${sync.status}`})`);
  }
  const bin = join(projectDir, ".venv/bin/hf");
  accessSync(bin, constants.X_OK);
  return bin;
}

function referenceFiles(ref: ModelRef, modelsDirPath: string, link?: string): (ResolvedFile & { links: string[] })[] {
  const primary = resolveFile(ref, modelsDirPath);
  return requiredFiles(ref, modelsDirPath).map((f) => ({
    ...f,
    links: !link ? [] : [f.path === primary.path ? link : join(dirname(link), relative(dirname(primary.path), f.path))],
  }));
}

export interface PlanOptions {
  /** Include recipe `loras` adapters (default true). Startup checks sd entries without them, since sd adapters are optional per request. */
  loras?: boolean;
}

/**
 * Build a deduplicated requirement plan for the selected enabled IDs (defaults to all enabled entries).
 * Multiple recipes sharing canonical HF files produce one canonical requirement with all derived links.
 */
export function modelPlan(cfg: ResolvedConfig, requested?: string[], options: PlanOptions = {}): Requirement[] {
  const allIds = Object.keys(cfg.enabled);
  const chosen = requested && requested.length ? (requested.includes("all") ? allIds : requested) : allIds;
  if (!chosen.length) throw new Error("no enabled recipes selected; enable recipes in host.json or pass IDs");
  for (const id of chosen) {
    if (!cfg.enabled[id]) throw new Error(`unknown enabled recipe "${id}"; available: ${allIds.join(", ")}`);
  }
  const items: PlanItem[] = [];
  for (const id of chosen) {
    const entry = cfg.enabled[id]!;
    const sdDir = entry.adapter === "sd-recipe" ? (cfg.runtimes[entry.runtime] as SdRuntimeSpec).modelDir : undefined;
    for (const [slot, ref] of Object.entries(entry.fileRefs)) {
      items.push({ id, ref, ...(sdDir ? { sdDir, modelId: sdModelId(slot, ref, cfg.modelsDir) } : {}) });
    }
    if (options.loras !== false && "loras" in entry) {
      for (const loraId of Object.keys(entry.loras)) items.push(loraItem(cfg, id, loraId));
    }
  }
  return planItems(cfg, items);
}

/** Requirement plan for one adapter of one entry: what `models check <id>` would report for it alone. */
export function loraPlan(cfg: ResolvedConfig, entryId: string, loraId: string): Requirement[] {
  return planItems(cfg, [loraItem(cfg, entryId, loraId)]);
}

interface PlanItem {
  id: string;
  ref: ModelRef;
  /** sd entries: runtime model dir and the category-relative link id to create under it. */
  sdDir?: string;
  modelId?: string;
}

function loraItem(cfg: ResolvedConfig, entryId: string, loraId: string): PlanItem {
  const entry = cfg.enabled[entryId];
  if (!entry || !("loras" in entry)) throw new Error(`"${entryId}" has no adapters`);
  const lora = entry.loras[loraId];
  if (!lora) throw new Error(`unknown adapter "${loraId}" on "${entryId}"`);
  const sdDir = entry.adapter === "sd-recipe" ? (cfg.runtimes[entry.runtime] as SdRuntimeSpec).modelDir : undefined;
  return { id: entryId, ref: lora.ref, ...(sdDir ? { sdDir, modelId: lora.modelId! } : {}) };
}

function planItems(cfg: ResolvedConfig, items: PlanItem[]): Requirement[] {
  const files = new Map<string, Requirement>();
  const links = new Map<string, string>();
  for (const { id, ref, sdDir, modelId } of items) {
    const link = sdDir ? join(sdDir, modelId!) : undefined;
    for (const file of referenceFiles(ref, cfg.modelsDir, link)) {
      const old = files.get(file.path);
      if (old && (old.source !== file.source || old.revision !== file.revision)) {
        throw new Error(
          `incompatible requests for ${file.path}: ${old.source}@${old.revision ?? "unpinned"} and ${file.source}@${file.revision ?? "unpinned"}`,
        );
      }
      const item = old ?? { ...file, selections: [], links: [] };
      if (!item.selections.includes(id)) item.selections.push(id);
      for (const target of file.links) {
        if (sdDir && !inside(sdDir, target)) throw new Error(`companion link escapes sd root: ${target}`);
        const prior = links.get(target);
        if (prior && prior !== file.path) throw new Error(`sd model id collision: ${target}`);
        links.set(target, file.path);
        if (!item.links.includes(target)) item.links.push(target);
      }
      files.set(file.path, item);
    }
  }
  return [...files.values()];
}

/** Reject redirection through existing directory symlinks, not just lexical ../ traversal. */
function safeDestination(root: string, path: string) {
  if (!inside(root, path)) throw new Error(`destination escapes ${root}: ${path}`);
  let parent = path;
  while (!existsSync(parent)) {
    const next = dirname(parent);
    if (next === parent) break;
    parent = next;
  }
  let base = root;
  while (!existsSync(base)) base = dirname(base);
  if (!inside(realpathSync(base), realpathSync(parent))) throw new Error(`symlink escapes model root: ${path}`);
  let current = path;
  while (inside(root, current)) {
    try {
      if (lstatSync(current).isSymbolicLink()) throw new Error(`symlink model destination needs manual attention: ${current}`);
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== "ENOENT") throw e;
    }
    if (current === root) break;
    current = dirname(current);
  }
}

export function sameFile(a: string, b: string): boolean {
  try {
    const x = statSync(a);
    const y = statSync(b);
    return x.dev === y.dev && x.ino === y.ino;
  } catch {
    return false;
  }
}

/** Read HF download metadata commit hash when present; enforces exact match if a 40-char revision is pinned. */
function provenance(f: ResolvedFile, modelsDirPath: string): string {
  if (!f.repo) return "local";
  let recorded: string | undefined;
  try {
    recorded = readFileSync(join(modelsDirPath, "hf", f.repo, ".cache/huggingface/download", `${f.file}.metadata`), "utf8")
      .split(/\r?\n/)[0]
      ?.trim();
  } catch {
    /* Manually placed or reused files may have no HF metadata. */
  }
  const hasRecordedSha = !!(recorded && /^[a-f0-9]{40}$/i.test(recorded));
  const pinnedSha = !!(f.revision && /^[a-f0-9]{40}$/i.test(f.revision));
  if (pinnedSha && hasRecordedSha && recorded!.toLowerCase() !== f.revision!.toLowerCase()) {
    throw new Error(
      `revision conflict for ${f.path}: requested ${f.revision}, recorded ${recorded}; inspect and obtain approval before manual replacement`,
    );
  }
  if (hasRecordedSha) {
    return pinnedSha ? `hf commit ${recorded!.slice(0, 12)}, pinned` : `hf commit ${recorded!.slice(0, 12)}`;
  }
  return "untracked";
}

export function checkModels(
  plan: Requirement[],
  modelsDirPath: string,
  sdRootPath = join(modelsDirPath, "derived/sdroot"),
): { ok: boolean; lines: string[]; errors: string[]; missing: Requirement[] } {
  const lines: string[] = [];
  const errors: string[] = [];
  const missing: Requirement[] = [];
  for (const f of plan) {
    let filePresent = false;
    try {
      if (f.repo) safeDestination(modelsDirPath, f.path);
      accessSync(f.path, constants.R_OK);
      if (!statSync(f.path).isFile() || statSync(f.path).size === 0) throw new Error("not a nonempty file");
      filePresent = true;
      lines.push(`present (${provenance(f, modelsDirPath)}): ${f.path} [${f.selections.join(", ")}]`);
    } catch (e) {
      if (!filePresent) missing.push(f);
      const error = `unavailable: ${f.path} (${(e as Error).message})`;
      errors.push(error);
      lines.push(error);
    }
    for (const link of f.links) {
      try {
        safeDestination(sdRootPath, link);
        if (!sameFile(f.path, link)) throw new Error("missing or stale inode");
        lines.push(`linked: ${link}`);
      } catch (e) {
        const error = `missing/stale link: ${link} -> ${f.path} (${(e as Error).message})`;
        errors.push(error);
        lines.push(error);
      }
    }
  }
  return { ok: errors.length === 0, lines, errors, missing };
}

export function downloadArgs(f: ResolvedFile, files: string[], localDir: string): string[] {
  if (!f.repo) throw new Error(`local file has no HF download: ${f.path}`);
  return ["download", f.repo, ...files, ...(f.revision ? ["--revision", f.revision] : []), "--local-dir", localDir];
}

export function hfCommand(f: ResolvedFile, modelsDirPath: string, hfBin = resolveHfBin() ?? "hf"): string | undefined {
  return f.repo
    ? [hfBin, ...downloadArgs(f, [f.file!], join(modelsDirPath, "hf", f.repo))].map((s) => JSON.stringify(s)).join(" ")
    : undefined;
}

/** Whether a model-service daemon holds the singleton socket. Throws when that cannot be established. */
export function serviceRunning(socketPath = SINGLETON_SOCKET): Promise<boolean> {
  return new Promise<boolean>((resolve, reject) => {
    const socket = createConnection({ path: socketPath });
    socket.setTimeout(1000);
    socket.once("connect", () => {
      socket.destroy();
      resolve(true);
    });
    socket.once("timeout", () => {
      socket.destroy();
      reject(new Error("cannot establish whether model-service is running"));
    });
    socket.once("error", (e: NodeJS.ErrnoException) => (e.code === "ECONNREFUSED" || e.code === "ENOENT" ? resolve(false) : reject(e)));
  });
}

/** Unit and systemd updates still need the daemon stopped (installing model files does not). */
export async function serviceStopped(socketPath = SINGLETON_SOCKET): Promise<void> {
  if (await serviceRunning(socketPath)) throw new Error("model-service is running; stop it explicitly before changing the service unit");
}

function runHf(args: string[], hfBin: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const child = spawn(hfBin, args, { stdio: "inherit", shell: false });
    child.once("error", reject);
    child.once("exit", (code, signal) => (code === 0 ? resolve() : reject(new Error(`hf download failed (${signal ?? code})`))));
  });
}

/** Exercise actual directory writes rather than relying on permission bits alone. */
export function checkWritableDirectory(path: string): void {
  mkdirSync(path, { recursive: true });
  const probe = mkdtempSync(join(path, ".model-service-preflight-"));
  try {
    writeFileSync(join(probe, "write"), "", { flag: "wx" });
  } finally {
    rmSync(probe, { recursive: true, force: true });
  }
}

async function downloadSize(f: Requirement): Promise<bigint | undefined> {
  try {
    const endpoint = (process.env.HF_ENDPOINT ?? "https://huggingface.co").replace(/\/$/, "");
    const response = await fetch(
      `${endpoint}/${f.repo}/resolve/${encodeURIComponent(f.revision ?? "main")}/${f.file!.split("/").map(encodeURIComponent).join("/")}`,
      {
        method: "HEAD",
        redirect: "manual",
        signal: AbortSignal.timeout(5000),
        headers: process.env.HF_TOKEN ? { Authorization: `Bearer ${process.env.HF_TOKEN}` } : {},
      },
    );
    const size = response.headers.get("x-linked-size") ?? (response.ok ? response.headers.get("content-length") : null);
    if ((response.ok || (response.status >= 300 && response.status < 400)) && size && /^\d+$/.test(size) && BigInt(size) > 0n) {
      return BigInt(size);
    }
  } catch {
    /* Offline use, auth, or mirror may make HEAD metadata unavailable. */
  }
  return undefined;
}

async function preflightStorage(plan: Requirement[], modelsDirPath: string, log: (s: string) => void): Promise<void> {
  const probe = mkdtempSync(join(modelsDirPath, ".model-service-preflight-"));
  const source = join(probe, "source");
  try {
    writeFileSync(source, "", { flag: "wx" });
    for (const f of plan) {
      const present = existsSync(f.path);
      const destinations = [...(!present ? [f.path] : []), ...f.links.filter((link) => !sameFile(f.path, link))];
      for (const destination of destinations) {
        mkdirSync(dirname(destination), { recursive: true });
        const target = mkdtempSync(join(dirname(destination), ".model-service-preflight-"));
        try {
          linkSync(present ? f.path : source, join(target, "link"));
        } finally {
          rmSync(target, { recursive: true, force: true });
        }
      }
    }
  } finally {
    rmSync(probe, { recursive: true, force: true });
  }
  const missing = plan.filter((f) => !existsSync(f.path));
  if (!missing.length) return;
  const sizes = await Promise.all(missing.map(downloadSize));
  const known = sizes.reduce<bigint>((sum, size) => sum + (size ?? 0n), 0n);
  const unknown = sizes.filter((size) => size === undefined).length;
  const disk = statfsSync(modelsDirPath, { bigint: true });
  const available = disk.bavail * disk.bsize;
  log(
    `storage estimate: ${known} missing bytes${unknown ? ` plus ${unknown} file(s) of unknown size; total space cannot be verified` : ""}; ${available} bytes available (hard links add no payload copies)`,
  );
  if (known > available) {
    throw new Error(`insufficient space in ${modelsDirPath}: at least ${known} missing bytes required, ${available} available; no downloads started`);
  }
}

/**
 * No replacement mode: existing canonical files and conflicting links are never overwritten, so the
 * installer is safe to run beside a running service; it only ever adds files and links, which the
 * service picks up on its next reload (POST /admin/reload).
 */
export async function installModels(
  plan: Requirement[],
  modelsDirPath: string,
  sdRootPath: string,
  opts: { log?: (s: string) => void } = {},
): Promise<void> {
  const log = opts.log ?? console.log;
  mkdirSync(modelsDirPath, { recursive: true });
  const lock = join(modelsDirPath, ".model-service-install.lock");
  try {
    mkdirSync(lock);
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code !== "EEXIST") throw e;
    let owner = "owner metadata unavailable";
    try {
      owner = readFileSync(join(lock, "owner.json"), "utf8").trim();
    } catch {
      /* Older or incomplete lock. */
    }
    throw new Error(`installer lock exists: ${lock}; ${owner}; confirm no installer is active before removing it`);
  }
  let stage: string | undefined;
  const published: string[] = [];
  try {
    writeFileSync(join(lock, "owner.json"), JSON.stringify({ pid: process.pid, startedAt: new Date().toISOString() }), { flag: "wx" });
    for (const f of plan) {
      if (f.repo) safeDestination(modelsDirPath, f.path);
      else if (!existsSync(f.path)) throw new Error(`missing local file: ${f.path}; provide it explicitly`);
      for (const link of f.links) {
        safeDestination(sdRootPath, link);
        if (existsSync(link) && !sameFile(f.path, link)) {
          throw new Error(`refusing to replace ${link}; inspect it and obtain approval before changing it`);
        }
      }
      if (existsSync(f.path) && (!statSync(f.path).isFile() || statSync(f.path).size === 0)) {
        throw new Error(`existing file needs manual inspection; refusing to replace ${f.path}`);
      }
      if (existsSync(f.path)) {
        accessSync(f.path, constants.R_OK);
        provenance(f, modelsDirPath);
      }
    }
    await preflightStorage(plan, modelsDirPath, log);
    stage = mkdtempSync(join(modelsDirPath, ".model-service-download-"));
    const groups = new Map<string, Requirement[]>();
    for (const f of plan) {
      if (existsSync(f.path)) {
        log(`reuse (${provenance(f, modelsDirPath)}): ${f.path}`);
        continue;
      }
      const key = JSON.stringify([f.repo, f.revision]);
      groups.set(key, [...(groups.get(key) ?? []), f]);
    }
    let groupIndex = 0;
    const hfBin = groups.size > 0 ? resolveHfBin() : null;
    if (groups.size > 0 && !hfBin) {
      throw new Error('hf CLI not found; run "npm run setup -- hf" (requires uv) or install hf on PATH / set HF_BIN');
    }
    for (const group of groups.values()) {
      const downloadRoot = join(stage, String(groupIndex++));
      await runHf(downloadArgs(group[0]!, group.map((f) => f.file!), downloadRoot), hfBin!);
      for (const f of group) {
        const downloaded = join(downloadRoot, f.file!);
        safeDestination(downloadRoot, downloaded);
        if (!statSync(downloaded).isFile() || !statSync(downloaded).size) throw new Error(`hf did not produce ${f.file}`);
        safeDestination(modelsDirPath, f.path);
        mkdirSync(dirname(f.path), { recursive: true });
        linkSync(downloaded, f.path);
        log(`downloaded: ${f.source} -> ${f.path}`);
        const metadata = join(".cache/huggingface/download", `${f.file}.metadata`);
        const metadataDest = join(modelsDirPath, "hf", f.repo!, metadata);
        if (existsSync(join(downloadRoot, metadata)) && !existsSync(metadataDest)) {
          safeDestination(modelsDirPath, metadataDest);
          mkdirSync(dirname(metadataDest), { recursive: true });
          copyFileSync(join(downloadRoot, metadata), metadataDest, constants.COPYFILE_EXCL);
        }
      }
    }
    for (const f of plan) {
      for (const link of f.links) {
        if (sameFile(f.path, link)) continue;
        safeDestination(sdRootPath, link);
        mkdirSync(dirname(link), { recursive: true });
        linkSync(f.path, link);
        published.push(link);
        log(`linked: ${link}`);
      }
    }
  } catch (e) {
    for (const link of published.reverse()) rmSync(link);
    if ((e as NodeJS.ErrnoException).code === "EXDEV") {
      throw new Error("hard link crosses filesystems; download staging, canonical files and their derived links must share a filesystem (no copy was attempted)");
    }
    throw e;
  } finally {
    if (stage) rmSync(stage, { recursive: true, force: true });
    rmSync(lock, { recursive: true });
  }
}
