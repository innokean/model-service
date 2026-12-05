import { accessSync, constants, existsSync, statSync } from "node:fs";
import { loadEnvFile } from "node:process";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import type { ModelRef, ResolvedFile } from "./types.ts";

export const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "../..");

const envFile = join(repoRoot, ".env");
if (!process.env.NODE_TEST_CONTEXT && process.env.MODEL_SERVICE_NO_DOTENV !== "1" && existsSync(envFile)) {
  loadEnvFile(envFile);
}

/** Empty settings are errors, not accidental cwd paths or silently ignored overrides. */
export function setting(name: string, fallback: string): string {
  const value = process.env[name] ?? fallback;
  if (!value.trim()) throw new Error(`${name} must not be empty`);
  return value;
}

/** First non-undefined env var among `names`, rejecting empty strings. */
export function envSetting(names: string[], fallback: string): string {
  for (const name of names) {
    const value = process.env[name];
    if (value !== undefined) {
      if (!value.trim()) throw new Error(`${name} must not be empty`);
      return value;
    }
  }
  return fallback;
}

export function configPath(root = repoRoot): string {
  return resolve(root, envSetting(["MODEL_SERVICE_CONFIG", "BACKEND_CONFIG"], "config/host.json"));
}

export function defaultModelsDir(root = repoRoot, fallback = "./models"): string {
  return resolve(root, envSetting(["MODEL_SERVICE_MODELS_DIR"], fallback));
}

export function safeRelative(path: string): string {
  if (
    !path ||
    path.startsWith("-") ||
    isAbsolute(path) ||
    /[\\\x00-\x1f?#%*\[\]]/.test(path) ||
    path.split("/").some((s) => !s || s === "." || s === "..")
  ) {
    throw new Error(`expected a plain relative file path, got ${JSON.stringify(path)}`);
  }
  return path;
}

export function inside(root: string, path: string): boolean {
  const rel = relative(root, path);
  return rel === "" || (rel !== ".." && !rel.startsWith(`..${sep}`) && !rel.startsWith(sep));
}

export function resolveFile(ref: ModelRef, modelsDirPath: string): ResolvedFile {
  const r = typeof ref === "string" ? { source: ref } : ref;
  if (!r || typeof r.source !== "string") throw new Error("model file needs a source string");
  if (r.revision !== undefined && (typeof r.revision !== "string" || !r.revision.trim() || /[\x00-\x1f]/.test(r.revision))) {
    throw new Error("model revision must be a nonempty string");
  }
  const name = r.name === undefined ? undefined : safeRelative(r.name);
  if (r.source.startsWith("hf://")) {
    const match = /^hf:\/\/([\w.-]+\/[\w.-]+)\/(.+)$/.exec(r.source);
    if (!match || match[1]!.startsWith("-") || match[1]!.split("/").some((p) => p === "." || p === "..")) {
      throw new Error(`expected hf://org/repo/exact-file: ${r.source}`);
    }
    const repo = match[1]!;
    const file = safeRelative(match[2]!);
    return { path: join(modelsDirPath, "hf", repo, file), source: r.source, repo, file, revision: r.revision, name };
  }
  if (!isAbsolute(r.source)) {
    throw new Error(`model source must be hf://org/repo/exact-file or an absolute local path: ${r.source}`);
  }
  if (r.revision !== undefined) throw new Error("revision applies only to HF files");
  return { path: resolve(r.source), source: r.source, name };
}

export function requiredFiles(ref: ModelRef, modelsDirPath: string): ResolvedFile[] {
  const first = resolveFile(ref, modelsDirPath);
  const companions = typeof ref === "string" ? [] : ref.companions ?? [];
  if (!Array.isArray(companions) || companions.some((f) => typeof f !== "string")) {
    throw new Error("companions must be exact file paths");
  }
  return [
    first,
    ...companions.map((file) =>
      resolveFile(first.repo ? { source: `hf://${first.repo}/${safeRelative(file)}`, revision: first.revision } : file, modelsDirPath),
    ),
  ];
}

const SD_CATEGORIES: Record<string, string> = {
  diffusion_model: "diffusion_models",
  uncond_diffusion_model: "diffusion_models",
  llm: "text_encoders",
  llm_vision: "text_encoders",
  clip_l: "text_encoders",
  clip_g: "text_encoders",
  t5xxl: "text_encoders",
  vae: "vae",
  tokenizer: "tokenizers",
  lora: "loras",
  control_net: "controlnet",
};

export function sdModelId(slot: string, ref: ModelRef, modelsDirPath: string): string {
  const f = resolveFile(ref, modelsDirPath);
  const category = SD_CATEGORIES[slot];
  if (!category) throw new Error(`unknown sd model slot "${slot}"; declare its category in src/config/paths.ts`);
  return `${category}/${f.name ?? (f.repo ? `${f.repo}/${f.file}` : `local/${basename(f.path)}`)}`;
}

export function resolveExecutable(value: string, root = repoRoot): string {
  if (isAbsolute(value)) return value;
  if (value.includes("/")) return resolve(root, value);
  const isExecFile = (p: string) => {
    try {
      accessSync(p, constants.X_OK);
      return statSync(p).isFile();
    } catch {
      return false;
    }
  };
  return process.env.PATH?.split(":").map((dir) => join(dir, value)).find(isExecFile) ?? resolve(root, value);
}

/** Parse a Linux CPU core list such as "0-7,10,12-15". */
export function cpuList(list: string): Set<number> {
  const out = new Set<number>();
  const uint = (s: string) => {
    if (!/^\d+$/.test(s)) throw new Error(`invalid CPU index in "${list}"`);
    return Number(s);
  };
  for (const part of list.split(",")) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const pieces = trimmed.split("-");
    if (pieces.length === 1) {
      out.add(uint(pieces[0]!));
    } else if (pieces.length === 2) {
      const a = uint(pieces[0]!);
      const b = uint(pieces[1]!);
      if (b < a) throw new Error(`invalid CPU range in "${list}"`);
      for (let c = a; c <= b; c++) out.add(c);
    } else {
      throw new Error(`invalid CPU range in "${list}"`);
    }
  }
  if (!out.size) throw new Error(`empty CPU list "${list}"`);
  return out;
}
