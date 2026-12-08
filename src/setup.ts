import { spawnSync } from "node:child_process";
import {
  accessSync,
  constants,
  copyFileSync,
  existsSync,
  readFileSync,
  renameSync,
  writeFileSync,
} from "node:fs";
import { randomBytes } from "node:crypto";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  canServeChat,
  checkAvailability,
  configDiagnostics,
  cpuOverlaps,
  listRecipeTemplates,
  loadConfig,
  parseHostConfig,
} from "./config/loader.ts";
import { configPath, repoRoot } from "./config/paths.ts";
import {
  checkModels,
  ensureHfVenv,
  modelPlan,
  resolveHfBin,
} from "./models/index.ts";
import {
  diffUnits,
  serviceSettings,
  unitPath,
  updateService,
  userUnit,
} from "./systemd.ts";

/**
 * `npm run setup -- <subcommand>`: all configuration & maintenance after initial bootstrap.
 *
 *   npm run setup -- init [--force]
 *   npm run setup -- hf
 *   npm run setup -- recipes [list]
 *   npm run setup -- recipes enable <id> --recipe <template> [--devices gpu0,gpu1] [--device-policy first-configured]
 *                                        [--runtime <rt>] [--residency pinned|swap] [--model-id <id>] [--internal] [--slots 1|2] [--persist] [--force]
 *   npm run setup -- recipes publish <id> --chat <public-id> [--force]
 *   npm run setup -- recipes unpublish <public-id> [--op chat]
 *   npm run setup -- recipes disable <id>
 *   npm run setup -- systemd [--show | --diff | --update]
 *   npm run setup -- check
 */

const HELP = `Usage: npm run setup -- <subcommand>

  init [--force]                    Copy config/host.json -> config/host.local.json for private edits
  hf                                Initialize/sync repo-local Hugging Face CLI venv via uv (tools/hf/.venv)
  recipes [list]                    List enabled recipes and available templates
  recipes enable <id> [options]     Enable a recipe template in your local host config (validates before saving)
    --recipe <template>             Template id from recipes/ (e.g. pe/qwen-vl-8b, llm/qwen3.8-27b)
    --devices <d1,d2>               Standalone devices (e.g. gpu1,gpu0)
    --device-policy <mode>          "all" (default) or "first-configured"
    --runtime <id>                  Attach to a runtime (e.g. sd-main, audio-cpu)
    --residency <pinned|swap>       Residency inside a llama-router runtime (default swap)
    --model-id <public-id>          Public chat id under endpoints.openai.chat (standalone llama defaults to <id>)
    --internal                      Do not publish a chat id (reach the entry through roles or a later publish)
    --slots <n>                     Slot count for standalone llama (default 1; >=2 enables tools-on-0)
    --persist                       Enable skip-if-clean slot-0 persistence for standalone llama
    --force                         Replace an existing enable.<id> entry (its hand-edited fields are lost)
    --config <path>                 Override config file (must not be tracked config/host.json)
  recipes publish <id> [options]    Bind an already enabled entry under a public id (never touches enable.<id>)
    --chat <public-id>              endpoints.openai.chat; also --embeddings, --stt, --tts, --images
    --force                         Re-point a public id that currently maps to another entry
  recipes unpublish <public-id>     Remove a public id binding (--op chat|embeddings|stt|tts|images, default chat)
  recipes disable <id> [--config]   Disable a recipe in your local host config (removes its endpoint bindings)
  systemd [--show|--diff|--update]  Show, diff, or safely update ~/.config/systemd/user/model-service.service
  check                             Offline preflight: config, hf/uv, nvidia-smi, binaries, models, systemd diff, endpoint hints`;

export type PublishOp = "chat" | "embeddings" | "stt" | "tts" | "images";
export const PUBLISH_OPS: PublishOp[] = [
  "chat",
  "embeddings",
  "stt",
  "tts",
  "images",
];

function writeJsonAtomic(filePath: string, data: unknown) {
  const tmp = `${filePath}.${randomBytes(6).toString("hex")}.tmp`;
  writeFileSync(tmp, JSON.stringify(data, null, 2) + "\n", "utf8");
  renameSync(tmp, filePath);
}

function flagValue(args: string[], flag: string): string | undefined {
  const i = args.indexOf(flag);
  return i >= 0 ? args[i + 1] : undefined;
}

function assertEditableConfig(targetPath: string, root: string) {
  const publicDefault = resolve(root, "config/host.json");
  if (resolve(targetPath) === publicDefault) {
    throw new Error(
      `refusing to modify tracked default ${publicDefault}; run "npm run setup -- init" and set MODEL_SERVICE_CONFIG=config/host.local.json in .env first`,
    );
  }
  if (!existsSync(targetPath)) {
    throw new Error(
      `config file not found: ${targetPath}; run "npm run setup -- init" first`,
    );
  }
}

export function initLocalConfig(root = repoRoot, force = false): string {
  const src = resolve(root, "config/host.json");
  const dst = resolve(root, "config/host.local.json");
  if (existsSync(dst) && !force) {
    throw new Error(`${dst} already exists (pass --force to overwrite)`);
  }
  copyFileSync(src, dst);
  return dst;
}

export interface EnableRecipeOptions {
  id: string;
  recipe: string;
  devices?: string[];
  devicePolicy?: "all" | "first-configured";
  runtime?: string;
  residency?: "pinned" | "swap";
  modelId?: string;
  /** Do not create a default chat binding. */
  internal?: boolean;
  slots?: number;
  persist?: boolean;
  /** Replace an existing enable.<id> entry. */
  force?: boolean;
  configFile: string;
  rootDir?: string;
}

export interface EnableRecipeResult {
  /** Public chat id written under endpoints.openai.chat, or null when nothing was published. */
  chatId: string | null;
  adapter: string;
}

function openaiMap(
  raw: Record<string, unknown>,
  op: PublishOp,
): Record<string, string> {
  const endpoints = (raw.endpoints ??= {}) as Record<string, unknown>;
  const openai = (endpoints.openai ??= {}) as Record<string, unknown>;
  return (openai[op] ??= {}) as Record<string, string>;
}

/** Set `endpoints.openai.<op>[publicId] = entry`, refusing to re-point an id that maps elsewhere unless forced. */
function bindPublicId(
  raw: Record<string, unknown>,
  op: PublishOp,
  publicId: string,
  entry: string,
  force: boolean,
): boolean {
  const map = openaiMap(raw, op);
  const current = map[publicId];
  if (current === entry) return false;
  if (current !== undefined && !force) {
    throw new Error(
      `endpoints.openai.${op}.${publicId} already maps to "${current}" (pass --force to re-point it to "${entry}")`,
    );
  }
  map[publicId] = entry;
  return true;
}

export function enableRecipeInConfig(
  opts: EnableRecipeOptions,
): EnableRecipeResult {
  const rootDir = opts.rootDir ?? repoRoot;
  assertEditableConfig(opts.configFile, rootDir);
  const raw = JSON.parse(readFileSync(opts.configFile, "utf8")) as Record<
    string,
    unknown
  >;
  const enable = (raw.enable ??= {}) as Record<string, unknown>;
  if (opts.id in enable && !opts.force) {
    throw new Error(
      `"${opts.id}" is already enabled in ${opts.configFile}; use "recipes publish ${opts.id} --chat <public-id>" to expose it, or pass --force to replace the entry`,
    );
  }
  if (opts.internal && opts.modelId)
    throw new Error("--internal and --model-id are mutually exclusive");

  const entry: Record<string, unknown> = { recipe: opts.recipe };
  if (opts.runtime) {
    entry.runtime = opts.runtime;
    if (opts.residency) entry.residency = opts.residency;
  } else if (opts.devices?.length) {
    entry.devices = opts.devices;
    if (opts.devicePolicy) entry.devicePolicy = opts.devicePolicy;
  } else {
    throw new Error("pass either --devices <d1,d2> or --runtime <runtime-id>");
  }

  if (opts.slots !== undefined || opts.persist) {
    const count = opts.slots ?? 1;
    entry.slots = {
      count,
      ...(count > 1
        ? { window: "shared", sideReserve: 16384, routing: "tools-on-0" }
        : {}),
      persist: opts.persist ? { slot: 0, skipIfClean: true } : "none",
    };
  }

  enable[opts.id] = entry;

  // Validate the entry itself first so the default-binding decision sees the resolved adapter.
  const resolved = parseHostConfig(raw, opts.configFile, { rootDir }).enabled[
    opts.id
  ]!;
  // Standalone llama entries are published under their own id unless told otherwise; router models,
  // sd recipes, http and cli entries need an explicit --model-id or a later `recipes publish`.
  const chatId =
    opts.modelId ??
    (!opts.internal && resolved.adapter === "llama" && canServeChat(resolved)
      ? opts.id
      : null);
  if (chatId !== null) bindPublicId(raw, "chat", chatId, opts.id, false);

  // Validate the updated config strictly before touching disk!
  parseHostConfig(raw, opts.configFile, { rootDir });
  writeJsonAtomic(opts.configFile, raw);
  return { chatId, adapter: resolved.adapter };
}

export interface PublishOptions {
  entry: string;
  op: PublishOp;
  publicId: string;
  force?: boolean;
  configFile: string;
  rootDir?: string;
}

/**
 * Binding-only operation: `endpoints.openai.<op>[publicId] = entry` for an already enabled entry.
 * The loader's endpoint validation applies the capability predicate for the op (chat, embeddings, ...).
 */
export function publishInConfig(opts: PublishOptions): { changed: boolean } {
  const rootDir = opts.rootDir ?? repoRoot;
  assertEditableConfig(opts.configFile, rootDir);
  const raw = JSON.parse(readFileSync(opts.configFile, "utf8")) as Record<
    string,
    unknown
  >;
  const enable = (raw.enable ?? {}) as Record<string, unknown>;
  if (!(opts.entry in enable))
    throw new Error(
      `"${opts.entry}" is not enabled in ${opts.configFile} (run "recipes enable" first)`,
    );
  const changed = bindPublicId(
    raw,
    opts.op,
    opts.publicId,
    opts.entry,
    opts.force ?? false,
  );
  if (!changed) return { changed };
  parseHostConfig(raw, opts.configFile, { rootDir });
  writeJsonAtomic(opts.configFile, raw);
  return { changed };
}

export function unpublishInConfig(
  publicId: string,
  op: PublishOp,
  configFile: string,
  rootDir = repoRoot,
): { entry: string } {
  assertEditableConfig(configFile, rootDir);
  const raw = JSON.parse(readFileSync(configFile, "utf8")) as Record<
    string,
    unknown
  >;
  const map = openaiMap(raw, op);
  const entry = map[publicId];
  if (entry === undefined)
    throw new Error(
      `endpoints.openai.${op}.${publicId} is not bound in ${configFile}`,
    );
  delete map[publicId];
  parseHostConfig(raw, configFile, { rootDir });
  writeJsonAtomic(configFile, raw);
  return { entry };
}

export function disableRecipeInConfig(
  id: string,
  configFile: string,
  rootDir = repoRoot,
): { removedEndpoints: string[] } {
  assertEditableConfig(configFile, rootDir);
  const raw = JSON.parse(readFileSync(configFile, "utf8")) as Record<
    string,
    unknown
  >;
  const enable = (raw.enable ?? {}) as Record<string, unknown>;
  if (!(id in enable))
    throw new Error(`"${id}" is not enabled in ${configFile}`);

  const devices = (raw.devices ?? {}) as Record<
    string,
    { home?: string; fallback?: string }
  >;
  for (const [devId, d] of Object.entries(devices)) {
    if (d.home === id || d.fallback === id) {
      throw new Error(
        `"${id}" is configured as devices.${devId}.${d.home === id ? "home" : "fallback"}; change that device target first`,
      );
    }
  }

  delete enable[id];
  const removedEndpoints: string[] = [];
  const endpoints = raw.endpoints as
    | {
        openai?: Record<string, Record<string, string>>;
        upstream?: Record<string, string>;
        roles?: Record<string, string>;
      }
    | undefined;
  if (endpoints?.openai) {
    for (const [kind, map] of Object.entries(endpoints.openai)) {
      for (const [k, v] of Object.entries(map)) {
        if (v === id) {
          delete map[k];
          removedEndpoints.push(`openai.${kind}.${k}`);
        }
      }
    }
  }
  if (endpoints?.upstream) {
    for (const [k, v] of Object.entries(endpoints.upstream)) {
      if (v === id) {
        delete endpoints.upstream[k];
        removedEndpoints.push(`upstream.${k}`);
      }
    }
  }
  if (endpoints?.roles) {
    for (const [k, v] of Object.entries(endpoints.roles)) {
      if (v === id) {
        delete endpoints.roles[k];
        removedEndpoints.push(`roles.${k}`);
      }
    }
  }

  parseHostConfig(raw, configFile, { rootDir });
  writeJsonAtomic(configFile, raw);
  return { removedEndpoints };
}

async function runCheck() {
  const cfgPath = configPath();
  const cfg = loadConfig(cfgPath);
  let ok = true;
  console.log(`Config: ${cfgPath} (schema v${cfg.schemaVersion})`);

  const hf = resolveHfBin(cfg.rootDir);
  console.log(
    `hf CLI: ${hf ?? 'MISSING (run "npm run setup -- hf" with uv, or install hf / set HF_BIN)'}`,
  );

  const hasGpu = Object.values(cfg.devices).some((d) => d.kind === "gpu");
  if (hasGpu) {
    const nv = spawnSync(
      "nvidia-smi",
      ["--query-gpu=index,name,uuid", "--format=csv,noheader"],
      { encoding: "utf8", timeout: 10_000 },
    );
    if (nv.error || nv.status !== 0) {
      console.log("nvidia-smi: MISSING or failed");
      ok = false;
    } else {
      console.log(
        `nvidia-smi: ok (${nv.stdout.trim().split("\n").length} GPU(s) visible)`,
      );
    }
  }

  console.log("Binaries:");
  for (const [name, binPath] of Object.entries(cfg.resolvedBinaries)) {
    let exec = false;
    try {
      accessSync(binPath, constants.X_OK);
      exec = true;
    } catch {
      /* missing */
    }
    console.log(
      `  ${name}: ${binPath} (${exec ? "executable" : "NOT EXECUTABLE"})`,
    );
    if (!exec) ok = false;
  }

  // Read-only writability check: inspect dataRoot if it exists, otherwise its nearest existing ancestor
  let probe = resolve(cfg.dataRoot);
  while (!existsSync(probe) && dirname(probe) !== probe) probe = dirname(probe);
  try {
    accessSync(probe, constants.W_OK | constants.X_OK);
    console.log(
      `dataRoot: ${cfg.dataRoot} (${probe === resolve(cfg.dataRoot) ? "writable" : `parent ${probe} writable`})`,
    );
  } catch (e) {
    console.log(
      `dataRoot: ${cfg.dataRoot} (NOT WRITABLE: ${(e as Error).message})`,
    );
    ok = false;
  }

  const overlaps = cpuOverlaps(cfg);
  for (const w of overlaps) console.log(`CPU warning: ${w}`);
  for (const w of configDiagnostics(cfg)) console.log(`Endpoint hint: ${w}`);

  const plan = modelPlan(cfg);
  const mc = checkModels(plan, cfg.modelsDir, cfg.sdRoot);
  console.log(
    `Models (${plan.length} canonical file(s)): ${mc.ok ? "ok" : `${mc.errors.length} issue(s)`}`,
  );
  for (const e of mc.errors) console.log(`  ! ${e}`);
  if (!mc.ok) ok = false;

  const avail = checkAvailability(cfg);
  if (avail.size) {
    console.log("Unavailable entries:");
    for (const [k, v] of avail) console.log(`  ! ${k}: ${v}`);
  }

  const uPath = unitPath();
  const installed = existsSync(uPath) ? readFileSync(uPath, "utf8") : null;
  const uDiff = diffUnits(installed, userUnit(serviceSettings(cfg)));
  if (installed === null) {
    console.log(
      `systemd unit: not installed at ${uPath} (run "npm run bootstrap" on a fresh repo, or "npm run setup -- systemd --update")`,
    );
  } else if (uDiff === null) {
    console.log(`systemd unit: up to date (${uPath})`);
  } else {
    console.log(
      `systemd unit: OUT OF SYNC (${uPath}); run "npm run setup -- systemd --diff"`,
    );
    ok = false;
  }

  if (!ok) process.exitCode = 1;
}

export async function main(args = process.argv.slice(2)) {
  const [sub, ...rest] = args;
  if (!sub || sub === "-h" || sub === "--help") {
    console.log(HELP);
    return;
  }

  if (sub === "init") {
    const force = rest.includes("--force");
    const dst = initLocalConfig(repoRoot, force);
    console.log(`Created ${dst}`);
    console.log(
      `Next: set MODEL_SERVICE_CONFIG=config/host.local.json in ${join(repoRoot, ".env")}`,
    );
    return;
  }

  if (sub === "hf") {
    const bin = ensureHfVenv(repoRoot);
    console.log(`hf CLI ready at ${bin}`);
    return;
  }

  if (sub === "systemd") {
    const mode = rest.includes("--update")
      ? "update"
      : rest.includes("--diff")
        ? "diff"
        : "show";
    if (mode === "show") {
      process.stdout.write(userUnit(serviceSettings()));
      return;
    }
    if (mode === "diff") {
      const p = unitPath();
      const installed = existsSync(p) ? readFileSync(p, "utf8") : null;
      const d = diffUnits(installed, userUnit(serviceSettings()));
      if (d === null) {
        console.log(`Unit is up to date: ${p}`);
      } else {
        console.log(
          installed === null
            ? `Unit not yet installed at ${p}:\n${d}`
            : `Diff against ${p}:\n${d}`,
        );
        process.exitCode = 1;
      }
      return;
    }
    const res = await updateService();
    if (!res.changed) {
      console.log(`Unit is already up to date: ${res.path}`);
    } else {
      console.log(`Updated ${res.path} and reloaded systemd:\n${res.diff}`);
      console.log("Start with: systemctl --user start model-service");
    }
    return;
  }

  if (sub === "recipes") {
    const action = rest[0] ?? "list";
    if (action === "list") {
      const cfg = loadConfig(configPath());
      console.log(`Active config: ${cfg.configPath}\n`);
      console.log("Enabled recipes:");
      for (const e of Object.values(cfg.enabled)) {
        const where =
          "runtime" in e
            ? `runtime:${e.runtime} (${e.adapter === "llama-router-model" ? e.residency : e.adapter})`
            : `devices:[${e.devices.join(",")}]`;
        console.log(
          `  ${e.id}  recipe=${e.recipeId}  adapter=${e.adapter}  ${where}`,
        );
      }
      console.log("\nAvailable templates:");
      for (const t of listRecipeTemplates(cfg.recipeDirs)) {
        console.log(`  ${t.id}`);
      }
      return;
    }
    if (action === "enable") {
      const id = rest[1];
      const recipe = flagValue(rest, "--recipe");
      if (!id || id.startsWith("--") || !recipe) {
        throw new Error(
          "usage: npm run setup -- recipes enable <id> --recipe <template> (--devices <d1,d2> | --runtime <rt>) [options]",
        );
      }
      const cfgFile = flagValue(rest, "--config")
        ? resolve(flagValue(rest, "--config")!)
        : configPath();
      const devicesRaw = flagValue(rest, "--devices");
      const slotsRaw = flagValue(rest, "--slots");
      const result = enableRecipeInConfig({
        id,
        recipe,
        ...(devicesRaw
          ? {
              devices: devicesRaw
                .split(",")
                .map((s) => s.trim())
                .filter(Boolean),
            }
          : {}),
        ...(flagValue(rest, "--device-policy")
          ? {
              devicePolicy: flagValue(rest, "--device-policy") as
                "all" | "first-configured",
            }
          : {}),
        ...(flagValue(rest, "--runtime")
          ? { runtime: flagValue(rest, "--runtime") }
          : {}),
        ...(flagValue(rest, "--residency")
          ? { residency: flagValue(rest, "--residency") as "pinned" | "swap" }
          : {}),
        ...(flagValue(rest, "--model-id")
          ? { modelId: flagValue(rest, "--model-id") }
          : {}),
        ...(slotsRaw ? { slots: Number(slotsRaw) } : {}),
        persist: rest.includes("--persist"),
        internal: rest.includes("--internal"),
        force: rest.includes("--force"),
        configFile: cfgFile,
      });
      const published =
        result.chatId !== null ? `chat: "${result.chatId}"` : "not published";
      console.log(`Enabled "${id}" (${recipe}) in ${cfgFile} (${published})`);
      if (
        result.chatId === null &&
        result.adapter !== "sd-recipe" &&
        result.adapter !== "cli"
      ) {
        console.log(
          `Hint: expose it with \`npm run setup -- recipes publish ${id} --chat <public-id>\` or bind it under endpoints.roles`,
        );
      }
      console.log(
        "Next: `npm run models -- install`, then `npm run modelctl -- reload` (or restart model-service)",
      );
      return;
    }
    if (action === "publish") {
      const entry = rest[1];
      const ops = PUBLISH_OPS.filter(
        (op) => flagValue(rest, `--${op}`) !== undefined,
      );
      if (!entry || entry.startsWith("--") || ops.length !== 1) {
        throw new Error(
          "usage: npm run setup -- recipes publish <id> (--chat|--embeddings|--stt|--tts|--images) <public-id> [--force] [--config <path>]",
        );
      }
      const op = ops[0]!;
      const publicId = flagValue(rest, `--${op}`)!;
      const cfgFile = flagValue(rest, "--config")
        ? resolve(flagValue(rest, "--config")!)
        : configPath();
      const { changed } = publishInConfig({
        entry,
        op,
        publicId,
        force: rest.includes("--force"),
        configFile: cfgFile,
      });
      console.log(
        changed
          ? `Published "${entry}" as ${op} "${publicId}" in ${cfgFile}`
          : `Already published: ${op} "${publicId}" -> "${entry}"`,
      );
      if (changed)
        console.log(
          "Next: `npm run modelctl -- reload` (or restart model-service)",
        );
      return;
    }
    if (action === "unpublish") {
      const publicId = rest[1];
      const op = (flagValue(rest, "--op") ?? "chat") as PublishOp;
      if (!publicId || publicId.startsWith("--") || !PUBLISH_OPS.includes(op)) {
        throw new Error(
          "usage: npm run setup -- recipes unpublish <public-id> [--op chat|embeddings|stt|tts|images] [--config <path>]",
        );
      }
      const cfgFile = flagValue(rest, "--config")
        ? resolve(flagValue(rest, "--config")!)
        : configPath();
      const { entry } = unpublishInConfig(publicId, op, cfgFile);
      console.log(`Removed ${op} "${publicId}" -> "${entry}" from ${cfgFile}`);
      console.log(
        "Next: `npm run modelctl -- reload` (or restart model-service)",
      );
      return;
    }
    if (action === "disable") {
      const id = rest[1];
      if (!id || id.startsWith("--"))
        throw new Error(
          "usage: npm run setup -- recipes disable <id> [--config <path>]",
        );
      const cfgFile = flagValue(rest, "--config")
        ? resolve(flagValue(rest, "--config")!)
        : configPath();
      const { removedEndpoints } = disableRecipeInConfig(id, cfgFile);
      console.log(
        `Disabled "${id}" in ${cfgFile}${removedEndpoints.length ? ` (removed endpoints: ${removedEndpoints.join(", ")})` : ""}`,
      );
      console.log(
        "Next: `npm run modelctl -- reload` (or restart model-service)",
      );
      return;
    }
    throw new Error(
      `unknown recipes subcommand "${action}"; expected list, enable, publish, unpublish, or disable`,
    );
  }

  if (sub === "check") {
    await runCheck();
    return;
  }

  throw new Error(`unknown setup subcommand "${sub}"\n\n${HELP}`);
}

if (
  process.argv[1] &&
  resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
  main().catch((e: unknown) => {
    console.error(`setup: ${(e as Error).message}`);
    process.exitCode = 1;
  });
}
