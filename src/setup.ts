import { spawnSync } from "node:child_process";
import { accessSync, constants, copyFileSync, existsSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { randomBytes } from "node:crypto";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { checkAvailability, cpuOverlaps, listRecipeTemplates, loadConfig, parseHostConfig } from "./config/loader.ts";
import { configPath, repoRoot } from "./config/paths.ts";
import { checkModels, ensureHfVenv, modelPlan, resolveHfBin } from "./models/index.ts";
import { diffUnits, serviceSettings, unitPath, updateService, userUnit } from "./systemd.ts";

/**
 * `npm run setup -- <subcommand>`: all configuration & maintenance after initial bootstrap.
 *
 *   npm run setup -- init [--force]
 *   npm run setup -- hf
 *   npm run setup -- recipes [list]
 *   npm run setup -- recipes enable <id> --recipe <template> [--devices gpu0,gpu1] [--device-policy first-configured]
 *                                        [--runtime <rt>] [--residency pinned|swap] [--model-id <id>] [--slots 1|2] [--persist]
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
    --model-id <public-id>          Also bind under endpoints.openai.chat (for llama/router-chat)
    --slots <n>                     Slot count for standalone llama (default 1; >=2 enables tools-on-0)
    --persist                       Enable skip-if-clean slot-0 persistence for standalone llama
    --config <path>                 Override config file (must not be tracked config/host.json)
  recipes disable <id> [--config]   Disable a recipe in your local host config (removes its endpoint bindings)
  systemd [--show|--diff|--update]  Show, diff, or safely update ~/.config/systemd/user/model-service.service
  check                             Offline preflight: config, hf/uv, nvidia-smi, binaries, models, systemd diff`;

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
    throw new Error(`config file not found: ${targetPath}; run "npm run setup -- init" first`);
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
  slots?: number;
  persist?: boolean;
  configFile: string;
  rootDir?: string;
}

export function enableRecipeInConfig(opts: EnableRecipeOptions): void {
  const rootDir = opts.rootDir ?? repoRoot;
  assertEditableConfig(opts.configFile, rootDir);
  const raw = JSON.parse(readFileSync(opts.configFile, "utf8")) as Record<string, unknown>;
  const enable = ((raw.enable ??= {}) as Record<string, unknown>);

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
      ...(count > 1 ? { window: "shared", sideReserve: 16384, routing: "tools-on-0" } : {}),
      persist: opts.persist ? { slot: 0, skipIfClean: true } : "none",
    };
  }

  enable[opts.id] = entry;

  if (opts.modelId) {
    const endpoints = ((raw.endpoints ??= {}) as Record<string, unknown>);
    const openai = ((endpoints.openai ??= {}) as Record<string, unknown>);
    const chat = ((openai.chat ??= {}) as Record<string, string>);
    chat[opts.modelId] = opts.id;
  }

  // Validate the updated config strictly before touching disk!
  parseHostConfig(raw, opts.configFile, { rootDir });
  writeJsonAtomic(opts.configFile, raw);
}

export function disableRecipeInConfig(id: string, configFile: string, rootDir = repoRoot): { removedEndpoints: string[] } {
  assertEditableConfig(configFile, rootDir);
  const raw = JSON.parse(readFileSync(configFile, "utf8")) as Record<string, unknown>;
  const enable = (raw.enable ?? {}) as Record<string, unknown>;
  if (!(id in enable)) throw new Error(`"${id}" is not enabled in ${configFile}`);

  const devices = (raw.devices ?? {}) as Record<string, { home?: string; fallback?: string }>;
  for (const [devId, d] of Object.entries(devices)) {
    if (d.home === id || d.fallback === id) {
      throw new Error(`"${id}" is configured as devices.${devId}.${d.home === id ? "home" : "fallback"}; change that device target first`);
    }
  }

  delete enable[id];
  const removedEndpoints: string[] = [];
  const endpoints = raw.endpoints as { openai?: Record<string, Record<string, string>>; upstream?: Record<string, string>; roles?: Record<string, string> } | undefined;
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
  console.log(`hf CLI: ${hf ?? 'MISSING (run "npm run setup -- hf" with uv, or install hf / set HF_BIN)'}`);

  const hasGpu = Object.values(cfg.devices).some((d) => d.kind === "gpu");
  if (hasGpu) {
    const nv = spawnSync("nvidia-smi", ["--query-gpu=index,name,uuid", "--format=csv,noheader"], { encoding: "utf8", timeout: 10_000 });
    if (nv.error || nv.status !== 0) {
      console.log("nvidia-smi: MISSING or failed");
      ok = false;
    } else {
      console.log(`nvidia-smi: ok (${nv.stdout.trim().split("\n").length} GPU(s) visible)`);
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
    console.log(`  ${name}: ${binPath} (${exec ? "executable" : "NOT EXECUTABLE"})`);
    if (!exec) ok = false;
  }

  // Read-only writability check: inspect dataRoot if it exists, otherwise its nearest existing ancestor
  let probe = resolve(cfg.dataRoot);
  while (!existsSync(probe) && dirname(probe) !== probe) probe = dirname(probe);
  try {
    accessSync(probe, constants.W_OK | constants.X_OK);
    console.log(`dataRoot: ${cfg.dataRoot} (${probe === resolve(cfg.dataRoot) ? "writable" : `parent ${probe} writable`})`);
  } catch (e) {
    console.log(`dataRoot: ${cfg.dataRoot} (NOT WRITABLE: ${(e as Error).message})`);
    ok = false;
  }

  const overlaps = cpuOverlaps(cfg);
  for (const w of overlaps) console.log(`CPU warning: ${w}`);

  const plan = modelPlan(cfg);
  const mc = checkModels(plan, cfg.modelsDir, cfg.sdRoot);
  console.log(`Models (${plan.length} canonical file(s)): ${mc.ok ? "ok" : `${mc.errors.length} issue(s)`}`);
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
    console.log(`systemd unit: not installed at ${uPath} (run "npm run bootstrap" on a fresh repo, or "npm run setup -- systemd --update")`);
  } else if (uDiff === null) {
    console.log(`systemd unit: up to date (${uPath})`);
  } else {
    console.log(`systemd unit: OUT OF SYNC (${uPath}); run "npm run setup -- systemd --diff"`);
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
    console.log(`Next: set MODEL_SERVICE_CONFIG=config/host.local.json in ${join(repoRoot, ".env")}`);
    return;
  }

  if (sub === "hf") {
    const bin = ensureHfVenv(repoRoot);
    console.log(`hf CLI ready at ${bin}`);
    return;
  }

  if (sub === "systemd") {
    const mode = rest.includes("--update") ? "update" : rest.includes("--diff") ? "diff" : "show";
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
        console.log(installed === null ? `Unit not yet installed at ${p}:\n${d}` : `Diff against ${p}:\n${d}`);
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
        const where = "runtime" in e ? `runtime:${e.runtime} (${e.adapter === "llama-router-model" ? e.residency : e.adapter})` : `devices:[${e.devices.join(",")}]`;
        console.log(`  ${e.id}  recipe=${e.recipeId}  adapter=${e.adapter}  ${where}`);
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
        throw new Error("usage: npm run setup -- recipes enable <id> --recipe <template> (--devices <d1,d2> | --runtime <rt>) [options]");
      }
      const cfgFile = flagValue(rest, "--config") ? resolve(flagValue(rest, "--config")!) : configPath();
      const devicesRaw = flagValue(rest, "--devices");
      const slotsRaw = flagValue(rest, "--slots");
      enableRecipeInConfig({
        id,
        recipe,
        ...(devicesRaw ? { devices: devicesRaw.split(",").map((s) => s.trim()).filter(Boolean) } : {}),
        ...(flagValue(rest, "--device-policy") ? { devicePolicy: flagValue(rest, "--device-policy") as "all" | "first-configured" } : {}),
        ...(flagValue(rest, "--runtime") ? { runtime: flagValue(rest, "--runtime") } : {}),
        ...(flagValue(rest, "--residency") ? { residency: flagValue(rest, "--residency") as "pinned" | "swap" } : {}),
        ...(flagValue(rest, "--model-id") ? { modelId: flagValue(rest, "--model-id") } : {}),
        ...(slotsRaw ? { slots: Number(slotsRaw) } : {}),
        persist: rest.includes("--persist"),
        configFile: cfgFile,
      });
      console.log(`Enabled "${id}" (${recipe}) in ${cfgFile}`);
      console.log("Next: stop model-service, run `npm run models -- install`, then `systemctl --user start model-service`");
      return;
    }
    if (action === "disable") {
      const id = rest[1];
      if (!id || id.startsWith("--")) throw new Error("usage: npm run setup -- recipes disable <id> [--config <path>]");
      const cfgFile = flagValue(rest, "--config") ? resolve(flagValue(rest, "--config")!) : configPath();
      const { removedEndpoints } = disableRecipeInConfig(id, cfgFile);
      console.log(`Disabled "${id}" in ${cfgFile}${removedEndpoints.length ? ` (removed endpoints: ${removedEndpoints.join(", ")})` : ""}`);
      console.log("Next: restart model-service (`systemctl --user restart model-service`)");
      return;
    }
    throw new Error(`unknown recipes subcommand "${action}"; expected list, enable, or disable`);
  }

  if (sub === "check") {
    await runCheck();
    return;
  }

  throw new Error(`unknown setup subcommand "${sub}"\n\n${HELP}`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((e: unknown) => {
    console.error(`setup: ${(e as Error).message}`);
    process.exitCode = 1;
  });
}
