import { spawnSync } from "node:child_process";
import { accessSync, constants, existsSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { listRecipeTemplates, loadConfig } from "../config/loader.ts";
import { configPath } from "../config/paths.ts";
import { checkModels, checkWritableDirectory, ensureHfVenv, hfCommand, installModels, modelPlan, resolveHfBin, serviceRunning } from "./index.ts";
import { prepareService, startService } from "../systemd.ts";

export async function main(args = process.argv.slice(2)) {
  const [command = "list", ...requested] = args;
  if (!["list", "check", "install", "bootstrap"].includes(command)) {
    throw new Error("usage: npm run models -- list|check|install [enabled-id ...]; npm run bootstrap");
  }
  const cfg = loadConfig(configPath());
  if (command === "list") {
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

  const plan = modelPlan(cfg, requested.length ? requested : undefined);
  const service = command === "bootstrap" ? await prepareService(cfg) : undefined;
  if (command === "bootstrap") {
    const needNvidia = Object.values(cfg.devices).some((d) => d.kind === "gpu");
    const needHf = plan.some((f) => !existsSync(f.path) && f.repo);
    if (needHf && !resolveHfBin(cfg.rootDir)) {
      console.log("hf CLI not found; initializing tools/hf/.venv via uv...");
      ensureHfVenv(cfg.rootDir);
    }
    if (needNvidia) {
      const result = spawnSync("nvidia-smi", ["--help"], { stdio: "ignore", timeout: 10_000 });
      if (result.error || result.status !== 0) throw new Error("nvidia-smi is required; install/configure NVIDIA drivers before bootstrap");
    }
    const checked = new Set<string>();
    for (const rt of Object.values(cfg.runtimes)) {
      if (checked.has(rt.binaryPath)) continue;
      checked.add(rt.binaryPath);
      try {
        accessSync(rt.binaryPath, constants.X_OK);
      } catch {
        throw new Error(`binary "${rt.binary}" is missing or not executable: ${rt.binaryPath}`);
      }
    }
    for (const e of Object.values(cfg.enabled)) {
      if (!("binaryPath" in e) || checked.has(e.binaryPath)) continue;
      checked.add(e.binaryPath);
      try {
        accessSync(e.binaryPath, constants.X_OK);
      } catch {
        throw new Error(`binary "${e.binary}" is missing or not executable: ${e.binaryPath}`);
      }
    }
    checkWritableDirectory(cfg.dataRoot);
  }

  let installed = false;
  if ((command === "install" || command === "bootstrap") && !checkModels(plan, cfg.modelsDir, cfg.sdRoot).ok) {
    await installModels(plan, cfg.modelsDir, cfg.sdRoot);
    installed = true;
  }
  const check = checkModels(plan, cfg.modelsDir, cfg.sdRoot);
  for (const line of check.lines) console.log(line);
  if (check.missing.length) {
    const hfBin = resolveHfBin(cfg.rootDir) ?? "hf";
    for (const f of check.missing) {
      const cmd = hfCommand(f, cfg.modelsDir, hfBin);
      if (cmd) console.log(`manual download: ${cmd}`);
    }
  }
  if (!check.ok) process.exitCode = 1;
  else if (installed && !service && (await serviceRunning().catch(() => false))) {
    console.log("model-service is running; run `npm run modelctl -- reload` so it sees the new files.");
  } else if (service) {
    await startService(service);
    console.log("Note: model-service.service is started for this session but not enabled at login.");
    console.log("To enable on login: systemctl --user enable model-service");
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((e: unknown) => {
    console.error(`models: ${(e as Error).message}`);
    process.exitCode = 1;
  });
}
