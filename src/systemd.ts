import { spawnSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { loadConfig } from "./config/loader.ts";
import { configPath } from "./config/paths.ts";
import type { ResolvedConfig } from "./config/types.ts";
import { serviceStopped } from "./models/index.ts";

export const SERVICE_NAME = "model-service.service";

function quote(value: string, exec = false): string {
  if (/[\r\n\0]/.test(value)) throw new Error("Unit paths cannot contain line breaks or NUL");
  const escaped = value.replaceAll("\\", "\\\\").replaceAll('"', '\\"').replaceAll("%", "%%");
  return `"${exec ? escaped.replaceAll("$", () => "$$") : escaped}"`;
}

export interface ServiceSettings {
  root: string;
  executable: string;
  configPath: string;
  drainTimeoutMs: number;
  environment: Record<string, string>;
  url: string;
}

export function unitPath(): string {
  return join(resolve(process.env.XDG_CONFIG_HOME ?? join(homedir(), ".config")), "systemd/user", SERVICE_NAME);
}

/**
 * Capture resolved backend settings for the systemd user unit.
 * Uses resolved absolute executable paths so systemd's minimal default PATH never breaks
 * binaries installed outside /usr/bin (e.g., ~/.local/bin or /opt/...).
 */
export function serviceSettings(cfg: ResolvedConfig = loadConfig(configPath())): ServiceSettings {
  const host = cfg.listen.host === "0.0.0.0" ? "127.0.0.1" : cfg.listen.host === "::" ? "::1" : cfg.listen.host;
  const environment: Record<string, string> = {
    MODEL_SERVICE_MODELS_DIR: cfg.modelsDir,
    MODEL_SERVICE_DATA_DIR: cfg.dataRoot,
    MODEL_SERVICE_SLOT_DIR: cfg.slots.dir,
  };
  for (const [name, resolvedPath] of Object.entries(cfg.resolvedBinaries)) {
    const envName =
      name === "llama"
        ? "LLAMA_SERVER_BIN"
        : name === "sd"
          ? "SD_SERVER_BIN"
          : `MODEL_SERVICE_BIN_${name.toUpperCase().replace(/[^A-Z0-9]+/g, "_")}`;
    environment[envName] = resolvedPath;
  }
  for (const [id, d] of Object.entries(cfg.devices)) {
    if (d.kind === "gpu") environment[`MODEL_SERVICE_${id.toUpperCase().replace(/[^A-Z0-9]+/g, "_")}`] = d.uuid;
  }
  if (process.env.MODEL_SERVICE_TOKEN_FILE) {
    environment.MODEL_SERVICE_TOKEN_FILE = process.env.MODEL_SERVICE_TOKEN_FILE;
  }
  return {
    root: cfg.rootDir,
    executable: process.execPath,
    configPath: cfg.configPath,
    drainTimeoutMs: cfg.policy.timeouts.drainTimeoutMs,
    environment,
    url: `http://${host.includes(":") ? `[${host}]` : host}:${cfg.listen.port}`,
  };
}

export function userUnit(s: ServiceSettings): string {
  return `[Unit]
Description=model-service local AI resource manager
After=network.target

[Service]
Type=simple
WorkingDirectory=${s.root.replaceAll("%", "%%")}
ExecStart=${quote(s.executable, true)} ${quote(join(s.root, "src/main.ts"), true)} --config ${quote(s.configPath, true)}
${Object.entries(s.environment)
  .map(([key, value]) => `Environment=${quote(`${key}=${value}`)}`)
  .join("\n")}
KillMode=mixed
TimeoutStopSec=${Math.max(300, Math.ceil(s.drainTimeoutMs / 1000) + 180)}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
`;
}

/** Line-by-line diff between installed and generated unit contents; returns null when identical. */
export function diffUnits(installed: string | null, generated: string): string | null {
  if (installed === generated) return null;
  if (installed === null) {
    return generated
      .trimEnd()
      .split("\n")
      .map((l) => `+ ${l}`)
      .join("\n");
  }
  const oldLines = installed.trimEnd().split("\n");
  const newLines = generated.trimEnd().split("\n");
  const oldSet = new Set(oldLines);
  const newSet = new Set(newLines);
  const out: string[] = [];
  for (const l of oldLines) {
    if (!newSet.has(l)) out.push(`- ${l}`);
  }
  for (const l of newLines) {
    if (!oldSet.has(l)) out.push(`+ ${l}`);
  }
  if (!out.length) {
    // Only line ordering differed
    return [...oldLines.map((l) => `- ${l}`), ...newLines.map((l) => `+ ${l}`)].join("\n");
  }
  return out.join("\n");
}

function systemctl(args: string[], allowMissing = false): string {
  const result = spawnSync("systemctl", ["--user", ...args], { encoding: "utf8", timeout: 30_000 });
  if (result.error || (result.status !== 0 && !(allowMissing && result.stdout.includes("LoadState=not-found")))) {
    throw new Error(`systemctl --user ${args.join(" ")}: ${result.error?.message ?? (result.stderr || result.stdout).trim()}`);
  }
  return result.stdout;
}

export interface ServicePlan {
  settings: ServiceSettings;
  path: string;
  unit: string;
}

function systemdProps(): Record<string, string> {
  return Object.fromEntries(
    systemctl(["show", SERVICE_NAME, "--property=LoadState,ActiveState,FragmentPath"], true)
      .trim()
      .split("\n")
      .filter((line) => line.includes("="))
      .map((line) => [line.slice(0, line.indexOf("=")), line.slice(line.indexOf("=") + 1)]),
  );
}

function inspect(plan: ServicePlan): boolean {
  if (existsSync(plan.path) && readFileSync(plan.path, "utf8") !== plan.unit) {
    throw new Error(
      `refusing to replace existing service ${plan.path}; run "npm run setup -- systemd --diff" to inspect and "npm run setup -- systemd --update" to update after stopping the service`,
    );
  }
  const props = systemdProps();
  if (props.LoadState !== "not-found" && (props.LoadState !== "loaded" || props.FragmentPath !== plan.path || !existsSync(plan.path))) {
    throw new Error(`another ${SERVICE_NAME} is registered at ${props.FragmentPath || props.LoadState}; it was not changed`);
  }
  if (props.ActiveState !== "active" && props.ActiveState !== "inactive" && props.ActiveState !== "failed") {
    throw new Error(`${SERVICE_NAME} is ${props.ActiveState}; wait for it to settle before bootstrap`);
  }
  return props.ActiveState === "active";
}

export async function probeService(url: string, timeoutMs = 2000): Promise<{ pid: number } | null> {
  try {
    const r = await fetch(`${url}/api/status`, { signal: AbortSignal.timeout(timeoutMs), redirect: "error" });
    if (!r.ok) return null;
    const body = (await r.json()) as { pid?: unknown };
    return typeof body.pid === "number" && Number.isInteger(body.pid) && body.pid > 0 ? { pid: body.pid } : null;
  } catch {
    return null;
  }
}

export async function prepareService(cfg?: ResolvedConfig, settings = serviceSettings(cfg)): Promise<ServicePlan> {
  const path = unitPath();
  const plan = { settings, path, unit: userUnit(settings) };
  if (!inspect(plan)) await serviceStopped();
  return plan;
}

export async function startService(plan: ServicePlan): Promise<void> {
  if (!inspect(plan)) {
    await serviceStopped();
    mkdirSync(dirname(plan.path), { recursive: true });
    if (!existsSync(plan.path)) writeFileSync(plan.path, plan.unit, { flag: "wx" });
    systemctl(["daemon-reload"]);
    systemctl(["start", SERVICE_NAME]);
  }
  const deadline = Date.now() + 30_000;
  while (true) {
    const status = await probeService(plan.settings.url);
    if (status) {
      const pid = Number(systemctl(["show", SERVICE_NAME, "--property=MainPID", "--value"]).trim());
      if (!pid || status.pid !== pid) {
        throw new Error(`service at ${plan.settings.url} does not belong to ${SERVICE_NAME}; no other process was stopped`);
      }
      break;
    }
    if (Date.now() >= deadline) throw new Error(`${SERVICE_NAME} did not become ready; inspect journalctl --user -u ${SERVICE_NAME}`);
    if (!inspect(plan)) throw new Error(`${SERVICE_NAME} exited before readiness; inspect journalctl --user -u ${SERVICE_NAME}`);
    await delay(200);
  }
  console.log(`Service ready at ${plan.settings.url}; unit: ${plan.path}`);
}

/**
 * Update (or install) ~/.config/systemd/user/model-service.service safely:
 * refuses while model-service is running, writes atomically, and runs daemon-reload.
 */
export async function updateService(
  cfg?: ResolvedConfig,
  opts: { targetPath?: string; skipSystemctl?: boolean; socketPath?: string } = {},
): Promise<{ changed: boolean; path: string; diff: string | null }> {
  const settings = serviceSettings(cfg);
  const path = opts.targetPath ?? unitPath();
  const generated = userUnit(settings);
  const installed = existsSync(path) ? readFileSync(path, "utf8") : null;
  const diff = diffUnits(installed, generated);

  if (diff === null) return { changed: false, path, diff: null };

  await serviceStopped(opts.socketPath);
  if (!opts.skipSystemctl) {
    const props = systemdProps();
    if (props.ActiveState === "active" || props.ActiveState === "activating" || props.ActiveState === "reloading") {
      throw new Error(`${SERVICE_NAME} is ${props.ActiveState}; run "systemctl --user stop model-service" before updating the unit`);
    }
    if (props.LoadState !== "not-found" && props.FragmentPath && props.FragmentPath !== path) {
      throw new Error(`another ${SERVICE_NAME} is registered at ${props.FragmentPath}; refusing to update ${path}`);
    }
  }

  mkdirSync(dirname(path), { recursive: true });
  const tmp = `${path}.${randomBytes(6).toString("hex")}.tmp`;
  writeFileSync(tmp, generated, "utf8");
  renameSync(tmp, path);
  if (!opts.skipSystemctl) systemctl(["daemon-reload"]);
  return { changed: true, path, diff };
}

if (import.meta.main) {
  (async () => {
    const args = process.argv.slice(2);
    if (!args.length || (args.length === 1 && args[0] === "--show")) {
      process.stdout.write(userUnit(serviceSettings()));
      return;
    }
    if (args.length === 1 && args[0] === "--diff") {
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
    if (args.length === 1 && args[0] === "--update") {
      const res = await updateService();
      if (!res.changed) {
        console.log(`Unit is already up to date: ${res.path}`);
      } else {
        console.log(`Updated ${res.path} and reloaded systemd:\n${res.diff}`);
        console.log("Start with: systemctl --user start model-service");
      }
      return;
    }
    if (args.length === 2 && args[0] === "--output" && args[1]) {
      writeFileSync(resolve(args[1]), userUnit(serviceSettings()), { flag: "wx" });
      return;
    }
    throw new Error("Usage: npm run systemd -- [--show | --diff | --update | --output PATH]");
  })().catch((error: unknown) => {
    console.error(`systemd: ${(error as Error).message}`);
    process.exitCode = 1;
  });
}
