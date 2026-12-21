import { createHash } from "node:crypto";
import {
  accessSync,
  constants,
  existsSync,
  readdirSync,
  readFileSync,
  statSync,
} from "node:fs";
import { dirname, join, resolve } from "node:path";
import {
  cpuList,
  envSetting,
  inside,
  repoRoot,
  resolveExecutable,
  resolveFile,
  safeRelative,
  sdModelId,
} from "./paths.ts";
import type {
  AvailabilityReasonCode,
  CliInputDef,
  CliOutputDef,
  DeviceClaim,
  DevicePolicy,
  DeviceSharing,
  DeviceSpec,
  EnabledCli,
  EnabledEntry,
  EnabledHttp,
  EnabledLlama,
  EnabledLlamaRouterModel,
  EnabledSdRecipe,
  EntryAvailability,
  ExclusivityPolicy,
  EndpointsSpec,
  HttpProtocol,
  IsolationMode,
  IsolationSpec,
  LlamaRouterRuntimeSpec,
  LoraSelection,
  LoraSpec,
  ModelRef,
  OpenAiOperation,
  OperationBinding,
  OperationEntryMap,
  PolicySpec,
  ResolvedConfig,
  ResolvedFile,
  RuntimeSpec,
  SdRuntimeSpec,
  SlotsSpec,
  SttCapability,
  ThinkingSpec,
  TtsCapability,
} from "./types.ts";

/**
 * v2 configuration loader & validator (docs/config-v2.md).
 * Structural errors throw ConfigError (hard fail at startup); machine/file availability
 * problems are returned by checkAvailability() per enabled entry so one missing weight never
 * breaks unrelated recipes.
 */

export class ConfigError extends Error {}

export const SWAP_LANE = "swap";

/** llama-server flags the backend sets itself; a recipe or host entry listing one is a ConfigError. */
export const OWNED_LLAMA_FLAGS = [
  "-m",
  "--model",
  "--mmproj",
  "-c",
  "--ctx-size",
  "-np",
  "--parallel",
  "-kvu",
  "--kv-unified",
  "-no-kvu",
  "--no-kv-unified",
  "--cache-idle-slots",
  "--no-cache-idle-slots",
  "--kv-unified-per-slot",
  "-ctxcp",
  "--ctx-checkpoints",
  "--swa-checkpoints",
  "--port",
  "--host",
  "--api-key",
  "--api-key-file",
  "--slot-save-path",
  "--embedding",
  "--embeddings",
  "--lora",
  "--lora-scaled",
  "--lora-init-without-apply",
];

/** Per-request adapter strength bounds by engine; sd allows negative (subtractive) multipliers. */
export const LORA_RANGES = { sd: [-2, 2], llama: [0, 2] } as const;
export const MAX_LORAS_PER_REQUEST = 4;
const LORA_ID = /^[a-zA-Z0-9][a-zA-Z0-9_.-]*$/;

export const OWNED_SD_FLAGS = [
  "--listen-ip",
  "-l",
  "--listen-port",
  "--model-dir",
  "--backend",
  "--auto-fit",
  "--hires-upscalers-dir",
];

const HOST_KEYS = new Set([
  "schemaVersion",
  "dataRoot",
  "modelsDir",
  "recipeDirs",
  "listen",
  "binaries",
  "slots",
  "isolation",
  "devices",
  "policy",
  "runtimes",
  "enable",
  "endpoints",
]);

const BINARY_ENV: Record<string, string[]> = {
  llama: ["LLAMA_SERVER_BIN", "MODEL_SERVICE_BIN_LLAMA"],
  sd: ["SD_SERVER_BIN", "MODEL_SERVICE_BIN_SD"],
};

type Json = Record<string, unknown>;

function obj(v: unknown, at: string): Json {
  if (v === null || typeof v !== "object" || Array.isArray(v))
    throw new ConfigError(`${at}: expected an object`);
  return v as Json;
}

function checkKeys(o: Json, allowed: Set<string>, at: string) {
  for (const k of Object.keys(o)) {
    if (!allowed.has(k))
      throw new ConfigError(`${at}.${k}: unknown configuration key`);
  }
}

function str(o: Json, k: string, at: string, def?: string): string {
  const v = o[k] ?? def;
  if (typeof v !== "string" || v === "")
    throw new ConfigError(`${at}.${k}: expected a non-empty string`);
  return v;
}

function optStr(o: Json, k: string, at: string): string | undefined {
  return o[k] === undefined || o[k] === null ? undefined : str(o, k, at);
}

function int(o: Json, k: string, at: string, def?: number, min = 0): number {
  const v = o[k] ?? def;
  if (typeof v !== "number" || !Number.isInteger(v) || v < min) {
    throw new ConfigError(`${at}.${k}: expected an integer >= ${min}`);
  }
  return v;
}

function optInt(o: Json, k: string, at: string, min = 0): number | undefined {
  return o[k] === undefined || o[k] === null
    ? undefined
    : int(o, k, at, undefined, min);
}

function bool(o: Json, k: string, at: string, def: boolean): boolean {
  const v = o[k];
  if (v === undefined) return def;
  if (typeof v !== "boolean")
    throw new ConfigError(`${at}.${k}: expected a boolean`);
  return v;
}

function strArr(o: Json, k: string, at: string, def: string[] = []): string[] {
  const v = o[k] ?? def;
  if (!Array.isArray(v) || v.some((x) => typeof x !== "string"))
    throw new ConfigError(`${at}.${k}: expected an array of strings`);
  return v as string[];
}

function strMap(o: Json, k: string, at: string): Record<string, string> {
  const v = obj(o[k] ?? {}, `${at}.${k}`);
  for (const [kk, vv] of Object.entries(v)) {
    if (typeof vv !== "string")
      throw new ConfigError(`${at}.${k}.${kk}: expected a string`);
  }
  return v as Record<string, string>;
}

function parseModelRef(v: unknown, at: string): ModelRef {
  if (typeof v === "string") {
    if (!v.trim())
      throw new ConfigError(`${at}: expected a non-empty model reference`);
    return v;
  }
  const o = obj(v, at);
  checkKeys(o, new Set(["source", "revision", "companions", "name"]), at);
  return {
    source: str(o, "source", at),
    ...(optStr(o, "revision", at) !== undefined
      ? { revision: optStr(o, "revision", at) }
      : {}),
    ...(o.companions !== undefined
      ? { companions: strArr(o, "companions", at) }
      : {}),
    ...(optStr(o, "name", at) !== undefined
      ? { name: optStr(o, "name", at) }
      : {}),
  };
}

function parseFiles(
  raw: unknown,
  at: string,
  modelsDir: string,
): { fileRefs: Record<string, ModelRef>; files: Record<string, ResolvedFile> } {
  const o = obj(raw, at);
  const fileRefs: Record<string, ModelRef> = {};
  const files: Record<string, ResolvedFile> = {};
  for (const [k, v] of Object.entries(o)) {
    const ref = parseModelRef(v, `${at}.${k}`);
    fileRefs[k] = ref;
    try {
      files[k] = resolveFile(ref, modelsDir);
    } catch (e) {
      throw new ConfigError(`${at}.${k}: ${(e as Error).message}`);
    }
  }
  return { fileRefs, files };
}

/**
 * Recipe `loras: { "<id>": { file, strength?, description? } }`. Adapters resolve like `files`
 * entries but stay out of `files`/`models`: they are optional per request, so a missing adapter
 * never blocks the base model. sd adapters get a `loras/...` link id; llama adapters must be GGUF
 * and their paths must survive `--lora-scaled a:0,b:0` (no `,` `:` `"`).
 */
function parseLoras(
  raw: unknown,
  at: string,
  modelsDir: string,
  engine: "sd" | "llama",
): Record<string, LoraSpec> {
  if (raw === undefined) return {};
  const o = obj(raw, at);
  const out: Record<string, LoraSpec> = {};
  const [lo, hi] = LORA_RANGES[engine];
  for (const [id, v] of Object.entries(o)) {
    const lat = `${at}.${id}`;
    if (!LORA_ID.test(id))
      throw new ConfigError(`${lat}: adapter id must match ${LORA_ID}`);
    const item = obj(v, lat);
    checkKeys(item, new Set(["file", "strength", "description"]), lat);
    if (item.file === undefined) throw new ConfigError(`${lat}.file: required`);
    const ref = parseModelRef(item.file, `${lat}.file`);
    let file: ResolvedFile;
    try {
      file = resolveFile(ref, modelsDir);
    } catch (e) {
      throw new ConfigError(`${lat}.file: ${(e as Error).message}`);
    }
    const strength = item.strength === undefined ? 1 : item.strength;
    if (
      typeof strength !== "number" ||
      !Number.isFinite(strength) ||
      strength < lo ||
      strength > hi
    ) {
      throw new ConfigError(
        `${lat}.strength: expected a number in [${lo}, ${hi}]`,
      );
    }
    let modelId: string | undefined;
    if (engine === "sd") {
      try {
        modelId = sdModelId("lora", ref, modelsDir);
      } catch (e) {
        throw new ConfigError(`${lat}.file: ${(e as Error).message}`);
      }
    } else {
      if (!file.path.endsWith(".gguf"))
        throw new ConfigError(
          `${lat}.file: llama adapters must be GGUF (${file.path})`,
        );
      if (/[,:"]/.test(file.path))
        throw new ConfigError(
          `${lat}.file: path may not contain ",", ":" or '"' (${file.path})`,
        );
    }
    const description = optStr(item, "description", lat);
    out[id] = {
      ref,
      file,
      ...(modelId ? { modelId } : {}),
      strength,
      ...(description !== undefined ? { description } : {}),
    };
  }
  return out;
}

function parseIsolation(
  raw: unknown,
  base: IsolationSpec | null,
  at: string,
): IsolationSpec {
  if (raw === undefined) {
    return base ? structuredClone(base) : { mode: "direct" };
  }
  const o = obj(raw, at);
  checkKeys(
    o,
    new Set([
      "mode",
      "defaults",
      "allowedCpus",
      "cpuWeight",
      "memoryHighMiB",
      "memoryMaxMiB",
      "ioWeight",
      "container",
    ]),
    at,
  );
  const defaults =
    o.defaults !== undefined ? obj(o.defaults, `${at}.defaults`) : {};
  const merged = { ...defaults, ...o };
  const mode = (merged.mode ?? base?.mode ?? "direct") as IsolationMode;
  if (mode !== "direct" && mode !== "systemd-scope" && mode !== "container") {
    throw new ConfigError(
      `${at}.mode: expected "direct", "systemd-scope", or "container"`,
    );
  }
  const allowedCpus = optStr(merged, "allowedCpus", at) ?? base?.allowedCpus;
  if (allowedCpus !== undefined) {
    try {
      cpuList(allowedCpus);
    } catch (e) {
      throw new ConfigError(`${at}.allowedCpus: ${(e as Error).message}`);
    }
  }
  const spec: IsolationSpec = {
    mode,
    ...(allowedCpus !== undefined ? { allowedCpus } : {}),
    ...(optInt(merged, "cpuWeight", at, 1) !== undefined
      ? { cpuWeight: optInt(merged, "cpuWeight", at, 1) }
      : base?.cpuWeight !== undefined
        ? { cpuWeight: base.cpuWeight }
        : {}),
    ...(optInt(merged, "memoryHighMiB", at, 1) !== undefined
      ? { memoryHighMiB: optInt(merged, "memoryHighMiB", at, 1) }
      : base?.memoryHighMiB !== undefined
        ? { memoryHighMiB: base.memoryHighMiB }
        : {}),
    ...(optInt(merged, "memoryMaxMiB", at, 1) !== undefined
      ? { memoryMaxMiB: optInt(merged, "memoryMaxMiB", at, 1) }
      : base?.memoryMaxMiB !== undefined
        ? { memoryMaxMiB: base.memoryMaxMiB }
        : {}),
    ...(optInt(merged, "ioWeight", at, 1) !== undefined
      ? { ioWeight: optInt(merged, "ioWeight", at, 1) }
      : base?.ioWeight !== undefined
        ? { ioWeight: base.ioWeight }
        : {}),
  };
  if (o.container !== undefined || base?.container !== undefined) {
    const co =
      o.container !== undefined ? obj(o.container, `${at}.container`) : {};
    const runtime = (co.runtime ?? base?.container?.runtime ?? "podman") as
      "podman" | "docker";
    if (runtime !== "podman" && runtime !== "docker")
      throw new ConfigError(
        `${at}.container.runtime: expected "podman" or "docker"`,
      );
    const image =
      optStr(co, "image", `${at}.container`) ?? base?.container?.image;
    if (!image)
      throw new ConfigError(
        `${at}.container.image: required in container mode`,
      );
    const network = (co.network ?? base?.container?.network ?? "host") as
      "none" | "host" | "bridge";
    if (network !== "none" && network !== "host" && network !== "bridge")
      throw new ConfigError(
        `${at}.container.network: expected "none", "host", or "bridge"`,
      );
    spec.container = {
      runtime,
      image,
      network,
      gpuPassthrough:
        co.gpuPassthrough !== undefined
          ? bool(co, "gpuPassthrough", `${at}.container`, true)
          : (base?.container?.gpuPassthrough ?? true),
      extraArgs:
        co.extraArgs !== undefined
          ? strArr(co, "extraArgs", `${at}.container`)
          : (base?.container?.extraArgs ?? []),
    };
  }
  if (mode === "container" && !spec.container) {
    throw new ConfigError(
      `${at}.container: required when isolation.mode is "container"`,
    );
  }
  return spec;
}

function parseSlots(raw: unknown, fallback: SlotsSpec, at: string): SlotsSpec {
  if (raw === undefined) return structuredClone(fallback);
  const o = obj(raw, at);
  checkKeys(
    o,
    new Set([
      "count",
      "window",
      "sideReserve",
      "perSlot",
      "routing",
      "persist",
    ]),
    at,
  );
  const count = int(o, "count", at, fallback.count, 1);
  const window = (o.window ?? fallback.window) as SlotsSpec["window"];
  if (window !== "shared" && window !== "split")
    throw new ConfigError(`${at}.window: expected "shared" or "split"`);
  const sideReserve = int(
    o,
    "sideReserve",
    at,
    count > 1 ? fallback.sideReserve : 0,
    0,
  );
  const perSlot = optInt(o, "perSlot", at, 512) ?? fallback.perSlot;
  const routing = (o.routing ??
    (count > 1 ? fallback.routing : "none")) as SlotsSpec["routing"];
  if (routing !== "none" && routing !== "tools-on-0")
    throw new ConfigError(`${at}.routing: expected "none" or "tools-on-0"`);
  if (routing === "tools-on-0" && count < 2)
    throw new ConfigError(
      `${at}.routing: "tools-on-0" requires slots.count >= 2`,
    );
  if (window === "split" && count > 1 && perSlot === undefined)
    throw new ConfigError(
      `${at}.perSlot: required when slots.window is "split"`,
    );
  let persist: SlotsSpec["persist"] = fallback.persist;
  if (o.persist !== undefined) {
    if (o.persist === "none" || o.persist === false || o.persist === null) {
      persist = "none";
    } else {
      const po = obj(o.persist, `${at}.persist`);
      checkKeys(po, new Set(["slot", "skipIfClean"]), `${at}.persist`);
      const slot = int(po, "slot", `${at}.persist`, 0, 0);
      if (slot >= count)
        throw new ConfigError(
          `${at}.persist.slot: ${slot} must be < slots.count (${count})`,
        );
      persist = {
        slot,
        skipIfClean: bool(po, "skipIfClean", `${at}.persist`, true),
      };
    }
  }
  return {
    count,
    window,
    sideReserve,
    ...(perSlot !== undefined ? { perSlot } : {}),
    routing,
    persist,
  };
}

function parseDeviceSharing(
  o: Json,
  key: string,
  at: string,
  def?: DeviceSharing,
): DeviceSharing {
  const v = o[key];
  if (v === undefined && def !== undefined) return def;
  if (v !== "exclusive" && v !== "budget")
    throw new ConfigError(`${at}.${key}: expected "exclusive" or "budget"`);
  return v;
}

function parseDevicePlacement(
  o: Json,
  devices: Record<string, DeviceSpec>,
  at: string,
): {
  devices: string[];
  deviceClaims: DeviceClaim[];
  declaredDevices: string[];
  devicePolicy: DevicePolicy;
} {
  const devicePolicy = (o.devicePolicy ?? "all") as DevicePolicy;
  if (devicePolicy !== "all" && devicePolicy !== "first-configured") {
    throw new ConfigError(
      `${at}.devicePolicy: expected "all" or "first-configured"`,
    );
  }
  const raw = o.devices;
  if (raw !== undefined && typeof raw === "object" && raw !== null && !Array.isArray(raw)) {
    const map = raw as Json;
    const declaredDevices = Object.keys(map);
    if (!declaredDevices.length)
      throw new ConfigError(`${at}.devices: expected at least one device claim`);
    if (devicePolicy !== "all")
      throw new ConfigError(
        `${at}.devicePolicy: "first-configured" requires array shorthand for devices`,
      );
    const missing = declaredDevices.filter((d) => !devices[d]);
    if (missing.length)
      throw new ConfigError(
        `${at}.devices: unknown device(s): ${missing.join(", ")}`,
      );
    const deviceClaims: DeviceClaim[] = [];
    for (const devId of declaredDevices) {
      const claimAt = `${at}.devices.${devId}`;
      const co = obj(map[devId], claimAt);
      checkKeys(co, new Set(["sharing", "memMiB"]), claimAt);
      const sharing = parseDeviceSharing(co, "sharing", claimAt);
      const memMiB = optInt(co, "memMiB", claimAt, 1);
      const dev = devices[devId]!;
      if (sharing === "budget") {
        if (dev.sharing !== "budget")
          throw new ConfigError(
            `${claimAt}.sharing: device "${devId}" has sharing "exclusive" and cannot accept a "budget" claim`,
          );
        if (memMiB === undefined)
          throw new ConfigError(
            `${claimAt}.memMiB: required when sharing is "budget"`,
          );
        if (memMiB > dev.capacityMiB!)
          throw new ConfigError(
            `${claimAt}.memMiB: ${memMiB} exceeds ${devId}.capacityMiB (${dev.capacityMiB})`,
          );
        deviceClaims.push({ device: devId, sharing: "budget", memMiB });
      } else {
        if (
          memMiB !== undefined &&
          dev.capacityMiB !== undefined &&
          memMiB > dev.capacityMiB
        )
          throw new ConfigError(
            `${claimAt}.memMiB: ${memMiB} exceeds ${devId}.capacityMiB (${dev.capacityMiB})`,
          );
        deviceClaims.push({
          device: devId,
          sharing: "exclusive",
          ...(memMiB !== undefined ? { memMiB } : {}),
        });
      }
    }
    return {
      devices: declaredDevices,
      deviceClaims,
      declaredDevices,
      devicePolicy,
    };
  }

  const declaredDevices = strArr(o, "devices", at);
  if (!declaredDevices.length)
    throw new ConfigError(
      `${at}.devices: expected a non-empty array of device ids or a device claims object`,
    );
  if (devicePolicy === "all") {
    const missing = declaredDevices.filter((d) => !devices[d]);
    if (missing.length)
      throw new ConfigError(
        `${at}.devices: unknown device(s): ${missing.join(", ")}`,
      );
    const unique = [...new Set(declaredDevices)];
    if (unique.length !== declaredDevices.length)
      throw new ConfigError(`${at}.devices: duplicate device id`);
    return {
      devices: unique,
      deviceClaims: unique.map((device) => ({ device, sharing: "exclusive" })),
      declaredDevices,
      devicePolicy,
    };
  }
  const chosen = declaredDevices.find((d) => !!devices[d]);
  if (!chosen) {
    throw new ConfigError(
      `${at}.devices: none of [${declaredDevices.join(", ")}] is configured in devices`,
    );
  }
  return {
    devices: [chosen],
    deviceClaims: [{ device: chosen, sharing: "exclusive" }],
    declaredDevices,
    devicePolicy,
  };
}

function resolveBinary(
  name: string,
  binaries: Record<string, string>,
  rootDir: string,
  at: string,
): string {
  const envNames = BINARY_ENV[name] ?? [
    `MODEL_SERVICE_BIN_${name.toUpperCase().replace(/[^A-Z0-9]+/g, "_")}`,
  ];
  const configured = binaries[name];
  for (const envName of envNames) {
    if (process.env[envName] !== undefined) {
      const v = envSetting([envName], "");
      return resolveExecutable(v, rootDir);
    }
  }
  if (!configured)
    throw new ConfigError(
      `${at}: binary "${name}" is not declared in binaries`,
    );
  return resolveExecutable(configured, rootDir);
}

/** List all recipe template IDs available across `recipeDirs`. */
export function listRecipeTemplates(
  recipeDirs: string[],
): { id: string; path: string; dir: string }[] {
  const seen = new Map<string, { id: string; path: string; dir: string }>();
  const walk = (base: string, cur: string) => {
    if (!existsSync(cur)) return;
    for (const entry of readdirSync(cur, { withFileTypes: true })) {
      const full = join(cur, entry.name);
      if (entry.isDirectory()) {
        walk(base, full);
      } else if (entry.isFile() && entry.name.endsWith(".json")) {
        const rel = full.slice(base.length + 1).replace(/\.json$/, "");
        if (!seen.has(rel)) seen.set(rel, { id: rel, path: full, dir: base });
      }
    }
  };
  for (const dir of recipeDirs) walk(dir, dir);
  return [...seen.values()].sort((a, b) => a.id.localeCompare(b.id));
}

function readRecipeTemplate(
  recipeId: string,
  recipeDirs: string[],
  at: string,
): { path: string; raw: Json } {
  const clean = safeRelative(recipeId.replace(/\.json$/, ""));
  for (const dir of recipeDirs) {
    const candidate = resolve(dir, `${clean}.json`);
    if (!inside(dir, candidate))
      throw new ConfigError(
        `${at}: recipe "${recipeId}" escapes recipe directory`,
      );
    if (existsSync(candidate)) {
      try {
        return {
          path: candidate,
          raw: obj(
            JSON.parse(readFileSync(candidate, "utf8")),
            `recipe ${recipeId}`,
          ),
        };
      } catch (e) {
        throw new ConfigError(
          `${at}: failed to parse recipe "${recipeId}" (${candidate}): ${(e as Error).message}`,
        );
      }
    }
  }
  throw new ConfigError(
    `${at}: recipe "${recipeId}" not found in [${recipeDirs.join(", ")}]`,
  );
}

function parsePolicy(raw: unknown): PolicySpec {
  const po = obj(raw ?? {}, "policy");
  checkKeys(
    po,
    new Set(["exclusivity", "scheduler", "timeouts", "limits", "pins"]),
    "policy",
  );
  const ex = obj(po.exclusivity ?? {}, "policy.exclusivity");
  checkKeys(
    ex,
    new Set(["mode", "onConflict", "idleReleaseMs", "exemptClients"]),
    "policy.exclusivity",
  );
  const mode = (ex.mode ?? "single-client") as ExclusivityPolicy["mode"];
  if (mode !== "single-client" && mode !== "per-device" && mode !== "shared") {
    throw new ConfigError(
      `policy.exclusivity.mode: expected "single-client", "per-device", or "shared"`,
    );
  }
  const onConflict = (ex.onConflict ?? "reject") as "reject";
  if (onConflict !== "reject")
    throw new ConfigError(`policy.exclusivity.onConflict: expected "reject"`);

  const sc = obj(po.scheduler ?? {}, "policy.scheduler");
  checkKeys(
    sc,
    new Set([
      "holdMs",
      "holdRemoteMs",
      "overlapRemotePrewarm",
      "maxStreak",
      "chatLingerMs",
      "idleReturnMs",
      "pollBackoffMs",
    ]),
    "policy.scheduler",
  );
  const ms = obj(sc.maxStreak ?? {}, "policy.scheduler.maxStreak");
  const backoffRaw = sc.pollBackoffMs ?? [25, 50, 100, 200];
  if (
    !Array.isArray(backoffRaw) ||
    !backoffRaw.length ||
    backoffRaw.some(
      (x) => typeof x !== "number" || !Number.isInteger(x) || x < 1,
    )
  ) {
    throw new ConfigError(
      "policy.scheduler.pollBackoffMs: expected a non-empty array of positive integers",
    );
  }

  const to = obj(po.timeouts ?? {}, "policy.timeouts");
  checkKeys(
    to,
    new Set(["chatDeadlineMs", "chatStallMs", "drainTimeoutMs"]),
    "policy.timeouts",
  );

  const lo = obj(po.limits ?? {}, "policy.limits");
  checkKeys(
    lo,
    new Set([
      "maxQueuedTasks",
      "blobMaxBytes",
      "maxImagePixels",
      "retentionDays",
      "diskFloorMiB",
    ]),
    "policy.limits",
  );

  const pi = obj(po.pins ?? {}, "policy.pins");
  checkKeys(pi, new Set(["defaultTtlMs", "maxTtlMs"]), "policy.pins");
  const defaultTtlMs = int(pi, "defaultTtlMs", "policy.pins", 120_000, 1000);
  const maxTtlMs = int(pi, "maxTtlMs", "policy.pins", 600_000, 1000);
  if (defaultTtlMs > maxTtlMs)
    throw new ConfigError(
      `policy.pins.defaultTtlMs (${defaultTtlMs}) cannot exceed policy.pins.maxTtlMs (${maxTtlMs})`,
    );

  return {
    exclusivity: {
      mode,
      onConflict,
      idleReleaseMs: int(
        ex,
        "idleReleaseMs",
        "policy.exclusivity",
        120_000,
        1000,
      ),
      exemptClients: strArr(ex, "exemptClients", "policy.exclusivity", [
        "modelctl",
        "healthcheck",
      ]),
    },
    scheduler: {
      holdMs: int(sc, "holdMs", "policy.scheduler", 15_000, 0),
      holdRemoteMs: int(sc, "holdRemoteMs", "policy.scheduler", 600_000, 0),
      overlapRemotePrewarm: bool(
        sc,
        "overlapRemotePrewarm",
        "policy.scheduler",
        true,
      ),
      maxStreak: {
        interactive: int(ms, "interactive", "policy.scheduler.maxStreak", 8, 1),
        batch: int(ms, "batch", "policy.scheduler.maxStreak", 32, 1),
      },
      chatLingerMs: int(sc, "chatLingerMs", "policy.scheduler", 5000, 0),
      idleReturnMs: int(sc, "idleReturnMs", "policy.scheduler", 90_000, 0),
      pollBackoffMs: backoffRaw as number[],
    },
    timeouts: {
      chatDeadlineMs: int(
        to,
        "chatDeadlineMs",
        "policy.timeouts",
        30 * 60_000,
        1000,
      ),
      chatStallMs: int(to, "chatStallMs", "policy.timeouts", 300_000, 100),
      drainTimeoutMs: int(
        to,
        "drainTimeoutMs",
        "policy.timeouts",
        120_000,
        1000,
      ),
    },
    limits: {
      maxQueuedTasks: int(lo, "maxQueuedTasks", "policy.limits", 64, 1),
      blobMaxBytes: int(
        lo,
        "blobMaxBytes",
        "policy.limits",
        200 * 1024 * 1024,
        1,
      ),
      maxImagePixels: int(
        lo,
        "maxImagePixels",
        "policy.limits",
        64 * 1024 * 1024,
        1,
      ),
      retentionDays: int(lo, "retentionDays", "policy.limits", 7, 0),
      diskFloorMiB: int(lo, "diskFloorMiB", "policy.limits", 20 * 1024, 0),
    },
    pins: {
      defaultTtlMs,
      maxTtlMs,
    },
  };
}

function parseCapabilities(
  raw: unknown,
  at: string,
): EnabledLlamaRouterModel["capabilities"] {
  const o = obj(raw ?? {}, at);
  checkKeys(o, new Set(["chat", "embeddings", "stt", "tts"]), at);
  let stt: SttCapability | undefined;
  if (o.stt !== undefined && o.stt !== false && o.stt !== null) {
    const so = obj(o.stt, `${at}.stt`);
    checkKeys(so, new Set(["maxSeconds"]), `${at}.stt`);
    stt = { maxSeconds: int(so, "maxSeconds", `${at}.stt`, 600, 1) };
  }
  let tts: TtsCapability | undefined;
  if (o.tts !== undefined && o.tts !== false && o.tts !== null) {
    const to = obj(o.tts, `${at}.tts`);
    checkKeys(
      to,
      new Set([
        "voices",
        "defaultVoice",
        "maxChars",
        "sampleRate",
        "streaming",
        "request",
      ]),
      `${at}.tts`,
    );
    const voices = strArr(to, "voices", `${at}.tts`);
    const defaultVoice = optStr(to, "defaultVoice", `${at}.tts`);
    if (
      defaultVoice !== undefined &&
      voices.length &&
      !voices.includes(defaultVoice)
    ) {
      throw new ConfigError(
        `${at}.tts.defaultVoice: "${defaultVoice}" is not in voices`,
      );
    }
    tts = {
      voices,
      ...(defaultVoice !== undefined ? { defaultVoice } : {}),
      maxChars: int(to, "maxChars", `${at}.tts`, 600, 1),
      sampleRate: int(to, "sampleRate", `${at}.tts`, 24000, 8000),
      streaming: bool(to, "streaming", `${at}.tts`, false),
      request: obj(to.request ?? {}, `${at}.tts.request`),
    };
  }
  const embeddings = bool(o, "embeddings", at, false);
  return {
    chat: bool(o, "chat", at, false),
    ...(embeddings ? { embeddings } : {}),
    ...(stt ? { stt } : {}),
    ...(tts ? { tts } : {}),
  };
}

/** `description` / `tags` from a recipe, with the enable entry overriding either. */
function parseMeta(
  rec: Json,
  eo: Json,
  recipeAt: string,
  at: string,
): { description?: string; tags: string[] } {
  const description =
    optStr(eo, "description", at) ?? optStr(rec, "description", recipeAt);
  const tags =
    eo.tags !== undefined
      ? strArr(eo, "tags", at)
      : strArr(rec, "tags", recipeAt);
  if (tags.some((t) => t === ""))
    throw new ConfigError(`${at}.tags: expected non-empty strings`);
  return {
    ...(description !== undefined ? { description } : {}),
    tags: [...new Set(tags)],
  };
}

const INI_IDENT = /^[a-zA-Z_][a-zA-Z0-9_.-]*$/;

/**
 * Translate llama-server command-line args into llama-server preset ini lines (`--flag value` ->
 * `flag = value`, bare `--flag` -> `flag = true`). The preset parser accepts every flag name with
 * its dashes stripped; values stop at `;`, `#`, or a newline, so those are refused.
 */
export function iniLinesFromArgs(args: string[], at: string): string[] {
  const lines: string[] = [];
  for (let i = 0; i < args.length; i++) {
    const tok = args[i]!;
    if (!tok.startsWith("-"))
      throw new ConfigError(
        `${at}: "${tok}" is not a flag (router model args must be "--flag" or "--flag value" pairs)`,
      );
    if (OWNED_LLAMA_FLAGS.includes(tok))
      throw new ConfigError(`${at}: "${tok}" is owned by model-service`);
    const key = tok.replace(/^-+/, "");
    if (!INI_IDENT.test(key))
      throw new ConfigError(
        `${at}: "${tok}" cannot be written as a preset key`,
      );
    const next = args[i + 1];
    const hasValue =
      next !== undefined && (!next.startsWith("-") || /^-\d/.test(next));
    if (hasValue) {
      if (/[;#\n]/.test(next))
        throw new ConfigError(
          `${at}: value for "${tok}" may not contain ";", "#", or a newline`,
        );
      lines.push(`${key} = ${next}`);
      i++;
    } else {
      lines.push(`${key} = true`);
    }
  }
  return lines;
}

/** Shared llama recipe keys (standalone or attached to a router runtime). */
const LLAMA_RECIPE_KEYS = new Set([
  "adapter",
  "binary",
  "name",
  "description",
  "tags",
  "files",
  "context",
  "ctxCheckpoints",
  "args",
  "env",
  "input",
  "tools",
  "thinking",
  "embeddings",
  "defaults",
  "requires",
  "loras",
]);

export interface LoadOptions {
  /** Base directory for resolving checkout-relative paths in host.json. Defaults to repoRoot. */
  rootDir?: string;
}

export function parseHostConfig(
  raw: unknown,
  cfgPath: string,
  options: LoadOptions = {},
): ResolvedConfig {
  const rootDir = options.rootDir ?? repoRoot;
  const r = obj(raw, "host");
  checkKeys(r, HOST_KEYS, "host");

  const schemaVersion = int(r, "schemaVersion", "host", undefined, 1);
  if (schemaVersion !== 2)
    throw new ConfigError(
      `host.schemaVersion: expected 2, got ${schemaVersion}`,
    );

  const dataRoot = resolve(
    rootDir,
    envSetting(
      ["MODEL_SERVICE_DATA_DIR"],
      str(r, "dataRoot", "host", "data/model-service"),
    ),
  );
  const modelsDir = resolve(
    rootDir,
    envSetting(
      ["MODEL_SERVICE_MODELS_DIR"],
      str(r, "modelsDir", "host", "models"),
    ),
  );
  const sdRoot = join(modelsDir, "derived/sdroot");
  const recipeDirs = strArr(r, "recipeDirs", "host", [
    "recipes",
    "recipes.local",
  ]).map((d) => resolve(rootDir, d));

  const slotsRaw = obj(r.slots ?? {}, "slots");
  checkKeys(slotsRaw, new Set(["dir", "maxMiB"]), "slots");
  const slotDirRaw =
    process.env.MODEL_SERVICE_SLOT_DIR ?? optStr(slotsRaw, "dir", "slots");
  if (
    process.env.MODEL_SERVICE_SLOT_DIR !== undefined &&
    !process.env.MODEL_SERVICE_SLOT_DIR.trim()
  ) {
    throw new ConfigError("MODEL_SERVICE_SLOT_DIR must not be empty");
  }
  const slots = {
    dir: slotDirRaw ? resolve(rootDir, slotDirRaw) : join(dataRoot, "slots"),
    ...(optInt(slotsRaw, "maxMiB", "slots", 1) !== undefined
      ? { maxMiB: optInt(slotsRaw, "maxMiB", "slots", 1) }
      : {}),
  };

  const listenRaw = obj(r.listen ?? {}, "listen");
  checkKeys(
    listenRaw,
    new Set(["host", "port", "extraHosts", "allowedOrigins"]),
    "listen",
  );
  const listen = {
    host: str(listenRaw, "host", "listen", "127.0.0.1"),
    port: int(listenRaw, "port", "listen", 8095, 1),
    extraHosts: strArr(listenRaw, "extraHosts", "listen"),
    allowedOrigins: strArr(listenRaw, "allowedOrigins", "listen"),
  };

  const binaries = strMap(r, "binaries", "host");
  const resolvedBinaries: Record<string, string> = {};
  for (const name of Object.keys(binaries)) {
    resolvedBinaries[name] = resolveBinary(
      name,
      binaries,
      rootDir,
      `binaries.${name}`,
    );
  }
  const baseIsolation = parseIsolation(r.isolation, null, "isolation");

  const devicesRaw = obj(r.devices, "devices");
  if (!Object.keys(devicesRaw).length)
    throw new ConfigError("devices: configure at least one device");
  const devices: Record<string, DeviceSpec> = {};
  for (const [id, dv] of Object.entries(devicesRaw)) {
    const at = `devices.${id}`;
    const o = obj(dv, at);
    checkKeys(
      o,
      new Set([
        "kind",
        "uuid",
        "sharing",
        "capacityMiB",
        "reserveMiB",
        "home",
        "fallback",
        "idleUnloadMs",
        "cpus",
        "memoryHighMiB",
        "memoryMaxMiB",
        "freedMs",
        "freeMs",
      ]),
      at,
    );
    const kind = str(o, "kind", at) as "gpu" | "cpu";
    if (kind !== "gpu" && kind !== "cpu")
      throw new ConfigError(`${at}.kind: expected "gpu" or "cpu"`);
    const sharing = parseDeviceSharing(o, "sharing", at, "exclusive");
    const capacityMiB = optInt(o, "capacityMiB", at, 1);
    if (sharing === "budget" && capacityMiB === undefined)
      throw new ConfigError(
        `${at}.capacityMiB: required when sharing is "budget"`,
      );
    const envGpu =
      kind === "gpu"
        ? `MODEL_SERVICE_${id.toUpperCase().replace(/[^A-Z0-9]+/g, "_")}`
        : undefined;
    const uuid =
      kind === "gpu"
        ? envSetting(envGpu ? [envGpu] : [], str(o, "uuid", at))
        : "";
    const cpus = optStr(o, "cpus", at);
    if (cpus !== undefined) {
      try {
        cpuList(cpus);
      } catch (e) {
        throw new ConfigError(`${at}.cpus: ${(e as Error).message}`);
      }
    }
    devices[id] = {
      id,
      kind,
      uuid,
      sharing,
      ...(capacityMiB !== undefined ? { capacityMiB } : {}),
      reserveMiB: int(o, "reserveMiB", at, kind === "gpu" ? 512 : 8192, 0),
      ...(optStr(o, "home", at) !== undefined
        ? { home: optStr(o, "home", at) }
        : {}),
      ...(optStr(o, "fallback", at) !== undefined
        ? { fallback: optStr(o, "fallback", at) }
        : {}),
      ...(cpus !== undefined ? { cpus } : {}),
      ...(optInt(o, "memoryHighMiB", at, 1) !== undefined
        ? { memoryHighMiB: optInt(o, "memoryHighMiB", at, 1) }
        : {}),
      ...(optInt(o, "memoryMaxMiB", at, 1) !== undefined
        ? { memoryMaxMiB: optInt(o, "memoryMaxMiB", at, 1) }
        : {}),
      idleUnloadMs: int(o, "idleUnloadMs", at, 0, 0),
      freedMs: int(o, "freedMs", at, 10_000, 100),
      freeMs: int(o, "freeMs", at, 5000, 0),
    };
    const d = devices[id]!;
    if (d.idleUnloadMs > 0 && (d.home || d.fallback))
      throw new ConfigError(
        `${at}.idleUnloadMs: cannot be combined with home/fallback; an empty device would reload its home immediately`,
      );
  }

  const policy = parsePolicy(r.policy);

  const runtimesRaw = obj(r.runtimes ?? {}, "runtimes");
  const runtimes: Record<string, RuntimeSpec> = {};
  for (const [id, rv] of Object.entries(runtimesRaw)) {
    const at = `runtimes.${id}`;
    const o = obj(rv, at);
    const adapter = str(o, "adapter", at);
    const placement = parseDevicePlacement(o, devices, at);
    const isolation = parseIsolation(
      o.isolation,
      baseIsolation,
      `${at}.isolation`,
    );
    if (adapter === "sd") {
      checkKeys(
        o,
        new Set([
          "adapter",
          "binary",
          "devices",
          "devicePolicy",
          "backend",
          "modelDir",
          "upscalersDir",
          "args",
          "env",
          "isolation",
          "readyTimeoutMs",
          "renderTimeoutMs",
        ]),
        at,
      );
      const binary = str(o, "binary", at, "sd");
      const binaryPath = resolveBinary(
        binary,
        binaries,
        rootDir,
        `${at}.binary`,
      );
      const args = strArr(o, "args", at);
      const bad = args.find((a) => OWNED_SD_FLAGS.includes(a));
      if (bad)
        throw new ConfigError(`${at}.args: "${bad}" is owned by model-service`);
      const modelDir = optStr(o, "modelDir", at)
        ? resolve(rootDir, optStr(o, "modelDir", at)!)
        : sdRoot;
      const upscalersDir = optStr(o, "upscalersDir", at)
        ? resolve(rootDir, optStr(o, "upscalersDir", at)!)
        : undefined;
      const spec: SdRuntimeSpec = {
        id,
        adapter: "sd",
        binary,
        binaryPath,
        ...placement,
        backend: str(o, "backend", at),
        modelDir,
        ...(upscalersDir ? { upscalersDir } : {}),
        args,
        env: strMap(o, "env", at),
        isolation,
        readyTimeoutMs: int(o, "readyTimeoutMs", at, 120_000, 1),
        renderTimeoutMs: int(o, "renderTimeoutMs", at, 600_000, 100),
      };
      runtimes[id] = spec;
    } else if (adapter === "llama-router") {
      checkKeys(
        o,
        new Set([
          "adapter",
          "binary",
          "devices",
          "devicePolicy",
          "env",
          "isolation",
          "readyTimeoutMs",
          "loadTimeoutMs",
          "swapIdleUnloadMs",
        ]),
        at,
      );
      const binary = str(o, "binary", at, "llama");
      const binaryPath = resolveBinary(
        binary,
        binaries,
        rootDir,
        `${at}.binary`,
      );
      const spec: LlamaRouterRuntimeSpec = {
        id,
        adapter: "llama-router",
        binary,
        binaryPath,
        ...placement,
        env: strMap(o, "env", at),
        isolation,
        readyTimeoutMs: int(o, "readyTimeoutMs", at, 60_000, 1),
        loadTimeoutMs: int(o, "loadTimeoutMs", at, 120_000, 1),
        swapIdleUnloadMs: int(o, "swapIdleUnloadMs", at, 0, 0),
      };
      runtimes[id] = spec;
    } else {
      throw new ConfigError(
        `${at}.adapter: expected "sd" or "llama-router", got "${adapter}"`,
      );
    }
  }

  const enableRaw = obj(r.enable ?? {}, "enable");
  const enabled: Record<string, EnabledEntry> = {};
  for (const [id, ev] of Object.entries(enableRaw)) {
    const at = `enable.${id}`;
    if (runtimes[id])
      throw new ConfigError(`${at}: id "${id}" collides with a runtime id`);
    const eo = obj(ev, at);
    const recipeId = str(eo, "recipe", at);
    const { raw: rec } = readRecipeTemplate(
      recipeId,
      recipeDirs,
      `${at}.recipe`,
    );
    const adapter = str(rec, "adapter", `recipe ${recipeId}`);

    if (adapter === "llama" && eo.runtime !== undefined) {
      // A llama recipe attached to a llama-router runtime becomes a router model (e.g., PE on gpu1 aux router).
      checkKeys(rec, LLAMA_RECIPE_KEYS, `recipe ${recipeId}`);
      checkKeys(
        eo,
        new Set([
          "recipe",
          "runtime",
          "residency",
          "ctxSize",
          "memMiB",
          "capabilities",
          "args",
          "description",
          "tags",
          "env",
          "thinking",
        ]),
        at,
      );
      for (const k of ["env", "thinking"] as const) {
        if (eo[k] !== undefined || rec[k] !== undefined) {
          throw new ConfigError(
            `${at}.${k}: not supported for a llama recipe attached to a llama-router runtime (per-model env/thinking cannot be expressed in a router preset)`,
          );
        }
      }
      const runtimeId = str(eo, "runtime", at);
      const rt = runtimes[runtimeId];
      if (!rt || rt.adapter !== "llama-router")
        throw new ConfigError(
          `${at}.runtime: "${runtimeId}" is not a llama-router runtime`,
        );
      if (id === SWAP_LANE)
        throw new ConfigError(`${at}: "${SWAP_LANE}" is reserved`);
      const residency = (eo.residency ?? "swap") as "pinned" | "swap";
      if (residency !== "pinned" && residency !== "swap")
        throw new ConfigError(`${at}.residency: expected "pinned" or "swap"`);
      const { fileRefs, files } = parseFiles(
        rec.files,
        `recipe ${recipeId}.files`,
        modelsDir,
      );
      if (!files.model)
        throw new ConfigError(`recipe ${recipeId}.files.model: required`);
      const ctxSize = int(
        eo,
        "ctxSize",
        at,
        int(rec, "context", `recipe ${recipeId}`, 32768, 512),
        512,
      );
      const memMiB = optInt(eo, "memMiB", at, 1);
      const recipeEmbeddings = bool(
        rec,
        "embeddings",
        `recipe ${recipeId}`,
        false,
      );
      const capabilities = parseCapabilities(
        eo.capabilities ?? {
          chat: !recipeEmbeddings,
          embeddings: recipeEmbeddings,
        },
        `${at}.capabilities`,
      );
      const args = [
        ...strArr(rec, "args", `recipe ${recipeId}`),
        ...strArr(eo, "args", at),
      ];
      iniLinesFromArgs(args, `${at}.args`);
      enabled[id] = {
        ...parseMeta(rec, eo, `recipe ${recipeId}`, at),
        id,
        recipeId,
        adapter: "llama-router-model",
        runtime: runtimeId,
        residency,
        fileRefs,
        files,
        model: files.model.path,
        ...(files.mmproj ? { mmproj: files.mmproj.path } : {}),
        ctxSize,
        ...(memMiB !== undefined ? { memMiB } : {}),
        args,
        capabilities,
        loras: parseLoras(
          rec.loras,
          `recipe ${recipeId}.loras`,
          modelsDir,
          "llama",
        ),
      } satisfies EnabledLlamaRouterModel;
      continue;
    }

    if (adapter === "llama") {
      checkKeys(rec, LLAMA_RECIPE_KEYS, `recipe ${recipeId}`);
      checkKeys(
        eo,
        new Set([
          "recipe",
          "binary",
          "name",
          "description",
          "tags",
          "devices",
          "devicePolicy",
          "context",
          "ctxCheckpoints",
          "slots",
          "args",
          "env",
          "isolation",
          "readyTimeoutMs",
          "thinking",
          "embeddings",
        ]),
        at,
      );
      const placement = parseDevicePlacement(eo, devices, at);
      const binary = str(
        eo,
        "binary",
        at,
        str(rec, "binary", `recipe ${recipeId}`, "llama"),
      );
      const binaryPath = resolveBinary(
        binary,
        binaries,
        rootDir,
        `${at}.binary`,
      );
      const { fileRefs, files } = parseFiles(
        rec.files,
        `recipe ${recipeId}.files`,
        modelsDir,
      );
      if (!files.model)
        throw new ConfigError(`recipe ${recipeId}.files.model: required`);
      const defaultsObj = obj(
        rec.defaults ?? {},
        `recipe ${recipeId}.defaults`,
      );
      const defaultSlots = parseSlots(
        defaultsObj.slots,
        {
          count: 1,
          window: "shared",
          sideReserve: 16384,
          routing: "none",
          persist: "none",
        },
        `recipe ${recipeId}.defaults.slots`,
      );
      const slotsSpec = parseSlots(eo.slots, defaultSlots, `${at}.slots`);
      const context = int(
        eo,
        "context",
        at,
        int(rec, "context", `recipe ${recipeId}`, undefined, 512),
        512,
      );
      const args = [
        ...strArr(rec, "args", `recipe ${recipeId}`),
        ...strArr(eo, "args", at),
      ];
      const badFlag = args.find((a) => OWNED_LLAMA_FLAGS.includes(a));
      if (badFlag)
        throw new ConfigError(
          `${at}.args: "${badFlag}" is owned by model-service`,
        );
      if (
        slotsSpec.window === "split" &&
        slotsSpec.count > 1 &&
        slotsSpec.perSlot! * slotsSpec.count > context
      ) {
        throw new ConfigError(
          `${at}.slots: perSlot ${slotsSpec.perSlot} * ${slotsSpec.count} exceeds context ${context}`,
        );
      }
      if (
        slotsSpec.window === "shared" &&
        slotsSpec.count > 1 &&
        context - slotsSpec.sideReserve <= 0
      ) {
        throw new ConfigError(
          `${at}.slots: context ${context} leaves nothing after sideReserve ${slotsSpec.sideReserve}`,
        );
      }
      const input = strArr(rec, "input", `recipe ${recipeId}`, ["text"]);
      if (input.some((x) => x !== "text" && x !== "image"))
        throw new ConfigError(
          `recipe ${recipeId}.input: only "text" and "image"`,
        );
      const thinkingRaw =
        eo.thinking !== undefined ? eo.thinking : rec.thinking;
      let thinking: ThinkingSpec | undefined;
      if (thinkingRaw !== undefined && thinkingRaw !== null) {
        const to = obj(thinkingRaw, `${at}.thinking`);
        checkKeys(
          to,
          new Set(["budgetTokens", "budgetMessage"]),
          `${at}.thinking`,
        );
        thinking = {
          budgetTokens: int(to, "budgetTokens", `${at}.thinking`, undefined, 1),
          budgetMessage: str(to, "budgetMessage", `${at}.thinking`),
        };
      }
      const embeddings =
        eo.embeddings !== undefined
          ? bool(eo, "embeddings", at, false)
          : bool(rec, "embeddings", `recipe ${recipeId}`, false);
      const loras = parseLoras(
        rec.loras,
        `recipe ${recipeId}.loras`,
        modelsDir,
        "llama",
      );
      if (Object.keys(loras).length && slotsSpec.persist !== "none") {
        throw new ConfigError(
          `${at}.slots.persist: adapters (recipe ${recipeId}.loras) cannot be combined with a persisted slot; a saved KV cache does not record which adapters produced it`,
        );
      }
      enabled[id] = {
        ...parseMeta(rec, eo, `recipe ${recipeId}`, at),
        id,
        recipeId,
        adapter: "llama",
        binary,
        binaryPath,
        name: str(eo, "name", at, str(rec, "name", `recipe ${recipeId}`, id)),
        ...placement,
        fileRefs,
        files,
        model: files.model.path,
        ...(files.mmproj ? { mmproj: files.mmproj.path } : {}),
        context,
        ctxCheckpoints: int(
          eo,
          "ctxCheckpoints",
          at,
          int(rec, "ctxCheckpoints", `recipe ${recipeId}`, 8, 0),
          0,
        ),
        slots: slotsSpec,
        args,
        env: {
          ...strMap(rec, "env", `recipe ${recipeId}`),
          ...strMap(eo, "env", at),
        },
        isolation: parseIsolation(
          eo.isolation,
          baseIsolation,
          `${at}.isolation`,
        ),
        readyTimeoutMs: int(
          eo,
          "readyTimeoutMs",
          at,
          int(
            defaultsObj,
            "readyTimeoutMs",
            `recipe ${recipeId}.defaults`,
            120_000,
            1,
          ),
          1,
        ),
        input: input as ("text" | "image")[],
        tools: bool(rec, "tools", `recipe ${recipeId}`, true),
        ...(thinking ? { thinking } : {}),
        embeddings,
        loras,
      } satisfies EnabledLlama;
    } else if (adapter === "llama-router-model") {
      checkKeys(
        rec,
        new Set([
          "adapter",
          "description",
          "tags",
          "files",
          "ctxSize",
          "memMiB",
          "capabilities",
          "args",
          "requires",
          "loras",
        ]),
        `recipe ${recipeId}`,
      );
      checkKeys(
        eo,
        new Set([
          "recipe",
          "runtime",
          "residency",
          "ctxSize",
          "memMiB",
          "capabilities",
          "args",
          "description",
          "tags",
        ]),
        at,
      );
      const runtimeId = str(eo, "runtime", at);
      const rt = runtimes[runtimeId];
      if (!rt || rt.adapter !== "llama-router")
        throw new ConfigError(
          `${at}.runtime: "${runtimeId}" is not a llama-router runtime`,
        );
      if (id === SWAP_LANE)
        throw new ConfigError(`${at}: "${SWAP_LANE}" is reserved`);
      const residency = (eo.residency ?? "swap") as "pinned" | "swap";
      if (residency !== "pinned" && residency !== "swap")
        throw new ConfigError(`${at}.residency: expected "pinned" or "swap"`);
      const { fileRefs, files } = parseFiles(
        rec.files,
        `recipe ${recipeId}.files`,
        modelsDir,
      );
      if (!files.model)
        throw new ConfigError(`recipe ${recipeId}.files.model: required`);
      const ctxSize = int(
        eo,
        "ctxSize",
        at,
        int(rec, "ctxSize", `recipe ${recipeId}`, 8192, 512),
        512,
      );
      const memMiB =
        optInt(eo, "memMiB", at, 1) ??
        optInt(rec, "memMiB", `recipe ${recipeId}`, 1);
      const capabilities = parseCapabilities(
        eo.capabilities ?? rec.capabilities,
        `${at}.capabilities`,
      );
      const args = [
        ...strArr(rec, "args", `recipe ${recipeId}`),
        ...strArr(eo, "args", at),
      ];
      iniLinesFromArgs(args, `${at}.args`);
      enabled[id] = {
        ...parseMeta(rec, eo, `recipe ${recipeId}`, at),
        id,
        recipeId,
        adapter: "llama-router-model",
        runtime: runtimeId,
        residency,
        fileRefs,
        files,
        model: files.model.path,
        ...(files.mmproj ? { mmproj: files.mmproj.path } : {}),
        ctxSize,
        ...(memMiB !== undefined ? { memMiB } : {}),
        args,
        capabilities,
        loras: parseLoras(
          rec.loras,
          `recipe ${recipeId}.loras`,
          modelsDir,
          "llama",
        ),
      } satisfies EnabledLlamaRouterModel;
    } else if (adapter === "sd-recipe") {
      checkKeys(
        rec,
        new Set([
          "adapter",
          "description",
          "tags",
          "sdRecipe",
          "files",
          "sample",
          "limits",
          "modes",
          "enhancer",
          "requires",
          "loras",
        ]),
        `recipe ${recipeId}`,
      );
      checkKeys(
        eo,
        new Set([
          "recipe",
          "runtime",
          "description",
          "tags",
          "sample",
          "limits",
          "modes",
          "enhancer",
        ]),
        at,
      );
      const runtimeId = str(eo, "runtime", at);
      const rt = runtimes[runtimeId];
      if (!rt || rt.adapter !== "sd")
        throw new ConfigError(
          `${at}.runtime: "${runtimeId}" is not an sd runtime`,
        );
      const { fileRefs, files } = parseFiles(
        rec.files,
        `recipe ${recipeId}.files`,
        modelsDir,
      );
      const models: Record<string, string> = {};
      for (const [slot, ref] of Object.entries(fileRefs)) {
        try {
          models[slot] = sdModelId(slot, ref, modelsDir);
        } catch (e) {
          throw new ConfigError(
            `recipe ${recipeId}.files.${slot}: ${(e as Error).message}`,
          );
        }
      }
      const lim = obj(eo.limits ?? rec.limits ?? {}, `${at}.limits`);
      const modes = strArr(eo.modes !== undefined ? eo : rec, "modes", at, [
        "generate",
      ]);
      if (
        !modes.length ||
        modes.some((m) => m !== "generate" && m !== "edit")
      ) {
        throw new ConfigError(
          `${at}.modes: expected subset of ["generate", "edit"]`,
        );
      }
      const enhRaw = obj(eo.enhancer ?? rec.enhancer ?? {}, `${at}.enhancer`);
      const family = (enhRaw.family ?? null) as
        "qwen" | "flux3" | "ideogram" | null;
      if (
        family !== null &&
        family !== "qwen" &&
        family !== "flux3" &&
        family !== "ideogram"
      ) {
        throw new ConfigError(
          `${at}.enhancer.family: expected "qwen", "flux3", "ideogram", or null`,
        );
      }
      enabled[id] = {
        ...parseMeta(rec, eo, `recipe ${recipeId}`, at),
        id,
        recipeId,
        adapter: "sd-recipe",
        runtime: runtimeId,
        sdRecipe: str(rec, "sdRecipe", `recipe ${recipeId}`, id),
        fileRefs,
        files,
        models,
        loras: parseLoras(
          rec.loras,
          `recipe ${recipeId}.loras`,
          modelsDir,
          "sd",
        ),
        sample: {
          ...obj(rec.sample ?? {}, `recipe ${recipeId}.sample`),
          ...obj(eo.sample ?? {}, `${at}.sample`),
        },
        limits: {
          maxPixels: int(lim, "maxPixels", `${at}.limits`, 1024 * 1024, 65536),
          maxInputImages: int(lim, "maxInputImages", `${at}.limits`, 4, 0),
        },
        modes: modes as ("generate" | "edit")[],
        enhancer: {
          family,
          default: bool(enhRaw, "default", `${at}.enhancer`, false),
        },
      } satisfies EnabledSdRecipe;
    } else if (adapter === "http") {
      checkKeys(
        rec,
        new Set([
          "adapter",
          "binary",
          "description",
          "tags",
          "files",
          "command",
          "env",
          "health",
          "protocols",
          "context",
          "input",
          "readyTimeoutMs",
          "requires",
        ]),
        `recipe ${recipeId}`,
      );
      checkKeys(
        eo,
        new Set([
          "recipe",
          "binary",
          "description",
          "tags",
          "devices",
          "devicePolicy",
          "command",
          "env",
          "isolation",
          "readyTimeoutMs",
        ]),
        at,
      );
      const placement = parseDevicePlacement(eo, devices, at);
      const binary = str(
        eo,
        "binary",
        at,
        str(rec, "binary", `recipe ${recipeId}`),
      );
      const binaryPath = resolveBinary(
        binary,
        binaries,
        rootDir,
        `${at}.binary`,
      );
      const { fileRefs, files } = parseFiles(
        rec.files ?? {},
        `recipe ${recipeId}.files`,
        modelsDir,
      );
      const ho = obj(rec.health ?? {}, `recipe ${recipeId}.health`);
      const protocols = strArr(rec, "protocols", `recipe ${recipeId}`, [
        "upstream",
      ]);
      const allowedProto = new Set<HttpProtocol>([
        "upstream",
        "openai-chat",
        "openai-embeddings",
        "openai-stt",
        "openai-tts",
        "openai-images",
      ]);
      for (const p of protocols)
        if (!allowedProto.has(p as HttpProtocol))
          throw new ConfigError(
            `recipe ${recipeId}.protocols: unknown protocol "${p}"`,
          );
      // The engine's own command decides its context and accepted inputs; a recipe may declare
      // what they are for discovery. Undeclared stays unknown rather than defaulted.
      const context = optInt(rec, "context", `recipe ${recipeId}`, 512);
      const input =
        rec.input === undefined || rec.input === null
          ? undefined
          : (strArr(rec, "input", `recipe ${recipeId}`) as ("text" | "image")[]);
      if (input?.some((x) => x !== "text" && x !== "image"))
        throw new ConfigError(`recipe ${recipeId}.input: only "text" and "image"`);
      if (input !== undefined && !input.length)
        throw new ConfigError(`recipe ${recipeId}.input: expected at least "text"`);
      const command =
        eo.command !== undefined
          ? strArr(eo, "command", at)
          : strArr(rec, "command", `recipe ${recipeId}`);
      validatePlaceholders(
        command,
        new Set(Object.keys(files)),
        new Set(),
        `recipe ${recipeId}.command`,
      );
      enabled[id] = {
        ...parseMeta(rec, eo, `recipe ${recipeId}`, at),
        id,
        recipeId,
        adapter: "http",
        binary,
        binaryPath,
        ...placement,
        fileRefs,
        files,
        command,
        env: {
          ...strMap(rec, "env", `recipe ${recipeId}`),
          ...strMap(eo, "env", at),
        },
        isolation: parseIsolation(
          eo.isolation,
          baseIsolation,
          `${at}.isolation`,
        ),
        health: {
          path: str(ho, "path", `recipe ${recipeId}.health`, "/health"),
          expectStatus: int(
            ho,
            "expectStatus",
            `recipe ${recipeId}.health`,
            200,
            100,
          ),
          timeoutMs: int(
            ho,
            "timeoutMs",
            `recipe ${recipeId}.health`,
            60_000,
            100,
          ),
        },
        protocols: protocols as HttpProtocol[],
        ...(context !== undefined ? { context } : {}),
        ...(input ? { input } : {}),
        readyTimeoutMs: int(
          eo,
          "readyTimeoutMs",
          at,
          int(rec, "readyTimeoutMs", `recipe ${recipeId}`, 60_000, 1),
          1,
        ),
      } satisfies EnabledHttp;
    } else if (adapter === "cli") {
      checkKeys(
        rec,
        new Set([
          "adapter",
          "binary",
          "description",
          "tags",
          "files",
          "inputs",
          "outputs",
          "command",
          "env",
          "timeoutMs",
          "requires",
        ]),
        `recipe ${recipeId}`,
      );
      checkKeys(
        eo,
        new Set([
          "recipe",
          "binary",
          "description",
          "tags",
          "devices",
          "devicePolicy",
          "env",
          "isolation",
          "timeoutMs",
        ]),
        at,
      );
      const placement = parseDevicePlacement(eo, devices, at);
      const binary = str(
        eo,
        "binary",
        at,
        str(rec, "binary", `recipe ${recipeId}`),
      );
      const binaryPath = resolveBinary(
        binary,
        binaries,
        rootDir,
        `${at}.binary`,
      );
      const { fileRefs, files } = parseFiles(
        rec.files ?? {},
        `recipe ${recipeId}.files`,
        modelsDir,
      );
      const inputsRaw = obj(rec.inputs ?? {}, `recipe ${recipeId}.inputs`);
      const inputs: Record<string, CliInputDef> = {};
      for (const [ik, iv] of Object.entries(inputsRaw)) {
        const io = obj(iv, `recipe ${recipeId}.inputs.${ik}`);
        const kind = str(
          io,
          "kind",
          `recipe ${recipeId}.inputs.${ik}`,
        ) as CliInputDef["kind"];
        if (
          !["blob", "string", "integer", "number", "boolean"].includes(kind)
        ) {
          throw new ConfigError(
            `recipe ${recipeId}.inputs.${ik}.kind: unknown input kind "${kind}"`,
          );
        }
        inputs[ik] = {
          kind,
          ...(io.required !== undefined
            ? {
                required: bool(
                  io,
                  "required",
                  `recipe ${recipeId}.inputs.${ik}`,
                  false,
                ),
              }
            : {}),
          ...(io.enum !== undefined
            ? { enum: io.enum as (string | number | boolean)[] }
            : {}),
          ...(io.default !== undefined
            ? { default: io.default as string | number | boolean }
            : {}),
        };
      }
      const outputsRaw = obj(rec.outputs ?? {}, `recipe ${recipeId}.outputs`);
      const outputs: Record<string, CliOutputDef> = {};
      for (const [ok, ov] of Object.entries(outputsRaw)) {
        const oo = obj(ov, `recipe ${recipeId}.outputs.${ok}`);
        const kind = str(
          oo,
          "kind",
          `recipe ${recipeId}.outputs.${ok}`,
        ) as CliOutputDef["kind"];
        if (!["blob", "json", "text"].includes(kind))
          throw new ConfigError(
            `recipe ${recipeId}.outputs.${ok}.kind: unknown output kind "${kind}"`,
          );
        outputs[ok] = {
          kind,
          path: str(oo, "path", `recipe ${recipeId}.outputs.${ok}`),
        };
      }
      const command = strArr(rec, "command", `recipe ${recipeId}`);
      validatePlaceholders(
        command,
        new Set(Object.keys(files)),
        new Set(Object.keys(inputs)),
        `recipe ${recipeId}.command`,
      );
      enabled[id] = {
        ...parseMeta(rec, eo, `recipe ${recipeId}`, at),
        id,
        recipeId,
        adapter: "cli",
        binary,
        binaryPath,
        ...placement,
        fileRefs,
        files,
        inputs,
        outputs,
        command,
        env: {
          ...strMap(rec, "env", `recipe ${recipeId}`),
          ...strMap(eo, "env", at),
        },
        isolation: parseIsolation(
          eo.isolation,
          baseIsolation,
          `${at}.isolation`,
        ),
        timeoutMs: int(
          eo,
          "timeoutMs",
          at,
          int(rec, "timeoutMs", `recipe ${recipeId}`, 120_000, 100),
          100,
        ),
      } satisfies EnabledCli;
    } else {
      throw new ConfigError(
        `recipe ${recipeId}.adapter: unknown adapter "${adapter}"`,
      );
    }
  }

  // Validate budgeted llama-router runtimes and attached model memMiB budgets
  for (const rt of Object.values(runtimes)) {
    if (rt.adapter !== "llama-router") continue;
    const budgetClaims = rt.deviceClaims.filter(
      (c): c is { device: string; sharing: "budget"; memMiB: number } =>
        c.sharing === "budget",
    );
    if (!budgetClaims.length) continue;
    const attached = Object.values(enabled).filter(
      (e): e is EnabledLlamaRouterModel =>
        e.adapter === "llama-router-model" && e.runtime === rt.id,
    );
    for (const m of attached) {
      if (m.memMiB === undefined)
        throw new ConfigError(
          `enable.${m.id}.memMiB: required for models attached to budgeted runtime "${rt.id}"`,
        );
    }
    const pinnedSum = attached
      .filter((m) => m.residency === "pinned")
      .reduce((n, m) => n + m.memMiB!, 0);
    for (const bc of budgetClaims) {
      const cap = devices[bc.device]!.capacityMiB!;
      if (bc.memMiB + pinnedSum > cap)
        throw new ConfigError(
          `runtimes.${rt.id}: base memMiB (${bc.memMiB}) + pinned models (${pinnedSum}) exceeds ${bc.device}.capacityMiB (${cap})`,
        );
      for (const m of attached) {
        if (m.residency === "swap" && bc.memMiB + pinnedSum + m.memMiB! > cap)
          throw new ConfigError(
            `enable.${m.id}.memMiB: runtime "${rt.id}" base (${bc.memMiB}) + pinned (${pinnedSum}) + ${m.id} (${m.memMiB}) exceeds ${bc.device}.capacityMiB (${cap})`,
          );
      }
    }
  }

  // Validate device home & fallback references
  for (const d of Object.values(devices)) {
    for (const field of ["home", "fallback"] as const) {
      const target = d[field];
      if (!target) continue;
      const rt = runtimes[target];
      const en = enabled[target];
      if (rt) {
        if (!rt.devices.includes(d.id))
          throw new ConfigError(
            `devices.${d.id}.${field}: runtime "${target}" is not placed on "${d.id}"`,
          );
      } else if (en && "devices" in en) {
        if (!en.devices.includes(d.id))
          throw new ConfigError(
            `devices.${d.id}.${field}: "${target}" is not placed on "${d.id}"`,
          );
      } else {
        throw new ConfigError(
          `devices.${d.id}.${field}: "${target}" is not a standalone enabled entry or runtime`,
        );
      }
    }
  }

  // Parse & validate endpoints
  const epRaw = obj(r.endpoints ?? {}, "endpoints");
  checkKeys(epRaw, new Set(["openai", "upstream", "roles"]), "endpoints");
  const oa = obj(epRaw.openai ?? {}, "endpoints.openai");
  checkKeys(
    oa,
    new Set(["chat", "embeddings", "stt", "tts", "images"]),
    "endpoints.openai",
  );
  const endpoints: EndpointsSpec = {
    openai: {
      chat: strMap(oa, "chat", "endpoints.openai"),
      embeddings: strMap(oa, "embeddings", "endpoints.openai"),
      stt: strMap(oa, "stt", "endpoints.openai"),
      tts: strMap(oa, "tts", "endpoints.openai"),
      images: strMap(oa, "images", "endpoints.openai"),
    },
    upstream: strMap(epRaw, "upstream", "endpoints"),
    roles: strMap(epRaw, "roles", "endpoints"),
  };

  for (const [modelId, target] of Object.entries(endpoints.openai.chat)) {
    const e = Object.hasOwn(enabled, target) ? enabled[target] : undefined;
    if (!canServeChat(e)) {
      throw new ConfigError(
        `endpoints.openai.chat.${modelId}: "${target}" is not an enabled chat-capable entry`,
      );
    }
  }
  for (const [modelId, target] of Object.entries(endpoints.openai.embeddings)) {
    const e = Object.hasOwn(enabled, target) ? enabled[target] : undefined;
    if (!canServeEmbeddings(e)) {
      throw new ConfigError(
        `endpoints.openai.embeddings.${modelId}: "${target}" is not an enabled embeddings-capable entry`,
      );
    }
  }
  for (const [modelId, target] of Object.entries(endpoints.openai.stt)) {
    const e = Object.hasOwn(enabled, target) ? enabled[target] : undefined;
    if (!canServeStt(e)) {
      throw new ConfigError(
        e
          ? `endpoints.openai.stt.${modelId}: "${target}" does not provide STT`
          : `endpoints.openai.stt.${modelId}: unknown target "${target}"; does not provide STT`,
      );
    }
  }
  for (const [modelId, target] of Object.entries(endpoints.openai.tts)) {
    const e = Object.hasOwn(enabled, target) ? enabled[target] : undefined;
    if (!canServeTts(e)) {
      throw new ConfigError(
        e
          ? `endpoints.openai.tts.${modelId}: "${target}" does not provide TTS`
          : `endpoints.openai.tts.${modelId}: unknown target "${target}"; does not provide TTS`,
      );
    }
  }
  for (const [modelId, target] of Object.entries(endpoints.openai.images)) {
    const e = Object.hasOwn(enabled, target) ? enabled[target] : undefined;
    if (!canServeImages(e)) {
      if (!e) {
        throw new ConfigError(
          `endpoints.openai.images.${modelId}: unknown target "${target}"; must be an enabled sd-recipe`,
        );
      }
      if (e.adapter === "http") {
        throw new ConfigError(
          `endpoints.openai.images.${modelId}: "${target}" is an http entry${e.protocols.includes("openai-images") ? ' (protocol "openai-images" is not supported on /v1/images/generations yet)' : ""}; /v1/images/generations requires an enabled sd-recipe`,
        );
      }
      throw new ConfigError(
        `endpoints.openai.images.${modelId}: "${target}" (adapter "${e.adapter}") must be an enabled sd-recipe`,
      );
    }
  }
  for (const [name, target] of Object.entries(endpoints.upstream)) {
    const res = resolveUpstreamTarget(runtimes, enabled, target);
    if (!res.ok) {
      if (res.reason === "llama-router") {
        throw new ConfigError(
          `endpoints.upstream.${name}: "${target}" is a llama-router runtime and cannot be targeted by raw upstream; publish a supported operation (endpoints.openai.chat, embeddings, stt, or tts) mapped to a hosted child entry instead`,
        );
      }
      if (res.reason === "router-child") {
        throw new ConfigError(
          `endpoints.upstream.${name}: "${target}" is a llama-router-model child and cannot be targeted by raw upstream; publish a supported operation (endpoints.openai.chat, embeddings, stt, or tts) mapped to "${target}" instead`,
        );
      }
      if (res.reason === "unknown") {
        throw new ConfigError(
          `endpoints.upstream.${name}: unknown target "${target}"; expected an sd runtime or an enabled http/llama entry`,
        );
      }
      throw new ConfigError(
        `endpoints.upstream.${name}: "${target}" (adapter "${res.adapter}") is not a proxyable sd runtime or HTTP/llama entry`,
      );
    }
  }
  for (const [role, target] of Object.entries(endpoints.roles)) {
    const e = Object.hasOwn(enabled, target) ? enabled[target] : undefined;
    if (!canServeChat(e)) {
      throw new ConfigError(
        `endpoints.roles.${role}: "${target}" is not an enabled chat-capable entry`,
      );
    }
  }

  return {
    schemaVersion: 2,
    configPath: cfgPath,
    rootDir,
    dataRoot,
    modelsDir,
    sdRoot,
    recipeDirs,
    slots,
    listen,
    binaries,
    resolvedBinaries,
    isolation: baseIsolation,
    devices,
    policy,
    runtimes,
    enabled,
    endpoints,
  };
}

function validatePlaceholders(
  args: string[],
  fileKeys: Set<string>,
  inputKeys: Set<string>,
  at: string,
) {
  const re =
    /\{(port|work|dataRoot|file:([^}]+)|fileDir:([^}]+)|input:([^}]+))\}/g;
  for (const arg of args) {
    let m: RegExpExecArray | null;
    while ((m = re.exec(arg)) !== null) {
      if (m[2] && !fileKeys.has(m[2]))
        throw new ConfigError(
          `${at}: unknown file placeholder "{file:${m[2]}}"`,
        );
      if (m[3] && !fileKeys.has(m[3]))
        throw new ConfigError(
          `${at}: unknown fileDir placeholder "{fileDir:${m[3]}}"`,
        );
      if (m[4] && !inputKeys.has(m[4]))
        throw new ConfigError(
          `${at}: unknown input placeholder "{input:${m[4]}}"`,
        );
    }
  }
}

export function loadConfig(
  cfgPath: string,
  options: LoadOptions = {},
): ResolvedConfig {
  const raw = JSON.parse(readFileSync(cfgPath, "utf8")) as unknown;
  return parseHostConfig(raw, cfgPath, options);
}

/**
 * Whether an enabled entry can answer `/v1/chat/completions`. The single predicate behind
 * `endpoints.openai.chat`, `endpoints.roles`, and client-facing model lists.
 */
export function canServeChat(
  e: EnabledEntry | undefined,
): e is EnabledLlama | EnabledLlamaRouterModel | EnabledHttp {
  if (!e) return false;
  if (e.adapter === "llama") return !e.embeddings;
  if (e.adapter === "llama-router-model") return e.capabilities.chat;
  if (e.adapter === "http") return e.protocols.includes("openai-chat");
  return false;
}

/**
 * Whether an enabled entry can answer `/v1/embeddings`: a llama entry started with `embeddings: true`,
 * a router model with `capabilities.embeddings`, or an http entry declaring the protocol.
 */
export function canServeEmbeddings(
  e: EnabledEntry | undefined,
): e is EnabledLlama | EnabledLlamaRouterModel | EnabledHttp {
  if (!e) return false;
  if (e.adapter === "llama") return e.embeddings;
  if (e.adapter === "llama-router-model")
    return e.capabilities.embeddings === true;
  if (e.adapter === "http") return e.protocols.includes("openai-embeddings");
  return false;
}

/** Whether an enabled entry can answer `/v1/images/generations` (currently `sd-recipe` targets only). */
export function canServeImages(
  e: EnabledEntry | undefined,
): e is EnabledSdRecipe {
  return e?.adapter === "sd-recipe";
}

/** Whether an enabled entry can answer `/v1/audio/transcriptions`. */
export function canServeStt(
  e: EnabledEntry | undefined,
): e is EnabledLlamaRouterModel | EnabledHttp {
  if (!e) return false;
  if (e.adapter === "llama-router-model") return !!e.capabilities.stt;
  if (e.adapter === "http") return e.protocols.includes("openai-stt");
  return false;
}

/** Whether an enabled entry can answer `/v1/audio/speech`. */
export function canServeTts(
  e: EnabledEntry | undefined,
): e is EnabledLlamaRouterModel | EnabledHttp {
  if (!e) return false;
  if (e.adapter === "llama-router-model") return !!e.capabilities.tts;
  if (e.adapter === "http") return e.protocols.includes("openai-tts");
  return false;
}

/** Shared support predicate for one published OpenAI operation. */
export function canServeOperation<Op extends OpenAiOperation>(
  operation: Op,
  e: EnabledEntry | undefined,
): e is OperationEntryMap[Op] {
  switch (operation) {
    case "chat":
      return canServeChat(e);
    case "embeddings":
      return canServeEmbeddings(e);
    case "images":
      return canServeImages(e);
    case "stt":
      return canServeStt(e);
    case "tts":
      return canServeTts(e);
  }
}

/** Direct lookup of one published binding by `(operation, publicId)` using own properties only. */
export function resolveOperationBinding<Op extends OpenAiOperation>(
  cfg: ResolvedConfig,
  operation: Op,
  publicId: string,
): OperationBinding<Op> | null {
  const table = cfg.endpoints.openai[operation];
  if (!Object.hasOwn(table, publicId)) return null;
  const target = table[publicId]!;
  const entry = Object.hasOwn(cfg.enabled, target) ? cfg.enabled[target] : undefined;
  if (!canServeOperation(operation, entry)) return null;
  return { operation, id: publicId, target, entry };
}

/** Ordered enumeration of published bindings for one OpenAI operation. */
export function listOperationBindings<Op extends OpenAiOperation>(
  cfg: ResolvedConfig,
  operation: Op,
): OperationBinding<Op>[] {
  const out: OperationBinding<Op>[] = [];
  for (const [id, target] of Object.entries(cfg.endpoints.openai[operation])) {
    const entry = Object.hasOwn(cfg.enabled, target) ? cfg.enabled[target] : undefined;
    if (canServeOperation(operation, entry)) {
      out.push({ operation, id, target, entry });
    }
  }
  return out;
}

/**
 * Shared entry-first, runtime-second availability lookup.
 * Returns the first matching diagnostic string and its stable machine reason code.
 */
export function entryAvailability(
  entry: EnabledEntry,
  unavailable: ReadonlyMap<string, string>,
): EntryAvailability {
  const entryWhy = unavailable.get(entry.id);
  if (entryWhy) {
    return {
      available: false,
      reason: entryWhy,
      reasonCode: "entry_unavailable" satisfies AvailabilityReasonCode,
    };
  }
  if ("runtime" in entry) {
    const runtimeWhy = unavailable.get(`runtime:${entry.runtime}`);
    if (runtimeWhy) {
      return {
        available: false,
        reason: runtimeWhy,
        reasonCode: "runtime_unavailable" satisfies AvailabilityReasonCode,
      };
    }
  }
  return { available: true };
}

export type UpstreamTargetResolution =
  | { ok: true; engineKey: string; unavailableKey: string }
  | {
      ok: false;
      reason: "unknown" | "llama-router" | "router-child" | "non-proxyable";
      adapter?: string;
    };

/**
 * Shared raw-upstream target resolver for config validation and `/upstream/<name>/*` dispatch.
 * If a runtime matches `target`, only `sd` runtimes are proxyable (never falling through to an
 * enabled entry). Otherwise only standalone `llama` and `http` entries are proxyable.
 */
export function resolveUpstreamTarget(
  runtimes: Record<string, RuntimeSpec>,
  enabled: Record<string, EnabledEntry>,
  target: string,
): UpstreamTargetResolution {
  const rt = Object.hasOwn(runtimes, target) ? runtimes[target] : undefined;
  if (rt) {
    if (rt.adapter === "sd") {
      return { ok: true, engineKey: `runtime:${rt.id}`, unavailableKey: `runtime:${rt.id}` };
    }
    return { ok: false, reason: "llama-router", adapter: rt.adapter };
  }
  const en = Object.hasOwn(enabled, target) ? enabled[target] : undefined;
  if (!en) return { ok: false, reason: "unknown" };
  if (en.adapter === "http" || en.adapter === "llama") {
    return { ok: true, engineKey: `${en.adapter}:${en.id}`, unavailableKey: en.id };
  }
  if (en.adapter === "llama-router-model") {
    return { ok: false, reason: "router-child", adapter: en.adapter };
  }
  return { ok: false, reason: "non-proxyable", adapter: en.adapter };
}

/** Advertised context window for a llama entry (subtracts sideReserve when shared across multiple slots). */
export function advertisedContext(e: EnabledLlama): number {
  if (e.slots.window === "split" && e.slots.count > 1) return e.slots.perSlot!;
  return e.slots.count > 1 ? e.context - e.slots.sideReserve : e.context;
}

/** llama-server command line args without per-start values (port, host, api-key). */
export function llamaArgs(e: EnabledLlama, slotDir: string): string[] {
  const args = ["-m", e.model];
  if (e.mmproj) args.push("--mmproj", e.mmproj);
  args.push("-c", String(e.context), "-np", String(e.slots.count));
  if (e.slots.count > 1) {
    args.push("-kvu", "--no-cache-idle-slots");
    if (e.slots.window === "split")
      args.push("--kv-unified-per-slot", String(e.slots.perSlot));
  }
  args.push("--ctx-checkpoints", String(e.ctxCheckpoints));
  if (e.slots.persist !== "none") args.push("--slot-save-path", slotDir);
  if (e.embeddings) args.push("--embeddings");
  const loras = loraScaledArg(e.loras);
  if (loras) args.push("--lora-scaled", loras);
  args.push("--no-webui", ...e.args);
  return args;
}

/** `--lora-scaled` value: every adapter loaded at scale 0 so a request without `lora` is the plain base model. */
export function loraScaledArg(loras: Record<string, LoraSpec>): string | null {
  const parts = Object.values(loras).map((l) => `${l.file.path}:0`);
  return parts.length ? parts.join(",") : null;
}

/** Adapter positions as llama-server numbers them: declaration order in the recipe. */
export function loraIndex(loras: Record<string, LoraSpec>, id: string): number {
  return Object.keys(loras).indexOf(id);
}

/** llama-server --models-preset ini file for a llama-router runtime. */
export function routerIni(cfg: ResolvedConfig, runtimeId: string): string {
  const rt = cfg.runtimes[runtimeId];
  if (!rt || rt.adapter !== "llama-router")
    throw new Error(`not a llama-router runtime: ${runtimeId}`);
  const cpuOnly = rt.devices.every((d) => cfg.devices[d]?.kind === "cpu");
  const lines = [
    "version = 1",
    "",
    "[*]",
    `n-gpu-layers = ${cpuOnly ? 0 : 99}`,
    "parallel = 1",
    "jinja = true",
  ];
  for (const m of routerModels(cfg, runtimeId)) {
    lines.push(
      "",
      `[${m.id}]`,
      `model = ${m.model}`,
      `ctx-size = ${m.ctxSize}`,
    );
    if (m.mmproj) lines.push(`mmproj = ${m.mmproj}`);
    if (m.capabilities.embeddings) lines.push("embeddings = true");
    const loras = loraScaledArg(m.loras);
    if (loras) lines.push(`lora-scaled = ${loras}`);
    lines.push(...iniLinesFromArgs(m.args, `enable.${m.id}.args`));
  }
  return lines.join("\n") + "\n";
}

export function routerModels(
  cfg: ResolvedConfig,
  runtimeId: string,
): EnabledLlamaRouterModel[] {
  return Object.values(cfg.enabled).filter(
    (e): e is EnabledLlamaRouterModel =>
      e.adapter === "llama-router-model" && e.runtime === runtimeId,
  );
}

/** Whether `runtimeId` holds at least one budgeted device claim (scheduler manages per-model VRAM). */
export function isBudgetedRuntime(
  cfg: ResolvedConfig,
  runtimeId: string,
): boolean {
  return !!cfg.runtimes[runtimeId]?.deviceClaims.some(
    (c) => c.sharing === "budget",
  );
}

export function routerLanes(cfg: ResolvedConfig, runtimeId: string): string[] {
  const models = routerModels(cfg, runtimeId);
  if (isBudgetedRuntime(cfg, runtimeId)) return models.map((m) => m.id);
  const hasSwap = models.some((m) => m.residency === "swap");
  return [
    ...(hasSwap ? [SWAP_LANE] : []),
    ...models.filter((m) => m.residency === "pinned").map((m) => m.id),
  ];
}

export function routerLane(
  m: EnabledLlamaRouterModel,
  cfg?: ResolvedConfig,
): string {
  if (cfg && isBudgetedRuntime(cfg, m.runtime)) return m.id;
  return m.residency === "pinned" ? m.id : SWAP_LANE;
}

export function sdArgs(rt: SdRuntimeSpec): string[] {
  const args = [
    "--model-dir",
    rt.modelDir,
    "--backend",
    rt.backend,
    "--auto-fit",
    "off",
  ];
  if (rt.upscalersDir) args.push("--hires-upscalers-dir", rt.upscalersDir);
  return [...args, ...rt.args];
}

export function expandCommand(
  template: string[],
  ctx: {
    port?: number;
    work?: string;
    dataRoot: string;
    files: Record<string, ResolvedFile>;
    inputs?: Record<string, string>;
  },
): string[] {
  return template.map((arg) =>
    arg.replace(
      /\{(port|work|dataRoot|file:([^}]+)|fileDir:([^}]+)|input:([^}]+))\}/g,
      (_, full: string, fKey?: string, fdKey?: string, inKey?: string) => {
        if (full === "port") {
          if (ctx.port === undefined) throw new Error("missing {port} value");
          return String(ctx.port);
        }
        if (full === "work") {
          if (ctx.work === undefined) throw new Error("missing {work} value");
          return ctx.work;
        }
        if (full === "dataRoot") return ctx.dataRoot;
        if (fKey) return ctx.files[fKey]!.path;
        if (fdKey) return dirname(ctx.files[fdKey]!.path);
        if (inKey) {
          const v = ctx.inputs?.[inKey];
          if (v === undefined)
            throw new Error(`missing input value for "{input:${inKey}}"`);
          return v;
        }
        return full;
      },
    ),
  );
}

/** (path, size, mtime) identity for slot fingerprints. */
export function fileIdentity(p: string): string {
  try {
    const s = statSync(p);
    return `${p}:${s.size}:${Math.floor(s.mtimeMs)}`;
  } catch {
    return `${p}:missing`;
  }
}

/**
 * Everything that decides how the engine behind `key` is launched: binary, effective args or
 * preset, env, devices, and isolation. Two configs with the same fingerprint can share a running
 * engine across an online reload; a different one means the engine must restart. Null when `key`
 * does not resolve in `cfg` (the entry or runtime was removed).
 */
export function launchFingerprint(
  cfg: ResolvedConfig,
  key: string,
): string | null {
  const colon = key.indexOf(":");
  if (colon <= 0) return null;
  const kind = key.slice(0, colon);
  const id = key.slice(colon + 1);
  const digest = (parts: unknown) =>
    createHash("sha256")
      .update(JSON.stringify(parts))
      .digest("hex")
      .slice(0, 16);
  const claimModes = (claims: DeviceClaim[]) =>
    claims.map((c) => [c.device, c.sharing]);
  if (kind === "runtime") {
    const rt = cfg.runtimes[id];
    if (!rt) return null;
    if (rt.adapter === "sd")
      return digest([
        rt.binaryPath,
        sdArgs(rt),
        rt.env,
        claimModes(rt.deviceClaims),
        rt.isolation,
      ]);
    return digest([
      rt.binaryPath,
      routerIni(cfg, rt.id),
      rt.env,
      claimModes(rt.deviceClaims),
      rt.isolation,
      routerModels(cfg, rt.id).map((m) => [m.id, m.residency]),
    ]);
  }
  const e = cfg.enabled[id];
  if (!e || e.adapter !== kind) return null;
  switch (e.adapter) {
    case "llama":
      return digest([
        e.binaryPath,
        llamaArgs(e, cfg.slots.dir),
        e.env,
        claimModes(e.deviceClaims),
        e.isolation,
      ]);
    case "http":
      return digest([
        e.binaryPath,
        e.command,
        Object.values(e.files).map((f) => f.path),
        e.env,
        claimModes(e.deviceClaims),
        e.isolation,
        e.health,
      ]);
    case "cli":
      return digest([
        e.binaryPath,
        e.command,
        Object.values(e.files).map((f) => f.path),
        e.env,
        claimModes(e.deviceClaims),
        e.isolation,
      ]);
    default:
      return null;
  }
}

/**
 * Host paths the engine behind `key` reads at run time: model files, companions, adapters, and the
 * sd model/upscaler directories. Container isolation mounts whatever lies outside `modelsDir`.
 */
export function launchFiles(cfg: ResolvedConfig, key: string): string[] {
  const colon = key.indexOf(":");
  if (colon <= 0) return [];
  const kind = key.slice(0, colon);
  const id = key.slice(colon + 1);
  const entryFiles = (e: {
    files: Record<string, ResolvedFile>;
    loras?: Record<string, LoraSpec>;
  }) => [
    ...Object.values(e.files).map((f) => f.path),
    ...Object.values(e.loras ?? {}).map((l) => l.file.path),
  ];
  if (kind === "runtime") {
    const rt = cfg.runtimes[id];
    if (!rt) return [];
    if (rt.adapter === "sd")
      return [rt.modelDir, ...(rt.upscalersDir ? [rt.upscalersDir] : [])];
    return routerModels(cfg, rt.id).flatMap(entryFiles);
  }
  const e = cfg.enabled[id];
  if (!e || e.adapter !== kind) return [];
  return entryFiles(e);
}

/** Differences between `current` and `next` that an online reload cannot apply; empty when reload is possible. */
export function reloadBlockers(
  current: ResolvedConfig,
  next: ResolvedConfig,
): string[] {
  const out: string[] = [];
  const same = (a: unknown, b: unknown) =>
    JSON.stringify(a) === JSON.stringify(b);
  for (const k of [
    "dataRoot",
    "modelsDir",
    "sdRoot",
    "listen",
    "slots",
  ] as const) {
    if (!same(current[k], next[k])) out.push(k);
  }
  const ids = [
    ...new Set([...Object.keys(current.devices), ...Object.keys(next.devices)]),
  ];
  for (const id of ids) {
    const a = current.devices[id];
    const b = next.devices[id];
    if (!a || !b) out.push(`devices.${id}`);
    else if (
      a.kind !== b.kind ||
      a.uuid !== b.uuid ||
      a.cpus !== b.cpus ||
      a.sharing !== b.sharing
    )
      out.push(`devices.${id}`);
  }
  return out;
}

/** Fingerprint for slot files: model files, binary identity, and effective llama-server args. */
export function slotFingerprint(e: EnabledLlama, args: string[]): string {
  const h = createHash("sha256");
  for (const f of [e.model, e.mmproj, e.binaryPath])
    if (f) h.update(fileIdentity(f) + "\n");
  h.update(args.join("\u0000"));
  return h.digest("hex").slice(0, 16);
}

/**
 * Non-fatal configuration diagnostics for `modelctl check`: entries nothing can reach, roles that
 * share a target with a chat alias, and devices without a home. None of these break startup.
 */
export function configDiagnostics(cfg: ResolvedConfig): string[] {
  const out: string[] = [];
  const ep = cfg.endpoints;
  const reachable = new Set<string>([
    ...Object.values(ep.openai.chat),
    ...Object.values(ep.openai.embeddings),
    ...Object.values(ep.openai.stt),
    ...Object.values(ep.openai.tts),
    ...Object.values(ep.openai.images),
    ...Object.values(ep.upstream),
    ...Object.values(ep.roles),
  ]);
  for (const e of Object.values(cfg.enabled)) {
    if (reachable.has(e.id)) continue;
    if (e.adapter === "sd-recipe") continue; // reachable through its sd runtime's upstream binding
    if (e.adapter === "cli") continue; // reachable through /v1/cli
    const hint = canServeChat(e)
      ? "is chat-capable but has no endpoints.openai.chat binding and no role"
      : "has no endpoints binding (nothing can reach it)";
    out.push(
      `enabled "${e.id}" ${hint} (run: npm run setup -- recipes publish ${e.id} --chat <public-id>)`,
    );
  }
  const chatTargets = new Map<string, string[]>();
  for (const [alias, target] of Object.entries(ep.openai.chat))
    chatTargets.set(target, [...(chatTargets.get(target) ?? []), alias]);
  for (const [role, target] of Object.entries(ep.roles)) {
    if (!chatTargets.has(target))
      out.push(
        `role "${role}" -> "${target}" has no endpoints.openai.chat binding; clients that resolve roles to model IDs cannot call it`,
      );
  }
  for (const [target, aliases] of chatTargets) {
    if (aliases.length > 1)
      out.push(
        `chat aliases ${aliases.map((a) => `"${a}"`).join(", ")} all resolve to "${target}"`,
      );
  }
  return out;
}

/** Detect overlapping CPU core ranges between CPU devices and GPU profiles using CPU experts. */
export function cpuOverlaps(cfg: ResolvedConfig): string[] {
  const warnings: string[] = [];
  const cpuDevs = Object.values(cfg.devices).filter((d) => d.kind === "cpu");
  for (const d of cpuDevs) {
    if (!d.cpus)
      warnings.push(
        `CPU device "${d.id}" has no cpus list; its engine may use every core`,
      );
  }
  for (let i = 0; i < cpuDevs.length; i++) {
    for (let j = i + 1; j < cpuDevs.length; j++) {
      const a = cpuDevs[i]!;
      const b = cpuDevs[j]!;
      if (!a.cpus || !b.cpus) continue;
      const sa = cpuList(a.cpus);
      const shared = [...cpuList(b.cpus)].filter((c) => sa.has(c));
      if (shared.length)
        warnings.push(
          `CPU devices "${a.id}" (${a.cpus}) and "${b.id}" (${b.cpus}) share cores ${shared.join(",")}`,
        );
    }
  }
  for (const d of cpuDevs) {
    if (!d.cpus) continue;
    const mine = cpuList(d.cpus);
    for (const e of Object.values(cfg.enabled)) {
      if (e.adapter !== "llama") continue;
      if (e.devices.includes(d.id)) continue; // explicitly claims this CPU device (serialized by scheduler)
      const idx = e.args.findIndex((a) => a === "--cpu-range" || a === "-Cr");
      const ranges = [
        e.isolation.allowedCpus,
        idx >= 0 ? e.args[idx + 1] : undefined,
      ].filter((x): x is string => !!x);
      for (const range of ranges) {
        const shared = [...cpuList(range)].filter((c) => mine.has(c));
        if (shared.length)
          warnings.push(
            `CPU device "${d.id}" (cpus ${d.cpus}) shares cores ${shared.join(",")} with "${e.id}" (${range})`,
          );
      }
    }
  }
  return warnings;
}

function isExecutableFile(p: string): boolean {
  try {
    accessSync(p, constants.X_OK);
    return statSync(p).isFile();
  } catch {
    return false;
  }
}

function isReadableFile(p: string): boolean {
  try {
    accessSync(p, constants.R_OK);
    return statSync(p).isFile() && statSync(p).size > 0;
  } catch {
    return false;
  }
}

/**
 * Offline machine availability check: missing binaries or files mark individual runtimes/enabled
 * entries unavailable with an actionable reason instead of crashing startup.
 */
export function checkAvailability(
  cfg: ResolvedConfig,
  probes: {
    executable?: (p: string) => boolean;
    file?: (p: string) => boolean;
  } = {},
): Map<string, string> {
  const execOk = probes.executable ?? isExecutableFile;
  const fileOk = probes.file ?? isReadableFile;
  const out = new Map<string, string>();
  const add = (id: string, msg: string) =>
    out.set(id, out.has(id) ? `${out.get(id)}; ${msg}` : msg);

  for (const rt of Object.values(cfg.runtimes)) {
    if (!execOk(rt.binaryPath))
      add(
        `runtime:${rt.id}`,
        `binary "${rt.binary}" not executable at ${rt.binaryPath}`,
      );
  }
  for (const e of Object.values(cfg.enabled)) {
    if ("binaryPath" in e && !execOk(e.binaryPath)) {
      add(e.id, `binary "${e.binary}" not executable at ${e.binaryPath}`);
    }
    if ("runtime" in e && out.has(`runtime:${e.runtime}`)) {
      add(e.id, out.get(`runtime:${e.runtime}`)!);
    }
    for (const [k, f] of Object.entries(e.files)) {
      if (!fileOk(f.path)) add(e.id, `missing/unreadable ${k}: ${f.path}`);
    }
    if (e.adapter === "sd-recipe") {
      const rt = cfg.runtimes[e.runtime] as SdRuntimeSpec;
      for (const [slot, rel] of Object.entries(e.models)) {
        const link = join(rt.modelDir, rel);
        if (!fileOk(link)) add(e.id, `missing sd link ${slot}: ${link}`);
      }
      // sd adapters are optional per request: a missing one disables only that adapter.
      for (const [loraId, l] of Object.entries(e.loras)) {
        if (!fileOk(l.file.path))
          add(
            loraKey(e.id, loraId),
            `missing/unreadable adapter file: ${l.file.path}`,
          );
        const link = join(rt.modelDir, l.modelId!);
        if (!fileOk(link))
          add(loraKey(e.id, loraId), `missing sd link: ${link}`);
      }
    } else if (e.adapter === "llama" || e.adapter === "llama-router-model") {
      // llama loads every declared adapter at startup, so a missing one blocks the whole entry.
      for (const [loraId, l] of Object.entries(e.loras)) {
        if (!fileOk(l.file.path))
          add(e.id, `missing/unreadable adapter ${loraId}: ${l.file.path}`);
      }
    }
  }
  return out;
}

/** `unavailable` map key for one sd adapter of one entry. */
export function loraKey(entryId: string, loraId: string): string {
  return `lora:${entryId}:${loraId}`;
}

/** Adapter list for discovery surfaces (`/api`, `/api/registry`, `/v1/models`). */
export function loraView(
  entry: EnabledLlama | EnabledLlamaRouterModel | EnabledSdRecipe,
  unavailable: ReadonlyMap<string, string>,
): {
  id: string;
  strength: number;
  range: [number, number];
  description?: string;
  available: boolean;
  reason?: string;
}[] {
  const [lo, hi] = LORA_RANGES[entry.adapter === "sd-recipe" ? "sd" : "llama"];
  return Object.entries(entry.loras).map(([id, l]) => {
    const why = unavailable.get(loraKey(entry.id, id));
    return {
      id,
      strength: l.strength,
      range: [lo, hi],
      ...(l.description ? { description: l.description } : {}),
      available: !why,
      ...(why ? { reason: why } : {}),
    };
  });
}

export class LoraRequestError extends Error {
  readonly status = 400;
}

/**
 * Validate a request's `lora` field against an entry's declared adapters. Accepts
 * `[{ id, strength? }]` (chat clients may say `scale`); `[]`/undefined means the base model.
 * Returns adapters in request order with defaults applied, or null when none were requested.
 */
export function validateLoraSelection(
  entry: EnabledLlama | EnabledLlamaRouterModel | EnabledSdRecipe,
  raw: unknown,
  unavailable: Map<string, string>,
): LoraSelection[] | null {
  if (raw === undefined || raw === null) return null;
  if (!Array.isArray(raw))
    throw new LoraRequestError('"lora" must be an array of { id, strength? }');
  if (!raw.length) return null;
  const declared = Object.keys(entry.loras);
  if (!declared.length) {
    const reqIds = raw
      .map((item) =>
        typeof item === "object" && item !== null && typeof (item as Json).id === "string"
          ? ((item as Json).id as string)
          : null,
      )
      .filter((x): x is string => !!x);
    throw new LoraRequestError(
      reqIds.length
        ? `unknown adapter ${reqIds.map((x) => `"${x}"`).join(", ")}: "${entry.id}" declares no adapters`
        : `"${entry.id}" declares no adapters`,
    );
  }
  if (raw.length > MAX_LORAS_PER_REQUEST)
    throw new LoraRequestError(
      `at most ${MAX_LORAS_PER_REQUEST} adapters per request`,
    );
  const engine = entry.adapter === "sd-recipe" ? "sd" : "llama";
  const [lo, hi] = LORA_RANGES[engine];
  const seen = new Set<string>();
  const out: LoraSelection[] = [];
  for (const item of raw) {
    const o =
      typeof item === "object" && item !== null && !Array.isArray(item)
        ? (item as Json)
        : null;
    if (!o || typeof o.id !== "string")
      throw new LoraRequestError('each "lora" item needs a string "id"');
    const spec = Object.hasOwn(entry.loras, o.id) ? entry.loras[o.id] : undefined;
    if (!spec)
      throw new LoraRequestError(
        `unknown adapter "${o.id}" for "${entry.id}"; declared: ${declared.join(", ")}`,
      );
    if (seen.has(o.id))
      throw new LoraRequestError(`adapter "${o.id}" listed twice`);
    seen.add(o.id);
    const why = unavailable.get(loraKey(entry.id, o.id));
    if (why)
      throw new LoraRequestError(`adapter "${o.id}" is unavailable: ${why}`);
    const rawStrength = o.strength ?? o.scale;
    const strength =
      rawStrength === undefined || rawStrength === null
        ? spec.strength
        : rawStrength;
    if (
      typeof strength !== "number" ||
      !Number.isFinite(strength) ||
      strength < lo ||
      strength > hi
    ) {
      throw new LoraRequestError(
        `adapter "${o.id}": strength must be a number in [${lo}, ${hi}]`,
      );
    }
    out.push({ id: o.id, strength });
  }
  return out;
}
