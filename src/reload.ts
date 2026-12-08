import { checkAvailability, cpuOverlaps, loraKey, reloadBlockers } from "./config/loader.ts";
import type { ResolvedConfig } from "./config/types.ts";
import type { Log } from "./log.ts";
import { checkModels, loraPlan, modelPlan } from "./models/index.ts";
import { RejectedError } from "./scheduler/exclusivity.ts";

/**
 * Online configuration reload (POST /admin/reload, SIGHUP): re-read the host config and recipes,
 * re-check model availability, and swap the new config into every component. Only engines whose
 * launch fingerprint changed restart; a changed alias, role, publish, description, new entry on a
 * free device, or newly installed files applies without evicting anything.
 */

export interface Reloadable {
  applyConfig(next: ResolvedConfig): void;
}

export interface ReloadResult {
  ok: true;
  configPath: string;
  restarted: string[];
  unavailable: Record<string, string>;
  warnings: string[];
}

/** Offline availability plus model link / provenance checks for every enabled entry (boot and reload). */
export function computeUnavailable(cfg: ResolvedConfig): Map<string, string> {
  const unavailable = checkAvailability(cfg);
  const mark = (key: string, msg: string) => unavailable.set(key, unavailable.has(key) ? `${unavailable.get(key)}; ${msg}` : msg);
  for (const id of Object.keys(cfg.enabled)) {
    const entry = cfg.enabled[id]!;
    // sd adapters are optional per request, so each one gets its own availability key instead of blocking the recipe.
    const optionalLoras = entry.adapter === "sd-recipe";
    try {
      const check = checkModels(modelPlan(cfg, [id], { loras: !optionalLoras }), cfg.modelsDir, cfg.sdRoot);
      if (!check.ok) mark(id, `${check.errors.join("; ")}; run npm run models -- check ${id}`);
    } catch (e) {
      unavailable.set(id, (e as Error).message);
    }
    if (!optionalLoras) continue;
    for (const loraId of Object.keys(entry.loras)) {
      try {
        const check = checkModels(loraPlan(cfg, id, loraId), cfg.modelsDir, cfg.sdRoot);
        if (!check.ok) mark(loraKey(id, loraId), `${check.errors.join("; ")}; run npm run models -- check ${id}`);
      } catch (e) {
        mark(loraKey(id, loraId), (e as Error).message);
      }
    }
  }
  return unavailable;
}

export class Reloader {
  private current: ResolvedConfig;
  private readonly load: () => Promise<ResolvedConfig>;
  private readonly scheduler: { applyConfig(next: ResolvedConfig, beforePump?: () => void): Promise<{ restarted: string[] }> };
  private readonly components: Reloadable[];
  private readonly unavailable: Map<string, string>;
  private readonly log: Log;
  private inFlight: Promise<ReloadResult> | null = null;

  constructor(opts: {
    current: ResolvedConfig;
    /** Parses the config file (and resolves GPU selectors) without touching running state; may throw. */
    load: () => Promise<ResolvedConfig>;
    scheduler: { applyConfig(next: ResolvedConfig, beforePump?: () => void): Promise<{ restarted: string[] }> };
    /** Applied after stopping stale engines and before the scheduler pumps against `next`. */
    components: Reloadable[];
    unavailable: Map<string, string>;
    log: Log;
  }) {
    this.current = opts.current;
    this.load = opts.load;
    this.scheduler = opts.scheduler;
    this.components = opts.components;
    this.unavailable = opts.unavailable;
    this.log = opts.log;
  }

  get config(): ResolvedConfig {
    return this.current;
  }

  /** Concurrent callers share one reload; the config file is read once per reload. */
  reload(trigger: string): Promise<ReloadResult> {
    this.inFlight ??= this.run(trigger).finally(() => (this.inFlight = null));
    return this.inFlight;
  }

  private async run(trigger: string): Promise<ReloadResult> {
    const t0 = Date.now();
    this.log("config.reload", { trigger, config: this.current.configPath });
    let next: ResolvedConfig;
    try {
      next = await this.load();
    } catch (e) {
      this.log("config.reload_rejected", { trigger, error: (e as Error).message });
      throw new RejectedError(400, `configuration not reloaded, the running one stays active: ${(e as Error).message}`);
    }
    const blockers = reloadBlockers(this.current, next);
    if (blockers.length) {
      this.log("config.reload_rejected", { trigger, blockers });
      throw new RejectedError(409, `restart model-service to change ${blockers.join(", ")}; the running configuration stays active`, {
        extra: { blockers },
      });
    }

    const unavailable = computeUnavailable(next);
    const warnings = cpuOverlaps(next);
    let swapped = false;
    const swap = () => {
      if (swapped) return;
      swapped = true;
      for (const c of this.components) c.applyConfig(next);
      this.unavailable.clear();
      for (const [k, v] of unavailable) this.unavailable.set(k, v);
    };
    const { restarted } = await this.scheduler.applyConfig(next, swap);
    swap();
    this.current = next;

    for (const [id, reason] of unavailable) this.log("config.unavailable", { id, reason });
    for (const warning of warnings) this.log("config.cpu_overlap", { warning });
    this.log("config.reloaded", { trigger, restarted, unavailable: unavailable.size, ms: Date.now() - t0 });
    return { ok: true, configPath: next.configPath, restarted, unavailable: Object.fromEntries(unavailable), warnings };
  }
}
