import { readFileSync } from "node:fs";
import { createServer, type Server } from "node:net";
import { resolve } from "node:path";
import { monitorEventLoopDelay } from "node:perf_hooks";
import { Audio } from "./audio.ts";
import { Blobs } from "./blobs.ts";
import { cpuOverlaps, loadConfig } from "./config/loader.ts";
import { configPath } from "./config/paths.ts";
import type { EnabledLlama } from "./config/types.ts";
import { memTotalMiB } from "./engines/adapter.ts";
import { stopIsolated } from "./engines/isolation.ts";
import { LocalEngineManager } from "./engines/manager.ts";
import { NvidiaSmi } from "./engines/nvidia.ts";
import { Gateway } from "./gateway.ts";
import { createHttpServer, isLoopback } from "./http.ts";
import { Images } from "./images.ts";
import { createLog } from "./log.ts";
import { SINGLETON_SOCKET } from "./models/index.ts";
import { computeUnavailable, Reloader } from "./reload.ts";
import { Scheduler } from "./scheduler/index.ts";
import { Store } from "./store.ts";
import { Tasks } from "./tasks.ts";

/**
 * model-service daemon entry point:
 *   node src/main.ts [--config <path>]
 */

function takeSingleton(socketPath = SINGLETON_SOCKET): Promise<Server> {
  return new Promise((resolve, reject) => {
    const s = createServer();
    s.once("error", (e: NodeJS.ErrnoException) =>
      reject(e.code === "EADDRINUSE" ? new Error(`another model-service is already running (socket ${socketPath} is taken)`) : e),
    );
    s.listen({ path: socketPath }, () => resolve(s));
  });
}

async function main() {
  const argi = process.argv.indexOf("--config");
  const cfgPath = argi >= 0 && process.argv[argi + 1] ? resolve(process.argv[argi + 1]!) : configPath();
  const lock = await takeSingleton();
  const probe = new NvidiaSmi();
  const load = async () => {
    const c = loadConfig(cfgPath);
    const gpus = Object.fromEntries(Object.entries(c.devices).filter(([, d]) => d.kind === "gpu"));
    if (Object.keys(gpus).length) await probe.resolveDevices(gpus);
    for (const d of Object.values(c.devices)) {
      if (d.kind === "cpu" && d.capacityMiB !== undefined) {
        const totalMiB = memTotalMiB();
        if (d.capacityMiB > totalMiB) {
          throw new Error(`${d.id}: capacityMiB (${d.capacityMiB}) exceeds host total memory (${totalMiB} MiB)`);
        }
      }
    }
    return c;
  };
  const cfg = await load();

  const log = createLog(cfg.dataRoot);
  log("service.start", { pid: process.pid, config: cfgPath, dataRoot: cfg.dataRoot, modelsDir: cfg.modelsDir });

  // Log resolved device placements explicitly (especially for first-configured).
  for (const e of Object.values(cfg.enabled)) {
    if ("devices" in e) {
      log("config.placement", { id: e.id, adapter: e.adapter, devices: e.devices, policy: e.devicePolicy, declared: e.declaredDevices });
    }
  }

  const store = new Store(cfg.dataRoot);
  // Reap any engine processes / systemd scopes / containers left behind by a prior crash.
  for (const rec of store.engines()) {
    log("engine.reap", { key: rec.key, devices: rec.devices, pid: rec.pid, scopeUnit: rec.scopeUnit, container: rec.container?.name });
    await stopIsolated(rec).catch((e) => log("engine.reap_failed", { key: rec.key, pid: rec.pid, error: String(e) }));
    store.dropEngine(rec.key);
  }

  // Offline availability + model link / provenance check per enabled recipe.
  const unavailable = computeUnavailable(cfg);
  for (const [id, reason] of unavailable) log("config.unavailable", { id, reason });
  for (const warning of cpuOverlaps(cfg)) log("config.cpu_overlap", { warning });

  // Event-loop lag watchdog.
  const lag = monitorEventLoopDelay({ resolution: 10 });
  lag.enable();
  let eventLoop = { p99Ms: 0, maxMs: 0 };
  setInterval(() => {
    eventLoop = { p99Ms: Math.round(lag.percentile(99) / 1e6), maxMs: Math.round(lag.max / 1e6) };
    if (eventLoop.maxMs > 250) log("eventloop.lag", eventLoop);
    lag.reset();
  }, 10_000).unref();

  const blobs = new Blobs(cfg.dataRoot);
  const engines = new LocalEngineManager(cfg, store, blobs, probe, log);
  const scheduler = new Scheduler(cfg, engines, log, unavailable);
  const gateway = new Gateway(cfg, scheduler, log, unavailable);
  const audio = new Audio(cfg, scheduler, log, unavailable);
  const tasks = new Tasks(cfg, store, blobs, engines, scheduler, log, unavailable);
  const images = new Images(cfg, tasks, blobs, unavailable, log);

  const tokenFile = process.env.MODEL_SERVICE_TOKEN_FILE ?? process.env.BACKEND_TOKEN_FILE;
  const token = tokenFile ? readFileSync(tokenFile, "utf8").trim() || undefined : undefined;
  if (tokenFile && !token) throw new Error(`token file ${tokenFile} is empty`);
  if (!token && !isLoopback(cfg.listen.host) && cfg.listen.host !== "localhost") {
    log("service.no_token", { host: cfg.listen.host, hint: "set MODEL_SERVICE_TOKEN_FILE when listening beyond loopback" });
  }

  let stopping: Promise<void> | null = null;
  const shutdown = () => {
    stopping ??= (async () => {
      log("service.shutdown");
      http.close();
      await tasks.shutdown();
      store.close();
      lock.close();
      log("service.stopped");
      await log.flush?.();
      process.exit(0);
    })();
  };

  const deps = {
    cfg,
    scheduler,
    gateway,
    audio,
    images,
    tasks,
    blobs,
    unavailable,
    token,
    log,
    shutdown,
    status: () => ({
      pid: process.pid,
      eventLoop,
      ...scheduler.status(),
      slotOwners: gateway.slotOwners(),
      activeTasks: tasks.activeCount(),
      unavailable: Object.fromEntries(unavailable),
    }),
    reload: (trigger: string) => reloader.reload(trigger),
  };
  const http = createHttpServer(deps);
  const reloader = new Reloader({
    current: cfg,
    load,
    scheduler,
    components: [engines, gateway, audio, tasks, images, { applyConfig: (next) => (deps.cfg = next) }],
    unavailable,
    log,
  });

  process.on("SIGTERM", shutdown);
  process.on("SIGINT", shutdown);
  process.on("SIGHUP", () => void reloader.reload("SIGHUP").catch(() => {}));
  http.listen(cfg.listen.port, cfg.listen.host, () => log("service.listening", { host: cfg.listen.host, port: cfg.listen.port }));

  // Warm page cache for home llama models so swaps reload weights from RAM.
  for (const d of Object.values(cfg.devices)) {
    if (!d.home) continue;
    const e = cfg.enabled[d.home];
    if (e?.adapter === "llama" && !unavailable.has(e.id)) {
      const files = [(e as EnabledLlama).model, ...(e.mmproj ? [e.mmproj] : [])];
      engines.warmPageCache(files);
    }
  }

  // Resume unfinished tasks before starting home engines so an empty GPU jumps straight to pending work.
  await tasks.resumeAll();
  scheduler.start();

  const gc = () => {
    try {
      tasks.gc();
    } catch (e) {
      log("gc.failed", { error: String(e) });
    }
  };
  gc();
  setInterval(gc, 3600_000).unref();
}

main().catch((e: unknown) => {
  process.stderr.write(`model-service: ${(e as Error).stack ?? String(e)}\n`);
  process.exit(1);
});
