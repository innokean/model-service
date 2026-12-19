import { randomUUID } from "node:crypto";
import type { PinsPolicy } from "../config/types.ts";
import { RejectedError } from "./exclusivity.ts";

/**
 * Dynamic client-owned residency pins (POST /api/pins, DELETE /api/pins/:id, GET /api/pins/:id/hold).
 *
 * A pin keeps an enabled model (either a llama-router sub-model or a standalone engine) loaded and
 * non-evictable until the client explicitly unpins it, disconnects its optional SSE hold stream,
 * releases exclusivity, or stops renewing past its TTL. Multiple clients pinning the same entry
 * share one reference-counted reservation so memory is never double-counted.
 */

export type PinReleaseMode = "immediate" | "idle";

export interface PinRecord {
  readonly id: string;
  readonly client: string;
  readonly entryId: string;
  readonly key: string;
  /** Present when pinning a llama-router-model sub-model. */
  readonly modelId?: string;
  readonly devices: string[];
  readonly memMiB: number;
  onRelease: PinReleaseMode;
  ttlMs: number;
  readonly createdAt: number;
  expiresAt: number;
  holdStreams: number;
}

export interface PinView {
  id: string;
  client: string;
  entryId: string;
  key: string;
  modelId?: string;
  devices: string[];
  memMiB: number;
  onRelease: PinReleaseMode;
  ttlMs: number;
  createdAt: number;
  expiresAt: number;
  expiresInMs: number | null;
  holding: boolean;
}

export interface PinSpec {
  client: string;
  entryId: string;
  key: string;
  modelId?: string;
  devices: string[];
  memMiB: number;
  ttlMs?: number;
  onRelease?: PinReleaseMode;
}

export type PinReleaseHandler = (
  pin: PinRecord,
  mode: PinReleaseMode,
  reason: string,
) => void;

export class PinManager {
  private policy: PinsPolicy;
  private readonly now: () => number;
  private readonly onReleased: PinReleaseHandler;
  private readonly pins = new Map<string, PinRecord>();
  private readonly timers = new Map<string, NodeJS.Timeout>();
  private readonly holdClosers = new Map<string, Set<() => void>>();

  constructor(
    policy: PinsPolicy,
    onReleased: PinReleaseHandler,
    now: () => number = Date.now,
  ) {
    this.policy = policy;
    this.onReleased = onReleased;
    this.now = now;
  }

  setPolicy(policy: PinsPolicy) {
    this.policy = policy;
  }

  validateTtl(ttlMs: number | undefined): number {
    if (ttlMs === undefined) return this.policy.defaultTtlMs;
    if (
      typeof ttlMs !== "number" ||
      !Number.isInteger(ttlMs) ||
      ttlMs < 1000 ||
      ttlMs > this.policy.maxTtlMs
    ) {
      throw new RejectedError(
        400,
        `ttlMs must be an integer between 1000 and ${this.policy.maxTtlMs}`,
      );
    }
    return ttlMs;
  }

  validateReleaseMode(mode: unknown): PinReleaseMode {
    if (mode === undefined) return "immediate";
    if (mode !== "immediate" && mode !== "idle") {
      throw new RejectedError(
        400,
        'onRelease must be "immediate" or "idle"',
      );
    }
    return mode;
  }

  /** Find an existing pin for `(client, entryId)` for idempotent re-pinning. */
  findByClientAndEntry(client: string, entryId: string): PinRecord | undefined {
    for (const p of this.pins.values()) {
      if (p.client === client && p.entryId === entryId) return p;
    }
    return undefined;
  }

  get(id: string): PinRecord | undefined {
    return this.pins.get(id);
  }

  addOrUpdate(spec: PinSpec): { pin: PinRecord; existed: boolean } {
    const ttlMs = this.validateTtl(spec.ttlMs);
    const onRelease = this.validateReleaseMode(spec.onRelease);
    const t = this.now();
    const existing = this.findByClientAndEntry(spec.client, spec.entryId);
    if (existing) {
      existing.ttlMs = ttlMs;
      existing.onRelease = onRelease;
      existing.expiresAt = t + ttlMs;
      this.armTimer(existing);
      return { pin: existing, existed: true };
    }
    const pin: PinRecord = {
      id: randomUUID(),
      client: spec.client,
      entryId: spec.entryId,
      key: spec.key,
      ...(spec.modelId !== undefined ? { modelId: spec.modelId } : {}),
      devices: [...spec.devices],
      memMiB: spec.memMiB,
      onRelease,
      ttlMs,
      createdAt: t,
      expiresAt: t + ttlMs,
      holdStreams: 0,
    };
    this.pins.set(pin.id, pin);
    this.armTimer(pin);
    return { pin, existed: false };
  }

  renew(
    id: string,
    client: string,
    opts: { exempt?: boolean; ttlMs?: number } = {},
  ): PinView {
    const pin = this.pins.get(id);
    if (!pin) throw new RejectedError(404, `pin "${id}" not found or expired`);
    if (!opts.exempt && pin.client !== client) {
      throw new RejectedError(
        403,
        `pin "${id}" is owned by "${pin.client}", not "${client}"`,
      );
    }
    if (opts.ttlMs !== undefined) pin.ttlMs = this.validateTtl(opts.ttlMs);
    pin.expiresAt = this.now() + pin.ttlMs;
    this.armTimer(pin);
    return this.view(pin);
  }

  /** Activity auto-renew: any request from `client` refreshes all its active pins. */
  touchClient(client: string) {
    const t = this.now();
    for (const pin of this.pins.values()) {
      if (pin.client !== client) continue;
      pin.expiresAt = t + pin.ttlMs;
      this.armTimer(pin);
    }
  }

  /**
   * Attach an SSE hold stream to `id`. While at least one hold stream is open, the TTL timer is
   * paused; when the stream disconnects unexpectedly, the pin is released immediately.
   */
  attachHold(
    id: string,
    client: string,
    onCloseRemote: () => void,
    exempt = false,
  ): { pin: PinView; detach: (clientDisconnected: boolean) => void } {
    const pin = this.pins.get(id);
    if (!pin) throw new RejectedError(404, `pin "${id}" not found or expired`);
    if (!exempt && pin.client !== client) {
      throw new RejectedError(
        403,
        `pin "${id}" is owned by "${pin.client}", not "${client}"`,
      );
    }
    pin.holdStreams++;
    this.clearTimer(pin.id);
    let set = this.holdClosers.get(pin.id);
    if (!set) {
      set = new Set();
      this.holdClosers.set(pin.id, set);
    }
    set.add(onCloseRemote);

    let done = false;
    const detach = (clientDisconnected: boolean) => {
      if (done) return;
      done = true;
      set?.delete(onCloseRemote);
      if (set && set.size === 0) this.holdClosers.delete(pin.id);
      const cur = this.pins.get(id);
      if (!cur) return;
      cur.holdStreams = Math.max(0, cur.holdStreams - 1);
      if (clientDisconnected && cur.holdStreams === 0) {
        this.release(id, { exempt: true, reason: "disconnect" });
      } else if (cur.holdStreams === 0) {
        cur.expiresAt = this.now() + cur.ttlMs;
        this.armTimer(cur);
      }
    };
    return { pin: this.view(pin), detach };
  }

  release(
    id: string,
    opts: {
      client?: string;
      exempt?: boolean;
      mode?: PinReleaseMode;
      reason?: string;
    } = {},
  ): PinRecord | null {
    const pin = this.pins.get(id);
    if (!pin) return null;
    if (opts.client && !opts.exempt && pin.client !== opts.client) {
      throw new RejectedError(
        403,
        `pin "${id}" is owned by "${pin.client}", not "${opts.client}"`,
      );
    }
    const mode =
      opts.mode !== undefined
        ? this.validateReleaseMode(opts.mode)
        : pin.onRelease;
    this.pins.delete(id);
    this.clearTimer(id);
    const closers = this.holdClosers.get(id);
    if (closers) {
      this.holdClosers.delete(id);
      for (const fn of [...closers]) fn();
    }
    this.onReleased(pin, mode, opts.reason ?? "explicit");
    return pin;
  }

  releaseClient(
    client?: string,
    opts: { force?: boolean; reason?: string } = {},
  ): number {
    const matching = [...this.pins.values()].filter(
      (p) => !client || p.client === client,
    );
    for (const p of matching) {
      this.release(p.id, {
        exempt: true,
        mode: opts.force ? "immediate" : p.onRelease,
        reason: opts.reason ?? (client ? "client release" : "admin release"),
      });
    }
    return matching.length;
  }

  releaseDevice(deviceId: string, reason = "drain"): number {
    const matching = [...this.pins.values()].filter((p) =>
      p.devices.includes(deviceId),
    );
    for (const p of matching) {
      this.release(p.id, { exempt: true, mode: "immediate", reason });
    }
    return matching.length;
  }

  /** Drop pins whose target entry no longer exists or changed placement after online reload. */
  prune(keep: (pin: PinRecord) => boolean): number {
    let dropped = 0;
    for (const p of [...this.pins.values()]) {
      if (!keep(p)) {
        this.release(p.id, {
          exempt: true,
          mode: "immediate",
          reason: "config reload",
        });
        dropped++;
      }
    }
    return dropped;
  }

  isEnginePinned(key: string): boolean {
    for (const p of this.pins.values()) {
      if (p.key === key && p.modelId === undefined) return true;
    }
    return false;
  }

  isSubModelPinned(key: string, modelId: string): boolean {
    for (const p of this.pins.values()) {
      if (p.key === key && p.modelId === modelId) return true;
    }
    return false;
  }

  /** Human-readable descriptions of active client pins on `deviceId` (for 503 diagnostics). */
  describeOn(deviceId: string): string[] {
    const out: string[] = [];
    for (const p of this.pins.values()) {
      if (p.devices.includes(deviceId)) {
        out.push(`${p.entryId} (${p.memMiB} MiB, client "${p.client}")`);
      }
    }
    return out;
  }

  list(): PinView[] {
    return [...this.pins.values()].map((p) => this.view(p));
  }

  view(p: PinRecord): PinView {
    const t = this.now();
    return {
      id: p.id,
      client: p.client,
      entryId: p.entryId,
      key: p.key,
      ...(p.modelId !== undefined ? { modelId: p.modelId } : {}),
      devices: [...p.devices],
      memMiB: p.memMiB,
      onRelease: p.onRelease,
      ttlMs: p.ttlMs,
      createdAt: p.createdAt,
      expiresAt: p.expiresAt,
      expiresInMs: p.holdStreams > 0 ? null : Math.max(0, p.expiresAt - t),
      holding: p.holdStreams > 0,
    };
  }

  shutdown() {
    for (const t of this.timers.values()) clearTimeout(t);
    this.timers.clear();
    for (const closers of this.holdClosers.values()) {
      for (const fn of [...closers]) fn();
    }
    this.holdClosers.clear();
    this.pins.clear();
  }

  private clearTimer(id: string) {
    const old = this.timers.get(id);
    if (old) {
      clearTimeout(old);
      this.timers.delete(id);
    }
  }

  private armTimer(pin: PinRecord) {
    this.clearTimer(pin.id);
    if (pin.holdStreams > 0) return;
    const delay = Math.max(0, pin.expiresAt - this.now());
    this.timers.set(
      pin.id,
      setTimeout(() => {
        this.timers.delete(pin.id);
        this.release(pin.id, { exempt: true, reason: "ttl expired" });
      }, delay),
    );
  }
}
