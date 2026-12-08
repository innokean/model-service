import type { ExclusivityPolicy } from "../config/types.ts";

/**
 * Client exclusivity guard: prevents accidentally running two demanding apps concurrently
 * (e.g., Studio + Hermes with large CPU-offloaded models). A second client receives a clear
 * 503 resource_busy error until the active client releases or goes idle past idleReleaseMs.
 *
 * Ownership is tracked per scope:
 *   - "single-client": one scope ("*") covers the whole host, so any two clients conflict.
 *   - "per-device": one scope per device id, so clients conflict only when their requests
 *     claim a device another client owns. A multi-device request claims all of its devices
 *     atomically (none are claimed when any conflicts).
 *   - "shared": no ownership at all.
 */

export class RejectedError extends Error {
  readonly status: number;
  readonly reason: string;
  readonly retryAfterMs?: number;
  readonly code?: string;
  readonly extra?: Record<string, unknown>;

  constructor(
    status: number,
    reason: string,
    opts: number | { retryAfterMs?: number; code?: string; extra?: Record<string, unknown> } = {},
  ) {
    super(reason);
    this.status = status;
    this.reason = reason;
    if (typeof opts === "number") {
      this.retryAfterMs = opts;
    } else {
      this.retryAfterMs = opts.retryAfterMs;
      this.code = opts.code;
      this.extra = opts.extra;
    }
  }
}

interface OwnerState {
  client: string;
  claimedAt: number;
  lastActiveAt: number;
  activeLeases: number;
}

export interface ScopeStatus {
  activeClient: string | null;
  activeLeases: number;
  idleMs: number;
  expiresInMs: number | null;
}

const HOST_SCOPE = "*";

export class ExclusivityGuard {
  private policy: ExclusivityPolicy;
  private readonly now: () => number;
  private readonly owners = new Map<string, OwnerState>();

  constructor(policy: ExclusivityPolicy, now: () => number = Date.now) {
    this.policy = policy;
    this.now = now;
  }

  /** Online reload: a mode change drops every owner since scopes no longer line up; other fields apply as-is. */
  setPolicy(policy: ExclusivityPolicy) {
    if (policy.mode !== this.policy.mode) this.owners.clear();
    this.policy = policy;
  }

  private isExempt(client: string): boolean {
    return this.policy.exemptClients.includes(client);
  }

  /** Scopes a request over `devices` touches; empty when nothing is guarded. */
  private scopes(devices?: string[]): string[] {
    if (this.policy.mode === "single-client") return [HOST_SCOPE];
    if (this.policy.mode === "per-device") return [...new Set(devices ?? [])];
    return [];
  }

  private expireIfIdle(t: number) {
    for (const [scope, o] of this.owners) {
      if (o.activeLeases === 0 && t >= o.lastActiveAt + this.policy.idleReleaseMs) this.owners.delete(scope);
    }
  }

  private describeScopes(scopes: string[]): string {
    return scopes.includes(HOST_SCOPE) ? "Backend" : `Device ${scopes.join(", ")}`;
  }

  /**
   * Verify `client` may use the scopes covering `devices` (and claim/refresh ownership of them).
   * Throws RejectedError(503, ..., { code: "resource_busy" }) on conflict with another client;
   * on conflict nothing is claimed. Under "per-device", a call without `devices` checks nothing.
   */
  checkAndTouch(client: string, devices?: string[], describeHeld?: (devices: string[]) => string): void {
    if (this.isExempt(client)) return;
    const scopes = this.scopes(devices);
    if (!scopes.length) return;
    const t = this.now();
    this.expireIfIdle(t);
    const conflicts = scopes.filter((s) => {
      const o = this.owners.get(s);
      return o !== undefined && o.client !== client;
    });
    if (!conflicts.length) {
      for (const s of scopes) {
        const o = this.owners.get(s);
        if (o) o.lastActiveAt = t;
        else this.owners.set(s, { client, claimedAt: t, lastActiveAt: t, activeLeases: 0 });
      }
      return;
    }
    // Report the busiest conflicting owner (an active lease beats an idle one).
    const owner = conflicts
      .map((s) => this.owners.get(s)!)
      .reduce((a, b) => (b.activeLeases > a.activeLeases || (b.activeLeases === a.activeLeases && b.lastActiveAt > a.lastActiveAt) ? b : a));
    const idleSec = Math.max(0, Math.round((t - owner.lastActiveAt) / 1000));
    const held = describeHeld?.(conflicts.filter((s) => s !== HOST_SCOPE));
    const detail = held ? ` (${held}, ` : " (";
    const retryAfterMs = owner.activeLeases > 0 ? 5000 : Math.max(1000, owner.lastActiveAt + this.policy.idleReleaseMs - t);
    throw new RejectedError(
      503,
      `${this.describeScopes(conflicts)} is active for client "${owner.client}"${detail}${owner.activeLeases > 0 ? `${owner.activeLeases} active request(s)` : `last active ${idleSec}s ago`}). Stop "${owner.client}" or run "modelctl release" before using "${client}".`,
      {
        retryAfterMs,
        code: "resource_busy",
        extra: {
          active_client: owner.client,
          active_leases: owner.activeLeases,
          idle_seconds: idleSec,
          ...(this.policy.mode === "per-device" ? { devices: conflicts } : {}),
        },
      },
    );
  }

  /** Track an active in-flight lease/request so exclusivity never expires mid-turn. */
  beginLease(client: string, devices?: string[], describeHeld?: (devices: string[]) => string): () => void {
    if (this.isExempt(client)) return () => {};
    const scopes = this.scopes(devices);
    if (!scopes.length) return () => {};
    this.checkAndTouch(client, devices, describeHeld);
    for (const s of scopes) this.owners.get(s)!.activeLeases++;
    let done = false;
    return () => {
      if (done) return;
      done = true;
      const t = this.now();
      for (const s of scopes) {
        const o = this.owners.get(s);
        if (o && o.client === client) {
          o.activeLeases = Math.max(0, o.activeLeases - 1);
          o.lastActiveAt = t;
        }
      }
    };
  }

  /**
   * Release exclusivity. If `client` is given, only releases the scopes that client owns.
   * Refuses while leases are still active unless `force` is true (owner admin override).
   */
  release(client?: string, force = false): { released: boolean; previous: string | null; reason?: string; devices?: string[] } {
    const t = this.now();
    this.expireIfIdle(t);
    if (!this.owners.size) return { released: false, previous: null, reason: "no active client" };
    const held = [...new Set([...this.owners.values()].map((o) => o.client))].join(", ");
    const mine = [...this.owners].filter(([, o]) => !client || o.client === client);
    if (!mine.length) return { released: false, previous: held, reason: `held by "${held}", not "${client}"` };
    const active = mine.reduce((n, [, o]) => n + o.activeLeases, 0);
    if (active > 0 && !force) {
      const who = client ?? held;
      return { released: false, previous: who, reason: `"${who}" still has ${active} active request(s)` };
    }
    const previous = [...new Set(mine.map(([, o]) => o.client))].join(", ");
    for (const [scope] of mine) this.owners.delete(scope);
    const devices = mine.map(([scope]) => scope).filter((s) => s !== HOST_SCOPE);
    return { released: true, previous, ...(this.policy.mode === "per-device" ? { devices } : {}) };
  }

  private scopeStatus(o: OwnerState | undefined, t: number): ScopeStatus {
    if (!o) return { activeClient: null, activeLeases: 0, idleMs: 0, expiresInMs: null };
    return {
      activeClient: o.client,
      activeLeases: o.activeLeases,
      idleMs: Math.max(0, t - o.lastActiveAt),
      expiresInMs: o.activeLeases > 0 ? null : Math.max(0, o.lastActiveAt + this.policy.idleReleaseMs - t),
    };
  }

  /**
   * Under "per-device", `devices` lists each owned device and the top-level fields summarize the
   * most recently active owner (clients that join a harness's lock read `activeClient`).
   */
  status(): { mode: ExclusivityPolicy["mode"]; devices?: Record<string, ScopeStatus> } & ScopeStatus {
    const t = this.now();
    this.expireIfIdle(t);
    if (this.policy.mode !== "per-device") return { mode: this.policy.mode, ...this.scopeStatus(this.owners.get(HOST_SCOPE), t) };
    const devices: Record<string, ScopeStatus> = {};
    let latest: OwnerState | undefined;
    let activeLeases = 0;
    for (const [scope, o] of this.owners) {
      devices[scope] = this.scopeStatus(o, t);
      activeLeases += o.activeLeases;
      if (!latest || o.lastActiveAt > latest.lastActiveAt) latest = o;
    }
    return { mode: this.policy.mode, ...this.scopeStatus(latest, t), activeLeases, devices };
  }
}
