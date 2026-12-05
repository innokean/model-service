import type { ExclusivityPolicy } from "../config/types.ts";

/**
 * Single-client exclusivity guard: prevents accidentally running two demanding apps concurrently
 * (e.g., Studio + Hermes with large CPU-offloaded models). Under mode "single-client", a second
 * client receives a clear 503 resource_busy error until the active client releases or goes idle
 * past idleReleaseMs.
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

export class ExclusivityGuard {
  private readonly policy: ExclusivityPolicy;
  private readonly now: () => number;
  private owner: OwnerState | null = null;

  constructor(policy: ExclusivityPolicy, now: () => number = Date.now) {
    this.policy = policy;
    this.now = now;
  }

  private isExempt(client: string): boolean {
    return this.policy.exemptClients.includes(client);
  }

  private expireIfIdle(t: number) {
    if (!this.owner) return;
    if (this.owner.activeLeases === 0 && t >= this.owner.lastActiveAt + this.policy.idleReleaseMs) {
      this.owner = null;
    }
  }

  /**
   * Verify `client` may use the backend (and claim/refresh ownership under single-client mode).
   * Throws RejectedError(503, ..., { code: "resource_busy" }) on conflict.
   */
  checkAndTouch(client: string, describeHeld?: () => string): void {
    if (this.policy.mode !== "single-client" || this.isExempt(client)) return;
    const t = this.now();
    this.expireIfIdle(t);
    if (!this.owner) {
      this.owner = { client, claimedAt: t, lastActiveAt: t, activeLeases: 0 };
      return;
    }
    if (this.owner.client === client) {
      this.owner.lastActiveAt = t;
      return;
    }
    const idleSec = Math.max(0, Math.round((t - this.owner.lastActiveAt) / 1000));
    const held = describeHeld?.();
    const detail = held ? ` (${held}, ` : " (";
    const retryAfterMs = this.owner.activeLeases > 0 ? 5000 : Math.max(1000, this.owner.lastActiveAt + this.policy.idleReleaseMs - t);
    throw new RejectedError(
      503,
      `Backend is active for client "${this.owner.client}"${detail}${this.owner.activeLeases > 0 ? `${this.owner.activeLeases} active request(s)` : `last active ${idleSec}s ago`}). Stop "${this.owner.client}" or run "modelctl release" before using "${client}".`,
      {
        retryAfterMs,
        code: "resource_busy",
        extra: {
          active_client: this.owner.client,
          active_leases: this.owner.activeLeases,
          idle_seconds: idleSec,
        },
      },
    );
  }

  /** Track an active in-flight lease/request so exclusivity never expires mid-turn. */
  beginLease(client: string, describeHeld?: () => string): () => void {
    if (this.policy.mode !== "single-client" || this.isExempt(client)) return () => {};
    this.checkAndTouch(client, describeHeld);
    this.owner!.activeLeases++;
    let done = false;
    return () => {
      if (done) return;
      done = true;
      if (this.owner && this.owner.client === client) {
        this.owner.activeLeases = Math.max(0, this.owner.activeLeases - 1);
        this.owner.lastActiveAt = this.now();
      }
    };
  }

  /**
   * Release exclusivity. If `client` is given, only releases when that client is the current owner.
   * Refuses while leases are still active unless `force` is true (owner admin override).
   */
  release(client?: string, force = false): { released: boolean; previous: string | null; reason?: string } {
    const t = this.now();
    this.expireIfIdle(t);
    if (!this.owner) return { released: false, previous: null, reason: "no active client" };
    if (client && this.owner.client !== client) {
      return { released: false, previous: this.owner.client, reason: `held by "${this.owner.client}", not "${client}"` };
    }
    if (this.owner.activeLeases > 0 && !force) {
      return { released: false, previous: this.owner.client, reason: `"${this.owner.client}" still has ${this.owner.activeLeases} active request(s)` };
    }
    const previous = this.owner.client;
    this.owner = null;
    return { released: true, previous };
  }

  status() {
    const t = this.now();
    this.expireIfIdle(t);
    if (!this.owner) {
      return { mode: this.policy.mode, activeClient: null, activeLeases: 0, idleMs: 0, expiresInMs: null };
    }
    const idleMs = Math.max(0, t - this.owner.lastActiveAt);
    const expiresInMs = this.owner.activeLeases > 0 ? null : Math.max(0, this.owner.lastActiveAt + this.policy.idleReleaseMs - t);
    return {
      mode: this.policy.mode,
      activeClient: this.owner.client,
      activeLeases: this.owner.activeLeases,
      idleMs,
      expiresInMs,
    };
  }
}
