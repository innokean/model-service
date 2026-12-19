import type { ServerResponse } from "node:http";
import type { Lease, Scheduler, TaskSpec } from "./index.ts";

/**
 * Shared HTTP-request lease lifecycle wrapper for gateway chat, embeddings, audio STT/TTS,
 * and /upstream proxy:
 * - Enqueues on the scheduler and cancels automatically if the HTTP client disconnects.
 * - Optional SSE keep-alive ticks while queued.
 * - Manages deadline and stall watchdogs (setting `hung` and aborting `signal` on expiry).
 * - Guarantees the lease is released at most once and listeners/timers are always cleaned up.
 */

export interface LeaseRunContext {
  readonly lease: Lease;
  readonly signal: AbortSignal;
  readonly closed: boolean;
  readonly hung: string | undefined;
  /** Arm (or replace) a total deadline watchdog. */
  armDeadline(ms: number, message: string): void;
  /** Arm (or reset) a stall watchdog. */
  touchStall(ms: number, message: string): void;
  /** Pause only the stall watchdog (e.g. while awaiting slow downstream client drain). */
  pauseStall(): void;
  /** Clear deadline and stall timers. */
  clearTimers(): void;
  /** Explicitly release the lease once; also called automatically in `finally` if not yet released. */
  release(o?: Parameters<Lease["release"]>[0]): void;
}

export interface WithLeaseOptions {
  /** Called immediately after scheduler admission (before waiting on `granted`). */
  onAdmitted?: () => void;
  /** Optional periodic callback while waiting for `granted` (e.g. SSE keep-alive). */
  keepAlive?: { ms: number; onTick: () => void };
}

export async function withLease<T>(
  scheduler: Scheduler,
  spec: TaskSpec,
  res: ServerResponse,
  opts: WithLeaseOptions,
  fn: (ctx: LeaseRunContext) => Promise<T>,
): Promise<{ granted: true; value: T } | { granted: false; closed: true }> {
  const handle = scheduler.enqueue(spec);
  opts.onAdmitted?.();

  const ac = new AbortController();
  let closed = false;
  let lease: Lease | null = null;
  let released = false;
  let hung: string | undefined;
  let deadlineTimer: NodeJS.Timeout | undefined;
  let stallTimer: NodeJS.Timeout | undefined;
  let keepAliveTimer: NodeJS.Timeout | undefined;

  const clearWatchdogs = () => {
    if (deadlineTimer !== undefined) {
      clearTimeout(deadlineTimer);
      deadlineTimer = undefined;
    }
    if (stallTimer !== undefined) {
      clearTimeout(stallTimer);
      stallTimer = undefined;
    }
  };

  const releaseOnce = (o?: Parameters<Lease["release"]>[0]) => {
    if (released || !lease) return;
    released = true;
    lease.release(o);
  };

  const onClose = () => {
    if (res.writableEnded) return;
    closed = true;
    // Cancel queued work immediately; once granted, abort in-flight I/O and hold the lease until
    // `fn` finishes unwinding (e.g. RouterClient.ensure settles) so no second request enters the
    // same lane concurrently.
    if (!lease) handle.cancel("client closed the request");
    ac.abort(new Error("client closed the request"));
  };
  res.on("close", onClose);

  if (opts.keepAlive) {
    const { ms, onTick } = opts.keepAlive;
    const tick = () => {
      if (closed || res.destroyed) return;
      onTick();
      keepAliveTimer = setTimeout(tick, ms);
    };
    keepAliveTimer = setTimeout(tick, ms);
  }

  try {
    lease = await handle.granted;
  } catch (e) {
    clearTimeout(keepAliveTimer);
    res.off("close", onClose);
    if (closed || res.destroyed) return { granted: false, closed: true };
    throw e;
  }
  clearTimeout(keepAliveTimer);

  if (closed || res.destroyed) {
    res.off("close", onClose);
    releaseOnce({ failed: true });
    return { granted: false, closed: true };
  }

  const trip = (why: string) => {
    hung = why;
    ac.abort(new Error(why));
  };

  const ctx: LeaseRunContext = {
    lease,
    signal: ac.signal,
    get closed() {
      return closed;
    },
    get hung() {
      return hung;
    },
    armDeadline(ms, message) {
      if (deadlineTimer !== undefined) clearTimeout(deadlineTimer);
      deadlineTimer = setTimeout(() => trip(message), ms);
    },
    touchStall(ms, message) {
      if (stallTimer !== undefined) clearTimeout(stallTimer);
      stallTimer = setTimeout(() => trip(message), ms);
    },
    pauseStall() {
      if (stallTimer !== undefined) {
        clearTimeout(stallTimer);
        stallTimer = undefined;
      }
    },
    clearTimers: clearWatchdogs,
    release: releaseOnce,
  };

  try {
    const value = await fn(ctx);
    return { granted: true, value };
  } finally {
    clearWatchdogs();
    res.off("close", onClose);
    releaseOnce({ failed: closed });
  }
}
