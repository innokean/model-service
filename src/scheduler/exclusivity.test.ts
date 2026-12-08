import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { ExclusivityGuard, RejectedError } from "./exclusivity.ts";

describe("ExclusivityGuard", () => {
  it("rejects conflicting clients with 503 resource_busy and transfers ownership after idleReleaseMs", () => {
    let t = 1000;
    const guard = new ExclusivityGuard(
      { mode: "single-client", onConflict: "reject", idleReleaseMs: 60_000, exemptClients: ["modelctl"] },
      () => t,
    );

    const endStudio = guard.beginLease("studio", ["gpu0"], () => "gpu0: llama:qwen3.8");
    // Exempt client does not conflict
    guard.checkAndTouch("modelctl");

    // Conflicting client rejected with helpful error
    assert.throws(
      () => guard.checkAndTouch("hermes", ["cpu"], () => "gpu0: llama:qwen3.8"),
      (e: unknown) => {
        assert.ok(e instanceof RejectedError);
        assert.equal(e.status, 503);
        assert.equal(e.code, "resource_busy");
        assert.match(e.message, /studio/);
        assert.match(e.message, /gpu0: llama:qwen3\.8/);
        return true;
      },
    );

    // Even after idleReleaseMs, an active lease never expires
    t += 120_000;
    assert.throws(() => guard.checkAndTouch("hermes"), /active request/);

    // Release refused while lease is active unless forced
    assert.equal(guard.release("studio", false).released, false);

    // End lease; still held during idle window, then expires after idleReleaseMs
    endStudio();
    t += 30_000;
    assert.throws(() => guard.checkAndTouch("hermes"), /last active 30s ago/);

    t += 30_000;
    guard.checkAndTouch("hermes");
    assert.equal(guard.status().activeClient, "hermes");

    // Explicit release frees immediately
    const rel = guard.release("hermes");
    assert.equal(rel.released, true);
    assert.equal(guard.status().activeClient, null);
  });

  it("scopes ownership to devices under per-device mode and claims multi-device requests atomically", () => {
    let t = 1000;
    const guard = new ExclusivityGuard(
      { mode: "per-device", onConflict: "reject", idleReleaseMs: 60_000, exemptClients: ["modelctl"] },
      () => t,
    );

    // studio owns gpu0; hermes may still use cpu, and a check without devices guards nothing
    const endStudio = guard.beginLease("studio", ["gpu0"], (held) => held.map((d) => `${d}: llama:qwen3.8`).join(", "));
    const endHermes = guard.beginLease("hermes", ["cpu"]);
    guard.checkAndTouch("anyone");
    assert.deepEqual(Object.keys(guard.status().devices!), ["gpu0", "cpu"]);
    assert.equal(guard.status().devices!.cpu!.activeClient, "hermes");

    // A gpu0+cpu request from a third client conflicts on both devices and claims neither
    assert.throws(
      () => guard.checkAndTouch("batch", ["gpu0", "cpu"], (held) => held.map((d) => `${d}: busy`).join(", ")),
      (e: unknown) => {
        assert.ok(e instanceof RejectedError);
        assert.equal(e.code, "resource_busy");
        assert.deepEqual(e.extra?.devices, ["gpu0", "cpu"]);
        assert.match(e.message, /^Device gpu0, cpu is active/);
        return true;
      },
    );
    // Hermes needs gpu0 too (gpu0 held by studio): rejected on gpu0 only, cpu stays hermes's
    assert.throws(
      () => guard.checkAndTouch("hermes", ["gpu0", "cpu"]),
      (e: unknown) => e instanceof RejectedError && e.extra?.active_client === "studio" && String(e.message).startsWith("Device gpu0 is active"),
    );
    assert.equal(guard.status().devices!.cpu!.activeClient, "hermes");

    // Releasing one client leaves the other's device owned; summary names the most recently active owner
    endHermes();
    t += 1000;
    endStudio();
    assert.deepEqual(guard.release("hermes"), { released: true, previous: "hermes", devices: ["cpu"] });
    assert.equal(guard.status().activeClient, "studio");
    assert.deepEqual(Object.keys(guard.status().devices!), ["gpu0"]);

    // Idle expiry frees gpu0 for hermes
    t += 60_000;
    guard.checkAndTouch("hermes", ["gpu0"]);
    assert.equal(guard.status().devices!.gpu0!.activeClient, "hermes");
    assert.deepEqual(guard.release(undefined, true), { released: true, previous: "hermes", devices: ["gpu0"] });
    assert.equal(guard.status().activeClient, null);
  });

  it("allows concurrent clients in shared mode", () => {
    const guard = new ExclusivityGuard({ mode: "shared", onConflict: "reject", idleReleaseMs: 60_000, exemptClients: [] });
    const a = guard.beginLease("studio", ["gpu0"]);
    const b = guard.beginLease("hermes", ["gpu0"]);
    a();
    b();
    assert.equal(guard.status().mode, "shared");
  });
});
