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

    const endStudio = guard.beginLease("studio", () => "gpu0: llama:qwen3.8");
    // Exempt client does not conflict
    guard.checkAndTouch("modelctl");

    // Conflicting client rejected with helpful error
    assert.throws(
      () => guard.checkAndTouch("hermes", () => "gpu0: llama:qwen3.8"),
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

  it("allows concurrent clients in shared mode", () => {
    const guard = new ExclusivityGuard({ mode: "shared", onConflict: "reject", idleReleaseMs: 60_000, exemptClients: [] });
    const a = guard.beginLease("studio");
    const b = guard.beginLease("hermes");
    a();
    b();
    assert.equal(guard.status().mode, "shared");
  });
});
