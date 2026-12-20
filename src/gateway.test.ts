import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { parseHostConfig } from "./config/loader.ts";
import type { Instance } from "./engines/adapter.ts";
import { ChatAggregate, Gateway, parsePriorityAndModel } from "./gateway.ts";
import { noopLog } from "./log.ts";
import type { Lease, Scheduler, TaskSpec } from "./scheduler/index.ts";

const data = (chunk: unknown) => `data: ${JSON.stringify(chunk)}`;

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (v: T) => void;
  reject: (e: unknown) => void;
}

function deferred<T>(): Deferred<T> {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

async function withTimeout<T>(p: Promise<T>, ms: number, label: string): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  try {
    return await Promise.race([
      p,
      new Promise<never>((_, rej) => {
        timer = setTimeout(() => rej(new Error(`timed out waiting for ${label} after ${ms}ms`)), ms);
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function mockRes() {
  const emitter = new EventEmitter();
  const state = Object.assign(emitter, {
    statusCode: 0,
    headers: {} as Record<string, string>,
    body: "",
    writableEnded: false,
    destroyed: false,
    headersSent: false,
    writeHead(status: number, headers?: Record<string, string>) {
      state.statusCode = status;
      state.headersSent = true;
      if (headers) {
        for (const [k, v] of Object.entries(headers)) state.headers[k.toLowerCase()] = String(v);
      }
      return state;
    },
    write(chunk: string | Buffer) {
      state.body += chunk.toString();
      return true;
    },
    end(chunk?: string | Buffer) {
      if (chunk) state.body += chunk.toString();
      state.writableEnded = true;
      return state;
    },
    destroy() {
      state.destroyed = true;
      return state;
    },
  });
  return state as unknown as ServerResponse & {
    statusCode: number;
    headers: Record<string, string>;
    body: string;
    writableEnded: boolean;
    destroyed: boolean;
    headersSent: boolean;
  };
}

function mockReq(headers: Record<string, string> = {}): IncomingMessage {
  return { headers } as IncomingMessage;
}

describe("ChatAggregate", () => {
  it("rebuilds a non-streaming completion from llama-server stream chunks", () => {
    const agg = new ChatAggregate();
    const lines = [
      data({ id: "c1", object: "chat.completion.chunk", created: 7, model: "internal", system_fingerprint: "b1", choices: [{ index: 0, delta: { role: "assistant", reasoning_content: "think" } }] }),
      data({ id: "c1", choices: [{ index: 0, delta: { reasoning_content: "ing" } }] }),
      data({ id: "c1", choices: [{ index: 0, delta: { content: "Hel" } }] }),
      "",
      data({ id: "c1", choices: [{ index: 0, delta: { content: "lo" } }] }),
      data({ id: "c1", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: "call_a", type: "function", function: { name: "lookup", arguments: '{"q":' } }] } }] }),
      data({ id: "c1", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '"x"}' } }] } }] }),
      data({ id: "c1", choices: [{ index: 0, delta: { tool_calls: [{ index: 1, id: "call_b", function: { name: "other", arguments: "{}" } }] } }] }),
      data({ id: "c1", choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }], timings: { predicted_n: 9 } }),
      data({ id: "c1", choices: [], usage: { prompt_tokens: 3, completion_tokens: 9, total_tokens: 12 } }),
      "data: [DONE]",
    ];
    for (const l of lines) agg.add(l);

    assert.equal(agg.error, undefined);
    assert.equal(agg.finishReason(), "tool_calls");
    assert.deepEqual(agg.toJson("public-id"), {
      id: "c1",
      created: 7,
      system_fingerprint: "b1",
      object: "chat.completion",
      model: "public-id",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: "Hello",
            reasoning_content: "thinking",
            tool_calls: [
              { type: "function", id: "call_a", function: { name: "lookup", arguments: '{"q":"x"}' } },
              { type: "function", id: "call_b", function: { name: "other", arguments: "{}" } },
            ],
          },
          finish_reason: "tool_calls",
        },
      ],
      usage: { prompt_tokens: 3, completion_tokens: 9, total_tokens: 12 },
      timings: { predicted_n: 9 },
    });
  });

  it("keeps a mid-stream engine error instead of a partial answer", () => {
    const agg = new ChatAggregate();
    agg.add(data({ id: "c2", choices: [{ index: 0, delta: { content: "par" } }] }));
    agg.add(data({ error: { code: 500, message: "context shift is disabled", type: "server_error" } }));
    assert.deepEqual(agg.error, { error: { code: 500, message: "context shift is disabled", type: "server_error" } });
  });
});

describe("Change B: Gateway binding lookup, priority parsing, and post-grant availability", () => {
  it("preserves exact published aliases with suffixes, priority precedence, and absent-model 404s", async () => {
    const known = new Set(["work", "work:interactive"]);
    assert.deepEqual(parsePriorityAndModel({}, { model: "work:interactive" }, known), {
      model: "work:interactive",
      cls: "chat",
    });
    assert.deepEqual(parsePriorityAndModel({ "x-priority": "batch" }, { model: "work:interactive", priority: "interactive" }, known), {
      model: "work:interactive",
      cls: "batch",
    });
    assert.deepEqual(parsePriorityAndModel({}, { model: "work:batch" }, known), {
      model: "work",
      cls: "batch",
    });
    assert.deepEqual(parsePriorityAndModel({}, { model: "work:batch", priority: "interactive" }, known), {
      model: "work",
      cls: "interactive",
    });
    assert.deepEqual(parsePriorityAndModel({ "x-priority": "batch" }, { model: "work:interactive" }, new Set(["work"])), {
      model: "work",
      cls: "batch",
    });

    const dir = mkdtempSync(join(tmpdir(), "ms-gw-prio-"));
    try {
      mkdirSync(join(dir, "recipes/t"), { recursive: true });
      writeFileSync(
        join(dir, "recipes/t/http.json"),
        JSON.stringify({
          adapter: "http",
          binary: "fake-http",
          command: ["--port", "{port}"],
          health: { path: "/health", expectStatus: 200 },
          protocols: ["openai-chat", "openai-embeddings"],
        }),
      );
      const cfg = parseHostConfig(
        {
          schemaVersion: 2,
          dataRoot: "data",
          modelsDir: "models",
          recipeDirs: ["recipes"],
          binaries: { "fake-http": "/usr/bin/fake-http" },
          isolation: { mode: "direct" },
          devices: { gpu0: { kind: "gpu", uuid: "GPU-0", reserveMiB: 512 } },
          enable: {
            "h-base": { recipe: "t/http", devices: ["gpu0"] },
            "h-exact": { recipe: "t/http", devices: ["gpu0"] },
          },
          endpoints: {
            openai: {
              chat: { work: "h-base", "work:interactive": "h-exact" },
              embeddings: { emb: "h-base" },
            },
          },
        },
        join(dir, "host.json"),
        { rootDir: dir },
      );

      let enqueues = 0;
      const fakeSched = {
        enqueue() {
          enqueues++;
          throw new Error("should not enqueue");
        },
      } as unknown as Scheduler;
      const unavailable = new Map<string, string>();
      const gw = new Gateway(cfg, fakeSched, noopLog, unavailable);

      // Absent model on chat returns 404 without enqueueing.
      const resChat = mockRes();
      await gw.chat(mockReq(), resChat, { messages: [{ role: "user", content: "hi" }] }, "c1");
      assert.equal(resChat.statusCode, 404);
      assert.equal(enqueues, 0);

      // Absent model on embeddings throws 404 without enqueueing.
      await assert.rejects(
        () => gw.embeddings(mockReq(), mockRes(), { input: "hello" }, "c1"),
        (e: { status?: number }) => e.status === 404,
      );
      assert.equal(enqueues, 0);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("rejects queued router chat at grant when only runtime:<id> becomes unavailable, releases once, and recovers once cleared", async () => {
    const dir = mkdtempSync(join(tmpdir(), "ms-gw-postgrant-"));
    let routerPrepCalls = 0;
    let chatCalls = 0;
    const server = createServer((req, res) => {
      if (req.url === "/models" || req.url === "/models/load") {
        routerPrepCalls++;
        res.writeHead(200, { "Content-Type": "application/json" });
        return void res.end(JSON.stringify({ data: [{ id: "judge-child", status: { value: "loaded" } }] }));
      }
      if (req.url === "/v1/chat/completions") {
        chatCalls++;
        res.writeHead(200, { "Content-Type": "text/event-stream" });
        res.write(
          data({
            id: "c-rt",
            object: "chat.completion.chunk",
            created: 1,
            model: "judge-child",
            choices: [{ index: 0, delta: { role: "assistant", content: "recovered" }, finish_reason: "stop" }],
          }) + "\n\n",
        );
        res.write("data: [DONE]\n\n");
        return void res.end();
      }
      res.writeHead(404);
      res.end();
    });

    const gateBox: { current: Deferred<Lease> | null } = { current: null };
    try {
      await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
      const port = (server.address() as { port: number }).port;
      const baseUrl = `http://127.0.0.1:${port}`;

      mkdirSync(join(dir, "recipes/t"), { recursive: true });
      writeFileSync(
        join(dir, "recipes/t/router-child.json"),
        JSON.stringify({
          adapter: "llama",
          name: "Judge Child",
          files: { model: "/tmp/judge.gguf" },
          context: 8192,
        }),
      );
      const cfg = parseHostConfig(
        {
          schemaVersion: 2,
          dataRoot: "data",
          modelsDir: "models",
          recipeDirs: ["recipes"],
          binaries: { llama: "/usr/bin/llama-server" },
          isolation: { mode: "direct" },
          devices: { cpu: { kind: "cpu", reserveMiB: 2048 } },
          runtimes: {
            "router-aux": { adapter: "llama-router", binary: "llama", devices: ["cpu"] },
          },
          enable: {
            "judge-child": {
              recipe: "t/router-child",
              runtime: "router-aux",
              residency: "pinned",
              capabilities: { chat: true },
            },
          },
          endpoints: { openai: { chat: { review: "judge-child" } } },
        },
        join(dir, "host.json"),
        { rootDir: dir },
      );

      const fakeInstance: Instance = {
        key: "runtime:router-aux",
        kind: "llama-router",
        targetId: "router-aux",
        devices: ["cpu"],
        baseUrl,
        headers: {},
        proc: { name: "runtime:router-aux", pid: 4001, startTime: "1", cmd: ["llama"], startedAt: Date.now() },
        exited: new Promise<string>(() => {}),
        dirtySlots: new Set(),
      };

      const enqueuedSpecs: TaskSpec[] = [];
      let enqueuedWaiter = deferred<void>();
      let releaseCounts: number[] = [];

      const gatedScheduler = {
        enqueue(spec: TaskSpec) {
          enqueuedSpecs.push(spec);
          const idx = releaseCounts.length;
          releaseCounts.push(0);
          const gate = deferred<Lease>();
          gateBox.current = gate;
          enqueuedWaiter.resolve();
          return {
            granted: gate.promise,
            cancel: () => {},
            _releaseIndex: idx,
          };
        },
      } as unknown as Scheduler;

      const makeLease = (idx: number): Lease => ({
        taskId: `t-${idx}`,
        devices: ["cpu"],
        lane: "judge-child",
        instance: fakeInstance,
        release: () => {
          releaseCounts[idx] = (releaseCounts[idx] ?? 0) + 1;
        },
      });

      const unavailable = new Map<string, string>();
      const gw = new Gateway(cfg, gatedScheduler, noopLog, unavailable);

      // 1. Enqueue non-streaming router chat while everything is available.
      const res1 = mockRes();
      const chat1Done = gw.chat(mockReq(), res1, { model: "review", messages: [{ role: "user", content: "check" }] }, "c1");
      await withTimeout(enqueuedWaiter.promise, 2000, "first chat enqueue");
      assert.equal(enqueuedSpecs.length, 1);
      assert.equal(enqueuedSpecs[0]!.key, "runtime:router-aux");
      assert.equal(enqueuedSpecs[0]!.modelId, "judge-child");
      assert.equal(routerPrepCalls, 0);
      assert.equal(chatCalls, 0);

      // Leave alias, entry, key, and child unchanged; insert ONLY runtime:router-aux into the live map.
      unavailable.set("runtime:router-aux", "router binary vanished mid-queue");
      assert.equal(unavailable.has("judge-child"), false);

      // Grant the queued lease and verify post-grant revalidation catches the runtime-only failure.
      const gate1 = gateBox.current!;
      gateBox.current = null;
      gate1.resolve(makeLease(0));
      await withTimeout(chat1Done, 2000, "first chat completion");

      assert.equal(res1.statusCode, 503);
      assert.equal(res1.headers["retry-after"], "1");
      const errBody = JSON.parse(res1.body) as { error: { code: number; message: string; retryAfterMs?: number } };
      assert.equal(errBody.error.code, 503);
      assert.equal(errBody.error.retryAfterMs, 1000);
      assert.match(errBody.error.message, /review.*changed or became unavailable/);
      assert.equal(releaseCounts[0], 1, "lease must be released exactly once on post-grant rejection");
      assert.equal(routerPrepCalls, 0, "must not call router preparation after post-grant runtime failure");
      assert.equal(chatCalls, 0, "must not invoke upstream inference after post-grant runtime failure");

      // 2. Clear runtime failure and verify the next request succeeds cleanly.
      unavailable.delete("runtime:router-aux");
      enqueuedWaiter = deferred<void>();
      const res2 = mockRes();
      const chat2Done = gw.chat(mockReq(), res2, { model: "review", messages: [{ role: "user", content: "retry" }] }, "c1");
      await withTimeout(enqueuedWaiter.promise, 2000, "second chat enqueue");
      const gate2 = gateBox.current!;
      gateBox.current = null;
      gate2.resolve(makeLease(1));
      await withTimeout(chat2Done, 2000, "second chat completion");

      assert.equal(res2.statusCode, 200);
      const okBody = JSON.parse(res2.body) as { model: string; choices: [{ message: { content: string } }] };
      assert.equal(okBody.model, "review");
      assert.equal(okBody.choices[0].message.content, "recovered");
      assert.equal(routerPrepCalls, 1);
      assert.equal(chatCalls, 1);
      assert.equal(releaseCounts[1], 1);
    } finally {
      gateBox.current?.reject(new Error("test teardown"));
      await new Promise<void>((resolve) => server.close(() => resolve()));
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("revalidates queued chat LoRA indices and rejects stale engine keys across online reload", async () => {
    const dir = mkdtempSync(join(tmpdir(), "ms-gw-reload-lora-"));
    const forwardedPayloads: Record<string, unknown>[] = [];
    const server = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c) => chunks.push(c as Buffer));
      req.on("end", () => {
        if (req.url === "/v1/chat/completions") {
          forwardedPayloads.push(JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>);
          res.writeHead(200, { "Content-Type": "text/event-stream" });
          res.write(
            data({
              id: "c-lora",
              object: "chat.completion.chunk",
              created: 1,
              model: "solo",
              choices: [{ index: 0, delta: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
            }) + "\n\n",
          );
          res.write("data: [DONE]\n\n");
          return void res.end();
        }
        res.writeHead(404);
        res.end();
      });
    });

    const gateBox: { current: Deferred<Lease> | null } = { current: null };
    try {
      await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
      const port = (server.address() as { port: number }).port;
      const baseUrl = `http://127.0.0.1:${port}`;
      mkdirSync(join(dir, "recipes/t"), { recursive: true });

      const loadWithLoras = (loras: Record<string, { file: string; strength: number }>, aliasTarget = "solo") => {
        writeFileSync(
          join(dir, "recipes/t/solo.json"),
          JSON.stringify({
            adapter: "llama",
            name: "Solo",
            files: { model: "/tmp/solo.gguf" },
            context: 8192,
            loras,
          }),
        );
        return parseHostConfig(
          {
            schemaVersion: 2,
            dataRoot: "data",
            modelsDir: "models",
            recipeDirs: ["recipes"],
            binaries: { llama: "/usr/bin/llama-server" },
            isolation: { mode: "direct" },
            devices: { gpu0: { kind: "gpu", uuid: "GPU-0", reserveMiB: 512 } },
            enable: {
              solo: { recipe: "t/solo", devices: ["gpu0"], slots: { count: 1, persist: "none" } },
              other: { recipe: "t/solo", devices: ["gpu0"], slots: { count: 1, persist: "none" } },
            },
            endpoints: { openai: { chat: { chat: aliasTarget } } },
          },
          join(dir, "host.json"),
          { rootDir: dir },
        );
      };

      const cfg1 = loadWithLoras({ a: { file: "/tmp/a.gguf", strength: 0.5 }, b: { file: "/tmp/b.gguf", strength: 0.8 } });
      const fakeInst: Instance = {
        key: "llama:solo",
        kind: "llama",
        targetId: "solo",
        devices: ["gpu0"],
        baseUrl,
        headers: {},
        proc: { name: "llama:solo", pid: 4002, startTime: "1", cmd: ["llama"], startedAt: Date.now() },
        exited: new Promise<string>(() => {}),
        dirtySlots: new Set(),
      };

      let enqueuedWaiter = deferred<void>();
      const releaseCounts: number[] = [];
      const gatedScheduler = {
        noteSession() {},
        enqueue() {
          releaseCounts.push(0);
          const gate = deferred<Lease>();
          gateBox.current = gate;
          enqueuedWaiter.resolve();
          return { granted: gate.promise, cancel: () => {} };
        },
      } as unknown as Scheduler;
      const makeLease = (idx: number): Lease => ({
        taskId: `t-${idx}`,
        devices: ["gpu0"],
        lane: "0",
        instance: fakeInst,
        release: () => {
          releaseCounts[idx] = (releaseCounts[idx] ?? 0) + 1;
        },
      });

      const gw = new Gateway(cfg1, gatedScheduler, noopLog, new Map());

      // Case 1: Reload reorders LoRAs before grant -> queued request resolves live index 0 for "b" instead of stale index 1.
      const res1 = mockRes();
      const p1 = gw.chat(mockReq(), res1, { model: "chat", messages: [{ role: "user", content: "hi" }], lora: [{ id: "b", scale: 0.6 }] }, "c1");
      await withTimeout(enqueuedWaiter.promise, 2000, "lora reorder enqueue");
      gw.applyConfig(loadWithLoras({ b: { file: "/tmp/b.gguf", strength: 0.8 }, a: { file: "/tmp/a.gguf", strength: 0.5 } }));
      const g1 = gateBox.current!;
      gateBox.current = null;
      g1.resolve(makeLease(0));
      await withTimeout(p1, 2000, "lora reorder completion");
      assert.equal(res1.statusCode, 200);
      assert.deepEqual(forwardedPayloads[0]!.lora, [{ id: 0, scale: 0.6 }]);
      assert.equal(releaseCounts[0], 1);

      // Case 2: Reload repoints alias to a different engine key -> stale grant rejected with retryable 503 and released once.
      enqueuedWaiter = deferred<void>();
      const res2 = mockRes();
      const p2 = gw.chat(mockReq(), res2, { model: "chat", messages: [{ role: "user", content: "hi" }] }, "c1");
      await withTimeout(enqueuedWaiter.promise, 2000, "stale-key enqueue");
      gw.applyConfig(loadWithLoras({ b: { file: "/tmp/b.gguf", strength: 0.8 } }, "other"));
      const g2 = gateBox.current!;
      gateBox.current = null;
      g2.resolve(makeLease(1));
      await withTimeout(p2, 2000, "stale-key completion");
      assert.equal(res2.statusCode, 503);
      assert.equal(res2.headers["retry-after"], "1");
      assert.equal(forwardedPayloads.length, 1, "stale engine grant must not call upstream");
      assert.equal(releaseCounts[1], 1);
    } finally {
      gateBox.current?.reject(new Error("test teardown"));
      await new Promise<void>((resolve) => server.close(() => resolve()));
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
