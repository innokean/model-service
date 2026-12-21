import assert from "node:assert/strict";
import { createServer } from "node:http";
import { describe, it } from "node:test";
import { chatModels, clientConfigs, httpChatIds, type ModelInfo } from "./cli.ts";

const models: ModelInfo[] = [
  { id: "qwen3.8-27b", name: "Qwen", capabilities: ["chat"], context_length: 245760, input_modalities: ["text", "image"], thinking: {} },
  { id: "glm-5.3-flash-maya", name: "glm-5.3-flash-maya", capabilities: ["chat"], context_length: 262144, input_modalities: ["text", "image"] },
  { id: "unknown-http", capabilities: ["chat"] },
  { id: "medgemma-2-26b-a4b", name: "MedGemma", capabilities: ["chat"], context_length: 262144, input_modalities: ["text", "image"], thinking: null },
];

function opencodeEntries(out: string) {
  return JSON.parse(out.slice(out.indexOf("{\n  \"$schema\": \"https://opencode.ai/config.json\""))).provider["model-service"]
    .models as Record<string, unknown>;
}

/** A stand-in for the service that answers each path with a fixed status and body. */
async function fakeService(routes: Record<string, [number, unknown]>) {
  const server = createServer((req, res) => {
    const [status, body] = routes[req.url ?? ""] ?? [404, { error: { message: `no route for ${req.url}` } }];
    res.writeHead(status, { "Content-Type": "application/json" });
    res.end(JSON.stringify(body));
  });
  await new Promise<void>((ok) => server.listen(0, "127.0.0.1", ok));
  const { port } = server.address() as { port: number };
  return { base: `http://127.0.0.1:${port}`, close: () => new Promise<void>((ok) => server.close(() => ok())) };
}

describe("modelctl clients", () => {
  it("reads the model list and the registry from the service, and reports an error status instead of reading it as data", async () => {
    const service = await fakeService({
      "/v1/models": [200, { data: [
        { id: "qwen3.8-27b", capabilities: ["chat"] },
        { id: "glm-5.3-flash-maya", capabilities: ["chat"] },
        { id: "embed", capabilities: ["embeddings"] },
      ] }],
      "/api/registry": [200, { http: [{ id: "maya-glm53" }], operations: { chat: [
        { id: "qwen3.8-27b", target: "qwen3.8" },
        { id: "glm-5.3-flash-maya", target: "maya-glm53" },
      ] } }],
    });
    try {
      assert.deepEqual(await chatModels(service.base), {
        models: [{ id: "qwen3.8-27b", capabilities: ["chat"] }, { id: "glm-5.3-flash-maya", capabilities: ["chat"] }],
        httpChat: new Set(["glm-5.3-flash-maya"]),
      });
    } finally {
      await service.close();
    }

    const failing = await fakeService({ "/v1/models": [200, { data: [] }], "/api/registry": [503, { error: { message: "draining" } }] });
    try {
      await assert.rejects(chatModels(failing.base), /\/api\/registry answered HTTP 503: .*draining/);
    } finally {
      await failing.close();
    }
  });

  it("finds HTTP chat models by their public id, through each chat binding's target", () => {
    // Public ids differ from entry ids, and "maya-vl" only looks like an HTTP model.
    assert.deepEqual(
      httpChatIds({
        http: [{ id: "maya-glm53" }, { id: "strata-256k" }],
        operations: {
          chat: [
            { id: "qwen3.8-27b", target: "qwen3.8" },
            { id: "glm-5.3-flash-maya", target: "maya-glm53" },
            { id: "maya-vl", target: "judge-child" },
            { id: "strata-256k", target: "strata-256k" },
          ],
        },
      }),
      new Set(["glm-5.3-flash-maya", "strata-256k"]),
    );
  });

  it("gives HTTP chat models no :interactive entry, keeps it for other secondary models, and points at X-Priority", () => {
    const out = clientConfigs("http://127.0.0.1:8095", models, new Set(["glm-5.3-flash-maya", "unknown-http"]));
    const entries = opencodeEntries(out);
    assert.deepEqual(Object.keys(entries), [
      "qwen3.8-27b",
      "glm-5.3-flash-maya",
      "unknown-http",
      "medgemma-2-26b-a4b",
      "medgemma-2-26b-a4b:interactive",
    ]);
    assert.match(out, /# consults on glm-5.3-flash-maya, unknown-http: send X-Priority: interactive with the exact id/);

    // A primary HTTP model gets no consult entry either.
    const primary = opencodeEntries(
      clientConfigs("http://b", [models[1]!, models[0]!], new Set(["glm-5.3-flash-maya"])),
    );
    assert.deepEqual(Object.keys(primary), ["glm-5.3-flash-maya", "qwen3.8-27b", "qwen3.8-27b:interactive"]);
  });

  it("carries each model's declared context and inputs into OpenCode and pi, with modest fallbacks when undeclared", () => {
    const out = clientConfigs("http://127.0.0.1:8095", models, new Set(["glm-5.3-flash-maya", "unknown-http"]));
    assert.deepEqual(opencodeEntries(out)["glm-5.3-flash-maya"], {
      name: "glm-5.3-flash-maya",
      limit: { context: 262144, output: 16384 },
      attachment: true,
    });
    assert.deepEqual(opencodeEntries(out)["unknown-http"], {
      name: "unknown-http",
      limit: { context: 32768, output: 8192 },
      attachment: false,
    });

    const pi = JSON.parse(out.slice(out.indexOf("{\n  \"$schema\": \"https://pi.dev/schemas/models.schema.json\""), out.indexOf("\n\n# opencode:")));
    assert.deepEqual(
      pi.providers["model-service"].models.map((m: { id: string; contextWindow: number; input: string[]; reasoning: boolean }) => [
        m.id,
        m.contextWindow,
        m.input,
        m.reasoning,
      ]),
      [
        ["qwen3.8-27b", 245760, ["text", "image"], true],
        ["glm-5.3-flash-maya", 262144, ["text", "image"], false],
        ["unknown-http", 32768, ["text"], false],
        ["medgemma-2-26b-a4b", 262144, ["text", "image"], false],
      ],
    );
  });
});
