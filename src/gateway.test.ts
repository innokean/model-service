import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { ChatAggregate } from "./gateway.ts";

const data = (chunk: unknown) => `data: ${JSON.stringify(chunk)}`;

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
