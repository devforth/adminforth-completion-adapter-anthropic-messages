import { test } from "node:test";
import assert from "node:assert/strict";
import Adapter from "../dist/index.js";
import { mapReasoningToThinking } from "../dist/anthropic.js";

const requests = [];
let reply = { status: 200, body: {} };
globalThis.fetch = async (url, init) => {
  requests.push({ url: String(url), body: JSON.parse(init.body) });
  return new Response(JSON.stringify(reply.body), {
    status: reply.status,
    headers: { "content-type": "application/json" },
  });
};

const message = {
  id: "msg_1",
  type: "message",
  role: "assistant",
  model: "x",
  content: [{ type: "text", text: "hi" }],
  stop_reason: "end_turn",
  usage: { input_tokens: 1, output_tokens: 1 },
};

async function lastBody(call, body = message) {
  requests.length = 0;
  reply = { status: 200, body };
  const result = await call();
  assert.equal(requests.length, 1);
  assert.equal(result.error, undefined);
  return requests[0].body;
}

test("reasoning mapping per model", () => {
  const adaptive = (effort) => ({
    thinking: { type: "adaptive", display: "summarized" },
    output_config: { effort },
  });
  const lowest = { output_config: { effort: "low" } };
  assert.deepEqual(mapReasoningToThinking("claude-sonnet-5-5", "low", 1000), lowest);
  assert.deepEqual(mapReasoningToThinking("claude-sonnet-5-5", "none", 4000), lowest);
  assert.deepEqual(mapReasoningToThinking("claude-sonnet-5-5", "low", 4000), adaptive("low"));
  assert.deepEqual(mapReasoningToThinking("claude-sonnet-5-5", "minimal", 4000), adaptive("low"));
  assert.deepEqual(mapReasoningToThinking("claude-opus-4-8", "none", 4000), {});
  assert.deepEqual(mapReasoningToThinking("claude-haiku-4-5", "low", 1000), {});
  assert.deepEqual(mapReasoningToThinking("claude-opus-4-7", "xhigh", 4000), adaptive("xhigh"));
  assert.deepEqual(mapReasoningToThinking("anthropic/claude-opus-4.7", "xhigh", 4000), adaptive("xhigh"));
  assert.deepEqual(mapReasoningToThinking("claude-sonnet-4-6", "xhigh", 4000), adaptive("high"));
  assert.deepEqual(mapReasoningToThinking("my-proxy-alias", "high", 4000), adaptive("high"));
  assert.deepEqual(mapReasoningToThinking("my-proxy-alias", "none", 50), {});
  for (const model of [
    "claude-haiku-4-5",
    "claude-sonnet-4-5-20250929",
    "claude-opus-4-5@20251101",
    "anthropic.claude-opus-4-1-20250805-v1:0",
    "claude-sonnet-4-20250514",
    "claude-3-7-sonnet-20250219",
  ]) {
    assert.deepEqual(
      mapReasoningToThinking(model, "low", 4000),
      { thinking: { type: "enabled", budget_tokens: 1400 } },
      model,
    );
  }
});

test("complete() sends the default model with adaptive thinking", async () => {
  const adapter = new Adapter({ anthropicApiKey: "k" });
  const small = await lastBody(() => adapter.complete("q", 50));
  assert.equal(small.model, "claude-sonnet-5-5");
  assert.equal(small.thinking, undefined);
  assert.deepEqual(small.output_config, { effort: "low" });

  const big = await lastBody(() => adapter.complete("q", 4000, undefined, "medium"));
  assert.deepEqual(big.thinking, { type: "adaptive", display: "summarized" });
  assert.deepEqual(big.output_config, { effort: "medium" });

  const own = new Adapter({ anthropicApiKey: "k", extraRequestBodyParameters: { thinking: { type: "adaptive" } } });
  const ownBody = await lastBody(() => own.complete("q", 4000, undefined, "xhigh"));
  assert.deepEqual(ownBody.thinking, { type: "adaptive" });
  assert.equal(ownBody.output_config, undefined);
});

test("structured output keeps the effort next to the format", async () => {
  const adapter = new Adapter({ anthropicApiKey: "k" });
  const schema = { type: "object", properties: { a: { type: "string" } }, required: ["a"], additionalProperties: false };
  const json = { ...message, content: [{ type: "text", text: '{"a":"x"}' }] };
  const body = await lastBody(() => adapter.complete("q", 4000, schema, "high"), json);
  assert.equal(body.output_config.effort, "high");
  assert.equal(body.output_config.format.type, "json_schema");
});

test("complete() reports cache writes apart from uncached input", async () => {
  reply = {
    status: 200,
    body: { ...message, usage: { input_tokens: 100, cache_read_input_tokens: 600, cache_creation_input_tokens: 300, output_tokens: 50 } },
  };
  const result = await new Adapter({ anthropicApiKey: "k" }).complete("q", 50);
  assert.deepEqual(result.used_tokens, { input_uncached: 100, input_cached: 600, input_cache_write: 300, output: 50 });
});

test("complete() returns { error } on an API error", async () => {
  const adapter = new Adapter({ anthropicApiKey: "k" });
  reply = { status: 400, body: { type: "error", error: { type: "invalid_request_error", message: "bad thinking" } } };
  for (const call of [
    () => adapter.complete("q", 1000),
    () => adapter.complete("q", 1000, undefined, "low", () => {}),
    () => adapter.complete("q", 1000, { type: "object", properties: {} }),
  ]) {
    const result = await call();
    assert.match(result.error, /bad thinking/);
  }
});

test("LangChain agent spec never sends thinking disabled", async () => {
  const adapter = new Adapter({ anthropicApiKey: "k" });
  const small = await lastBody(() =>
    adapter.getLangChainAgentSpec({ maxTokens: 1000, purpose: "primary" }).model.invoke("q"),
  );
  assert.equal(small.model, "claude-sonnet-5-5");
  assert.equal("thinking" in small, false);
  assert.deepEqual(small.output_config, { effort: "low" });

  const format = { type: "json_schema", schema: { type: "object", properties: {} } };
  const merged = await lastBody(() =>
    adapter.getLangChainAgentSpec({ maxTokens: 1000, purpose: "primary" }).model.invoke("q", { outputConfig: { format } }),
  );
  assert.deepEqual(merged.output_config, { effort: "low", format });

  const big = await lastBody(() =>
    adapter.getLangChainAgentSpec({ maxTokens: 4000, purpose: "summary" }).model.invoke("q"),
  );
  assert.deepEqual(big.thinking, { type: "adaptive", display: "summarized" });
  assert.deepEqual(big.output_config, { effort: "low" });

  const legacy = new Adapter({ anthropicApiKey: "k", model: "claude-haiku-4-5" });
  const old = await lastBody(() =>
    legacy.getLangChainAgentSpec({ maxTokens: 4000, purpose: "primary" }).model.invoke("q"),
  );
  assert.deepEqual(old.thinking, { type: "enabled", budget_tokens: 1400 });
  assert.equal(old.output_config, undefined);

  const own = new Adapter({ anthropicApiKey: "k", extraRequestBodyParameters: { thinking: { type: "adaptive" } } });
  const ownBody = await lastBody(() =>
    own.getLangChainAgentSpec({ maxTokens: 4000, purpose: "primary" }).model.invoke("q"),
  );
  assert.deepEqual(ownBody.thinking, { type: "adaptive" });
  assert.equal(ownBody.output_config, undefined);
});
