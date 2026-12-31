import { test } from "node:test";
import assert from "node:assert/strict";
import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import Adapter from "../dist/index.js";
import { mapReasoningToThinking } from "../dist/anthropic.js";

const requests = [];
let reply = { status: 200, body: {} };
globalThis.fetch = async (url, init) => {
  requests.push({
    url: String(url),
    body: JSON.parse(init.body),
    betas: new Headers(init.headers).get("anthropic-beta")?.split(",") ?? [],
  });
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

const DROP_OUTDATED_THINKING = { prefix_mismatch_behavior: "drop_block" };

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

test("complete() returns { error } when the model refuses", async () => {
  const adapter = new Adapter({ anthropicApiKey: "k" });
  const refused = { ...message, content: [], stop_reason: "refusal" };
  reply = { status: 200, body: { ...refused, stop_details: { type: "refusal", category: "cyber", explanation: "not allowed" } } };
  assert.equal((await adapter.complete("q", 1000)).error, "not allowed");
  assert.equal((await adapter.complete("q", 1000, { type: "object", properties: {} })).error, "not allowed");
  reply = { status: 200, body: refused };
  assert.equal((await adapter.complete("q", 1000)).error, "The model refused to answer");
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
  assert.deepEqual(small.thinking, { type: "adaptive", block_binding: DROP_OUTDATED_THINKING });
  assert.deepEqual(small.output_config, { effort: "low" });

  const format = { type: "json_schema", schema: { type: "object", properties: {} } };
  const merged = await lastBody(() =>
    adapter.getLangChainAgentSpec({ maxTokens: 1000, purpose: "primary" }).model.invoke("q", { outputConfig: { format } }),
  );
  assert.deepEqual(merged.output_config, { effort: "low", format });

  const big = await lastBody(() =>
    adapter.getLangChainAgentSpec({ maxTokens: 4000, purpose: "summary" }).model.invoke("q"),
  );
  assert.deepEqual(big.thinking, { type: "adaptive", display: "summarized", block_binding: DROP_OUTDATED_THINKING });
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
  assert.deepEqual(ownBody.thinking, { type: "adaptive", block_binding: DROP_OUTDATED_THINKING });
  assert.equal(ownBody.output_config, undefined);
});

const agentSpec = (options) =>
  new Adapter({ anthropicApiKey: "k", ...options }).getLangChainAgentSpec({ maxTokens: 4000, purpose: "primary" });

const inputSchema = { type: "object", properties: { resourceId: { type: "string" } }, required: ["resourceId"] };
const mcpTool = (name) => tool(async () => "ok", { name, description: `Runs ${name}.`, schema: inputSchema });

const thinks = (signature, ...toolNames) =>
  new AIMessage({
    content: [{ type: "thinking", thinking: "", signature }],
    tool_calls: toolNames.map((toolName) => ({ id: `call_${toolName}`, name: "fetch_tool_schema", args: { toolName } })),
  });
const loaded = (toolName) =>
  new ToolMessage({ name: "fetch_tool_schema", tool_call_id: `call_${toolName}`, content: "loaded" });

// the agent puts the message of a loaded tool right after the result of its fetch_tool_schema call
async function sentMessages(spec, messages) {
  const callModel = spec.middleware.reduceRight(
    (next, { wrapModelCall }) => (request) => wrapModelCall(request, next),
    (request) => spec.model.bindTools([mcpTool("fetch_tool_schema")]).invoke(request.messages, request.modelSettings),
  );
  const body = await lastBody(() => callModel({ messages }));
  assert.deepEqual(body.tools.map(({ name }) => name), ["fetch_tool_schema"]);
  return body.messages.map(({ role, content }) =>
    `${role}: ${typeof content === "string" ? content : content.map((block) => block.tool?.definition.name ?? block.tool_use_id ?? block.type).join(", ")}`,
  );
}

test("a tool loaded by the agent comes as a definition inside the conversation", async () => {
  const spec = agentSpec();
  const added = spec.midConversationToolMessage(mcpTool("aggregate"));
  await sentMessages(spec, [new HumanMessage("how many?"), thinks("s1", "aggregate"), loaded("aggregate"), added]);

  assert.deepEqual(requests[0].body.messages.at(-1), {
    role: "system",
    content: [{
      type: "tool_addition",
      tool: { type: "tool_definition", definition: { name: "aggregate", description: "Runs aggregate.", input_schema: inputSchema } },
    }],
  });
  assert.ok(requests[0].betas.includes("inline-tools-2026-09-15"));
});

test("tools loaded in one step come together, right before the next answer", async () => {
  const spec = agentSpec();
  const added = (name) => spec.midConversationToolMessage(mcpTool(name));
  const step = [
    new HumanMessage("how many?"),
    thinks("s1", "aggregate", "get_resource_data"),
    loaded("aggregate"),
    added("aggregate"),
    loaded("get_resource_data"),
    added("get_resource_data"),
    new HumanMessage("only of this year"),
  ];
  const sent = [
    "user: how many?",
    "assistant: thinking, tool_use, tool_use",
    "user: call_aggregate, call_get_resource_data",
    "user: only of this year",
    "system: aggregate, get_resource_data",
  ];

  assert.deepEqual(await sentMessages(spec, step), sent);
  // the next call only adds to it, otherwise the thinking of the previous answers is lost
  assert.deepEqual(
    await sentMessages(spec, [...step, thinks("s2", "update_record"), loaded("update_record"), added("update_record")]),
    [...sent, "assistant: thinking, tool_use", "user: call_update_record", "system: update_record"],
  );
});

test("only models that take tools inside the conversation get them there", () => {
  for (const model of ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-6", "claude-sonnet-5-6", "claude-fable-5-2", "claude-opus-5"]) {
    assert.equal(typeof agentSpec({ model }).midConversationToolMessage, "function", model);
  }
  for (const model of ["claude-sonnet-5", "claude-sonnet-4-6", "claude-haiku-4-5", "my-proxy-alias", "anthropic.claude-sonnet-5-5", "us.anthropic.claude-opus-5-6"]) {
    assert.equal(agentSpec({ model }).midConversationToolMessage, undefined, model);
  }
});

test("thinking that no longer matches the conversation is dropped instead of failing the request", async () => {
  const sentThinking = async (options) => {
    const { thinking } = await lastBody(() => agentSpec(options).model.invoke("q"));
    return { thinking, betas: requests[0].betas };
  };
  const adaptive = { type: "adaptive", display: "summarized" };

  for (const model of ["claude-sonnet-5-5", "claude-opus-5-6", "claude-fable-5-1"]) {
    assert.deepEqual(await sentThinking({ model }), {
      thinking: { ...adaptive, block_binding: DROP_OUTDATED_THINKING },
      betas: ["thinking-binding-controls-2026-08-01"],
    }, model);
  }
  for (const model of ["claude-opus-5", "claude-sonnet-4-6", "my-proxy-alias"]) {
    assert.deepEqual(await sentThinking({ model }), { thinking: adaptive, betas: [] }, model);
  }
  const sentOwn = (thinking) => sentThinking({ extraRequestBodyParameters: { thinking } });
  const own = { type: "adaptive", display: "omitted" };
  assert.deepEqual((await sentOwn(own)).thinking, { ...own, block_binding: DROP_OUTDATED_THINKING });
  const ownBinding = { ...own, block_binding: { prefix_mismatch_behavior: "error" } };
  assert.deepEqual(await sentOwn(ownBinding), { thinking: ownBinding, betas: ["thinking-binding-controls-2026-08-01"] });
  assert.deepEqual(await sentOwn({ type: "between_tools" }), { thinking: { type: "between_tools" }, betas: [] });
});
