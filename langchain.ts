import { ChatAnthropic } from "@langchain/anthropic";
import { AIMessage, SystemMessage, type BaseMessage } from "@langchain/core/messages";
import type { StructuredToolInterface } from "@langchain/core/tools";
import type { AdapterOptions } from "./types.js";
import {
  DEFAULT_MODEL,
  getApiKey,
  mapReasoningToThinking,
  tiesThinkingToConversation,
  type ReasoningEffort,
} from "./anthropic.js";

const THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01";

export type AgentModelPurpose = "primary" | "summary";

type LangChainContentBlock = Record<string, unknown> & { type?: string };

type LangChainModelCallRequest = {
  systemMessage?: { content?: unknown };
  messages?: unknown[];
  modelSettings?: Record<string, unknown>;
};

function getAgentReasoningEffort(
  purpose: AgentModelPurpose,
): ReasoningEffort {
  return purpose === "summary" ? "minimal" : "low";
}

function markSystemPromptCacheBreakpoint<T extends LangChainModelCallRequest>(
  request: T,
): T {
  const content = request.systemMessage?.content;

  if (!Array.isArray(content) || content.length === 0) {
    return request;
  }

  const blocks = content as LangChainContentBlock[];

  if (blocks[0].type !== "text" || blocks[0].cache_control) {
    return request;
  }

  return {
    ...request,
    systemMessage: {
      ...request.systemMessage,
      content: [
        { ...blocks[0], cache_control: { type: "ephemeral" } },
        ...blocks.slice(1),
      ],
    },
  };
}

function markHistoryCacheBreakpoint<T extends LangChainModelCallRequest>(
  request: T,
): T {
  // Nothing to anchor a breakpoint to, and never override an explicit setting.
  if (!request.messages?.length || request.modelSettings?.cache_control) {
    return request;
  }

  return {
    ...request,
    modelSettings: {
      ...request.modelSettings,
      // No `ttl` — Anthropic defaults to 5 minutes, refreshed on every cache hit.
      cache_control: { type: "ephemeral" },
    },
  };
}

function createAnthropicPromptCachingMiddleware() {
  return {
    name: "AnthropicPromptCachingMiddleware",
    async wrapModelCall(
      request: LangChainModelCallRequest,
      handler: (request: LangChainModelCallRequest) => unknown,
    ) {
      return handler(
        markHistoryCacheBreakpoint(markSystemPromptCacheBreakpoint(request)),
      );
    },
  };
}

/**
 * The agent adds each loaded tool right after its own fetch_tool_schema result. Claude takes the results of one step
 * only together, and a system message only right before its answer, so the tools of a step go there in one message.
 */
function groupAddedTools(messages: BaseMessage[]): BaseMessage[] {
  const grouped: BaseMessage[] = [];
  let addedTools: LangChainContentBlock[] = [];
  const addTools = () => {
    if (addedTools.length > 0) {
      grouped.push(new SystemMessage({ content: addedTools as any }));
      addedTools = [];
    }
  };

  for (const message of messages) {
    if (SystemMessage.isInstance(message)) {
      addedTools.push(...(message.content as LangChainContentBlock[]));
      continue;
    }
    if (AIMessage.isInstance(message)) {
      addTools();
    }
    grouped.push(message);
  }
  addTools();

  return grouped;
}

function createAnthropicAddedToolsMiddleware() {
  return {
    name: "AnthropicAddedToolsMiddleware",
    async wrapModelCall(
      request: LangChainModelCallRequest & { messages: BaseMessage[] },
      handler: (request: LangChainModelCallRequest) => unknown,
    ) {
      return handler({ ...request, messages: groupAddedTools(request.messages) });
    },
  };
}

export function createLangChainAgentSpec(params: {
  options: AdapterOptions;
  maxTokens: number;
  purpose: AgentModelPurpose;
}) {
  const model = params.options.model || DEFAULT_MODEL;
  const extra = params.options.extraRequestBodyParameters || {};
  const { thinking: requestedThinking, output_config, ...invocationKwargs } = {
    // A thinking setting in extraRequestBodyParameters replaces the whole reasoning mapping.
    ...(extra.thinking
      ? {}
      : mapReasoningToThinking(
          model,
          getAgentReasoningEffort(params.purpose),
          params.maxTokens,
        )),
    ...extra,
  } as Record<string, unknown>;

  // The user language, old images and the summary of a long chat still change the start of the conversation.
  // Claude then drops the thinking after the change, without this setting it can refuse the request.
  const dropsOutdatedThinking =
    tiesThinkingToConversation(model) && (!extra.thinking || (extra.thinking as { type?: string }).type === "adaptive");
  const thinking = dropsOutdatedThinking
    ? {
        type: "adaptive",
        block_binding: { prefix_mismatch_behavior: "drop_block" },
        ...(requestedThinking as object | undefined),
      }
    : requestedThinking;

  const chatModel = new ChatAnthropic({
    model,
    apiKey: getApiKey(params.options),
    maxTokens: params.maxTokens,
    ...(thinking ? { thinking } : {}),
    ...(dropsOutdatedThinking ? { betas: [THINKING_BINDING_BETA] } : {}),
    // As outputConfig, LangChain merges it with call-time outputConfig such as format; in invocationKwargs it would replace them.
    outputConfig: output_config,
    // thinking: undefined drops LangChain's default {type: "disabled"}, which Opus 5.5, Sonnet 5.5 and Fable reject.
    invocationKwargs: { ...invocationKwargs, thinking },
  } as any);
  // LangChain does not know the newest models, such as Opus 5.6, yet.
  // Amazon Bedrock (ids like anthropic.claude-opus-5-5) takes no tool definitions inside the conversation.
  const takesToolsMidConversation =
    !model.includes("anthropic.") && (chatModel.profile.midConversationTools ?? tiesThinkingToConversation(model));

  return {
    model: chatModel,
    middleware: [
      createAnthropicPromptCachingMiddleware(),
      ...(takesToolsMidConversation ? [createAnthropicAddedToolsMiddleware()] : []),
    ],
    ...(takesToolsMidConversation
      ? {
          midConversationToolMessage: (tool: StructuredToolInterface) =>
            new SystemMessage({
              content: chatModel.formatStructuredToolToAnthropic([tool])!.map((definition) => ({
                type: "tool_addition",
                tool: { type: "tool_definition", definition },
              })) as any,
            }),
        }
      : {}),
  };
}
