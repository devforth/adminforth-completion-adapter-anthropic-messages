# @adminforth/completion-adapter-anthropic-messages

<img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /> <img src="https://woodpecker.devforth.io/api/badges/3848/status.svg" alt="Build Status" /> <a href="https://www.npmjs.com/package/@adminforth/completion-adapter-anthropic-messages"><img src="https://img.shields.io/npm/dm/@adminforth/completion-adapter-anthropic-messages" alt="npm downloads" /></a> <a href="https://www.npmjs.com/package/@adminforth/completion-adapter-anthropic-messages"><img src="https://img.shields.io/npm/v/@adminforth/completion-adapter-anthropic-messages" alt="npm version" /></a>

[![Ask AI](https://tluma.ai/badge)](https://tluma.ai/ask-ai/devforth/adminforth)

AdminForth completion adapter for the Anthropic Messages API.

## Installation

```bash
pnpm i @adminforth/completion-adapter-anthropic-messages
```

## Usage

```ts
import CompletionAdapterAntropicMessages from "@adminforth/completion-adapter-anthropic-messages";

const adapter = new CompletionAdapterAntropicMessages({
	anthropicApiKey: process.env.ANTHROPIC_API_KEY as string,
	model: "claude-sonnet-4-6",
	extraRequestBodyParameters: {
		// Turn extended thinking off. Leave it out for models that always think (Claude Opus 5.5, Sonnet 5.5, Fable 5 and Mythos 5.2).
		thinking: { type: "disabled" },
	},
});
```

`extraRequestBodyParameters` must not contain `temperature`, `top_p` or `top_k`. The adapter uses Anthropic API version `2026-10-21`, which returns a 400 error for these parameters on every model (see the [migration guide](https://platform.claude.com/docs/en/api/migration-2026-10-21#sampling-parameters)).

The adapter supports:

- regular text completion
- JSON Schema structured output via the Messages parse helper
- tool calls
- streaming output chunks
- extended thinking when the token budget allows it

## Related links

- [AdminForth website](https://adminforth.dev)
- [npm package](https://www.npmjs.com/package/@adminforth/completion-adapter-anthropic-messages)
- [All completion adapters](https://adminforth.dev/docs/tutorial/Adapters/ai-completion-adapters/)
- [All AdminForth adapters](https://adminforth.dev/docs/tutorial/ListOfAdapters/)
- [Built by DevForth](https://devforth.io)
