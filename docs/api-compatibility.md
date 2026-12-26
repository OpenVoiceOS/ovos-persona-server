# API compatibility
<!-- agent-hint
covers: chat, generation, model and embedding routes of each vendor API, request fields, error codes, legacy paths
source: ovos_persona_server/chat.py, ovos_persona_server/ollama.py, ovos_persona_server/anthropic.py, ovos_persona_server/gemini.py, ovos_persona_server/cohere.py, ovos_persona_server/huggingface_tgi.py, ovos_persona_server/aws_bedrock.py, ovos_persona_server/deprecated_routers.py, ovos_persona_server/schemas/openai_chat.py, ovos_persona_server/vector_stores.py
generated: no
verify: python3 docs/check_examples.py
see: streaming.md, multi-persona.md, embeddings.md
-->

This page tells a client writer what each API of the server accepts and returns.

## Rules for all APIs

- A persona gets the messages of the request. It does not get sampling values such as `temperature` or `max_tokens`. Set those in the persona file.
- API keys and `Authorization` headers are accepted and ignored.
- With one persona, the server ignores the model name. With several, see [several personas](multi-persona.md).
- Token counts in responses are word counts or fixed values, not model tokens.
- Only the OpenAI chat route handles [tool calls](ai-agents.md#tool-calls-in-a-chat-request).
- The client libraries of the vendors work with the base URLs in the [README](../README.md#apis), for the routes on this page.
- The `show` call of the `ollama` library is an exception. It sends POST, and the server accepts only GET.

## OpenAI

| Method | Path | Purpose |
| :--- | :--- | :--- |
| POST | `/openai/v1/chat/completions` | Chat, with streaming and tools |
| POST | `/openai/v1/completions` | Text completion from `prompt` |
| GET | `/openai/v1/models` | One entry for each persona |
| POST | `/openai/v1/embeddings` | [Embeddings](embeddings.md) |

The Files and Vector Stores routes are on the [RAG page](rag.md).

The chat route reads `model`, `messages`, `stream`, `stream_options`, `tools`, `tool_choice` and `user`.
It accepts the roles `system`, `developer`, `user`, `assistant`, `tool` and `function`.
The `model` of a chat response is the persona name.

Send message `content` as a string.
A list of content parts in a message of a role other than `user` or `developer` returns HTTP 422.
A `null` content in a role other than `assistant` or `function` also returns HTTP 422.

With `stream` set to `false`, these requests return HTTP 500:

- A list of content parts in a `user` or `developer` message.
- A `null` content in an `assistant` or `function` message, unless the request takes the [tool path](ai-agents.md#tool-calls-in-a-chat-request).

With `stream` and `stream_options.include_usage`, the same contents end the stream before its last chunk and `data: [DONE]`.
The tool path does not do this.

The completion route takes a string or a list of strings in `prompt`.
A list of token numbers returns HTTP 500.

## Ollama

| Method | Path | Purpose |
| :--- | :--- | :--- |
| POST | `/ollama/api/chat` | Chat from `messages` |
| POST | `/ollama/api/generate` | Generation from `prompt` and `system` |
| GET | `/ollama/api/tags` | One entry for each persona |
| GET | `/ollama/api/show` | One entry, selected by the `model` query value |
| GET | `/ollama/api/ps` | All personas, shown as running |
| POST | `/ollama/api/pull` | Returns success and does nothing |
| POST | `/ollama/api/push` | Returns success and does nothing |
| POST | `/ollama/api/embed` | Embeddings of `input` |
| POST | `/ollama/api/embeddings` | Embedding of `prompt` |

`stream` is `false` unless the request sets it.
`chat` and `generate` require the `model` field.

## Anthropic

| Method | Path | Purpose |
| :--- | :--- | :--- |
| POST | `/anthropic/v1/messages` | Messages, with streaming |

The request needs `model` and `messages`.
`system` is a string.
`content` is a string or a list of text blocks.
The `model` of the response is the model of the request.

## Google Gemini

| Method | Path | Purpose |
| :--- | :--- | :--- |
| POST | `/gemini/v1beta/models/{model_id}:generateContent` | Generation |
| POST | `/gemini/v1beta/models/{model_id}:streamGenerateContent` | Generation as a stream |
| POST | `/gemini/v1beta/models/{model_id}:embedContent` | One embedding |
| POST | `/gemini/v1beta/models/{model_id}:batchEmbedContents` | Several embeddings |

Each route also exists under `/gemini/v1/models`.
Each item of `contents` needs a `role` of `user` or `model`, and text `parts`.
`systemInstruction` becomes a system message.

## Cohere

| Method | Path | Purpose |
| :--- | :--- | :--- |
| POST | `/cohere/v1/chat` | Chat from `message` and `chat_history` |
| POST | `/cohere/v1/generate` | Generation from `prompt` |
| POST | `/cohere/v1/embed` | Embeddings of `texts` |

The roles of `chat_history` are `USER`, `CHATBOT` and `SYSTEM`.
`preamble` becomes a system message.

## Hugging Face TGI

| Method | Path | Purpose |
| :--- | :--- | :--- |
| POST | `/tgi` | Generation. `stream` selects a stream. |
| POST | `/tgi/generate` | Generation |
| POST | `/tgi/generate_stream` | Generation as a stream |
| GET | `/tgi/info` | The default persona name and fixed values |
| GET | `/tgi/health` | Returns an empty object |
| POST | `/tgi/embed` | Embeddings of `inputs` |

The request needs a string in `inputs`.
The `parameters` object is accepted and ignored.
TGI requests have no model name, so the default persona answers them.

## AWS Bedrock

| Method | Path | Purpose |
| :--- | :--- | :--- |
| POST | `/bedrock/model/{model_id}/invoke` | Generation or embeddings |
| POST | `/bedrock/model/{model_id}/invoke-with-response-stream` | Generation as a stream |
| POST | `/bedrock/model/{model_id}/converse` | Converse |

A `model_id` that is a persona name selects that persona.
Any other id goes to the default persona.

`invoke` reads the input from the first key that the body has: `messages`, `prompt`, `inputText` or `message`.
A body with none of these keys goes to the persona as JSON text.

The id selects the response format of `invoke`.

| `model_id` contains | Response format |
| :--- | :--- |
| `anthropic.claude` | Claude message |
| `meta.llama` | `generation` |
| `amazon.titan` | `results` |
| `cohere.command` | `generations` |
| anything else | `outputText` and `generated_text` |

An id that contains `embed` makes `invoke` return [embeddings](embeddings.md).
`converse` always returns the Converse format.
The server has no `converse-stream` route.

## Errors

| Status | Cause |
| :--- | :--- |
| 400 | The `messages` list or the `prompt` of an Ollama request is empty, an OpenAI completion request has no `prompt`, or a vector store change has no fields. |
| 404 | The model name is unknown and the server has several personas, a file or vector store id is unknown, or a store does not hold the file. |
| 422 | The request body is not valid. |
| 422 | No handler of the persona gave an answer. |
| 422 | The server cannot do what `tool_choice` asks. |
| 501 | The request has `tools` and the persona has no tool-capable chat engine. |
| 501 | An embedding route has no embeddings backend. |
| 500 | Another failure, for example in a memory plugin. |
| 502 | The backend of a handler answered with an HTTP error on the OpenAI chat route. |

A handler that fails before it answers is logged, and the next handler runs.
If none answers, the status is 422 and not 500.
The 502 status comes from the tool path, where the server calls the chat engine directly.
An error before the stream starts has the status of the table.
This includes each failure of the chat engine on the tool path.
For a later error, see [errors in a stream](streaming.md#errors-in-a-stream).

## Legacy paths

The OpenAI and Ollama routes also exist without the vendor prefix.
These paths are deprecated.
The Files and Vector Stores routes have no legacy path.

| Legacy prefix | Use instead |
| :--- | :--- |
| `/v1` | `/openai/v1` |
| `/api` | `/ollama/api` |

A response from a legacy path has two more headers, and the server logs a warning.

```
Deprecation: true
Link: </openai/v1/chat/completions>; rel="successor-version"
```

---
[← Prev](configuration.md) · [Home](index.md) · [Next →](streaming.md)
