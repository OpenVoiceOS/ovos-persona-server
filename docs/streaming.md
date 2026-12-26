# Streaming
<!-- agent-hint
covers: the stream format and the stream errors of each vendor API
source: ovos_persona_server/chat.py, ovos_persona_server/ollama.py, ovos_persona_server/anthropic.py, ovos_persona_server/gemini.py, ovos_persona_server/cohere.py, ovos_persona_server/huggingface_tgi.py, ovos_persona_server/aws_bedrock.py, ovos_persona_server/persona.py
generated: no
verify: python3 docs/check_examples.py
see: api-compatibility.md
-->

This page shows what a client receives when it asks for a stream.

A persona streams sentences, not tokens.
Each chunk holds what the handler yields, usually one sentence.
The server puts a space between sentences, except after Chinese or Japanese text.

## Formats

| API | How to ask | Media type | Shape |
| :--- | :--- | :--- | :--- |
| OpenAI chat and completions | `"stream": true` | `text/event-stream` | `data:` events, then `data: [DONE]` |
| Ollama chat and generate | `"stream": true` | `application/json` | One JSON object on each line |
| Anthropic | `"stream": true` | `text/event-stream` | Named events |
| Gemini | the `streamGenerateContent` route | `text/event-stream` | `data:` events |
| Cohere | `"stream": true` | `application/json` | One JSON object on each line |
| TGI | the `/tgi/generate_stream` route, or `"stream": true` on `/tgi` | `text/event-stream` | `data:` events |
| Bedrock | the `invoke-with-response-stream` route | `application/vnd.amazon.eventstream` | Binary AWS event frames |

## OpenAI

The first chunk has the role and an empty `content`.
Each next chunk has a part of the answer in `delta.content`.
The last chunk has `finish_reason` set to `stop`, and `data: [DONE]` follows.
With `stream_options.include_usage`, the last chunk of a chat stream also has `usage`.
A stream from the [tool path](ai-agents.md#tool-calls-in-a-chat-request) has no `usage`.

A request that takes the [tool path](ai-agents.md#tool-calls-in-a-chat-request) gets its answer after the tool calls end.
The server then sends the answer in one chunk for each line, or sends the `tool_calls` of the answer.

The completion route sends `text_completion` objects with the text in `choices[0].text`.

## Ollama

Chat chunks hold the text in `message.content`.
Generate chunks hold it in `response`.
The last object has `"done": true` and `done_reason`.

## Anthropic

The events come in this order: `message_start`, `content_block_start`, one `content_block_delta` for each chunk,
`content_block_stop`, `message_delta` and `message_stop`.

## Gemini

Each event is a complete response object with one part of the text and `finishReason` set to `STOP`.

## Cohere

The chat route sends `text-generation` events and one `stream-end` event with the full response.
The generate route sends objects with `text` and `is_finished`.

## TGI

Each event has a `token` object.
The last event has `generated_text` and `details`.

## Bedrock

Each frame is a `chunk` event, which `boto3` reads with `invoke_model_with_response_stream`.
The chunk has `outputText` for every model id.
The last chunk has `completionReason`.

## Errors in a stream

The HTTP status is 200 when the stream starts.
An error after that arrives as one more item, and the stream then ends.
On the [tool path](ai-agents.md#tool-calls-in-a-chat-request), the tool calls end before the stream starts.
A failure of the chat engine therefore gets an HTTP error status.
A toolbox tool that fails causes no HTTP error. The server gives the error to the model as the tool result.
When a handler fails in the middle of its answer, the stream ends with no error item, and the server logs the failure.

| API | Error item |
| :--- | :--- |
| OpenAI chat | `error` object with `type` `persona_no_answer` or `server_error` |
| OpenAI completions | `error` object with `type` `server_error` |
| Ollama | `error` and `done_reason` `error` |
| Anthropic | `error` event |
| Gemini | `data:` object with `error` |
| Cohere | object with `finish_reason` `ERROR` |
| TGI | `data:` object with `error` |
| Bedrock | chunk with `error` |

---
[← Prev](api-compatibility.md) · [Home](index.md) · [Next →](multi-persona.md)
