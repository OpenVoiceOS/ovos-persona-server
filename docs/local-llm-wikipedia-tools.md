# A local model that answers from Wikipedia
<!-- agent-hint
covers: a worked example of server-side tool calls with llama.cpp and the Wikipedia toolbox
source: ovos_persona_server/server_tools.py, ovos_persona_server/chat.py, ovos_persona_server/tools.py
generated: no
verify: python3 docs/check_examples.py
see: ai-agents.md
-->

In this example a local model asks for a Wikipedia search, the persona server runs it, and the client gets the answer.

## What you need

- `ovos-persona-server`, which installs `ovos-openai-plugin`, the tool-capable chat engine.
- `ovos-wikipedia-plugin`, which has the `search_wikipedia` tool.
- A llama.cpp server, or another OpenAI-compatible endpoint that returns `tool_calls`.

## Steps

1. Start llama.cpp with the Jinja template engine, because `tool_calls` need it. The flag `--jinja` turns it on.

   ```bash
   docker run -d --name llamacpp -p 8101:8080 \
     -v /path/to/gguf:/models:ro \
     ghcr.io/ggml-org/llama.cpp:server \
     -m /models/<model>.gguf --host 0.0.0.0 --port 8080 --jinja -c 8192
   ```

2. Save the persona as `wiki.json`.

   ```json
   {
     "name": "wiki",
     "handlers": ["ovos-chat-openai-plugin"],
     "ovos-chat-openai-plugin": {
       "api_url": "http://localhost:8101/v1",
       "key": "unused",
       "model": "<model>",
       "system_prompt": "For a question about a person, place or event, call search_wikipedia with lang en first. Answer only from the tool result.",
       "temperature": 0.0,
       "top_p": 1.0,
       "max_tokens": 1024
     }
   }
   ```

3. Install the toolbox and start the server.

   ```bash
   uv pip install --prerelease=allow ovos-persona-server ovos-wikipedia-plugin
   ovos-persona-server --persona wiki.json
   ```

4. Ask a question.

   ```bash
   curl -s http://localhost:8337/openai/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{"model": "wiki",
          "messages": [{"role": "user", "content": "Which river does the Vasco da Gama Bridge cross?"}]}'
   ```

The client gets the answer and no tool call.
The exception is a model that still calls the tool in the [fifth round](ai-agents.md#tool-calls-in-a-chat-request).

## Why the persona sets these values

`ovos-openai-plugin` uses `temperature` 0.5, `top_p` 0.2 and `max_tokens` 300 when the persona sets none.
A small model can need other values to write a correct tool call.

The `search_wikipedia` tool takes the language as an argument, so the system prompt names it.
The chat settings are under `ovos-chat-openai-plugin`, not under the package name.

## Check that the tool ran

A good answer does not prove that the model used the tool.

- One client request makes at least two calls to the model when a tool runs, and at most five. Count them in the llama.cpp log.
- A server without `ovos-wikipedia-plugin` gives a control answer for the same question.
- `GET /utcp` lists the tools that the server loaded. An empty list means that the toolbox did not load.

The server logs `Failed to load ToolBox plugin` with the reason.

## How the loop works

The server offers the model the toolbox tools and the `tools` of the client.
When the model calls a toolbox tool, the server runs it, adds the result as a `tool` message and asks the model again.
It does this for up to 5 rounds.
See [tool calls in a chat request](ai-agents.md#tool-calls-in-a-chat-request).

---
[← Prev](ai-agents.md) · [Home](index.md) · [Next →](a2a.md)
