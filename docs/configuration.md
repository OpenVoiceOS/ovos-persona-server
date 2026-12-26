# Configuration
<!-- agent-hint
covers: command flags, persona file keys, environment variables, system prompt strategy, server memory, access control
source: ovos_persona_server/__main__.py, ovos_persona_server/config.py, ovos_persona_server/system_prompt.py, ovos_persona_server/persona.py, ovos_persona_server/__init__.py, ovos_persona_server/chat.py
generated: no
verify: python3 docs/check_examples.py
see: multi-persona.md, api-compatibility.md
-->

This page lists what you can set on the server: flags, persona files and environment variables.

## Command

`ovos-persona-server` starts the server.
`python -m ovos_persona_server` does the same.

| Flag | Default | Effect |
| :--- | :--- | :--- |
| `--persona` | none | A persona JSON file. Repeat the flag to serve several personas. |
| `--personas-dir` | none | Load every `*.json` file in the directory, sorted by file name. |
| `--default-persona` | the first persona | The persona that answers a request with no model. |
| `--host` | `0.0.0.0` | The address to bind. |
| `--port` | `8337` | The port to bind. |
| `--a2a-base-url` | none | Turn on the [A2A endpoint](a2a.md) and set its public URL. |
| `--mcp` | off | Mount the [MCP server](ai-agents.md) at `/mcp`. |

The server logs at debug level.

## Persona files

```json
{
  "name": "assistant",
  "description": "General assistant",
  "handlers": ["ovos-chat-openai-plugin", "ovos-solver-failure-plugin"],
  "ovos-chat-openai-plugin": {
    "api_url": "http://localhost:11434/v1",
    "key": "sk-none",
    "model": "<model name>",
    "system_prompt": "You are a helpful assistant."
  }
}
```

| Key | Effect |
| :--- | :--- |
| `name` | The model id of the persona in every API. Without it, the id is the file name with its extension, or `persona` for the file of `PERSONA_PATH`. |
| `handlers` | The handler plugins, in the order they run. The server also accepts the key `solvers`. |
| a plugin name | The settings of that plugin. |
| `description` | The text of the A2A agent card. |
| `memory_module` | The memory plugin. The server applies it only with [server memory](#server-memory). |
| `system_prompt_strategy` | What the server does with a [client system message](#client-system-messages). |

The names in `handlers` are plugin names, and a package name can be different.
`ovos-chat-openai-plugin` comes from the package `ovos-openai-plugin`.

The server does not start when a persona names no handler, or names a plugin that is not installed.

## Start without a persona file

With no `--persona` and no `--personas-dir`, the server reads the file that `PERSONA_PATH` names.
Without `PERSONA_PATH` it builds one persona from environment variables.

Set `SOLVER_PLUGIN` for this case.
Its default names `ovos-solver-openai-plugin`, which the dependencies of the server do not install.

```bash
SOLVER_PLUGIN=ovos-chat-openai-plugin \
LLM_URL=http://localhost:11434/v1 \
LLM_MODEL="<model name>" \
ovos-persona-server
```

The persona name is `OpenVoiceOS`, or the value of `PERSONA_NAME`.
Set `LLM_URL` or `OPENAI_URL`.
Without one of them the persona sends requests to the public address `https://llama.smartgic.io/v1`.

## Environment variables

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `PERSONA_PATH` | none | Persona file when no persona flag is given. |
| `CHAT_MEMORY` | `off` | `transparent` turns on [server memory](#server-memory). |
| `PERSONA_SYSTEM_PROMPT_STRATEGY` | `ignore` | Strategy for [client system messages](#client-system-messages). |
| `PERSONA_NAME` | `OpenVoiceOS` | Name of the persona built from the environment. |
| `SOLVER_PLUGIN` | `ovos-solver-openai-plugin` | Handler of the persona built from the environment. |
| `LLM_URL` | `OPENAI_URL` | `api_url` of that handler. |
| `LLM_KEY` | `OPENAI_KEY` | `key` of that handler. |
| `LLM_MODEL` | `OPENAI_MODEL` | `model` of that handler. |
| `LLM_SYSTEM_PROMPT` | `you are a voice assistant` | `system_prompt` of that handler. |
| `OPENAI_URL` | `https://llama.smartgic.io/v1` | Fallback address. |
| `OPENAI_KEY` | `sk-xxx` | Fallback key. |
| `OPENAI_MODEL` | `llama3.1:8b` | Fallback model. |
| `TEXT_EMBEDDINGS_PLUGIN` | `ovos-gguf-embeddings-plugin` | [Embeddings](embeddings.md) plugin. |
| `EMBEDDINGS_MODEL` | none | Model of the embeddings plugin. |
| `EMBEDDINGS_URL` | none | Address for a plugin other than the default one. |
| `EMBEDDINGS_KEY` | none | Key for a plugin other than the default one. |
| `EMBEDDINGS_LLAMACPP_N_GPU_LAYERS` | none | GPU layers of the default plugin. |
| `EMBEDDINGS_VERBOSE` | none | `true` makes the default plugin verbose. |
| `EMBEDDINGS_DB_PLUGIN` | `ovos-chromadb-embeddings-plugin` | [Vector database](rag.md) plugin. |
| `FILE_STORAGE_PATH` | `~/.cache/ovos-persona-server/files` | Directory of uploads, the SQLite database and the vector database. |
| `FILE_STORAGE_STRATEGY` | `disk` | Where upload content goes: `disk`, `database` or `both`. |

The server also reads the variables below, but no code uses their values.
See [issue 168](https://github.com/OpenVoiceOS/ovos-persona-server/issues/168) and
[issue 169](https://github.com/OpenVoiceOS/ovos-persona-server/issues/169).

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `IMAGE_EMBEDDINGS_PLUGIN` | none | No effect. |
| `SUMMARIZER_PLUGIN` | `ovos-summarizer-openai-plugin` | No effect. |
| `SUMMARIZER_URL` | none | No effect. |
| `SUMMARIZER_KEY` | none | No effect. |
| `SUMMARIZER_MODEL` | none | No effect. |
| `SUMMARIZER_PROMPT` | none | No effect. |
| `RERANKER_PLUGIN` | `ovos-flashrank-reranker-plugin` | No effect. |
| `RERANKER_MODEL` | `ms-marco-MultiBERT-L-12` | No effect. |

## Client system messages

The strategy acts on the OpenAI chat route only: `/openai/v1/chat/completions` and its `/v1` alias.
The `system_prompt_strategy` key of the persona wins over the environment variable.
An unknown value means `ignore`.

| Strategy | System message that the server gives to the handlers |
| :--- | :--- |
| `ignore` | The persona prompt. Client system messages are dropped. |
| `replace` | The client system messages, or the persona prompt when the client sends none. |
| `append` | The persona prompt, a blank line, then the client system messages. |

The persona prompt is the `system_prompt` of the first handler.
The handler then applies its own rules.
`ovos-chat-openai-plugin` has the setting `allow_system_prompts`, which is `false` by default.

- With `false`, the plugin drops every system message and uses its own `system_prompt`. `replace` and `append` then have no effect.
- With `true`, the plugin puts its own `system_prompt` in front of the system message of the server. With `ignore` and `append`, the model gets the persona prompt twice. `replace` does the same when the client sends no system message.

## Server memory

`CHAT_MEMORY` selects who keeps the conversation.

| Value | Behaviour |
| :--- | :--- |
| `off` | The client sends the whole conversation. The server applies no memory. |
| `transparent` | The server reads only the last user message. The memory plugin of the persona supplies the history. The server records each exchange. |

Any other value means `off`.
With `transparent`, the system messages of the client do not reach the persona.
`ovos-persona` gives each persona a short-term memory unless `memory_module` names another plugin.

A chat request is an exception when it takes the [tool path](ai-agents.md#tool-calls-in-a-chat-request) and holds a message with the role `tool`.
The server gives the messages of that request to the engine, adds no history and does not record the exchange.
The [strategy for client system messages](#client-system-messages) applies as usual.
Send the whole conversation in that request.

The server also does not record an answer that has `tool_calls`, such as a [call of a client tool](ai-agents.md#tool-calls-in-a-chat-request).
The history then holds neither the question nor the final answer of that exchange.

The conversation key comes from the request.

- The OpenAI routes use the `user` field.
- The A2A endpoint uses the `contextId`.
- The other APIs, and an OpenAI request with no `user`, share one conversation named `default`.

With several personas, the server adds the persona name to the key.
The server does not check the `user` value, so any client can name any user.
Use `transparent` only for one user or for users who trust each other.

The `user` value and the A2A `contextId` also reach a handler as the session id, in both modes.
A handler that keeps its own conversation uses it.

## Access control

- The server has no authentication. It accepts and ignores API keys and `Authorization` headers.
- It binds `0.0.0.0` unless you set `--host`.
- It allows every CORS origin.

For local use, start it with `--host 127.0.0.1`.
For other machines, put a reverse proxy with TLS and authentication in front of it.

## Requests run one at a time

The vendor API routes call the persona in the event loop of the server.
While one handler works, the other requests wait.
The A2A endpoint runs the persona in a worker thread.

A handler or a memory plugin must not send a request back to the same server process.
The chat request then does not complete.

## Use from Python

```python
from ovos_persona_server import create_persona_app

app = create_persona_app(
    ["assistant.json", "kb.json"],
    default_persona="assistant",
    a2a_base_url="http://localhost:8337/a2a",
    enable_mcp=True,
)
```

`create_persona_app` also takes `personas_dir`.
It returns a FastAPI application that any ASGI server can run.
The `a2a_base_url` argument needs the `a2a` extra, and `enable_mcp` needs the `mcp` extra.

---
[← Prev](index.md) · [Home](index.md) · [Next →](api-compatibility.md)
