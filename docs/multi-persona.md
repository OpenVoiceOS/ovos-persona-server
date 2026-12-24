# Serving several personas from one process
<!-- agent-hint
covers: persona loading order, the default persona, model selection in each API, memory keys
source: ovos_persona_server/__init__.py, ovos_persona_server/__main__.py, ovos_persona_server/persona.py, ovos_persona_server/aws_bedrock.py, ovos_persona_server/huggingface_tgi.py
generated: no
verify: python3 docs/check_examples.py
see: configuration.md
-->

One process can serve many personas, and each request selects one with the model name.

A persona `name` is its model id.
The model name selects a persona, and the server does not send it to the LLM behind the persona.
To change the LLM, edit the persona file.

## Start

```bash
ovos-persona-server --persona assistant.json --persona kb.json

ovos-persona-server --personas-dir ~/personas --default-persona assistant
```

`--persona` files load first, in the order you give them.
The files of `--personas-dir` follow, sorted by name.
The default persona is the one that `--default-persona` names, else the first one loaded.
The server does not start when two personas have the same name, or when the default name is unknown.

## List the personas

```bash
curl -s http://localhost:8337/openai/v1/models
curl -s http://localhost:8337/ollama/api/tags
```

## Select a persona

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8337/openai/v1", api_key="unused")
client.chat.completions.create(model="kb",
                               messages=[{"role": "user", "content": "hello"}])
```

An unknown name returns HTTP 404.

```json
{
  "error": {
    "message": "The model `gpt-4` does not exist. Available models: assistant, kb",
    "type": "invalid_request_error",
    "param": "model",
    "code": "model_not_found"
  }
}
```

With one persona, the server ignores the model name.
A client that sends a vendor model name still gets an answer.

## Selection in each API

| API | Selector | Unknown name |
| :--- | :--- | :--- |
| OpenAI chat and completions | `model` in the body | 404 |
| Ollama | `model` in the body, or `?model=` on `show` | 404 |
| Anthropic | `model` in the body | 404 |
| Gemini generation | the model in the path | 404 |
| Cohere chat and generate | `model` in the body, which is optional | 404 |
| AWS Bedrock | the model id in the path | default persona |
| TGI | none | default persona |
| A2A | one endpoint for each persona at `/a2a/<name>` | 404 |

Embeddings do not depend on the persona.
All personas share one [embeddings backend](embeddings.md).

## Memory for each user

With `CHAT_MEMORY=transparent`, the server keeps the history of each caller.
The OpenAI `user` field selects the caller, and `model` selects the persona.
Each pair of user and persona has its own history.

```bash
CHAT_MEMORY=transparent ovos-persona-server --personas-dir ~/personas
```

```bash
curl -s http://localhost:8337/openai/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "assistant", "user": "alice",
       "messages": [{"role": "user", "content": "My cat is called Pixel."}]}'
```

The server does not check the `user` value.
See [server memory](configuration.md#server-memory).
For memory plugins that survive a restart, see
[set up persona memory](https://github.com/OpenVoiceOS/ovos-memory-plugins/blob/dev/docs/set-up-memory.md).

## Isolation

Each persona is a separate object with its own handlers and its own memory plugin.
A memory plugin can share storage between personas.
The server therefore gives it the key `<persona name>::<user>` when there are several personas.
With one persona the key is the user alone.

---
[← Prev](streaming.md) · [Home](index.md) · [Next →](embeddings.md)
