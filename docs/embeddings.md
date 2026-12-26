# Embeddings
<!-- agent-hint
covers: the shared embeddings backend and the embedding request shapes of each vendor API
source: ovos_persona_server/embeddings.py, ovos_persona_server/config.py, ovos_persona_server/chat.py, ovos_persona_server/aws_bedrock.py
generated: no
verify: python3 docs/check_examples.py
see: api-compatibility.md, rag.md
-->

One embeddings backend serves every embedding route of the server and the vector store search.
The routes are on the [API compatibility page](api-compatibility.md).
The Anthropic API has no embedding route.

## Set up the backend

The default plugin is `ovos-gguf-embeddings-plugin`, from the package `ovos-gguf-plugin`.
The server does not install it.

```bash
uv pip install --prerelease=allow ovos-gguf-plugin
```

The server asks that plugin for the model `all-MiniLM-L6-v2` unless `EMBEDDINGS_MODEL` names another.

`TEXT_EMBEDDINGS_PLUGIN` selects any other OVOS text embeddings plugin.
Such a plugin gets these settings.

| Plugin setting | Value |
| :--- | :--- |
| `model` | `EMBEDDINGS_MODEL`, else `OPENAI_MODEL` |
| `api_url` | `EMBEDDINGS_URL`, else `OPENAI_URL` |
| `key` | `EMBEDDINGS_KEY`, else `OPENAI_KEY` |

Set `EMBEDDINGS_MODEL` for such a plugin.
Without it the plugin gets the chat model name `llama3.1:8b`.
See [issue 169](https://github.com/OpenVoiceOS/ovos-persona-server/issues/169).

## Fallback

When the plugin does not load, the embedding routes use a handler of the default persona that has `get_embeddings`.
When there is none, the routes return HTTP 501.
The vector store routes have no fallback.
When the plugin does not load, some of them return HTTP 500.
These are the routes that create, delete or search a store, and the routes that add a file to a store or remove it.

## Client example

```python
from openai import OpenAI
from ollama import Client

openai_client = OpenAI(base_url="http://localhost:8337/openai/v1", api_key="unused")
print(len(openai_client.embeddings.create(model="default", input=["hello", "world"]).data))

ollama_client = Client(host="http://localhost:8337/ollama")
print(len(ollama_client.embed(model="default", input=["hello", "world"]).embeddings))
```

The OpenAI route refuses an empty `model`.

## Request and response shapes

| Route | Request | Response |
| :--- | :--- | :--- |
| OpenAI `embeddings` | `input`: string or list | `data[].embedding` |
| Ollama `embed` | `input`: string or list, and `model` | `embeddings` |
| Ollama `embeddings` | `prompt`: string | `embedding` |
| Cohere `embed` | `texts`: list | `embeddings` and `texts` |
| Gemini `embedContent` | `content.parts[].text` | `embedding.values` |
| Gemini `batchEmbedContents` | `requests[].content` | `embeddings[].values` |
| TGI `embed` | `inputs`: string or list | a JSON array of vectors |
| Bedrock `invoke`, Titan | `inputText` | `embedding` |
| Bedrock `invoke`, Cohere | `texts` | `embeddings` |

The OpenAI route accepts `encoding_format` set to `base64`.
It accepts `dimensions` and ignores it, so the plugin decides the vector size.
The server does not send the model name of a request to the plugin.

A Bedrock id that contains `cohere.embed` gets the Cohere response.
Other embedding ids get the Titan response, which holds the first vector only.

---
[← Prev](multi-persona.md) · [Home](index.md) · [Next →](rag.md)
