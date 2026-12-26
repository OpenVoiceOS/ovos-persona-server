# Files, vector stores and RAG
<!-- agent-hint
covers: OpenAI Files and Vector Stores routes, their limits, and the RAG memory plugin
source: ovos_persona_server/files.py, ovos_persona_server/vector_stores.py, ovos_persona_server/metadata.py, ovos_persona_server/config.py, examples/
generated: no
verify: python3 docs/check_examples.py
see: embeddings.md, configuration.md
-->

This page shows how to upload documents, search them by meaning and give the results to a persona.

The routes follow the OpenAI Files and Vector Stores APIs, so the `openai` library can call them.

## Start

The search needs an [embeddings plugin](embeddings.md) and a vector database plugin.
You select both.

```bash
uv pip install --prerelease=allow ovos-persona-server ovos-gguf-plugin ovos-chromadb-embeddings-plugin

ovos-persona-server --persona examples/persona_rag.json
```

Set `api_url` and `model` in [`examples/persona_rag.json`](../examples/persona_rag.json) to your own endpoint first.

`EMBEDDINGS_DB_PLUGIN` selects another database plugin, such as `ovos-qdrant-embeddings-plugin`.
`FILE_STORAGE_PATH` sets where the data goes.

## Search your documents

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8337/openai/v1", api_key="unused")

f = client.files.create(file=("cats.txt", b"cats are fluffy animals that sit on mats."),
                        purpose="assistants")
store = client.vector_stores.create(name="kb")
client.vector_stores.files.create(vector_store_id=store.id, file_id=f.id)

hits = client.vector_stores.search(vector_store_id=store.id, query="fluffy animal",
                                   max_num_results=3)
for hit in hits.data:
    print(hit.score, hit.file_id)
```

[`examples/rag_files_vector_stores.py`](../examples/rag_files_vector_stores.py) does this with three documents.

## Routes

| Method | Path | Purpose |
| :--- | :--- | :--- |
| POST | `/openai/v1/files` | Upload a file as multipart data |
| GET | `/openai/v1/files` | List files |
| GET | `/openai/v1/files/{file_id}` | Read file data |
| GET | `/openai/v1/files/{file_id}/content` | Download the content |
| DELETE | `/openai/v1/files/{file_id}` | Delete a file |
| POST | `/openai/v1/vector_stores` | Create a store |
| GET | `/openai/v1/vector_stores` | List stores |
| GET | `/openai/v1/vector_stores/{vector_store_id}` | Read a store |
| POST | `/openai/v1/vector_stores/{vector_store_id}` | Change name, metadata or expiry |
| DELETE | `/openai/v1/vector_stores/{vector_store_id}` | Delete a store |
| POST | `/openai/v1/vector_stores/{vector_store_id}/files` | Add a file to a store |
| GET | `/openai/v1/vector_stores/{vector_store_id}/files` | List the files of a store |
| GET | `/openai/v1/vector_stores/{vector_store_id}/files/{file_id}` | Read one file of a store |
| DELETE | `/openai/v1/vector_stores/{vector_store_id}/files/{file_id}` | Remove a file from a store |
| POST | `/openai/v1/vector_stores/{vector_store_id}/search` | Search a store |

## Files

- An upload with the same content and `purpose` as a stored file returns the stored file.
- `purpose` is one of the OpenAI purpose values, such as `assistants` or `user_data`.

## Stores

- Always send `name` in a create request. Without it, the server saves the store and returns HTTP 500. The route that lists the stores then returns HTTP 500 too. A change request that sets `name` to `null` has the same result. See [issue 170](https://github.com/OpenVoiceOS/ovos-persona-server/issues/170).
- A create request ignores `file_ids`. Add each file with the files route of the store.
- The server stores `expires_after` but does not delete an expired store. The object needs `anchor` and `minutes`. The OpenAI form, with `days`, returns HTTP 422.
- Adding a file is synchronous. The response arrives when the file is indexed.
- The file must be UTF-8 text. Other content returns HTTP 500, and the file gets the status `failed`.
- The server cuts a file into chunks of 800 characters with an overlap of 400 characters. It stores `chunking_strategy` and does not apply it.
- Adding the same file again returns the first entry.
- Removing a file that has chunks from a store returns HTTP 500. See [issue 170](https://github.com/OpenVoiceOS/ovos-persona-server/issues/170).
- A delete of a store that has files returns HTTP 500. A delete of a file that is in a store does the same. See [issue 170](https://github.com/OpenVoiceOS/ovos-persona-server/issues/170).
- The failed delete of a store still removes the vector collection of that store.

## Search

- `query` is required and is one string. A list of strings returns HTTP 422. `max_num_results` is 20 unless you set it, and 50 is the limit.
- The server does not apply `filters`, `ranking_options` or `rewrite_query`. Do not send `filters`: a filter in the OpenAI format returns HTTP 422. The ranker names `none` and `default-2024-11-15` also return HTTP 422.
- The server does not rerank the results. See [issue 168](https://github.com/OpenVoiceOS/ovos-persona-server/issues/168).
- `score` is the number that the database plugin returns. The default plugin returns a distance, so a lower number is a better match. See [issue 167](https://github.com/OpenVoiceOS/ovos-persona-server/issues/167).

## Give the results to a persona

[`ovos-openai-plugin`](https://github.com/OpenVoiceOS/ovos-openai-plugin) has the memory plugin `ovos-openai-rag-memory-plugin`.
It searches a store for each question and adds the passages to the conversation.

```json
{
  "name": "kb-assistant",
  "handlers": ["ovos-chat-openai-plugin"],
  "ovos-chat-openai-plugin": {
    "api_url": "http://localhost:11434/v1",
    "key": "sk-none",
    "model": "<model name>",
    "allow_system_prompts": true
  },
  "memory_module": "ovos-openai-rag-memory-plugin",
  "ovos-openai-rag-memory-plugin": {
    "api_url": "http://vector-host:8337/openai/v1",
    "vector_store_id": "vs_...",
    "retrieval": {"max_num_results": 5}
  }
}
```

- A persona server applies `memory_module` only with `CHAT_MEMORY=transparent`. See [server memory](configuration.md#server-memory).
- `api_url` must name another server process. A request to the same process does not complete.
- The passages arrive as a system message, so set `allow_system_prompts` to `true`.
- Do not set `retrieval.min_score` with the default database. It removes the best matches, because the score is a distance.

[`examples/rag_memory_plugin.py`](../examples/rag_memory_plugin.py) runs the persona in the script and the store on the server.

---
[← Prev](embeddings.md) · [Home](index.md) · [Next →](ai-agents.md)
