# ovos-persona-server documentation
<!-- agent-hint
covers: the reading order of the documentation
source: ovos_persona_server/__init__.py
generated: no
verify: python3 docs/check_examples.py
see: ../README.md
-->

One server puts your OpenVoiceOS personas behind the APIs that LLM clients already speak.
The [README](../README.md) has the install command and a quickstart.

| Page | What you get there |
| :--- | :--- |
| [Configuration](configuration.md) | Command flags, persona files, environment variables, server memory and access control |
| [API compatibility](api-compatibility.md) | Routes, request fields, error codes and legacy paths of each vendor API |
| [Streaming](streaming.md) | The stream format of each API |
| [Several personas](multi-persona.md) | One process with many personas, and how a request selects one |
| [Embeddings](embeddings.md) | The embeddings backend and the request shapes |
| [Files, vector stores and RAG](rag.md) | Upload documents, search them and give the results to a persona |
| [AI agents](ai-agents.md) | Toolbox plugins over MCP and UTCP, and tools inside a chat request |
| [Local model with Wikipedia](local-llm-wikipedia-tools.md) | A worked example of server-side tool calls with llama.cpp |
| [A2A](a2a.md) | Other agents talk to a persona |
| [Containers](custom-container.md) | Docker image, compose file and your own image |
