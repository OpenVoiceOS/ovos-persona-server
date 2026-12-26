# ovos-persona-server

A FastAPI server that serves OpenVoiceOS personas behind vendor LLM APIs, A2A, MCP and UTCP.

## Map

| Path | Content |
| :--- | :--- |
| `ovos_persona_server/__init__.py` | `create_persona_app`: loads personas and mounts routers |
| `ovos_persona_server/__main__.py` | command flags |
| `ovos_persona_server/config.py` | environment variables |
| `ovos_persona_server/persona.py` | persona registry, model selection, memory, `run_chat` and `run_stream` |
| `ovos_persona_server/chat.py` | OpenAI chat, completions, models and embeddings |
| `ovos_persona_server/{ollama,anthropic,gemini,cohere,huggingface_tgi,aws_bedrock}.py` | the other vendor routers |
| `ovos_persona_server/{files,vector_stores,metadata,embeddings}.py` | RAG routes, SQLite models, embeddings backend |
| `ovos_persona_server/{tools,server_tools,mcp_server,utcp}.py` | toolbox plugins, tool loop, MCP, UTCP |
| `ovos_persona_server/a2a.py` | A2A endpoint |
| `ovos_persona_tools_mcp.py` | stdio MCP command, outside the package so that stdout stays clean |
| `tests/`, `tests/e2e/` | unit tests, tests with real clients and plugins |
| `docs/`, `examples/` | documentation, runnable scripts |

## Setup and tests

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e '.[test,mcp,a2a]'
.venv/bin/python -m pytest tests --ignore=tests/e2e     # .github/workflows/build_tests.yml
ruff check .                                            # .github/workflows/lint.yml
```

`.github/workflows/e2e.yml` installs the `e2e` extra and runs `tests/e2e`.
It downloads a model, and `tests/e2e/test_e2e_docker.py` needs the docker CLI.
`license_tests.yml` and `pip_audit.yml` check the licenses and the dependencies.

## Rules

- The release workflows write `ovos_persona_server/version.py`. Do not edit it.
- `tests/e2e/test_e2e_documented_packages.py` reads `README.md` and `docs/`. Each package on an install line, and each plugin name in a persona example, must exist on PyPI. Add a plugin whose package has another name to `PLUGIN_PACKAGES` there.
- `tests/test_openai_collection_paths.py`: the files and vector store collection routes answer without a trailing slash.
- `tests/test_mcp_server.py`: `/mcp` and `/mcp/` answer with no redirect.
- `tests/test_toolbox_plugin_config.py`: a toolbox gets the persona section of its plugin name.
- `docs/check_examples.py` compares the flag, variable and route tables of the docs with the source. Run it after a change to one of them.
