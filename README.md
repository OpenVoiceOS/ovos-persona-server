# ovos-persona-server
<!-- agent-hint
covers: what the server does, install, quickstart, the APIs it serves, links into docs/
source: ovos_persona_server/__init__.py, ovos_persona_server/__main__.py, ovos_persona_server/persona.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This HTTP server publishes [OpenVoiceOS](https://openvoiceos.org) personas behind the APIs of common LLM vendors.
A client that speaks the OpenAI, Ollama, Anthropic, Gemini, Cohere, Hugging Face TGI or AWS Bedrock API can talk to a persona.
An A2A agent can talk to it too.

A persona is a JSON file that names a chain of handler plugins.
The handlers run in order until one of them answers.
A handler can be an LLM engine or a retrieval plugin such as Wikipedia.
The [personas page of the manual](https://openvoiceos.github.io/beta-technical-manual/personas/) describes the persona file.

## Install

```bash
uv pip install --prerelease=allow ovos-persona-server
```

These pages describe features that the prereleases on PyPI have and the stable release does not, so allow prereleases.

## Quickstart

Save this file as `assistant.json`.
Set `api_url` and `model` for your OpenAI-compatible endpoint.

```json
{
  "name": "assistant",
  "handlers": ["ovos-chat-openai-plugin"],
  "ovos-chat-openai-plugin": {
    "api_url": "http://localhost:11434/v1",
    "key": "sk-none",
    "model": "<model name>"
  }
}
```

The package of `ovos-chat-openai-plugin` is a dependency of the server.
Start the server.

```bash
ovos-persona-server --persona assistant.json
```

It listens on `0.0.0.0:8337`.
Ask for the model list and send a chat request.

```bash
curl -s http://localhost:8337/openai/v1/models

curl -s http://localhost:8337/openai/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "assistant", "messages": [{"role": "user", "content": "hello"}]}'
```

The first command returns one entry for each persona.
The `id` of the entry is the persona name, and `owned_by` is `ovos`.

The server has no authentication.
Read [access control](docs/configuration.md#access-control) before you open the port to a network.

## APIs

Give your client the base URL of its API.

| API | Base URL |
| :--- | :--- |
| OpenAI | `http://localhost:8337/openai/v1` |
| Ollama | `http://localhost:8337/ollama` |
| Anthropic | `http://localhost:8337/anthropic` |
| Google Gemini | `http://localhost:8337/gemini` |
| Cohere | `http://localhost:8337/cohere` |
| Hugging Face TGI | `http://localhost:8337/tgi` |
| AWS Bedrock | `http://localhost:8337/bedrock` |
| A2A | `http://localhost:8337/a2a` |

The server also serves the OpenAI Files and Vector Stores APIs, and one embeddings backend for every vendor API that has embeddings.
FastAPI serves an interactive route list at `http://localhost:8337/docs`.

## A2A endpoint

Install the `a2a` extra and give the public URL of the endpoint.

```bash
uv pip install --prerelease=allow 'ovos-persona-server[a2a]'
ovos-persona-server --persona assistant.json --a2a-base-url http://localhost:8337/a2a
```

See [A2A](docs/a2a.md).

## AI agent integration

Each installed toolbox plugin gives the server tools.
The server publishes them over UTCP at `/utcp`, and over MCP with the `mcp` extra.
A persona with a tool-capable chat engine can also call them.

```bash
uv pip install --prerelease=allow 'ovos-persona-server[mcp]' ovos-wikipedia-plugin
ovos-persona-server --persona assistant.json --mcp
```

See [AI agents](docs/ai-agents.md).

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Documentation index](docs/index.md) | All pages in reading order |
| [Configuration](docs/configuration.md) | Command flags, persona files and environment variables |
| [API compatibility](docs/api-compatibility.md) | Routes and behaviour of each vendor API |
| [Persona Server in the OVOS manual](https://openvoiceos.github.io/beta-technical-manual/persona-server/) | The server in the OpenVoiceOS technical manual |

## Credits

[TigreGótico](https://tigregotico.pt) develops this server for [OpenVoiceOS](https://openvoiceos.org).

[![NGI0 Commons Fund](./ngi.png)](https://nlnet.nl/project/OpenVoiceOS)

This project was funded through the [NGI0 Commons Fund](https://nlnet.nl/commonsfund),
a fund established by [NLnet](https://nlnet.nl) with financial support from the
European Commission's [Next Generation Internet](https://ngi.eu) programme, under
the aegis of [DG Communications Networks, Content and Technology](https://commission.europa.eu/about-european-commission/departments-and-executive-agencies/communications-networks-content-and-technology_en)
under grant agreement No [101135429](https://cordis.europa.eu/project/id/101135429).

## License

[Apache-2.0](LICENSE)
