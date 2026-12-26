# Containers
<!-- agent-hint
covers: the Dockerfile, the compose file, custom images and the sample persona
source: Dockerfile, docker-compose.yml, config/persona.json
generated: no
verify: python3 docs/check_examples.py
see: ai-agents.md, configuration.md
-->

This page shows how to run the server in a container and how to add plugins to the image.

## The image

The `Dockerfile` installs the package from the checkout, with the `a2a` and `mcp` extras.
It also installs `ovos-openai-plugin` and `ovos-solver-failure-plugin`.
The entry point is `ovos-persona-server --host 0.0.0.0 --port 8337`, so give it the persona flags.

## Run with Compose

```bash
docker compose up --build
```

`docker-compose.yml` mounts `./config` at `/config` and starts the server with `/config/persona.json`.
The sample `config/persona.json` sends requests to `https://llm.openvoiceos.pt/v1`, with `key` set to `none`.
Edit the file to use your own endpoint.

Uploads and vector data are inside the container unless you set `FILE_STORAGE_PATH` to a mounted directory.

## Add plugins

Build the base image from the repository.

```bash
docker build -t ovos-persona-server:local .
```

Then build your own image on top of it.
This example has a persona with no LLM and no API key.

```dockerfile
FROM ovos-persona-server:local

RUN uv pip install --system --no-cache --prerelease=allow \
        ovos-ddg-plugin \
        ovos-wikipedia-plugin \
        ovos-wordnet-plugin

COPY persona.json /app/persona.json

CMD ["--persona", "/app/persona.json"]
```

`persona.json`:

```json
{
  "name": "KnowledgeBot",
  "handlers": [
    "ovos-ddg-plugin",
    "ovos-wikipedia-plugin",
    "ovos-wordnet-plugin",
    "ovos-solver-failure-plugin"
  ]
}
```

```bash
docker build -t my-persona .
docker run -p 8337:8337 my-persona
curl -s http://localhost:8337/openai/v1/models
```

The last handler gives one of its canned lines, picked at random, when the others have no answer.

## Tools

Add `"--mcp"` to the `command` list of `docker-compose.yml` to serve MCP.
The image installs no toolbox package on its own, so add the ones that you need as above.
A stdio MCP toolbox runs its command inside the container, so the image must have that command.

---
[← Prev](a2a.md) · [Home](index.md)
