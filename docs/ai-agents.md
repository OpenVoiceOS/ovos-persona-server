# Use ovos-persona-server with AI agents (MCP and UTCP)
<!-- agent-hint
covers: toolbox plugins, the MCP server, the UTCP routes, tool calls inside a chat request, client setup
source: ovos_persona_server/tools.py, ovos_persona_server/mcp_server.py, ovos_persona_server/utcp.py, ovos_persona_server/server_tools.py, ovos_persona_server/chat.py, ovos_persona_tools_mcp.py
generated: no
verify: python3 docs/check_examples.py
see: a2a.md, local-llm-wikipedia-tools.md
-->

This page shows how to give toolbox tools to other agents, and to the model behind a persona.

A toolbox is a plugin of the entry point group `opm.agents.toolbox`.
The server loads every installed toolbox.
MCP and UTCP publish these tools, not the persona.
To talk to a persona from another agent, use [A2A](a2a.md) or a [vendor API](api-compatibility.md).

Some plugin packages have a toolbox beside their handler.
`ovos-wikipedia-plugin` registers the toolbox `ovos-wikipedia-tools`, with the tool `search_wikipedia`.
The examples use it.

## Start the server

```bash
uv pip install --prerelease=allow 'ovos-persona-server[mcp]' ovos-wikipedia-plugin
ovos-persona-server --persona wiki.json --mcp
```

`wiki.json`:

```json
{
  "name": "wiki",
  "handlers": ["ovos-chat-openai-plugin"],
  "ovos-chat-openai-plugin": {
    "api_url": "http://localhost:11434/v1",
    "key": "sk-none",
    "model": "<model name>"
  }
}
```

| Endpoint | Available when | Needs |
| :--- | :--- | :--- |
| UTCP | always | nothing more |
| MCP over HTTP at `/mcp` | the server starts with `--mcp` | the `mcp` extra |
| MCP over stdio, `ovos-persona-tools-mcp` | you run the command | the `mcp` extra |

## Claude Code

```bash
claude mcp add --transport http ovos-persona http://localhost:8337/mcp
claude mcp get ovos-persona
```

## Claude Desktop

Claude Desktop starts a local MCP server as a process.
Give it the stdio command in `claude_desktop_config.json`, with absolute paths.

```json
{
  "mcpServers": {
    "ovos-persona": {
      "command": "/home/me/.venv/bin/ovos-persona-tools-mcp",
      "env": {"PERSONA_PATH": "/home/me/personas/wiki.json"}
    }
  }
}
```

The command needs no running server.
`PERSONA_PATH` names the persona file that holds the [toolbox settings](#toolbox-settings).

## opencode

Add an entry to `opencode.json`.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "ovos-persona": {
      "type": "remote",
      "url": "http://localhost:8337/mcp",
      "enabled": true
    }
  }
}
```

For the stdio command, use `"type": "local"`, a `command` list and an `environment` object with `PERSONA_PATH`.

## Mistral Vibe

Add an entry to `~/.vibe/config.toml`.

```toml
[[mcp_servers]]
name = "ovos-persona"
transport = "streamable-http"
url = "http://localhost:8337/mcp"
```

## Your own MCP client

This example uses the `mcp` Python package, version 2 or later.

```python
import asyncio
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

async def main():
    async with streamable_http_client("http://localhost:8337/mcp") as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            await session.initialize()
            print([t.name for t in (await session.list_tools()).tools])
            result = await session.call_tool("search_wikipedia", {"query": "Braga", "lang": "en"})
            print(result.is_error, result.content[0].text)

asyncio.run(main())
```

The MCP server is named `ovos-persona`.
A call returns the tool output as a JSON string.
A failed call has `isError` set and gives the reason as text.
`/mcp` and `/mcp/` both answer with no redirect.

## UTCP

| Method | Path | Purpose |
| :--- | :--- | :--- |
| GET | `/utcp` | The UTCP 1.0 manual of all tools |
| GET | `/tools/manual` | The same manual |
| POST | `/tools/{name}` | Run a tool with its arguments as a JSON object |

`POST /tools/{name}` returns 404 for an unknown tool, 422 when the tool rejects its input and 500 when the tool fails.

In the manual, each tool has one input, `body`, which holds the tool arguments.
A UTCP client therefore calls a tool like this.
This example uses the Python packages `utcp` and `utcp-http`.

```python
import asyncio
from utcp.utcp_client import UtcpClient
from utcp.data.utcp_client_config import UtcpClientConfig

async def main():
    client = await UtcpClient.create(config=UtcpClientConfig(manual_call_templates=[
        {"name": "ovos_persona", "call_template_type": "http",
         "url": "http://localhost:8337/utcp", "http_method": "GET"}]))
    print([t.name for t in await client.search_tools("", limit=50)])
    print(await client.call_tool("ovos_persona.search_wikipedia",
                                 {"body": {"query": "Lisbon", "lang": "en"}}))

asyncio.run(main())
```

The tool URLs in the manual use the address of the request.
Behind a proxy, forward the `Host` header, or set the address with `GET /utcp?request_base_url=https://ai.example.org`.
By default, Uvicorn reads `X-Forwarded-Proto` only from a loopback address.
For a proxy at another address, set `FORWARDED_ALLOW_IPS` to that address.

## Tool calls in a chat request

The OpenAI chat route can call tools for a persona.
It uses the first handler of the persona that supports tools, such as `ovos-chat-openai-plugin`.

The path is active when such a handler exists and the request has `tools`, or a toolbox is installed.

- The server offers the client tools and the toolbox tools together.
- The server runs a toolbox tool itself and gives the result back to the model, for up to 5 rounds.
- The server returns a call of a client tool with `finish_reason` set to `tool_calls`. The client runs it.
- When one answer calls a client tool and a toolbox tool, the server runs neither and returns both calls.
- When the model still calls a toolbox tool in the fifth round, the server runs it and returns that last answer with its `tool_calls`.
- When a client tool has the name of a toolbox tool, the toolbox tool wins.

On this path, only that one handler answers.
The other handlers of the persona do not run.

| `tool_choice` | Effect |
| :--- | :--- |
| `auto` or absent | All tools are offered. |
| `none` | No tool is offered. |
| a named function | Only that function is offered. |
| `required` | HTTP 422, because the engine cannot force a call. |

## Toolbox settings

A toolbox gets the section of the persona file that has its plugin name.
A toolbox with no section gets the whole file.
The server reads the sections from its default persona.
`ovos-persona-tools-mcp` reads them from `PERSONA_PATH`.
All personas of a process get the same tools.

When two toolboxes export a tool with the same name, both names get the toolbox id as a prefix,
for example `ovos-wikipedia-tools__search_wikipedia`.

## Tools from another MCP server or UTCP manual

[ovos-tool-adapters](https://github.com/OpenVoiceOS/ovos-tool-adapters) has two toolboxes that call other servers.

```bash
uv pip install --prerelease=allow 'ovos-tool-adapters[mcp,utcp]'
```

An MCP server that runs as a process:

```json
"ovos-mcp-toolbox": {
  "transport": "stdio",
  "command": "uvx",
  "args": ["mcp-server-time", "--local-timezone=Europe/Lisbon"]
}
```

An MCP server over HTTP:

```json
"ovos-mcp-toolbox": {"transport": "http", "url": "http://localhost:9686/mcp"}
```

A UTCP manual:

```json
"ovos-utcp-toolbox": {
  "utcp_config": {
    "manual_call_templates": [
      {"name": "peer", "call_template_type": "http",
       "url": "http://peer-host:8337/utcp", "http_method": "GET"}
    ]
  }
}
```

One persona file configures one server for each of these toolboxes.

## Security

The MCP and UTCP endpoints have no authentication.
A caller that reaches the port can run every installed tool with the rights of the server process.

- Bind to `127.0.0.1` when only local agents use the server.
- Put a proxy with TLS and authentication in front of it for other machines.
- Install only the toolboxes that every caller can use.
- A stdio `command` in a persona file runs on the server. Treat persona files as code.

## When it fails

- **The log says that the `mcp` extra is not installed.** Install it and start again.
- **The tool list is empty.** Look for `Failed to load ToolBox plugin` in the log.
- **The log says `MCPToolBox: failed to connect to MCP server`.** Check the `ovos-mcp-toolbox` section. Without it, the toolbox has no command to run.

---
[← Prev](rag.md) · [Home](index.md) · [Next →](local-llm-wikipedia-tools.md)
