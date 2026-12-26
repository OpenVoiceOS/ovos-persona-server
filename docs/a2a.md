# A2A endpoint
<!-- agent-hint
covers: the A2A agent card, methods, streaming, conversations and the client persona
source: ovos_persona_server/a2a.py, ovos_persona_server/__init__.py, tests/test_a2a_server.py
generated: no
verify: python3 docs/check_examples.py
see: configuration.md
-->

With A2A, another agent can send a message to a persona of this server.

## Start

```bash
uv pip install --prerelease=allow 'ovos-persona-server[a2a]'
ovos-persona-server --persona assistant.json --a2a-base-url http://myhost:8337/a2a
```

`--a2a-base-url` turns the endpoint on.
The agent card gives this URL to clients, so use the address that clients can reach.
Without the extra, the server starts with all other APIs and logs a warning.

## Paths

| Path | Purpose |
| :--- | :--- |
| `GET /a2a/.well-known/agent-card.json` | Agent card of the default persona |
| `GET /a2a/.well-known/agent.json` | The same card at the A2A 0.3 path |
| `POST /a2a/` | JSON-RPC endpoint of the default persona |
| `/a2a/<persona name>/` | The same three paths for each persona |

The card has the persona name, the `description` of the persona file or `OVOS Persona: <name>`,
streaming support and one skill, `chat`.
It lists the A2A 1.0 and 0.3 interfaces.

## Send a message

The endpoint accepts the 1.0 methods `SendMessage` and `SendStreamingMessage`,
and the 0.3 methods `message/send` and `message/stream`.
This request uses 0.3.

```bash
curl -s -X POST http://localhost:8337/a2a/ \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc": "2.0", "id": "1", "method": "message/send",
       "params": {"message": {"role": "user", "messageId": "m1",
                              "parts": [{"kind": "text", "text": "hello"}]}}}'
```

The answer is a task with one artifact named `response`.
When no handler answers, the task has the state `failed` and a message with the reason.

With a streaming method, each sentence arrives as an artifact update as soon as the persona gives it.

## Conversations

The `contextId` of a message is the conversation key.
A client that sends the same `contextId` again continues the conversation, when the persona keeps one.
A message with no `contextId` gets a new one.
See [server memory](configuration.md#server-memory).

## Use this server from another persona

The `ovos-a2a-solver` handler sends the questions of a persona to an A2A agent.
Install `ovos-a2a-solver-plugin` on the client machine.

```json
{
  "name": "remote-persona",
  "handlers": ["ovos-a2a-solver"],
  "ovos-a2a-solver": {
    "agent_url": "http://myhost:8337/a2a",
    "streaming": true
  }
}
```

The handler also takes `timeout` in seconds, and `auth_header` with a full header value such as `Bearer <token>`.
The server ignores that header, so it is for a proxy in front of the server.

---
[← Prev](local-llm-wikipedia-tools.md) · [Home](index.md) · [Next →](custom-container.md)
