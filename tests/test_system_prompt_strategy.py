"""Tests for the client system-prompt strategies (ignore | replace | append)."""
import types

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ovos_persona_server.system_prompt import (
    apply_system_prompt_strategy, resolve_strategy, DEFAULT_STRATEGY,
)

PERSONA_SP = "PERSONA-IDENTITY"
CLIENT_SP = "CLIENT-CONTEXT"


def _persona(strategy=None, system_prompt=PERSONA_SP):
    solver = types.SimpleNamespace(system_prompt=system_prompt)
    persona = types.SimpleNamespace()
    persona.name = "p"
    persona.config = {"system_prompt_strategy": strategy} if strategy else {}
    persona.solvers = types.SimpleNamespace(modules=[solver], loaded_modules={})
    return persona


def _systems(messages):
    return [m["content"] for m in messages if m["role"] == "system"]


# --- pure strategy function -------------------------------------------------

def test_default_strategy_is_ignore():
    assert DEFAULT_STRATEGY == "ignore"
    assert resolve_strategy(_persona()) == "ignore"


def test_ignore_drops_client_system():
    msgs = [{"role": "system", "content": CLIENT_SP}, {"role": "user", "content": "hi"}]
    out = apply_system_prompt_strategy(_persona("ignore"), msgs)
    assert _systems(out) == [PERSONA_SP]
    assert out[-1] == {"role": "user", "content": "hi"}


def test_replace_uses_client_system():
    msgs = [{"role": "system", "content": CLIENT_SP}, {"role": "user", "content": "hi"}]
    out = apply_system_prompt_strategy(_persona("replace"), msgs)
    assert _systems(out) == [CLIENT_SP]


def test_replace_falls_back_to_persona_when_no_client_system():
    msgs = [{"role": "user", "content": "hi"}]
    out = apply_system_prompt_strategy(_persona("replace"), msgs)
    assert _systems(out) == [PERSONA_SP]


def test_append_combines_persona_then_client():
    msgs = [{"role": "system", "content": CLIENT_SP}, {"role": "user", "content": "hi"}]
    out = apply_system_prompt_strategy(_persona("append"), msgs)
    assert _systems(out) == [f"{PERSONA_SP}\n\n{CLIENT_SP}"]


def test_append_without_client_system_is_just_persona():
    msgs = [{"role": "user", "content": "hi"}]
    out = apply_system_prompt_strategy(_persona("append"), msgs)
    assert _systems(out) == [PERSONA_SP]


def test_multiple_client_systems_concatenated():
    msgs = [
        {"role": "system", "content": "A"},
        {"role": "system", "content": "B"},
        {"role": "user", "content": "hi"},
    ]
    out = apply_system_prompt_strategy(_persona("replace"), msgs)
    assert _systems(out) == ["A\n\nB"]


def test_ignore_without_persona_prompt_yields_no_system():
    # no persona system prompt -> nothing injected, downstream solver decides
    out = apply_system_prompt_strategy(_persona("ignore", system_prompt=None),
                                       [{"role": "system", "content": CLIENT_SP},
                                        {"role": "user", "content": "hi"}])
    assert _systems(out) == []


def test_env_var_used_when_config_absent(monkeypatch):
    monkeypatch.setenv("PERSONA_SYSTEM_PROMPT_STRATEGY", "append")
    assert resolve_strategy(_persona()) == "append"


def test_unknown_strategy_falls_back_to_ignore():
    assert resolve_strategy(_persona("nonsense")) == "ignore"


# --- end-to-end through the text path (Persona.chat) ------------------------

class _RecordingPersona:
    """Captures the AgentMessages that reach Persona.chat."""

    def __init__(self, strategy=None):
        self.name = "rec"
        self.config = {"system_prompt_strategy": strategy} if strategy else {}
        self.memory = None
        self.solvers = types.SimpleNamespace(
            modules=[types.SimpleNamespace(system_prompt=PERSONA_SP)], loaded_modules={})
        self.captured = None

    def chat(self, messages, sess=None):
        self.captured = messages
        return "ok"

    def stream(self, messages, sess=None):
        self.captured = messages
        yield "ok"


def _app(persona):
    from ovos_persona_server.chat import chat_router
    from ovos_persona_server.persona import get_default_persona
    app = FastAPI()
    app.include_router(chat_router)
    app.dependency_overrides[get_default_persona] = lambda: persona
    return TestClient(app)


def _captured_systems(persona):
    return [m.content for m in persona.captured
            if getattr(m.role, "value", m.role) == "system"]


def test_text_path_ignore(monkeypatch):
    monkeypatch.delenv("PERSONA_SYSTEM_PROMPT_STRATEGY", raising=False)
    persona = _RecordingPersona("ignore")
    r = _app(persona).post("/openai/v1/chat/completions", json={
        "model": "rec",
        "messages": [{"role": "system", "content": CLIENT_SP}, {"role": "user", "content": "hi"}],
    })
    assert r.status_code == 200
    assert _captured_systems(persona) == [PERSONA_SP]


def test_text_path_replace(monkeypatch):
    monkeypatch.delenv("PERSONA_SYSTEM_PROMPT_STRATEGY", raising=False)
    persona = _RecordingPersona("replace")
    _app(persona).post("/openai/v1/chat/completions", json={
        "model": "rec",
        "messages": [{"role": "system", "content": CLIENT_SP}, {"role": "user", "content": "hi"}],
    })
    assert _captured_systems(persona) == [CLIENT_SP]


def test_text_path_append(monkeypatch):
    monkeypatch.delenv("PERSONA_SYSTEM_PROMPT_STRATEGY", raising=False)
    persona = _RecordingPersona("append")
    _app(persona).post("/openai/v1/chat/completions", json={
        "model": "rec",
        "messages": [{"role": "system", "content": CLIENT_SP}, {"role": "user", "content": "hi"}],
    })
    assert _captured_systems(persona) == [f"{PERSONA_SP}\n\n{CLIENT_SP}"]


def test_text_path_default_ignores_client_system(monkeypatch):
    # no strategy configured anywhere -> default ignore
    monkeypatch.delenv("PERSONA_SYSTEM_PROMPT_STRATEGY", raising=False)
    persona = _RecordingPersona()
    _app(persona).post("/openai/v1/chat/completions", json={
        "model": "rec",
        "messages": [{"role": "system", "content": CLIENT_SP}, {"role": "user", "content": "hi"}],
    })
    assert _captured_systems(persona) == [PERSONA_SP]


# --- an engine that adds its own prompt to the system message ---------------

def _sent_to_the_model(strategy, messages, **engine_config):
    """The system messages that the OpenAI chat engine sends for a request."""
    from ovos_openai_plugin.chat import OpenAIChatEngine
    from ovos_plugin_manager.templates.agents import AgentMessage, MessageRole

    engine = OpenAIChatEngine({"model": "m", "system_prompt": PERSONA_SP, **engine_config})
    persona = _persona(strategy)
    persona.solvers.modules = [engine]
    resolved = apply_system_prompt_strategy(persona, messages)
    sent = engine.validate_messages(
        [AgentMessage(MessageRole(m["role"]), m["content"]) for m in resolved])
    return [m.content for m in sent if m.role == MessageRole.SYSTEM]


REQUEST = [{"role": "system", "content": CLIENT_SP}, {"role": "user", "content": "hi"}]


def test_ignore_sends_the_persona_prompt_once():
    assert _sent_to_the_model("ignore", REQUEST, allow_system_prompts=True) == [PERSONA_SP]


def test_append_sends_the_persona_prompt_once():
    assert _sent_to_the_model("append", REQUEST, allow_system_prompts=True) == \
        [f"{PERSONA_SP}\n{CLIENT_SP}"]


def test_an_engine_that_drops_system_messages_still_sends_the_persona_prompt():
    assert _sent_to_the_model("ignore", REQUEST) == [PERSONA_SP]


# --- a persona with two engines ---------------------------------------------

def _two_engines(first_config, strategy="ignore"):
    """A persona whose first engine cannot answer, and the engine that answers.

    The first engine adds the persona's prompt itself. The second one accepts
    system messages and has no prompt of its own.
    """
    from ovos_openai_plugin.chat import OpenAIChatEngine
    from ovos_persona.solvers import QuestionSolversService
    from ovos_plugin_manager.templates.agents import AgentMessage, MessageRole

    class Unavailable(OpenAIChatEngine):
        supports_tools = False

        def continue_chat(self, messages, **kwargs):
            raise ConnectionError("no route to host")

    class Answers(OpenAIChatEngine):
        supports_tools = True

        def continue_chat(self, messages, **kwargs):
            self.sent = self.validate_messages(list(messages))
            return AgentMessage(MessageRole.ASSISTANT, "ok")

    first = Unavailable({"model": "m", "allow_system_prompts": True, **first_config})
    second = Answers({"model": "m", "allow_system_prompts": True})
    persona = _RecordingPersona(strategy)
    persona.solvers = QuestionSolversService.__new__(QuestionSolversService)
    persona.solvers.loaded_modules = {"first": first, "second": second}
    persona.solvers.sort_order = ["first", "second"]
    persona.chat = lambda messages, sess=None: persona.solvers.chat_completion(messages)
    return persona, second


@pytest.mark.parametrize("extra", [
    {},  # the first engine fails, and the second one answers
    {"tools": [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object", "properties": {}}}}]},
], ids=["first engine fails", "tool request"])
def test_the_second_engine_gets_the_persona_prompt(extra):
    persona, second = _two_engines({"system_prompt": PERSONA_SP})
    r = _app(persona).post("/openai/v1/chat/completions",
                           json={"model": "rec", "messages": REQUEST, **extra})
    assert r.status_code == 200, r.text
    assert [m.content for m in second.sent if m.role.value == "system"] == [PERSONA_SP]


def test_the_prompt_is_left_out_when_every_engine_adds_it():
    persona, second = _two_engines({"system_prompt": PERSONA_SP})
    second.system_prompt = PERSONA_SP
    assert _systems(apply_system_prompt_strategy(persona, REQUEST)) == []


def test_an_engine_with_another_prompt_gets_the_persona_prompt():
    persona, second = _two_engines({"system_prompt": PERSONA_SP})
    second.system_prompt = "ANOTHER-PROMPT"
    assert _systems(apply_system_prompt_strategy(persona, REQUEST)) == [PERSONA_SP]
