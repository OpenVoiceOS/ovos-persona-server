"""The solver of a server that has no persona file."""
from importlib.metadata import entry_points

import pytest

from ovos_persona_server import create_persona_app
from ovos_persona_server.config import Settings

URL = "http://localhost:11434/v1"


@pytest.fixture(autouse=True)
def no_settings(monkeypatch):
    """No persona, no URL and no plugin, whatever the environment of the run holds."""
    for name in ("PERSONA_PATH", "LLM_URL", "OPENAI_URL", "SOLVER_PLUGIN"):
        monkeypatch.delenv(name, raising=False)
    # these two defaults are read when the module is imported
    monkeypatch.setattr(Settings, "llm_url", None)
    monkeypatch.setattr(Settings, "llm_solver", None)


def test_the_default_solver_is_a_plugin_that_the_server_installs():
    config = Settings(llm_url=URL, llm_solver=None).persona_config
    registered = {e.name for e in entry_points(group="opm.agents.chat")}
    assert config["solvers"] == ["ovos-chat-openai-plugin"]
    assert config["solvers"][0] in registered
    assert config["ovos-chat-openai-plugin"]["api_url"] == URL


def test_the_server_stops_without_a_persona_and_a_url():
    with pytest.raises(ValueError) as error:
        create_persona_app()
    text = str(error.value)
    assert "PERSONA_PATH" in text and "LLM_URL" in text
    assert "LLM_URL=http://localhost:11434/v1 ovos-persona-server" in text


@pytest.mark.parametrize("name", ["LLM_URL", "OPENAI_URL"])
def test_each_url_setting_reaches_the_engine(monkeypatch, name):
    monkeypatch.setenv(name, URL)
    config = Settings(llm_url=None, llm_solver=None).persona_config
    assert config["ovos-chat-openai-plugin"]["api_url"] == URL


def test_no_public_address_reaches_another_plugin():
    config = Settings(llm_url=None, llm_solver="ovos-chat-gguf-plugin").persona_config
    assert "api_url" not in config["ovos-chat-gguf-plugin"]
