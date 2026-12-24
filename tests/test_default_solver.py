"""The solver of a server that has no persona file."""
from importlib.metadata import entry_points

from ovos_persona_server.config import Settings


def test_the_default_solver_is_a_plugin_that_the_server_installs(monkeypatch):
    monkeypatch.delenv("SOLVER_PLUGIN", raising=False)
    config = Settings(persona="", llm_solver=None).persona_config
    registered = {e.name for e in entry_points(group="opm.agents.chat")}
    assert config["solvers"] == ["ovos-chat-openai-plugin"]
    assert config["solvers"][0] in registered
    assert "api_url" in config["ovos-chat-openai-plugin"]
