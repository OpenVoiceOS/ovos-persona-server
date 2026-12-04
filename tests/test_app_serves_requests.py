"""The assembled app answers a real request through the installed FastAPI stack."""
import json

import pytest
from fastapi.testclient import TestClient

import ovos_persona_server
import ovos_persona_server.persona as persona_mod
from ovos_persona_server import create_persona_app


class FakePersona:
    def __init__(self, name, config=None):
        self.name = name
        self.config = config or {}
        self.memory = None

        class _Solvers:
            loaded_modules: dict = {}

        self.solvers = _Solvers()


@pytest.fixture(autouse=True)
def _clean_registry():
    saved = dict(persona_mod.personas)
    saved_default = persona_mod.default_persona
    yield
    persona_mod.personas.clear()
    persona_mod.personas.update(saved)
    persona_mod.default_persona = saved_default


def test_models_route_returns_200(tmp_path, monkeypatch):
    monkeypatch.setattr(ovos_persona_server, "Persona", FakePersona)
    path = tmp_path / "alpha.json"
    path.write_text(json.dumps({"name": "alpha", "solvers": ["fake"]}))
    client = TestClient(create_persona_app(str(path)), raise_server_exceptions=False)
    resp = client.get("/openai/v1/models")
    assert resp.status_code == 200
    assert [m["id"] for m in resp.json()["data"]] == ["alpha"]
