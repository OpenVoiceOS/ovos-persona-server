"""Answer a question from your own documents with a persona that has RAG memory.

The memory plugin searches a vector store on this server and adds the hits to the
conversation. The chat engine of persona_rag.json then writes the answer.

Run a RAG-capable server first (see examples/README.md), then:

    uv pip install --prerelease=allow ovos-openai-plugin openai
    python examples/rag_memory_plugin.py
"""
import json
from pathlib import Path

from openai import OpenAI
from ovos_bus_client.session import Session
from ovos_persona import Persona

BASE_URL = "http://localhost:8337/openai/v1"
DOCS = {
    "cats.txt": b"the cat sat on the mat. cats are fluffy animals that purr.",
    "moon.txt": b"the moon orbits the earth and affects ocean tides.",
}
QUESTION = "what fluffy animal sits on the mat?"


def build_store() -> str:
    client = OpenAI(base_url=BASE_URL, api_key="unused")
    store = client.vector_stores.create(name="memory-demo")
    for name, body in DOCS.items():
        f = client.files.create(file=(name, body), purpose="assistants")
        client.vector_stores.files.create_and_poll(vector_store_id=store.id, file_id=f.id)
    return store.id


def main() -> None:
    config = json.loads(Path(__file__).with_name("persona_rag.json").read_text())
    # the engine drops system messages without this, and the hits arrive in one
    config["ovos-chat-openai-plugin"]["allow_system_prompts"] = True
    config["memory_module"] = "ovos-openai-rag-memory-plugin"
    config["ovos-openai-rag-memory-plugin"] = {
        "api_url": BASE_URL,
        "vector_store_id": build_store(),
        "retrieval": {"max_num_results": 3},
    }
    persona = Persona(config["name"], config)
    session = Session()
    print(persona.chat(persona.get_messages(QUESTION, session), session))


if __name__ == "__main__":
    main()
