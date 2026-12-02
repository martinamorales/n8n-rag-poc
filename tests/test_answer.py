from fastapi.testclient import TestClient

from rag.answer import NO_ANSWER, EchoLLM, LLMReply, answer, build_user_message
from rag.api import app, get_llm, get_searcher

HITS = [
    {"text": "Las vacaciones son de 14 días.", "source": "convenio.pdf", "page": 3, "distance": 0.21},
    {"text": "El aguinaldo se paga en junio.", "source": "convenio.pdf", "page": 7, "distance": 0.48},
]


class FakeLLM:
    """Registra lo que recibe y contesta algo fijo, sin llamar a ninguna API."""

    def __init__(self):
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return LLMReply(text="Son 14 días [1].", model="fake", input_tokens=100, output_tokens=8)


def test_fragments_are_numbered_with_source_and_page():
    msg = build_user_message("¿Cuántos días?", HITS)
    assert '<fragmento n="1" fuente="convenio.pdf" pagina="3">' in msg
    assert '<fragmento n="2" fuente="convenio.pdf" pagina="7">' in msg
    assert msg.endswith("<pregunta>¿Cuántos días?</pregunta>")


def test_answer_returns_numbered_sources_and_usage():
    llm = FakeLLM()
    result = answer("¿Cuántos días?", HITS, llm)
    assert result["answer"] == "Son 14 días [1]."
    assert [s["n"] for s in result["sources"]] == [1, 2]
    assert result["sources"][0]["page"] == 3
    assert result["input_tokens"] == 100
    assert len(llm.calls) == 1


def test_no_hits_does_not_call_the_llm():
    llm = FakeLLM()
    result = answer("¿Algo?", [], llm)
    assert result["answer"] == NO_ANSWER
    assert llm.calls == []


def test_echo_llm_works_without_api_key():
    result = answer("¿Cuántos días?", HITS, EchoLLM())
    assert result["model"] == "sin-llm"
    assert "Las vacaciones son de 14 días." in result["answer"]


def test_ask_endpoint():
    llm = FakeLLM()
    app.dependency_overrides[get_llm] = lambda: llm
    app.dependency_overrides[get_searcher] = lambda: (lambda question, k: HITS[:k])
    try:
        client = TestClient(app)
        r = client.post("/ask", json={"question": "¿Cuántos días?", "k": 1})
        assert r.status_code == 200
        body = r.json()
        assert body["answer"] == "Son 14 días [1]."
        assert len(body["sources"]) == 1

        assert client.post("/ask", json={"question": ""}).status_code == 422  # pregunta vacía
    finally:
        app.dependency_overrides.clear()


def test_make_llm_picks_provider_from_available_keys(monkeypatch):
    from rag.answer import ClaudeLLM, GeminiLLM, make_llm

    for var in ("RAG_LLM", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert isinstance(make_llm(), EchoLLM)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "clave-falsa")
    assert isinstance(make_llm(), ClaudeLLM)

    monkeypatch.setenv("GEMINI_API_KEY", "clave-falsa")
    assert isinstance(make_llm(), GeminiLLM)  # Gemini tiene prioridad (plan gratis)

    monkeypatch.setenv("RAG_LLM", "echo")
    assert isinstance(make_llm(), EchoLLM)  # RAG_LLM fuerza la elección
