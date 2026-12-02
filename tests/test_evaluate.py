from pathlib import Path

import pytest

from rag.answer import NO_ANSWER, LLMReply
from rag.download import Doc, download_doc, sha256_of
from rag.evaluate import (
    citation_ok,
    estimate_cost,
    evaluate,
    is_abstention,
    load_questions,
    matches_expected,
    normalize,
    percentile,
    retrieval_rank,
)

Q_ANS = {"id": "q1", "question": "¿Cuántos días?", "source": "ley.pdf", "pages": [5],
         "must_include": [["10", "diez"], ["dia"]]}
Q_UNANS = {"id": "u1", "question": "¿Y el IVA?", "source": None, "pages": [], "must_include": []}

HITS = [
    {"text": "otra cosa", "source": "ley.pdf", "page": 2, "distance": 0.3},
    {"text": "diez días corridos", "source": "ley.pdf", "page": 5, "distance": 0.4},
]


# --- funciones de comparación -------------------------------------------------------------

def test_normalize_removes_accents_case_and_spaces():
    assert normalize("  Días   CORRIDOS ") == "dias corridos"


def test_matches_expected_needs_one_alternative_per_group():
    assert matches_expected("Son 10 días corridos [2].", Q_ANS["must_include"])
    assert matches_expected("Tenés diez días.", Q_ANS["must_include"])
    assert not matches_expected("Son 10 semanas.", Q_ANS["must_include"])  # falta "dia"


def test_abstention_detection():
    assert is_abstention(NO_ANSWER)
    assert is_abstention("no encontre esa informacion en los documentos")
    assert not is_abstention("Son 10 días [2].")


def test_retrieval_rank_finds_first_matching_page():
    assert retrieval_rank(HITS, Q_ANS) == 2
    assert retrieval_rank(HITS[:1], Q_ANS) is None


def test_citation_must_point_to_the_expected_page():
    sources = [{"n": 1, "source": "ley.pdf", "page": 2}, {"n": 2, "source": "ley.pdf", "page": 5}]
    assert citation_ok("Son 10 días [2].", sources, Q_ANS)
    assert not citation_ok("Son 10 días [1].", sources, Q_ANS)  # cita una página equivocada
    assert not citation_ok("Son 10 días.", sources, Q_ANS)  # no cita nada


def test_cost_and_percentile():
    assert estimate_cost("claude-opus-5-5", 1_000_000, 0) == pytest.approx(4.0)
    assert estimate_cost("modelo-desconocido", 10, 10) is None
    assert percentile([100, 200, 300, 400], 50) == 200
    assert percentile([], 95) is None


# --- evaluación completa con búsqueda y LLM falsos ------------------------------------------

class ScriptedLLM:
    """Responde bien la pregunta con respuesta y se abstiene en la otra."""

    def complete(self, system, user):
        text = NO_ANSWER if "IVA" in user else "Son 10 días corridos [2]."
        return LLMReply(text=text, model="claude-opus-5-5", input_tokens=1000, output_tokens=20)


def test_evaluate_retrieval_only():
    report = evaluate([Q_ANS, Q_UNANS], lambda q, k: HITS[:k], llm=None, k=2)
    s = report["summary"]
    assert s["hit@2"] == 1.0 and s["hit@1"] == 0.0 and s["mrr"] == 0.5
    assert "accuracy_answerable" not in s


def test_evaluate_with_llm():
    report = evaluate([Q_ANS, Q_UNANS], lambda q, k: HITS[:k], llm=ScriptedLLM(), k=2)
    s = report["summary"]
    assert s["accuracy_answerable"] == 1.0
    assert s["citation_ok"] == 1.0
    assert s["abstention_unanswerable"] == 1.0
    assert s["false_abstentions"] == 0
    assert s["input_tokens"] == 2000
    assert s["cost_usd_total"] == pytest.approx(2 * (1000 * 4 + 20 * 20) / 1e6, abs=1e-4)


def test_question_set_is_well_formed():
    questions = load_questions(Path(__file__).parent.parent / "eval" / "questions.jsonl")
    assert len({q["id"] for q in questions}) == len(questions)  # ids únicos
    for q in questions:
        if q["source"] is None:
            assert q["pages"] == [] and q["must_include"] == []
        else:
            assert q["pages"] and q["must_include"]


# --- descarga de documentos ------------------------------------------------------------------

def test_download_verifies_hash(tmp_path):
    data = b"%PDF-1.4 contenido"
    doc = Doc("a.pdf", "https://ejemplo/a.pdf", sha256_of(data), "prueba")
    path = download_doc(doc, tmp_path, fetch=lambda url: data)
    assert path.read_bytes() == data

    # si ya está y es correcto, no se vuelve a bajar
    def fail(url):
        raise AssertionError("no debería descargar")

    assert download_doc(doc, tmp_path, fetch=fail) == path


def test_download_rejects_wrong_file_and_saves_nothing(tmp_path):
    doc = Doc("a.pdf", "https://ejemplo/a.pdf", sha256_of(b"esperado"), "prueba")
    with pytest.raises(ValueError, match="no es el esperado"):
        download_doc(doc, tmp_path, fetch=lambda url: b"otra version")
    assert list(tmp_path.iterdir()) == []
