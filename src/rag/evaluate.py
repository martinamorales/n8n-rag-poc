"""Etapa 3: evaluación del RAG con un set de preguntas de referencia.

Uso:
    uv run python -m rag.evaluate                      # usa eval/questions.jsonl
    uv run python -m rag.evaluate --retrieval-only     # solo la búsqueda (gratis, sin API)

Mide dos cosas por separado, porque fallan por motivos distintos:
- Búsqueda: ¿el fragmento con la respuesta está entre los k recuperados? (hit@k, MRR)
- Respuesta (requiere GEMINI_API_KEY o ANTHROPIC_API_KEY): ¿es correcta?, ¿cita la página correcta?,
  ¿dice "no encontré" cuando la respuesta no está en los documentos?, latencia y costo.
"""

import argparse
import json
import math
import re
import unicodedata
from datetime import datetime
from pathlib import Path

from rag.answer import NO_ANSWER, answer

# USD por millón de tokens (entrada, salida). Aproximado: verificar en la web de Anthropic.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def normalize(text: str) -> str:
    """Minúsculas, sin tildes y con espacios simples, para comparar textos sin falsos negativos."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(text.split())


def load_questions(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def retrieval_rank(hits: list[dict], question: dict) -> int | None:
    """Posición (desde 1) del primer fragmento que viene del archivo y la página esperados."""
    for rank, hit in enumerate(hits, start=1):
        if hit["source"] == question["source"] and hit["page"] in question["pages"]:
            return rank
    return None


def matches_expected(text: str, must_include: list[list[str]]) -> bool:
    """Cada grupo es una lista de alternativas; tiene que aparecer al menos una de cada grupo."""
    norm = normalize(text)
    return all(any(normalize(alt) in norm for alt in group) for group in must_include)


def is_abstention(text: str) -> bool:
    return normalize(NO_ANSWER.rstrip(".")) in normalize(text)  # sin el punto final


def cited_numbers(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d+)\]", text)}


def citation_ok(text: str, sources: list[dict], question: dict) -> bool:
    """¿Alguna de las citas [n] de la respuesta apunta al archivo y la página esperados?"""
    by_n = {s["n"]: s for s in sources}
    return any(
        n in by_n and by_n[n]["source"] == question["source"] and by_n[n]["page"] in question["pages"]
        for n in cited_numbers(text)
    )


def estimate_cost(model: str | None, input_tokens: int, output_tokens: int) -> float | None:
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def percentile(values: list[float], q: float) -> float | None:
    """Percentil por rango más cercano (con pocas muestras, más honesto que interpolar)."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def evaluate_one(question: dict, searcher, llm, k: int) -> dict:
    hits = searcher(question["question"], k)
    answerable = question["source"] is not None
    row = {
        "id": question["id"],
        "answerable": answerable,
        "rank": retrieval_rank(hits, question) if answerable else None,
    }
    if llm is None:
        return row
    result = answer(question["question"], hits, llm)
    text = result["answer"]
    row.update(
        answer=text,
        abstained=is_abstention(text),
        correct=(matches_expected(text, question["must_include"]) and not is_abstention(text))
        if answerable else is_abstention(text),
        citation_ok=citation_ok(text, result["sources"], question) if answerable else None,
        model=result["model"],
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
        latency_ms=result["latency_ms"],
        cost_usd=estimate_cost(result["model"], result["input_tokens"], result["output_tokens"]),
    )
    return row


def summarize(rows: list[dict], k: int) -> dict:
    def mean(values):
        return round(sum(values) / len(values), 3) if values else None

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    summary = {
        "questions": len(rows),
        "answerable": len(ans),
        "unanswerable": len(unans),
        f"hit@{k}": mean([r["rank"] is not None for r in ans]),
        "hit@1": mean([r["rank"] == 1 for r in ans]),
        "mrr": mean([1 / r["rank"] if r["rank"] else 0 for r in ans]),
    }
    if rows and "correct" in rows[0]:
        latencies = [r["latency_ms"] for r in rows if r["latency_ms"]]
        costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
        summary.update({
            "accuracy_answerable": mean([r["correct"] for r in ans]),
            "citation_ok": mean([r["citation_ok"] for r in ans]),
            "false_abstentions": sum(r["abstained"] for r in ans),
            "abstention_unanswerable": mean([r["correct"] for r in unans]),
            "latency_p50_ms": percentile(latencies, 50),
            "latency_p95_ms": percentile(latencies, 95),
            "input_tokens": sum(r["input_tokens"] for r in rows),
            "output_tokens": sum(r["output_tokens"] for r in rows),
            "cost_usd_total": round(sum(costs), 4) if costs else None,
        })
    return summary


def evaluate(questions: list[dict], searcher, llm=None, k: int = 4) -> dict:
    rows = [evaluate_one(q, searcher, llm, k) for q in questions]
    return {"k": k, "rows": rows, "summary": summarize(rows, k)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa el RAG con preguntas de referencia")
    parser.add_argument("questions", nargs="?", type=Path, default=Path("eval/questions.jsonl"))
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--retrieval-only", action="store_true", help="no llama al LLM")
    parser.add_argument("--out", type=Path, default=Path("eval/results"))
    args = parser.parse_args()

    from dotenv import load_dotenv

    from rag.search import search

    load_dotenv()
    llm = None
    if not args.retrieval_only:
        from rag.answer import EchoLLM, make_llm

        llm = make_llm()
        if isinstance(llm, EchoLLM):
            print("Sin GEMINI_API_KEY ni ANTHROPIC_API_KEY: evalúo solo la búsqueda.\n")
            llm = None
        else:
            print(f"Evaluando con {llm.model}...\n")

    report = evaluate(load_questions(args.questions), search, llm, args.k)
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for key, value in report["summary"].items():
        print(f"{key:>24}: {value}")
    misses = [r["id"] for r in report["rows"] if r["answerable"] and r["rank"] is None]
    print(f"\nPreguntas cuyo fragmento no se recuperó: {', '.join(misses) or 'ninguna'}")
    print(f"Detalle completo en {out_file}")


if __name__ == "__main__":
    main()
