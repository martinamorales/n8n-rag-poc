"""Búsqueda semántica en ChromaDB: la "R" (retrieval) de RAG, todavía sin LLM.

Uso:
    uv run python -m rag.search "¿qué dice sobre X?"
"""

import argparse
import os
from functools import lru_cache

from rag.ingest import DEFAULT_EMBEDDINGS, get_collection


@lru_cache(maxsize=2)
def _collection(embeddings: str):
    """Abre la colección una sola vez por proceso: cargar el modelo de embeddings tarda
    segundos, y la API no debería pagarlo en cada pregunta."""
    return get_collection(embeddings)


def search(question: str, k: int = 4) -> list[dict]:
    """Devuelve los k fragmentos más parecidos a la pregunta."""
    collection = _collection(os.environ.get("RAG_EMBEDDINGS", DEFAULT_EMBEDDINGS))
    result = collection.query(query_texts=[question], n_results=k)
    # Chroma devuelve listas de listas (una por pregunta); tomamos la primera
    return [
        {"text": doc, "source": meta["source"], "page": meta["page"], "distance": dist}
        for doc, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Busca en los PDFs indexados")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=4, help="cantidad de fragmentos")
    args = parser.parse_args()

    for i, hit in enumerate(search(args.question, args.k), start=1):
        print(f"\n[{i}] {hit['source']} p.{hit['page']} (distancia {hit['distance']:.3f})")
        print(hit["text"][:300] + "...")


if __name__ == "__main__":
    main()
