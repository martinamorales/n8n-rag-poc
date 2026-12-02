"""Etapa 1 del RAG: leer PDFs, partirlos en fragmentos y guardarlos en ChromaDB.

Uso:
    uv run python -m rag.ingest docs/          # indexa todos los PDFs de la carpeta
    uv run python -m rag.search "mi pregunta"  # prueba la búsqueda (sin LLM)
"""

import argparse
import hashlib
import os
import re
from pathlib import Path

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from pypdf import PdfReader

DB_DIR = "chroma_db"          # carpeta donde Chroma guarda la base en disco
COLLECTION = "documentos"     # una "colección" es como una tabla

# Modelo de embeddings por defecto: multilingüe, porque los documentos están en español.
# En la evaluación mejoró hit@4 de 0,636 a 0,773 frente al modelo de Chroma (inglés).
DEFAULT_EMBEDDINGS = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

CHUNK_SIZE = 1000             # caracteres por fragmento
CHUNK_OVERLAP = 200           # solapamiento para no cortar ideas a la mitad


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Parte un texto en fragmentos de `size` caracteres que se solapan `overlap`.

    Ejemplo con size=10, overlap=3: "abcdefghijklmno" -> ["abcdefghij", "hijklmno"]
    """
    if overlap >= size:
        raise ValueError("overlap tiene que ser menor que size")
    text = " ".join(text.split())  # normaliza espacios y saltos de línea
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def read_pdf(path: Path) -> list[tuple[int, str]]:
    """Devuelve [(número de página, texto)] de un PDF. Páginas sin texto se omiten."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i, text))
    return pages


class FastEmbedFunction(EmbeddingFunction):
    """Embeddings con un modelo de fastembed (corre en CPU con ONNX, sin PyTorch)."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.model = TextEmbedding(model_name)

    def __call__(self, input: Documents) -> Embeddings:
        return [vector.tolist() for vector in self.model.embed(list(input))]

    @staticmethod
    def name() -> str:
        return "rag-fastembed"

    def get_config(self) -> dict:
        return {"model_name": self.model_name}

    @staticmethod
    def build_from_config(config: dict) -> "FastEmbedFunction":
        return FastEmbedFunction(config["model_name"])


def collection_name(embeddings: str) -> str:
    """Una colección por modelo: vectores de modelos distintos no se pueden mezclar."""
    if embeddings == "default":
        return COLLECTION
    return f"{COLLECTION}-{re.sub(r'[^a-z0-9]+', '-', embeddings.split('/')[-1].lower())}"


def get_collection(embeddings: str | None = None, reset: bool = False):
    """Abre (o crea) la colección. Por defecto usa DEFAULT_EMBEDDINGS (fastembed); con
    RAG_EMBEDDINGS=default usa el modelo propio de Chroma (all-MiniLM-L6-v2, en inglés)."""
    embeddings = embeddings or os.environ.get("RAG_EMBEDDINGS", DEFAULT_EMBEDDINGS)
    client = chromadb.PersistentClient(path=DB_DIR)
    if reset:
        if collection_name(embeddings) in [c.name for c in client.list_collections()]:
            client.delete_collection(collection_name(embeddings))
        return None
    if embeddings == "default":
        return client.get_or_create_collection(COLLECTION)
    return client.get_or_create_collection(
        collection_name(embeddings), embedding_function=FastEmbedFunction(embeddings)
    )


# Inicio de un artículo de una norma: "ARTICULO 34. —", "ARTICULO 10 bis. —", "Art. 15.-".
# Sensible a mayúsculas a propósito: las menciones dentro del texto ("el artículo 4º",
# "art. 14 de la Ley") van en minúscula y no deben cortar.
ARTICLE_START = re.compile(r"(?:ART[IÍ]CULO|Art\.)\s*\d+\s*[°º]?\s*(?:bis|ter)?\s*[.:\-—]")
MIN_ARTICLES = 5      # con menos, el documento no es una norma: se parte por tamaño
HEADER_CHARS = 80     # cuánto del comienzo del artículo se repite en sus fragmentos siguientes


def page_at(page_starts: list[tuple[int, int]], offset: int) -> int:
    """Página donde cae un carácter, dado [(offset donde empieza la página, número)]."""
    page = page_starts[0][1]
    for start, number in page_starts:
        if start > offset:
            break
        page = number
    return page


def split_by_articles(pages: list[tuple[int, str]]) -> list[tuple[int, str]] | None:
    """Parte una norma en artículos, aunque un artículo cruce de página.

    Devuelve [(página, fragmento)], o None si el documento casi no tiene artículos. Un artículo
    largo se subdivide, y cada parte después de la primera lleva el comienzo del artículo
    ("ARTICULO 34. — Revocación de aceptación...") para no perder de qué trata.
    """
    text, page_starts = "", []
    for number, page_text in pages:
        page_starts.append((len(text), number))
        text += " ".join(page_text.split()) + " "
    cuts = [m.start() for m in ARTICLE_START.finditer(text)]
    if len(cuts) < MIN_ARTICLES:
        return None

    chunks = []
    bounds = [0, *cuts, len(text)]  # lo que hay antes del primer artículo (preámbulo) también va
    for start, end in zip(bounds, bounds[1:]):
        article = text[start:end].rstrip()
        if not article.strip():
            continue
        header = article[:HEADER_CHARS].rsplit(" ", 1)[0]
        for i, piece in enumerate(chunk_text(article)):
            page = page_at(page_starts, start + i * (CHUNK_SIZE - CHUNK_OVERLAP))
            chunks.append((page, piece if i == 0 else f"{header} [...] {piece}"))
    return chunks


def split_document(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Por artículo si es una norma; si no, por tamaño dentro de cada página."""
    return split_by_articles(pages) or [
        (number, chunk) for number, page_text in pages for chunk in chunk_text(page_text)
    ]


def ingest_pdf(path: Path, collection) -> int:
    """Indexa un PDF. Devuelve cuántos fragmentos guardó."""
    ids, documents, metadatas = [], [], []
    for i, (page_num, chunk) in enumerate(split_document(read_pdf(path))):
        ids.append(hashlib.sha1(f"{path.name}|{i}".encode()).hexdigest())
        documents.append(chunk)
        metadatas.append({"source": path.name, "page": page_num})
    if ids:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return len(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Indexa PDFs en ChromaDB")
    parser.add_argument("folder", type=Path, help="carpeta con PDFs")
    args = parser.parse_args()

    pdfs = sorted(args.folder.glob("*.pdf"))
    if not pdfs:
        print(f"No encontré PDFs en {args.folder}")
        return
    # Se reindexa desde cero: si cambia la forma de partir el texto, no quedan fragmentos viejos.
    get_collection(reset=True)
    collection = get_collection()
    for pdf in pdfs:
        n = ingest_pdf(pdf, collection)
        print(f"{pdf.name}: {n} fragmentos")
    print(f"Total en la colección: {collection.count()} fragmentos")


if __name__ == "__main__":
    main()
