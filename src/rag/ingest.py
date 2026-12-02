"""Etapa 1 del RAG: leer PDFs, partirlos en fragmentos y guardarlos en ChromaDB.

Uso:
    uv run python -m rag.ingest docs/          # indexa todos los PDFs de la carpeta
    uv run python -m rag.search "mi pregunta"  # prueba la búsqueda (sin LLM)
"""

import argparse
import hashlib
from pathlib import Path

import chromadb
from pypdf import PdfReader

DB_DIR = "chroma_db"          # carpeta donde Chroma guarda la base en disco
COLLECTION = "documentos"     # una "colección" es como una tabla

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


def get_collection():
    """Abre (o crea) la colección. Chroma calcula los embeddings solo, con un
    modelo local chico (all-MiniLM-L6-v2) que se descarga la primera vez."""
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_or_create_collection(COLLECTION)


def ingest_pdf(path: Path, collection) -> int:
    """Indexa un PDF. Devuelve cuántos fragmentos guardó."""
    ids, documents, metadatas = [], [], []
    for page_num, page_text in read_pdf(path):
        for j, chunk in enumerate(chunk_text(page_text)):
            # id determinístico: si reindexás el mismo PDF, se pisa en vez de duplicarse
            raw_id = f"{path.name}|{page_num}|{j}"
            ids.append(hashlib.sha1(raw_id.encode()).hexdigest())
            documents.append(chunk)
            metadatas.append({"source": path.name, "page": page_num})
    if ids:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return len(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Indexa PDFs en ChromaDB")
    parser.add_argument("folder", type=Path, help="carpeta con PDFs")
    args = parser.parse_args()

    collection = get_collection()
    pdfs = sorted(args.folder.glob("*.pdf"))
    if not pdfs:
        print(f"No encontré PDFs en {args.folder}")
        return
    for pdf in pdfs:
        n = ingest_pdf(pdf, collection)
        print(f"{pdf.name}: {n} fragmentos")
    print(f"Total en la colección: {collection.count()} fragmentos")


if __name__ == "__main__":
    main()
