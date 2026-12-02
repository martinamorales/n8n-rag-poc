import pytest

from rag.ingest import chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("hola mundo", size=100, overlap=10) == ["hola mundo"]


def test_chunks_overlap():
    chunks = chunk_text("abcdefghijklmno", size=10, overlap=3)
    assert chunks == ["abcdefghij", "hijklmno"]
    assert chunks[0][-3:] == chunks[1][:3]  # el final de uno es el inicio del otro


def test_whitespace_is_normalized():
    assert chunk_text("a\n\n  b\tc", size=100, overlap=0) == ["a b c"]


def test_empty_text_has_no_chunks():
    assert chunk_text("", size=10, overlap=2) == []


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("abc", size=5, overlap=5)


def test_each_embedding_model_gets_its_own_collection():
    from rag.ingest import collection_name

    assert collection_name("default") == "documentos"
    assert (
        collection_name("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        == "documentos-paraphrase-multilingual-minilm-l12-v2"
    )


# --- partir normas por artículo -------------------------------------------------------------

LEY = [
    (1, "LEY DE PRUEBA ARTICULO 1° — Objeto. Esta ley protege. ARTICULO 2. — Proveedor. Es quien vende."),
    (2, "ARTICULO 3. — Plazos. Se aplica el artículo 2 de esta ley. ARTICULO 10 bis. — Incumplimiento."),
    (3, "Art. 15.- Sin esclavos. ARTICULO 34. — Revocación de aceptación. El consumidor tiene derecho a "
        + "revocar la aceptación durante el " + "x " * 600 + "plazo de DIEZ (10) días corridos."),
]


def test_splits_at_each_article_and_keeps_its_page():
    from rag.ingest import split_by_articles

    chunks = split_by_articles(LEY)
    starts = [text.split(" — ")[0].split(".-")[0] for _, text in chunks]
    assert starts[:7] == ["LEY DE PRUEBA", "ARTICULO 1°", "ARTICULO 2.", "ARTICULO 3.",
                          "ARTICULO 10 bis.", "Art. 15", "ARTICULO 34."]
    assert chunks[3][0] == 2  # el artículo 3 está en la página 2


def test_lowercase_mentions_do_not_split():
    from rag.ingest import split_by_articles

    article_3 = split_by_articles(LEY)[3][1]
    assert "se aplica el artículo 2 de esta ley" in article_3.lower()


def test_long_article_pieces_repeat_its_header():
    from rag.ingest import split_by_articles

    pieces = [text for _, text in split_by_articles(LEY) if "Revocación" in text]
    assert len(pieces) > 1
    assert pieces[-1].startswith("ARTICULO 34. — Revocación de aceptación")
    assert "DIEZ (10) días" in pieces[-1]


def test_documents_without_articles_are_split_by_page():
    from rag.ingest import split_by_articles, split_document

    guia = [(1, "Introducción. " * 10), (2, "Las vacunas se aplican. " * 10)]
    assert split_by_articles(guia) is None
    assert [page for page, _ in split_document(guia)] == [1, 2]
