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
