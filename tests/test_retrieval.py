"""Load, chunk, embed, and search — with a fake embedder, no downloads."""

import pytest

from research_team.retrieval import (
    Chunk,
    EmbeddedChunk,
    EmbeddingError,
    LoadError,
    RetrievalError,
    chunk_documents,
    chunk_text,
    embed_chunks,
    load_documents,
    retrieve,
    search_chunks,
)


def test_load_single_file(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("hello cats\n", encoding="utf-8")
    docs = load_documents(path)
    assert [(d.source, d.text.strip()) for d in docs] == [("note.txt", "hello cats")]


def test_load_folder_is_sorted_and_recursive(tmp_path):
    (tmp_path / "b.txt").write_text("second\n", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.txt").write_text("first\n", encoding="utf-8")
    (tmp_path / "ignore.md").write_text("not text\n", encoding="utf-8")
    sources = [d.source for d in load_documents(tmp_path)]
    assert sources == ["b.txt", "sub/a.txt"]


def test_load_missing_path(tmp_path):
    with pytest.raises(LoadError, match="path does not exist"):
        load_documents(tmp_path / "nope")


def test_load_rejects_non_txt_file(tmp_path):
    path = tmp_path / "note.md"
    path.write_text("hello\n", encoding="utf-8")
    with pytest.raises(LoadError, match=r"expected a \.txt file"):
        load_documents(path)


def test_load_rejects_empty_folder(tmp_path):
    with pytest.raises(LoadError, match="no usable documents"):
        load_documents(tmp_path)


def test_load_rejects_bad_utf8(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_bytes(b"\xff\xfe not utf-8")
    with pytest.raises(LoadError, match="UTF-8"):
        load_documents(path)


def test_chunk_ids_are_stable_and_numbered():
    chunks = chunk_text(
        "one two three four five", "a.txt", chunk_words=2, overlap_words=1
    )
    assert [c.id for c in chunks] == ["a.txt#1", "a.txt#2", "a.txt#3", "a.txt#4"]
    assert chunks[0].text == "one two"
    assert chunks[1].text == "two three"
    assert chunks[3].text == "four five"


def test_chunk_documents_keeps_per_file_numbering(docs_dir):
    chunks = chunk_documents(load_documents(docs_dir))
    assert [c.id for c in chunks] == ["cats.txt#1", "dogs.txt#1"]


def test_search_ranks_best_match_first():
    embedded = [
        EmbeddedChunk(Chunk("dogs.txt", 1, "dogs bark"), (0.0, 1.0)),
        EmbeddedChunk(Chunk("cats.txt", 1, "cats sleep"), (1.0, 0.0)),
    ]
    results = search_chunks(embedded, (1.0, 0.0), top_k=1)
    assert [r.id for r in results] == ["cats.txt#1"]
    assert results[0].score == pytest.approx(1.0)


def test_search_rejects_zero_vector():
    embedded = [EmbeddedChunk(Chunk("cats.txt", 1, "cats"), (0.0, 0.0))]
    with pytest.raises(RetrievalError, match="zero norm"):
        search_chunks(embedded, (1.0, 0.0))


def test_search_rejects_bad_top_k():
    embedded = [EmbeddedChunk(Chunk("cats.txt", 1, "cats"), (1.0, 0.0))]
    with pytest.raises(RetrievalError, match="top_k must be at least 1"):
        search_chunks(embedded, (1.0, 0.0), top_k=0)


def test_retrieve_rejects_blank_question(embedder, docs_dir):
    chunks = chunk_documents(load_documents(docs_dir))
    with pytest.raises(RetrievalError, match="must not be blank"):
        retrieve(chunks, "  ", embedder)


def test_embed_chunks_rejects_wrong_vector_count():
    class ShortEmbedder:
        def embed(self, texts):
            return [[1.0, 0.0]]

    chunks = [Chunk("a.txt", 1, "one"), Chunk("b.txt", 1, "two")]
    with pytest.raises(EmbeddingError, match="refusing to pair"):
        embed_chunks(chunks, ShortEmbedder())
