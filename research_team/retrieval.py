"""Find the most relevant chunks in local ``.txt`` files.

This module is adapted from the MIT-licensed ``rag-bot`` project:

- Source: https://github.com/santhoshreddy789/rag-bot
- Revision: ``606107af686e5e2dd3289dae51aecae7a9f4c376`` (``main``)
- Files adapted: ``rag_bot/loader.py``, ``rag_bot/chunker.py``,
  ``rag_bot/embedder.py``, and ``rag_bot/retriever.py``

Upstream copyright and license notice (MIT License):

Copyright (c) 2026 Santhosh G

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

What changed from rag-bot: the four modules are merged into one small
module for beginners, log/output wording is trimmed, and retrieval
returns plain ``SearchResult`` records for the researcher to hand to
the writer. The rules stay the same: load ``.txt`` files in sorted
order, split them into word-based chunks with overlap, embed with an
optional local model, and rank by exact cosine similarity.

The embedding model is optional and loaded lazily: importing this
module never imports ``sentence-transformers``. Install it only to
run a brief with::

    python -m pip install -e ".[embeddings]"

Nothing is stored between runs and no model is downloaded by the
tests or by CI — they use fake embedders instead.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DEVICE = "cpu"
DEFAULT_CHUNK_WORDS = 40
DEFAULT_OVERLAP_WORDS = 5


class LoadError(ValueError):
    """Raised when documents cannot be loaded from a path."""


class EmbeddingError(RuntimeError):
    """Raised when text cannot be embedded."""


class RetrievalError(RuntimeError):
    """Raised when chunks cannot be ranked for a question."""


@dataclass(frozen=True)
class Document:
    """One loaded text file, with a stable relative ``source`` path."""

    source: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """One piece of a document, with a stable ID for later citation."""

    source: str
    chunk_number: int
    text: str

    @property
    def id(self) -> str:
        return f"{self.source}#{self.chunk_number}"


@dataclass(frozen=True)
class EmbeddedChunk:
    """A chunk paired with its embedding vector, in input order."""

    chunk: Chunk
    vector: tuple[float, ...]

    @property
    def id(self) -> str:
        return self.chunk.id


@dataclass(frozen=True)
class SearchResult:
    """One chunk with its cosine score against the question, best first."""

    chunk: Chunk
    score: float

    @property
    def id(self) -> str:
        return self.chunk.id


@runtime_checkable
class TextEmbedder(Protocol):
    """Batch embedding interface shared by chunks and the question."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def _detail(exc: BaseException) -> str:
    """One-line error detail with no trailing period, for safe embedding."""
    return str(exc).strip().rstrip(".") or type(exc).__name__


# --- Loading (adapted from rag_bot/loader.py) -----------------------


def _read_document(path: Path, source: str) -> Document:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise LoadError(
            f"could not read {source} as UTF-8 text ({exc.reason}). "
            "Please save the file as UTF-8 and try again."
        ) from exc
    except OSError as exc:
        raise LoadError(f"could not read {source}: {exc.strerror or exc}") from exc
    return Document(source=source, text=text)


def load_documents(path: str | Path) -> list[Document]:
    """Load every ``.txt`` file under ``path`` in sorted order.

    ``path`` may be a single ``.txt`` file or a folder; folders are
    searched recursively. Files with no visible text are skipped.
    Raises :class:`LoadError` when the path does not exist, is not a
    ``.txt`` file, cannot be decoded as UTF-8, or has no usable text.
    """
    root = Path(path)
    if not root.exists():
        raise LoadError(f"path does not exist: {root}")

    documents: list[Document] = []
    if root.is_file():
        if root.suffix.lower() != ".txt":
            raise LoadError(f"expected a .txt file, got: {root}")
        documents.append(_read_document(root, root.name))
    elif root.is_dir():
        files = sorted(
            (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".txt"),
            key=lambda p: p.relative_to(root).as_posix(),
        )
        documents = [
            _read_document(p, p.relative_to(root).as_posix()) for p in files
        ]
    else:
        raise LoadError(f"path is neither a file nor a folder: {root}")

    usable = [doc for doc in documents if doc.text.strip()]
    if not usable:
        raise LoadError(
            f"no usable documents found in {root}: "
            "no .txt files with text were found."
        )
    return usable


# --- Chunking (adapted from rag_bot/chunker.py) ---------------------


def validate_chunk_settings(chunk_words: int, overlap_words: int) -> None:
    if chunk_words < 1:
        raise ValueError(f"chunk_words must be at least 1, got {chunk_words}.")
    if overlap_words < 0:
        raise ValueError(f"overlap_words must be at least 0, got {overlap_words}.")
    if overlap_words >= chunk_words:
        raise ValueError(
            f"overlap_words ({overlap_words}) must be smaller than "
            f"chunk_words ({chunk_words})."
        )


def chunk_text(
    text: str,
    source: str,
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    """Split ``text`` into chunks of at most ``chunk_words`` words.

    Each next chunk repeats the last ``overlap_words`` words of the
    previous chunk. The same input always gives the same chunks.
    """
    validate_chunk_settings(chunk_words, overlap_words)
    words = text.split()
    if not words:
        return []

    step = chunk_words - overlap_words
    chunks: list[Chunk] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(
            Chunk(
                source=source,
                chunk_number=len(chunks) + 1,
                text=" ".join(words[start:end]),
            )
        )
        if end == len(words):
            break
        start += step
    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    """Chunk every document, keeping document order and per-file numbering."""
    validate_chunk_settings(chunk_words, overlap_words)
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            chunk_text(
                document.text,
                source=document.source,
                chunk_words=chunk_words,
                overlap_words=overlap_words,
            )
        )
    return chunks


# --- Embedding (adapted from rag_bot/embedder.py) -------------------


def embed_chunks(
    chunks: Sequence[Chunk], embedder: TextEmbedder
) -> list[EmbeddedChunk]:
    """Embed every chunk in one batch, keeping vectors paired with IDs.

    Raises :class:`EmbeddingError` — never a partial result — when
    there are no chunks or the embedder returns malformed vectors.
    """
    if not chunks:
        raise EmbeddingError("no chunks to embed.")

    try:
        vectors = list(embedder.embed([chunk.text for chunk in chunks]))
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingError(
            f"embedding model failed to embed {len(chunks)} chunks: "
            f"{_detail(exc)}."
        ) from exc

    if len(vectors) != len(chunks):
        raise EmbeddingError(
            f"embedding model returned {len(vectors)} vectors for "
            f"{len(chunks)} chunks; refusing to pair them up."
        )

    embedded: list[EmbeddedChunk] = []
    dimension: int | None = None
    for chunk, vector in zip(chunks, vectors, strict=True):
        try:
            items = list(vector)
        except TypeError as exc:
            raise EmbeddingError(
                f"embedding model returned a malformed vector for {chunk.id}."
            ) from exc
        if not items:
            raise EmbeddingError(
                f"embedding model returned an empty vector for {chunk.id}."
            )
        values: list[float] = []
        for value in items:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingError(
                    f"embedding model returned a non-numeric value "
                    f"{value!r} for {chunk.id}."
                )
            if not math.isfinite(value):
                raise EmbeddingError(
                    f"embedding model returned a non-finite value "
                    f"for {chunk.id}."
                )
            values.append(float(value))
        if dimension is None:
            dimension = len(values)
        elif len(values) != dimension:
            raise EmbeddingError(
                f"embedding model returned a {len(values)}-value vector "
                f"for {chunk.id}, expected {dimension} values."
            )
        embedded.append(EmbeddedChunk(chunk=chunk, vector=tuple(values)))
    return embedded


class SentenceTransformerEmbedder:
    """Embed texts with a local Sentence Transformers model on CPU.

    The model is downloaded on first use if it is not already in the
    local cache, so the first run needs a network connection. Later
    runs reuse the cache; set ``HF_HUB_OFFLINE=1`` to run from the
    cache only and fail rather than download anything.
    """

    _model: "SentenceTransformer | None"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = DEFAULT_DEVICE,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load_model(self) -> "SentenceTransformer":
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "the optional sentence-transformers package is not "
                "installed, so local embeddings cannot run. Install it "
                'with: python -m pip install -e ".[embeddings]"'
            ) from exc
        try:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        except Exception as exc:
            raise EmbeddingError(
                f"could not load embedding model {self.model_name} "
                f"on {self.device}: {_detail(exc)}. The first run downloads "
                "the model and needs a network connection; later runs use "
                "the local cache, or set HF_HUB_OFFLINE=1 to use the "
                "cache only."
            ) from exc
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            raise EmbeddingError("no texts to embed.")
        model = self._load_model()
        try:
            encoded = model.encode(list(texts), show_progress_bar=False)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                f"embedding model {self.model_name} failed to embed "
                f"{len(texts)} texts: {_detail(exc)}."
            ) from exc
        rows = encoded.tolist() if hasattr(encoded, "tolist") else encoded
        vectors: list[list[float]] = []
        try:
            for row in rows:
                vector = [float(value) for value in row]
                if not all(math.isfinite(value) for value in vector):
                    raise EmbeddingError(
                        f"embedding model {self.model_name} returned "
                        "malformed embeddings: non-finite value."
                    )
                vectors.append(vector)
        except EmbeddingError:
            raise
        except (TypeError, ValueError) as exc:
            raise EmbeddingError(
                f"embedding model {self.model_name} returned malformed "
                f"embeddings: {_detail(exc)}."
            ) from exc
        return vectors


# --- Search (adapted from rag_bot/retriever.py) ---------------------


def _load_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise RetrievalError(
            "the optional NumPy package is not installed, so search "
            "cannot run. Install it with: "
            'python -m pip install -e ".[embeddings]"'
        ) from exc
    return np


def validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise RetrievalError(f"top_k must be a positive whole number, got {top_k!r}.")
    if top_k < 1:
        raise RetrievalError(f"top_k must be at least 1, got {top_k}.")
    return top_k


def _checked_vector(values: object, label: str, np) -> list[float]:
    malformed = f"{label} is malformed: expected an ordered list of numbers."
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise RetrievalError(malformed)
        items = values.tolist()
    elif isinstance(values, Sequence) and not isinstance(
        values, (str, bytes, bytearray)
    ):
        items = list(values)
    else:
        raise RetrievalError(malformed)
    if not items:
        raise RetrievalError(f"{label} is empty: expected at least one number.")
    checked: list[float] = []
    for value in items:
        if isinstance(value, bool) or isinstance(value, (str, bytes, bytearray)):
            raise RetrievalError(
                f"{label} is malformed: non-numeric value {value!r}."
            )
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RetrievalError(
                f"{label} is malformed: non-numeric value {value!r}."
            ) from exc
        if not math.isfinite(number):
            raise RetrievalError(f"{label} contains a non-finite value.")
        checked.append(number)
    return checked


def _unit_vector(values: list[float], label: str, np):
    """Scale-safe unit vector for cosine scoring."""
    array = np.array(values, dtype=float)
    scale = float(np.max(np.abs(array)))
    if scale == 0.0:
        raise RetrievalError(
            f"{label} has zero norm; cosine similarity needs a direction."
        )
    scaled = array / scale
    norm = float(np.linalg.norm(scaled))
    if not math.isfinite(norm):
        raise RetrievalError(f"{label} contains a non-finite value.")
    return scaled / norm


def search_chunks(
    embedded_chunks: Sequence[EmbeddedChunk],
    query_vector: Sequence[float],
    top_k: int = 3,
) -> list[SearchResult]:
    """Rank embedded chunks by exact cosine similarity, best first.

    Equal scores keep input order. Raises :class:`RetrievalError`
    for a non-positive limit, no chunks, or a malformed, empty,
    non-finite, wrong-length, or all-zero vector.
    """
    limit = validate_top_k(top_k)
    if not embedded_chunks:
        raise RetrievalError("no chunks to search.")

    np = _load_numpy()
    query = _checked_vector(query_vector, "query embedding", np)

    chunks: list[Chunk] = []
    rows: list[list[float]] = []
    for position, embedded in enumerate(embedded_chunks):
        try:
            chunk = embedded.chunk
            raw_vector = embedded.vector
        except AttributeError as exc:
            raise RetrievalError(
                f"chunk at position {position + 1} is malformed: "
                "expected an embedded chunk with a vector."
            ) from exc
        values = _checked_vector(raw_vector, f"embedding for {chunk.id}", np)
        if len(values) != len(query):
            raise RetrievalError(
                f"embedding for {chunk.id} has {len(values)} values, "
                f"expected {len(query)} values to match the "
                "query embedding."
            )
        chunks.append(chunk)
        rows.append(values)

    query_unit = _unit_vector(query, "query embedding", np)
    chunk_units = np.array(
        [
            _unit_vector(row, f"embedding for {chunk.id}", np)
            for chunk, row in zip(chunks, rows, strict=True)
        ]
    )
    scores = chunk_units @ query_unit
    if not bool(np.all(np.isfinite(scores))):
        raise RetrievalError("cosine scores are not finite values.")
    clipped = np.clip(scores, -1.0, 1.0)

    order = sorted(range(len(chunks)), key=lambda i: (-float(clipped[i]), i))
    results: list[SearchResult] = []
    for index in order[: min(limit, len(chunks))]:
        score = float(clipped[index])
        results.append(
            SearchResult(
                chunk=chunks[index], score=0.0 if score == 0 else score
            )
        )
    return results


def retrieve(
    chunks: Sequence[Chunk],
    query: str,
    embedder: TextEmbedder,
    top_k: int = 3,
) -> list[SearchResult]:
    """Embed chunks and the question with one embedder, then rank them.

    Raises :class:`RetrievalError` for a blank question or a
    non-positive limit before the embedder is called, and
    :class:`EmbeddingError` when embedding fails.
    """
    limit = validate_top_k(top_k)
    if not isinstance(query, str) or not query.strip():
        raise RetrievalError("question must not be blank.")
    question = query.strip()

    # Fail before spending time embedding when NumPy is missing.
    _load_numpy()
    embedded = embed_chunks(chunks, embedder)
    try:
        raw_vectors = embedder.embed([question])
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingError(
            f"embedding model failed to embed the question: {_detail(exc)}."
        ) from exc
    try:
        query_vectors = list(raw_vectors)
    except TypeError as exc:
        raise EmbeddingError(
            "embedding model returned malformed embeddings for the question."
        ) from exc
    if len(query_vectors) != 1:
        raise EmbeddingError(
            f"embedding model returned {len(query_vectors)} vectors "
            "for the question, expected 1; refusing to search."
        )
    return search_chunks(embedded, query_vectors[0], top_k=limit)
