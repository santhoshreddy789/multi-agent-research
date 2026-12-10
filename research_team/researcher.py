"""The researcher: find evidence for a question in local text files.

The researcher is the first agent. It loads ``.txt`` files, splits
them into chunks, embeds the chunks and the question with one local
model, and returns the best matches. Its only output is a typed
:class:`ResearchPackage` — the question plus the retrieved evidence,
and nothing else. The writer receives exactly this package; it never
sees the files or the scores the researcher did not pass on.
"""

from dataclasses import dataclass
from pathlib import Path

from research_team.retrieval import (
    SearchResult,
    TextEmbedder,
    chunk_documents,
    load_documents,
    retrieve,
)


@dataclass(frozen=True)
class ResearchPackage:
    """The explicit handoff from researcher to writer.

    ``evidence`` holds only the retrieved chunks (best first), each
    with a stable source ID such as ``notes.txt#2``. This package is
    the writer's whole world: if a fact is not in here, the writer
    must not use it.
    """

    question: str
    evidence: tuple[SearchResult, ...]

    @property
    def source_ids(self) -> tuple[str, ...]:
        return tuple(item.id for item in self.evidence)


class Researcher:
    """Search local ``.txt`` files and hand the evidence to the writer."""

    def __init__(self, embedder: TextEmbedder) -> None:
        self.embedder = embedder

    def research(
        self, question: str, path: str | Path, top_k: int = 3
    ) -> ResearchPackage:
        """Load, chunk, and search ``path``; return only the evidence.

        Raises the retrieval module's readable errors
        (:class:`~research_team.retrieval.LoadError`,
        :class:`~research_team.retrieval.EmbeddingError`, or
        :class:`~research_team.retrieval.RetrievalError`) and never
        returns a partial package.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("research question must not be blank.")
        documents = load_documents(path)
        chunks = chunk_documents(documents)
        results = retrieve(chunks, question, self.embedder, top_k=top_k)
        return ResearchPackage(
            question=question.strip(), evidence=tuple(results)
        )
