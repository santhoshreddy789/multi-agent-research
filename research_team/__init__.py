"""Research team: a researcher and a writer make a cited brief."""

from research_team.researcher import Researcher, ResearchPackage
from research_team.retrieval import (
    Chunk,
    Document,
    EmbeddingError,
    LoadError,
    RetrievalError,
    SearchResult,
    SentenceTransformerEmbedder,
    TextEmbedder,
    chunk_documents,
    load_documents,
    retrieve,
)
from research_team.writer import (
    BriefGenerator,
    BriefResult,
    BriefWriter,
    GeneratedBrief,
    OllamaBriefGenerator,
    WritingError,
    validate_generated_brief,
)

__version__ = "0.1.0"

__all__ = [
    "BriefGenerator",
    "BriefResult",
    "BriefWriter",
    "Chunk",
    "Document",
    "EmbeddingError",
    "GeneratedBrief",
    "LoadError",
    "OllamaBriefGenerator",
    "ResearchPackage",
    "Researcher",
    "RetrievalError",
    "SearchResult",
    "SentenceTransformerEmbedder",
    "TextEmbedder",
    "WritingError",
    "__version__",
    "chunk_documents",
    "load_documents",
    "retrieve",
    "validate_generated_brief",
]
