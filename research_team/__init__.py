"""Research team: a researcher, a writer, and a reviewer make a cited brief."""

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
from research_team.reviewer import (
    BriefReviewer,
    GeneratedReview,
    OllamaReviewGenerator,
    ReviewedBriefWriter,
    ReviewError,
    ReviewGenerator,
    ReviewVerdict,
    validate_generated_review,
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

__version__ = "0.2.0"

__all__ = [
    "BriefGenerator",
    "BriefResult",
    "BriefReviewer",
    "BriefWriter",
    "Chunk",
    "Document",
    "EmbeddingError",
    "GeneratedBrief",
    "GeneratedReview",
    "LoadError",
    "OllamaBriefGenerator",
    "OllamaReviewGenerator",
    "ResearchPackage",
    "Researcher",
    "RetrievalError",
    "ReviewError",
    "ReviewGenerator",
    "ReviewVerdict",
    "ReviewedBriefWriter",
    "SearchResult",
    "SentenceTransformerEmbedder",
    "TextEmbedder",
    "WritingError",
    "__version__",
    "chunk_documents",
    "load_documents",
    "retrieve",
    "validate_generated_brief",
    "validate_generated_review",
]
