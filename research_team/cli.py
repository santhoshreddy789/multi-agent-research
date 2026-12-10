"""Command line: ``python -m research_team brief "<question>"``.

The ``brief`` command runs the three roles in order: the researcher
searches local ``.txt`` files and hands only the matching evidence
to the writer, the writer returns a cited brief or abstains, and a
reviewer then checks any draft against the question and the same
evidence — accepting it, or sending it back for exactly one
rewrite. Errors are printed as one readable line on stderr with no
partial brief on stdout.
"""

import argparse
import sys
from collections.abc import Sequence

from research_team.researcher import Researcher
from research_team.retrieval import (
    EmbeddingError,
    LoadError,
    RetrievalError,
    SentenceTransformerEmbedder,
)
from research_team.reviewer import (
    BriefReviewer,
    OllamaReviewGenerator,
    ReviewedBriefWriter,
    ReviewError,
)
from research_team.writer import (
    BriefWriter,
    OllamaBriefGenerator,
    WritingError,
    format_result,
)

DEFAULT_PATH = "examples/docs"
DEFAULT_TOP_K = 3


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m research_team",
        description=(
            "A tiny research team: a researcher searches local .txt "
            "files and hands the evidence to a writer, who returns a "
            "short cited brief or abstains; a reviewer then checks "
            "the draft and allows at most one rewrite."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    brief = subparsers.add_parser(
        "brief",
        help="write a cited brief answering a research question",
        description=(
            "Search local .txt files for a research question, write "
            "a short brief that cites the evidence it used (or "
            "abstain when the evidence cannot answer), and have a "
            "reviewer check the draft against the same evidence, "
            "allowing at most one rewrite."
        ),
    )
    brief.add_argument("question", help="the research question to answer")
    brief.add_argument(
        "--path",
        default=DEFAULT_PATH,
        help=(
            "a .txt file or a folder of .txt files to search "
            f"(default: {DEFAULT_PATH})"
        ),
    )
    brief.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=(
            "how many best-matching chunks to hand to the writer "
            f"(default: {DEFAULT_TOP_K})"
        ),
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    researcher: Researcher | None = None,
    writer: BriefWriter | None = None,
    reviewer: BriefReviewer | None = None,
) -> int:
    """Run the CLI and return the process exit code.

    ``researcher``, ``writer``, and ``reviewer`` are injectable so
    tests can run the whole command with fake components — no
    network, no model downloads, and no keys.
    """
    args = _build_parser().parse_args(argv)

    if args.command == "brief":
        if researcher is None:
            researcher = Researcher(SentenceTransformerEmbedder())
        if writer is None:
            writer = BriefWriter(OllamaBriefGenerator())
        if reviewer is None:
            reviewer = BriefReviewer(OllamaReviewGenerator())
        reviewed_writer = ReviewedBriefWriter(writer, reviewer)
        try:
            package = researcher.research(
                args.question, args.path, top_k=args.top_k
            )
            result = reviewed_writer.write(package)
        except (
            LoadError,
            EmbeddingError,
            RetrievalError,
            WritingError,
            ReviewError,
            ValueError,
        ) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(format_result(result))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
