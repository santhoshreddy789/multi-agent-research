"""End-to-end CLI with injected fakes: no network, no model downloads."""

from research_team.cli import main
from research_team.researcher import Researcher
from research_team.reviewer import BriefReviewer, GeneratedReview
from research_team.writer import BriefWriter, GeneratedBrief


class FakeGenerator:
    def __init__(self, result):
        self.result = result

    def generate(self, question, evidence, *, feedback=None, draft=None):
        return self.result


class AcceptingReviewGenerator:
    def review(self, question, evidence, brief, cited_ids):
        return GeneratedReview(True, "")


def run_brief(
    tmp_path,
    embedder,
    generated,
    question="tell me about cats",
    top_k=2,
    reviewer=None,
):
    researcher = Researcher(embedder)
    writer = BriefWriter(FakeGenerator(generated))
    if reviewer is None:
        reviewer = BriefReviewer(AcceptingReviewGenerator())
    return main(
        [
            "brief",
            question,
            "--path",
            str(tmp_path),
            "--top-k",
            str(top_k),
        ],
        researcher=researcher,
        writer=writer,
        reviewer=reviewer,
    )


def test_brief_prints_cited_brief(embedder, docs_dir, capsys):
    rc = run_brief(
        docs_dir,
        embedder,
        GeneratedBrief("Cats sleep in sunny spots.", ("cats.txt#1",), False),
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "Question: tell me about cats" in out
    assert "Cats sleep in sunny spots." in out
    assert "Sources:" in out
    assert "- cats.txt#1" in out


def test_brief_abstention_shows_checked_sources(embedder, docs_dir, capsys):
    rc = run_brief(
        docs_dir,
        embedder,
        GeneratedBrief("", (), True),
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "does not support an answer" in out
    assert "Checked sources:" in out
    assert "- cats.txt#1" in out
    assert "- dogs.txt#1" in out


def test_missing_path_errors_without_partial_brief(embedder, tmp_path, capsys):
    rc = run_brief(
        tmp_path / "missing",
        embedder,
        GeneratedBrief("Cats sleep.", ("cats.txt#1",), False),
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert captured.err.startswith("Error: path does not exist")


def test_bad_top_k_errors_without_partial_brief(embedder, docs_dir, capsys):
    rc = run_brief(
        docs_dir,
        embedder,
        GeneratedBrief("Cats sleep.", ("cats.txt#1",), False),
        top_k=0,
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert "top_k must be at least 1" in captured.err


def test_invalid_citation_errors_without_partial_brief(embedder, docs_dir, capsys):
    rc = run_brief(
        docs_dir,
        embedder,
        GeneratedBrief("Birds fly south.", ("birds.txt#1",), False),
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert "not one of the handed-off" in captured.err
