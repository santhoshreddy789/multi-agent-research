"""Reviewer flow with counting fakes: no network, no model downloads.

The counting fakes are the point of most tests here. They record
every call, so a test can prove the flow made exactly the model
calls it should — one draft, at most one review, at most one
rewrite — and no extra calls hiding behind a passing result.
"""

import json
from urllib.error import URLError

import pytest

from research_team.cli import main
from research_team.researcher import Researcher
from research_team.retrieval import Chunk, SearchResult
from research_team.reviewer import (
    MAX_FEEDBACK_CHARS,
    REVIEW_SCHEMA,
    BriefReviewer,
    GeneratedReview,
    OllamaReviewGenerator,
    ReviewedBriefWriter,
    ReviewError,
)
from research_team.writer import (
    BriefResult,
    BriefWriter,
    GeneratedBrief,
    OllamaBriefGenerator,
    WritingError,
)

FEEDBACK = (
    "Remove the claim about flying south; the evidence only "
    "covers sleeping and drinking water."
)
DRAFT = GeneratedBrief(
    "Cats sleep in sunny spots and fly south.", ("cats.txt#1",), False
)
REVISED = GeneratedBrief(
    "Cats sleep in sunny spots and drink water every day.",
    ("cats.txt#1",),
    False,
)


class CountingWriterGenerator:
    """Returns queued briefs in order and records every call."""

    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def generate(self, question, evidence, *, feedback=None, draft=None):
        self.calls.append(
            {
                "question": question,
                "evidence_ids": tuple(item.id for item in evidence),
                "feedback": feedback,
                "draft": draft,
            }
        )
        return self.results.pop(0)


class CountingReviewGenerator:
    """Returns one canned review and records every call."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def review(self, question, evidence, brief, cited_ids):
        self.calls.append(
            {
                "question": question,
                "evidence_ids": tuple(item.id for item in evidence),
                "brief": brief,
                "cited_ids": tuple(cited_ids),
            }
        )
        return self.result


@pytest.fixture
def package(embedder, docs_dir):
    return Researcher(embedder).research(
        "tell me about cats", docs_dir, top_k=2
    )


def make_team(writer_results, review_result):
    writer_generator = CountingWriterGenerator(writer_results)
    review_generator = CountingReviewGenerator(review_result)
    team = ReviewedBriefWriter(
        BriefWriter(writer_generator), BriefReviewer(review_generator)
    )
    return team, writer_generator, review_generator


def test_accepted_draft_is_final_without_rewrite(package):
    team, writer_generator, review_generator = make_team(
        [DRAFT], GeneratedReview(True, "")
    )
    result = team.write(package)
    assert result.brief == DRAFT.brief
    assert result.cited_ids == ("cats.txt#1",)
    assert not result.unsupported
    assert len(writer_generator.calls) == 1
    assert writer_generator.calls[0]["feedback"] is None
    assert len(review_generator.calls) == 1
    seen = review_generator.calls[0]
    assert seen["question"] == package.question
    assert seen["evidence_ids"] == package.source_ids
    assert seen["brief"] == DRAFT.brief
    assert seen["cited_ids"] == ("cats.txt#1",)


def test_rejection_gets_exactly_one_rewrite_with_same_evidence(package):
    team, writer_generator, review_generator = make_team(
        [DRAFT, REVISED], GeneratedReview(False, FEEDBACK)
    )
    result = team.write(package)
    assert result.brief == REVISED.brief
    assert result.cited_ids == ("cats.txt#1",)
    assert result.checked_ids == package.source_ids
    assert len(writer_generator.calls) == 2
    rewrite = writer_generator.calls[1]
    assert rewrite["evidence_ids"] == package.source_ids
    assert rewrite["question"] == package.question
    assert rewrite["feedback"] == FEEDBACK
    assert rewrite["draft"] == DRAFT.brief
    # No loop: the revision is final without a second review.
    assert len(review_generator.calls) == 1


def test_writer_abstention_is_preserved_without_review(package):
    team, writer_generator, review_generator = make_team(
        [GeneratedBrief("", (), True)], GeneratedReview(False, FEEDBACK)
    )
    result = team.write(package)
    assert result.unsupported
    assert result.brief == ""
    assert result.cited_ids == ()
    assert result.checked_ids == package.source_ids
    assert len(writer_generator.calls) == 1
    assert review_generator.calls == []


def test_revised_abstention_is_final(package):
    team, writer_generator, review_generator = make_team(
        [DRAFT, GeneratedBrief("", (), True)],
        GeneratedReview(False, FEEDBACK),
    )
    result = team.write(package)
    assert result.unsupported
    assert result.checked_ids == package.source_ids
    assert len(writer_generator.calls) == 2
    assert len(review_generator.calls) == 1


def test_rejection_without_feedback_fails_without_rewrite(package):
    team, writer_generator, review_generator = make_team(
        [DRAFT, REVISED], GeneratedReview(False, "   ")
    )
    with pytest.raises(ReviewError, match="without any feedback"):
        team.write(package)
    assert len(writer_generator.calls) == 1
    assert len(review_generator.calls) == 1


def test_acceptance_with_feedback_fails_clearly(package):
    team, writer_generator, _ = make_team(
        [DRAFT, REVISED], GeneratedReview(True, "redo the ending")
    )
    with pytest.raises(ReviewError, match="contradictory"):
        team.write(package)
    assert len(writer_generator.calls) == 1


def test_invalid_review_shape_fails_clearly(package):
    team, writer_generator, _ = make_team([DRAFT], {"accepted": True})
    with pytest.raises(ReviewError, match="malformed response"):
        team.write(package)
    assert len(writer_generator.calls) == 1


def test_non_boolean_acceptance_fails_clearly(package):
    team, writer_generator, _ = make_team(
        [DRAFT], GeneratedReview("yes", "")
    )
    with pytest.raises(ReviewError, match="accepted must be true or false"):
        team.write(package)
    assert len(writer_generator.calls) == 1


def test_overlong_feedback_fails_clearly(package):
    team, writer_generator, _ = make_team(
        [DRAFT], GeneratedReview(False, "x" * (MAX_FEEDBACK_CHARS + 1))
    )
    with pytest.raises(ReviewError, match="longer than"):
        team.write(package)
    assert len(writer_generator.calls) == 1


def test_revised_unknown_citation_fails_validation(package):
    bad_revision = GeneratedBrief("Birds fly south.", ("birds.txt#1",), False)
    team, writer_generator, review_generator = make_team(
        [DRAFT, bad_revision], GeneratedReview(False, FEEDBACK)
    )
    with pytest.raises(WritingError, match="not one of the handed-off"):
        team.write(package)
    assert len(writer_generator.calls) == 2
    assert len(review_generator.calls) == 1


def test_invalid_first_draft_fails_before_review(package):
    team, writer_generator, review_generator = make_team(
        [GeneratedBrief("Birds fly south.", ("birds.txt#1",), False)],
        GeneratedReview(True, ""),
    )
    with pytest.raises(WritingError, match="not one of the handed-off"):
        team.write(package)
    assert len(writer_generator.calls) == 1
    assert review_generator.calls == []


def test_reviewer_refuses_to_review_an_abstention(package):
    generator = CountingReviewGenerator(GeneratedReview(True, ""))
    abstention = BriefResult(
        question=package.question,
        brief="",
        cited_ids=(),
        checked_ids=package.source_ids,
        unsupported=True,
    )
    with pytest.raises(ReviewError, match="cannot review an abstention"):
        BriefReviewer(generator).review(package, abstention)
    assert generator.calls == []


def test_rewrite_with_blank_feedback_never_calls_generator(package):
    generator = CountingWriterGenerator([REVISED])
    draft = BriefResult(
        question=package.question,
        brief=DRAFT.brief,
        cited_ids=DRAFT.cited_ids,
        checked_ids=package.source_ids,
        unsupported=False,
    )
    with pytest.raises(WritingError, match="feedback must not be blank"):
        BriefWriter(generator).rewrite(package, draft, "   ")
    assert generator.calls == []


class StubResponse:
    def __init__(self, body: bytes):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        return self._body if size is None or size < 0 else self._body[:size]


def chat_body(content) -> bytes:
    payload = {"message": {"content": json.dumps(content)}}
    return json.dumps(payload).encode("utf-8")


EVIDENCE = [SearchResult(Chunk("cats.txt", 1, "cats sleep a lot"), 1.0)]


def test_ollama_review_sends_question_evidence_and_draft():
    seen = {}

    def opener(request, timeout=None):
        seen["url"] = request.full_url
        seen["payload"] = json.loads(request.data.decode("utf-8"))
        return StubResponse(
            chat_body({"accepted": True, "feedback": "  "})
        )

    generator = OllamaReviewGenerator(opener=opener)
    result = generator.review(
        "tell me about cats", EVIDENCE, "Cats sleep a lot.", ("cats.txt#1",)
    )
    assert result.accepted
    assert result.feedback == ""
    assert seen["url"] == "http://127.0.0.1:11434/api/chat"
    assert seen["payload"]["format"] == REVIEW_SCHEMA
    user = json.loads(seen["payload"]["messages"][1]["content"])
    assert user["question"] == "tell me about cats"
    assert user["evidence"] == [
        {"source_id": "cats.txt#1", "text": "cats sleep a lot"}
    ]
    assert user["draft_brief"] == "Cats sleep a lot."
    assert user["draft_cited_ids"] == ["cats.txt#1"]


def test_ollama_review_rejects_malformed_message():
    def opener(request, timeout=None):
        return StubResponse(chat_body({"accepted": "yes", "feedback": ""}))

    generator = OllamaReviewGenerator(opener=opener)
    with pytest.raises(ReviewError, match="accepted was not true or false"):
        generator.review(
            "tell me about cats", EVIDENCE, "Cats sleep.", ("cats.txt#1",)
        )


def test_ollama_review_transport_error_is_actionable():
    def opener(request, timeout=None):
        raise URLError("connection refused")

    generator = OllamaReviewGenerator(opener=opener)
    with pytest.raises(ReviewError, match="could not reach Ollama"):
        generator.review(
            "tell me about cats", EVIDENCE, "Cats sleep.", ("cats.txt#1",)
        )


def test_ollama_review_refuses_non_loopback_and_blank_draft():
    with pytest.raises(ReviewError, match="loopback"):
        OllamaReviewGenerator(base_url="http://example.com:11434")
    generator = OllamaReviewGenerator(opener=lambda req, timeout=None: None)
    with pytest.raises(ReviewError, match="must not be blank"):
        generator.review(
            "tell me about cats", EVIDENCE, "  ", ("cats.txt#1",)
        )
    with pytest.raises(ReviewError, match="at least one source"):
        generator.review("tell me about cats", EVIDENCE, "Cats sleep.", ())


def test_ollama_writer_rewrite_prompt_carries_feedback_and_draft():
    seen = {}

    def opener(request, timeout=None):
        seen["payload"] = json.loads(request.data.decode("utf-8"))
        return StubResponse(
            chat_body(
                {
                    "brief": "Cats sleep a lot.",
                    "cited_ids": ["cats.txt#1"],
                    "unsupported": False,
                }
            )
        )

    generator = OllamaBriefGenerator(opener=opener)
    result = generator.generate(
        "tell me about cats",
        EVIDENCE,
        feedback=FEEDBACK,
        draft="Cats sleep and fly.",
    )
    assert result.brief == "Cats sleep a lot."
    user = json.loads(seen["payload"]["messages"][1]["content"])
    assert user["reviewer_feedback"] == FEEDBACK
    assert user["draft_brief"] == "Cats sleep and fly."
    assert user["evidence"] == [
        {"source_id": "cats.txt#1", "text": "cats sleep a lot"}
    ]
    system = seen["payload"]["messages"][0]["content"]
    assert "rewriting a draft" in system


class CountingResearcher(Researcher):
    def __init__(self, embedder):
        super().__init__(embedder)
        self.research_calls = 0

    def research(self, question, path, top_k=3):
        self.research_calls += 1
        return super().research(question, path, top_k=top_k)


def run_cli(embedder, docs_dir, writer_generator, review_generator):
    researcher = CountingResearcher(embedder)
    capsys_run = main(
        [
            "brief",
            "tell me about cats",
            "--path",
            str(docs_dir),
            "--top-k",
            "2",
        ],
        researcher=researcher,
        writer=BriefWriter(writer_generator),
        reviewer=BriefReviewer(review_generator),
    )
    return capsys_run, researcher


def test_cli_rewrites_once_without_new_retrieval(embedder, docs_dir, capsys):
    writer_generator = CountingWriterGenerator([DRAFT, REVISED])
    review_generator = CountingReviewGenerator(
        GeneratedReview(False, FEEDBACK)
    )
    rc, researcher = run_cli(
        embedder, docs_dir, writer_generator, review_generator
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert REVISED.brief in out
    assert DRAFT.brief not in out
    assert "- cats.txt#1" in out
    # One retrieval, one draft, one review, one rewrite.
    assert researcher.research_calls == 1
    assert len(writer_generator.calls) == 2
    assert len(review_generator.calls) == 1


def test_cli_abstention_never_calls_reviewer(embedder, docs_dir, capsys):
    writer_generator = CountingWriterGenerator(
        [GeneratedBrief("", (), True)]
    )
    review_generator = CountingReviewGenerator(
        GeneratedReview(False, FEEDBACK)
    )
    rc, researcher = run_cli(
        embedder, docs_dir, writer_generator, review_generator
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "does not support an answer" in out
    assert "Checked sources:" in out
    assert researcher.research_calls == 1
    assert len(writer_generator.calls) == 1
    assert review_generator.calls == []
