"""Researcher-to-writer handoff and brief validation, all with fakes."""

import pytest

from research_team.researcher import Researcher
from research_team.writer import (
    BriefWriter,
    GeneratedBrief,
    WritingError,
)


class FakeGenerator:
    """Returns one canned brief and records what it was handed."""

    def __init__(self, result):
        self.result = result
        self.seen_ids = None

    def generate(self, question, evidence):
        self.seen_ids = tuple(item.id for item in evidence)
        return self.result


@pytest.fixture
def package(embedder, docs_dir):
    researcher = Researcher(embedder)
    return researcher.research("  tell me about cats  ", docs_dir, top_k=2)


def test_researcher_hands_off_only_retrieved_evidence(package):
    assert package.question == "tell me about cats"
    assert package.source_ids == ("cats.txt#1", "dogs.txt#1")
    assert package.evidence[0].chunk.text.startswith("cats sleep")


def test_writer_sees_exactly_the_handed_off_evidence(package):
    generator = FakeGenerator(
        GeneratedBrief("Cats sleep in sunny spots.", ("cats.txt#1",), False)
    )
    result = BriefWriter(generator).write(package)
    assert generator.seen_ids == package.source_ids
    assert result.cited_ids == ("cats.txt#1",)
    assert result.checked_ids == package.source_ids
    assert not result.unsupported


def test_writer_abstains_with_checked_sources(package):
    generator = FakeGenerator(
        GeneratedBrief("should be dropped", ("cats.txt#1",), True)
    )
    result = BriefWriter(generator).write(package)
    assert result.unsupported
    assert result.brief == ""
    assert result.cited_ids == ()
    assert result.checked_ids == package.source_ids


def test_writer_rejects_unknown_citation(package):
    generator = FakeGenerator(
        GeneratedBrief("Cats are great.", ("birds.txt#1",), False)
    )
    with pytest.raises(WritingError, match="not one of the handed-off"):
        BriefWriter(generator).write(package)


def test_writer_rejects_brief_without_citations(package):
    generator = FakeGenerator(GeneratedBrief("Cats are great.", (), False))
    with pytest.raises(WritingError, match="without any citations"):
        BriefWriter(generator).write(package)


def test_writer_rejects_inline_citation_markers(package):
    generator = FakeGenerator(
        GeneratedBrief("Cats sleep [cats.txt#1].", ("cats.txt#1",), False)
    )
    with pytest.raises(WritingError, match="citation markers"):
        BriefWriter(generator).write(package)


def test_writer_rejects_fake_sources_heading(package):
    generator = FakeGenerator(
        GeneratedBrief(
            "Cats sleep.\n\nSources:\n- cats.txt#1", ("cats.txt#1",), False
        )
    )
    with pytest.raises(WritingError, match="citation markers"):
        BriefWriter(generator).write(package)


def test_writer_dedupes_cited_ids(package):
    generator = FakeGenerator(
        GeneratedBrief(
            "Cats sleep and drink water.",
            ("cats.txt#1", "cats.txt#1"),
            False,
        )
    )
    result = BriefWriter(generator).write(package)
    assert result.cited_ids == ("cats.txt#1",)


def test_writer_propagates_generator_failure(package):
    class BrokenGenerator:
        def generate(self, question, evidence):
            raise WritingError("could not reach Ollama example.")

    with pytest.raises(WritingError, match="could not reach Ollama"):
        BriefWriter(BrokenGenerator()).write(package)
