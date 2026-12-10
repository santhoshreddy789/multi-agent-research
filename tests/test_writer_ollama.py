"""Ollama brief generator with a stub opener: no network in tests."""

import io
import json
from urllib.error import HTTPError, URLError

import pytest

from research_team.retrieval import Chunk, SearchResult
from research_team.writer import OllamaBriefGenerator, WritingError

EVIDENCE = [SearchResult(Chunk("cats.txt", 1, "cats sleep a lot"), 1.0)]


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


def test_generate_parses_structured_brief():
    seen = {}

    def opener(request, timeout=None):
        seen["url"] = request.full_url
        seen["timeout"] = timeout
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
    result = generator.generate("tell me about cats", EVIDENCE)
    assert result.brief == "Cats sleep a lot."
    assert result.cited_ids == ("cats.txt#1",)
    assert seen["url"] == "http://127.0.0.1:11434/api/chat"


def test_generate_404_says_pull_the_model():
    def opener(request, timeout=None):
        raise HTTPError(
            request.full_url, 404, "not found", {}, io.BytesIO(b"missing")
        )

    generator = OllamaBriefGenerator(opener=opener)
    with pytest.raises(WritingError, match=r"ollama pull llama3\.2:3b"):
        generator.generate("tell me about cats", EVIDENCE)


def test_generate_transport_error_is_actionable():
    def opener(request, timeout=None):
        raise URLError("connection refused")

    generator = OllamaBriefGenerator(opener=opener)
    with pytest.raises(WritingError, match="could not reach Ollama"):
        generator.generate("tell me about cats", EVIDENCE)
    with pytest.raises(WritingError, match="ollama serve"):
        generator.generate("tell me about cats", EVIDENCE)


def test_generate_rejects_malformed_json():
    def opener(request, timeout=None):
        return StubResponse(b"not json")

    generator = OllamaBriefGenerator(opener=opener)
    with pytest.raises(WritingError, match="malformed response"):
        generator.generate("tell me about cats", EVIDENCE)


def test_generate_rejects_non_object_message():
    def opener(request, timeout=None):
        payload = {"message": {"content": "[1, 2]"}}
        return StubResponse(json.dumps(payload).encode("utf-8"))

    generator = OllamaBriefGenerator(opener=opener)
    with pytest.raises(WritingError, match="not an object"):
        generator.generate("tell me about cats", EVIDENCE)


def test_non_loopback_base_url_is_refused():
    with pytest.raises(WritingError, match="loopback"):
        OllamaBriefGenerator(base_url="http://example.com:11434")


def test_blank_model_is_refused():
    with pytest.raises(WritingError, match="must not be blank"):
        OllamaBriefGenerator(model="  ")


def test_generate_rejects_blank_question_and_no_evidence():
    generator = OllamaBriefGenerator(opener=lambda req, timeout=None: None)
    with pytest.raises(WritingError, match="must not be blank"):
        generator.generate(" ", EVIDENCE)
    with pytest.raises(WritingError, match="no handed-off evidence"):
        generator.generate("tell me about cats", [])
