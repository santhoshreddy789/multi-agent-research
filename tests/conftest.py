"""Shared fakes: a keyword embedder, so tests need no model download."""

import pytest


class KeywordEmbedder:
    """Embed text as word counts over a fixed vocabulary.

    A text about cats becomes ``[2, 0]`` with the default vocabulary,
    so cosine ranking in tests is predictable without any real model.
    """

    def __init__(self, vocab=("cat", "dog")) -> None:
        self.vocab = vocab

    def embed(self, texts):
        return [
            [float(text.lower().count(word)) for word in self.vocab]
            for text in texts
        ]


@pytest.fixture
def embedder() -> KeywordEmbedder:
    return KeywordEmbedder()


@pytest.fixture
def docs_dir(tmp_path):
    """A folder with one cat file and one dog file."""
    (tmp_path / "cats.txt").write_text(
        "cats sleep in sunny spots. cats drink water every day.\n",
        encoding="utf-8",
    )
    (tmp_path / "dogs.txt").write_text(
        "dogs bark at mail carriers. dogs chase balls in parks.\n",
        encoding="utf-8",
    )
    return tmp_path
