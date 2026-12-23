"""
The embedder must see the WHOLE chunk.

fastembed ships MiniLM with a tokenizer capped at 128 tokens and applies that cap
silently, while the chunker emits 220-token chunks. In the packaged app 42% of
indexed text never reached the embedder, and nothing noticed because keyword search
and the reranker still read the full chunk.
"""

import pytest

import config
from src.embeddings import Embedder


@pytest.fixture(scope="module")
def embedder():
    return Embedder(config.EMBEDDING_MODEL)


def test_tail_of_a_full_size_chunk_affects_its_vector(embedder):
    head = "alpha " * 140                       # already past the old 128 cap
    a, b = embedder.encode([head + "refund policy " * 35, head + "zebra banana " * 35])
    assert float(a @ b) < 0.999, "text after the cap is being ignored"


def test_reported_limit_is_the_real_one(embedder):
    """The chunker trusts this number, so it must come from the tokenizer."""
    assert embedder.get_max_seq_length() == embedder._get().model.tokenizer.truncation["max_length"]
    assert embedder.get_max_seq_length() >= config.CHUNK_TOKENS


def test_chunking_tokenizer_reports_true_lengths(embedder):
    """Padding or truncation here would make every chunk look the same size."""
    tok = embedder.get_tokenizer()
    assert len(tok.encode("three little words", add_special_tokens=False).ids) == 3
    assert len(tok.encode("word " * 1000, add_special_tokens=False).ids) == 1000
