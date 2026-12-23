"""
tests/test_general_fallback.py
──────────────────────────────
The general-knowledge fallback: when the documents can't answer (empty index,
nothing retrieved, or an abstained grounded answer), and config.GENERAL_FALLBACK
is on, answer from the model's general knowledge — clearly flagged as ungrounded.
Grounded answers with sufficient context stay grounded and cited.

The LLM and retrieval are stubbed, so these are fast and need no Ollama / no
embedding model.
"""

import pytest

import config
from src.rag_pipeline import RAGPipeline, is_refusal

GENERAL_ANSWER = "Not in your documents — from general knowledge: yes."
ABSTENTION = "I couldn't find a clear answer in the uploaded documents."


@pytest.fixture
def pipe(tmp_path):
    u = tmp_path / "u"; v = tmp_path / "v"; u.mkdir(); v.mkdir()
    p = RAGPipeline(uploads_dir=str(u), vectorstore_dir=str(v))
    p.llm.generate_general = lambda q, h=None, **kw: GENERAL_ANSWER
    return p


@pytest.fixture(autouse=True)
def restore_flag():
    saved = config.GENERAL_FALLBACK
    yield
    config.GENERAL_FALLBACK = saved


def _chunk(text="the plant grows in shade", src="doc.txt"):
    return {"text": text, "source_file": src, "chunk_index": 0,
            "total_chunks": 1, "page_number": None, "chunk_id": "doc_x"}


@pytest.mark.parametrize("text", [
    ABSTENTION,
    "I couldn’t find a clear answer.",                       # curly apostrophe
    "The context does not specify the number of engineers.",
    "The number of engineers is not specified in the given context.",
    "The provided documents don't mention a price.",
    "There is no information about salaries in the excerpts.",
    "Based on the provided documents, there is no specific outcome that covers this.\n\n"
    "The documents mention:\n* a related topic " + "x" * 500,       # Qwen3.5 explains itself
    "Based on the context, the allowance is **not explicitly stated**.",
])
def test_paraphrased_refusals_are_recognised(text):
    assert is_refusal(text)


@pytest.mark.parametrize("text", [
    "The plant grows 23 cm tall.",
    "The rate is 67 cents. The text does not mention 2025.",
    "Attackers can't guess it.",
    "The document says users should not share passwords.",
])
def test_answers_are_not_mistaken_for_refusals(text):
    assert not is_refusal(text)


def test_empty_index_fallback_on(pipe):
    config.GENERAL_FALLBACK = True
    r = pipe.query("is the plant beneficial to humans?")
    assert r.general_fallback is True
    assert r.grounded is False
    assert r.no_retrieval is True
    assert r.sources == []
    assert r.answer == GENERAL_ANSWER


def test_empty_index_fallback_off_refuses(pipe):
    config.GENERAL_FALLBACK = False
    r = pipe.query("is the plant beneficial to humans?")
    assert r.general_fallback is False
    assert r.no_retrieval is True
    assert r.grounded is False
    assert r.answer != GENERAL_ANSWER   # the refusal message, not a general answer


def test_grounded_answer_stays_grounded(pipe, monkeypatch):
    config.GENERAL_FALLBACK = True
    monkeypatch.setattr(pipe.vector_store, "chunk_count", lambda: 1)
    monkeypatch.setattr(pipe, "retrieve", lambda q, **k: [(_chunk(), 0.9)])
    pipe.llm.generate = lambda prompt, **kw: "The plant grows 23 cm tall [1]. It is blue [4]."
    r = pipe.query("How tall does the plant grow?")
    assert r.grounded is True
    assert r.general_fallback is False
    assert len(r.sources) == 1
    assert r.answer == "The plant grows 23 cm tall [1]. It is blue."     # there is no source 4
    assert r.cited == [1]


def test_abstention_triggers_fallback(pipe, monkeypatch):
    config.GENERAL_FALLBACK = True
    monkeypatch.setattr(pipe.vector_store, "chunk_count", lambda: 1)
    monkeypatch.setattr(pipe, "retrieve", lambda q, **k: [(_chunk(), 0.9)])
    pipe.llm.generate = lambda prompt, **kw: ABSTENTION
    r = pipe.query("is the plant beneficial to humans?")
    assert r.general_fallback is True
    assert r.grounded is False
    assert r.sources == []            # not cited — the answer isn't from the docs
    assert r.no_retrieval is False    # retrieval DID happen; it just didn't answer
    assert r.answer == GENERAL_ANSWER


def test_abstention_without_fallback_returns_refusal(pipe, monkeypatch):
    config.GENERAL_FALLBACK = False
    monkeypatch.setattr(pipe.vector_store, "chunk_count", lambda: 1)
    monkeypatch.setattr(pipe, "retrieve", lambda q, **k: [(_chunk(), 0.9)])
    pipe.llm.generate = lambda prompt, **kw: ABSTENTION
    r = pipe.query("is the plant beneficial to humans?")
    assert r.general_fallback is False
    assert r.grounded is True          # strict mode returns the grounded (abstaining) answer as-is
    assert r.answer == ABSTENTION


def _stream(pipe, monkeypatch, answer):
    monkeypatch.setattr(pipe.vector_store, "chunk_count", lambda: 1)
    monkeypatch.setattr(pipe, "retrieve", lambda q, **k: [(_chunk(), 0.9)])
    monkeypatch.setattr(pipe.llm, "_tokens", lambda p, s: (w + " " for w in answer.split(" ")))
    shown = []
    result = pipe.query("How tall?", general_fallback=True, on_token=shown.append)
    return result, shown


def test_streaming_shows_the_answer(pipe, monkeypatch):
    answer = "It grows 23 cm tall. That took 14 days under blue light."
    result, shown = _stream(pipe, monkeypatch, answer)
    assert result.grounded and shown[-1].strip() == answer


def test_streaming_hides_a_refusal_that_will_be_replaced(pipe, monkeypatch):
    result, shown = _stream(pipe, monkeypatch, ABSTENTION + " Try another question.")
    assert result.general_fallback and shown == []
