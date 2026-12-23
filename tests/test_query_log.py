"""
The optional query log: off by default, complete when on, never in the way.
"""

import json
import os

import pytest

import config
from src.rag_pipeline import RAGPipeline


@pytest.fixture
def pipe(tmp_path, monkeypatch):
    # Paths from config, as in the app.
    monkeypatch.setattr(config, "UPLOADS_DIR", str(tmp_path / "u"))
    monkeypatch.setattr(config, "VECTORSTORE_DIR", str(tmp_path / "v"))
    p = RAGPipeline()
    (tmp_path / "plants.txt").write_text("The fern grows 23 cm tall in the shade.")
    p.ingest_files([str(tmp_path / "plants.txt")])
    monkeypatch.setattr(p.llm, "_tokens", lambda prompt, system: (t for t in ["It grows 23 cm tall."]))
    return p


def _lines(pipe):
    with open(os.path.join(pipe.vector_store.store_dir, "queries.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_questions_are_not_logged_by_default(pipe):
    pipe.query("How tall is the fern?")
    assert not os.path.exists(os.path.join(pipe.vector_store.store_dir, "queries.jsonl"))


def test_log_records_the_search_but_no_document_text_or_answer(pipe, monkeypatch):
    monkeypatch.setattr(config, "QUERY_LOG", True)
    pipe.query("How tall is the fern?")
    [entry] = _lines(pipe)
    assert entry["question"] == entry["searched_for"] == "How tall is the fern?"
    assert entry["outcome"] == "answered"
    assert entry["hits"][0]["file"] == "plants.txt"
    assert entry["chunks_used"] == 1 and entry["total_s"] >= entry["search_s"]
    assert "23 cm" not in json.dumps(entry)


def test_failures_are_logged_and_still_raised(pipe, monkeypatch):
    monkeypatch.setattr(config, "QUERY_LOG", True)

    def broken(prompt, system):
        raise ConnectionError("model is gone")
        yield
    monkeypatch.setattr(pipe.llm, "_tokens", broken)
    with pytest.raises(ConnectionError):
        pipe.query("How tall is the fern?")
    assert _lines(pipe)[0]["outcome"] == "stopped: ConnectionError"


def test_log_size_is_capped(pipe, monkeypatch):
    monkeypatch.setattr(config, "QUERY_LOG", True)
    monkeypatch.setattr(config, "QUERY_LOG_MAX_BYTES", 10)
    for _ in range(3):
        pipe.query("How tall is the fern?")
    assert len(_lines(pipe)) == 1
