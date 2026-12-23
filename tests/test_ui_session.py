"""
UI wiring, driven through Streamlit's own AppTest runner: tabs share one pipeline,
settings stay per tab, and a question is never sent as its own history.
"""

import os

import pytest
from streamlit.testing.v1 import AppTest

import config
from src import ui
from src.rag_pipeline import RAGPipeline, RAGResult

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


@pytest.fixture
def calls(tmp_path, monkeypatch):
    """Isolated dirs, a stubbed LLM, and a record of every query() call."""
    monkeypatch.setattr(config, "UPLOADS_DIR", str(tmp_path / "u"))
    monkeypatch.setattr(config, "VECTORSTORE_DIR", str(tmp_path / "v"))
    monkeypatch.setattr(RAGPipeline, "get_llm_status", lambda self: {
        "backend": "ollama", "running": True, "model_ready": True,
        "model": self.llm.model, "models": [self.llm.model]})
    seen = []

    def query(self, question, chat_history=None, **kw):
        seen.append({"pipeline": self, "question": question, "history": chat_history, **kw})
        return RAGResult(answer=f"answer to {question}", sources=[], query=question, retrieved_count=0)
    monkeypatch.setattr(RAGPipeline, "query", query)
    ui._shared_pipeline.clear()
    yield seen
    ui._shared_pipeline.clear()


def ask(tab, q):
    tab.chat_input[0].set_value(q).run()
    assert not tab.exception


def test_history_excludes_the_current_question(calls):
    tab = AppTest.from_file(APP, default_timeout=60).run()
    ask(tab, "What does this say?")
    assert calls[0]["history"] == []
    ask(tab, "And that?")
    assert [m["content"] for m in calls[1]["history"]] == \
        ["What does this say?", "answer to What does this say?"]


def test_tabs_share_the_pipeline_but_not_settings(calls):
    one = AppTest.from_file(APP, default_timeout=60).run()
    two = AppTest.from_file(APP, default_timeout=60).run()
    one.sidebar.toggle[0].set_value(False).run()
    one.sidebar.slider[0].set_value(2).run()
    ask(one, "first tab"); ask(two, "second tab")
    a, b = calls
    assert a["pipeline"] is b["pipeline"]
    assert (a["general_fallback"], a["top_k"]) == (False, 2)
    assert (b["general_fallback"], b["top_k"]) == (config.GENERAL_FALLBACK, config.TOP_K)


def test_summarise_button_reads_the_document(calls, monkeypatch):
    """It used to send a normal question, which only ever saw six chunks."""
    asked = []

    def summarize(self, source_file, on_token=None, on_progress=None):
        asked.append(source_file)
        on_progress(0, 3)
        on_token("half")
        return RAGResult(answer="the summary", sources=[], query="", retrieved_count=3)
    monkeypatch.setattr(RAGPipeline, "summarize", summarize)

    pipe = ui._shared_pipeline()
    path = os.path.join(pipe.uploads_dir, "a.txt")
    open(path, "w").write("Some notes about gardening.")
    pipe.ingest_files([path])
    tab = AppTest.from_file(APP, default_timeout=60).run()
    next(b for b in tab.button if "SUMMARISE" in b.label).click().run()
    assert not tab.exception
    assert asked == ["a.txt"] and calls == []
    assert tab.session_state["chat_history"][-1]["content"] == "the summary"


def test_questions_can_be_limited_to_one_document(calls):
    pipe = ui._shared_pipeline()
    for name in ("a.txt", "b.txt"):
        open(os.path.join(pipe.uploads_dir, name), "w").write(f"Notes in {name}.")
    pipe.reindex_all()
    tab = AppTest.from_file(APP, default_timeout=60).run()
    ask(tab, "everywhere")
    box = next(s for s in tab.sidebar.selectbox if s.label == "search in")
    box.set_value("b.txt").run()
    ask(tab, "only there")
    assert [c["source_file"] for c in calls] == [None, "b.txt"]
    assert calls[1]["history"] == [], "answers about other documents must not leak in"
    ask(tab, "more")
    assert [m["content"] for m in calls[2]["history"]] == ["only there", "answer to only there"]
