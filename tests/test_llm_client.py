"""
The built-in model: streaming never leaves it locked, and a full graphics card is not fatal.
"""

import sys
import types

import pytest

from src.llm_client import LlamaCppClient, check_citations


def test_interrupted_answer_releases_the_model(monkeypatch):
    client = LlamaCppClient(model_path="unused")

    class Llama:
        def create_chat_completion(self, **kw):
            for word in ("one ", "two ", "three"):
                yield {"choices": [{"delta": {"content": word}}]}
    monkeypatch.setattr(client, "_get_llama", lambda: Llama())

    class Clicked(BaseException):
        pass

    def on_token(text):
        raise Clicked

    try:
        client.generate("q", on_token=on_token)
        pytest.fail("the signal must reach the caller")
    except Clicked:
        assert not client._lock.locked(), "every other tab would hang"

    assert client.generate("q") == "one two three"


def test_model_falls_back_to_the_cpu(monkeypatch, tmp_path):
    tried = []

    def llama(n_gpu_layers, **kw):
        tried.append(n_gpu_layers)
        if n_gpu_layers:
            raise ValueError("Failed to create llama_context")
        return "model on the cpu"
    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=llama))
    (tmp_path / "m.gguf").write_text("")
    assert LlamaCppClient(model_path=str(tmp_path / "m.gguf"))._get_llama() == "model on the cpu"
    assert tried == [-1, 0]


@pytest.mark.parametrize("answer, cleaned, cited", [
    ("It is 23 cm [1]. It took 14 days [2, 3].", "It is 23 cm [1]. It took 14 days [2, 3].", [1, 2, 3]),
    ("It is 23 cm [9].", "It is 23 cm.", []),
    ("It is 23 cm [2, 9].", "It is 23 cm [2].", [2]),
    ("Use items[0] or `[7]`:\n```py\nx = [8]\n```", "Use items[0] or `[7]`:\n```py\nx = [8]\n```", []),
])
def test_citations_of_missing_sources_are_removed(answer, cleaned, cited):
    assert check_citations(answer, 3) == (cleaned, cited)


def test_old_citation_numbers_are_not_sent_back():
    history = [{"role": "user", "content": "How tall?"}, {"role": "assistant", "content": "23 cm [2]."}]
    assert "[2]" not in LlamaCppClient(model_path="unused")._format_history(history)
