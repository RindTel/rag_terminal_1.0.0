"""
Reading PDFs, searching in one document, and whole-document summaries.
"""

import fitz
import pytest

from src.document_processor import DocumentProcessor
from src.llm_client import estimate_tokens
from src.rag_pipeline import RAGPipeline


@pytest.fixture
def pipe(tmp_path):
    return RAGPipeline(uploads_dir=str(tmp_path / "u"), vectorstore_dir=str(tmp_path / "v"))


def _table_pdf(path):
    """A ruled table whose first label spans two rows, between two paragraphs."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 60), "Filing thresholds for the year.")
    rows = [("Status", "Age", "Income"), ("single", "under 65", "14600"), ("", "65 or older", "16550")]
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            page.draw_rect(fitz.Rect(60 + j * 120, 100 + i * 30, 180 + j * 120, 130 + i * 30))
            page.insert_text((66 + j * 120, 120 + i * 30), cell)
    page.insert_text((60, 240), "See the instructions for details.")
    doc.save(path)


def test_table_rows_stay_together(tmp_path):
    _table_pdf(tmp_path / "t.pdf")
    text = DocumentProcessor._page_text(fitz.open(tmp_path / "t.pdf")[0])
    assert "single | under 65 | 14600" in text
    assert "single | 65 or older | 16550" in text, "the spanning label must reach every row"
    assert text.count("16550") == 1, "table text must not also appear as loose cells"
    assert text.index("Filing thresholds") < text.index("Status | Age") < text.index("See the instructions")


def test_image_only_pages_are_reported(pipe, tmp_path):
    doc = fitz.open()
    doc.new_page().insert_text((60, 60), "Readable text about gardening and tomatoes.")
    scan = doc.new_page()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 20, 20))
    pix.clear_with(200)
    scan.insert_image(scan.rect, pixmap=pix)
    doc.save(tmp_path / "scan.pdf")

    added, problems = pipe.ingest_files([str(tmp_path / "scan.pdf")])
    assert added == 1
    assert len(problems) == 1 and "1 of its 2 pages" in problems[0] and problems[0].endswith(": 2")


def _two_files(pipe, tmp_path):
    for name, text in (("cats.txt", "The cat sleeps on the warm roof."), ("dogs.txt", "The dog sleeps in the garden.")):
        (tmp_path / name).write_text(text)
    pipe.ingest_files([str(tmp_path / "cats.txt"), str(tmp_path / "dogs.txt")])


@pytest.mark.parametrize("hybrid", [True, False])
def test_search_can_be_limited_to_one_document(pipe, tmp_path, monkeypatch, hybrid):
    import config
    monkeypatch.setattr(config, "HYBRID_RETRIEVAL", hybrid)
    _two_files(pipe, tmp_path)
    assert len(pipe.retrieve("Where does the cat sleep?")) == 2 or not hybrid
    hits = pipe.retrieve("Where does the cat sleep?", source_file="dogs.txt")
    assert [c["source_file"] for c, _ in hits] == ["dogs.txt"]


def test_summary_reads_the_whole_document(pipe, tmp_path, monkeypatch):
    marks = [f"MARK{i}" for i in range(40)]
    (tmp_path / "long.txt").write_text(" ".join(f"{m} " + "some ordinary words follow here. " * 20 for m in marks))
    _two_files(pipe, tmp_path)
    pipe.ingest_files([str(tmp_path / "long.txt")])

    prompts = []

    def tokens(prompt, system):
        prompts.append(prompt)
        yield "- a short note"
    monkeypatch.setattr(pipe.llm, "_tokens", tokens)
    progress = []
    result = pipe.summarize("long.txt", on_progress=lambda i, n: progress.append((i, n)))

    assert result.answer == "- a short note"
    parts = "".join(prompts[:-1])
    assert all(m in parts for m in marks), "part of the document was never read"
    assert "cat" not in parts
    assert progress == [(i, len(prompts) - 1) for i in range(len(prompts) - 1)]
    assert all(estimate_tokens(p) < pipe.llm.prompt_budget() for p in prompts)


def test_token_estimate_covers_tables_of_numbers():
    """Under-counting overflows the context window. Qwen's tokenizer gives 28 and 9 here."""
    assert 24 <= estimate_tokens("57,000 58,000 20 45 67 80 93") <= 40
    assert 9 <= estimate_tokens("The cat sleeps on the warm roof today.") <= 14
