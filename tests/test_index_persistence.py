"""
tests/test_index_persistence.py
───────────────────────────────
Deletion must be DURABLE.

An early bug: deleting the last document was a no-op on disk, so it came back on the
next launch.

Durable deletion is the core privacy promise of a local-only document tool, so
these tests exercise the real thing: a genuine restart (a brand-new RAGPipeline
against the same directories), not just an in-memory check.

No Ollama needed: deletion and retrieval are pure SQLite + embeddings, and a query
against an empty index short-circuits to a refusal without calling the LLM.
"""

import os

import pytest

from src.rag_pipeline import RAGPipeline

DOC_A = "notes_a.txt"
DOC_B = "notes_b.txt"

TEXT_A = (
    "The Lunaria Nova plant grows only under blue LED light combined with "
    "Beethoven's Symphony No. 7. After 14 days it reached a height of 23 cm."
)
TEXT_B = (
    "FundForge is a crowdfunding platform. Prisma error P2002 maps to a "
    "409 Conflict response, and P2025 maps to 404 Not Found."
)


@pytest.fixture
def workspace(tmp_path):
    """Isolated uploads/ + vectorstore/ — never touches the real ones."""
    uploads = tmp_path / "uploads"
    store = tmp_path / "vectorstore"
    uploads.mkdir()
    store.mkdir()
    (uploads / DOC_A).write_text(TEXT_A)
    (uploads / DOC_B).write_text(TEXT_B)
    return {"uploads": str(uploads), "store": str(store), "root": tmp_path}


def open_pipeline(ws) -> RAGPipeline:
    """
    Simulate an application start: a fresh pipeline that loads whatever is on
    disk. Calling this a second time IS the restart.
    """
    p = RAGPipeline(uploads_dir=ws["uploads"], vectorstore_dir=ws["store"])
    p.load()
    return p


def bytes_on_disk(ws):
    """Everything in the store directory, as one blob."""
    return b"".join(open(os.path.join(ws["store"], f), "rb").read() for f in os.listdir(ws["store"]))


def test_deleting_last_document_is_durable(workspace):
    """Index one doc, delete it, restart — it must be gone, not resurrected."""
    ws = workspace

    # 1. Index one document.
    p = open_pipeline(ws)
    added, errors = p.ingest_files([os.path.join(ws["uploads"], DOC_A)])
    assert not errors
    assert added > 0
    assert p.get_indexed_files() == [DOC_A]
    assert b"Lunaria" in bytes_on_disk(ws), "index should be persisted"

    # 2. Delete it.
    assert p.delete_file(DOC_A) is True
    assert p.chunk_count() == 0

    # The text must be gone from the file, not just unlisted: neither in the chunk
    # table nor as (lower-cased) terms in the keyword index.
    assert b"lunaria" not in bytes_on_disk(ws).lower(), "deleted text is still on disk"

    # 3. RESTART: a brand-new pipeline reading the same directories.
    p2 = open_pipeline(ws)

    # 4. The document must be gone.
    assert p2.chunk_count() == 0, "deleted document came back after restart"
    assert p2.get_indexed_files() == []
    assert p2.retrieve("How tall did the plant grow?") == []

    # And a query must never answer FROM a resurrected index. Pin strict mode
    # (GENERAL_FALLBACK off) so this stays deterministic and needs no live LLM —
    # the general-knowledge fallback is a separate mode tested elsewhere.
    import config
    saved = config.GENERAL_FALLBACK
    config.GENERAL_FALLBACK = False
    try:
        result = p2.query("How tall did the Lunaria Nova plant grow?")
    finally:
        config.GENERAL_FALLBACK = saved
    assert result.no_retrieval is True
    assert result.grounded is False
    assert result.sources == []
    assert "23 cm" not in result.answer


def test_deleting_one_of_several_keeps_the_others(workspace):
    """The purge must not over-reach: deleting one doc must not wipe the rest."""
    ws = workspace

    p = open_pipeline(ws)
    p.ingest_files([
        os.path.join(ws["uploads"], DOC_A),
        os.path.join(ws["uploads"], DOC_B),
    ])
    assert sorted(p.get_indexed_files()) == [DOC_A, DOC_B]
    both = p.chunk_count()

    assert p.delete_file(DOC_A) is True

    # Survives a restart with exactly the other document intact.
    p2 = open_pipeline(ws)
    assert p2.get_indexed_files() == [DOC_B]
    assert 0 < p2.chunk_count() < both
    assert b"lunaria" not in bytes_on_disk(ws).lower()

    # ...and it is still actually retrievable.
    hits = p2.retrieve("Which Prisma error maps to 409 Conflict?")
    assert hits, "surviving document should still be searchable"
    assert all(c["source_file"] == DOC_B for c, _ in hits)


def test_reindex_with_empty_uploads_purges_disk(workspace):
    """
    Reindexing with no files must empty the index on disk too.
    """
    ws = workspace

    p = open_pipeline(ws)
    p.ingest_files([os.path.join(ws["uploads"], DOC_A)])
    assert p.chunk_count() > 0

    # Remove the source file behind the pipeline's back, then reindex.
    os.remove(os.path.join(ws["uploads"], DOC_A))
    os.remove(os.path.join(ws["uploads"], DOC_B))
    added, errors = p.reindex_all()
    assert added == 0
    assert not errors

    assert b"lunaria" not in bytes_on_disk(ws).lower(), "reindex with no files left text on disk"

    p2 = open_pipeline(ws)
    assert p2.chunk_count() == 0, "documents resurrected after an empty reindex"
    assert p2.get_indexed_files() == []


def test_damaged_index_is_rebuilt_from_uploads(workspace):
    """A damaged file must not stop the app or lose documents: the originals are there."""
    ws = workspace
    p = open_pipeline(ws)
    p.ingest_files([os.path.join(ws["uploads"], DOC_A)])
    p.vector_store._db.close()
    with open(p.vector_store.path, "wb") as f:
        f.write(b"this is not a database" * 100)

    p2 = open_pipeline(ws)
    assert p2.get_indexed_files() == [DOC_A, DOC_B]
    assert os.path.exists(p2.vector_store.path + ".corrupt"), "keep the damaged file"


def _old_format_index(ws, names):
    """What the FAISS + pickle version left on disk."""
    import pickle

    for name in ("faiss.index", "config.json"):
        open(os.path.join(ws["store"], name), "wb").write(b"old")
    with open(os.path.join(ws["store"], "metadata.pkl"), "wb") as f:
        pickle.dump([{"source_file": n, "text": "old text"} for n in names], f)


def test_old_format_index_is_upgraded_on_start(workspace):
    ws = workspace
    _old_format_index(ws, [DOC_A, DOC_B])
    p = open_pipeline(ws)
    assert p.get_indexed_files() == [DOC_A, DOC_B]
    assert p.needs_reindex is False
    assert os.listdir(ws["store"]) == ["index.db"], "old files hold document text: remove them"


def test_upgrade_waits_if_an_original_is_missing(workspace):
    """Rebuilding would lose that document, so it is the user's call."""
    ws = workspace
    _old_format_index(ws, [DOC_A, "gone.txt"])
    p = open_pipeline(ws)
    assert p.needs_reindex is True
    assert "metadata.pkl" in os.listdir(ws["store"])

    p.reindex_all()
    assert p.needs_reindex is False
    assert p.get_indexed_files() == [DOC_A, DOC_B]


def test_changed_settings_rebuild_the_index_on_start(workspace, monkeypatch):
    import config

    ws = workspace
    p = open_pipeline(ws)
    p.ingest_files([os.path.join(ws["uploads"], DOC_A), os.path.join(ws["uploads"], DOC_B)])
    before = p.chunk_count()

    monkeypatch.setattr(config, "CHUNK_TOKENS", 20)
    monkeypatch.setattr(config, "CHUNK_OVERLAP_TOKENS", 4)
    stale = RAGPipeline(uploads_dir=ws["uploads"], vectorstore_dir=ws["store"])
    assert stale.needs_reindex is True
    _, errors = stale.ingest_files([os.path.join(ws["uploads"], DOC_A)])
    assert errors, "must not mix chunks from two settings"

    p2 = open_pipeline(ws)
    assert p2.needs_reindex is False
    assert p2.chunk_count() > before
