"""
A failed ingest must leave the existing index alone, in memory AND on disk.

upsert used to delete a file's old chunks before embedding the new ones, and
ingest_files() saved regardless. save() treats an empty index as a deletion, so
one embedding error during REINDEX erased the stored index.
"""

import os

import pytest

from src.rag_pipeline import RAGPipeline


@pytest.fixture
def dirs(tmp_path):
    u, v = tmp_path / "uploads", tmp_path / "vs"
    u.mkdir(); v.mkdir()
    for n in ("a", "b"):
        (u / f"{n}.txt").write_text(f"Document {n} is about topic {n}.")
    return str(u), str(v)


def open_pipe(dirs):
    p = RAGPipeline(uploads_dir=dirs[0], vectorstore_dir=dirs[1])
    p.load()
    return p


def paths(dirs, *names):
    return [os.path.join(dirs[0], n) for n in names]


def boom(texts):
    raise RuntimeError("embed failed")


@pytest.fixture
def indexed(dirs):
    p = open_pipe(dirs)
    p.ingest_files(paths(dirs, "a.txt", "b.txt"))
    return p


def test_failed_reingest_keeps_old_chunks(dirs, indexed):
    indexed.vector_store.embed_texts = boom
    added, errors = indexed.ingest_files(paths(dirs, "a.txt"))
    assert added == 0 and errors
    assert sorted(indexed.get_indexed_files()) == ["a.txt", "b.txt"]
    assert sorted(open_pipe(dirs).get_indexed_files()) == ["a.txt", "b.txt"]


def test_failed_reindex_keeps_old_index(dirs, indexed):
    indexed.vector_store.embed_texts = boom
    added, errors = indexed.reindex_all()
    assert added == 0 and errors
    assert sorted(indexed.get_indexed_files()) == ["a.txt", "b.txt"]
    assert sorted(open_pipe(dirs).get_indexed_files()) == ["a.txt", "b.txt"]


def test_reindex_rolls_back_if_an_indexed_file_would_be_lost(dirs, indexed):
    """One previously indexed file breaks: keep everything rather than drop it."""
    open(paths(dirs, "a.txt")[0], "w").close()          # now empty -> parse error
    added, errors = indexed.reindex_all()
    assert added == 0 and errors
    assert sorted(open_pipe(dirs).get_indexed_files()) == ["a.txt", "b.txt"]


def test_reindex_is_not_blocked_by_a_file_that_was_never_indexed(dirs, indexed):
    open(paths(dirs, "broken.txt")[0], "w").close()
    added, errors = indexed.reindex_all()
    assert added == 2 and len(errors) == 1
    assert sorted(open_pipe(dirs).get_indexed_files()) == ["a.txt", "b.txt"]


@pytest.mark.parametrize("name", ["../evil.txt", "/tmp/evil.txt", "..\\evil.txt", "x/../../evil.txt"])
def test_upload_name_cannot_leave_uploads_dir(dirs, name):
    class Upload:
        def read(self):
            return b"x"
    dest = open_pipe(dirs).save_uploaded_file(Upload(), name)
    assert os.path.realpath(dest) == os.path.realpath(os.path.join(dirs[0], "evil.txt"))


def test_unusable_upload_name_is_rejected(dirs):
    with pytest.raises(ValueError):
        open_pipe(dirs).save_uploaded_file(None, "..")


def test_questions_still_work_during_a_reindex(indexed):
    """Other tabs must see the old index until the new one is complete."""
    seen = []
    original = indexed.vector_store.embed_texts

    def spy(texts):
        seen.append(indexed.chunk_count())
        return original(texts)

    before = indexed.chunk_count()
    indexed.vector_store.embed_texts = spy
    indexed.reindex_all()
    assert seen and set(seen) == {before}
