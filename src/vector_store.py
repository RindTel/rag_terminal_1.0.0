"""
src/vector_store.py
───────────────────
The index: one SQLite file holding chunks, their vectors and a full-text index.

Every change is a transaction, so a crash or a failed document leaves the previous
index intact, and text, vectors and keywords cannot get out of step. Vector search is
exact (a numpy dot product), which is fast well past 100k chunks.
"""

import logging
import os
import pickle
import re
import sqlite3
import threading
from contextlib import contextmanager
from typing import List, Optional, Tuple

import numpy as np

import config
from .embeddings import Embedder

logger = logging.getLogger(__name__)

# Bump when chunking or stored data changes in a way that needs a rebuild.
INDEX_VERSION = 2

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, source_file TEXT NOT NULL, chunk_index INTEGER NOT NULL,
    page_number INTEGER, text TEXT NOT NULL, vector BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks (source_file);
CREATE VIRTUAL TABLE IF NOT EXISTS keywords USING fts5 (body, tokenize = 'porter unicode61');
"""
_COLUMNS = "id, source_file, chunk_index, page_number, text"

# Words that say how a question is phrased, not what it is about. Without this,
# "What does RBAC stand for?" ranks chunks by "what", "does" and "for".
_STOPWORDS = frozenset(
    "a about an and any are as at be been but by can could did do does for from had has have "
    "how i if in into is it its me my of on or our should so than that the their them then "
    "there these they this those to us was we were what when where which who whom whose why "
    "will with would you your".split()
)


class VectorStore:
    DB_FILE = "index.db"
    # Files of the older FAISS + pickle store.
    LEGACY_FILES = ("faiss.index", "metadata.pkl", "config.json")

    def __init__(self, store_dir: str = None, model_name: str = None, settings: str = ""):
        """
        settings: anything else the stored chunks depend on (chunk size, for example).
        An index built with another model or other settings is reported as outdated.
        """
        self.store_dir = store_dir if store_dir is not None else config.VECTORSTORE_DIR
        self.model_name = model_name if model_name is not None else config.EMBEDDING_MODEL
        self._embedder = Embedder(self.model_name)
        self._signature = f"v{INDEX_VERSION}|{self.model_name}|{config.EMBED_MAX_SEQ}|{settings}"
        self._matrix: Optional[Tuple[np.ndarray, np.ndarray]] = None    # (ids, vectors)
        self._lock = threading.RLock()      # all browser tabs share this connection

        os.makedirs(self.store_dir, exist_ok=True)
        self.path = os.path.join(self.store_dir, self.DB_FILE)
        self.recovered = False      # True: the file was unreadable and was set aside
        try:
            self._db = self._open()
        except sqlite3.OperationalError:
            raise                   # locked, read-only, disk full: not corruption
        except sqlite3.DatabaseError as e:
            logger.error("Index '%s' is unreadable (%s). Setting it aside.", self.path, e)
            os.replace(self.path, self.path + ".corrupt")
            self._db = self._open()
            self.recovered = True

    def _open(self):
        db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        try:
            db.execute("PRAGMA secure_delete = ON")     # deleted text is overwritten
            db.executescript(_SCHEMA)
        except sqlite3.DatabaseError:
            db.close()
            raise
        return db

    @contextmanager
    def _transaction(self):
        """All or nothing. Never embed in here: other tabs wait for the lock."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            finally:
                self._matrix = None

    def _rows(self, sql, args=()):
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    # Embedding

    def get_tokenizer(self):
        return self._embedder.get_tokenizer()

    def get_max_seq_length(self) -> int:
        return self._embedder.get_max_seq_length()

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        return self._embedder.encode(texts)

    # Changes

    def prepare(self, chunks) -> list:
        """Embed chunks into rows for upsert_chunks() or replace_all(). The slow part."""
        rows = [vars(c) for c in chunks]
        vectors = self.embed_texts([r["text"] for r in rows]) if rows else []
        return list(zip(rows, vectors))

    def upsert_chunks(self, chunks) -> int:
        """
        Add chunks, replacing every existing chunk of the same files. Keyed on the
        file name: after an edit no chunk text matches, so nothing else would find
        the old ones.
        """
        if self.outdated:
            raise ValueError("The index was built with other settings. Click >> REINDEX first.")
        prepared = self.prepare(chunks)
        with self._transaction():
            self._delete({row["source_file"] for row, _ in prepared})
            self._insert(prepared)
        return len(prepared)

    def replace_all(self, prepared) -> int:
        """Swap the whole index for these rows, and drop the old-format files."""
        with self._transaction():
            self._delete(self.get_indexed_files())
            self._insert(prepared)
        for path in self.legacy_files():
            os.remove(path)
        return len(prepared)

    def remove_files(self, filenames) -> int:
        """Remove every chunk of these files. Returns the number removed."""
        with self._transaction():
            return self._delete(filenames)

    def _insert(self, prepared):
        self._db.execute("INSERT OR REPLACE INTO meta VALUES ('signature', ?)", (self._signature,))
        for row, vector in prepared:
            cur = self._db.execute(
                "INSERT INTO chunks (source_file, chunk_index, page_number, text, vector)"
                " VALUES (:source_file, :chunk_index, :page_number, :text, :vector)",
                {**row, "vector": vector.tobytes()},
            )
            self._db.execute("INSERT INTO keywords (rowid, body) VALUES (?, ?)",
                             (cur.lastrowid, row["text"]))

    def _delete(self, filenames) -> int:
        removed = 0
        for name in filenames:
            self._db.execute(
                "DELETE FROM keywords WHERE rowid IN (SELECT id FROM chunks WHERE source_file = ?)", (name,))
            removed += self._db.execute("DELETE FROM chunks WHERE source_file = ?", (name,)).rowcount
        if removed:
            # Deleting only marks keywords as gone. Merging really drops them.
            self._db.execute("INSERT INTO keywords (keywords) VALUES ('optimize')")
        return removed

    # Search. Both return [(chunk, score)], best first, optionally from one file only.

    def search(self, query: str, top_k: int = 5, score_threshold: float = 0.0,
               source_file: Optional[str] = None) -> List[Tuple[dict, float]]:
        """By meaning. score is the cosine similarity."""
        if self.is_empty() or self.outdated:
            return []
        query_vector = self.embed_texts([query])[0]
        with self._lock:
            if self._matrix is None:
                rows = self._rows("SELECT id, vector FROM chunks ORDER BY id")
                self._matrix = (np.array([r[0] for r in rows]),
                                np.frombuffer(b"".join(r[1] for r in rows), dtype="float32").reshape(len(rows), -1))
            ids, vectors = self._matrix
            if not len(ids):
                return []
            scores = vectors @ query_vector
            if source_file is not None:
                in_file = [r[0] for r in self._rows("SELECT id FROM chunks WHERE source_file = ?", (source_file,))]
                scores[~np.isin(ids, in_file)] = -2.0       # below any cosine
                top_k = min(top_k, len(in_file))
            best = [i for i in np.argsort(-scores, kind="stable")[:top_k] if scores[i] >= score_threshold]
            chunks = self._fetch([int(ids[i]) for i in best])
        return [(c, float(scores[i])) for c, i in zip(chunks, best)]

    def keyword_search(self, query: str, top_k: int = 5,
                       source_file: Optional[str] = None) -> List[Tuple[dict, float]]:
        """By word (BM25, stemmed). Finds the codes, names and acronyms vectors blur."""
        words = re.findall(r"\w+", query.lower())
        words = [w for w in words if w not in _STOPWORDS] or words
        if not words:
            return []
        with self._lock:
            rows = self._rows(
                "SELECT rowid, -bm25(keywords) FROM keywords WHERE keywords MATCH :words AND (:file IS NULL "
                "OR rowid IN (SELECT id FROM chunks WHERE source_file = :file)) ORDER BY rank LIMIT :k",
                {"words": " OR ".join(f'"{w}"' for w in dict.fromkeys(words)), "file": source_file, "k": top_k},
            )
            return list(zip(self._fetch([r[0] for r in rows]), (r[1] for r in rows)))

    def _fetch(self, ids: List[int]) -> List[dict]:
        rows = self._rows(f"SELECT {_COLUMNS} FROM chunks WHERE id IN ({','.join('?' * len(ids))})", ids)
        by_id = {r[0]: dict(zip(_COLUMNS.split(", "), r)) for r in rows}
        return [by_id[i] for i in ids]

    # State

    @property
    def outdated(self) -> bool:
        """True if the stored chunks came from another model, settings or version."""
        row = self._rows("SELECT value FROM meta WHERE key = 'signature'")
        return bool(row) and row[0][0] != self._signature and not self.is_empty()

    def legacy_files(self) -> List[str]:
        paths = (os.path.join(self.store_dir, n) for n in self.LEGACY_FILES)
        return [p for p in paths if os.path.exists(p)]

    def legacy_documents(self) -> set:
        """Names of the documents in an old-format index."""
        try:
            with open(os.path.join(self.store_dir, "metadata.pkl"), "rb") as f:
                return {c["source_file"] for c in pickle.load(f)}
        except Exception:
            return set()            # missing or unreadable

    def all_chunks(self, source_file: Optional[str] = None) -> List[dict]:
        """In document order."""
        rows = self._rows(f"SELECT {_COLUMNS} FROM chunks WHERE :file IS NULL OR source_file = :file ORDER BY id",
                          {"file": source_file})
        return [dict(zip(_COLUMNS.split(", "), r)) for r in rows]

    def get_indexed_files(self) -> List[str]:
        return [r[0] for r in self._rows("SELECT DISTINCT source_file FROM chunks ORDER BY source_file")]

    def chunk_count(self) -> int:
        return self._rows("SELECT COUNT(*) FROM chunks")[0][0]

    def is_empty(self) -> bool:
        return not self._rows("SELECT 1 FROM chunks LIMIT 1")
