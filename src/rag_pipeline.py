"""
src/rag_pipeline.py
───────────────────
The orchestrator that connects:
  DocumentProcessor  →  VectorStore  →  OllamaClient

This is the single class you call from the UI. It manages the full
RAG lifecycle: ingest documents, retrieve relevant chunks, generate answers.
"""

import os
import re
import json
import time
import logging
import threading
from dataclasses import dataclass, field
from typing import Callable, List, Dict, Optional, Tuple

import config
from .document_processor import DocumentProcessor
from .hybrid_retriever import hybrid_search
from .vector_store import VectorStore
from .llm_client import SUMMARY_SYSTEM_PROMPT, PromptBuild, check_citations, create_llm_client

logger = logging.getLogger(__name__)

# Refusals. Returned WITHOUT calling the LLM, so the model can never answer
# from parametric memory while appearing to cite the user's documents.

NO_DOCUMENTS_MESSAGE = (
    "No documents are indexed yet. Please upload and index some files first."
)

NO_RELEVANT_CONTEXT_MESSAGE = (
    "I couldn't find relevant information in the indexed documents for this question.\n\n"
    "Nothing in the index scored above the relevance threshold, so no answer was "
    "generated — any answer here would come from the model's own memory rather than "
    "your documents. Try rephrasing, or index a document that covers this topic."
)

# How a model says "not in the documents". SYSTEM_PROMPT asks for one exact sentence,
# but models paraphrase it. Only an answer that OPENS this way counts, so
# "The rate is 67 cents. The text does not mention 2025." is still an answer.
_REFUSAL = re.compile(
    r"(could not|couldn't|cannot|can't|unable to) (find|locate|determine|answer)"
    r"|(context|document|excerpt|text|information)s?\b[^.]*\b(do|does|did)(n't| not) (\w+ )?"
    r"(contain|provide|mention|include|specify|state|say|answer|identify|define|list)"
    r"|\b(is|are|was|were)(n't| not) (\w+ )?(mentioned|provided|specified|stated|included|found|given|defined)"
    r"|\b(no|not enough|insufficient) (\w+ )?(information|mention|details?)\b"
    r"|\bthere is no (specific|explicit|mention)",
    re.I,
)
_HOLD_CHARS = 120       # shown only once this much proves it is not a refusal


def _first_sentence(text: str) -> str:
    return re.split(r"(?<=[.!?])\s", text.strip().replace("’", "'").replace("*", ""), maxsplit=1)[0]


def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL.search(_first_sentence(answer)))


def _hide_refusals(on_token):
    """Wrap on_token so that a refusal is not shown: general knowledge may replace it."""
    if on_token is None:
        return None

    def show(text):
        opening = _first_sentence(text)
        settled = len(opening) < len(text.strip()) or len(opening) >= _HOLD_CHARS
        if settled and not _REFUSAL.search(opening):
            on_token(text)
    return show

# Result dataclass

@dataclass
class RAGResult:
    """Holds the answer and supporting evidence for a single query."""

    answer: str
    sources: List[Dict]                 # list of chunk metadata dicts
    query: str
    retrieved_count: int
    cited: List[int] = field(default_factory=list)      # numbers of the sources the answer cites
    grounded: bool = True               # False => not derived from documents
    no_retrieval: bool = False          # True  => retrieval returned nothing
    general_fallback: bool = False      # True  => answered from general knowledge
    # What fit the token budget and what was dropped. None => no context was built.
    prompt_build: Optional[PromptBuild] = None

    def __repr__(self):
        return (f"<RAGResult query={self.query!r} sources={self.retrieved_count} "
                f"grounded={self.grounded}>")

# Main pipeline

class RAGPipeline:
    """
    End-to-end RAG pipeline.

    Typical usage:
        pipeline = RAGPipeline()
        pipeline.load()                          # Load existing index from disk
        pipeline.ingest_files(["my_doc.pdf"])    # Add new documents
        result = pipeline.query("What is X?")    # Ask a question
    """

    def __init__(
        self,
        uploads_dir: str  = None,
        vectorstore_dir: str = None,
        llm_model: str    = None,
        chunk_tokens: int = None,
        chunk_overlap_tokens: int = None,
        top_k: int        = None,
        score_threshold: float = None,
        embedding_model: str = None,
    ):
        """
        Args:
            uploads_dir:          Where uploaded files are stored.
            vectorstore_dir:      Where the index is stored.
            llm_model:            Ollama model to use for generation.
            chunk_tokens:         Tokens per chunk, measured with the EMBEDDING
                                  model's tokenizer. Must stay under the encoder's
                                  limit (config.EMBED_MAX_SEQ).
            chunk_overlap_tokens: Token overlap between consecutive chunks.
            top_k:                Number of chunks to retrieve per query.
            score_threshold:      Minimum cosine similarity to include a chunk.
            embedding_model:      fastembed model for embeddings.

        Every argument defaults to the matching value in config.py (which in turn
        honours env vars). Passing an argument explicitly overrides config — that
        is how the eval harness pins settings without touching the file.
        """
        # One pipeline serves every browser tab, each on its own thread. This lets one
        # upload, delete or reindex run at a time. Questions never wait for it: the
        # store and the LLM client have their own locks.
        self._changes = threading.Lock()

        self.uploads_dir  = uploads_dir if uploads_dir is not None else config.UPLOADS_DIR
        self.top_k        = top_k if top_k is not None else config.TOP_K
        self.score_threshold = (
            score_threshold if score_threshold is not None else config.SCORE_THRESHOLD
        )

        vectorstore_dir = (
            vectorstore_dir if vectorstore_dir is not None else config.VECTORSTORE_DIR
        )

        os.makedirs(self.uploads_dir, exist_ok=True)

        chunk_tokens = chunk_tokens if chunk_tokens is not None else config.CHUNK_TOKENS
        overlap = chunk_overlap_tokens if chunk_overlap_tokens is not None else config.CHUNK_OVERLAP_TOKENS
        self.vector_store = VectorStore(
            store_dir=vectorstore_dir,
            model_name=embedding_model,
            settings=f"{chunk_tokens}/{overlap}",
        )
        # The chunker sizes chunks with the embedding model's own tokenizer.
        self.processor = DocumentProcessor(
            tokenizer_provider=self.vector_store.get_tokenizer,
            max_seq_provider=self.vector_store.get_max_seq_length,
            chunk_tokens=chunk_tokens,
            chunk_overlap_tokens=overlap,
        )
        # Backend chosen by config.LLM_BACKEND: OllamaClient in dev, LlamaCppClient
        # in the packaged app. The model arg is honoured by the Ollama backend and
        # ignored by llama.cpp (which uses the bundled GGUF path instead).
        self.llm = create_llm_client(
            model=llm_model if llm_model is not None else config.OLLAMA_MODEL,
        )

    # Ingestion 

    def ingest_files(
        self,
        file_paths: List[str],
        progress_callback=None,
    ) -> Tuple[int, List[str]]:
        """
        Parse, chunk, embed, and index the given files.

        Args:
            file_paths:        Absolute paths to PDF or TXT files.
            progress_callback: Optional callable(current, total, filename)
                               for reporting progress to the UI.

        Returns:
            (total_chunks_added, problems to show the user)
        """
        total_added = 0
        errors: List[str] = []
        with self._changes:
            for path, chunks, error in self._read(file_paths, progress_callback):
                try:
                    if error:
                        raise error
                    total_added += self.vector_store.upsert_chunks(chunks)
                    errors += self._page_warning(path)
                except Exception as e:
                    errors.append(self._file_error(path, e))
        return total_added, errors

    def _read(self, file_paths, progress_callback):
        """Yield (path, chunks, error) per file, reporting progress."""
        for i, path in enumerate(file_paths):
            if progress_callback:
                progress_callback(i, len(file_paths), os.path.basename(path))
            try:
                yield path, self.processor.process_file(path), None
            except Exception as e:
                yield path, None, e
        if progress_callback:
            progress_callback(len(file_paths), len(file_paths), "done")

    def _page_warning(self, path) -> List[str]:
        """The file is indexed, but say so if some of it could not be read."""
        pages, total = self.processor.unreadable_pages(path)
        if not pages:
            return []
        listed = ", ".join(map(str, pages[:10])) + (" ..." if len(pages) > 10 else "")
        return [f"'{os.path.basename(path)}' was indexed without {len(pages)} of its {total} pages, "
                f"because they are images: {listed}"]

    @staticmethod
    def _file_error(path, e) -> str:
        msg = f"Error processing '{os.path.basename(path)}': {e}"
        logger.error(msg)
        return msg

    def reindex_all(self, progress_callback=None) -> Tuple[int, List[str]]:
        """
        Rebuild the index from all files in uploads_dir.

        Everything is read and embedded first, then swapped in at once, so questions
        keep working on the old index meanwhile. All or nothing for documents already
        indexed: if any of them fails, the old index stays. A bad file that was never
        indexed is reported but does not block the rebuild.
        """
        with self._changes:
            files = self._get_all_upload_paths()
            indexed = set(self.get_indexed_files())
            prepared, errors, failed = [], [], set()
            for path, chunks, error in self._read(files, progress_callback):
                try:
                    if error:
                        raise error
                    prepared += self.vector_store.prepare(chunks)
                    errors += self._page_warning(path)
                except Exception as e:
                    errors.append(self._file_error(path, e))
                    failed.add(os.path.basename(path))

            if failed & indexed or (files and not prepared):
                errors.append("Reindex cancelled. The previous index was kept.")
                logger.error(errors[-1])
                return 0, errors
            return self.vector_store.replace_all(prepared), errors

    # Retrieval 

    # Follow-up signals that mean a query can't stand on its own without the
    # conversation. Whole-word pronouns / references, plus follow-up openers.
    _REFERENTIAL = re.compile(
        r"\b(it|its|it's|they|them|their|theirs|that|this|those|these|"
        r"he|him|his|she|her|hers|one|ones)\b",
        re.I,
    )
    _FOLLOWUP_OPENER = re.compile(r"^\s*(what about|how about|what else|and|also|why)\b", re.I)

    def _looks_referential(self, query: str) -> bool:
        """True if the query needs the conversation to be understood."""
        return bool(
            self._REFERENTIAL.search(query)
            or self._FOLLOWUP_OPENER.match(query)
            or len(query.split()) <= 3
        )

    def _maybe_rewrite_query(self, query: str, chat_history) -> str:
        """
        Rewrite a referential follow-up into a standalone query before retrieval.
        No-op unless rewriting is enabled, there IS history, and the query shows a
        follow-up signal — so standalone questions never pay the extra LLM call.
        """
        if not config.QUERY_REWRITE or not chat_history:
            return query
        if not self._looks_referential(query):
            return query
        return self.llm.rewrite_query(query, chat_history)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        chat_history: Optional[List[Dict]] = None,
        source_file: Optional[str] = None,
    ) -> List[Tuple[Dict, float]]:
        """
        Return the most relevant chunks for a query.

        If chat_history is given and the query looks like a follow-up, it is first
        rewritten into a standalone query (see _maybe_rewrite_query). source_file
        limits the search to one document.

        Returns:
            List of (chunk_dict, score) sorted by relevance.
        """
        k = top_k or self.top_k
        query = self._maybe_rewrite_query(query, chat_history)

        if config.HYBRID_RETRIEVAL:
            return hybrid_search(self.vector_store, query, k, source_file)
        return self.vector_store.search(query, top_k=k, score_threshold=self.score_threshold,
                                        source_file=source_file)

    # Full RAG query

    def query(
        self,
        question: str,
        chat_history: Optional[List[Dict]] = None,
        top_k: Optional[int] = None,
        general_fallback: Optional[bool] = None,
        source_file: Optional[str] = None,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> RAGResult:
        """
        Answer a question from the documents.

        If the model finds no answer in them, answer from general knowledge (labelled)
        when general_fallback is on, else return the refusal.

        top_k and general_fallback default to the pipeline and config. source_file limits
        the search to one document. on_token is called with the answer so far as it grows.
        """
        trace = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "question": question,
                 "source_file": source_file, "model": self.llm.model}
        started = time.perf_counter()
        try:
            result = self._answer(question, chat_history, top_k, general_fallback, source_file,
                                  on_token, trace)
            trace["outcome"] = (
                "general" if result.general_fallback else "nothing found" if result.no_retrieval
                else "refused" if is_refusal(result.answer) else "answered")
            return result
        except BaseException as e:      # includes Streamlit's stop and rerun signals
            trace["outcome"] = f"stopped: {type(e).__name__}"
            raise
        finally:
            trace["total_s"] = round(time.perf_counter() - started, 2)
            self._log_query(trace)

    def _log_query(self, trace: dict):
        if not config.QUERY_LOG:
            return
        path = os.path.join(self.vector_store.store_dir, "queries.jsonl")
        try:
            if os.path.exists(path) and os.path.getsize(path) > config.QUERY_LOG_MAX_BYTES:
                os.replace(path, path + ".old")
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(trace, ensure_ascii=False) + "\n")
        except OSError as e:            # a full disk must not cost the user their answer
            logger.warning("Could not write the query log: %s", e)

    def _answer(self, question, chat_history, top_k, general_fallback, source_file, on_token,
                trace) -> RAGResult:
        fallback = config.GENERAL_FALLBACK if general_fallback is None else general_fallback
        k = top_k or self.top_k

        hits, message = [], NO_DOCUMENTS_MESSAGE
        if self.vector_store.chunk_count() > 0:
            started = time.perf_counter()
            search = self._maybe_rewrite_query(question, chat_history)
            hits = self.retrieve(search, top_k=k, source_file=source_file)
            trace.update(
                searched_for=search, search_s=round(time.perf_counter() - started, 2),
                hits=[{"file": c["source_file"], "page": c.get("page_number"),
                       "chunk": c.get("chunk_index"), "score": round(float(score), 3)} for c, score in hits])
            message = NO_RELEVANT_CONTEXT_MESSAGE
        if not hits:
            logger.warning("NO_RETRIEVAL query=%r", question)
            if fallback:
                return self._general_answer(question, chat_history, on_token, no_retrieval=True)
            return RAGResult(answer=message, sources=[], query=question, retrieved_count=0,
                             grounded=False, no_retrieval=True)

        build = self.llm.assemble(question=question, retrieved_chunks=[chunk for chunk, _ in hits],
                                  chat_history=chat_history)
        started = time.perf_counter()
        answer = self.llm.generate(build.prompt, on_token=_hide_refusals(on_token) if fallback else on_token)
        trace.update(chunks_used=len(build.used_chunks), prompt_tokens=build.est_tokens,
                     generate_s=round(time.perf_counter() - started, 2))
        if fallback and is_refusal(answer):
            return self._general_answer(question, chat_history, on_token, prompt_build=build)
        # Cite what the model actually SAW: a chunk that did not fit the prompt must not
        # be credited.
        answer, cited = check_citations(answer, len(build.used_chunks))
        return RAGResult(answer=answer, cited=cited, sources=build.used_chunks, query=question,
                         retrieved_count=len(build.used_chunks), prompt_build=build)

    def _general_answer(self, question: str, chat_history, on_token=None, no_retrieval: bool = False,
                        prompt_build: Optional[PromptBuild] = None) -> RAGResult:
        """
        An answer from the model's own knowledge, flagged as ungrounded. no_retrieval is
        True when the search returned nothing, False when it did but held no answer.
        """
        return RAGResult(
            answer=self.llm.generate_general(question, chat_history, on_token=on_token),
            sources=[],
            query=question,
            retrieved_count=0,
            grounded=False,
            no_retrieval=no_retrieval,
            general_fallback=True,
            prompt_build=prompt_build,
        )

    # Summaries

    def summary_parts(self, source_file: str) -> List[str]:
        """The whole document, split into pieces that each fit one prompt."""
        return self._pack([c["text"] for c in self.vector_store.all_chunks(source_file)])

    def _pack(self, texts: List[str]) -> List[str]:
        room = self.llm.prompt_budget() - self.llm.count_tokens(SUMMARY_SYSTEM_PROMPT) - 100
        parts, size = [], room
        for text in texts:
            cost = self.llm.count_tokens(text) + 2
            if size + cost > room:
                parts.append([])
                size = 0
            parts[-1].append(text)
            size += cost
        return ["\n\n".join(p) for p in parts]

    def summarize(self, source_file: str, on_token=None, on_progress=None) -> RAGResult:
        """
        Summarise a whole document. A long one is read part by part, and the notes are
        then summarised. on_progress(done, total) is called before each part.
        """
        parts = self.summary_parts(source_file)
        if not parts:
            raise ValueError(f"'{source_file}' is not indexed.")
        total = len(parts)
        while len(parts) > 1:
            notes = []
            for i, part in enumerate(parts):
                if on_progress:
                    on_progress(i, len(parts))
                notes.append(self.llm.generate(
                    f"PART {i + 1} OF {len(parts)} OF '{source_file}':\n\n{part}\n\n"
                    "List the key points of this part in at most 5 short bullets:", SUMMARY_SYSTEM_PROMPT))
            packed = self._pack(notes)
            if len(packed) >= len(parts):       # notes no shorter than the text: stop here
                packed = packed[:1]
            parts = packed
        kind = "NOTES COVERING ALL" if total > 1 else "TEXT"
        answer = self.llm.generate(
            f"{kind} OF '{source_file}':\n\n{parts[0]}\n\n"
            "Summarise the document: one sentence saying what it is, then its key points as bullets:",
            SUMMARY_SYSTEM_PROMPT, on_token)
        return RAGResult(answer=answer, sources=[], query=f"Summarise {source_file}", retrieved_count=total)

    # File management

    def save_uploaded_file(self, file_obj, filename: str) -> str:
        """
        Save a Streamlit UploadedFile to uploads_dir.
        Returns the full path to the saved file.

        The name comes from the client, so only its last component is used:
        "../../x.txt" must not escape uploads_dir.
        """
        filename = os.path.basename(filename.replace("\\", "/"))
        if filename in ("", ".", ".."):
            raise ValueError("Upload has no usable filename.")
        dest = os.path.join(self.uploads_dir, filename)
        with open(dest, "wb") as f:
            f.write(file_obj.read())
        return dest

    def delete_file(self, filename: str) -> bool:
        """
        Remove a file from disk AND remove its chunks from the index.
        Returns True on success.
        """
        with self._changes:
            self.vector_store.remove_files({filename})
            path = os.path.join(self.uploads_dir, filename)
            if os.path.exists(path):
                os.remove(path)
                return True
            return False

    def get_indexed_files(self) -> List[str]:
        """Return all filenames currently in the vector index."""
        return self.vector_store.get_indexed_files()

    def get_uploaded_files(self) -> List[Dict]:
        """
        Return metadata for all files in uploads_dir.
        Each dict has: name, size_bytes, extension, is_indexed.
        """
        indexed = set(self.get_indexed_files())
        results = []
        for fname in os.listdir(self.uploads_dir):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in (".pdf", ".txt"):
                continue
            fpath = os.path.join(self.uploads_dir, fname)
            results.append({
                "name":       fname,
                "size_bytes": os.path.getsize(fpath),
                "extension":  ext,
                "is_indexed": fname in indexed,
                "path":       fpath,
            })
        return results

    def chunk_count(self) -> int:
        return self.vector_store.chunk_count()

    # Persistence 

    @property
    def needs_reindex(self) -> bool:
        """The stored index is from an older version, or from other settings."""
        store = self.vector_store
        return store.outdated or (store.is_empty() and bool(store.legacy_files()))

    def load(self) -> bool:
        """
        Get the index ready. Returns True if it holds anything.

        An outdated or damaged index is rebuilt from the uploaded files. If an original
        is gone that would lose the document, so then it is left to the user (REINDEX).
        """
        store = self.vector_store
        if self.needs_reindex or store.recovered:
            known = set(store.get_indexed_files()) | store.legacy_documents()
            missing = known - {f["name"] for f in self.get_uploaded_files()}
            if missing:
                logger.warning("The index is outdated, but these originals are gone, so it was not "
                               "rebuilt: %s. REINDEX drops them.", ", ".join(sorted(missing)))
            else:
                logger.warning("The index is outdated. Rebuilding it from the uploaded files ...")
                self.reindex_all()
        return not store.is_empty()

    # Helpers

    def _get_all_upload_paths(self) -> List[str]:
        """All valid PDF/TXT paths in uploads_dir."""
        return [f["path"] for f in self.get_uploaded_files()]

    def get_llm_status(self) -> Dict:
        """Check that the LLM backend is reachable and its model is available."""
        running = self.llm.is_available()
        model_ready = self.llm.is_model_pulled() if running else False
        models = self.llm.list_models() if running else []
        return {
            "backend":     config.LLM_BACKEND.lower(),
            "running":     running,
            "model_ready": model_ready,
            "model":       self.llm.model,
            "models":      models,
        }
