"""
config.py
─────────
Central configuration for QwenRAG.

Every value here is a real default — the code reads them. Change a value (or set
the matching env var) and the app's behaviour changes. Nothing here is decorative.

Env vars override file defaults, so you can do:

    TOP_K=8 LOG_LEVEL=DEBUG streamlit run app.py
"""

import glob
import os
import sys
import logging

# Runtime mode
# ────────────
# "Frozen" == running inside the packaged desktop app (PyInstaller). In that mode
# the app is fully self-contained: an embedded llama.cpp engine instead of the
# Ollama daemon, and every model bundled — no network. Search is the same either way.

IS_FROZEN = bool(getattr(sys, "frozen", False))


def _resources_dir() -> str:
    """Directory holding the bundled models."""
    if IS_FROZEN:
        # PyInstaller onefile unpacks to _MEIPASS; onedir puts data beside the exe.
        base = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "resources")


RESOURCES_DIR = os.getenv("QWENRAG_RESOURCES_DIR", _resources_dir())


def _default_data_dir() -> str:
    """
    Per-user writable dir for uploads + index.

    An installed app often lives in a read-only location (Program Files), so the
    bundle must NOT write beside its executable. In dev this returns "" and the
    paths below stay CWD-relative — exactly the original behaviour.
    """
    if IS_FROZEN:
        try:
            from platformdirs import user_data_dir
            return user_data_dir("QwenRAG", "QwenRAG")
        except Exception:
            # platformdirs missing is not fatal — fall back beside the executable.
            return os.path.join(os.path.dirname(sys.executable), "data")
    return ""

_DATA_DIR = _default_data_dir()

# Paths

UPLOADS_DIR     = os.getenv("QWENRAG_UPLOADS_DIR",     os.path.join(_DATA_DIR, "uploads")     if _DATA_DIR else "uploads")
VECTORSTORE_DIR = os.getenv("QWENRAG_VECTORSTORE_DIR", os.path.join(_DATA_DIR, "vectorstore") if _DATA_DIR else "vectorstore")

# When frozen, forbid accidental HuggingFace network access — everything is
# bundled. Not set in dev, so the normal HF cache/download path is unaffected.
if IS_FROZEN:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

# LLM backend
#
# "ollama"   — talk to the Ollama daemon (dev default; what the eval + tests use).
# "llamacpp" — load a GGUF in-process via llama-cpp-python (the packaged app; no
#              external daemon). Auto-selected when frozen.

LLM_BACKEND = os.getenv("LLM_BACKEND", "llamacpp" if IS_FROZEN else "ollama")

# Ollama

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "qwen2.5:7b")

# llama.cpp: the GGUF model used when LLM_BACKEND == "llamacpp". To use another one in
# the packaged app, put its .gguf file in the "models" folder beside the uploads.

BUNDLED_MODEL = "Qwen3.5-2B-Q4_K_M.gguf"
USER_MODELS_DIR = os.path.join(_DATA_DIR, "models")


def _model_path() -> str:
    own = sorted(glob.glob(os.path.join(USER_MODELS_DIR, "*.gguf")))
    return own[0] if own else os.path.join(RESOURCES_DIR, "models", BUNDLED_MODEL)


LLAMACPP_MODEL_PATH = os.getenv("LLAMACPP_MODEL_PATH") or _model_path()

# Model layers to run on the graphics card: -1 = all, 0 = none (CPU only). It needs a
# llama-cpp-python built for GPUs (the Linux bundle has the Vulkan one). Without one,
# without a usable card, or without room on it, the CPU is used.
LLAMACPP_GPU_LAYERS = int(os.getenv("LLAMACPP_GPU_LAYERS", "-1"))

# LLM generation parameters

LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))   # Low = factual
LLM_TOP_P       = float(os.getenv("LLM_TOP_P",       "0.9"))

# num_ctx is the WHOLE window — prompt AND generation share it. The prompt
# budgeter (OllamaClient.prompt_budget) derives its limit from these two, so
# raising num_ctx here is what lets more retrieved chunks reach the model.
LLM_NUM_CTX     = int(os.getenv("LLM_NUM_CTX",     "4096"))
LLM_NUM_PREDICT = int(os.getenv("LLM_NUM_PREDICT", "1024"))    # Max output tokens

# Embedding model: any fastembed text model (runs on CPU, no PyTorch).
#
# Changing this, EMBED_MAX_SEQ or the chunk sizes makes the stored index outdated.
# The app rebuilds it from the uploaded files on the next start.

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Tokens the model reads per chunk. The rest would be silently ignored, so the
# chunker refuses a CHUNK_TOKENS that does not fit.
EMBED_MAX_SEQ = int(os.getenv("EMBED_MAX_SEQ", "256"))

# Where the bundled models live (filled by packaging/fetch_resources.py). If missing,
# fastembed downloads to its own cache on first use.
FASTEMBED_CACHE = os.getenv("QWENRAG_FASTEMBED_CACHE", os.path.join(RESOURCES_DIR, "fastembed"))

# Document chunking
#
# Sized in TOKENS of the embedding model, not words. Words were an early bug: 512-word
# chunks became ~875 tokens and the model only read the first 254.

CHUNK_TOKENS         = int(os.getenv("CHUNK_TOKENS",         "220"))
CHUNK_OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP_TOKENS", "32"))

# Retrieval

TOP_K           = int(os.getenv("TOP_K",           "6"))
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.25"))  # Min cosine similarity (vector-only path)

# Hybrid retrieval (BM25 + vector, fused with RRF, reranked by a cross-encoder)
#
# Vector-only retrieval is weak on exact tokens — error codes, acronyms, proper
# nouns — because dense embeddings blur them. The BM25 arm matches them
# literally; the reranker then promotes the truly relevant chunk. Set
# HYBRID_RETRIEVAL=false to fall back to the exact pure-vector path.

def _env_bool(name, default):
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")

HYBRID_RETRIEVAL = _env_bool("HYBRID_RETRIEVAL", True)   # master flag; False = vector-only

# Conversational query rewriting.
#
# A follow-up like "what about its limitations?" is embedded with "it" unresolved,
# so retrieval can't tell what it's about. When on, a referential query is
# rewritten into a standalone one (using recent turns) BEFORE retrieval. Gated on
# a follow-up signal — standalone questions are never rewritten, so they pay no
# latency. Set false to fall back to raw-query retrieval.
QUERY_REWRITE = _env_bool("QUERY_REWRITE", True)

# General-knowledge fallback.
#
# When the documents can't answer — nothing indexed, nothing retrieved, or the
# grounded answer abstains — fall back to the LLM's own general knowledge, clearly
# LABELLED as not-from-your-documents (see GENERAL_SYSTEM_PROMPT). Grounded answers
# with sufficient context are untouched. Set False for strict document-only mode.
GENERAL_FALLBACK = _env_bool("GENERAL_FALLBACK", True)
RERANK           = _env_bool("RERANK", True)            # rerank fused candidates
RERANK_MODEL     = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")   # fastembed name
HYBRID_CANDIDATES = int(os.getenv("HYBRID_CANDIDATES", "20"))  # per-arm pool before fusion
RRF_K             = int(os.getenv("RRF_K", "60"))             # reciprocal-rank-fusion constant

# Optional abstention gate on the cross-encoder's relevance logit.
#
# OFF by default (None), and deliberately so: on real 220-token technical chunks
# the cross-encoder's absolute scores do NOT cleanly separate answerable from
# unanswerable — a correct answer can score -5 while an irrelevant chunk scores
# -2. Abstention is the LLM's job (system-prompt rule #2, proven 2/2 on the
# unanswerable eval), not retrieval's. Retrieval returns the top_k reranked
# chunks and lets the model decline if they don't actually answer.
#
# Set a float to re-enable the gate (chunks scoring below it are dropped) only
# if you have calibrated it against your own corpus.
_rst = os.getenv("RERANK_SCORE_THRESHOLD")
RERANK_SCORE_THRESHOLD = float(_rst) if _rst not in (None, "") else None

# Query log
#
# With QUERY_LOG=true, each question adds one JSON line to queries.jsonl beside the index:
# the question, the chunks found, the timings and the outcome. Off by default because it
# keeps your questions on disk. It never holds answers or document text.
QUERY_LOG = _env_bool("QUERY_LOG", False)
QUERY_LOG_MAX_BYTES = 5_000_000     # then it starts again, keeping one older file

# UI

# Slider max. Safe at 10: the prompt budgeter drops the lowest-ranked chunks if
# they don't fit, rather than letting Ollama truncate the highest-ranked ones.
UI_MAX_TOP_K = int(os.getenv("UI_MAX_TOP_K", "10"))

# Logging

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


def configure_logging():
    """
    Install a root log handler.

    Without this, every logger.warning() in the app goes nowhere — including the
    ones that matter most: NO_RETRIEVAL (the answer is not grounded in your
    documents), the prompt budgeter dropping chunks, and the embedding-truncation
    guard. Streamlit does not configure logging for you, so this must be called
    from each entry point.
    """
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
        format="%(levelname)-8s %(name)s: %(message)s",
    )
    # These are chatty at INFO and drown out our own logs.
    for noisy in ("httpx", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
