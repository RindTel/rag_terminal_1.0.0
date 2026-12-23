"""
src/llm_client.py
─────────────────
LLM clients for the RAG pipeline, plus the shared prompt/token-budget logic.

Two interchangeable backends implement the same surface, selected by
config.LLM_BACKEND (see create_llm_client):

  - OllamaClient   — talks to a local Ollama daemon over HTTP. The dev default,
                     and what the eval harness + tests exercise.
  - LlamaCppClient — loads a GGUF in-process via llama-cpp-python. The packaged
                     desktop app's engine: no external daemon, no HTTP, nothing
                     to install. Auto-selected when the app is frozen.

Both share _RagPromptMixin (assemble/prompt_budget/rewrite-cleaning), because the
prompt construction and token budgeting are backend-agnostic — they depend only
on num_ctx/num_predict and the retrieved chunks, not on how tokens are generated.

Model: qwen2.5:7b via Ollama in development, Qwen3.5-2B GGUF in the bundle
  - Excellent English + code understanding
  - Strong at following RAG-style "answer from context" instructions
"""

import os
import re
import json
import math
import logging
import threading
import requests
from contextlib import closing
from dataclasses import dataclass, field
from typing import Callable, Iterator, List, Dict, Optional, Tuple

import config

logger = logging.getLogger(__name__)

# Token budgeting
#
# Ollama truncates an over-long prompt FROM THE LEFT — silently. That eats the
# chat history and then the HIGHEST-ranked context chunks, which are exactly the
# ones we most want the model to see. So we must know the prompt's token cost
# BEFORE sending it, and drop the lowest-ranked chunks ourselves.
#
# llama.cpp can count exactly (LlamaCppClient.count_tokens). Ollama has no tokenize call,
# and the user can switch models, so there we estimate, and lean towards OVER-counting:
# an under-count would bring the silent truncation back.
#
# Digits and punctuation cost about a token each, so tables need far more tokens than
# prose of the same length. Checked against Qwen's tokenizer on 1,511 real chunks: the
# estimate averages 1.65 times the true count, and the worst full prompt 0.90.

CHARS_PER_TOKEN = 4.0       # letters and spaces only

# Ollama wraps the prompt in the model's chat template (<|im_start|>system ...).
# Those tokens count against num_ctx but never appear in our text: an 18-char
# prompt reports 34 tokens. Measured ~28; rounded up.
CHAT_TEMPLATE_OVERHEAD_TOKENS = 48

# Final cushion against estimator drift on unusual input (dense CJK, base64...).
SAFETY_MARGIN_TOKENS = 96


def estimate_tokens(text: str) -> int:
    """
    Conservative token count. Deliberately over-estimates — see above.
    Never let this under-count; that is the bug, not a rounding detail.
    """
    symbols = sum(not (c.isalpha() or c.isspace()) for c in text)
    return math.ceil((len(text) - symbols) / CHARS_PER_TOKEN) + symbols


# [2] or [1, 3], but not code: `[2]`, items[2].
_CITATION = re.compile(r"```.*?```|`[^`\n]*`|(?:[ \t]|(?<!\w))\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]", re.S)


def check_citations(answer: str, n_sources: int) -> Tuple[str, List[int]]:
    """Remove citations of excerpts that do not exist. Returns (answer, numbers cited)."""
    cited = set()

    def check(m):
        if m.group(1) is None:      # code
            return m.group(0)
        numbers = [int(x) for x in m.group(1).split(",")]
        real = [x for x in numbers if 1 <= x <= n_sources]
        cited.update(real)
        if real == numbers:
            return m.group(0)
        return f" [{', '.join(map(str, real))}]" if real else ""
    return _CITATION.sub(check, answer), sorted(cited)


@dataclass
class PromptBuild:
    """A prompt plus an honest account of what had to be left out to fit."""
    prompt: str
    used_chunks: List[Dict] = field(default_factory=list)
    dropped_chunks: List[Dict] = field(default_factory=list)
    est_tokens: int = 0
    budget: int = 0
    history_dropped: bool = False

    @property
    def truncated(self) -> bool:
        return bool(self.dropped_chunks) or self.history_dropped


# Prompt templates

SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based on provided document excerpts.

RULES:
1. Answer ONLY using the information in the CONTEXT section below.
2. If the context does not contain enough information to answer, say:
   "I couldn't find a clear answer in the uploaded documents. Please try rephrasing or upload more relevant documents."
3. Be concise and accurate.
4. After each fact, put the number of the excerpt it came from in square brackets, like [2].
5. Never make up information that isn't in the context."""

RAG_PROMPT_TEMPLATE = """CONTEXT (excerpts from uploaded documents):
──────────────────────────────────────────
{context}
──────────────────────────────────────────

QUESTION: {question}

Answer based only on the context above:"""

# Used by the general-knowledge fallback: the question could NOT be answered from
# the user's documents, so answer from parametric memory — but LABEL it clearly so
# a general answer is never mistaken for a grounded one.
GENERAL_SYSTEM_PROMPT = """You are a helpful assistant. The user's question could NOT be answered from their uploaded documents.

Answer from your own general knowledge. Begin your reply with EXACTLY this line, on its own:
Not in your documents — from general knowledge:

Then give a concise, accurate answer. If you genuinely do not know, say so plainly. Never claim or imply this information came from the user's documents."""


SUMMARY_SYSTEM_PROMPT = """You summarise documents. Use ONLY the text you are given. Never add outside information. Be concise and keep important names, numbers and dates."""


# Shared prompt/budget logic (backend-agnostic)

class _RagPromptMixin:
    """
    Prompt assembly + token budgeting shared by every backend.

    Depends only on self.num_ctx / self.num_predict and the retrieved chunks, so
    it is identical whether tokens come from Ollama over HTTP or from an
    in-process GGUF. Both OllamaClient and LlamaCppClient inherit it.
    """

    @staticmethod
    def _clean_rewrite(text: str) -> str:
        """First non-empty line, stripped of quotes and a leading 'Standalone…:' echo."""
        line = next((l.strip() for l in text.splitlines() if l.strip()), "")
        line = re.sub(r'^(standalone( question)?|rewritten( question)?)\s*[:\-]\s*',
                      '', line, flags=re.I).strip()
        return line.strip('"\'' + '`').strip()

    # RAG helper

    def count_tokens(self, text: str) -> int:
        return estimate_tokens(text)

    def prompt_budget(self) -> int:
        """
        Tokens actually available for the prompt.

        num_ctx is the WHOLE window — prompt AND generation share it. Reserving
        num_predict is not optional: without it, a prompt that fits num_ctx
        leaves no room to answer.
        """
        return (
            self.num_ctx
            - self.num_predict
            - CHAT_TEMPLATE_OVERHEAD_TOKENS
            - SAFETY_MARGIN_TOKENS
        )

    @staticmethod
    def _format_chunk(i: int, chunk: Dict) -> str:
        source = chunk.get("source_file", "unknown")
        page = chunk.get("page_number")
        page_str = f" (page {page})" if page else ""
        return f"[{i}] From '{source}'{page_str}:\n{chunk['text']}"

    @staticmethod
    def _format_history(chat_history: Optional[List[Dict]]) -> str:
        if not chat_history:
            return ""
        turns = []
        for msg in chat_history[-6:]:
            role = "User" if msg["role"] == "user" else "Assistant"
            # Old citation numbers would point at the wrong excerpts in this prompt.
            turns.append(f"{role}: {check_citations(msg['content'], 0)[0][:300]}")
        if not turns:
            return ""
        return "RECENT CONVERSATION HISTORY:\n" + "\n".join(turns) + "\n\n"

    def assemble(
        self,
        question: str,
        retrieved_chunks: List[Dict],
        chat_history: Optional[List[Dict]] = None,
    ) -> PromptBuild:
        """
        Build the prompt within the token budget.

        Chunks arrive in RANK ORDER (highest similarity first — VectorStore.search
        sorts descending). We pack from the top and stop when the budget is spent,
        so the chunks that get dropped are always the LOWEST-ranked ones. Left to
        Ollama, the opposite happens: it truncates from the left and eats the best
        chunks first.

        Priority when space runs out:  context chunks (by rank) > chat history.
        """
        budget = self.prompt_budget()

        history = self._format_history(chat_history)
        scaffold = self.count_tokens(RAG_PROMPT_TEMPLATE.format(context="", question=question))
        fixed = self.count_tokens(SYSTEM_PROMPT) + scaffold

        def build(used: List[Dict], hist: str) -> str:
            context = "\n\n".join(self._format_chunk(i, c) for i, c in enumerate(used, 1))
            return hist + RAG_PROMPT_TEMPLATE.format(context=context, question=question)

        # History is the first thing sacrificed — it is conversational polish,
        # whereas the context chunks are the entire basis for a grounded answer.
        history_dropped = False
        if retrieved_chunks and fixed + self.count_tokens(history) >= budget:
            logger.warning(
                "Prompt budget (%d) exhausted before any context chunk fit — dropping chat history.",
                budget,
            )
            history, history_dropped = "", True

        spent = fixed + self.count_tokens(history)
        used: List[Dict] = []
        dropped: List[Dict] = []

        for chunk in retrieved_chunks:
            cost = self.count_tokens(self._format_chunk(len(used) + 1, chunk)) + 2  # +2 for the "\n\n" joiner
            if spent + cost <= budget:
                used.append(chunk)
                spent += cost
            else:
                dropped.append(chunk)

        # A single chunk larger than the whole budget would otherwise yield an
        # EMPTY context — worse than a partial one, because the model then
        # answers ungrounded. Truncate it instead.
        if retrieved_chunks and not used:
            room_chars = max(0, int((budget - spent) * CHARS_PER_TOKEN))
            head = dict(retrieved_chunks[0])
            head["text"] = head["text"][:room_chars].rstrip()
            if head["text"]:
                logger.warning(
                    "Top-ranked chunk alone exceeds the prompt budget — truncating it to fit."
                )
                used, dropped = [head], list(retrieved_chunks[1:])
                spent += self.count_tokens(self._format_chunk(1, head))

        if dropped:
            logger.warning(
                "Prompt budget: kept %d/%d chunk(s), dropped %d lowest-ranked "
                "(~%d/%d est. tokens). Raise num_ctx or lower top_k to fit more.",
                len(used), len(retrieved_chunks), len(dropped), spent, budget,
            )

        return PromptBuild(
            prompt=build(used, history),
            used_chunks=used,
            dropped_chunks=dropped,
            est_tokens=spent,
            budget=budget,
            history_dropped=history_dropped,
        )

    def generate(
        self,
        prompt: str,
        system: str = SYSTEM_PROMPT,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> str:
        """
        Return the full answer. on_token is called with the text SO FAR each time it
        grows. Raises if the backend fails.
        """
        text = ""
        # closing(): if on_token raises, release the backend now, not at garbage collection.
        with closing(self._tokens(prompt, system)) as tokens:
            for token in tokens:
                text += token
                if on_token:
                    on_token(text)
        return text.strip()

    def _tokens(self, prompt: str, system: str) -> Iterator[str]:
        """The model call: yield pieces of the answer. Implemented per backend."""
        raise NotImplementedError

    def generate_general(
        self,
        question: str,
        chat_history: Optional[List[Dict]] = None,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> str:
        """
        Answer from the model's own general knowledge (NO document context), using
        GENERAL_SYSTEM_PROMPT so the reply self-labels as not-from-your-documents.
        """
        hist = self._format_history(chat_history)
        prompt = f"{hist}QUESTION: {question}\n\nAnswer:"
        return self.generate(prompt, GENERAL_SYSTEM_PROMPT, on_token)

    # Query rewriting (backend-agnostic prompt + guard rails; each backend only
    # supplies _raw_rewrite, the actual model call).

    def rewrite_query(self, question: str, chat_history: List[Dict]) -> str:
        """
        Rewrite a conversational follow-up into a standalone query using the last
        couple of turns. Returns the rewritten query, or the ORIGINAL question if
        anything looks off — a bad rewrite must never hurt retrieval more than the
        raw query would. Deterministic (temperature 0, fixed seed) so eval runs
        stay reproducible.
        """
        recent = (chat_history or [])[-4:]   # last ~2 turns
        convo = "\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content'][:300]}"
            for m in recent
        )
        prompt = (
            "Rewrite the user's follow-up question into a standalone question that "
            "makes sense on its own, using the conversation for context. Resolve "
            "pronouns and references (it, they, that, ...) to what they refer to. "
            "Output ONLY the rewritten question on a single line — no preamble, no "
            "quotes. If the question is already standalone, output it unchanged.\n\n"
            f"Conversation:\n{convo}\n\n"
            f"Follow-up: {question}\n"
            "Standalone question:"
        )
        try:
            text = self._raw_rewrite(prompt)
        except Exception as e:
            logger.warning("Query rewrite failed (%s) — using the original query.", e)
            return question

        rewritten = self._clean_rewrite(text)
        # Guard rails: empty or implausibly long → distrust it, keep the original.
        if not rewritten or len(rewritten) > max(80, len(question) * 4):
            logger.info("Query rewrite discarded (implausible) — using original.")
            return question
        if rewritten.lower() != question.lower():
            logger.info("Rewrote query %r -> %r", question, rewritten)
        return rewritten

    def _raw_rewrite(self, prompt: str) -> str:
        """Run the rewrite prompt through the backend, returning the raw text.
        Deterministic (temp 0, seed 0, 64-token cap). Overridden per backend."""
        raise NotImplementedError


# OllamaClient

class OllamaClient(_RagPromptMixin):
    """
    Thin wrapper around the Ollama HTTP API.
    """

    def __init__(
        self,
        model: str = None,
        base_url: str = None,
        temperature: float = None,
        top_p: float = None,
        num_ctx: int = None,      # Context window size (tokens)
        num_predict: int = None,  # Max tokens to generate
    ):
        """
        Args:
            model:       Ollama model name (e.g. 'qwen2.5:7b', 'qwen2.5:3b').
            base_url:    Where Ollama is running.
            temperature: Lower = more factual/deterministic (0.1 is good for RAG).
            top_p:       Nucleus sampling threshold.
            num_ctx:     Total context window — prompt AND generation share it.
                         prompt_budget() derives the real prompt limit from
                         num_ctx minus num_predict.
            num_predict: Maximum tokens in the response.

        Every argument defaults to config.py (which honours env vars).
        """
        self.model       = model if model is not None else config.OLLAMA_MODEL
        self.base_url    = (base_url if base_url is not None else config.OLLAMA_BASE_URL).rstrip("/")
        self.temperature = temperature if temperature is not None else config.LLM_TEMPERATURE
        self.top_p       = top_p if top_p is not None else config.LLM_TOP_P
        self.num_ctx     = num_ctx if num_ctx is not None else config.LLM_NUM_CTX
        self.num_predict = num_predict if num_predict is not None else config.LLM_NUM_PREDICT

    # Health check

    def is_available(self) -> bool:
        """Ping Ollama to check if it's running."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            return resp.status_code == 200
        except Exception:
            return False

    def is_model_pulled(self) -> bool:
        """Check if the selected model is already downloaded."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if resp.status_code != 200:
                return False
            models = resp.json().get("models", [])
            return any(m["name"].startswith(self.model.split(":")[0]) for m in models)
        except Exception:
            return False

    def list_models(self) -> List[str]:
        """Return names of all models available in this Ollama instance."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if resp.status_code == 200:
                return [m["name"] for m in resp.json().get("models", [])]
        except Exception:
            pass
        return []

    def _tokens(self, prompt: str, system: str) -> Iterator[str]:
        payload = {
            "model":  self.model,
            "prompt": prompt,
            "system": system,
            "stream": True,
            "options": {
                "temperature": self.temperature,
                "top_p":       self.top_p,
                "num_ctx":     self.num_ctx,
                "num_predict": self.num_predict,
            },
        }
        try:
            # The timeout is per wait, not for the whole answer: it covers reading the
            # prompt, which is the slow part on a CPU.
            with requests.post(f"{self.base_url}/api/generate", json=payload,
                               stream=True, timeout=180) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    data = json.loads(line) if line else {}
                    if data.get("error"):
                        raise RuntimeError(f"Ollama error: {data['error']}")
                    if data.get("response"):
                        yield data["response"]
        except requests.exceptions.Timeout:
            raise TimeoutError("Ollama took too long to respond. Try a smaller model like 'qwen2.5:3b'.")
        except requests.exceptions.ConnectionError:
            raise ConnectionError("Cannot connect to Ollama. Make sure it's running:\n  ollama serve")
        except requests.exceptions.HTTPError as e:
            raise RuntimeError(f"Ollama HTTP error: {e}")

    # Query rewriting — model call only; prompt + guard rails live in the mixin.

    def _raw_rewrite(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0, "seed": 0, "num_predict": 64,
                        "num_ctx": self.num_ctx},
        }
        resp = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=30)
        resp.raise_for_status()
        return (resp.json().get("response") or "").strip()


# LlamaCppClient

class LlamaCppClient(_RagPromptMixin):
    """
    In-process LLM backend using llama-cpp-python — the packaged app's engine.

    Loads a GGUF model directly: no Ollama daemon, no HTTP, nothing to install.
    The model is memory-mapped LAZILY on first generation so construction and
    health checks stay cheap — a 2 GB mmap must never happen just to render the
    sidebar status.

    Exposes the same surface RAGPipeline/UI rely on (is_available, is_model_pulled,
    list_models, generate, rewrite_query) plus the shared
    prompt/budget logic from _RagPromptMixin.
    """

    def __init__(
        self,
        model: str = None,
        model_path: str = None,
        temperature: float = None,
        top_p: float = None,
        num_ctx: int = None,
        num_predict: int = None,
    ):
        self.model_path  = model_path if model_path is not None else config.LLAMACPP_MODEL_PATH
        # Display name for the UI/status — derived from the file, not a daemon tag.
        self.model       = model if model is not None else os.path.basename(self.model_path)
        self.temperature = temperature if temperature is not None else config.LLM_TEMPERATURE
        self.top_p       = top_p if top_p is not None else config.LLM_TOP_P
        self.num_ctx     = num_ctx if num_ctx is not None else config.LLM_NUM_CTX
        self.num_predict = num_predict if num_predict is not None else config.LLM_NUM_PREDICT
        self._llama = None
        # A Llama context is not thread-safe, and browser tabs share this client.
        self._lock = threading.Lock()

    # Model loading (lazy)

    def _get_llama(self):
        if self._llama is None:
            try:
                from llama_cpp import Llama
            except ImportError:
                raise ImportError(
                    "llama-cpp-python is required for the llamacpp backend.\n"
                    "Install with:  pip install llama-cpp-python"
                )
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"GGUF model not found at '{self.model_path}'. Set "
                    "LLAMACPP_MODEL_PATH or bundle the model under resources/models/."
                )
            logger.info("Loading GGUF model '%s' (n_ctx=%d) ...", self.model_path, self.num_ctx)
            options = dict(model_path=self.model_path, n_ctx=self.num_ctx, verbose=False)
            try:
                self._llama = Llama(n_gpu_layers=config.LLAMACPP_GPU_LAYERS, **options)
            except ValueError as e:         # typically: not enough free memory on the card
                if config.LLAMACPP_GPU_LAYERS == 0:
                    raise
                logger.warning("Could not load the model on the GPU (%s). Using the CPU.", e)
                # With 0 layers alone it would still reserve working memory on the card.
                self._llama = Llama(n_gpu_layers=0, offload_kqv=False, op_offload=False, **options)
            logger.info("llama.cpp model ready.")
        return self._llama

    def count_tokens(self, text: str) -> int:
        """Exact."""
        with self._lock:
            llama = self._get_llama()
        return len(llama.tokenize(text.encode("utf-8"), add_bos=False))

    # Health checks

    def is_available(self) -> bool:
        """Available iff the GGUF file is on disk. Does NOT load the model."""
        return os.path.exists(self.model_path)

    def is_model_pulled(self) -> bool:
        """Same signal as is_available — the model IS the bundled file."""
        return os.path.exists(self.model_path)

    def list_models(self) -> List[str]:
        return [self.model]

    def _tokens(self, prompt: str, system: str) -> Iterator[str]:
        # create_chat_completion applies the GGUF's own chat template, matching
        # how Ollama wraps `system` + `prompt`.
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        with self._lock:
            for chunk in self._get_llama().create_chat_completion(
                messages=messages,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.num_predict,
                stream=True,
            ):
                token = chunk["choices"][0].get("delta", {}).get("content")
                if token:
                    yield token

    # Query rewriting — model call only; prompt + guard rails live in the mixin.

    def _raw_rewrite(self, prompt: str) -> str:
        with self._lock:
            out = self._get_llama().create_completion(
                prompt=prompt, temperature=0.0, seed=0, max_tokens=64,
            )
        return (out["choices"][0]["text"] or "").strip()


# Backend factory

def create_llm_client(model: str = None, backend: str = None, **kwargs):
    """
    Build the LLM client for the configured backend.

    backend defaults to config.LLM_BACKEND ('ollama' in dev, 'llamacpp' when
    frozen). Signature-compatible with the old OllamaClient(model=...) call, so
    RAGPipeline needs only a one-line change.
    """
    backend = (backend or config.LLM_BACKEND).lower()
    if backend == "llamacpp":
        # `model` is an Ollama tag. The GGUF path decides what runs here, so let the
        # client name itself after that file instead of showing the wrong model.
        return LlamaCppClient(**kwargs)
    if backend == "ollama":
        return OllamaClient(model=model, **kwargs)
    raise ValueError(
        f"Unknown LLM_BACKEND {backend!r} (expected 'ollama' or 'llamacpp')."
    )
