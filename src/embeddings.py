"""
src/embeddings.py
─────────────────
The embedding model, run through fastembed (ONNX, no PyTorch). Development, tests,
benchmark and the packaged app all use this one path, so what is measured is what ships.
"""

import logging
import os

import numpy as np

import config

logger = logging.getLogger(__name__)

# fastembed defaults to 256, which peaks at 2.6 GB on full-size chunks. 8 peaks at
# 0.3 GB and is faster on CPU.
BATCH_SIZE = 8


def fastembed_kwargs():
    """Use the bundled models when present (offline), else fastembed's own cache."""
    if os.path.isdir(config.FASTEMBED_CACHE):
        return {"cache_dir": config.FASTEMBED_CACHE}
    return {}


class Embedder:
    def __init__(self, model_name):
        # fastembed needs the full Hub id; bare names are sentence-transformers ones.
        self.model_name = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
        self._model = None
        self._tokenizer = None

    def _get(self):
        if self._model is None:
            from fastembed import TextEmbedding
            logger.info("Loading embedding model '%s' ...", self.model_name)
            self._model = TextEmbedding(model_name=self.model_name, **fastembed_kwargs())
            # fastembed ships MiniLM capped at 128 tokens and truncates silently, so
            # most of every chunk was never embedded. Set the limit explicitly, and
            # pad to the batch instead of to a fixed length.
            tok = self._model.model.tokenizer
            pad = tok.padding or {}
            tok.enable_truncation(max_length=config.EMBED_MAX_SEQ)
            tok.enable_padding(pad_id=pad.get("pad_id", 0), pad_token=pad.get("pad_token", "[PAD]"))
        return self._model

    def encode(self, texts):
        """float32 array (len(texts), dim), unit length, so a dot product is the cosine."""
        vectors = np.vstack(list(self._get().embed(list(texts), batch_size=BATCH_SIZE))).astype("float32")
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

    def get_tokenizer(self):
        """The model's own tokenizer, without padding or truncation: true token counts."""
        if self._tokenizer is None:
            from tokenizers import Tokenizer
            self._tokenizer = Tokenizer.from_str(self._get().model.tokenizer.to_str())
            self._tokenizer.no_padding()
            self._tokenizer.no_truncation()
        return self._tokenizer

    def get_max_seq_length(self):
        """Read back from the live tokenizer: the limit that is actually applied."""
        return self._get().model.tokenizer.truncation["max_length"]
