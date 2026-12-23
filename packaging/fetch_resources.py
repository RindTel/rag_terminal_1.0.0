"""
packaging/fetch_resources.py
────────────────────────────
Populate resources/ with everything the packaged app needs to run fully offline:

  resources/
    models/     the LLM named by config.BUNDLED_MODEL (1.3 GB)
    fastembed/  ONNX embedder + reranker

Run once on the build machine BEFORE PyInstaller:

    python packaging/fetch_resources.py

Idempotent — skips anything already present. Requires: huggingface_hub and
fastembed (both in the build environment).
"""

import hashlib
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

RESOURCES = config.RESOURCES_DIR

# Apache-2.0. A fixed version, checked after download.
GGUF_REPO     = "unsloth/Qwen3.5-2B-GGUF"
GGUF_FILE     = config.BUNDLED_MODEL
GGUF_REVISION = "f6d5376be1edb4d416d56da11e5397a961aca8ae"
GGUF_SHA256   = "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223"
EMBED_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL  = config.RERANK_MODEL


def fetch_gguf():
    from huggingface_hub import hf_hub_download
    dest_dir = os.path.join(RESOURCES, "models")
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, GGUF_FILE)
    if os.path.exists(dest):
        print("[skip] GGUF already present:", dest)
        return
    print(f"[fetch] {GGUF_FILE} from {GGUF_REPO} (1.3 GB) ...")
    src = hf_hub_download(repo_id=GGUF_REPO, filename=GGUF_FILE, revision=GGUF_REVISION)
    with open(src, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != GGUF_SHA256:
        raise SystemExit(f"{GGUF_FILE} has the wrong checksum: {digest}")
    shutil.copy(src, dest)
    print("[ok]  GGUF ->", dest)


def fetch_fastembed():
    cache = os.path.join(RESOURCES, "fastembed")
    os.makedirs(cache, exist_ok=True)
    from fastembed import TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    print("[fetch] fastembed embedder into", cache, "...")
    TextEmbedding(model_name=EMBED_MODEL, cache_dir=cache)
    print("[fetch] fastembed reranker ...")
    TextCrossEncoder(model_name=RERANK_MODEL, cache_dir=cache)
    print("[ok]  fastembed models cached under", cache)


if __name__ == "__main__":
    os.makedirs(RESOURCES, exist_ok=True)
    fetch_gguf()
    fetch_fastembed()
    print("\nAll resources ready under", RESOURCES)
