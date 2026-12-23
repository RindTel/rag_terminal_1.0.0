"""
src/hybrid_retriever.py
───────────────────────
Keyword search and vector search, merged by rank, then reordered by a cross-encoder.

Vectors blur exact tokens (error codes, acronyms, names); keywords miss paraphrases.
Reciprocal Rank Fusion merges the two without comparing their scores, and the
cross-encoder then reads each candidate next to the question.
"""

import logging
from typing import Dict, List, Tuple

import config
from .embeddings import fastembed_kwargs

logger = logging.getLogger(__name__)

_reranker = None


def _rerank_scores(query: str, texts: List[str]) -> List[float]:
    global _reranker
    if _reranker is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        logger.info("Loading reranker '%s' ...", config.RERANK_MODEL)
        _reranker = TextCrossEncoder(model_name=config.RERANK_MODEL, **fastembed_kwargs())
    return [float(s) for s in _reranker.rerank(query, texts, batch_size=8)]


def hybrid_search(store, query: str, top_k: int, source_file: str = None) -> List[Tuple[dict, float]]:
    """
    [(chunk, score)], best first. score is the cross-encoder's, or the fusion score
    when reranking is off.
    """
    n = config.HYBRID_CANDIDATES
    fused: Dict[int, float] = {}
    pool: Dict[int, dict] = {}
    for hits in (store.keyword_search(query, n, source_file), store.search(query, n, source_file=source_file)):
        for rank, (chunk, _) in enumerate(hits):
            pool[chunk["id"]] = chunk
            fused[chunk["id"]] = fused.get(chunk["id"], 0.0) + 1.0 / (config.RRF_K + rank)

    ranked = [(pool[i], s) for i, s in sorted(fused.items(), key=lambda kv: -kv[1])]
    if not config.RERANK or not ranked:
        return ranked[:top_k]

    chunks = [c for c, _ in ranked[:n]]
    scored = sorted(zip(chunks, _rerank_scores(query, [c["text"] for c in chunks])),
                    key=lambda cs: -cs[1])
    if config.RERANK_SCORE_THRESHOLD is not None:
        scored = [cs for cs in scored if cs[1] >= config.RERANK_SCORE_THRESHOLD]
    return scored[:top_k]
