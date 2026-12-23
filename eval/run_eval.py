"""
Benchmark for the RAG pipeline. Goes through RAGPipeline.retrieve() and .query(),
so it measures what the app does.

    python eval/fetch_corpus.py              # once: downloads the PDFs
    python eval/run_eval.py                  # retrieval only, no LLM, ~2 min
    python eval/run_eval.py --gate           # same, exit 1 below the minimums
    python eval/run_eval.py --answers 40     # also answer 40 questions with the LLM

Retrieval is scored twice: "vector" is the embedding search alone and "full" is
what users get (keywords + vectors + reranker). Keep both. The reranker and keyword
search can hide a broken embedder: that is how a bug that dropped 42% of the indexed
text once passed this benchmark.

A question is a hit at k when ALL its evidence is within the top k chunks.
"""

import argparse
import json
import os
import re
import sys
import tempfile
import time
from glob import glob

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import config
from src.rag_pipeline import RAGPipeline, is_refusal

KS = (1, 3, 6)
DEPTH = 10

# Minimums for --gate. Shifting chunk boundaries alone moves mrr by about 0.03 and
# hit rates by 3 points, so smaller differences between two runs mean nothing.
GATE = {"tail coverage": 0.65, "vector mrr": 0.42, "full hit@6": 0.72, "full mrr": 0.56}


def norm(s):
    """Letters and digits only, so line breaks and hyphenation never matter."""
    return re.sub(r"[\W_]+", "", s.lower())


def has_fact(answer, fact):
    """
    Whole words and numbers only: "8" must not match "SP 800-63B". A fact can list
    alternatives, "revoke|revocation".
    """
    def clean(s):
        return re.sub(r"[\s\-–*_`]+", " ", s.lower())
    return any(re.search(rf"(?<!\w){re.escape(clean(f))}" + (r"(?![.,]?\d)" if f[-1].isdigit() else ""), clean(answer))
               for f in fact.split("|"))


def evidence_rank(texts, evidence):
    """1-based rank at which every passage has been seen, or None."""
    ranks = []
    for alternatives in evidence:
        quotes = [norm(a) for a in alternatives]
        rank = next((i for i, t in enumerate(texts, 1) if any(q in t for q in quotes)), None)
        if rank is None:
            return None
        ranks.append(rank)
    return max(ranks)


def score(ranks):
    n = len(ranks)
    out = {f"hit@{k}": sum(r is not None and r <= k for r in ranks) / n for k in KS}
    out["mrr"] = sum(1 / r for r in ranks if r) / n
    return out


def run_retrieval(pipe, questions):
    """{mode: {question id: rank}}"""
    modes = {"vector": False, "full": True}
    saved = config.HYBRID_RETRIEVAL, pipe.score_threshold
    pipe.score_threshold = 0.0
    result = {}
    for mode, hybrid in modes.items():
        config.HYBRID_RETRIEVAL = hybrid
        t0 = time.time()
        result[mode] = {
            q["id"]: evidence_rank([norm(c["text"]) for c, _ in pipe.retrieve(q["q"], top_k=DEPTH)],
                                   q["evidence"])
            for q in questions
        }
        s = score(list(result[mode].values()))
        ms = (time.time() - t0) / len(questions) * 1000
        print(f"  {mode:<7}" + "  ".join(f"{k} {v:4.0%}" if k != "mrr" else f"mrr {v:.3f}"
                                         for k, v in s.items()) + f"   {ms:.0f} ms/question")
    config.HYBRID_RETRIEVAL, pipe.score_threshold = saved
    return result


def tail_coverage(pipe, n=150):
    """
    Share of chunks that vector search finds from words late in their own text. A
    healthy embedder scores near 100%. One that silently truncates cannot see them.
    (Not the very end: that part overlaps the next chunk.)
    """
    chunks = [c for c in pipe.vector_store.all_chunks() if len(c["text"].split()) > 80]
    chunks = chunks[:: max(1, len(chunks) // n)]
    found = 0
    for c in chunks:
        words = c["text"].split()
        query = " ".join(words[int(len(words) * 0.65):int(len(words) * 0.8)])
        found += c["id"] in [h["id"] for h, _ in pipe.vector_store.search(query, 3)]
    return found / len(chunks)


def sample(questions, n):
    """Every k-th question, so each document and question type stays represented."""
    pool = [q for q in questions if q.get("facts") or q["type"] == "unanswerable"]
    return pool[:: max(1, round(len(pool) / n))] if n else pool


def run_answers(pipe, questions):
    rows = []
    for i, q in enumerate(questions, 1):
        t0 = time.time()
        r = pipe.query(q["q"], chat_history=q.get("history"), general_fallback=False)
        refused = r.no_retrieval or is_refusal(r.answer)
        if q["type"] == "unanswerable":
            ok = refused
        else:
            ok = all(has_fact(r.answer, f) for f in q["facts"])
        rows.append({"id": q["id"], "type": q["type"], "ok": ok, "refused": refused,
                     "seconds": round(time.time() - t0, 1), "answer": r.answer})
        print(f"  [{i}/{len(questions)}] {'ok  ' if ok else 'FAIL'} {rows[-1]['seconds']:5.1f}s "
              f"{q['id']}  {q['q'][:60]}", flush=True)
    for kind in ("answerable", "unanswerable"):
        part = [r for r in rows if (r["type"] == "unanswerable") == (kind == "unanswerable")]
        if part:
            print(f"  {kind}: {sum(r['ok'] for r in part)}/{len(part)} correct, "
                  f"{sum(r['refused'] for r in part)} refused")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--gate", action="store_true", help="exit 1 if retrieval is below GATE")
    ap.add_argument("--answers", type=int, metavar="N", help="also answer about N questions (0 = all)")
    ap.add_argument("--json", metavar="FILE", help="save per-question results, to compare runs")
    args = ap.parse_args()

    corpus = sorted(glob(os.path.join(HERE, "corpus", "*.txt")) + glob(os.path.join(HERE, "corpus", "pdf", "*.pdf")))
    if not any(f.endswith(".pdf") for f in corpus):
        sys.exit("No PDFs found. Run: python eval/fetch_corpus.py")
    with open(os.path.join(HERE, "golden_set.json"), encoding="utf-8") as f:
        questions = json.load(f)["questions"]

    # A throwaway index: the user's own is never touched.
    with tempfile.TemporaryDirectory() as tmp:
        pipe = RAGPipeline(uploads_dir=os.path.join(tmp, "uploads"), vectorstore_dir=os.path.join(tmp, "store"))
        t0 = time.time()
        _, errors = pipe.ingest_files(corpus)
        if errors:
            sys.exit("\n".join(errors))
        print(f"{config.EMBEDDING_MODEL}: {pipe.chunk_count()} chunks from {len(corpus)} files, "
              f"indexed in {time.time() - t0:.0f} s")

        # Follow-ups need the LLM to rewrite them, so they are only scored with --answers.
        answerable = [q for q in questions if q["evidence"] and "history" not in q]
        print(f"\nRETRIEVAL ({len(answerable)} questions)")
        ranks = run_retrieval(pipe, answerable)

        coverage = tail_coverage(pipe)
        print(f"  text late in a chunk is searchable: {coverage:.0%}")

        chunks = [norm(c["text"]) for c in pipe.vector_store.all_chunks()]
        lost = [q["id"] for q in answerable if evidence_rank(chunks, q["evidence"]) is None]
        if lost:
            print("  evidence split or missing in every chunk:", ", ".join(lost))
        missed = [i for i, r in ranks["full"].items() if r is None or r > max(KS)]
        print(f"  missed in the top {max(KS)}:", ", ".join(missed) or "none")

        answers = None
        if args.answers is not None:
            print("\nANSWERS (general-knowledge fallback off)")
            pipe.llm.temperature = 0.0
            answers = run_answers(pipe, sample(questions, args.answers))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"ranks": ranks, "answers": answers}, f, indent=1)

    got = {"tail coverage": coverage,
           **{f"{mode} {k}": v for mode in ranks for k, v in score(list(ranks[mode].values())).items()}}
    failed = [f"{name}: {got[name]:.3f} is below {floor}" for name, floor in GATE.items() if got[name] < floor]
    if args.gate:
        print("\nGATE", "FAILED\n  " + "\n  ".join(failed) if failed else "passed")
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
