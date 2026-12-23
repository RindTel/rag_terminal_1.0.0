# QwenRAG technical audit

Audited 2026-12-22 at commit `981e3b5` (branch `desktop-zero-setup-app`). The findings and line numbers below describe that commit.

> **Update, same day: Phase 1 is implemented** on branch `phase-1-fixes`. F1, F2, F3, F6, F7, F8, F11 and F13 are fixed, with regression tests for F1, F2, F3, F7 and F8. The unused `_last_*` accessors listed under Remove are gone too. Bundles built before this change, including `v0.1.0-rc6`, still have the F1 bug.
>
> **Phase 2 is implemented too.** See [Phase 2 results](#phase-2-results): two of the recommendations below, bge-small and heading-aware chunks, were tried and **rejected** because they did not improve results. F4 is fixed. F5, F9, F10, F12, F14 and F15 remain open, except where Phase 2 results say otherwise.
>
> **Phases 3 and 4 are implemented as well.** See [Phase 3 results](#phase-3-results) and [Phase 4 results](#phase-4-results). F5, F9, F10 and F14 are fixed. F12 is half fixed: the bundled model is now Apache-2.0, but the repo still has no LICENSE. F15 is open: it needs a decision from the owner.

Evidence labels used throughout:

- **Measured**: I ran it. Commands and raw numbers are in the [appendix](#appendix-a-measurements).
- **Read**: follows directly from the code at the cited line.
- **Inferred**: my judgement; not tested.

---

## 1. Verdict

**The retrieval design is good. The packaging, storage and evaluation around it are not yet trustworthy. Fix and simplify; do not rewrite.**

You built a local RAG app with token-aware chunking, hybrid search, reranking, prompt budgeting, abstention and an evaluation harness. The project's own reports show that work paying off: 52% → 87% after token-sized chunks, then 97% after hybrid retrieval and reranking.

Three problems undermine it:

1. **The app you ship is not the app you evaluated.** The packaged build embeds only the first 128 tokens of each 220-token chunk, and runs a smaller LLM than any committed or local report covers.
2. **The evaluation is too easy to notice.** Each query returns about 10% of the entire test corpus, so serious retrieval damage does not move the score.
3. **Storage loses data on ordinary failures.** A failed re-index erases the index, and two open tabs overwrite each other.

### Scorecard

| Component | State | One-line reason |
|---|---|---|
| Hybrid retrieval + reranking | **Strong** | Right design for the scale; reranking does most of the work |
| Prompt assembly and budgeting | **Strong** | Drops low-ranked chunks deliberately and tells the user |
| Output escaping | **Strong** | Clear trust boundary, tested |
| Chunking | **Good** | Token-accurate, but blind to headings and structure |
| Query rewriting | **Good** | Well guarded; triggered wrongly by the UI |
| Abstention and fallback | **Fair** | Right idea, depends on one exact phrase |
| PDF parsing | **Fair** | Fine for clean prose; silently loses scans and table structure |
| Embedding (source runs) | **Fair** | Works; the model is dated |
| Embedding (packaged app) | **Broken** | 42% of indexed tokens never embedded |
| Persistence | **Weak** | Three non-atomic files; destructive on failure |
| Evaluation | **Weak** | Good harness, inadequate corpus |
| Observability | **Weak** | Log lines only; no per-query record |
| Tests and CI | **Fair** | 40 useful tests that CI never runs |

---

## 2. Findings, ranked

| ID | Severity | Finding | Where | Evidence |
|---|---|---|---|---|
| F1 | **Critical** | Packaged app embeds only 128 of each chunk's ~220 tokens | `src/embeddings.py:151`, `config.py:138` | Measured |
| F2 | **Critical** | A failed re-index erases the stored index | `src/vector_store.py:198`, `src/rag_pipeline.py:178`, `src/rag_pipeline.py:190` | Measured |
| F3 | **High** | Two sessions overwrite each other's index | `src/ui.py:165` | Measured |
| F4 | **High** | The evaluation cannot detect F1 | `eval/golden_set.json`, `eval/run_eval.py:268` | Measured |
| F5 | **High** | The shipped LLM had never been evaluated | `config.py:90` vs all local reports | Read, now measured |
| F6 | **High** | Source runs listen on every network interface, with no login | `.streamlit/config.toml` | Measured |
| F7 | **Medium** | Upload filenames can escape `uploads/`; same-named files overwrite silently | `src/rag_pipeline.py:432` | Measured |
| F8 | **Medium** | The UI passes the current question as its own history | `src/ui.py:497` | Measured |
| F9 | **Medium** | Fallback depends on one exact phrase | `src/rag_pipeline.py:41` | Measured |
| F10 | **Medium** | Image-only PDF pages are skipped without warning; tables are flattened | `src/document_processor.py:178` | Measured |
| F11 | **Medium** | CI never runs the tests | `.github/workflows/build.yml` | Read |
| F12 | **Medium** | Licensing: the bundle carries a non-commercial model and an AGPL library; the repo has no LICENSE | `packaging/fetch_resources.py:25` | Read, model card |
| F13 | **Low** | README and UI claims do not match behaviour | Section 3.12 | Read |
| F15 | **Medium** | The default fallback invents facts about things only your documents could know | `config.py:187` | Measured |
| F14 | **Low** | The token estimator under-counts dense numbers | `src/llm_client.py:59` | Measured |

### F1. The packaged app silently drops 42% of your text

`DocumentProcessor` cuts 220-token chunks and checks them against `EMBED_MAX_SEQ = 256`. The bundled fastembed model ships a tokenizer capped at **128**, and fastembed applies that cap without raising. The 256 in `config.py` is a hand-written number that nothing compares with the real limit.

- 61 of 62 chunks are truncated; 5,693 of 13,565 tokens (42%) never reach the embedder.
- Replacing everything after the cut with nonsense words gives a cosine similarity of **1.0** with the original.
- Source runs are **not** affected: they use sentence-transformers, whose limit really is 256.

This is the same bug class the July work fixed for word-based chunks, reintroduced by the second embedding backend. BM25 and the reranker still see full text, which is why the app appears to work.

It is live in release `v0.1.0-rc6`. That release shows 0 downloads, so in practice it affects your own installed copy.

**Fix:** set the tokenizer's truncation to the intended limit in `FastEmbedBackend._get()`, and read the real limit back from the tokenizer instead of from config. I applied this in memory and it works. Add a test that changes a chunk's tail and requires a different vector. Existing indexes must be rebuilt, but `config.json` records only the model name, so an old index would load without complaint. Store an index version alongside it.

### F2. A failed re-index erases your index

`upsert_chunks()` deletes a file's old chunks **before** embedding the new ones. If embedding fails, `ingest_files()` catches the error and calls `save()` anyway. `reindex_all()` is worse: it clears everything first. And `save()` treats an empty index as an instruction to delete the files on disk.

Measured: with a forced embedding error, `reindex_all()` left the store directory empty. The uploaded files survive, so the index can be rebuilt once the cause is fixed.

**Fix:** embed first, then swap. For `reindex_all()`, build a new index and replace the old one only on success. Keep "empty means delete" only for explicit deletions.

### F3. Two tabs lose each other's documents

`_init_state()` builds a `RAGPipeline` per browser session, each with its own in-memory index, and the last `save()` wins. Measured: session 1 added `b.txt`, session 2 added `c.txt`; after a restart, `b.txt` was gone from the index.

It also means every page refresh reloads the embedder and, in the packaged app, opens the GGUF again. The settings toggle has the reverse problem: `src/ui.py:256` writes a module-level global, so one tab changes the mode for all.

**Fix:** one shared pipeline through `st.cache_resource`, a lock around index changes, and per-session settings passed as arguments to `query()`.

### F4. The evaluation cannot see real damage

The corpus is 62 chunks and `top_k` is 6, so every query returns about 10% of it. Results with F1 present and with it fixed:

| Method | k=1 broken / fixed | k=3 broken / fixed | k=6 broken / fixed |
|---|---|---|---|
| Vector only | 13 / 14 | 22 / 23 | 27 / 27 |
| BM25 only | 14 | 20 | 28 |
| RRF, no reranker | 14 / 17 | 25 / 27 | 28 / 28 |
| **Hybrid + reranker** | **24 / 24** | **26 / 27** | **30 / 30** |

Questions with every required fact in the retrieved text, out of 31 answerable. Differences of one or two questions are noise.

At the shipped setting, losing 42% of the embedded text changes nothing. This is how the July "parity" check passed: it compared two backends using a test unable to tell them apart.

Other weaknesses in the harness:

- `ARCHITECTURE.txt` is a 49 KB file with no line breaks, and there is **no PDF** in the set.
- Only two unanswerable questions, and two that involve the second document.
- Facts are matched as substrings. `"12"` and `"100"` can match unrelated text.
- `doc_hit` ends in `or True` (`eval/run_eval.py:277`), so it always passes when no document is expected.
- The judge is the same model that wrote the answer.
- The harness calls `retrieve()` and its own generator, never `RAGPipeline.query()`. The fallback, abstention check and UI history are untested by it.
- Reports are git-ignored, although `config.py:25` refers to "committed eval baselines".

### F5. The shipped model had no answer-quality baseline

Every local report names `qwen2.5:7b`. The bundle runs `qwen2.5-3b-instruct-q4_k_m`. I ran the golden set through the real `RAGPipeline.query()` with the bundled model and packaged backends:

| Category | All required facts in the answer | What went wrong |
|---|---|---|
| Easy factual | 6/6 | |
| Precise lookup | 15/15 | |
| Second document | 2/2 | |
| Multi-hop | 1/4 | Two incomplete lists; one correct in substance but without the literal "403" |
| Follow-up | 2/4 | FU-03 answered about the whole stack instead of Recharts; FU-01 half complete |
| **Answerable total** | **26/31** | Mean fact recall 88% |
| Unanswerable | 2/2 declined | Then the fallback invented facts, see F15 |

For comparison, the July report for the 7B model (`O-rewrite`) shows 28/31 and 94%. So the 3B model is close on lookups and weaker at combining facts. MH-01 also stated a wrong detail: that the *expired access token* is sent to the refresh endpoint.

Speed: median **24 s** per question on this CPU, range 17–37 s, with nothing shown until the answer is complete. Scoring is literal substring matching at temperature 0, on one run, so read these as a baseline and not a precise grade.

### F6. Your documents are reachable from the local network in source runs

The Streamlit config sets no address, so `streamlit run app.py` listens on `0.0.0.0` and `[::]`. Anyone on the same network can read, query, upload and delete, unless a firewall blocks it. The desktop launcher is safe: it binds `127.0.0.1` (`desktop.py:74`).

**Fix:** add `address = "127.0.0.1"` under `[server]`. Also remove `enableCORS = false`; Streamlit prints a warning and overrides it.

### F7. Unsafe upload filenames

`save_uploaded_file()` joins the client-supplied filename to the uploads path. A name such as `../escaped.txt` wrote outside the folder when I called the method. Streamlit restricts the extension to `.pdf` and `.txt`, and browsers normally strip paths, so this needs a hand-crafted request. F6 is what would make such a request possible from another machine. Separately, two different files both called `report.pdf` silently replace each other.

**Fix:** use `os.path.basename()`, and warn before replacing an existing file.

### F8. The current question is sent as its own history

`_process_pending()` slices history up to the pending answer, which includes the question just asked. Consequences:

- The question appears twice in every prompt.
- The "no history, so no rewrite" shortcut never applies. A first question containing "this", "that" or "one" triggers an extra LLM call, costing 0.9–2.2 s on the bundled model. Two of the four sample buttons do this.
- In five live rewrites using this history shape the wording was not damaged, so this costs time rather than accuracy.

**Fix:** slice to `idx - 1`.

### F9. Abstention hangs on one phrase

The app falls back to general knowledge only if the answer contains `couldn't find a clear answer`. A curly apostrophe or a paraphrase misses it. The evaluation accepts 14 variants, so it reports abstentions the app would not recognise. With reranking on and no score gate, retrieval practically always returns something, so this phrase is the **only** route to the fallback once documents are indexed.

**Fix:** have the model emit a fixed token such as `NO_ANSWER` on its own line, and normalise before matching.

### F15. The fallback turns correct refusals into invented answers

Both unanswerable questions were declined correctly. The fallback, on by default, then answered from "general knowledge" about FundForge, a project that exists only in the test corpus: it "has been known to use multiple cloud providers" and "is a financial software company". Both are fabricated. The warning label did appear, but a label does not make an invented fact useful.

**Suggestion:** default to document-only mode and keep the toggle, or offer general knowledge as a button after a refusal. This is a product choice, so it is not in Phase 1.

### F12. Licensing, if you publish another bundle

Not legal advice; the facts are:

- Qwen2.5-3B is under the Qwen Research License: "FOR NON-COMMERCIAL PURPOSES ONLY". Redistribution requires passing on a copy of the agreement and an attribution notice. The release page mentions neither.
- PyMuPDF is AGPL or commercial. Your source is public, which helps, but the repo has no LICENSE file.
- The source repo does not contain the model. Only the release does.

Personal use raises no practical issue. Before the next release, swap the model (Section 6) and add a LICENSE.

---

## 3. How it works, component by component

About 3,850 lines of application Python, of which roughly 470 are CSS inside `app.py`.

```mermaid
flowchart LR
  subgraph Ingest
    U[Upload PDF/TXT] --> S[save_uploaded_file]
    S --> P[DocumentProcessor<br/>PyMuPDF text, 220-token chunks]
    P --> E[Embedding backend<br/>MiniLM 384-d]
    E --> F[(faiss.index<br/>metadata.pkl<br/>config.json)]
  end
  subgraph Query
    Q[Question] --> R{Looks like<br/>a follow-up?}
    R -- yes --> W[LLM rewrite]
    R -- no --> H
    W --> H[HybridRetriever]
    F --> H
    H --> V[Vector top 20]
    H --> B[BM25 top 20]
    V --> X[RRF fusion]
    B --> X
    X --> C[Cross-encoder<br/>keep top 6]
    C --> A[Prompt budgeter]
    A --> L[Qwen]
    L --> Z{Abstained?}
    Z -- no --> O[Answer + sources]
    Z -- yes --> G[General knowledge answer,<br/>labelled]
  end
```

The two run modes differ more than the shared code suggests:

| | From source | Packaged app |
|---|---|---|
| LLM | Ollama, `qwen2.5:7b` | llama.cpp in process, 3B Q4, CPU |
| Embedder and reranker | sentence-transformers (PyTorch) | fastembed (ONNX) |
| Real embedding limit | 256 tokens | **128 tokens** (F1) |
| Network binding | All interfaces (F6) | Localhost |
| Covered by reports | Yes | Retrieval only, and not sensitively |

### 3.1 Ingestion and parsing: `src/document_processor.py`

**How it works.** `_extract_pdf()` takes PyMuPDF plain text per page; `_extract_txt()` tries several encodings; `_clean_text()` strips control characters and collapses whitespace.

**Still a good approach?** Yes for clean, single-column prose. PyMuPDF is fast and accurate.

**Weaknesses.**
- Image-only pages disappear with no warning. In a 4-page probe, the scanned page vanished and ingestion reported success. An error appears only if *every* page is empty.
- Tables become a list of values. An empty cell shifts everything after it, so `South, 95, (blank)` reads as `South 95 West`.
- Words hyphenated across lines stay split (`configu-` / `ration`), which breaks keyword matching.
- Column order depends on how the PDF was produced. My two-column probe came out interleaved.
- Repeated headers and footers are indexed as content.
- `latin-1` never fails to decode, so the `cp1252` attempt is unreachable, and any binary file renamed `.txt` is accepted.

**Change.** Report pages that yielded no text; rejoin hyphenated words; extract tables with `find_tables()`, which recovered my probe table correctly and is already installed.

**Alternatives.** Docling or a layout model suits complex documents but adds a large dependency; not justified yet. OCR is worthwhile only if you have scans. If AGPL becomes a problem, consider pypdfium2, at the cost of table support.

### 3.2 Chunking and metadata

**How it works.** `_chunk_pages()` slides a 220-token window with 32 overlap using the embedder's own tokenizer, snapping to word starts and slicing the original text by offset.

**Still a good approach?** Yes. This is better than most projects: size is measured in the right units and re-checked by `_enforce_budget()`.

**Weaknesses.**
- Boundaries ignore headings, paragraphs and lists, so a chunk may start mid-sentence in one section and end in another.
- A chunk does not know its section or document title.
- Metadata is only text, filename, index, page and ID. A chunk spanning two pages is credited to the first.

**Change.** Split on headings and paragraphs first, then apply the token window inside sections. Prefix the title and heading path to the **embedded** and keyword-indexed text while showing the user the original. This is the cheap form of contextual retrieval. Store section, page range and character offsets.

**Alternatives.** Semantic chunking adds an embedding pass and tuning for uncertain gain. Skip.

### 3.3 Embeddings: `src/embeddings.py`

**How it works.** Two interchangeable backends run all-MiniLM-L6-v2, both normalised.

**Still a good approach?** Local CPU embedding is right: 3 ms per query. Maintaining two backends is not, since it caused F1.

**Weaknesses.**
- F1.
- MiniLM is an old general-purpose model with a short window.
- `config.py:111` calls bge-small a "drop-in", but the fastembed path would still use the MiniLM tokenizer file and the 256 limit.
- The "Includes PyTorch CPU" comment in `requirements.txt` is wrong on Linux: your venv holds the full CUDA stack and is 5.6 GB, for models pinned to CPU.

**Change.** Keep fastembed only. Then trial `bge-small-en-v1.5`; see [Section 6](#6-technology-comparisons).

### 3.4 Vector storage: `src/vector_store.py`

**How it works.** FAISS `IndexFlatIP`: exact cosine search. Chunk dictionaries go in a pickle and the model name in JSON.

**Still a good approach?** Exact search is right at this size. An approximate index or a vector database server would add nothing. The file format is the weak part.

**Weaknesses.**
- F2 and F3.
- Three files written in sequence, so a crash can leave them out of step. `load()` detects a count mismatch, but not a same-count mismatch.
- No filtering, so you cannot ask about one document.
- Any change rebuilds the whole BM25 index.
- `pickle.load()` runs code from a tampered file. Low risk locally.
- The module docstring says `IndexFlatL2`; the code uses `IndexFlatIP`.

**Good parts to preserve.** Upsert keyed on filename, vector reuse on delete, and the loud model-mismatch warning.

**Change.** One SQLite file; see [Section 7](#7-target-architecture).

### 3.5 Retrieval and reranking: `src/hybrid_retriever.py`

**How it works.** Top 20 from vectors and from BM25, fused by rank (RRF, k=60), then the best 20 rescored by a cross-encoder.

**Still a good approach?** Yes. This is still the standard strong baseline. The reranker is the key piece: it lifts correct-at-rank-1 from 14 to 24 of 31 as shipped, and from 17 to 24 with F1 fixed.

**Weaknesses.**
- Latency is about 490 ms per query, nearly all of it reranking. Acceptable next to generation time.
- The BM25 tokenizer keeps only `a-z0-9`: no stemming, so "refund" misses "refunds", and accented letters split words. Minor for English.
- `SCORE_THRESHOLD` has no effect in the default mode, which is easy to miss.
- Scores are discarded at `src/rag_pipeline.py:299`, so nothing downstream can use or show them.
- MH-02 fails in every configuration. It needs facts from two sections; neighbour expansion is the first thing to try.

**Change.** Add neighbour expansion and an optional document filter. Keep the rest.

### 3.6 Orchestration: `src/rag_pipeline.py`

**How it works.** `RAGPipeline` is a plain class: rewrite, retrieve, assemble, generate, fall back.

**Still a good approach?** Yes. It is readable and has no framework. LangChain or LlamaIndex would replace about 500 clear lines with a large dependency and no new capability.

**Weaknesses.** Per-query state lives on the instance (`_last_sources` and similar), which becomes unsafe once the pipeline is shared (F3). `query()` returns two different types depending on `stream`, and nothing uses the streaming path.

**Change.** Return everything in `RAGResult`; drop the `_last_*` fields.

### 3.7 LLM, prompts and budgeting: `src/llm_client.py`

**How it works.** Two clients share prompt logic. `assemble()` packs chunks by rank until an estimated budget is spent.

**Still a good approach?** Yes. Truncating deliberately, and showing the user what was dropped, is uncommon and valuable.

**Weaknesses.**
- The estimator assumes 3.5 characters per token. It is safe on prose (1.28× over) but reads **0.29×** on dense numbers, despite the "never let this under-count" comment. With six 220-token chunks overflow is unlikely; at `top_k` 10 with numeric tables it is possible.
- The packing loop skips a chunk that does not fit and keeps trying smaller ones, so the dropped chunks are not always "the lowest-ranked", as the UI says.
- Typical prompts in the July reports were 1,300–1,600 tokens, well under half of the 4,096-token window.
- `is_model_pulled()` compares only the name before the colon, so having `qwen2.5:3b` makes `qwen2.5:7b` look installed.
- llama.cpp runs CPU-only: no GPU layers are configured.
- The model is asked to name its sources, but citations are never checked.

**Change.** Count exactly in the packaged app with llama.cpp's own tokenizer. Spend spare context on neighbouring text. Ask for `[n]` citations and confirm each number exists.

### 3.8 Conversation memory

**How it works.** The last six messages, 300 characters each, go into the prompt. Rewriting uses the last four.

**Still a good approach?** Yes for a local tool. Your own reports show rewriting neither helped nor hurt (31/33 both ways), and the test file explains why: the corpus is too small to show it.

**Weaknesses.** F8. History disappears on refresh. General-knowledge answers also enter history, so later "grounded" answers can repeat them unlabelled (**inferred**).

**Change.** Fix F8; exclude fallback answers from grounded prompts; save chats once SQLite exists.

### 3.9 API and backend

There is no API: Streamlit calls the pipeline in process. For a single-user desktop app that is the right choice. Add an HTTP layer only if a second client appears.

### 3.10 Frontend: `app.py`, `src/ui.py`

**How it works.** A CRT-themed Streamlit app. A pending message renders first and the answer replaces it.

**Still a good approach?** Yes. The pending, error and retry states and the provenance labels are well done.

**Weaknesses.**
- Answers do not stream. On CPU the user watches a placeholder for the whole generation.
- Markdown is escaped, so `**bold**` and lists show as raw characters.
- Two sample buttons ask to summarise the document, but the model sees only six chunks. The result looks complete and is not.
- Status is checked with three HTTP calls on every rerun.
- In the packaged app the sidebar says "OLLAMA ONLINE" and shows `qwen2.5:7b`, and the model picker has no effect.
- Every launch requests Google Fonts (`app.py:31`), which contradicts "fully offline" and reveals usage to a third party.

**Change.** Wire up the streaming code you already have; bundle the two fonts; show the real backend and model; give summarising its own path.

### 3.11 Errors, logging and observability

**How it works.** Standard logging with thoughtful warnings, plus inline errors and retry in the UI.

**Weaknesses.** No record links a question to its rewrite, candidates, scores, prompt size, timings and answer, so a bad answer cannot be diagnosed afterwards. Questions are written to the log, including `server.log` under the Linux installer; that deserves a mention for a privacy-focused tool. `reindex_all()` errors are discarded by the UI (`src/ui.py:297`).

**Change.** One local trace row per query, with an off switch.

### 3.12 Packaging, CI and documentation

**Good.** The frozen self-test runs a real query before packaging and is worth keeping. It uses one very short document, so it cannot catch F1.

**Weaknesses.**
- CI runs only on tags or by hand, and never runs pytest.
- Dependencies have no upper bounds or lock file. Source runs use Python 3.14 and the bundle uses 3.12, with different library versions.
- `appimagetool` is downloaded from a moving tag, unverified, then executed.
- The Linux installer starts a server that keeps running after the window closes. With the model loaded, my evaluation process used about 3.7 GB of RAM.
- `main`, the public default branch, is 10 commits behind and lacks the desktop app.

| Claim | Reality |
|---|---|
| "Streams responses live" | `stream=False` at `src/ui.py:503` |
| "Saves chat history" | Lost on refresh |
| Download `QwenRAG-windows-x64.zip` | Not in the release, which is Linux only, in three parts |
| "Everything stays on your machine" | Document content does; Google Fonts is still contacted |
| `src/__init__.py` refers to `test_pipeline.py` | Deleted in July |

### 3.13 Performance, scale, security and cost

- **Scale (inferred).** Vectors take about 1.5 KB per chunk, so 100,000 chunks need roughly 150 MB and exact search stays fast. The Python BM25 rebuild will hurt first.
- **Bottleneck.** Generation, then reranking. Embedding and search are negligible.
- **Prompt injection.** A document can try to steer answers, but the model has no tools, so the impact is limited to a misleading answer.
- **Cost.** No running cost. The real costs are disk (5.6 GB venv, 2.7 GB build) and memory.

---

## 4. Modern RAG practices: what applies here

| Technique | Status | Verdict for this project |
|---|---|---|
| Hybrid search | Done | **Keep** |
| Reranking | Done | **Keep.** Largest measured gain |
| Query rewriting | Done | **Keep**, fix F8 |
| Evaluation and metrics | Partial | **Do first.** Every other choice depends on it |
| Structure-aware chunking | Missing | **Adopt** |
| Contextual retrieval | Missing | **Adopt the cheap form**: heading prefixes. The LLM-written form needs one call per chunk; at your 1–2 s per short call, 1,000 chunks means a long wait. Anthropic reported 35–49% fewer failed retrievals on its own data, so revisit if headings are not enough |
| Parent-child retrieval | Missing | **Adopt the simple form**: search small chunks, send neighbours too. Needs no new index and uses idle context |
| Metadata filtering | Missing | **Adopt for documents.** "This document" is ambiguous with several files loaded |
| Adaptive retrieval | Missing | **One step only.** On abstention, retry with more chunks before falling back |
| Multi-query, HyDE | Missing | **Skip.** An LLM call per query on CPU, and the reranker already covers wording gaps |
| Semantic caching | Missing | **Skip.** One user rarely repeats questions, and a near-match can return a wrong answer |
| Agentic retrieval | Missing | **Skip.** A 3–4B model on CPU is slow and unreliable at multi-step tool use |
| GraphRAG | Missing | **Skip.** Heavy LLM indexing for a problem you have not shown |

---

## 5. What to change

Complexity: **S** = a few lines in one place, **M** = one module, **L** = several modules or a data migration.

### Keep

| Item | Why |
|---|---|
| Hybrid search, RRF, cross-encoder | Best measured part of the system |
| Token-measured chunks with verification | Correct method; only the limit was wrong |
| Prompt budgeter with visible drops | Prevents silent truncation |
| Labelled grounded and general answers | Honest to the user |
| HTML escaping and its tests | Solid boundary |
| Plain-Python pipeline | Easier to maintain than a framework |
| Frozen self-test | Extend it; do not replace it |

### Improve

| Item | Benefit | Trade-off | Size |
|---|---|---|---|
| Correct embedding limit (F1) | Restores 42% of lost text | Indexes must be rebuilt | S |
| Embed, then swap (F2) | No data loss on failure | Briefly holds two copies in memory | S |
| Shared pipeline and lock (F3) | No lost uploads, faster refresh | Settings must move out of globals | M |
| Localhost binding, safe filenames (F6, F7) | Closes network exposure | LAN access becomes opt-in | S |
| History slice (F8) | Saves 1–2 s on affected questions | None | S |
| Abstention token (F9) | Reliable fallback | Needs testing per model | S |
| Heading-aware chunks with prefixes | More self-contained chunks | Heading detection in PDFs is heuristic | M |
| Neighbour expansion | Better multi-section answers | Longer prompts, slower on CPU | S |
| PDF warnings, hyphens, tables | No silent loss | Table detection is slower | M |

### Replace

| From | To | Benefit | Trade-off | Size |
|---|---|---|---|---|
| Two embedding backends | fastembed only | Ship what you test; drops PyTorch | Fewer models available | M |
| FAISS + pickle + JSON + rank_bm25 | One SQLite file with FTS5, vectors in numpy | Atomic writes, filters, incremental keyword index, two fewer dependencies | Migration; ranking shifts slightly, so re-evaluate | L |
| MiniLM-L6-v2 | bge-small-en-v1.5 | 512-token limit, same 384 dimensions, MIT | Untested here; needs the better evaluation | S |
| Qwen2.5-3B | Qwen3.5-4B, if it wins | Apache-2.0, newer | 2.74 GB file, slower; runtime support unverified | M |

### Introduce

| Item | Benefit | Trade-off | Size |
|---|---|---|---|
| Realistic evaluation set | Makes every later decision measurable | You must write and check questions | M |
| Tests in CI on every push | Catches regressions | Model downloads need caching | S |
| Per-query trace | Explains bad answers | Stores questions locally | M |
| Document filter | Precise questions across many files | One more control | S |
| Summarise path | Honest summaries | Slow on CPU for long files | M |
| Streaming answers | Much better perceived speed | Abstention must be detected before display | M |

### Remove

Checked for callers across `app.py`, `desktop.py`, `src/`, `tests/` and `eval/`. Largest first:

- `delete:` `../qwenrag-buildvenv` (757 MB), `build/`, `dist/` (2.7 GB) once you no longer need them. Regenerable.
- `delete:` sentence-transformers support, after moving to fastembed: `STEmbeddingBackend` (`src/embeddings.py:106`), the reranker branch (`src/hybrid_retriever.py:73`), the tokenizer fallback (`src/document_processor.py:106`).
- `delete:` `get_last_sources()`, `last_was_no_retrieval()`, `last_was_general_fallback()` (`src/rag_pipeline.py:402`, `src/rag_pipeline.py:414`, `src/rag_pipeline.py:421`). No callers.
- `delete:` `PromptBuild.truncated` (`src/llm_client.py:91`) and the ignored `stream` argument on both `generate()` methods.
- `yagni:` `generate_stream()` and the `stream=True` branches have no users today. Wire them up in Phase 3, or delete them.
- `shrink:` three separate `sys.path` edits (`app.py:10`, `conftest.py`, `src/__init__.py`). One is enough.
- `delete:` the empty `{uploads,vectorstore,src}` directory, left by a shell brace that did not expand.
- `shrink:` move `pytest` out of the runtime requirements.

`net: about -100 lines, -3 deps possible` (sentence-transformers, faiss-cpu, rank_bm25). The line count is an estimate and excludes new SQLite code.

---

## 6. Technology comparisons

None of these alternatives has been benchmarked on your documents. Run the improved evaluation before switching.

**Embedders** (sizes, licences and limits from the installed fastembed 0.8.0 registry)

| Model | Dims | Input limit | Size | Licence | Note |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 (current) | 384 | 256 listed, **128 actual** | 90 MB | Apache-2.0 | Registry value is wrong in practice |
| **bge-small-en-v1.5** | 384 | 512 | 67 MB | MIT | First to try. Its card suggests a short prefix on queries |
| snowflake-arctic-embed-s | 384 | 512 | 130 MB | Apache-2.0 | Second candidate; prefix required |
| nomic-embed-text-v1.5-Q | 768 | 8,192 | 130 MB | Apache-2.0 | Only if you want long chunks |

Verify the actual limit of whichever you choose, using the F1 test.

**Rerankers**

| Model | Size | Licence | Note |
|---|---|---|---|
| ms-marco-MiniLM-L-6-v2 (current) | 80 MB | Apache-2.0 | Keep |
| jina-reranker-v1-turbo-en | 150 MB | Apache-2.0 | Reasonable trial |
| bge-reranker-base | 1.04 GB | MIT | Likely too slow on CPU |
| jina-reranker-v2-base-multilingual | 1.11 GB | CC-BY-NC | Non-commercial; avoid |

**LLMs for this machine** (4 GB GPU, 7.2 GB RAM)

| Model | Q4 size | Licence | Note |
|---|---|---|---|
| Qwen2.5-3B (bundled) | 2.0 GB | Research, non-commercial | Fine privately |
| Qwen2.5-7B (source default) | About 4.7 GB | Apache-2.0 | Does not fit in 4 GB of VRAM, so part runs on CPU |
| **Qwen3.5-4B** | 2.74 GB | Apache-2.0 | Lead candidate. Turn thinking mode off; confirm llama-cpp-python supports it |

The 7B size and licence are from general knowledge; confirm before relying on them.

**Storage**

| Option | Fit |
|---|---|
| **SQLite + FTS5 + numpy** | Best: in the standard library, transactional, filterable. FTS5 is available in your Python build |
| Keep FAISS, write atomically | Good stopgap; still three files and no filters |
| LanceDB or embedded Qdrant | Sensible beyond several hundred thousand chunks |
| Qdrant, Milvus or pgvector as a server | Wrong for a double-click desktop app |

---

## 7. Target architecture

```mermaid
flowchart TB
  UI[Streamlit UI<br/>streams answers, localhost only] --> PL[One shared RAGPipeline<br/>lock around writes]
  PL --> IN[Parse → sections → chunks<br/>heading prefix, page warnings]
  PL --> RT[Hybrid search → rerank<br/>document filter, neighbours]
  PL --> GEN[Budget → LLM → checked citations]
  IN --> EM[fastembed, one backend<br/>limit read from tokenizer]
  RT --> EM
  IN --> DB[(rag.sqlite)]
  RT --> DB
  GEN --> LLM[llama.cpp or Ollama]
  PL --> TR[(traces table)]
  EV[Evaluation: calls query] --> PL
  CI[CI: tests + evaluation on the frozen app] --> EV
```

The structure stays the same. Storage collapses to one file, embedding to one backend, and the evaluation goes through the real entry point.

```sql
meta      (key, value)                 -- index version, model, token limit
documents (id, name, sha256, added_at)
chunks    (id, document_id, position, section, page_from, page_to, text, vector BLOB)
chunks_fts                             -- FTS5 over heading path + text
traces    (id, at, question, rewritten, candidates, prompt_tokens, timings, answer, outcome)
```

Re-indexing a document becomes one transaction, which removes F2 and most of F3. The hash also detects unchanged files and same-name collisions.

---

## 8. Roadmap

### Phase 1: critical fixes

| Step | Fixes | Size | Type |
|---|---|---|---|
| Correct the embedding limit, add a tail test and an index version | F1 | S | Quick win |
| Embed before deleting; build before swapping | F2 | S | Quick win |
| Bind to localhost; clean filenames | F6, F7 | S | Quick win |
| Correct the history slice | F8 | S | Quick win |
| Run pytest in CI on every push | F11 | S | Quick win |
| Correct the README and UI labels; bundle fonts | F13 | S | Quick win |
| Share one pipeline, with a lock and per-session settings | F3 | M | Structural |

**Done when:** the tail test passes on the packaged backend; a forced embedding failure leaves the index intact; two tabs can both add files. Then rebuild your installed copy and reindex.

### Phase 2: core RAG

| Step | Size | Type |
|---|---|---|
| **Better evaluation first:** real PDFs, at least 1,000 chunks, about 100 questions with 20 unanswerable, hit rate at 1/3/6 and MRR, run through `query()` | M | Structural |
| Move to fastembed only | M | Structural |
| Heading-aware chunks with prefixes | M | Structural |
| Trial bge-small | S | Quick win |
| SQLite store | L | **Substantial** |

**Done when:** deliberately reintroducing F1 makes the evaluation fail.

### Phase 3: advanced retrieval and generation

| Step | Size | Type |
|---|---|---|
| Neighbour expansion | S | Quick win |
| Document filter | S | Quick win |
| Abstention token, plus one wider retry | S | Quick win |
| Streaming answers | M | Structural |
| Trial Qwen3.5-4B, then replace the bundled model | M | Structural |
| Tables, page warnings, checked citations | M | Structural |
| Summarise path | M | Structural |

### Phase 4: evaluation, observability, performance, scale

| Step | Size | Type |
|---|---|---|
| Lock dependencies; use one Python version | S | Quick win |
| Pin and verify `appimagetool`; add a LICENSE | S | Quick win |
| Query traces with timings | M | Structural |
| Run the evaluation against the frozen app in CI | M | Structural |
| GPU layers for llama.cpp | M | Structural |
| Approximate search | — | Only past several hundred thousand chunks |

**If you do only three things:** fix F1 and reindex, fix F2, and build the better evaluation.

---

## 9. Test gaps

40 tests pass and 1 is skipped because it needs Ollama. What they do not cover:

| Gap | Consequence |
|---|---|
| fastembed and llama.cpp backends: every test uses the source defaults | F1 went unnoticed |
| Any PDF | Parsing is unverified |
| Failure during ingestion | F2 went unnoticed |
| More than one session | F3 went unnoticed |
| `_process_pending()` | F8 went unnoticed |
| `assemble()` directly: overflow, dropped chunks, numeric text | Relies on evaluation runs |
| Upload filenames | F7 went unnoticed |

`test_bad_rewrite_falls_back_to_original` defines a failing function and never uses it, so it does not test what its name says. The next test does cover error handling.

### What I could not verify

- Windows builds, and the AppImage. Neither was run.
- The installed desktop window itself; I tested its backends directly.
- Ollama with `qwen2.5:7b`: the service was not running, so those numbers come from your July reports.
- Accuracy on your own documents.
- Any proposed replacement model.

---

## Appendix A: measurements

Machine: 12 threads, 7.2 GB RAM, RTX 3050 Laptop 4 GB (unused in these runs). All runs used existing models offline, with saving disabled or a scratch folder.

| Check | Result |
|---|---|
| Bundled embedder truncation | `max_length: 128` |
| Chunks over 128 tokens | 61 of 62; 5,693 of 13,565 tokens lost |
| Similarity after replacing the tail with junk | 1.0 |
| Query embedding / full hybrid search | 3 ms / 493 ms mean over 33 queries |
| Forced failure during `reindex_all()` | Store went from 3 files to 0 |
| Two sessions, one file each | One file lost after restart |
| Default bind | `0.0.0.0:8599` and `[::]:8599` |
| First-turn rewrite, bundled model | 0.9–2.2 s |
| Tests | 40 passed, 1 skipped |

Token estimate against the real Qwen tokenizer (below 1.0 is unsafe):

| Text | Estimate / actual |
|---|---|
| English prose | 1.29 |
| Architecture document | 1.28 |
| Base64 | 0.37 |
| Dense numbers | 0.29 |

Project history, from local git-ignored reports (all `qwen2.5:7b`):

| Report | Change | Passed |
|---|---|---|
| A | 512-word chunks | 16/31 |
| C | 220-token chunks | 27/31 |
| L | Hybrid and reranking | 30/31 |
| N / O | Four follow-ups; rewriting off / on | 31/33 / 31/33 |

### Reproduce F1

From `qwen-rag/`, using the build environment:

```bash
EMBED_BACKEND=fastembed HF_HUB_OFFLINE=1 ../qwenrag-buildvenv/bin/python -c "
from src.embeddings import create_embedding_backend as c
b = c('all-MiniLM-L6-v2'); head = 'alpha ' * 126
print(b._get().model.tokenizer.truncation)
a, z = b.encode([head + 'refund policy ' * 40, head + 'zebra banana ' * 40])
print('cosine', float(a @ z))   # 1.0 means the tails were ignored"
```

### Run the tests

```bash
AWS_ACCESS_KEY_ID=fake AWS_SECRET_ACCESS_KEY=fake AWS_EC2_METADATA_DISABLED=true \
  venv/bin/python -m pytest tests/ -q
```

## Appendix B: external sources

- [Qwen2.5-3B-Instruct licence](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/raw/main/LICENSE)
- [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B) and [GGUF files](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/main)
- [bge-small-en-v1.5 model card](https://huggingface.co/BAAI/bge-small-en-v1.5)
- [PyMuPDF licensing](https://pymupdf.readthedocs.io/en/latest/about.html)
- [Contextual retrieval, Anthropic](https://www.anthropic.com/engineering/contextual-retrieval)
- [QwenRAG releases](https://github.com/RindTel/rag_terminal_1.0.0/releases)

---

## Phase 2 results

The new benchmark has 10 documents (8 real PDFs, about 450 pages), 1,753 chunks and 119 questions: 93 standalone, 6 follow-ups and 20 unanswerable. The old one had 62 chunks and scored 30/31 with or without F1.

**Noise.** Shifting chunk boundaries by 8 tokens moves MRR by about 0.03 and hit rates by about 3 points. Smaller differences mean nothing.

| Change | Result (93 questions, MiniLM reranker, top 6) | Decision |
|---|---|---|
| SQLite + FTS5 + numpy instead of FAISS + pickle + rank_bm25 | Vector results identical (MRR 0.461). Full pipeline 76% → 77%, MRR 0.594 → 0.610: within noise | **Adopted** for atomic writes, real deletion and two fewer dependencies |
| fastembed only | Same model; PyTorch no longer needed | **Adopted** |
| Embedding batch size 256 → 8 | Peak memory 2.6 GB → 0.3 GB and 36% faster on 254 full-size texts | **Adopted** |
| bge-small-en-v1.5 | Better alone (MRR 0.431 → 0.477), but **no difference after reranking** (0.618 both). Indexing 2.4 times slower | **Rejected** |
| Chunks that end at section headings | 77.7% against 77.0%, averaged over three chunk sizes | **Rejected**: about 80 lines for noise |
| Heading text added to chunks, or shown to the reranker | No gain (73% against 75%) | **Rejected** |
| Larger rerankers (ms-marco L-12, jina turbo), 40 candidates, blending ranks | All within noise | **Rejected** |

**F1 is now caught.** The usual scores still cannot see it: with the bug put back, the full pipeline scores 77%, the same as without. So the benchmark also searches for text from late in each chunk. That scores 77% normally and 21% with F1, and `run_eval.py --gate` fails below 65%. CI runs it on every push.

**What limits retrieval now.** The right chunk is among the 20 candidates for about 80 of 93 questions, and in the top 6 for 72. Most misses are questions worded unlike the document ("shadow IT" asked as "undocumented systems").

## Phase 3 results

Measured on 85 questions with known answers (65 answerable, 20 not) over the Phase 2 corpus, fallback off, temperature 0, on an RTX 3050 laptop GPU. "Refused" means the model honestly said the documents do not answer the question. Differences of a few answers mean nothing.

### Language model

| Model | Correct | Refused | Confidently wrong | Invented (of 20) | Reading / writing on CPU, tokens/s | File |
|---|---|---|---|---|---|---|
| Qwen2.5-3B (was bundled) | 45 | 8 | 12 | 1 | 73 / 14 | 2.1 GB, research licence |
| **Qwen3.5-2B (now bundled)** | 48 | 9 | 8 | 1 | 110 / 18 | 1.3 GB, Apache-2.0 |
| Qwen3.5-4B (optional) | 49 | 14 | **2** | 1 | 18 / 4 | 2.7 GB, Apache-2.0 |

The 4B is the most trustworthy but takes minutes per answer without a graphics card, so it is not bundled. Anyone with a 4 GB card can drop it into the app's `models` folder.

"Invented" was checked by hand. The automatic count is higher, because it also counts correct replies such as "NIST does not recommend a specific brand".

### Changes

| Change | Result | Decision |
|---|---|---|
| Table rows kept together | All 5 table questions retrieved and answered by the 3B, 4 of 5 without it. Too few to prove much, but the text is visibly right where it was scrambled | **Adopted** |
| Warning about scanned pages | Tested with an image-only page | **Adopted** |
| Refusals recognised by meaning, not one phrase | The 4B words most refusals its own way. The old check missed them | **Adopted** (F9) |
| Streaming, search in one document, whole-document summaries | Summary of a 61-chunk document: 5 parts, 96 s on the CPU | **Adopted** |
| Exact token counts from the model | Replaces an estimate that was up to 3.4 times too low on numbers | **Adopted** (F14). Ollama has no such call, so it keeps a corrected estimate |
| Neighbouring chunks added to the prompt | 69 to 72 of 93 questions covered, against 72 without | **Rejected** |
| A second look at the next 6 chunks after a refusal | 69 tries over three models: 2 more correct answers, and at least 3 bad ones | **Rejected** |
| Prompt: "reply with exactly this sentence and nothing else" | The 2B refused 17 answerable questions instead of 9, and got 41 right instead of 48 | **Rejected** |
| Numbered citations | Accuracy unchanged (2B 46 against 48, 4B 49 against 49). All 46 correct 4B answers to standalone questions had one, but only 23 of 43 from the 2B. They pointed at the right excerpt in 64 of the 66 that could be checked | **Adopted**. Numbers without a source are removed |

Driving the real app also exposed a bug that no test covered: with one document picked, the model could answer from earlier turns about another document while the app credited the picked one. Such turns are now left out.

The scoring had a flaw too: any answer naming "SP 800-63B" passed a question whose answer was "8". Facts must now match whole words and numbers.

## Phase 4 results

| Step | Result |
|---|---|
| GPU layers | Answers take 3 to 5 s instead of 24 to 48 s on this laptop, through llama.cpp's Vulkan build (any vendor, about 45 MB per copy of the library). Without a driver, or with the card's memory full, the app falls back to the CPU; both were tested. **Linux only**: the Windows bundle keeps the CPU build until someone can test it |
| Benchmark on the frozen app | `QWENRAG_BENCHMARK=<checkout> ./QwenRAG` scores the same as the source, question for question. CI runs it on Linux before packaging. This is the check that would have caught F1 |
| Query log | `QUERY_LOG=true` writes the question, chunks, timings and outcome to `queries.jsonl`. Off by default, for privacy. No answers or document text |
| Locked dependencies | `constraints.txt`, resolved for Linux and Windows on Python 3.12 |
| Pinned downloads | The model, `appimagetool` 1.9.1 and the AppImage runtime are fixed versions with SHA-256 checks. A tampered file was refused |
| Windows self-test in CI | PowerShell does not wait for a windowed program, so a failure would have gone unnoticed. The step now waits. Read, not run |
| Approximate search | Not needed below several hundred thousand chunks |

**Not verified:** anything on Windows, the changed CI workflows on GitHub, Ollama, and graphics cards other than the RTX 3050.
