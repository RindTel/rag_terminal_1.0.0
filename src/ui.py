"""
src/ui.py
─────────
CRT terminal-themed Streamlit UI for QwenRAG.
Green phosphor on black. Scanlines. The whole deal.
"""

import os
import re
import html
import streamlit as st

import config
from .rag_pipeline import RAGPipeline

# HTML escaping
#
# Everything below is rendered with unsafe_allow_html=True, so any
# document-derived or user-typed string interpolated into it is a script
# injection vector: a PDF whose text (or filename) contains
# <img src=x onerror=...> would execute JS when its chunk is shown in the
# sources panel. _esc() is the boundary between untrusted text and that HTML.
# The render-building is pulled into pure functions so it can be unit-tested
# without a Streamlit runtime (see tests/test_ui_escaping.py).

def _esc(s) -> str:
    """Escape untrusted text bound for an unsafe_allow_html sink (& < > \" ')."""
    return html.escape(str(s), quote=True)


def _user_bubble_html(content: str) -> str:
    return (
        '<div class="msg-user">'
        '<div class="msg-role-label">// INPUT</div>'
        f'<div class="bubble-user">{_esc(content)}</div>'
        '</div>'
    )


def _prose_html(text: str) -> str:
    """
    Escape a prose segment for an unsafe_allow_html sink, then turn newlines into
    <br> — so line breaks are real formatting while the content itself can never
    inject markup. The boundary between trusted formatting and untrusted text.
    """
    return _esc(text).replace("\n", "<br>")


def _querying_indicator_html(label: str = "SEARCHING DOCUMENTS") -> str:
    """
    Reusable in-flight loading indicator. Shaped like an assistant bubble (same
    '// OUTPUT' label + bubble box) so it sits exactly where the answer will land —
    when the answer replaces it there's no position/layout jump, just a fade-in.
    Animation is pure CSS, so it keeps moving while the server blocks on generation.
    """
    return (
        '<div class="msg-assistant">'
        '<div class="msg-role-label">// OUTPUT</div>'
        '<div class="bubble-assistant">'
        f'<span class="querying-label">&#9656; {_esc(label)}'
        '<span class="querying-dots"><span>.</span><span>.</span><span>.</span></span>'
        '</span>'
        '<div class="querying-skeleton"></div>'
        '<div class="querying-skeleton short"></div>'
        '</div></div>'
    )


def _streaming_html(text: str) -> str:
    """The answer so far. Code blocks get their own box once it is complete."""
    return (
        '<div class="msg-assistant"><div class="msg-role-label">// OUTPUT</div>'
        f'<div class="bubble-assistant">{_prose_html(text)}<span class="cursor">_</span></div></div>'
    )


def _error_bubble_html(message: str) -> str:
    """Inline error in the answer slot (paired with a RETRY button)."""
    return (
        '<div class="msg-assistant">'
        '<div class="msg-role-label">// OUTPUT</div>'
        f'<div class="bubble-assistant bubble-error">&#10006; ERROR: {_esc(message)}</div>'
        '</div>'
    )


# Answer rendering: prose in a bubble, fenced code in its own st.code box.

_CODE_FENCE = re.compile(r"```([\w+.#-]*)[ \t]*\n(.*?)```", re.S)


def _split_code_segments(text: str):
    """
    Split an answer into ordered segments:
      ("text", str)          — prose
      ("code", lang, code)   — a fenced ``` code block
    Only fenced blocks become code; inline `code` stays in the prose.
    """
    segments = []
    pos = 0
    for m in _CODE_FENCE.finditer(text):
        if m.start() > pos:
            segments.append(("text", text[pos:m.start()]))
        segments.append(("code", m.group(1).strip(), m.group(2)))
        pos = m.end()
    if pos < len(text):
        segments.append(("text", text[pos:]))
    return segments or [("text", text)]


def _render_answer(content: str, fadein: bool):
    """
    Render an assistant answer: prose segments in the CRT bubble, and each fenced
    code block in its own st.code box (syntax-highlighted + one-click copy button).
    The '// OUTPUT' label is emitted once, before the first segment.
    """
    fade = " msg-fadein" if fadein else ""
    label_shown = False
    for seg in _split_code_segments(content):
        if seg[0] == "text":
            body = seg[1].strip()
            if not body:
                continue
            role = "" if label_shown else '<div class="msg-role-label">// OUTPUT</div>'
            safe = _prose_html(body)
            st.markdown(
                f'<div class="msg-assistant{fade}">{role}'
                f'<div class="bubble-assistant">{safe}</div></div>',
                unsafe_allow_html=True,
            )
            label_shown = True
        else:  # ("code", lang, code)
            if not label_shown:
                st.markdown('<div class="msg-role-label">// OUTPUT</div>', unsafe_allow_html=True)
                label_shown = True
            lang, code = seg[1], seg[2]
            st.code(code.rstrip("\n"), language=(lang or None))

    if not label_shown:  # answer was empty / whitespace only
        st.markdown(
            f'<div class="msg-assistant{fade}"><div class="msg-role-label">// OUTPUT</div>'
            f'<div class="bubble-assistant"></div></div>',
            unsafe_allow_html=True,
        )


def _source_block_html(i: int, src: dict, cited: bool = False) -> str:
    page = f" | PG.{int(src['page_number'])}" if src.get("page_number") else ""
    text = src["text"]
    preview = text[:400] + ("..." if len(text) > 400 else "")
    return (
        '<div class="source-crt">'
        f'<div class="source-crt-header">REF {int(i)}: {_esc(src["source_file"])}{page}{" | CITED" if cited else ""}</div>'
        f'{_esc(preview)}'
        '</div>'
    )


def _file_row_html(finfo: dict) -> str:
    dot = "■" if finfo["is_indexed"] else "□"
    return (
        '<div class="file-crt">'
        f'<span class="file-crt-name">{_esc(finfo["name"])}</span>'
        f'<span class="file-crt-size">{dot} {_fmt_bytes(finfo["size_bytes"])}</span>'
        '</div>'
    )

# Session state

@st.cache_resource(show_spinner="PREPARING DOCUMENTS...")
def _shared_pipeline() -> RAGPipeline:
    """
    One pipeline for the whole server. A pipeline per tab meant a model reload on
    every refresh, and tabs overwriting each other's index on save.
    """
    # No args: every default comes from config.py (and its env overrides).
    pipeline = RAGPipeline()
    pipeline.load()
    return pipeline

def _init_state():
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "top_k" not in st.session_state:
        st.session_state["top_k"] = config.TOP_K
    if "source_file" not in st.session_state:
        st.session_state["source_file"] = None      # None: search every document
    if "general_fallback" not in st.session_state:
        st.session_state["general_fallback"] = config.GENERAL_FALLBACK

def _fmt_bytes(n: int) -> str:
    if n < 1024:       return f"{n}B"
    if n < 1024 ** 2:  return f"{n/1024:.0f}KB"
    return f"{n/1024**2:.1f}MB"

# Sidebar

def _render_sidebar():
    pipeline = _shared_pipeline()

    with st.sidebar:
        st.markdown("""
        <div style="padding:16px 0 18px 0; border-bottom:1px solid #1a4d1a; margin-bottom:14px;">
          <div style="font-family:'VT323',monospace; font-size:1.8rem; color:#33ff33;
                      text-shadow:0 0 10px #00ff00; letter-spacing:0.08em;">
            RAG v1.0
          </div>
          <div style="font-family:'Share Tech Mono',monospace; font-size:0.68rem;
                      color:#1a7a1a; letter-spacing:0.18em; margin-top:2px;">
            LOCAL DOCUMENT RETRIEVAL SYSTEM
          </div>
        </div>
        """, unsafe_allow_html=True)

    
        st.markdown('<div class="crt-label">SYSTEM STATUS</div>', unsafe_allow_html=True)
        status = pipeline.get_llm_status()

        if status["backend"] == "llamacpp":
            # Packaged app: one bundled model file, no daemon and nothing to choose.
            if status["model_ready"]:
                st.markdown('<span class="crt-pill crt-pill-ok">[OK] BUILT-IN MODEL</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="crt-pill crt-pill-err">[ERR] MODEL FILE MISSING</span>', unsafe_allow_html=True)
            st.caption(f">> {status['model']}")
        elif status["running"]:
            st.markdown('<span class="crt-pill crt-pill-ok">[OK] OLLAMA ONLINE</span>', unsafe_allow_html=True)
            if status["model_ready"]:
                st.markdown(f'<span class="crt-pill crt-pill-ok">[OK] MODEL LOADED</span>', unsafe_allow_html=True)
            else:
                st.markdown(f'<span class="crt-pill crt-pill-warn">[!!] MODEL NOT FOUND</span>', unsafe_allow_html=True)
                st.caption(f">> ollama pull {status['model']}")
        else:
            st.markdown('<span class="crt-pill crt-pill-err">[ERR] OLLAMA OFFLINE</span>', unsafe_allow_html=True)
            st.caption(">> ollama serve")

        if pipeline.needs_reindex:
            st.markdown(
                '<span class="crt-pill crt-pill-warn">[!!] INDEX OUTDATED</span>',
                unsafe_allow_html=True,
            )
            st.caption(">> built by an older version or with other settings — click >> REINDEX")

        st.write("")

        if status["backend"] == "ollama":
            st.markdown('<div class="crt-label">SELECT MODEL</div>', unsafe_allow_html=True)
            available = status.get("models", [])
            defaults = [config.OLLAMA_MODEL, "qwen2.5:3b", "qwen2.5:14b", "llama3.2:3b", "mistral:7b"]
            options = list(dict.fromkeys(available + defaults))
            cur = pipeline.llm.model        # shared by all tabs: one model in memory
            if cur not in options:
                options.insert(0, cur)

            sel = st.selectbox("model", options=options, index=options.index(cur), label_visibility="collapsed")
            if sel != cur:
                pipeline.llm.model = sel
                st.toast(f"MODEL >> {sel}")

        indexed = pipeline.get_indexed_files()
        if len(indexed) > 1:
            st.markdown('<div class="crt-label">SEARCH IN</div>', unsafe_allow_html=True)
            options = [None] + indexed
            current = st.session_state["source_file"]
            st.session_state["source_file"] = st.selectbox(
                "search in", options=options, label_visibility="collapsed",
                index=options.index(current) if current in options else 0,
                format_func=lambda name: name or "ALL DOCUMENTS",
            )
        else:
            st.session_state["source_file"] = None

        st.markdown('<div class="crt-label">RETRIEVAL DEPTH</div>', unsafe_allow_html=True)
        top_k = st.slider(
            "chunks", 1, config.UI_MAX_TOP_K, st.session_state["top_k"],
            label_visibility="collapsed",
        )
        st.session_state["top_k"] = top_k

        # When the documents can't answer, fall back to the model's general
        # knowledge (clearly labelled). Off = strict document-only mode.
        st.session_state["general_fallback"] = st.toggle(
            "GENERAL-KNOWLEDGE FALLBACK",
            value=st.session_state["general_fallback"],
            help="If the documents don't cover a question, answer from the model's "
                 "general knowledge instead of refusing — labelled as not-from-your-documents.",
        )

        st.markdown('<div class="crt-label">LOAD DOCUMENTS</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "drop files",
            type=["pdf","txt"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded:
            if st.button(">> INDEX FILES", use_container_width=True):
                if not _handle_uploads(uploaded, pipeline):
                    st.rerun()          # a rerun would wipe the errors off screen

        file_list = pipeline.get_uploaded_files()
        if file_list:
            st.markdown(
                f'<div class="crt-label">LOADED FILES [{len(file_list)}]</div>',
                unsafe_allow_html=True,
            )
            for finfo in file_list:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(_file_row_html(finfo), unsafe_allow_html=True)
                with col2:
                    if st.button("DEL", key=f"del_{finfo['name']}",
                                 help=f"Delete {finfo['name']}", use_container_width=True):
                        pipeline.delete_file(finfo["name"])
                        st.toast(f"DELETED: {finfo['name']}")
                        st.rerun()

        st.write("")
        # Full-width, stacked — side-by-side columns were too narrow and clipped
        # the labels against the sidebar edge.
        if st.button(">> REINDEX", use_container_width=True):
            with st.spinner("REINDEXING..."):
                added, errors = pipeline.reindex_all()
            for err in errors:
                st.error(err)
            if not errors:              # a rerun would wipe the errors off screen
                st.toast(f"INDEXED {added} CHUNKS")
                st.rerun()
        if st.button(">> CLEAR LOG", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()

        st.write("")
        st.markdown(
            f'<div style="font-family:\'Share Tech Mono\',monospace; font-size:0.68rem; '
            f'color:#1a4d1a; letter-spacing:0.08em;">'
            f'MEM CHUNKS: {pipeline.chunk_count()} | '
            f'FILES: {len(pipeline.get_indexed_files())}'
            f'</div>',
            unsafe_allow_html=True,
        )

# Upload handler

def _handle_uploads(uploaded_files, pipeline: RAGPipeline) -> list:
    """Save and index the uploads. Returns the errors, already shown to the user."""
    existing = {f["name"] for f in pipeline.get_uploaded_files()}
    saved = []
    prog = st.progress(0, text="SAVING FILES...")
    for i, f in enumerate(uploaded_files):
        path = pipeline.save_uploaded_file(f, f.name)
        saved.append(path)
        if os.path.basename(path) in existing:
            st.toast(f"REPLACED EXISTING FILE: {os.path.basename(path)}")
        prog.progress((i+1)/len(uploaded_files), text=f"SAVED: {f.name}")

    prog.progress(0, text="GENERATING EMBEDDINGS...")

    def _cb(cur, tot, fname):
        if tot:
            prog.progress(cur/tot, text=f"PROCESSING [{cur}/{tot}]: {fname}")

    added, errors = pipeline.ingest_files(saved, progress_callback=_cb)
    prog.empty()
    if added:
        st.toast(f"OK: {added} CHUNKS FROM {len(saved)} FILE(S)")
    for err in errors:
        st.error(err)
    return errors

# Chat rendering

# Sample queries shown in the empty state: (compact button label, full query sent).
# None: summarise the whole document instead of searching it.
_SAMPLE_QUERIES = [
    ("▸ SUMMARISE",       None),
    ("▸ KEY FINDINGS",    "What are the main conclusions or findings?"),
    ("▸ NUMBERS & DATES", "List any important numbers or dates mentioned."),
    ("▸ MAIN PROBLEM",    "What problem does this document address?"),
]


def _render_empty_state(pipeline: RAGPipeline):
    """Centered middle-of-screen state: doc hints, or compact sample-query boxes."""
    file_list = pipeline.get_uploaded_files()

    if not file_list:
        st.markdown(
            '<div class="crt-empty" style="padding:12vh 20px 24px;">'
            '<span class="crt-empty-art">█▓▒░</span>'
            '<div class="crt-empty-text">AWAITING DOCUMENTS<span class="blink">_</span><br><br>'
            '<span style="color:#1a4d1a; font-size:0.72rem;">'
            'LOAD PDF / TXT VIA THE SIDEBAR &gt; THEN ASK BELOW</span></div></div>',
            unsafe_allow_html=True,
        )
        return

    if pipeline.chunk_count() == 0:
        st.markdown(
            '<div class="crt-empty" style="padding:12vh 20px 24px;">'
            '<span class="crt-empty-art" style="color:#7a5500;">▓▒░</span>'
            '<div class="crt-empty-text" style="color:#7a5500;">FILES DETECTED — INDEX EMPTY'
            '<span class="blink">_</span><br><br><span style="font-size:0.72rem;">'
            'CLICK &gt;&gt; INDEX FILES IN THE SIDEBAR</span></div></div>',
            unsafe_allow_html=True,
        )
        return

    # Indexed and ready — compact, centered sample-query boxes.
    st.markdown(
        '<div style="text-align:center; padding:9vh 0 14px;">'
        '<span class="crt-empty-art" style="font-size:3rem;">▚▞▚</span>'
        '<div class="crt-empty-text" style="margin-top:6px;">READY — PICK A SAMPLE OR TYPE BELOW'
        '<span class="blink">_</span></div></div>',
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        grid = st.columns(2)
        for i, (label, query) in enumerate(_SAMPLE_QUERIES):
            with grid[i % 2]:
                if st.button(label, key=f"ex_{i}", use_container_width=True):
                    if query:
                        _submit_question(query)
                        st.rerun()
                    elif _submit_summary(pipeline):
                        st.rerun()


def _render_chat(pipeline: RAGPipeline):
    """Draw the conversation. Returns the slot of the pending answer, if there is one."""
    history = st.session_state["chat_history"]
    slot = None

    if not history:
        _render_empty_state(pipeline)
        return None

    for i, msg in enumerate(history):
        if msg["role"] == "user":
            st.markdown(_user_bubble_html(msg["content"]), unsafe_allow_html=True)
            continue

        status = msg.get("status", "done")

        # In-flight: animated indicator in the answer slot.
        if status == "pending":
            slot = slot or st.empty()       # _process_pending answers the first one
            slot.markdown(_querying_indicator_html(), unsafe_allow_html=True)
            continue

        # Failed: inline error + retry (flips the message back to pending).
        if status == "error":
            st.markdown(_error_bubble_html(msg.get("error", "Something went wrong.")),
                        unsafe_allow_html=True)
            if st.button("RETRY", key=f"retry_{i}"):
                msg["status"] = "pending"
                st.rerun()
            continue

        # Done: prose in the bubble, fenced code in its own copyable st.code box.
        # Fade the newest answer in as it replaces the loading indicator.
        _render_answer(msg["content"], fadein=(i == len(history) - 1))

        # General-knowledge answer: label it clearly. Takes precedence over the
        # plain no-retrieval pill (they'd be redundant).
        if msg.get("general_fallback"):
            st.markdown(
                '<span class="crt-pill crt-pill-warn">'
                '[i] GENERAL KNOWLEDGE &mdash; NOT FROM YOUR DOCUMENTS'
                '</span>',
                unsafe_allow_html=True,
            )
        elif msg.get("no_retrieval"):
            st.markdown(
                '<span class="crt-pill crt-pill-warn">'
                '[!!] NO RETRIEVAL &mdash; NOT GROUNDED IN YOUR DOCUMENTS'
                '</span>',
                unsafe_allow_html=True,
            )

        # The context window filled up and the lowest-ranked chunks were cut.
        # Say so — a silently shortened context is what caused this bug class.
        if msg.get("budget_dropped"):
            st.markdown(
                f'<span class="crt-pill crt-pill-warn">'
                f'[!!] CONTEXT BUDGET &mdash; USED {msg["budget_total"] - msg["budget_dropped"]}'
                f'/{msg["budget_total"]} CHUNKS ({msg["budget_dropped"]} LOWEST-RANKED DROPPED)'
                f'</span>',
                unsafe_allow_html=True,
            )

        sources = msg.get("sources", [])
        if sources:
            with st.expander(f"[SRC] {len(sources)} REFERENCE CHUNK(S)", expanded=False):
                for j, src in enumerate(sources, 1):
                    st.markdown(_source_block_html(j, src, j in msg.get("cited", [])), unsafe_allow_html=True)

    return slot

# Query handling — submit (render first) then process (generate)

def _submit_question(question: str):
    """
    Append the user turn plus a PENDING assistant placeholder, so the next rerun
    renders the question + the loading indicator immediately. The answer is filled
    in afterwards by _process_pending. This is what masks the generation latency.
    """
    st.session_state["chat_history"].append({"role": "user", "content": question})
    st.session_state["chat_history"].append({
        "role": "assistant", "status": "pending", "question": question, "content": "",
        "source_file": st.session_state["source_file"],
    })


def _submit_summary(pipeline: RAGPipeline) -> bool:
    """Queue a summary of the selected (or only) document. False if none is selected."""
    files = pipeline.get_indexed_files()
    name = st.session_state["source_file"] or (files[0] if len(files) == 1 else None)
    if name is None:
        st.warning("Pick one document under SEARCH IN first.")
        return False
    _submit_question(f"Summarise {name}")
    st.session_state["chat_history"][-1].update(source_file=name, summary=True)
    return True


def _process_pending(pipeline: RAGPipeline, slot):
    """
    Generate the answer for the first PENDING assistant message, flip it to 'done'
    (or 'error'), then rerun so the indicator is swapped for the result. Runs at the
    end of render_app, AFTER the pending indicator has already rendered.
    """
    history = st.session_state["chat_history"]
    idx = next(
        (i for i, m in enumerate(history)
         if m["role"] == "assistant" and m.get("status") == "pending"),
        None,
    )
    if idx is None:
        return

    msg = history[idx]
    llm = pipeline.get_llm_status()
    if llm["backend"] == "llamacpp" and not llm["model_ready"]:
        msg.update(status="error",
                   error=f"The built-in model file '{llm['model']}' is missing. Reinstall the app.")
        st.rerun()
    if not llm["running"]:
        msg.update(status="error", error="Ollama is not running. Start it with:  ollama serve")
        st.rerun()
    if not llm["model_ready"]:
        msg.update(status="error",
                   error=f"Model '{llm['model']}' is not loaded. Run:  ollama pull {llm['model']}")
        st.rerun()

    # history[idx] is the pending answer and history[idx - 1] is the question being
    # asked. Stop before both, or the question is sent as its own history.
    # When one document is picked, leave out turns about others: the model would answer
    # from them and the app would credit the picked document.
    scope = msg.get("source_file")
    history_for_llm = [
        {"role": m["role"], "content": m["content"]}
        for question, answer in zip(history[:idx - 1:2], history[1:idx - 1:2])
        if scope is None or answer.get("source_file") == scope
        for m in (question, answer) if m.get("content")
    ]
    # Drawing raises when the user clicks something meanwhile. An answer is finished and
    # saved before the click is handled; a summary can take minutes, so a click stops it.
    clicked = []

    def draw(markup: str):
        if clicked:
            return
        try:
            slot.markdown(markup, unsafe_allow_html=True)
        except Exception:
            raise
        except BaseException as control:        # Streamlit's rerun and stop signals
            clicked.append(control)
            if msg.get("summary"):
                raise

    try:
        if msg.get("summary"):
            result = pipeline.summarize(
                msg["source_file"],
                on_token=lambda text: draw(_streaming_html(text)),
                on_progress=lambda i, n: draw(_querying_indicator_html(
                    f"READING PART {i + 1} OF {n} (CLICK ANYTHING TO STOP)")),
            )
        else:
            result = pipeline.query(
                question=msg["question"], chat_history=history_for_llm,
                top_k=st.session_state["top_k"],
                general_fallback=st.session_state["general_fallback"],
                source_file=msg.get("source_file"),
                on_token=lambda text: draw(_streaming_html(text)),
            )
        build = result.prompt_build
        msg.update(
            status="done",
            content=result.answer,
            sources=result.sources,
            cited=result.cited,
            no_retrieval=result.no_retrieval,
            general_fallback=result.general_fallback,
            budget_dropped=len(build.dropped_chunks) if build else 0,
            budget_total=(len(build.used_chunks) + len(build.dropped_chunks)) if build else 0,
        )
    except Exception as e:  # transport/timeout/backend failure → inline error + retry
        msg.update(status="error", error=str(e) or "Generation failed. Please retry.")
    except BaseException:
        msg.update(status="error", error="Stopped.")
        raise
    if clicked:
        raise clicked[0]
    st.rerun()

# Main render

def render_app():
    _init_state()
    pipeline = _shared_pipeline()

    _render_sidebar()

    st.markdown("""
    <div class="crt-header">
      <div class="crt-title">INTELLIGENCE TERMINAL</div>
      <div class="crt-subtitle">
        LOCAL RAG SYSTEM &nbsp;|&nbsp; HYBRID SEARCH
        &nbsp;<span class="cursor">_</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Messages (or the centered empty state) fill the space between the header and
    # the input, which st.chat_input pins to the bottom of the screen.
    slot = _render_chat(pipeline)

    prompt = st.chat_input("C:\\QUERY>  type a question and press ENTER")
    if prompt and prompt.strip():
        # Show the question + loading indicator NOW; the answer is generated on the
        # next run by _process_pending below.
        _submit_question(prompt.strip())
        st.rerun()

    # After rendering, generate any pending answer into its slot, then rerun to show the
    # finished version (or the error).
    _process_pending(pipeline, slot)
