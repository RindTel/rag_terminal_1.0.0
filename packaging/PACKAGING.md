# Packaging QwenRAG (Windows + Linux)

Goal: a **double-click, zero-setup** app. No Python, no Ollama, no pip, no
internet — everything is bundled.

## Build environment

Python 3.12, with the versions CI uses. For Windows, replace `vulkan` with `cpu`:

    pip install -r requirements-bundle.txt pyinstaller huggingface_hub -c constraints.txt
    pip install llama-cpp-python -c constraints.txt --only-binary llama-cpp-python \
        --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/vulkan

On Linux, `libvulkan.so.1` must be installed on the build machine, so that it is bundled.

## Pipeline

1. `python packaging/fetch_resources.py` — downloads the GGUF LLM and the fastembed
   ONNX embedder + reranker into `resources/` (~1.5 GB).
2. `pyinstaller --noconfirm packaging/qwenrag.spec` — freezes `desktop.py` + `app.py`
   into `dist/QwenRAG/` (onedir). Torch is excluded. The frozen app selects
   `LLM_BACKEND=llamacpp`; everything else matches development.
3. Package the onedir per OS (CI does the tar/zip; installers below are the polish step).

The unpacked bundle is about 2 GB, mostly the model.

CI runs all of this: `.github/workflows/build.yml` (Windows + Linux, Python 3.12).

## Self-test gate

The CI build runs the frozen bundle headlessly before packaging:

    QWENRAG_SELFTEST=1 ./dist/QwenRAG/QwenRAG      # exit 0 = pass

This ingests a tiny doc and runs one real RAG query through the full frozen stack
(chunker → fastembed → llama.cpp) — no browser, no window. A broken bundle fails
the build here instead of shipping. Validated on Linux with the network cut
(`unshare -rn`), a neutral cwd, and the bundled Python — proving self-containment.

Then the retrieval benchmark runs on the same frozen bundle:

    python eval/fetch_corpus.py                            # once
    QWENRAG_BENCHMARK="$PWD" ./dist/QwenRAG/QwenRAG        # exit 0 = pass

The worst bug so far (half of every chunk ignored) existed only in the packaged app, so
testing the source is not enough.

Dependency versions are locked in `constraints.txt`. The language model and the AppImage
tools are pinned to a version and checked against a SHA-256 checksum.

## Installers

- **Linux** → `packaging/build_appimage.sh` produces a double-clickable
  `*.AppImage` from the onedir (CI calls it). Needs `webkit2gtk` on the host for
  pywebview. A tarball is also uploaded: extract + run `./QwenRAG`. Replace the
  placeholder icon at `packaging/qwenrag.png` with a real one.
- **Windows** (polish — not yet scripted) → wrap `dist/QwenRAG/` in an **Inno Setup**
  or **NSIS** installer for a Start-menu shortcut. The zip works today (extract +
  run `QwenRAG.exe`).

## Code signing — DECISION: ship unsigned (this round)

No certificate yet. Consequences to document for end users:

- **Windows**: SmartScreen shows *"Windows protected your PC"* for an unsigned,
  low-reputation `.exe`. Users click **More info → Run anyway**. Put this in the
  README and on the download page. Revisit an OV (~$200/yr) or EV (~$300–500/yr,
  instant reputation) cert if the audience broadens.
- **Linux**: AppImages aren't signed in practice. Note `chmod +x QwenRAG*.AppImage`.

## Known risk — Streamlit under PyInstaller (timeboxed)

The fiddly part: Streamlit's static assets, package metadata, and script entry
point. `desktop.py` runs the server as a re-exec'd child process (avoids the
"signal only works in main thread" trap); the spec uses `collect_all("streamlit")`.
**If a frozen build won't launch within a few iterations, STOP and report the
specific blocker** rather than guessing — do not burn unlimited build cycles here.
