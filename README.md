# 🧠 Local RAG Chat with Your Documents

A simple local RAG app for chatting with PDFs and text files privately.

Drop in your documents, ask questions, and get answers from a **Qwen** language model running on your own computer.

No API keys, no monthly fees, no sending files to someone else’s server.

Everything stays on your machine, and the app only accepts connections from it.

---

## What It Does

- Upload PDF or TXT files
- Automatically extracts and chunks text
- Creates local embeddings
- Searches by meaning and by keyword, then reranks the results
- Reads tables in PDFs row by row, and tells you which pages are scans it cannot read
- Shows the answer while it is being written
- Searches all documents or just the one you pick
- Summarises a whole document, however long (long ones take minutes on a CPU)
- Answers questions with a Qwen model on your own machine, on the graphics card if there is one (Linux app)
- Numbers its sources, like [2], and shows the text behind each one
- Supports multiple files
- Remembers the conversation until you refresh or close the page
- Persistent vector index between restarts
- Dark mode UI

---

## Why I Built It

Most document chat tools either:

- require API keys  
- cost money  
- upload your files to the cloud  
- feel bloated  

I wanted something lightweight, private, and easy to run locally.

So this is that.

---

## Download & Run (Linux, no setup)

No Python, no Ollama, no installs, and it works offline. The
[latest release](https://github.com/RindTel/rag_terminal_1.0.0/releases) includes a
Qwen 2.5 3B model and the search models. GitHub limits file size, so it comes in
three parts. Download all three `QwenRAG-linux-x86_64.tar.gz.part-*` files plus
`Setup-QwenRAG.sh` into one folder, then:

```bash
bash Setup-QwenRAG.sh
```

This joins the parts and adds **QwenRAG** to your app menu. There is no Windows
release yet; CI builds one, but it has not been published.

Your uploads and search index are stored in `~/.local/share/QwenRAG`, not next to
the app, so they survive updates.

### Better answers with a graphics card

These apply to versions newer than `v0.1.0-rc6`. The app comes with Qwen3.5-2B, which is
small enough for any computer. With a graphics card that has 4 GB of memory, Qwen3.5-4B
is better: in our 85-question test it was confidently wrong 2 times instead of 8. Without
one, it takes minutes per answer.

To use it, download
[Qwen3.5-4B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/main/Qwen3.5-4B-Q4_K_M.gguf)
(2.7 GB) into `~/.local/share/QwenRAG/models/` and restart the app. Delete the file to go
back.

### Settings for troubleshooting

- `QUERY_LOG=true` saves each question, the chunks found and the timings to
  `queries.jsonl` beside the index. It is off by default because it keeps your questions
  on disk.
- `LLAMACPP_GPU_LAYERS=0` turns the graphics card off.

---

## Run from source (developers)

The source workflow uses **Ollama** (the packaged app swaps it for an in-process
llama.cpp engine — see
[`packaging/PACKAGING.md`](packaging/PACKAGING.md)).

```bash
ollama pull qwen2.5:7b
pip install -r requirements.txt
streamlit run app.py
```

Backends are selectable via env vars (defaults shown):

```bash
LLM_BACKEND=ollama              # or 'llamacpp' (needs LLAMACPP_MODEL_PATH → a .gguf)
```

When the app is packaged (frozen), it auto-selects `llamacpp`.

The server listens on localhost only. To allow other machines on a network you
trust, run `streamlit run app.py --server.address 0.0.0.0`. There is no login.

Run the tests with `python -m pytest tests/`. To measure search quality on 124
questions over real PDFs:

```bash
python eval/fetch_corpus.py          # once, ~12 MB
python eval/run_eval.py              # add --answers 40 to test the language model too
```

### Building the desktop bundle

```bash
python packaging/fetch_resources.py     # download bundled models into resources/
pyinstaller --noconfirm packaging/qwenrag.spec
```

CI builds both OS artifacts automatically — see `.github/workflows/build.yml`.