# basic-rag — Dune: Imperium Rules Assistant

A RAG pipeline that answers rules questions about the board game *Dune: Imperium*
using its official rulebook PDF.

## Layout

```
basic-rag/
├── data/
│   └── dune-imperium-rulebook.pdf    # source document
├── src/
│   ├── loader.py        # PDF text extraction + OCR fallback (pymupdf, pytesseract)
│   ├── chunker.py       # RecursiveCharacterTextSplitter with section metadata
│   ├── embedder.py      # HuggingFace embeddings + FAISS vector store
│   ├── retriever.py     # FAISS ANN retrieval + cosine reranking
│   ├── generator.py     # LLM generation (OpenAI) with CoT + self-consistency
│   ├── chat.py          # multi-turn ChatSession with rolling history
│   └── api.py           # FastAPI endpoints (/query, /chat, /health)
├── tests/               # (empty — to be added)
├── pipeline.py          # one-shot indexing entry point
├── create_data.py       # (empty — placeholder)
├── eval.py              # RAGAS eval (faithfulness, answer_relevancy, context_precision) with CI quality gate
└── requirements.txt
```

## Quick start

```bash
# 1. Install
python -m venv venv
venv/Scripts/activate         # Windows
pip install -r requirements.txt

# 2. Set OPENAI_API_KEY in .env

# 3. Build the FAISS index from the PDF
python pipeline.py

# 4. Start the API
uvicorn src.api:app --reload --port 8000

# 5. Open http://localhost:8000/docs
```

## Example query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How many cards are in the starting deck?", "top_k": 4}'
```

## How the pipeline works

The system has two phases: a one-time **indexing** phase (`pipeline.py`) that turns
the PDF into a searchable vector index, and a **serving** phase (`src/api.py`)
that answers questions against that index.

 pipeline.py  →  loader.py  →  chunker.py  →  embedder.py
                    ↓
              faiss_index/
                    ↓
  api.py  →  retriever.py  →  generator.py  →  chat.py

  

### Indexing (run once, persisted to `faiss_index/`)

1. **Load** — `src/loader.py::load_pdf` opens the PDF with `pymupdf`. For each
   page it tries the native text layer first; if the page has < 50 chars of
   text it falls back to OCR (`pdf2image` + `pytesseract` at 300 dpi).
   Embedded images are captioned with `gpt-4o-mini` vision and interleaved
   inline as `[IMAGE: ...]` markers in vertical reading order, so icons
   (spice, water, solari, etc.) become searchable text. Per-page output is
   dumped to `extract_dump.txt` for manual inspection.
2. **Chunk** — `src/chunker.py::chunk_documents` splits each page with
   `RecursiveCharacterTextSplitter` (chunk_size=1000, overlap=200, splitting
   on paragraph → newline → sentence → word). Each chunk carries metadata:
   `source`, `page`, `doc_type` (`pdf_text` / `pdf_ocr` / `+vision`),
   `chunk_index`, `section` (heuristic match against rulebook headings like
   "Phase 3", "Setup", "Combat").
3. **Embed + store** — `src/embedder.py::build_vector_store` embeds chunks
   with `all-MiniLM-L6-v2` (HuggingFace, CPU, L2-normalised) and writes a
   FAISS `IndexFlatL2` to `faiss_index/`.

### Serving (FastAPI, `uvicorn src.api:app`)

On startup, `lifespan` loads the FAISS index into `state.vector_store` once.
Two endpoints answer questions:

- **`POST /query`** — single-shot. Pipeline: `retrieve` → `generate`.
- **`POST /chat`** — multi-turn. Keeps a `ChatSession` per `session_id` with
  a 3-turn rolling history (`collections.deque(maxlen=6)`).

Per request the pipeline runs:

1. **Retrieve** — `src/retriever.py::retrieve` runs `similarity_search_with_score`
   on the FAISS index for the top-k chunks. Because embeddings are
   L2-normalised, squared-L2 distance converts directly to cosine similarity
   via `cos = 1 - dist/2` — no re-embedding needed for reranking.
2. **Format context** — chunks are rendered as a numbered list
   `[1] Section ... | page N | score 0.83 \n <chunk text>` so the LLM can cite
   by index.
3. **Generate** — `src/generator.py::generate` builds a prompt with:
   - a system message constraining the model to the provided context and
     enforcing a 4-step chain-of-thought (relevant sections → exact rule →
     exceptions → FINAL ANSWER),
   - a few-shot block with `[A]/[B]` example citations (distinct from the
     real `[1]/[2]/...` chunk indices to avoid pattern collisions),
   - the numbered context and the user question.

   The model is called at temperature 0.1. The post-`FINAL ANSWER:` portion
   is extracted as the user-facing answer; the full CoT is returned as
   `reasoning`.
4. **Self-consistency (optional)** — if `use_self_consistency=true`, the
   model is sampled 5× at temperature 0.7. The final answers are embedded
   with the same HuggingFace model and clustered by cosine similarity
   (threshold 0.85); the largest cluster's representative answer is
   returned, and `self_consistency_score` reports cluster size / n.
5. **Respond** — answer, reasoning trace, and source metadata
   (`SourceMetadata`: filename, page, chunk_index, section, doc_type, ...)
   are returned as JSON.

### Evaluation

`eval.py` runs a fixed Q&A set through the same `retrieve` → `generate`
pipeline and scores it with RAGAS (`faithfulness`, `answer_relevancy`,
`context_precision`). It exits non-zero if mean faithfulness drops below
0.85, so it can be wired into CI as a quality gate.
