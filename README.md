# UniGuide AI — University Handbook RAG Q&A Bot

Data Science project: retrieve top-K handbook chunks and generate grounded answers with citations.

**Implementation status:** Streamlit, PDF ingestion and TF-IDF retrieval have been demonstrated with a real handbook (`handbook.pdf`, 538 indexed chunks, 30 November 2026). Successful live LLM answers, citation correctness and dense retrieval evaluation are not yet verified. No institutional policy or handbook is bundled.

## 1. Quick start (macOS, Python 3.10–3.12)

Open the extracted project directory in VS Code. On macOS, use the integrated terminal:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, create the environment with `python -m venv .venv` and activate with `.\.venv\Scripts\Activate.ps1`. On Linux, use the macOS commands. Reactivate the environment in each new terminal used for Python. If your Python version is outside the recommended range, use an installed compatible interpreter to create the venv.

Install Ollama from https://ollama.com/download. Launch the Ollama desktop application, or run `ollama serve` in a separate terminal if the server is not already running. Then run:

```bash
ollama pull llama3.2
ollama list
curl http://localhost:11434/api/tags
```

A JSON response confirms the local service is reachable; `ollama list` should show `llama3.2`. The first download needs internet access and sufficient disk space. No paid API key is required. Leave Ollama running.

Place your handbook at `data/handbook.pdf` (or upload the PDF through the sidebar). In the activated Python environment:

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501). Use **LLM (Ollama)** for generated answers with citations. Evidence-only mode displays retrieved excerpts without generation and is useful for debugging.

## 2. Recommended starting configuration

| Setting | Value |
| --- | --- |
| Retrieval backend | `tfidf` |
| Top-K chunks | 5 |
| Answer mode | LLM (Ollama) |
| Ollama model | `llama3.2` |
| Minimum similarity | 0.05 for initial TF-IDF troubleshooting; code default is 0.10 |

Ask a descriptive question, such as `What are the eligibility requirements for students to resit a failed examination?`. The handbook may use different terminology, e.g. reassessment or repeat examination. Inspect the excerpts before trusting a generated answer. A citation such as `[C0001]` maps to a source chunk, physical PDF page and excerpt, not necessarily the printed page label.

## 3. Troubleshooting

| Symptom | Cause / corrective action |
| --- | --- |
| `externally-managed-environment` (PEP 668) | Homebrew-managed Python protects system packages. Create and activate `.venv` as shown above and install with `python -m pip`. Do not use `--break-system-packages`. |
| `Connection refused` on localhost:11434 | Ollama is not reachable. Open the desktop app or start `ollama serve`, check `/api/tags`, and pull `llama3.2`. If the port is already in use, check the existing server rather than launching another instance. |
| Model not found | Run `ollama pull llama3.2` and ensure the sidebar model name matches `ollama list`. |
| “I could not find enough information…” | Check retrieval diagnostics and threshold. If no chunk passes, generation returns early without contacting Ollama. Lower the TF-IDF threshold to 0.05 for a test; try K=5 or 10 and handbook terminology. Switch to evidence-only mode to inspect up to three eligible excerpts. If evidence passes but LLM mode still abstains, the evidence may be insufficient or citation validation may have rejected the output. |
| Dense backend fails | Install the optional dependencies in the active venv; allow the first model download. If installation is incompatible, fall back to TF-IDF. |
| PDF produces little or no text | Use a text-selectable PDF or OCR the scanned pages first. |

### Observed retrieval example (30 November 2026)

The handbook was indexed into 538 chunks. With `tfidf`, K=5 and threshold 0.40, the query `resit criteria` produced the following four visible retrieval diagnostics (the fifth result was outside the visible screenshot):

| Chunk ID | Physical PDF page | Cosine similarity |
| --- | ---: | ---: |
| C0109 | 48 | 0.105 |
| C0054 | 26 | 0.099 |
| C0062 | 28 | 0.097 |
| C0113 | 49 | 0.071 |

The highest ranked score (0.105) was below 0.40, so no result passed and the app abstained before the LLM call. At 0.05, these four visible scores would pass the filter. This is a proposed tuning step, not a verified successful answer. Low scores do not establish relevance; a lower threshold can introduce unrelated evidence. The threshold is a heuristic, not a calibrated confidence score. Successful cited generation must still be tested.

## 4. Optional semantic search

With the environment activated, install the optional dependencies:

```bash
python -m pip install -r requirements-dense.txt
```

Restart Streamlit and choose `dense` in the sidebar. The first run downloads `all-MiniLM-L6-v2` and builds a FAISS `IndexFlatIP` index over normalized embeddings. The code's dense threshold defaults to 0.25; tune it separately, since score distributions differ from TF-IDF. TF-IDF uses normalized sparse unigram/bigram vectors and cosine similarity; dense search can better match paraphrases, but superiority on this handbook is not yet measured.

## 5. Pipeline and files

PDF → page-local overlapping chunks (180 words, 35 overlap) → TF-IDF or MiniLM embeddings → cosine top-K → similarity filtering → Ollama → validated chunk IDs → original PDF page and excerpt. Missing or out-of-set citation IDs are rejected; valid IDs do not guarantee factual support. The application caches the index by PDF content and backend.

| File | Responsibility |
| --- | --- |
| `app.py` | Streamlit interface, configuration, index caching, diagnostics and source display |
| `ingest.py` | PDF extraction, chunking, IDs and page metadata |
| `retriever.py` | TF-IDF and optional dense FAISS search |
| `generator.py` | Evidence filtering, local LLM request and citation validation |
| `evaluate.py` | Page-level retrieval metrics and optional generation evaluation |
| `tests/test_rag.py` | Synthetic PDF and mocked LLM unit tests |
| `requirements.txt`, `requirements-dense.txt` | Base and optional dependencies |
| `evaluation/questions.csv` | Template for manually labelled evaluation questions |

## 6. Tests and evaluation

```bash
python -m unittest discover -s tests -v
```

Six automated tests passed in the original development environment using synthetic PDF content and a mocked LLM. These do not establish real-handbook answer accuracy.

Populate `evaluation/questions.csv` with 20–30 real questions, verified relevant physical PDF pages (semicolon-separated), and reference answers. Compare K=3, 5 and 10. The evaluator measures unique-page precision/recall before threshold filtering and retrieval latency (excluding indexing). With `--generate`, it also measures cited-page precision and generation latency.

```bash
python evaluate.py --pdf data/handbook.pdf --backend tfidf --threshold 0.05 --output evaluation/results_tfidf.csv
python evaluate.py --pdf data/handbook.pdf --backend tfidf --threshold 0.05 --generate --output evaluation/results_tfidf_llm.csv
# Optional, after installing the dense backend:
python evaluate.py --pdf data/handbook.pdf --backend dense --threshold 0.25 --generate --output evaluation/results_dense_llm.csv
```

Review claim support and correctness manually; test at least five out-of-scope questions in the app and record abstention. See `evaluation/README.md` for the full protocol. Report measured results only. Record threshold, K, model and backend for reproducibility.

## 7. GitHub and VLE submission

Create a GitHub repository named `university-rag-chatbot`, preferably private unless the course requires public access. From the project directory:

```bash
git init
git status
git add .
git diff --cached --stat
git commit -m "Implement university handbook RAG chatbot"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/university-rag-chatbot.git
git push -u origin main
```

Replace the example URL with your repository URL. If a remote already exists, use `git remote -v` and update it only if necessary. GitHub's browser upload is another option. Ensure `.gitignore` is included. The handbook PDF, virtual environment and generated evaluation CSVs are ignored by default; do not publish private or copyrighted material without permission. Inspect any manually created ZIP as `.gitignore` does not exclude files from ZIP archives automatically.

Before VLE submission, add the GitHub URL to the Word report, confirm the handbook title/edition/page count, complete real-handbook evaluation and add a screenshot of a successful generated answer with verified citations. Submit the report and source code ZIP according to the lecturer's instructions. Share the handbook or evaluation data only through approved channels if permitted.

## 8. Limitations

Text-based PDFs only; OCR scanned pages first. Physical PDF page numbers may differ from printed labels. Page-local chunks may split cross-page policies, dense models may truncate long sequences, and PDF table extraction can lose structure. Similarity and valid citation IDs do not guarantee answer correctness. The app indexes a supplied handbook and caches the index; no permanent vector database or cloud deployment is required. Local generation requires a running Ollama service and adequate hardware. Real-handbook generation, citation accuracy, latency and dense-vs-sparse comparison remain to be verified.
