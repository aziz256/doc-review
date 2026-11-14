# AI Document Review

A due-diligence document review tool in the spirit of [Model ML's Document Review](https://www.modelml.com/product/document-review), built from scratch with **Python, LangChain, and Streamlit**, powered by **Claude**.

Upload contracts, financial reports, or memos and run automated review passes over them:

| Feature | What it does |
|---|---|
| 📋 **Overview & data** | Classifies the document, writes an executive summary, and extracts every hard data point (dates, amounts, rates, jurisdictions) into a data grid with source quotes |
| 🚩 **Red flags** | Due-diligence risk review — finds risky, unusual, or one-sided provisions, each with severity, category, and an exact supporting quote |
| ✅ **Checklist** | Grades the document against a checklist (built-in NDA / commercial-contract / financial-report templates, or your own) with pass / fail / unclear verdicts and evidence |
| 🔍 **AutoCheck** | Consistency verification — numbers that don't add up, conflicting dates, contradictory statements, within one document or across several |
| ⚖️ **Compare** | Clause-by-clause comparison of two documents with materiality ratings |
| 💬 **Chat** | Citation-backed Q&A over all uploaded documents (`[doc.pdf §3]`-style citations, retrieved sources shown per answer) |
| 🧮 **Matrix** | Hebbia/Model ML-style grid: documents × questions, every cell typed, quoted and verified against the source; dependent columns (`{{Column}}`), live filling, incremental cache, Batch API mode, and "ask the matrix" |

## How it works

- **Streamlit** provides the UI (sidebar upload + six review tabs).
- **LangChain** orchestrates the pipelines: `ChatPromptTemplate` → `ChatAnthropic` → `with_structured_output(<Pydantic schema>)`, so every review pass returns typed, table-ready results instead of free text.
- **Claude** (`claude-opus-4-8` by default) does the reviewing. Long documents are passed directly in context (Claude has a 1M-token window); chat uses **BM25 retrieval** over document chunks so no embedding service is needed.
- **pypdf / python-docx** parse uploads; a recursive splitter chunks them for retrieval and citations.

```
app.py                  # Streamlit UI
doc_review/
  llm.py                # ChatAnthropic factory + system prompt
  ingestion.py          # PDF/DOCX/TXT parsing and chunking
  analysis.py           # structured-output review pipelines
  chat.py               # BM25 retrieval + citation-backed chat
  matrix/               # Matrix engine (Anthropic SDK, async, cached)
docs/MATRIX_ARCHITECTURE.md  # how Hebbia / Model ML do it + scaling design
sample_docs/            # a demo contract (with planted red flags and
                        # inconsistencies — try AutoCheck on it)
```

## Getting started

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # or paste a key in the sidebar
streamlit run app.py
```

Then upload `sample_docs/sample_services_agreement.txt` and hit **Process documents** — it contains deliberately one-sided terms and internal inconsistencies (mismatched term lengths, fees that don't total) so every tab has something to find.

## Matrix engine

See [`docs/MATRIX_ARCHITECTURE.md`](docs/MATRIX_ARCHITECTURE.md). Short version: missing cells are grouped per document (several questions per call), the document is sent as a prompt-cached prefix, and calls run concurrently behind a rate limiter. Results land in a content-addressed SQLite cache (`~/.cache/doc_review/matrix.sqlite`, override with `MATRIX_CACHE_PATH`), so adding a column or document computes only the new cells. Run the offline tests with `pytest tests`.

## Notes

- Model is selectable in the sidebar (`claude-opus-4-8`, `claude-sonnet-5`, `claude-haiku-4-5`).
- Documents larger than ~700k characters are truncated for the single-shot analysis passes (chat retrieval still covers the full text).
- No data leaves your machine except the document text sent to the Anthropic API.
