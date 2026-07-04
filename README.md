# Checklist Review

A document checklist-review tool built with **Python, LangChain, and Streamlit**, powered by **Claude**.

Upload contracts, financial reports, or memos and grade them against a checklist: every item gets a **pass / fail / unclear** verdict, brief analyst commentary, and an exact supporting quote from the document.

## Features

- 📄 **PDF / DOCX / TXT / MD upload** — multiple documents at once
- ✅ **Built-in templates** — NDA review, commercial-contract review, quarterly-performance-report review — or write your own items
- ⚖️ **Verdict cards** — pass / fail / unclear per item, each with commentary and an exact evidence quote
- 📊 **Score summary** — passed count and a segmented verdict bar, filterable by status
- ⬇️ **Markdown export** — download the full review as a report

## How it works

- **Streamlit** provides the UI (sidebar upload + checklist page).
- **LangChain** runs the pipeline: `ChatPromptTemplate` → `ChatAnthropic` → `with_structured_output(<Pydantic schema>, method="json_schema")`, so the review returns typed, schema-guaranteed results (Anthropic structured outputs) instead of free text.
- **Claude** does the reviewing. Long documents are passed directly in context (Claude has a 1M-token window); documents over ~700k characters are truncated.
- **pypdf / python-docx** parse uploads.

```
app.py                  # Streamlit UI
doc_review/
  llm.py                # ChatAnthropic factory + system prompt
  ingestion.py          # PDF/DOCX/TXT parsing
  analysis.py           # checklist review pipeline (structured output)
sample_docs/            # demo documents to try the checklists on
```

## Getting started

```bash
pip install -r requirements.txt
streamlit run app.py
```

Configuration goes in `.env` (or the sidebar):

```bash
ANTHROPIC_API_KEY=sk-ant-...   # or paste a key in the sidebar
AGENT_MODEL=claude-haiku-4-5   # optional; default claude-opus-4-8
```

Then try it:

- Upload `sample_docs/sample_services_agreement.txt` and run the **Commercial contract review** template — it contains deliberately one-sided terms, so expect failures.
- Upload `sample_docs/sample_quarterly_performance_report.txt` and run the **Quarterly performance report review** template.

## Notes

- Model is selectable in the sidebar (`claude-opus-4-8`, `claude-sonnet-5`, `claude-haiku-4-5`).
- No data leaves your machine except the document text sent to the Anthropic API.
