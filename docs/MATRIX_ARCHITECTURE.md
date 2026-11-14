# Matrix: how Hebbia and Model ML do it, and how this repo does it

## 1. What's public about the products

Neither company publishes its source code, so this section is built from public product pages, the companies' blogs, and press coverage. Where a point is my inference, it says so.

### Hebbia Matrix
- **Grid UI.** Rows are documents, columns are questions, and agents fill every cell in parallel. Each cell links to its source, and hovering shows the highlighted passage in the original document.
- **ISD ("iterative source decomposition").** Hebbia's name for splitting a big request into smaller steps that agents run in parallel over the documents, then merging the results. It is how they get past one model's context window. There is no technical paper on it.
- **Matrix Agent 2.0 (multi-agent redesign).** A *column generation* step turns a user's request into separate information fields and adds them to the grid as columns. An *information synthesis* step then answers from the grid. A dedicated "Read Matrix" sub-agent only picks which columns to read. Hebbia says splitting retrieval from output formatting this way nearly removed tool-use hallucinations.
- **Maximizer (inference scheduler).** Hebbia uses more than 250B tokens a month. Clients ask for a "license" before calling an LLM. Requests go through API Gateway and are stored in DynamoDB with a priority and a timestamp. A poller then grants capacity from separate rate-limit pools, one per model family and provider. The design later moved to partitions with leader election, modelled on Kafka consumer groups. The lesson for us is that concurrency and admission control matter more than raw compute.

### Model ML
- Described by its founder as "effectively a tabular view on top of an agentic system". The product groups this as **Grids**, next to Document Review, Workflows, Chat and **AutoCheck**, which looks for numeric and consistency errors.
- Answers carry exact page citations. The product focuses on finance: VDR diligence, CDD, IB and PE.
- It bought Flippr, a deck and document review agent, in April 2025.

### What the whole category shares
The same pattern shows up at Legora (Tabular Review), Vaquill, CaseMark and NetDocuments:
1. A cell holds **one answer to one question about one document**.
2. Every cell carries an **exact supporting quote** and a link to it.
3. **"Not stated" is different from "failed"**.
4. Columns have **types** (text, date, number, yes/no, list, options) and come from **templates**.
5. **Incremental**: adding documents runs only the new rows, and adding a column runs only that column.
6. **Column references**: one column can build on another.
7. **Chat over the grid** for synthesis across documents.

## 2. Reconstructed architecture

```
           ┌──────────── planner ────────────┐
 columns ──►  dependency waves (DAG)          │
 docs    ──►  cell key = H(model, doc, column,│──► cache hits ──► grid
              dep values, engine version)     │
           └──────────────┬──────────────────┘
                          │ misses
                          ▼
           group misses per document (k columns / call)
                          │
             ┌────────────┴────────────┐
             ▼                         ▼
   doc fits in context:        long doc: retrieve
   whole doc as a cached       top chunks per column
   prefix (written once,       (ISD-style: split, run,
   read by every group)        merge)
             └────────────┬────────────┘
                          ▼
     admission control (RPM + TPM token buckets, concurrency cap)
                          ▼
           LLM call → fixed JSON schema → per-cell parse
                          ▼
     quote verification (n-gram match vs source, no LLM)
                          ▼
     write cell cache → stream cell to UI → next wave
                          ▼
     "ask the matrix": pick columns → answer over those cells
```

## 3. How this repo implements it (`doc_review/matrix/`)

| Concern | Implementation | File |
|---|---|---|
| Rows/columns/cells, types, `{{Column}}` refs | `Column`, `Cell`, `normalize_value` | `schema.py` |
| Incremental recompute | SHA-256 content-addressed cell keys in SQLite (WAL) | `cache.py` |
| Rate limits | async token buckets for requests/min and input tokens/min, refunded on cache reads | `ratelimit.py` |
| Planner, grouping, context mode, async executor, batch mode | `MatrixEngine` | `engine.py` |
| Hallucinated citations | `QuoteVerifier`: word 4-gram overlap against the source | `engine.py` |
| Synthesis | two-step "pick columns, then answer" | `agent.py` |
| Templates | contracts, NDAs, financials (with dependent columns) | `templates.py` |
| UI | 🧮 Matrix tab: column editor, live-filling grid, cell inspector, CSV, batch, ask | `app.py` |

## 4. What makes it efficient (the levers, in order of impact)

Example workload: 500 documents × 20 columns, average document 30k tokens, on Claude Opus 5.5 ($4/M input). Input dominates the cost.

| Strategy | Calls | Input billed (token-equiv.) | ≈ Cost |
|---|---|---|---|
| Naive: 1 call per cell, full doc each time | 10,000 | 300M | **$1,200** |
| Group 6 columns per call (4 calls/doc) | 2,000 | 60M | $240 |
| + prompt cache on the doc prefix (1 write at 1.25×, 3 reads at 0.05×) | 2,000 | ~21M | **~$84** |
| + Batch API (−50%) | 2,000 | | ~$42 |
| Re-run after adding 1 column | 500 | ~0.75M reads + writes | a few $ |

The levers in this repo:
1. **Group columns per call** (`columns_per_call`). Each document is read once per group of questions, not once per cell. Keep groups ≤ 6–8, because quality drops when one call juggles too many questions.
2. **Prompt-cache the document.** The document block is byte-identical across groups and marked `cache_control`, and groups for the same doc run back-to-back inside the 5-minute TTL. The output **schema is the same for every call**, so the request shape never changes. Column-specific text goes *after* the cache breakpoint.
3. **Content-addressed cell cache.** Unchanged cells cost nothing. Editing a column re-runs only that column. Its dependents re-run only if its *value* actually changed, because dependents are keyed on the values they read.
4. **Effort `low` by default** for extraction. Raise it only for judgement columns.
5. **Batch API** for big, non-interactive runs: half the price. Each dependency wave is one batch round.
6. **Model choice.** Haiku 5.5 is about 40× cheaper than Opus 5.5 for plain lookups. A production system routes per column: dates and parties to a cheap model, judgement calls to a strong one.
7. **Admission control instead of retry storms.** Requests wait locally for rate-limit budget instead of collecting 429s.

## 5. Making it scale (production design)

This repo runs in a single process. That is fine up to a few thousand cells per run. Here is how each piece maps to a multi-tenant service at Hebbia's scale:

| Single process (here) | Production |
|---|---|
| `asyncio` tasks | **Durable queue of cell-group tasks** (SQS / Kafka / Temporal). Each task is idempotent and keyed by its cell keys, so a retry or duplicate never double-bills or corrupts the grid. |
| in-process token buckets | **Central scheduler, Maximizer-style.** Workers ask for a license (est. tokens, model family, priority). Budgets are partitioned per model family and provider and shared across all workers. Pools are spread over several providers and regions. |
| run order = document order | **Priority lanes.** Cells visible in a user's viewport > interactive runs > background backfills > batch. A 10k-row matrix should show its first screen in seconds. |
| SQLite cell cache | **Postgres** (cells, matrices, columns, versions) + **object store** for parsed text and chunks + Redis for hot cells. The key scheme stays the same. |
| BM25 over chunks for long docs | Hybrid retrieval (BM25 + embeddings, vector DB) with page and bbox offsets, so citations open the exact highlight. For very long docs, a map-reduce (ISD) pass: answer per section, then reduce. |
| `on_cell` callback | **Push cells to the client** over WebSocket/SSE as they finish. The UI virtualises rows, so 100k cells render smoothly. |
| PDF text via pypdf | An ingestion pipeline that runs once per file hash: OCR, layout and table extraction, page and bbox mapping, dedup by content hash across the tenant. |
| verification on quotes | The same check, plus a confidence score and an "unverified" review queue for analysts. Optionally, a cheap verifier model for high-stakes columns. |

Further scale notes:
- **Fan-out math.** Throughput ≈ min(concurrency, RPM/60 × latency, TPM / tokens-per-call). With caching, uncached input per call falls a lot. On current models cache reads don't count toward the input-token limit, so caching raises *throughput* as well as cutting cost.
- **Shard by document.** All cells of one document should land on the same worker (or sticky route), so they share the warm prompt cache.
- **Version everything.** Matrix → column version → cell. An edited column creates a new version, and old cells stay readable for audit.
- **Observability.** Track per-cell latency, tokens, cache-hit rate, verification-failure rate, and not-found rate per column. A spike in not-found usually means a badly worded column.

## 6. Sources
- Hebbia, "Divide and Conquer: Hebbia's Multi-Agent Redesign": https://hebbia.com/blog/divide-and-conquer-hebbias-multi-agent-redesign
- Hebbia, "Maximizer: Hebbia's distributed system for high-scale LLM request scheduling": https://www.hebbia.com/blog/maximizer-hebbias-distributed-system-for-high-scale-llm-request-scheduling
- Hebbia, "The Hidden Economics of LLM Inference": https://www.hebbia.com/blog/the-hidden-economics-of-llm-inference
- Dynamic Business, Matrix launch: https://dynamicbusiness.com/ai-tools/hebbia-revolutionizes-ai-interface-meet-the-matrix.html
- Sacra on Hebbia: https://sacra.com/c/hebbia/
- Fortune on Model ML: https://fortune.com/2025/02/06/model-ml-funding-research-due-dilligence/
- Model ML product overview: https://llms.modelml.com/model-ml-product-and-capabilities
- Vaquill document matrix docs (category conventions): https://www.vaquill.ai/docs/guides/document-matrix
- Legora tabular review: https://support2.legora.com/features/tabular-review/what-is-tabular-review
