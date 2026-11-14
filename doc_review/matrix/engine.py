"""Matrix execution engine.

Pipeline for a matrix of D documents x C columns:

1. **Plan.** Columns are ordered into dependency waves (a column that
   references ``{{Other column}}`` runs after it). For every (document,
   column) pair a content-addressed cache key is computed; cached cells are
   returned immediately and only misses are scheduled.
2. **Group.** Missing cells of one document are grouped into calls of up to
   ``columns_per_call`` columns. One call answers several questions about
   the same document, so the document is read once per group rather than
   once per cell.
3. **Context.** Documents that fit ``full_context_tokens`` are sent whole as
   a prompt-cached prefix: the first group for a document writes the cache,
   every further group (and every re-run within the cache TTL) reads it at a
   fraction of the price. Longer documents switch to retrieval mode: per
   group, BM25 picks the most relevant chunks for those questions.
4. **Execute.** Groups run concurrently on an asyncio pool, gated by a
   semaphore and a requests/tokens-per-minute limiter. Results stream back
   cell by cell through ``on_cell``.
5. **Verify.** Every quote the model returns is checked against the source
   text with no extra model call; a cell whose quotes can't be found is
   marked unverified rather than silently trusted.

``submit_batch`` / ``collect_batch`` run the same plan through the Message
Batches API at half price, for large overnight runs.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Iterable

import anthropic
from rank_bm25 import BM25Okapi

from ..ingestion import ReviewDocument
from .cache import CellCache, cell_key
from .ratelimit import RateLimiter
from .schema import CELL_BATCH_SCHEMA, Cell, Column, normalize_value, sha

MATRIX_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
DEFAULT_MATRIX_MODEL = "claude-opus-5-5"
# Server-side refusal fallback is available on these models (not on Haiku 5.5).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# $ per million tokens: input, output. Cache writes bill 1.25x input; cache
# reads 0.05x input on the 5.5 models. Batch API halves everything.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}

CHARS_PER_TOKEN = 4

MATRIX_SYSTEM = (
    "You fill in cells of a document review matrix used by financial and legal "
    "analysts. For each requested column you answer the question about the "
    "single document you are given.\n\n"
    "Rules:\n"
    "- Use only the document text. Never use outside knowledge or guess.\n"
    "- If the document does not answer the question, set status to "
    "'not_found' and value to ''.\n"
    "- Format each value exactly as the column's format rule says.\n"
    "- quotes: 1-3 short excerpts copied character-for-character from the "
    "document that support the value (empty only when not_found).\n"
    "- reasoning: one short sentence on how the value was derived (units, "
    "calculation, or which clause).\n"
    "- Return exactly one cell per requested column_id."
)


# ---------------------------------------------------------------------------
# Quote verification (no model call)
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


class QuoteVerifier:
    """Checks that returned quotes really occur in the document.

    Uses word 4-gram overlap so differences in whitespace, punctuation, line
    breaks or PDF hyphenation don't cause false alarms.
    """

    N = 4

    def __init__(self, text: str):
        words = _words(text)
        self.ngrams = {tuple(words[i : i + self.N]) for i in range(len(words) - self.N + 1)}
        self.wordset = set(words)

    def score(self, quote: str) -> float:
        words = _words(quote)
        if not words:
            return 0.0
        if len(words) < self.N:
            return sum(w in self.wordset for w in words) / len(words)
        grams = [tuple(words[i : i + self.N]) for i in range(len(words) - self.N + 1)]
        return sum(g in self.ngrams for g in grams) / len(grams)

    def verify(self, quotes: list[str], threshold: float = 0.8) -> bool:
        return bool(quotes) and all(self.score(q) >= threshold for q in quotes)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

def dependency_waves(columns: list[Column]) -> list[list[Column]]:
    """Topologically sort columns into waves; raises on unknown refs or cycles."""
    by_id = {c.id: c for c in columns}
    if len(by_id) != len(columns):
        raise ValueError("Column names must be unique.")
    for c in columns:
        for dep in c.depends_on:
            if dep not in by_id:
                raise ValueError(f"Column '{c.name}' references unknown column '{dep}'.")
            if dep == c.id:
                raise ValueError(f"Column '{c.name}' references itself.")
    remaining = dict(by_id)
    done: set[str] = set()
    waves: list[list[Column]] = []
    while remaining:
        wave = [c for c in remaining.values() if all(d in done for d in c.depends_on)]
        if not wave:
            raise ValueError("Column references form a cycle.")
        waves.append(wave)
        for c in wave:
            done.add(c.id)
            del remaining[c.id]
    return waves


@dataclass
class Row:
    doc: ReviewDocument
    doc_id: str
    verifier: QuoteVerifier
    bm25: BM25Okapi | None = None

    @classmethod
    def from_doc(cls, doc: ReviewDocument) -> "Row":
        return cls(doc=doc, doc_id=sha(doc.text)[:24], verifier=QuoteVerifier(doc.text))


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    cells_live: int = 0
    cells_cached: int = 0
    cells_failed: int = 0

    def add(self, u) -> None:
        self.calls += 1
        self.input_tokens += u.input_tokens or 0
        self.cache_write_tokens += getattr(u, "cache_creation_input_tokens", 0) or 0
        self.cache_read_tokens += getattr(u, "cache_read_input_tokens", 0) or 0
        self.output_tokens += u.output_tokens or 0

    def cost(self, model: str, batch: bool = False) -> float:
        p_in, p_out = PRICES.get(model, (4.0, 20.0))
        total = (
            self.input_tokens * p_in
            + self.cache_write_tokens * p_in * 1.25
            + self.cache_read_tokens * p_in * 0.05
            + self.output_tokens * p_out
        ) / 1e6
        return total * (0.5 if batch else 1.0)


@dataclass
class MatrixConfig:
    model: str = DEFAULT_MATRIX_MODEL
    effort: str = "low"  # extraction is high-volume and simple; raise for judgement-heavy columns
    columns_per_call: int = 6
    max_concurrency: int = 16
    full_context_tokens: int = 150_000  # beyond this, switch to retrieval mode
    retrieval_chunks_per_column: int = 4
    requests_per_minute: int = 1000
    input_tokens_per_minute: int = 2_000_000
    max_tokens: int = 16_000


@dataclass
class _Group:
    row: Row
    columns: list[Column]
    dep_values: dict[str, str]  # row values of columns this group depends on
    keys: dict[str, str]  # column_id -> cache key


@dataclass
class MatrixResult:
    cells: dict[tuple[str, str], Cell] = field(default_factory=dict)  # (doc_name, column_id)
    usage: Usage = field(default_factory=Usage)

    def value(self, doc_name: str, column_id: str) -> str:
        cell = self.cells.get((doc_name, column_id))
        return cell.value if cell and cell.status == "found" else ""


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class MatrixEngine:
    def __init__(
        self,
        config: MatrixConfig | None = None,
        cache: CellCache | None = None,
        api_key: str | None = None,
        client: anthropic.AsyncAnthropic | None = None,
    ):
        self.config = config or MatrixConfig()
        self.cache = cache or CellCache()
        self._api_key = api_key
        self._client = client

    @property
    def client(self) -> anthropic.AsyncAnthropic:
        # An async client is bound to the event loop it first ran on, and each
        # sync entry point below uses asyncio.run (a fresh loop), so a client
        # is created per run unless one was injected.
        if self._client is None:
            self._client = (anthropic.AsyncAnthropic(api_key=self._api_key)
                            if self._api_key else anthropic.AsyncAnthropic())
        return self._client

    def _sync(self, coro):
        injected = self._client is not None
        try:
            return asyncio.run(coro)
        finally:
            if not injected:
                self._client = None

    # -- prompt construction -------------------------------------------------
    def _context_block(self, group: _Group) -> tuple[dict, bool]:
        """Return (content block holding the document, is_full_document)."""
        doc = group.row.doc
        if len(doc.text) // CHARS_PER_TOKEN <= self.config.full_context_tokens:
            return (
                {
                    "type": "text",
                    "text": f'<document name="{doc.name}">\n{doc.text}\n</document>',
                    # Byte-identical for every group of this document -> cache hit.
                    "cache_control": {"type": "ephemeral"},
                },
                True,
            )
        row = group.row
        if row.bm25 is None:
            row.bm25 = BM25Okapi([_words(c) for c in doc.chunks] or [[""]])
        picked: set[int] = set()
        for col in group.columns:
            scores = row.bm25.get_scores(_words(col.name + " " + col.render_prompt(group.dep_values)))
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            picked.update(ranked[: self.config.retrieval_chunks_per_column])
        excerpts = "\n\n".join(
            f"<excerpt index=\"{i}\">\n{doc.chunks[i]}\n</excerpt>" for i in sorted(picked)
        )
        return (
            {
                "type": "text",
                "text": f'<document name="{doc.name}" mode="excerpts" '
                f'total_chunks="{len(doc.chunks)}">\n{excerpts}\n</document>',
            },
            False,
        )

    def _questions_block(self, group: _Group, full: bool) -> dict:
        lines = []
        for col in group.columns:
            lines.append(
                f'<column id="{col.id}" name="{col.name}">\n'
                f"Question: {col.render_prompt(group.dep_values)}\n"
                f"Format: {col.format_rule()}\n</column>"
            )
        note = "" if full else (
            "\nOnly the most relevant excerpts of a long document are shown. If "
            "they don't contain the answer, use not_found.\n"
        )
        return {
            "type": "text",
            "text": "Fill in these matrix columns for the document above."
            + note + "\n\n" + "\n\n".join(lines),
        }

    def _request_params(self, group: _Group) -> tuple[dict, int]:
        ctx, full = self._context_block(group)
        q = self._questions_block(group, full)
        est = (len(ctx["text"]) + len(q["text"]) + len(MATRIX_SYSTEM)) // CHARS_PER_TOKEN
        params = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "system": MATRIX_SYSTEM,
            "messages": [{"role": "user", "content": [ctx, q]}],
            "output_config": {
                "effort": self.config.effort,
                "format": {"type": "json_schema", "schema": CELL_BATCH_SCHEMA},
            },
        }
        return params, est

    # -- result parsing --------------------------------------------------------
    def _parse(self, group: _Group, message, source: str) -> list[Cell]:
        if message.stop_reason == "refusal":
            return self._fail(group, "model declined the request")
        if message.stop_reason == "max_tokens":
            return self._fail(group, "output truncated (max_tokens)")
        text = next((b.text for b in message.content if b.type == "text"), "")
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return self._fail(group, "invalid JSON from model")
        by_id = {c.get("column_id"): c for c in data.get("cells", [])}
        out = []
        for col in group.columns:
            raw = by_id.get(col.id)
            if raw is None:
                out.append(self._error_cell(group, col, "column missing from model output"))
                continue
            found = raw.get("status") == "found" and raw.get("value", "").strip() != ""
            quotes = [q for q in raw.get("quotes", []) if q.strip()]
            out.append(
                Cell(
                    doc_id=group.row.doc_id,
                    doc_name=group.row.doc.name,
                    column_id=col.id,
                    status="found" if found else "not_found",
                    value=raw.get("value", "").strip() if found else "",
                    normalized=normalize_value(col, raw.get("value", "")) if found else None,
                    quotes=quotes,
                    verified=group.row.verifier.verify(quotes) if found else None,
                    reasoning=raw.get("reasoning", ""),
                    source=source,
                )
            )
        return out

    def _error_cell(self, group: _Group, col: Column, msg: str) -> Cell:
        return Cell(
            doc_id=group.row.doc_id, doc_name=group.row.doc.name, column_id=col.id,
            status="error", error=msg,
        )

    def _fail(self, group: _Group, msg: str) -> list[Cell]:
        return [self._error_cell(group, c, msg) for c in group.columns]

    # -- planning ----------------------------------------------------------------
    def _plan_wave(
        self, wave: list[Column], rows: list[Row], result: MatrixResult, all_columns: list[Column]
    ) -> tuple[list[_Group], list[tuple[str, Cell]]]:
        """Return (groups to compute, cache hits) for one dependency wave."""
        by_id = {c.id: c for c in all_columns}
        wanted: list[tuple[Row, Column, dict[str, str], str]] = []
        for row in rows:
            for col in wave:
                deps = {d: result.value(row.doc.name, d) for d in col.depends_on if d in by_id}
                wanted.append((row, col, deps, cell_key(self.config.model, row.doc_id, col, deps)))

        hits = self.cache.get_many([w[3] for w in wanted])
        cached: list[tuple[str, Cell]] = []
        missing: dict[tuple[str, str], list[tuple[Column, str]]] = defaultdict(list)
        dep_ctx: dict[tuple[str, str], dict[str, str]] = {}
        row_by_id = {r.doc_id: r for r in rows}
        for row, col, deps, key in wanted:
            if key in hits:
                cell = hits[key]
                cell.source, cell.doc_name = "cache", row.doc.name
                cached.append((key, cell))
            else:
                # Group columns that share the same dependency context.
                gk = (row.doc_id, json.dumps(deps, sort_keys=True))
                missing[gk].append((col, key))
                dep_ctx[gk] = deps

        groups: list[_Group] = []
        size = max(1, self.config.columns_per_call)
        for gk, items in missing.items():
            for i in range(0, len(items), size):
                part = items[i : i + size]
                groups.append(
                    _Group(
                        row=row_by_id[gk[0]],
                        columns=[c for c, _ in part],
                        dep_values=dep_ctx[gk],
                        keys={c.id: k for c, k in part},
                    )
                )
        # Order so all groups of one document run back-to-back: the first
        # writes the prompt cache and the rest read it within its 5-min TTL.
        groups.sort(key=lambda g: g.row.doc_id)
        return groups, cached

    # -- live execution ----------------------------------------------------------
    async def _call(self, group: _Group, limiter: RateLimiter, sem: asyncio.Semaphore,
                    usage: Usage) -> tuple[_Group, list[Cell]]:
        return group, await self._call_inner(group, limiter, sem, usage)

    async def _call_inner(self, group: _Group, limiter: RateLimiter, sem: asyncio.Semaphore,
                          usage: Usage) -> list[Cell]:
        params, est = self._request_params(group)
        async with sem:
            await limiter.acquire(est)
            try:
                if self.config.model in FALLBACK_MODELS:
                    msg = await self.client.beta.messages.create(
                        **params, betas=[FALLBACK_BETA], fallbacks="default"
                    )
                else:
                    msg = await self.client.messages.create(**params)
            except anthropic.BadRequestError as e:
                return self._fail(group, f"bad request: {e.message}")
            except anthropic.AuthenticationError:
                raise
            except anthropic.RateLimitError:
                return self._fail(group, "rate limited after retries")
            except anthropic.APIStatusError as e:
                return self._fail(group, f"API error {e.status_code}")
            except anthropic.APIConnectionError:
                return self._fail(group, "network error")
        usage.add(msg.usage)
        limiter.settle(est, (msg.usage.input_tokens or 0)
                       + (getattr(msg.usage, "cache_creation_input_tokens", 0) or 0))
        return self._parse(group, msg, "live")

    async def run_async(
        self,
        docs: Iterable[ReviewDocument],
        columns: list[Column],
        on_cell: Callable[[Cell], None] | None = None,
    ) -> MatrixResult:
        rows = [Row.from_doc(d) for d in docs]
        result = MatrixResult()
        limiter = RateLimiter(self.config.requests_per_minute, self.config.input_tokens_per_minute)
        sem = asyncio.Semaphore(self.config.max_concurrency)

        def record(key: str | None, cell: Cell) -> None:
            result.cells[(cell.doc_name, cell.column_id)] = cell
            if cell.source == "cache":
                result.usage.cells_cached += 1
            elif cell.status == "error":
                result.usage.cells_failed += 1
            else:
                result.usage.cells_live += 1
            if key and cell.source != "cache":
                self.cache.put(key, cell)
            if on_cell:
                on_cell(cell)

        for wave in dependency_waves(columns):
            groups, cached = self._plan_wave(wave, rows, result, columns)
            for key, cell in cached:
                record(None, cell)
            tasks = [asyncio.create_task(self._call(g, limiter, sem, result.usage))
                     for g in groups]
            for fut in asyncio.as_completed(tasks):
                group, cells = await fut
                for cell in cells:
                    record(group.keys[cell.column_id], cell)
        return result

    def run(self, docs, columns, on_cell=None) -> MatrixResult:
        return self._sync(self.run_async(docs, columns, on_cell))

    # -- batch execution (50% cheaper, asynchronous) ----------------------------
    async def submit_batch_async(self, docs: Iterable[ReviewDocument], columns: list[Column]) -> str | None:
        """Submit the first not-yet-computed dependency wave as a Message Batch.

        Returns the batch id, or None if every cell is already cached.
        Dependent columns need their inputs first, so a matrix with N waves
        takes N batch rounds (submit -> collect -> submit ...).
        """
        rows = [Row.from_doc(d) for d in docs]
        result = MatrixResult()
        for wave in dependency_waves(columns):
            groups, cached = self._plan_wave(wave, rows, result, columns)
            for _, cell in cached:
                result.cells[(cell.doc_name, cell.column_id)] = cell
            if not groups:
                continue
            requests, payloads = [], {}
            for g in groups:
                params, _ = self._request_params(g)
                custom_id = sha(json.dumps(sorted(g.keys.values())))[:64]
                requests.append({"custom_id": custom_id, "params": params})
                payloads[custom_id] = {
                    "doc_name": g.row.doc.name,
                    "doc_id": g.row.doc_id,
                    "columns": [c.id for c in g.columns],
                    "dep_values": g.dep_values,
                    "keys": g.keys,
                }
            batch = await self.client.messages.batches.create(requests=requests)
            for cid, payload in payloads.items():
                self.cache.put_batch_request(cid, batch.id, payload)
            return batch.id
        return None

    async def collect_batch_async(
        self, batch_id: str, docs: Iterable[ReviewDocument], columns: list[Column]
    ) -> tuple[str, int]:
        """Store finished batch results in the cell cache.

        Returns (processing_status, cells_written). Call ``run`` afterwards to
        read the whole matrix from cache.
        """
        batch = await self.client.messages.batches.retrieve(batch_id)
        if batch.processing_status != "ended":
            return batch.processing_status, 0
        rows = {r.doc_id: r for r in (Row.from_doc(d) for d in docs)}
        cols = {c.id: c for c in columns}
        meta = self.cache.batch_requests(batch_id)
        written = 0
        async for item in await self.client.messages.batches.results(batch_id):
            payload = meta.get(item.custom_id)
            if not payload or item.result.type != "succeeded":
                continue
            row = rows.get(payload["doc_id"])
            if row is None or any(c not in cols for c in payload["columns"]):
                continue
            group = _Group(row=row, columns=[cols[c] for c in payload["columns"]],
                           dep_values=payload["dep_values"], keys=payload["keys"])
            for cell in self._parse(group, item.result.message, "batch"):
                self.cache.put(group.keys[cell.column_id], cell)
                written += cell.status != "error"
        return "ended", written

    def submit_batch(self, docs, columns):
        return self._sync(self.submit_batch_async(docs, columns))

    def collect_batch(self, batch_id, docs, columns):
        return self._sync(self.collect_batch_async(batch_id, docs, columns))
