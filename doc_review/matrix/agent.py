"""Answer questions over a filled matrix (the synthesis step).

Two steps, mirroring the "read matrix" sub-agent pattern: a cheap call first
picks the columns relevant to the question, then only those columns (with
values and verified-quote flags) are passed to the answering call. On a wide
matrix this keeps the prompt small and the answer focused.
"""

from __future__ import annotations

import json

import anthropic

from .engine import FALLBACK_BETA, FALLBACK_MODELS
from .schema import Column

MAX_TABLE_CHARS = 400_000

SELECT_SCHEMA = {
    "type": "object",
    "properties": {"column_ids": {"type": "array", "items": {"type": "string"}}},
    "required": ["column_ids"],
    "additionalProperties": False,
}


def _create(client: anthropic.Anthropic, model: str, **params):
    if model in FALLBACK_MODELS:
        return client.beta.messages.create(
            model=model, betas=[FALLBACK_BETA], fallbacks="default", **params
        )
    return client.messages.create(model=model, **params)


def _text(msg) -> str:
    if msg.stop_reason == "refusal":
        return "The model declined to answer this question."
    return "".join(b.text for b in msg.content if b.type == "text")


def ask_matrix(
    question: str,
    columns: list[Column],
    cells: dict,  # (doc_name, column_id) -> Cell
    doc_names: list[str],
    model: str,
    api_key: str | None = None,
) -> tuple[str, list[str]]:
    """Return (answer markdown, column ids used)."""
    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    catalog = "\n".join(f"- {c.id}: {c.name} — {c.prompt}" for c in columns)
    sel = _create(
        client, model,
        max_tokens=4000,
        output_config={"effort": "low",
                       "format": {"type": "json_schema", "schema": SELECT_SCHEMA}},
        messages=[{"role": "user", "content":
                   f"Matrix columns:\n{catalog}\n\nQuestion: {question}\n\n"
                   "Return the ids of the columns needed to answer the question "
                   "(all of them if unsure)."}],
    )
    valid = {c.id for c in columns}
    try:
        chosen = [c for c in json.loads(_text(sel)).get("column_ids", []) if c in valid]
    except json.JSONDecodeError:
        chosen = []
    chosen = chosen or [c.id for c in columns]
    names = {c.id: c.name for c in columns}

    rows = []
    for doc in doc_names:
        row = {"document": doc}
        for cid in chosen:
            cell = cells.get((doc, cid))
            if cell is None or cell.status == "error":
                row[names[cid]] = None
            elif cell.status == "not_found":
                row[names[cid]] = "not stated"
            else:
                row[names[cid]] = {"value": cell.value, "quote": (cell.quotes or [""])[0],
                                   "verified": cell.verified}
        rows.append(row)
    table = json.dumps(rows, ensure_ascii=False)
    truncated = len(table) > MAX_TABLE_CHARS
    table = table[:MAX_TABLE_CHARS]
    trunc_attr = ' truncated="true"' if truncated else ''

    msg = _create(
        client, model,
        max_tokens=16000,
        output_config={"effort": "medium"},
        system=(
            "You answer analysts' questions using a document review matrix. "
            "Each row is a document; each cell has a value, a supporting quote "
            "and whether that quote was verified against the source. Use only "
            "the matrix. Cite cells as [document · column]. Point out cells "
            "that are unverified, missing or 'not stated' when they matter."
        ),
        messages=[{"role": "user", "content":
                   f"<matrix{trunc_attr}>\n{table}\n</matrix>"
                   f"\n\nQuestion: {question}"}],
    )
    return _text(msg), chosen
