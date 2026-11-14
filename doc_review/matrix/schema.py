"""Data model for the Matrix: documents are rows, questions are columns,
and every cell is one grounded answer with its supporting quotes."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Literal

ColumnType = Literal["text", "number", "date", "boolean", "enum", "list"]
COLUMN_TYPES: tuple[str, ...] = ("text", "number", "date", "boolean", "enum", "list")

# Bump when prompts or the cell schema change, so stale cached cells are not reused.
ENGINE_VERSION = "matrix-v1"

_DEP_RE = re.compile(r"\{\{\s*(.+?)\s*\}\}")

TYPE_RULES: dict[str, str] = {
    "text": "a concise answer (one or two sentences at most)",
    "number": "a single number only, digits with an optional decimal point and "
    "minus sign, no currency symbols, units or thousands separators "
    "(state the unit in reasoning)",
    "date": "a single date in ISO format YYYY-MM-DD (use the first day of the "
    "month/year if only a month or year is given)",
    "boolean": "exactly 'yes' or 'no'",
    "enum": "exactly one of the allowed options, copied verbatim",
    "list": "items separated by ' ; ' (space, semicolon, space)",
}


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "column"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Column:
    """A question asked of every document.

    ``prompt`` may reference other columns of the same row with
    ``{{Column name}}``; those columns are computed first and their values are
    substituted in (Hebbia-style dependent columns).
    """

    name: str
    prompt: str
    type: ColumnType = "text"
    options: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return slugify(self.name)

    @property
    def depends_on(self) -> list[str]:
        return [slugify(n) for n in _DEP_RE.findall(self.prompt)]

    def fingerprint(self) -> str:
        """Identity of the question; renaming a column with the same id and
        prompt keeps its cached cells."""
        payload = json.dumps(
            [self.id, self.prompt, self.type, list(self.options)], sort_keys=True
        )
        return sha(payload)[:16]

    def render_prompt(self, row_values: dict[str, str]) -> str:
        def sub(m: re.Match) -> str:
            value = row_values.get(slugify(m.group(1)))
            return f"[{m.group(1)}: {value if value else 'not available'}]"

        return _DEP_RE.sub(sub, self.prompt)

    def format_rule(self) -> str:
        rule = TYPE_RULES[self.type]
        if self.type == "enum" and self.options:
            rule += f". Allowed options: {', '.join(self.options)}"
        return rule


CellStatus = Literal["found", "not_found", "error"]


@dataclass
class Cell:
    doc_id: str
    doc_name: str
    column_id: str
    status: CellStatus
    value: str = ""
    normalized: Any = None
    quotes: list[str] = field(default_factory=list)
    verified: bool | None = None  # every quote found in the source text?
    reasoning: str = ""
    source: Literal["live", "cache", "batch"] = "live"
    error: str = ""

    def display(self) -> str:
        if self.status == "error":
            return "⚠️ error"
        if self.status == "not_found":
            return "—"
        flag = "" if self.verified in (True, None) else " ⚠︎"
        return f"{self.value}{flag}"

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)

    @classmethod
    def from_json(cls, raw: str) -> "Cell":
        return cls(**json.loads(raw))


def normalize_value(column: Column, value: str) -> Any:
    """Coerce a model answer to a typed value so the column can be sorted,
    filtered and aggregated. Returns None when the value can't be coerced."""
    v = (value or "").strip()
    if not v:
        return None
    if column.type == "number":
        cleaned = re.sub(r"[^0-9.\-]", "", v.replace(",", ""))
        try:
            return float(cleaned)
        except ValueError:
            return None
    if column.type == "date":
        try:
            return date.fromisoformat(v[:10]).isoformat()
        except ValueError:
            return None
    if column.type == "boolean":
        low = v.lower()
        if low.startswith(("yes", "true")):
            return True
        if low.startswith(("no", "false")):
            return False
        return None
    if column.type == "enum":
        for opt in column.options:
            if opt.lower() == v.lower():
                return opt
        return None
    if column.type == "list":
        return [item.strip() for item in v.split(";") if item.strip()]
    return v


# JSON schema for a single extraction call. It is deliberately the SAME for
# every call (column specifics live in the prompt), so the request shape never
# changes between calls and the cached document prefix keeps hitting.
CELL_BATCH_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "cells": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "column_id": {"type": "string"},
                    "status": {"type": "string", "enum": ["found", "not_found"]},
                    "value": {"type": "string"},
                    "quotes": {"type": "array", "items": {"type": "string"}},
                    "reasoning": {"type": "string"},
                },
                "required": ["column_id", "status", "value", "quotes", "reasoning"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["cells"],
    "additionalProperties": False,
}
