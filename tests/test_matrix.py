"""Offline tests for the Matrix engine, using a fake Anthropic client."""

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

import pytest

from doc_review.ingestion import load_document
from doc_review.matrix import CellCache, Column, MatrixConfig, MatrixEngine, dependency_waves
from doc_review.matrix.engine import QuoteVerifier
from doc_review.matrix.schema import normalize_value

CONTRACT_A = (
    "MASTER SERVICES AGREEMENT. This Agreement is made between Acme Corp and Beta LLC. "
    "The effective date is 1 March 2024. The initial term is twenty-four (24) months. "
    "Liability is capped at fees paid in the prior twelve months. "
    "This Agreement is governed by the laws of the State of New York."
)
CONTRACT_B = (
    "SERVICES CONTRACT between Gamma Ltd and Delta plc. Effective date: 5 June 2023. "
    "Governed by the laws of England and Wales. No limitation of liability applies."
)


class FakeMessages:
    def __init__(self, log):
        self.log = log

    async def create(self, **params):
        self.log.append(params)
        content = params["messages"][0]["content"]
        doc_text, questions = content[0]["text"], content[1]["text"]
        cells = []
        for cid, question in re.findall(
            r'<column id="([^"]+)"[^>]*>\nQuestion: (.*?)\n', questions
        ):
            if cid == "governing_law":
                m = re.search(r"laws of ([^.]+)\.", doc_text)
                cells.append({"column_id": cid, "status": "found" if m else "not_found",
                              "value": m.group(1) if m else "",
                              "quotes": [m.group(0)] if m else [], "reasoning": "clause"})
            elif cid == "summary":
                # Dependent column: echoes the substituted value of governing_law.
                cells.append({"column_id": cid, "status": "found", "value": question,
                              "quotes": ["governed by the laws"], "reasoning": "dep"})
            elif cid == "liability_cap":
                cells.append({"column_id": cid, "status": "found", "value": "unlimited",
                              "quotes": ["a sentence that is not in the document at all"],
                              "reasoning": "hallucinated"})
            else:
                cells.append({"column_id": cid, "status": "not_found", "value": "",
                              "quotes": [], "reasoning": ""})
        usage = SimpleNamespace(input_tokens=100, output_tokens=50,
                                cache_creation_input_tokens=0, cache_read_input_tokens=0)
        return SimpleNamespace(stop_reason="end_turn", usage=usage,
                               content=[SimpleNamespace(type="text", text=json.dumps({"cells": cells}))])


class FakeClient:
    def __init__(self):
        self.log = []
        self.messages = FakeMessages(self.log)
        self.beta = SimpleNamespace(messages=self)

    # beta.messages.create(..., betas=..., fallbacks=...) lands here
    async def create(self, betas=None, fallbacks=None, **params):
        return await self.messages.create(**params)


@pytest.fixture
def docs():
    return [load_document("a.txt", CONTRACT_A.encode()), load_document("b.txt", CONTRACT_B.encode())]


def make_engine(client, **cfg):
    return MatrixEngine(MatrixConfig(**cfg), cache=CellCache(":memory:"), client=client)


COLUMNS = [
    Column("Governing law", "Which law governs?"),
    Column("Liability cap", "What is the liability cap?"),
    Column("Summary", "Governing law is {{Governing law}}."),
]


def test_dependency_waves_order_and_errors():
    waves = dependency_waves(COLUMNS)
    assert [c.id for c in waves[0]] == ["governing_law", "liability_cap"]
    assert [c.id for c in waves[1]] == ["summary"]
    with pytest.raises(ValueError):
        dependency_waves([Column("A", "{{B}}"), Column("B", "{{A}}")])
    with pytest.raises(ValueError):
        dependency_waves([Column("A", "{{Missing}}")])


def test_run_groups_caches_and_substitutes(docs):
    client = FakeClient()
    engine = make_engine(client, columns_per_call=6)
    res = asyncio.run(engine.run_async(docs, COLUMNS))

    # 2 docs x (1 group for wave 1 + 1 group for wave 2) = 4 calls for 6 cells.
    assert len(client.log) == 4
    assert res.cells[("a.txt", "governing_law")].value == "the State of New York"
    assert res.cells[("a.txt", "governing_law")].verified is True
    # Hallucinated quote is caught without an extra model call.
    assert res.cells[("a.txt", "liability_cap")].verified is False
    # Dependent column received the row's value.
    assert "the State of New York" in res.cells[("a.txt", "summary")].value
    assert "England and Wales" in res.cells[("b.txt", "summary")].value
    # The document block carries a cache breakpoint.
    assert client.log[0]["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}

    # Second run: everything served from the cell cache, zero calls.
    res2 = asyncio.run(engine.run_async(docs, COLUMNS))
    assert len(client.log) == 4
    assert res2.usage.cells_cached == 6

    # Adding one column computes only that column.
    asyncio.run(engine.run_async(docs, COLUMNS + [Column("Term", "What is the term?")]))
    assert len(client.log) == 6


def test_editing_a_column_recomputes_it_and_dependents_only(docs):
    client = FakeClient()
    engine = make_engine(client)
    asyncio.run(engine.run_async(docs, COLUMNS))
    n = len(client.log)
    edited = [Column("Governing law", "Which law governs this contract?")] + COLUMNS[1:]
    asyncio.run(engine.run_async(docs, edited))
    # governing_law changed -> recomputed (2 calls); summary's input value is
    # identical so its key is unchanged and it stays cached.
    assert len(client.log) == n + 2


def test_retrieval_mode_for_long_documents(docs):
    client = FakeClient()
    engine = make_engine(client, full_context_tokens=10)  # force retrieval mode
    asyncio.run(engine.run_async(docs[:1], COLUMNS[:1]))
    block = client.log[0]["messages"][0]["content"][0]
    assert 'mode="excerpts"' in block["text"] and "cache_control" not in block


def test_quote_verifier_tolerates_formatting():
    v = QuoteVerifier("The initial term is twenty-four\n(24) months, renewable.")
    assert v.verify(["initial term is twenty four (24) months"])
    assert not v.verify(["the term is five years and renewable annually"])


@pytest.mark.parametrize("ctype,raw,expected", [
    ("number", "$1,250.5", 1250.5),
    ("date", "2024-03-01", "2024-03-01"),
    ("boolean", "Yes", True),
    ("list", "a ; b ; c", ["a", "b", "c"]),
])
def test_normalize(ctype, raw, expected):
    assert normalize_value(Column("x", "q", ctype), raw) == expected
