"""Checklist review pipeline.

The checklist is evaluated one group per API call (focused attention catches
more issues than one call juggling every item), and calls share a
prompt-cached document prefix so parallel group calls don't re-pay the
document tokens. Results use structured output (Pydantic schema) so they
render as verdict cards in the UI instead of free text.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .ingestion import ReviewDocument
from .llm import SYSTEM_PROMPT


class EvidencePoint(BaseModel):
    note: str = Field(
        description="One specific point in one or two sentences: for a "
        "fail/unclear, one distinct problem (its own computation or "
        "reasoning if relevant); for a pass, one specific reason the "
        "requirement is satisfied. Never bundle multiple distinct problems "
        "into a single note with (1)/(2) numbering — give each its own "
        "EvidencePoint instead."
    )
    quote: str = Field(
        description="The verbatim excerpt that supports this specific "
        "point, copied character-for-character from the document text — "
        "same digits, punctuation, spacing, and casing. Never paraphrase, "
        "never add page/section prefixes, never include your own "
        "calculations. Under 250 characters. Use 'not found' only when no "
        "relevant document text exists for this point."
    )


class ChecklistFinding(BaseModel):
    item: str = Field(description="The checklist item, restated")
    status: Literal["pass", "fail", "unclear"]
    confidence: Literal["high", "medium", "low"] = Field(
        description="How confident you are in this verdict. Report doubtful "
        "findings with low confidence rather than omitting them."
    )
    evidence: list[EvidencePoint] = Field(
        default_factory=list,
        description="One entry per distinct point. A pass usually needs "
        "just one entry; a fail or unclear verdict with several separate "
        "problems needs one entry per problem — split them out rather than "
        "writing one paragraph that lists multiple issues. Empty list only "
        "when the document contains no relevant text at all.",
    )


class ChecklistReport(BaseModel):
    findings: list[ChecklistFinding]


def _doc_message(doc: ReviewDocument) -> HumanMessage:
    """The document block, marked as a prompt-cache breakpoint.

    This block is byte-identical across all group calls for the same
    document, so the first call writes the cache and the parallel remainder
    read it (the breakpoint also covers the system prompt before it).
    """
    note = " (truncated for length)" if doc.truncated else ""
    doc_block = (
        f'<document name="{doc.name}"{note}>\n{doc.analysis_text()}\n</document>'
    )
    return HumanMessage(
        content=[
            {
                "type": "text",
                "text": doc_block,
                "cache_control": {"type": "ephemeral"},
            }
        ]
    )


def review_group(
    llm, doc: ReviewDocument, group: str, items: list[str], context: str = ""
) -> ChecklistReport:
    """Evaluate one checklist group against the document in a single call.

    `context` is reviewer-provided domain knowledge (conventions, known
    caveats) that verdicts must take into account.
    """
    numbered = "\n".join(f"- {item}" for item in items)
    context_block = (
        "Reviewer-provided context — authoritative domain facts and "
        "conventions for this document. Apply them when judging every item; "
        "do not flag as an error anything this context explains:\n"
        f"<context>\n{context.strip()}\n</context>\n\n"
        if context.strip()
        else ""
    )
    instructions = context_block + (
        f"You are reviewing the document above against the checklist group "
        f"'{group}' ({len(items)} item(s)). For every item decide pass "
        "(requirement clearly satisfied), fail (clearly not satisfied or "
        "contradicted), or unclear (not addressed / ambiguous).\n\n"
        "Your goal is coverage: report every issue you notice, including "
        "ones you are uncertain about or consider minor — do not filter for "
        "importance or confidence; a downstream step handles that. Express "
        "doubt through the confidence field (high / medium / low) instead "
        "of dropping a finding. It is better to surface a doubtful issue "
        "with low confidence than to silently pass it.\n\n"
        "Return exactly one finding per checklist item, in the same order. "
        "If an item has several distinct problems, give each its own entry "
        "in that finding's evidence list instead of merging them into one "
        "sentence with (1)/(2) numbering — structure, don't narrate. Each "
        "evidence entry pairs a one-sentence note with the verbatim quote "
        "that supports it. Every finding needs evidence, passes included — "
        "for a pass, quote the text that satisfies the requirement. Leave "
        "evidence empty only when the document contains no relevant text "
        "at all.\n\n"
        f"Checklist — {group}:\n{numbered}"
    )
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        _doc_message(doc),
        HumanMessage(content=instructions),
    ]
    structured = llm.with_structured_output(ChecklistReport, method="json_schema")
    return structured.invoke(messages)
