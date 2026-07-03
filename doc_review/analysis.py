"""LangChain analysis pipelines: summary, extraction, risk flags, checklist,
consistency check (AutoCheck-style), and cross-document comparison.

Every pipeline uses structured output (Pydantic schemas) so results render as
tables/cards in the UI instead of free text.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .ingestion import ReviewDocument
from .llm import SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class KeyDataPoint(BaseModel):
    field: str = Field(description="Name of the data point, e.g. 'Effective date'")
    value: str = Field(description="The extracted value, verbatim where possible")
    source_quote: str = Field(
        description="Short exact quote from the document supporting the value"
    )


class DocumentOverview(BaseModel):
    doc_type: str = Field(description="Document type, e.g. 'Credit agreement'")
    summary: str = Field(description="3-6 sentence executive summary")
    parties: list[str] = Field(description="Parties/entities involved, if any")
    key_points: list[str] = Field(description="The most important takeaways")
    key_data: list[KeyDataPoint] = Field(
        description="Dates, amounts, rates, durations, jurisdictions, and other "
        "hard data points an analyst would extract"
    )


class RiskFlag(BaseModel):
    severity: Literal["high", "medium", "low"]
    category: str = Field(description="e.g. 'Termination', 'Liability', 'Financial'")
    title: str = Field(description="Short name for the issue")
    description: str = Field(description="Why this is a risk or red flag")
    source_quote: str = Field(description="Exact quote evidencing the risk")


class RiskReport(BaseModel):
    flags: list[RiskFlag]
    overall_assessment: str = Field(
        description="1-3 sentence overall risk read of the document"
    )


class ChecklistFinding(BaseModel):
    item: str = Field(description="The checklist item, restated")
    status: Literal["pass", "fail", "unclear"]
    evidence: str = Field(
        description="Exact quote(s) supporting the status, or 'not found'"
    )
    comment: str = Field(description="Brief analyst commentary")


class ChecklistReport(BaseModel):
    findings: list[ChecklistFinding]


class Inconsistency(BaseModel):
    severity: Literal["high", "medium", "low"]
    description: str = Field(description="What is inconsistent and why it matters")
    excerpts: list[str] = Field(
        description="The exact conflicting excerpts from the document(s)"
    )


class ConsistencyReport(BaseModel):
    inconsistencies: list[Inconsistency]
    checked_aspects: list[str] = Field(
        description="What was verified, e.g. 'totals vs line items', 'date ranges'"
    )


class ComparisonRow(BaseModel):
    topic: str = Field(description="The clause/metric/topic being compared")
    doc_a: str = Field(description="What document A says (or 'absent')")
    doc_b: str = Field(description="What document B says (or 'absent')")
    materiality: Literal["high", "medium", "low"]
    note: str = Field(description="Why the difference matters, if it does")


class ComparisonReport(BaseModel):
    rows: list[ComparisonRow]
    summary: str = Field(description="2-4 sentence summary of the key differences")


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------

def _run(llm, schema: type[BaseModel], instructions: str, doc_blocks: str):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{instructions}\n\n{documents}"),
        ]
    )
    chain = prompt | llm.with_structured_output(schema)
    return chain.invoke({"instructions": instructions, "documents": doc_blocks})


def _doc_block(doc: ReviewDocument) -> str:
    note = " (truncated for length)" if doc.truncated else ""
    return (
        f'<document name="{doc.name}"{note}>\n{doc.analysis_text()}\n</document>'
    )


def build_overview(llm, doc: ReviewDocument) -> DocumentOverview:
    return _run(
        llm,
        DocumentOverview,
        "Review the document below. Produce an executive overview: classify the "
        "document, summarize it, list the parties, the key takeaways, and "
        "extract every hard data point (dates, amounts, rates, durations, "
        "jurisdictions, thresholds) an analyst would want in a data grid.",
        _doc_block(doc),
    )


def find_risks(llm, doc: ReviewDocument, focus: str = "") -> RiskReport:
    focus_line = (
        f"Pay particular attention to: {focus}.\n" if focus.strip() else ""
    )
    return _run(
        llm,
        RiskReport,
        "Perform a red-flag review of the document below, as done in "
        "due diligence. Identify risky, unusual, one-sided, missing, or "
        f"ambiguous provisions and facts. {focus_line}"
        "For each flag give a severity, category, explanation, and an exact "
        "supporting quote. Report every genuine issue you find, including "
        "low-severity ones — do not filter for importance.",
        _doc_block(doc),
    )


def run_checklist(llm, doc: ReviewDocument, checklist: list[str]) -> ChecklistReport:
    items = "\n".join(f"- {item}" for item in checklist)
    return _run(
        llm,
        ChecklistReport,
        "Evaluate the document below against each checklist item. For every "
        "item decide pass (requirement clearly satisfied), fail (clearly not "
        "satisfied or contradicted), or unclear (not addressed / ambiguous), "
        "with exact quotes as evidence.\n\nChecklist:\n" + items,
        _doc_block(doc),
    )


def check_consistency(llm, docs: list[ReviewDocument]) -> ConsistencyReport:
    blocks = "\n\n".join(_doc_block(d) for d in docs)
    scope = "within the document" if len(docs) == 1 else "within and across the documents"
    return _run(
        llm,
        ConsistencyReport,
        f"Act as an automated verification pass ('AutoCheck'). Find factual and "
        f"numerical inconsistencies {scope} below: numbers that don't add up, "
        "totals that contradict line items, dates that conflict, names/defined "
        "terms used inconsistently, and statements that contradict each other. "
        "Quote the exact conflicting excerpts for each finding. Also report "
        "which aspects you checked. If everything is consistent, return an "
        "empty list of inconsistencies.",
        blocks,
    )


def compare_documents(
    llm, doc_a: ReviewDocument, doc_b: ReviewDocument
) -> ComparisonReport:
    blocks = (
        f'<document label="A" name="{doc_a.name}">\n{doc_a.analysis_text()}\n</document>\n\n'
        f'<document label="B" name="{doc_b.name}">\n{doc_b.analysis_text()}\n</document>'
    )
    return _run(
        llm,
        ComparisonReport,
        "Compare document A and document B clause-by-clause / topic-by-topic. "
        "Surface every material difference: terms present in one but not the "
        "other, changed values (amounts, dates, thresholds), and shifted "
        "obligations. Rate the materiality of each difference.",
        blocks,
    )
