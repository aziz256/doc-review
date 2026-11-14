"""Ready-made column sets."""

from __future__ import annotations

from .schema import Column

TEMPLATES: dict[str, list[Column]] = {
    "Commercial contracts": [
        Column("Parties", "Who are the contracting parties?", "list"),
        Column("Effective date", "What is the effective date of the agreement?", "date"),
        Column("Initial term (months)", "How long is the initial term, in months?", "number"),
        Column("Auto-renewal", "Does the agreement renew automatically?", "boolean"),
        Column("Termination for convenience",
               "Can either party terminate for convenience, and on what notice?"),
        Column("Liability cap", "What is the limitation of liability cap?"),
        Column("Governing law", "Which jurisdiction's law governs the agreement?"),
        Column("Assignment", "Can the agreement be assigned without consent?", "boolean"),
        Column("Risk level",
               "Given the liability cap ({{Liability cap}}) and termination rights "
               "({{Termination for convenience}}), how risky is this contract for the "
               "customer?", "enum", ("Low", "Medium", "High")),
    ],
    "NDAs": [
        Column("Mutual", "Are the confidentiality obligations mutual?", "boolean"),
        Column("Term", "How long do confidentiality obligations last?"),
        Column("Standard exclusions",
               "Which standard exclusions from confidential information are present?", "list"),
        Column("Non-solicit", "Does the NDA contain a non-solicitation clause?", "boolean"),
        Column("Governing law", "Which jurisdiction's law governs the agreement?"),
    ],
    "Company financials": [
        Column("Company", "What is the name of the reporting company?"),
        Column("Period end", "What is the end date of the reporting period?", "date"),
        Column("Revenue", "What is total revenue for the period (in millions)?", "number"),
        Column("Net income", "What is net income for the period (in millions)?", "number"),
        Column("Net margin %",
               "Using revenue {{Revenue}} and net income {{Net income}}, what is the "
               "net margin in percent?", "number"),
        Column("Key risks", "What are the main risks disclosed?", "list"),
    ],
}
