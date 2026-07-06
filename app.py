"""Checklist Review — grade documents against a checklist with Claude.

Streamlit UI + LangChain. Upload PDF / DOCX / TXT documents and evaluate
them item-by-item against a built-in or custom checklist, with pass / fail /
unclear verdicts and exact supporting quotes.
"""

from __future__ import annotations

import difflib
import hashlib
import html
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from doc_review.analysis import ChecklistFinding, ChecklistReport, review_group
from doc_review.ingestion import load_document
from doc_review.llm import AVAILABLE_MODELS, DEFAULT_MODEL, get_llm

st.set_page_config(page_title="Checklist Review", page_icon="✓", layout="wide")

# Templates carry checklist groups plus optional reviewer context (domain
# facts the checker must take into account). In the editor, groups are
# written as [Group] header lines above their items.
LFL_CONTEXT = (
    "The raw indicator values in the performance table (e.g. NBI, OPEX for "
    "Q4-25 vs Q4-24) are NOT like-for-like: they include disposals and forex "
    "effects. The gap/variance figures and percentages ARE like-for-like "
    "(restated excluding disposals and forex). A raw year-on-year decline "
    "alongside a positive LFL variance is therefore not a contradiction or "
    "calculation error, and LFL variance percentages cannot be recomputed "
    "from the raw values shown — do not flag either as an issue."
)

CHECKLIST_TEMPLATES = {
    "Error & quality review": {
        "context": LFL_CONTEXT,
        "groups": {
        "Spelling & Grammar": [
            "Text is free of typos and misspellings",
            "Grammar is correct throughout (agreement, tense, punctuation)",
            "Spelling dialect is consistent (no mixed US/UK spellings)",
        ],
        "Page References": [
            "Every 'see page X' or cross-reference points to a target that exists",
            "Referenced sections, tables, and appendices match what they claim to show",
        ],
        "Logic & Consistency": [
            "No claims contradict each other",
            "Timelines and date sequences add up",
            "No statistic is implausible or too good to be true",
        ],
        "Formatting": [
            "Dates, currencies, and number formats are consistent throughout",
            "Bullets, brackets, and spacing are applied consistently",
        ],
        "Calculation Errors": [
            "Table totals equal the sum of their line items",
            "Derived subtotals and margins recompute correctly from their components",
            "Percentages and ratios are computed correctly from the underlying figures",
        ],
        "Numerical Consistency": [
            "The same figure is reported identically everywhere it appears",
            "Figures quoted in the narrative match the corresponding table values",
        ],
        "Narrative Analysis": [
            "What the text claims matches what the tables and charts show (direction and magnitude)",
            "Drivers cited in the narrative are supported by the data shown",
        ],
        "Quality Control": [
            "No placeholder text, TODOs, or draft artifacts remain",
            "No broken lists, missing values, or truncated sentences",
        ],
        },
    },
    "Quarterly performance report review": {
        "context": LFL_CONTEXT,
        "groups": {
        "Scope & Disclosure": [
            "Reporting period, entity/scope, and report date are clearly stated",
            "Like-for-like basis (restatement for disposals and forex) is explicitly disclosed wherever variance figures are quoted",
            "Non-recurring and exceptional items (settlements, impairments, one-off fees, provision releases) are identified and quantified",
        ],
        "Completeness": [
            "Headline P&L lines (NBI, OPEX, GOI, cost of risk, operating income, net income) are reported with prior-year, budget, and prior-quarter comparatives",
            "Efficiency and profitability ratios (C/I, RONE) are reported with comparatives",
            "Every business unit shown in the summary/heatmap is covered in the commentary",
        ],
        "Reconciliation": [
            "Variance figures in the commentary reconcile with the summary table (YoY, vs budget, and QoQ gaps)",
            "Business-unit contributions cited in the commentary are individually quantified and directionally consistent with the group movement",
        ],
        "Explanations": [
            "Budget shortfalls and overruns are explained with named drivers and amounts",
            "Cost of risk commentary explains overlay releases/additions and names the affected portfolios",
        ],
        },
    },
}


# User-created templates live next to the app and survive restarts.
USER_TEMPLATES_FILE = Path(__file__).parent / "checklist_templates.json"


def _normalize_template(value) -> dict:
    """Accept both the old format ({group: [items]}) and the new one
    ({"context": str, "groups": {...}})."""
    if isinstance(value, dict) and "groups" in value:
        return {"context": value.get("context", ""), "groups": value["groups"]}
    return {"context": "", "groups": value}


def load_user_templates() -> dict[str, dict]:
    try:
        data = json.loads(USER_TEMPLATES_FILE.read_text())
        if not isinstance(data, dict):
            return {}
        return {name: _normalize_template(value) for name, value in data.items()}
    except (OSError, ValueError):
        return {}


def save_user_templates(templates: dict[str, dict[str, list[str]]]) -> None:
    USER_TEMPLATES_FILE.write_text(
        json.dumps(templates, indent=2, ensure_ascii=False)
    )


# ---------------------------------------------------------------------------
# Run history — every review is persisted per document so runs made on
# different days can be compared (which findings disappeared, which are new).
# ---------------------------------------------------------------------------

HISTORY_FILE = Path(__file__).parent / "review_history.json"
MAX_RUNS_PER_DOC = 15


def load_history() -> dict[str, list[dict]]:
    try:
        data = json.loads(HISTORY_FILE.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_run(
    doc_name: str,
    doc_text: str,
    template: str,
    model: str,
    report: ChecklistReport,
    groups: list[str],
    duration_s: float,
) -> None:
    history = load_history()
    runs = history.setdefault(doc_name, [])
    runs.insert(
        0,
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "template": template,
            "model": model,
            "doc_hash": hashlib.sha1(doc_text.encode()).hexdigest()[:12],
            "duration_s": round(duration_s, 1),
            "groups": groups,
            "findings": [f.model_dump() for f in report.findings],
        },
    )
    history[doc_name] = runs[:MAX_RUNS_PER_DOC]
    HISTORY_FILE.write_text(json.dumps(history, indent=1, ensure_ascii=False))


def _migrate_finding(data: dict) -> dict:
    """Upgrade a finding saved under the old comment+quotes shape.

    Older history entries carry a single `comment` string and a flat
    `quotes` list instead of structured `evidence` points.
    """
    if "evidence" in data:
        return data
    data = dict(data)
    comment = data.pop("comment", "") or ""
    quotes = data.pop("quotes", None) or [""]
    data["evidence"] = [
        {"note": comment, "quote": q or "not found"} for q in quotes
    ]
    return data


def run_findings(run: dict) -> list[ChecklistFinding]:
    return [ChecklistFinding(**_migrate_finding(f)) for f in run["findings"]]


def run_label(run: dict) -> str:
    ts = run["timestamp"].replace("T", " ")
    return f"{ts} · {run.get('template', '?')} · {run.get('model', '?')}"


_BAD = ("fail", "unclear")


def _item_key(group: str, item: str) -> tuple[str, str]:
    return (group, re.sub(r"\s+", " ", item).strip().casefold())


def diff_runs(
    cur_pairs: list[tuple[str, ChecklistFinding]],
    base_pairs: list[tuple[str, ChecklistFinding]],
) -> tuple[dict[int, str], dict[str, int], list[str]]:
    """Compare the current run against a baseline run.

    Findings are matched by (group, item text). Returns a change label per
    current finding number (fixed / new / regressed / open), summary counts,
    and the previously-failing items that are no longer in the checklist.
    """
    base_map: dict[tuple[str, str], ChecklistFinding] = {}
    for group, finding in base_pairs:
        base_map.setdefault(_item_key(group, finding.item), finding)

    changes: dict[int, str] = {}
    counts = {"fixed": 0, "new": 0, "regressed": 0, "open": 0}
    for idx, (group, finding) in enumerate(cur_pairs, start=1):
        base = base_map.pop(_item_key(group, finding.item), None)
        bad_now = finding.status in _BAD
        if base is None:
            if bad_now:
                changes[idx] = "new"
                counts["new"] += 1
        elif base.status in _BAD and not bad_now:
            changes[idx] = "fixed"
            counts["fixed"] += 1
        elif base.status not in _BAD and bad_now:
            changes[idx] = "regressed"
            counts["regressed"] += 1
        elif bad_now:
            changes[idx] = "open"
            counts["open"] += 1
    removed = [
        f"{group}: {finding.item}"
        for (group, _), finding in (
            (key, f) for key, f in base_map.items() if f.status in _BAD
        )
    ]
    return changes, counts, removed


def entries_to_groups(entries: list[tuple[str, str]]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for group, item in entries:
        groups.setdefault(group, []).append(item)
    return groups


def template_text(groups: dict[str, list[str]]) -> str:
    lines: list[str] = []
    for group, items in groups.items():
        lines.append(f"[{group}]")
        lines.extend(f"- {item}" for item in items)
        lines.append("")
    return "\n".join(lines).strip()


def parse_checklist(text: str) -> list[tuple[str, str]]:
    """Parse editor text into (group, item) pairs.

    Lines like `[Group name]` start a group; other non-empty lines are items
    in the current group. Items before any header land in 'General'.
    """
    entries: list[tuple[str, str]] = []
    group = "General"
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.fullmatch(r"\[(.+)\]", line)
        if m:
            group = m.group(1).strip()
            continue
        entries.append((group, line.lstrip("- ").strip()))
    return entries

VERDICTS = {
    "pass": {"label": "Pass", "mark": "✓", "color": "#2F6B4F", "tint": "#E4EEE7"},
    "fail": {"label": "Fail", "mark": "✕", "color": "#8C2F39", "tint": "#F3E3E4"},
    "unclear": {"label": "Unclear", "mark": "?", "color": "#A8730E", "tint": "#F4EBD9"},
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Spectral:ital,wght@0,400;0,500;0,600;1,400;1,500&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

:root {
    --paper: #F6F3EC;
    --card: #FDFCF8;
    --ink: #23281F;
    --muted: #6E6A5E;
    --hairline: #D9D2C0;
    --accent: #2F6B4F;
}

.stApp { background: var(--paper); color: var(--ink); }
.stApp, .stApp p, .stApp label, .stApp li {
    font-family: 'IBM Plex Sans', sans-serif;
}
h1, h2, h3 { font-family: 'Spectral', serif !important; color: var(--ink) !important; }

section[data-testid="stSidebar"] {
    background: #EDE8DC;
    border-right: 1px solid var(--hairline);
}
section[data-testid="stSidebar"] h1 { font-size: 1.5rem !important; }

.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] {
    background: var(--ink);
    color: #F6F3EC;
    border: none;
    border-radius: 2px;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-size: 0.8rem;
    padding: 0.6rem 1.4rem;
}
.stButton button[kind="primary"]:hover { background: var(--accent); color: #fff; }

.cl-kicker {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.28em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.2rem;
}
.cl-title {
    font-family: 'Spectral', serif;
    font-size: 3rem;
    font-weight: 500;
    line-height: 1.05;
    margin: 0 0 0.4rem 0;
}
.cl-rule { border-top: 2px solid var(--ink); margin: 0.8rem 0 1.6rem 0; }

.cl-scorebox {
    background: var(--card);
    border: 1px solid var(--hairline);
    border-radius: 3px;
    padding: 1.3rem 1.5rem 1.5rem 1.5rem;
    margin: 0.4rem 0 1.4rem 0;
}
.cl-score-big {
    font-family: 'Spectral', serif;
    font-size: 2.6rem;
    font-weight: 600;
    line-height: 1;
}
.cl-score-big small {
    font-size: 1.3rem; font-weight: 400; color: var(--muted);
}
.cl-counts { display: flex; gap: 1.6rem; margin-top: 0.35rem; flex-wrap: wrap; }
.cl-count {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem; font-weight: 500;
    letter-spacing: 0.06em;
}
.cl-bar {
    display: flex; height: 10px; border-radius: 2px; overflow: hidden;
    margin-top: 1rem; border: 1px solid var(--hairline);
}
.cl-bar div { height: 100%; }

.cl-card {
    background: var(--card);
    border: 1px solid var(--hairline);
    border-left: 4px solid var(--muted);
    border-radius: 3px;
    padding: 1.05rem 1.3rem 1.1rem 1.3rem;
    margin-bottom: 0.85rem;
}
.cl-card-head { display: flex; align-items: baseline; gap: 0.8rem; }
.cl-chip {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem; font-weight: 600;
    letter-spacing: 0.14em; text-transform: uppercase;
    padding: 0.18rem 0.55rem; border-radius: 2px;
    white-space: nowrap;
}
.cl-num {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem; color: var(--muted);
}
.cl-item {
    font-family: 'Spectral', serif;
    font-size: 1.12rem; font-weight: 600; line-height: 1.35;
}
.cl-right {
    margin-left: auto; display: flex; gap: 0.5rem; align-items: baseline;
}
.cl-conf {
    white-space: nowrap;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.66rem; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--muted);
}
.cl-delta {
    white-space: nowrap;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.62rem; font-weight: 600;
    letter-spacing: 0.1em; text-transform: uppercase;
    padding: 0.14rem 0.5rem; border-radius: 2px;
    border: 1px solid;
}
.cl-diff-note {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem; color: var(--muted); margin-top: 0.6rem;
}
.cl-comment { margin: 0.5rem 0 0 0; font-size: 0.92rem; line-height: 1.55; }
.cl-evidence {
    margin-top: 0.45rem; padding: 0.55rem 0.9rem;
    border-left: 3px solid var(--hairline);
    background: rgba(0,0,0,0.025);
    font-family: 'Spectral', serif;
    font-style: italic; font-size: 0.95rem; line-height: 1.5;
    color: #43402F;
}
.cl-point + .cl-point {
    margin-top: 0.85rem; padding-top: 0.75rem;
    border-top: 1px dashed var(--hairline);
}
.cl-point-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.62rem; font-weight: 600;
    letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--muted);
}
.cl-empty {
    background: var(--card); border: 1px dashed var(--hairline);
    border-radius: 3px; padding: 2.2rem; text-align: center;
    color: var(--muted); font-size: 0.95rem;
}

.cl-group {
    display: flex; align-items: baseline; justify-content: space-between;
    border-bottom: 1px solid var(--ink);
    margin: 1.3rem 0 0.75rem 0; padding-bottom: 0.3rem;
}
.cl-group .g-name {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.74rem; font-weight: 600;
    letter-spacing: 0.22em; text-transform: uppercase;
}
.cl-group .g-counts {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem; font-weight: 500; letter-spacing: 0.05em;
}
.cl-cats { margin-top: 0.9rem; display: flex; flex-wrap: wrap; gap: 0.45rem; }
.cl-cat {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem; font-weight: 500; letter-spacing: 0.04em;
    border: 1px solid var(--hairline); border-radius: 2px;
    padding: 0.16rem 0.55rem; background: rgba(0,0,0,0.02);
}

div.stButton:has(button[kind="secondary"]) { margin-top: -0.45rem; }
.stButton button[kind="secondary"] {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.06em;
    border: 1px solid var(--hairline);
    background: transparent;
    color: var(--muted);
    border-radius: 2px;
    padding: 0.15rem 0.75rem;
}
.stButton button[kind="secondary"]:hover {
    border-color: var(--ink); color: var(--ink); background: transparent;
}

/* Quiet light styling for non-primary controls (popover trigger, delete,
   download) — explicit colors so the browser/base theme can't darken them */
div[data-testid="stPopover"] > button,
button[data-testid="stPopoverButton"],
.stDownloadButton button {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.06em;
    border: 1px solid var(--hairline);
    background: var(--card);
    color: var(--muted);
    border-radius: 2px;
}
div[data-testid="stPopover"] > button:hover,
button[data-testid="stPopoverButton"]:hover,
.stDownloadButton button:hover {
    border-color: var(--ink); color: var(--ink); background: var(--card);
}
div[data-testid="stPopoverBody"] {
    background: var(--card);
    border: 1px solid var(--hairline);
    border-radius: 3px;
}
div[data-testid="stPopoverBody"] .stButton button[kind="primary"] {
    padding: 0.4rem 1rem; font-size: 0.72rem;
}
/* Toolbar delete button should not inherit the locate-button pull-up */
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stPopover"])
  div.stButton:has(button[kind="secondary"]) { margin-top: 0; }

/* Pin the document viewer column in place so it stays visible while the
   findings column (its sibling) scrolls independently. */
div[data-testid="stHorizontalBlock"]:has(iframe) { align-items: flex-start; }
div[data-testid="stColumn"]:has(iframe) {
    position: sticky;
    top: 1rem;
    align-self: flex-start;
}
</style>
"""


def init_state() -> None:
    st.session_state.setdefault("documents", {})  # name -> ReviewDocument
    st.session_state.setdefault("locate", None)   # {"doc": name, "idx": n}


def make_llm():
    return get_llm(
        api_key=st.session_state.get("api_key") or None,
        model=st.session_state.get("model", DEFAULT_MODEL),
    )


def sidebar() -> None:
    with st.sidebar:
        st.title("✓ Checklist Review")
        st.caption("Grade documents against a checklist with Claude")

        st.text_input(
            "Anthropic API key",
            type="password",
            key="api_key",
            help="Leave blank to use the ANTHROPIC_API_KEY environment variable.",
            placeholder="sk-ant-…" if not os.environ.get("ANTHROPIC_API_KEY")
            else "using ANTHROPIC_API_KEY from env",
        )
        st.selectbox(
            "Model",
            AVAILABLE_MODELS,
            index=AVAILABLE_MODELS.index(DEFAULT_MODEL),
            key="model",
        )

        st.divider()
        uploads = st.file_uploader(
            "Documents (PDF, DOCX, TXT, MD)",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
        )
        if st.button("Process documents", type="primary", use_container_width=True):
            if not uploads:
                st.warning("Choose at least one file first.")
            else:
                with st.spinner("Parsing documents…"):
                    for f in uploads:
                        doc = load_document(f.name, f.getvalue())
                        if not doc.text:
                            st.warning(f"{f.name}: no extractable text, skipped.")
                            continue
                        st.session_state["documents"][f.name] = doc
                st.success(f"{len(st.session_state['documents'])} document(s) ready.")

        if st.session_state["documents"]:
            st.divider()
            st.subheader("Loaded documents")
            for name, doc in list(st.session_state["documents"].items()):
                cols = st.columns([5, 1])
                cols[0].markdown(
                    f"**{name}**  \n{doc.n_chars:,} chars"
                    + (" · ⚠️ truncated" if doc.truncated else "")
                )
                if cols[1].button("✕", key=f"rm-{name}", help="Remove"):
                    del st.session_state["documents"][name]
                    st.rerun()


# ---------------------------------------------------------------------------
# Evidence location — map model quotes back to exact offsets in the document
# ---------------------------------------------------------------------------

def _normalize(s: str) -> tuple[str, list[int]]:
    """Lowercase, unify quotes/dashes, collapse whitespace.

    Returns the normalized string plus a map from each normalized index back
    to the original index, so matches can be projected onto the raw text.
    """
    out: list[str] = []
    idx_map: list[int] = []
    prev_space = False
    for i, ch in enumerate(s):
        if ch in "“”«»":
            ch = '"'
        elif ch in "‘’":
            ch = "'"
        elif ch in "–—":
            ch = "-"
        if ch.isspace():
            if prev_space or not out:
                continue
            ch = " "
            prev_space = True
        else:
            prev_space = False
        out.append(ch.lower())
        idx_map.append(i)
    return "".join(out), idx_map


# difflib fallback is O(len(doc) * len(quote)); skip it on huge documents.
MAX_FUZZY_DOC_CHARS = 300_000


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def find_quote_spans(text: str, quotes: list[str]) -> list[tuple[int, int]]:
    """Locate verbatim quotes in the document text.

    Quotes may still differ from the source in whitespace or typography (and
    a quote may contain fragments joined by ellipses), so matching is done on
    normalized text with a longest-common-substring fallback.
    """
    doc_norm, idx_map = _normalize(text)
    if not doc_norm:
        return []

    spans: list[tuple[int, int]] = []
    for quote in quotes:
        if not quote.strip() or quote.strip().lower() == "not found":
            continue
        for part in re.split(r"\.\.\.|…|\[…\]|\n", quote):
            part_norm, _ = _normalize(part)
            part_norm = part_norm.strip(" \"'")
            if len(part_norm) < 5:
                continue
            j = doc_norm.find(part_norm)
            if j >= 0:
                spans.append((idx_map[j], idx_map[j + len(part_norm) - 1] + 1))
            elif len(doc_norm) <= MAX_FUZZY_DOC_CHARS:
                m = difflib.SequenceMatcher(
                    None, doc_norm, part_norm, autojunk=False
                ).find_longest_match(0, len(doc_norm), 0, len(part_norm))
                if m.size >= max(12, int(len(part_norm) * 0.4)):
                    spans.append((idx_map[m.a], idx_map[m.a + m.size - 1] + 1))

    return _merge_spans(spans)


def viewer_html(text: str, located, active_idx: int | None) -> str:
    """Render the document with evidence highlights as a standalone HTML page.

    `located` is a list of (finding_number, status, spans). Every span
    belonging to the active finding gets its own anchor (active-0, active-1,
    …) so prev/next controls can step through all of its located passages,
    not just the first.
    """
    active_entries: list[tuple[int, int, int, str]] = []
    other_entries: list[tuple[int, int, int, str]] = []
    for num, status, spans in located:
        bucket = active_entries if num == active_idx else other_entries
        for start, end in spans:
            bucket.append((start, end, num, status))

    # Findings often quote the same passages, so overlaps are resolved by
    # priority: the finding being located keeps every one of its spans, and
    # the rest fill in around them first-come.
    flat: list[tuple[int, int, int, str]] = []
    for entry in sorted(active_entries) + sorted(other_entries):
        start, end = entry[0], entry[1]
        if not any(start < e and end > s for s, e, _, _ in flat):
            flat.append(entry)
    flat.sort()

    pieces: list[str] = []
    pos = 0
    active_total = 0
    for start, end, num, status in flat:
        v = VERDICTS[status]
        pieces.append(html.escape(text[pos:start]))
        is_active = num == active_idx
        anchor = ""
        if is_active:
            anchor = f' id="active-{active_total}"'
            active_total += 1
        cls = ' class="active"' if is_active else ""
        pieces.append(
            f'<mark{anchor}{cls} style="background:{v["tint"]};" '
            f'title="Finding {num:02d} — {v["label"]}">'
            f"{html.escape(text[start:end])}"
            f"<sup>{num:02d}</sup></mark>"
        )
        pos = end
    pieces.append(html.escape(text[pos:]))

    if active_idx is not None:
        head_label = f"Locating finding {active_idx:02d}"
        nav_html = (
            '<span class="nav">'
            '<button id="prevBtn" onclick="gotoPassage(-1)">‹</button>'
            '<span id="passageLabel"></span>'
            '<button id="nextBtn" onclick="gotoPassage(1)">›</button>'
            "</span>"
            if active_total > 1
            else ""
        )
    else:
        head_label = f"{len(flat)} evidence passage(s) highlighted"
        nav_html = ""

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&display=swap');
body {{ margin: 0; background: #FDFCF8; }}
.head {{
  position: sticky; top: 0; background: #EDE8DC;
  border-bottom: 1px solid #D9D2C0; padding: 0.55rem 1.3rem;
  font-family: 'IBM Plex Mono', monospace; font-size: 0.66rem;
  font-weight: 600; letter-spacing: 0.22em; text-transform: uppercase;
  color: #6E6A5E;
  display: flex; align-items: center; justify-content: space-between;
}}
.nav {{ display: flex; align-items: center; gap: 0.3rem; }}
.nav button {{
  font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem;
  letter-spacing: normal; text-transform: none; cursor: pointer;
  background: transparent; border: 1px solid #D9D2C0; border-radius: 2px;
  color: #6E6A5E; padding: 0.05rem 0.55rem; line-height: 1.4;
}}
.nav button:hover {{ border-color: #23281F; color: #23281F; }}
#passageLabel {{ font-size: 0.66rem; letter-spacing: 0.08em; min-width: 3.2em; text-align: center; }}
.doc {{
  font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem;
  line-height: 1.65; white-space: pre-wrap; word-break: break-word;
  color: #23281F; padding: 1.1rem 1.3rem 2rem 1.3rem;
}}
mark {{ border-radius: 2px; padding: 0 2px; color: inherit; }}
mark sup {{ font-size: 0.58rem; opacity: 0.75; padding-left: 2px; }}
mark.active {{
  background: #FFDE59 !important;
  color: #23281F !important;
  outline: 2px solid #23281F;
  font-weight: 600;
  animation: locate-pulse 0.9s ease-in-out 3;
}}
@keyframes locate-pulse {{
  50% {{ outline-color: transparent; background: #FFF3BF !important; }}
}}
</style></head>
<body>
<div class="head"><span>{html.escape(head_label)}</span>{nav_html}</div>
<div class="doc">{"".join(pieces)}</div>
<script>
  var total = {active_total};
  var cur = 0;
  function updateLabel() {{
    var el = document.getElementById("passageLabel");
    if (el) el.textContent = total ? (cur + 1) + " / " + total : "";
  }}
  function gotoPassage(delta) {{
    if (!total) return;
    cur = (cur + delta + total) % total;
    var el = document.getElementById("active-" + cur);
    if (el) el.scrollIntoView({{block: "center"}});
    updateLabel();
  }}
  if (total) {{
    document.getElementById("active-0").scrollIntoView({{block: "center"}});
    updateLabel();
  }}
</script>
</body></html>"""


def report_markdown(doc_name: str, report: ChecklistReport, groups: list[str]) -> str:
    lines = [f"# Checklist review — {doc_name}", ""]
    passed = sum(1 for f in report.findings if f.status == "pass")
    lines.append(f"**Result: {passed} / {len(report.findings)} passed**")
    lines.append("")
    current_group = None
    for i, (f, group) in enumerate(zip(report.findings, groups), start=1):
        if group != current_group:
            lines += [f"## {group}", ""]
            current_group = group
        conf = getattr(f, "confidence", None)
        conf_note = f" (confidence: {conf})" if conf else ""
        lines += [f"### {i}. [{f.status.upper()}]{conf_note} {f.item}", ""]
        if f.evidence:
            for e in f.evidence:
                lines += [f"- {e.note}", f"  > {e.quote}", ""]
        else:
            lines += ["_No details provided._", ""]
    return "\n".join(lines)


def render_score(report: ChecklistReport, groups: list[str]) -> None:
    total = len(report.findings)
    counts = {s: sum(1 for f in report.findings if f.status == s) for s in VERDICTS}
    segments = "".join(
        f'<div style="width:{100 * counts[s] / total:.2f}%;'
        f'background:{v["color"]}"></div>'
        for s, v in VERDICTS.items()
        if counts[s]
    )
    count_spans = "".join(
        f'<span class="cl-count" style="color:{v["color"]}">'
        f'{v["mark"]} {counts[s]} {v["label"].upper()}</span>'
        for s, v in VERDICTS.items()
    )
    cat_spans = ""
    for group in dict.fromkeys(groups):
        members = [f for f, g in zip(report.findings, groups) if g == group]
        passed = sum(1 for f in members if f.status == "pass")
        worst = (
            "pass"
            if passed == len(members)
            else ("fail" if any(f.status == "fail" for f in members) else "unclear")
        )
        cat_spans += (
            f'<span class="cl-cat" style="color:{VERDICTS[worst]["color"]}">'
            f"{html.escape(group)} {passed}/{len(members)}</span>"
        )
    st.markdown(
        f"""
        <div class="cl-scorebox">
          <div class="cl-kicker">Review verdict</div>
          <div class="cl-score-big">{counts["pass"]}<small> / {total} passed</small></div>
          <div class="cl-counts">{count_spans}</div>
          <div class="cl-bar">{segments}</div>
          <div class="cl-cats">{cat_spans}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


DELTA_STYLES = {
    "fixed": ("✓ fixed", "#2F6B4F", "#E4EEE7"),
    "new": ("● new", "#8C2F39", "#F3E3E4"),
    "regressed": ("▲ regressed", "#8C2F39", "#F3E3E4"),
    "open": ("↻ still open", "#A8730E", "#F4EBD9"),
}


def render_finding(index: int, finding, change: str | None = None) -> None:
    v = VERDICTS[finding.status]
    points = finding.evidence
    multi = len(points) > 1
    point_blocks = []
    for n, e in enumerate(points, start=1):
        quote = e.quote.strip()
        has_quote = quote and quote.lower() != "not found"
        label_html = (
            f'<div class="cl-point-label">Point {n} of {len(points)}</div>'
            if multi
            else ""
        )
        quote_html = (
            f'<div class="cl-evidence">“{html.escape(quote)}”</div>'
            if has_quote
            else '<div class="cl-evidence">No supporting text found in the document.</div>'
        )
        point_blocks.append(
            f'<div class="cl-point">{label_html}'
            f'<p class="cl-comment">{html.escape(e.note)}</p>'
            f"{quote_html}</div>"
        )
    evidence_html = (
        "".join(point_blocks)
        if point_blocks
        else '<p class="cl-comment">No details provided.</p>'
    )
    confidence = getattr(finding, "confidence", None)
    conf_html = (
        f'<span class="cl-conf">{html.escape(confidence)} confidence</span>'
        if confidence
        else ""
    )
    delta_html = ""
    if change in DELTA_STYLES:
        label, color, tint = DELTA_STYLES[change]
        delta_html = (
            f'<span class="cl-delta" '
            f'style="color:{color};background:{tint};border-color:{color}">'
            f"{label}</span>"
        )
    st.markdown(
        f"""
        <div class="cl-card" style="border-left-color:{v["color"]}">
          <div class="cl-card-head">
            <span class="cl-chip" style="background:{v["tint"]};color:{v["color"]}">
              {v["mark"]} {v["label"]}
            </span>
            <span class="cl-num">{index:02d}</span>
            <span class="cl-item">{html.escape(finding.item)}</span>
            <span class="cl-right">{delta_html}{conf_html}</span>
          </div>
          {evidence_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    sidebar()

    st.markdown('<div class="cl-kicker">Document review</div>', unsafe_allow_html=True)
    st.markdown('<div class="cl-title">Checklist</div>', unsafe_allow_html=True)
    st.markdown(
        "Evaluate a document item-by-item — pass / fail / unclear verdicts, "
        "each backed by an exact quote."
    )
    st.markdown('<div class="cl-rule"></div>', unsafe_allow_html=True)

    docs = st.session_state["documents"]
    if not docs:
        st.markdown(
            '<div class="cl-empty">Upload and process documents in the sidebar '
            "to get started.</div>",
            unsafe_allow_html=True,
        )
        return

    user_templates = load_user_templates()
    all_templates = {**CHECKLIST_TEMPLATES, **user_templates}

    # Apply a template selection staged by save/delete on the previous run —
    # a widget's key can only be written before the widget is instantiated.
    pending = st.session_state.pop("pending-tpl", None)
    if pending and (pending == "Custom" or pending in all_templates):
        st.session_state["check-tpl"] = pending

    left, right = st.columns(2)
    name = left.selectbox("Document", list(docs), key="check-doc")
    template = right.selectbox(
        "Checklist template", ["Custom"] + list(all_templates), key="check-tpl"
    )
    default_items = (
        template_text(all_templates[template]["groups"])
        if template != "Custom"
        else ""
    )
    default_context = (
        all_templates[template]["context"] if template != "Custom" else ""
    )
    items_text = st.text_area(
        "Checklist — group headers as [Group], one item per line",
        value=default_items, height=220,
        key=f"check-items-{template}",
        placeholder="[Calculation Errors]\n- Table totals equal the sum of their line items\n\n[Formatting]\n- Dates and currencies are formatted consistently",
    )
    context_text = st.text_area(
        "Context for the checker (optional) — domain facts, conventions, and "
        "known caveats the verdicts must take into account",
        value=default_context, height=110,
        key=f"check-context-{template}",
        placeholder="e.g. Raw table values are not like-for-like; the variance "
        "percentages are LFL (restated for disposals and forex), so a raw "
        "decline with a positive LFL variance is not a contradiction.",
    )

    run_col, save_col, del_col, cmp_col = st.columns(
        [2.8, 2.6, 2.6, 2.0], vertical_alignment="center"
    )
    compare_on = cmp_col.toggle(
        "Compare runs",
        key="compare-runs",
        value=True,
        help="Compare the results against a previous run of this document. "
        "Turn off for a plain checklist review.",
    )
    run_clicked = run_col.button(
        "Run checklist review", type="primary", key="check-run"
    )

    with save_col.popover("＋ Save as template"):
        tpl_name = st.text_input(
            "Template name",
            value=template if template != "Custom" else "",
            key="tpl-name",
        )
        if st.button("Save template", type="primary", key="tpl-save"):
            entries = parse_checklist(items_text)
            clean = tpl_name.strip()
            if not clean or clean.lower() == "custom":
                st.warning("Give the template a name.")
            elif not entries:
                st.warning("Add at least one checklist item first.")
            else:
                user_templates[clean] = {
                    "context": context_text.strip(),
                    "groups": entries_to_groups(entries),
                }
                save_user_templates(user_templates)
                st.session_state["pending-tpl"] = clean
                st.session_state.pop(f"check-items-{clean}", None)
                st.session_state.pop(f"check-context-{clean}", None)
                st.rerun()

    if template in user_templates:
        if del_col.button("✕ Delete this template", key="tpl-delete"):
            del user_templates[template]
            save_user_templates(user_templates)
            st.session_state["pending-tpl"] = "Custom"
            st.rerun()

    if run_clicked:
        entries = parse_checklist(items_text)
        if not entries:
            st.warning("Add at least one checklist item.")
        else:
            group_items = entries_to_groups(entries)
            group_names = list(group_items)
            llm = make_llm()
            doc = docs[name]
            results: dict[str, ChecklistReport] = {}
            errors: dict[str, str] = {}
            started = time.monotonic()

            with st.status(
                f"Reviewing {len(group_names)} group(s) in parallel…",
                expanded=True,
            ) as status:
                def run_one(group: str) -> ChecklistReport:
                    return review_group(
                        llm, doc, group, group_items[group],
                        context=context_text.strip(),
                    )

                # First group alone: it writes the document prompt-cache
                # entry that the parallel remainder then reads.
                first = group_names[0]
                try:
                    results[first] = run_one(first)
                    st.write(f"✓ {first} — {len(results[first].findings)} checked")
                except Exception as exc:  # noqa: BLE001
                    errors[first] = str(exc)
                    st.write(f"✕ {first} — failed")

                rest = group_names[1:]
                if rest:
                    with ThreadPoolExecutor(max_workers=8) as pool:
                        futures = {pool.submit(run_one, g): g for g in rest}
                        for future in as_completed(futures):
                            g = futures[future]
                            try:
                                results[g] = future.result()
                                st.write(
                                    f"✓ {g} — {len(results[g].findings)} checked"
                                )
                            except Exception as exc:  # noqa: BLE001
                                errors[g] = str(exc)
                                st.write(f"✕ {g} — failed")

                elapsed = time.monotonic() - started
                status.update(
                    label=f"Review complete in {elapsed:.0f}s",
                    state="error" if errors else "complete",
                    expanded=False,
                )

            if errors:
                st.warning(
                    "Some groups failed and are missing from the results: "
                    + ", ".join(f"{g} ({msg[:80]})" for g, msg in errors.items())
                )

            if results:
                findings, groups = [], []
                for g in group_names:
                    if g in results:
                        findings.extend(results[g].findings)
                        groups.extend([g] * len(results[g].findings))
                save_run(
                    doc_name=name,
                    doc_text=doc.text,
                    template=template,
                    model=st.session_state.get("model", DEFAULT_MODEL),
                    report=ChecklistReport(findings=findings),
                    groups=groups,
                    duration_s=elapsed,
                )
                # Point the run picker at the run that just finished.
                st.session_state.pop(f"run-sel-{name}", None)
                st.session_state.pop(f"base-sel-{name}", None)

    runs = load_history().get(name, [])
    if not runs:
        return

    # Run picker + comparison baseline (defaults: latest run vs the previous)
    if compare_on and len(runs) > 1:
        pick_col, base_col = st.columns(2)
        labels = {i: run_label(r) for i, r in enumerate(runs)}
        sel = pick_col.selectbox(
            "Run",
            list(labels),
            format_func=lambda i: labels[i] + ("  (latest)" if i == 0 else ""),
            key=f"run-sel-{name}",
        )
        base_options = [i for i in labels if i != sel]
        default_base = next((i for i in base_options if i > sel), None)
        base = base_col.selectbox(
            "Compare with",
            [None] + base_options,
            index=1 + base_options.index(default_base)
            if default_base is not None
            else 0,
            format_func=lambda i: "— no comparison —" if i is None else labels[i],
            key=f"base-sel-{name}",
        )
    else:
        sel, base = 0, None

    current_run = runs[sel]
    report = ChecklistReport(findings=run_findings(current_run))
    groups = current_run["groups"]

    changes: dict[int, str] = {}
    if base is not None:
        base_run = runs[base]
        cur_pairs = list(zip(groups, report.findings))
        base_pairs = list(zip(base_run["groups"], run_findings(base_run)))
        changes, counts, removed = diff_runs(cur_pairs, base_pairs)
        summary = " · ".join(
            f'<span class="cl-count" style="color:{DELTA_STYLES[k][1]}">'
            f"{DELTA_STYLES[k][0]} — {n}</span>"
            for k, n in counts.items()
            if n
        ) or '<span class="cl-count">no changes in failing items</span>'
        notes = []
        if current_run.get("doc_hash") != base_run.get("doc_hash"):
            notes.append("document content changed between these runs")
        if removed:
            notes.append(
                f"{len(removed)} previously-failing item(s) no longer in the "
                "checklist: " + "; ".join(removed[:3])
                + ("…" if len(removed) > 3 else "")
            )
        notes_html = "".join(
            f'<div class="cl-diff-note">⚠ {html.escape(n)}</div>' for n in notes
        )
        st.markdown(
            f"""
            <div class="cl-scorebox">
              <div class="cl-kicker">Changes vs {html.escape(base_run["timestamp"].replace("T", " "))}</div>
              <div class="cl-counts">{summary}</div>
              {notes_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_score(report, groups)

    group_names = list(dict.fromkeys(groups))
    fcol1, fcol2, fcol3 = st.columns([1, 1.5, 1.5])
    show = fcol1.pills(
        "Verdict",
        ["All"] + [v["label"] for v in VERDICTS.values()],
        default="All",
        key="check-filter",
        label_visibility="collapsed",
    )
    show_group = "All groups"
    if len(group_names) > 1:
        show_group = fcol2.pills(
            "Group",
            ["All groups"] + group_names,
            default="All groups",
            key="check-group-filter",
            label_visibility="collapsed",
        )
    show_change = None
    if base is not None and changes:
        present = [k for k in DELTA_STYLES if k in changes.values()]
        label_to_key = {DELTA_STYLES[k][0]: k for k in present}
        picked = fcol3.pills(
            "Change",
            ["All changes"] + list(label_to_key),
            default="All changes",
            key="check-change-filter",
            label_visibility="collapsed",
        )
        show_change = label_to_key.get(picked)

    located = [
        (i, f.status, find_quote_spans(docs[name].text, [e.quote for e in f.evidence]))
        for i, f in enumerate(report.findings, start=1)
    ]

    col_findings, col_doc = st.columns([11, 10], gap="medium")

    with col_findings:
        n_rendered = 0
        for group in group_names:
            if show_group not in (None, "All groups") and group != show_group:
                continue
            members = [
                (i, f)
                for i, (f, g) in enumerate(zip(report.findings, groups), start=1)
                if g == group
                and (show in (None, "All") or VERDICTS[f.status]["label"] == show)
                and (show_change is None or changes.get(i) == show_change)
            ]
            if not members:
                continue
            n_rendered += len(members)
            group_all = [f for f, g in zip(report.findings, groups) if g == group]
            counts_html = " · ".join(
                f'<span style="color:{v["color"]}">{v["mark"]}'
                f"{sum(1 for f in group_all if f.status == s)}</span>"
                for s, v in VERDICTS.items()
            )
            st.markdown(
                f'<div class="cl-group"><span class="g-name">{html.escape(group)}'
                f'</span><span class="g-counts">{counts_html}</span></div>',
                unsafe_allow_html=True,
            )
            for i, finding in members:
                render_finding(i, finding, changes.get(i))
                spans = located[i - 1][2]
                if st.button(
                    "⌖ Locate in document",
                    key=f"loc-{name}-{i}",
                    disabled=not spans,
                    help=None
                    if spans
                    else "Quote could not be matched to the document text",
                ):
                    st.session_state["locate"] = {"doc": name, "idx": i}

        if not n_rendered:
            st.caption("No findings match the current filters.")

        st.download_button(
            "Download report (Markdown)",
            report_markdown(name, report, groups),
            file_name=f"checklist_review_{name}.md",
            mime="text/markdown",
        )

    locate = st.session_state.get("locate")
    active_idx = locate["idx"] if locate and locate["doc"] == name else None

    with col_doc:
        components.html(
            viewer_html(docs[name].text, located, active_idx),
            height=780,
            scrolling=True,
        )


main()
