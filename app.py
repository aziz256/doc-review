"""AI Document Review — a ModelML-style due-diligence tool.

Streamlit UI + LangChain + Claude. Features:
  - Upload PDF / DOCX / TXT documents
  - Executive overview with key data extraction
  - Red-flag / risk review
  - Checklist compliance review
  - AutoCheck-style consistency verification
  - Cross-document comparison
  - Citation-backed Q&A chat over the documents
  - Matrix: many questions x many documents as a grid of cited cells
"""

from __future__ import annotations

import html
import os

import pandas as pd
import streamlit as st

from doc_review.analysis import (
    build_overview,
    check_consistency,
    compare_documents,
    find_risks,
    run_checklist,
)
from doc_review.chat import build_chat_messages, build_retriever, chunk_text, retrieve
from doc_review.ingestion import load_document
from doc_review.llm import AVAILABLE_MODELS, DEFAULT_MODEL, get_llm
from doc_review.matrix import (
    COLUMN_TYPES,
    MATRIX_MODELS,
    TEMPLATES,
    Column,
    MatrixConfig,
    MatrixEngine,
)
from doc_review.matrix.agent import ask_matrix
from doc_review.matrix.ui import PAGE_CSS, grid_height, header_html, render_grid

st.set_page_config(page_title="AI Document Review", page_icon="📑", layout="wide")

SEVERITY_ICONS = {"high": "🔴", "medium": "🟠", "low": "🟡"}
STATUS_ICONS = {"pass": "✅", "fail": "❌", "unclear": "❓"}

CHECKLIST_TEMPLATES = {
    "NDA review": [
        "Confidentiality obligations are mutual",
        "Definition of confidential information is reasonably scoped",
        "Term of confidentiality is specified and not perpetual for non-trade-secrets",
        "Standard exclusions are present (public knowledge, independently developed, legally compelled)",
        "No non-compete or non-solicit obligations hidden in the NDA",
        "Governing law and jurisdiction are specified",
        "Return/destruction of information on termination is addressed",
    ],
    "Commercial contract review": [
        "Payment terms, amounts, and schedule are clearly defined",
        "Termination rights exist for both parties with reasonable notice",
        "Liability is capped and the cap is reasonable",
        "Indemnification obligations are mutual or justified",
        "Auto-renewal terms, if any, require notice before renewal",
        "Assignment requires consent",
        "Dispute resolution mechanism is specified",
    ],
    "Financial report review": [
        "Reporting period is clearly stated",
        "Revenue figures are internally consistent across sections",
        "Material risks and uncertainties are disclosed",
        "Accounting basis / standards are identified",
        "Forward-looking statements carry appropriate qualifications",
    ],
}


# ---------------------------------------------------------------------------
# State & helpers
# ---------------------------------------------------------------------------

def init_state() -> None:
    st.session_state.setdefault("documents", {})   # name -> ReviewDocument
    st.session_state.setdefault("overviews", {})   # name -> DocumentOverview
    st.session_state.setdefault("risk_reports", {})
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("retriever", None)
    st.session_state.setdefault("matrix_result", None)
    st.session_state.setdefault("matrix_batch_id", None)
    st.session_state.setdefault(
        "matrix_columns_df", columns_to_df(TEMPLATES["Commercial contracts"])
    )


def make_llm():
    return get_llm(
        api_key=st.session_state.get("api_key") or None,
        model=st.session_state.get("model", DEFAULT_MODEL),
    )


def require_docs() -> dict:
    docs = st.session_state["documents"]
    if not docs:
        st.info("Upload and process documents in the sidebar to get started.")
    return docs


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def sidebar() -> None:
    with st.sidebar:
        st.title("📑 AI Document Review")
        st.caption("Due-diligence document review with Claude + LangChain")

        st.text_input(
            "Anthropic API key",
            type="password",
            key="api_key",
            help="Leave blank to use the ANTHROPIC_API_KEY environment variable.",
            placeholder="sk-ant-…" if not os.environ.get("ANTHROPIC_API_KEY")
            else "using ANTHROPIC_API_KEY from env",
        )
        st.selectbox("Model", AVAILABLE_MODELS, key="model")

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
                    st.session_state["retriever"] = build_retriever(
                        list(st.session_state["documents"].values())
                    )
                st.success(f"{len(st.session_state['documents'])} document(s) ready.")

        if st.session_state["documents"]:
            st.divider()
            st.subheader("Loaded documents")
            for name, doc in list(st.session_state["documents"].items()):
                cols = st.columns([5, 1])
                cols[0].markdown(
                    f"**{name}**  \n{doc.n_chars:,} chars · {len(doc.chunks)} chunks"
                    + (" · ⚠️ truncated" if doc.truncated else "")
                )
                if cols[1].button("✕", key=f"rm-{name}", help="Remove"):
                    del st.session_state["documents"][name]
                    st.session_state["overviews"].pop(name, None)
                    st.session_state["risk_reports"].pop(name, None)
                    remaining = list(st.session_state["documents"].values())
                    st.session_state["retriever"] = (
                        build_retriever(remaining) if remaining else None
                    )
                    st.rerun()


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

def tab_overview() -> None:
    docs = require_docs()
    if not docs:
        return
    name = st.selectbox("Document", list(docs), key="overview-doc")
    if st.button("Generate overview", key="overview-run"):
        with st.spinner("Reviewing document…"):
            st.session_state["overviews"][name] = build_overview(make_llm(), docs[name])

    overview = st.session_state["overviews"].get(name)
    if not overview:
        return

    st.subheader(overview.doc_type)
    st.write(overview.summary)

    left, right = st.columns(2)
    with left:
        st.markdown("**Parties**")
        for p in overview.parties or ["—"]:
            st.markdown(f"- {p}")
    with right:
        st.markdown("**Key points**")
        for k in overview.key_points:
            st.markdown(f"- {k}")

    st.markdown("**Extracted data points**")
    st.dataframe(
        [
            {"Field": d.field, "Value": d.value, "Source": d.source_quote}
            for d in overview.key_data
        ],
        use_container_width=True,
        hide_index=True,
    )


def tab_risks() -> None:
    docs = require_docs()
    if not docs:
        return
    name = st.selectbox("Document", list(docs), key="risk-doc")
    focus = st.text_input(
        "Optional focus areas",
        key="risk-focus",
        placeholder="e.g. change-of-control, indemnities, revenue recognition",
    )
    if st.button("Run red-flag review", key="risk-run"):
        with st.spinner("Hunting for red flags…"):
            st.session_state["risk_reports"][name] = find_risks(
                make_llm(), docs[name], focus
            )

    report = st.session_state["risk_reports"].get(name)
    if not report:
        return

    st.info(report.overall_assessment)
    order = {"high": 0, "medium": 1, "low": 2}
    for flag in sorted(report.flags, key=lambda f: order[f.severity]):
        icon = SEVERITY_ICONS[flag.severity]
        with st.expander(f"{icon} [{flag.category}] {flag.title}"):
            st.write(flag.description)
            st.markdown(f"> {flag.source_quote}")
    if not report.flags:
        st.success("No red flags identified.")


def tab_checklist() -> None:
    docs = require_docs()
    if not docs:
        return
    name = st.selectbox("Document", list(docs), key="check-doc")
    template = st.selectbox(
        "Checklist template", ["Custom"] + list(CHECKLIST_TEMPLATES), key="check-tpl"
    )
    default_items = (
        "\n".join(CHECKLIST_TEMPLATES[template]) if template != "Custom" else ""
    )
    items_text = st.text_area(
        "Checklist items (one per line)", value=default_items, height=180,
        key=f"check-items-{template}",
    )
    if st.button("Run checklist review", key="check-run"):
        items = [line.strip("- ").strip() for line in items_text.splitlines() if line.strip()]
        if not items:
            st.warning("Add at least one checklist item.")
            return
        with st.spinner("Evaluating checklist…"):
            report = run_checklist(make_llm(), docs[name], items)

        passed = sum(1 for f in report.findings if f.status == "pass")
        st.metric("Result", f"{passed} / {len(report.findings)} passed")
        for f in report.findings:
            with st.expander(f"{STATUS_ICONS[f.status]} {f.item}"):
                st.write(f.comment)
                st.markdown(f"> {f.evidence}")


def tab_consistency() -> None:
    docs = require_docs()
    if not docs:
        return
    selected = st.multiselect(
        "Documents to verify (1 = internal check, 2+ = cross-document)",
        list(docs),
        default=list(docs)[:1],
        key="cons-docs",
    )
    if st.button("Run AutoCheck", key="cons-run"):
        if not selected:
            st.warning("Select at least one document.")
            return
        with st.spinner("Verifying consistency…"):
            report = check_consistency(make_llm(), [docs[n] for n in selected])

        st.caption("Checked: " + "; ".join(report.checked_aspects))
        if not report.inconsistencies:
            st.success("No inconsistencies found.")
            return
        order = {"high": 0, "medium": 1, "low": 2}
        for inc in sorted(report.inconsistencies, key=lambda i: order[i.severity]):
            with st.expander(f"{SEVERITY_ICONS[inc.severity]} {inc.description[:100]}"):
                st.write(inc.description)
                for ex in inc.excerpts:
                    st.markdown(f"> {ex}")


def tab_compare() -> None:
    docs = require_docs()
    if not docs:
        return
    if len(docs) < 2:
        st.info("Upload at least two documents to compare.")
        return
    names = list(docs)
    col_a, col_b = st.columns(2)
    a = col_a.selectbox("Document A", names, index=0, key="cmp-a")
    b = col_b.selectbox("Document B", names, index=1, key="cmp-b")
    if st.button("Compare", key="cmp-run"):
        if a == b:
            st.warning("Pick two different documents.")
            return
        with st.spinner("Comparing documents…"):
            report = compare_documents(make_llm(), docs[a], docs[b])
        st.write(report.summary)
        st.dataframe(
            [
                {
                    "Materiality": SEVERITY_ICONS[r.materiality] + " " + r.materiality,
                    "Topic": r.topic,
                    a: r.doc_a,
                    b: r.doc_b,
                    "Note": r.note,
                }
                for r in report.rows
            ],
            use_container_width=True,
            hide_index=True,
        )


def tab_chat() -> None:
    docs = require_docs()
    if not docs:
        return
    retriever = st.session_state["retriever"]

    for turn in st.session_state["chat_history"]:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])

    question = st.chat_input("Ask anything about the documents…")
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)

    excerpts = retrieve(retriever, question)
    messages = build_chat_messages(
        st.session_state["chat_history"], question, excerpts
    )

    with st.chat_message("assistant"):
        llm = make_llm()
        answer = st.write_stream(
            text for text in (chunk_text(c) for c in llm.stream(messages)) if text
        )
        with st.expander("Sources used"):
            for e in excerpts:
                st.markdown(f"**{e.tag}**")
                st.caption(e.text[:600] + ("…" if len(e.text) > 600 else ""))

    st.session_state["chat_history"] += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]


# ---------------------------------------------------------------------------
# Matrix
# ---------------------------------------------------------------------------

def columns_to_df(columns: list[Column]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"Name": c.name, "Question": c.prompt, "Type": c.type,
          "Options": ", ".join(c.options)} for c in columns]
    )


def df_to_columns(df: pd.DataFrame) -> list[Column]:
    cols = []
    for _, r in df.iterrows():
        name, prompt = str(r.get("Name") or "").strip(), str(r.get("Question") or "").strip()
        if not name or not prompt:
            continue
        ctype = r.get("Type") if r.get("Type") in COLUMN_TYPES else "text"
        opts = tuple(o.strip() for o in str(r.get("Options") or "").split(",") if o.strip())
        cols.append(Column(name, prompt, ctype, opts))
    return cols


def matrix_engine() -> MatrixEngine:
    return MatrixEngine(
        MatrixConfig(
            model=st.session_state.get("matrix_model", MATRIX_MODELS[0]),
            effort=st.session_state.get("matrix_effort", "low"),
            columns_per_call=st.session_state.get("matrix_cpc", 6),
            max_concurrency=st.session_state.get("matrix_conc", 16),
        ),
        api_key=st.session_state.get("api_key") or None,
    )


def tab_matrix() -> None:
    docs = st.session_state["documents"]
    stored = st.session_state["matrix_result"]
    result = stored[2] if stored else None

    edited_df = st.session_state["matrix_columns_df"]
    with st.expander("⚙  Columns & engine settings", expanded=result is None):
        top = st.columns([3, 1])
        template = top[0].selectbox("Template", ["—"] + list(TEMPLATES),
                                    label_visibility="collapsed")
        if top[1].button("Load template", disabled=template == "—", use_container_width=True):
            st.session_state["matrix_columns_df"] = columns_to_df(TEMPLATES[template])
            st.rerun()
        edited_df = st.data_editor(
            st.session_state["matrix_columns_df"],
            num_rows="dynamic",
            use_container_width=True,
            key="matrix_columns_editor",
            column_config={
                "Name": st.column_config.TextColumn(required=True, width="small"),
                "Question": st.column_config.TextColumn(
                    required=True, width="large",
                    help="Reference another column with {{Column name}}"),
                "Type": st.column_config.SelectboxColumn(options=list(COLUMN_TYPES),
                                                         default="text"),
                "Options": st.column_config.TextColumn(help="Comma-separated, for enum columns"),
            },
        )
        c = st.columns(4)
        c[0].selectbox("Model", MATRIX_MODELS, key="matrix_model")
        c[1].selectbox("Effort", ["low", "medium", "high"], key="matrix_effort",
                       help="low suits plain extraction; raise it for judgement columns.")
        c[2].slider("Columns per call", 1, 12, 6, key="matrix_cpc")
        c[3].slider("Parallel requests", 1, 64, 16, key="matrix_conc")
    columns = df_to_columns(edited_df)
    doc_names = list(docs)
    n_cells = len(doc_names) * len(columns)

    model = st.session_state.get("matrix_model", MATRIX_MODELS[0])
    stats = [("documents", str(len(doc_names))), ("columns", str(len(columns)))]
    if result:
        u = result.usage
        stats += [("cached", str(u.cells_cached)), ("calls", str(u.calls)),
                  ("est.", f"${u.cost(model):.3f}")]
        if u.cells_failed:
            stats.append(("failed", str(u.cells_failed)))
    st.markdown(header_html(
        "Matrix", "Every question asked of every document. Click a cell for its sources.",
        stats), unsafe_allow_html=True)

    if not docs:
        st.info("Upload and process documents in the sidebar to build a matrix.")
        return
    if not columns:
        st.info("Add at least one column under **Columns & engine settings**.")
        return

    b = st.columns([1.3, 1.3, 1, 3])
    run = b[0].button(f"▶  Run {n_cells} cells", type="primary", use_container_width=True)
    submit_batch = b[1].button("Submit as batch · −50%", use_container_width=True,
                               help="Asynchronous; usually done within an hour.")
    check_batch = b[2].button("Check batch", use_container_width=True,
                              disabled=not st.session_state["matrix_batch_id"])

    grid_slot = st.empty()
    cells = dict(result.cells) if result else {}

    def draw(running: bool = False) -> None:
        with grid_slot.container():
            st.iframe(render_grid(doc_names, columns, cells, running=running),
                      height=grid_height(len(doc_names)))

    try:
        if run:
            cells = {}
            draw(running=True)
            step = max(1, n_cells // 25)

            def on_cell(cell) -> None:
                cells[(cell.doc_name, cell.column_id)] = cell
                if len(cells) % step == 0 and len(cells) < n_cells:
                    draw(running=True)

            result = matrix_engine().run([docs[n] for n in doc_names], columns, on_cell=on_cell)
            st.session_state["matrix_result"] = (doc_names, columns, result)
            st.rerun()

        if submit_batch:
            batch_id = matrix_engine().submit_batch([docs[n] for n in doc_names], columns)
            if batch_id:
                st.session_state["matrix_batch_id"] = batch_id
                st.success(f"Submitted batch `{batch_id}`. Use **Check batch** later.")
            else:
                st.info("Every cell is already cached. Press **Run** to view it.")

        if check_batch:
            engine = matrix_engine()
            status, written = engine.collect_batch(
                st.session_state["matrix_batch_id"], [docs[n] for n in doc_names], columns
            )
            if status != "ended":
                st.info(f"Batch status: {status}. Check again later.")
            else:
                st.session_state["matrix_batch_id"] = None
                result = engine.run([docs[n] for n in doc_names], columns)
                st.session_state["matrix_result"] = (doc_names, columns, result)
                st.rerun()
    except Exception as e:  # surface API/key errors in the UI
        st.error(f"Matrix run failed: {e}")

    draw(running=False)

    if not result:
        return

    names = {c.id: c.name for c in columns}
    export = pd.DataFrame(
        [{"document": d, "column": names[cid], "status": cell.status, "value": cell.value,
          "normalized": cell.normalized, "quote": " | ".join(cell.quotes),
          "verified": cell.verified, "reasoning": cell.reasoning}
         for (d, cid), cell in result.cells.items() if cid in names]
    )
    st.download_button("⤓ Full export with sources (CSV)", export.to_csv(index=False),
                       "matrix_full.csv", "text/csv")

    st.markdown("#### Ask the matrix")
    with st.form("ask_matrix", border=False):
        f = st.columns([6, 1])
        q = f[0].text_input("Question", label_visibility="collapsed",
                            placeholder="Which contracts have uncapped liability and auto-renew?")
        asked = f[1].form_submit_button("Ask", use_container_width=True, type="primary")
    if asked and q:
        with st.spinner("Reading the matrix…"):
            try:
                answer, used = ask_matrix(q, columns, result.cells, doc_names, model,
                                          st.session_state.get("api_key") or None)
            except Exception as e:
                st.error(f"Failed: {e}")
            else:
                st.session_state["matrix_answer"] = (q, answer, [names.get(c, c) for c in used])
    if st.session_state.get("matrix_answer"):
        q0, answer, used = st.session_state["matrix_answer"]
        st.markdown(
            f'<div class="mx-answer"><div class="mx-answer-meta">“{html.escape(q0)}” · '
            f'read {len(used)} column(s): {html.escape(", ".join(used))}</div></div>',
            unsafe_allow_html=True)
        st.markdown(answer)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    init_state()
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    sidebar()

    st.title("Document Review")
    st.caption(
        "Upload deal documents, run automated review passes, and interrogate "
        "them with citation-backed chat."
    )

    tabs = st.tabs(
        [
            "📋 Overview & data",
            "🚩 Red flags",
            "✅ Checklist",
            "🔍 AutoCheck",
            "⚖️ Compare",
            "💬 Chat",
            "🧮 Matrix",
        ]
    )
    with tabs[0]:
        tab_overview()
    with tabs[1]:
        tab_risks()
    with tabs[2]:
        tab_checklist()
    with tabs[3]:
        tab_consistency()
    with tabs[4]:
        tab_compare()
    with tabs[5]:
        tab_chat()
    with tabs[6]:
        tab_matrix()


main()
