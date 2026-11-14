"""HTML/CSS/JS rendering of the Matrix grid for Streamlit.

The grid is a self-contained page rendered with ``streamlit.components.v1.html``:
sticky header row and document column, typed cell rendering (pills, chips,
numbers), shimmer placeholders while cells are computing, client-side search /
filter / export, and a slide-in drawer showing the cell's answer, supporting
quotes, verification status and reasoning.
"""

from __future__ import annotations

import json
from html import escape

from .schema import Cell, Column

TYPE_ICONS = {"text": "Aa", "number": "#", "date": "◷", "boolean": "Y/N", "enum": "◉", "list": "≡"}

# Styling applied to the surrounding Streamlit page.
PAGE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextInput, .stButton, .stSelectbox {
  font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}
.block-container { padding-top: 2.2rem; max-width: 1500px; }
.stTabs [data-baseweb="tab-list"] { gap: 2px; border-bottom: 1px solid #e6e8ec; }
.stTabs [data-baseweb="tab"] {
  height: 38px; padding: 0 14px; border-radius: 8px 8px 0 0;
  font-size: 13.5px; font-weight: 500; color: #5b6170;
}
.stTabs [aria-selected="true"] { color: #111318 !important; background: #f4f5f7; }
.stTabs [data-baseweb="tab-highlight"] { background: #111318; height: 2px; }
.stButton > button, .stDownloadButton > button {
  border-radius: 8px; font-weight: 500; font-size: 13.5px;
  border: 1px solid #dfe2e7; box-shadow: 0 1px 1px rgba(16,24,40,.04);
}
.stButton > button[kind="primary"] { background: #111318; border-color: #111318; color: #fff; }
.stButton > button[kind="primary"]:hover { background: #2a2d35; border-color: #2a2d35; }
div[data-testid="stExpander"] { border: 1px solid #e6e8ec; border-radius: 10px; }
div[data-testid="stExpander"] summary { font-weight: 600; font-size: 13.5px; }
.mx-head { display:flex; align-items:center; justify-content:space-between; margin: 4px 0 14px; }
.mx-title { font-size: 20px; font-weight: 650; letter-spacing: -.01em; color:#111318; }
.mx-sub { font-size: 13px; color:#6b7180; margin-top:2px; }
.mx-stats { display:flex; gap:8px; flex-wrap:wrap; }
.mx-stat { border:1px solid #e6e8ec; background:#fff; border-radius:999px; padding:4px 11px;
  font-size:12.5px; color:#3d424d; white-space:nowrap; }
.mx-stat b { font-weight:600; color:#111318; }
.mx-answer { border:1px solid #e6e8ec; border-radius:12px; padding:16px 18px; background:#fbfbfc; }
.mx-answer-meta { font-size:12px; color:#6b7180; margin-bottom:8px; }
</style>
"""


def stats_html(stats: list[tuple[str, str]]) -> str:
    return '<div class="mx-stats">' + "".join(
        f'<span class="mx-stat"><b>{escape(v)}</b> {escape(k)}</span>' for k, v in stats
    ) + "</div>"


def header_html(title: str, subtitle: str, stats: list[tuple[str, str]]) -> str:
    return (
        f'<div class="mx-head"><div><div class="mx-title">{escape(title)}</div>'
        f'<div class="mx-sub">{escape(subtitle)}</div></div>{stats_html(stats)}</div>'
    )


def grid_height(n_rows: int) -> int:
    return min(120 + 52 * max(n_rows, 1), 760)


def _cell_payload(cell: Cell) -> dict:
    return {
        "s": cell.status,
        "v": cell.value,
        "n": cell.normalized,
        "q": cell.quotes,
        "ok": cell.verified,
        "r": cell.reasoning,
        "src": cell.source,
        "e": cell.error,
    }


def render_grid(
    doc_names: list[str],
    columns: list[Column],
    cells: dict[tuple[str, str], Cell],
    running: bool = False,
) -> str:
    data = {
        "docs": doc_names,
        "cols": [
            {"id": c.id, "name": c.name, "type": c.type, "prompt": c.prompt,
             "icon": TYPE_ICONS.get(c.type, "Aa")}
            for c in columns
        ],
        "cells": {f"{d}␟{cid}": _cell_payload(cell) for (d, cid), cell in cells.items()},
        "running": running,
    }
    payload = json.dumps(data, default=str).replace("</", "<\\/")
    return _TEMPLATE.replace("__DATA__", payload)


_TEMPLATE = r"""<!doctype html>
<html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#ffffff; --panel:#ffffff; --muted:#f6f7f9; --line:#e8eaee; --line-strong:#d9dce2;
  --text:#111318; --text-2:#4a4f5b; --text-3:#8a909c;
  --accent:#3b5bfd; --accent-soft:#eef1ff;
  --green:#0f9f6e; --green-soft:#e7f7f0; --amber:#c27803; --amber-soft:#fff6e0;
  --red:#d92d20; --red-soft:#fdeceb; --gray-soft:#f0f1f4;
}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--text);
  font:13px/1.45 Inter,system-ui,-apple-system,sans-serif;-webkit-font-smoothing:antialiased}
.wrap{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:var(--panel);
  display:flex;flex-direction:column;height:calc(100vh - 2px)}
.toolbar{display:flex;align-items:center;gap:8px;padding:10px 12px;border-bottom:1px solid var(--line);background:#fcfcfd}
.search{flex:0 1 280px;display:flex;align-items:center;gap:6px;border:1px solid var(--line-strong);
  border-radius:8px;padding:5px 9px;background:#fff}
.search input{border:0;outline:0;font:inherit;width:100%;background:transparent;color:var(--text)}
.chipbtn{border:1px solid var(--line-strong);background:#fff;border-radius:8px;padding:5px 10px;
  font:inherit;font-weight:500;color:var(--text-2);cursor:pointer;display:flex;gap:6px;align-items:center}
.chipbtn:hover{background:var(--muted)}
.chipbtn.on{background:var(--text);border-color:var(--text);color:#fff}
.spacer{flex:1}
.count{color:var(--text-3);font-size:12px}
.live{display:inline-flex;align-items:center;gap:6px;color:var(--accent);font-weight:500;font-size:12px}
.live i{width:7px;height:7px;border-radius:50%;background:var(--accent);animation:pulse 1.2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.25}}
.scroller{overflow:auto;flex:1;position:relative}
table{border-collapse:separate;border-spacing:0;min-width:100%}
th,td{border-right:1px solid var(--line);border-bottom:1px solid var(--line);vertical-align:top}
thead th{position:sticky;top:0;z-index:3;background:#fafbfc;text-align:left;
  padding:9px 12px;font-weight:600;font-size:12.5px;color:var(--text-2);white-space:nowrap}
.colhead{display:flex;align-items:center;gap:7px;min-width:180px;max-width:300px}
.colhead .ic{font-size:10.5px;font-weight:700;color:var(--text-3);background:var(--gray-soft);
  border-radius:5px;padding:1px 5px;min-width:22px;text-align:center}
.colhead .nm{overflow:hidden;text-overflow:ellipsis}
.colq{font-weight:400;color:var(--text-3);font-size:11.5px;margin-top:2px;max-width:300px;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
th.rowh,td.rowh{position:sticky;left:0;z-index:2;background:#fff;min-width:240px;max-width:280px}
thead th.rowh{z-index:4;background:#fafbfc}
td.rowh{padding:10px 12px;font-weight:500}
.doc{display:flex;gap:9px;align-items:flex-start}
.doc .di{flex:none;width:22px;height:26px;border:1px solid var(--line-strong);border-radius:4px;
  background:linear-gradient(#fff,#fafafa);position:relative;margin-top:1px}
.doc .di:after{content:"";position:absolute;left:4px;right:4px;top:7px;height:1px;background:#d0d4db;
  box-shadow:0 4px 0 #d0d4db,0 8px 0 #d0d4db}
.doc .dn{word-break:break-word;line-height:1.35}
.rownum{color:var(--text-3);font-size:11px;font-weight:500;min-width:18px;margin-top:4px}
td.c{padding:9px 12px;min-width:180px;max-width:300px;cursor:pointer;position:relative;transition:background .08s}
td.c:hover{background:#f7f8ff}
td.c.sel{background:var(--accent-soft);box-shadow:inset 0 0 0 2px var(--accent)}
.val{display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;color:var(--text)}
.num{font-variant-numeric:tabular-nums;font-weight:500}
.nf{color:var(--text-3);font-style:italic}
.pill{display:inline-flex;align-items:center;gap:5px;border-radius:999px;padding:1px 9px;font-weight:500;font-size:12px}
.pill.yes{background:var(--green-soft);color:var(--green)}
.pill.no{background:var(--gray-soft);color:var(--text-2)}
.pill.enum{background:var(--accent-soft);color:var(--accent)}
.pill.err{background:var(--red-soft);color:var(--red)}
.chips{display:flex;flex-wrap:wrap;gap:4px}
.chip{background:var(--gray-soft);border-radius:6px;padding:1px 7px;font-size:12px;color:var(--text-2)}
.flag{position:absolute;top:8px;right:8px;width:7px;height:7px;border-radius:50%;background:var(--amber)}
.cite{position:absolute;right:8px;bottom:6px;font-size:10.5px;color:var(--text-3);opacity:0;transition:opacity .1s}
td.c:hover .cite{opacity:1}
.shimmer{height:10px;border-radius:5px;margin:4px 0;width:75%;
  background:linear-gradient(90deg,#eef0f3 0%,#f7f8fa 40%,#eef0f3 80%);background-size:300% 100%;
  animation:sh 1.3s linear infinite}
.shimmer.s2{width:45%}
@keyframes sh{0%{background-position:100% 0}100%{background-position:-100% 0}}
.empty{padding:40px;text-align:center;color:var(--text-3)}
/* drawer */
.drawer{position:fixed;top:0;right:0;height:100%;width:420px;max-width:92vw;background:#fff;
  border-left:1px solid var(--line);box-shadow:-12px 0 32px rgba(16,24,40,.08);
  transform:translateX(105%);transition:transform .18s ease;z-index:10;display:flex;flex-direction:column}
.drawer.open{transform:none}
.dh{padding:14px 16px;border-bottom:1px solid var(--line);display:flex;gap:10px;align-items:flex-start}
.dh .t{flex:1}
.dh .k{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;color:var(--text-3)}
.dh .n{font-weight:600;font-size:14px;margin-top:2px}
.x{border:0;background:var(--muted);border-radius:7px;width:28px;height:28px;cursor:pointer;font-size:15px;color:var(--text-2)}
.db{padding:16px;overflow:auto;flex:1}
.sec{margin-bottom:18px}
.sec .k{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;color:var(--text-3);margin-bottom:6px}
.ans{font-size:15px;font-weight:550;line-height:1.4}
.q{font-size:13px;color:var(--text-2)}
blockquote{margin:0 0 8px;padding:9px 12px;border-left:3px solid #f5c542;background:#fffbea;
  border-radius:0 8px 8px 0;font-size:12.5px;color:#3d3a2a}
blockquote.bad{border-left-color:var(--amber);background:var(--amber-soft)}
.badge{display:inline-flex;gap:6px;align-items:center;font-size:12px;font-weight:500;border-radius:999px;padding:3px 10px}
.badge.ok{background:var(--green-soft);color:var(--green)}
.badge.warn{background:var(--amber-soft);color:var(--amber)}
.meta{display:flex;gap:6px;flex-wrap:wrap}
.meta span{background:var(--gray-soft);border-radius:6px;padding:2px 8px;font-size:11.5px;color:var(--text-2)}
.nav{display:flex;gap:6px;padding:10px 16px;border-top:1px solid var(--line)}
.nav .chipbtn{flex:1;justify-content:center}
</style></head>
<body>
<div class="wrap">
  <div class="toolbar">
    <div class="search"><span style="color:#8a909c">⌕</span><input id="q" placeholder="Search documents and answers"></div>
    <button class="chipbtn" id="fl" title="Show rows with unverified quotes or errors">⚑ Flagged</button>
    <button class="chipbtn" id="nf" title="Hide rows where every cell is not found">Hide empty</button>
    <span class="spacer"></span>
    <span id="live"></span>
    <span class="count" id="count"></span>
    <button class="chipbtn" id="csv">⤓ CSV</button>
  </div>
  <div class="scroller"><table id="t"></table><div id="empty" class="empty" style="display:none">No matching rows</div></div>
</div>
<aside class="drawer" id="dr">
  <div class="dh"><div class="t"><div class="k" id="dk"></div><div class="n" id="dn"></div></div>
  <button class="x" id="dx" title="Close (Esc)">✕</button></div>
  <div class="db" id="db"></div>
  <div class="nav"><button class="chipbtn" id="pv">↑ Previous row</button><button class="chipbtn" id="nx">↓ Next row</button></div>
</aside>
<script>
const D = __DATA__;
const SEP = "␟";
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
let flaggedOnly = false, hideEmpty = false, sel = null;

function cell(d, c){ return D.cells[d + SEP + c]; }

function renderValue(col, x){
  if(!x) return D.running ? `<div class="shimmer"></div><div class="shimmer s2"></div>` : `<span class="nf" style="opacity:.5">Not run</span>`;
  if(x.s === "error") return `<span class="pill err">Error</span>`;
  if(x.s === "not_found") return `<span class="nf">Not found</span>`;
  let body;
  if(col.type === "boolean" && (x.n === true || x.n === false))
    body = `<span class="pill ${x.n ? "yes" : "no"}">${x.n ? "✓ Yes" : "✕ No"}</span>`;
  else if(col.type === "enum") body = `<span class="pill enum">${esc(x.v)}</span>`;
  else if(col.type === "list" && Array.isArray(x.n))
    body = `<div class="chips">${x.n.slice(0,6).map(i => `<span class="chip">${esc(i)}</span>`).join("")}${x.n.length>6?`<span class="chip">+${x.n.length-6}</span>`:""}</div>`;
  else if(col.type === "number") body = `<span class="num">${esc(x.n != null ? Number(x.n).toLocaleString() : x.v)}</span>`;
  else body = `<div class="val">${esc(x.v)}</div>`;
  const flag = x.ok === false ? `<span class="flag" title="Quote not found verbatim in source"></span>` : "";
  const cite = (x.q||[]).length ? `<span class="cite">❝ ${x.q.length}</span>` : "";
  return body + flag + cite;
}

function rowVisible(d){
  const term = $("q").value.trim().toLowerCase();
  const xs = D.cols.map(c => cell(d, c.id));
  if(flaggedOnly && !xs.some(x => x && (x.ok === false || x.s === "error"))) return false;
  if(hideEmpty && xs.every(x => x && x.s === "not_found")) return false;
  if(!term) return true;
  return d.toLowerCase().includes(term) || xs.some(x => x && String(x.v).toLowerCase().includes(term));
}

function render(){
  const head = `<thead><tr><th class="rowh">Document</th>${D.cols.map(c =>
    `<th title="${esc(c.prompt)}"><div class="colhead"><span class="ic">${esc(c.icon)}</span><span class="nm">${esc(c.name)}</span></div><div class="colq">${esc(c.prompt)}</div></th>`).join("")}</tr></thead>`;
  let shown = 0;
  const rows = D.docs.map((d, i) => {
    if(!rowVisible(d)) return "";
    shown++;
    return `<tr><td class="rowh"><div class="doc"><span class="rownum">${i+1}</span><span class="di"></span><span class="dn">${esc(d)}</span></div></td>${
      D.cols.map((c, j) => `<td class="c${sel && sel[0]===i && sel[1]===j ? " sel" : ""}" data-r="${i}" data-c="${j}">${renderValue(c, cell(d, c.id))}</td>`).join("")}</tr>`;
  }).join("");
  $("t").innerHTML = head + `<tbody>${rows}</tbody>`;
  $("empty").style.display = shown ? "none" : "block";
  const total = D.docs.length * D.cols.length, done = Object.keys(D.cells).length;
  $("count").textContent = `${shown} of ${D.docs.length} rows · ${done}/${total} cells`;
  $("live").innerHTML = D.running ? `<span class="live"><i></i>Running</span>` : "";
}

function openCell(i, j){
  sel = [i, j];
  const d = D.docs[i], c = D.cols[j], x = cell(d, c.id);
  $("dk").textContent = c.name;
  $("dn").textContent = d;
  let h = `<div class="sec"><div class="k">Question</div><div class="q">${esc(c.prompt)}</div></div>`;
  if(!x) h += `<div class="sec"><div class="shimmer"></div><div class="shimmer s2"></div></div>`;
  else if(x.s === "error") h += `<div class="sec"><div class="k">Error</div><span class="pill err">${esc(x.e || "failed")}</span></div>`;
  else if(x.s === "not_found") h += `<div class="sec"><div class="k">Answer</div><div class="nf">Not stated in this document</div></div>`;
  else {
    h += `<div class="sec"><div class="k">Answer</div><div class="ans">${esc(x.v)}</div></div>`;
    if((x.q||[]).length){
      h += `<div class="sec"><div class="k">Sources</div>${x.q.map(q => `<blockquote class="${x.ok===false?"bad":""}">“${esc(q)}”</blockquote>`).join("")}
        ${x.ok === false ? `<span class="badge warn">⚠ Not found verbatim in source — check manually</span>` : `<span class="badge ok">✓ Verified in source</span>`}</div>`;
    }
  }
  if(x && x.r) h += `<div class="sec"><div class="k">Reasoning</div><div class="q">${esc(x.r)}</div></div>`;
  if(x) h += `<div class="sec meta"><span>type: ${esc(c.type)}</span><span>source: ${esc(x.src)}</span>${x.n!=null && typeof x.n!=="object" ? `<span>value: ${esc(x.n)}</span>` : ""}</div>`;
  $("db").innerHTML = h;
  $("dr").classList.add("open");
  render();
}
function closeDrawer(){ sel = null; $("dr").classList.remove("open"); render(); }
function move(delta){
  if(!sel) return;
  const vis = D.docs.map((d,i)=>i).filter(i => rowVisible(D.docs[i]));
  const k = vis.indexOf(sel[0]) + delta;
  if(k >= 0 && k < vis.length) openCell(vis[k], sel[1]);
}

$("t").addEventListener("click", e => {
  const td = e.target.closest("td.c"); if(td) openCell(+td.dataset.r, +td.dataset.c);
});
$("dx").onclick = closeDrawer;
$("pv").onclick = () => move(-1);
$("nx").onclick = () => move(1);
$("q").oninput = render;
$("fl").onclick = () => { flaggedOnly = !flaggedOnly; $("fl").classList.toggle("on", flaggedOnly); render(); };
$("nf").onclick = () => { hideEmpty = !hideEmpty; $("nf").classList.toggle("on", hideEmpty); render(); };
document.addEventListener("keydown", e => {
  if(e.key === "Escape") closeDrawer();
  if(!sel) return;
  if(e.key === "ArrowDown"){ e.preventDefault(); move(1); }
  if(e.key === "ArrowUp"){ e.preventDefault(); move(-1); }
  if(e.key === "ArrowRight" && sel[1] < D.cols.length-1){ e.preventDefault(); openCell(sel[0], sel[1]+1); }
  if(e.key === "ArrowLeft" && sel[1] > 0){ e.preventDefault(); openCell(sel[0], sel[1]-1); }
});
$("csv").onclick = () => {
  const q = s => `"${String(s ?? "").replace(/"/g,'""')}"`;
  const lines = [["Document", ...D.cols.map(c=>c.name)].map(q).join(",")];
  D.docs.forEach(d => lines.push([d, ...D.cols.map(c => { const x = cell(d,c.id); return x ? (x.s==="found"?x.v:x.s) : ""; })].map(q).join(",")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n")], {type:"text/csv"}));
  a.download = "matrix.csv"; a.click();
};
render();
</script>
</body></html>
"""
