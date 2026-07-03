"""Document loading and chunking."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Claude has a 1M-token context window; this cap keeps a single analysis call
# comfortably inside it while leaving room for instructions and output.
MAX_ANALYSIS_CHARS = 700_000

CHUNK_SIZE = 4_000
CHUNK_OVERLAP = 400


@dataclass
class ReviewDocument:
    """A parsed document plus its retrieval chunks."""

    name: str
    text: str
    chunks: list[str] = field(default_factory=list)
    truncated: bool = False

    @property
    def n_chars(self) -> int:
        return len(self.text)

    def analysis_text(self) -> str:
        """Text passed to single-shot analysis prompts (may be capped)."""
        return self.text[:MAX_ANALYSIS_CHARS]


def _read_pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        pages.append(f"[page {i}]\n{page_text}")
    return "\n\n".join(pages)


def _read_docx(data: bytes) -> str:
    import docx

    document = docx.Document(io.BytesIO(data))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(part for part in parts if part.strip())


def _read_text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def load_document(name: str, data: bytes) -> ReviewDocument:
    """Parse an uploaded file (PDF, DOCX, TXT/MD) into a ReviewDocument."""
    lower = name.lower()
    if lower.endswith(".pdf"):
        text = _read_pdf(data)
    elif lower.endswith(".docx"):
        text = _read_docx(data)
    else:
        text = _read_text(data)

    text = text.strip()
    truncated = len(text) > MAX_ANALYSIS_CHARS

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text) if text else []

    return ReviewDocument(name=name, text=text, chunks=chunks, truncated=truncated)
