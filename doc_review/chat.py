"""Citation-backed Q&A over the uploaded documents.

Uses BM25 lexical retrieval over document chunks (no embedding service
required) and asks Claude to answer strictly from the retrieved excerpts,
citing them as [doc-name §n].
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .ingestion import ReviewDocument
from .llm import SYSTEM_PROMPT

TOP_K = 8

CHAT_INSTRUCTIONS = (
    "\n\nYou are answering questions about the user's uploaded documents. "
    "Relevant excerpts are provided with each question inside <excerpts>. "
    "Answer ONLY from those excerpts and the conversation so far. Cite every "
    "factual claim with the excerpt's tag, e.g. [contract.pdf §3]. If the "
    "excerpts don't contain the answer, say so and suggest what to look for."
)


def chunk_text(chunk) -> str:
    """Extract plain text from a streamed message chunk.

    Anthropic chunks carry either a plain string or a list of content blocks.
    """
    content = chunk.content
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


@dataclass
class RetrievedExcerpt:
    doc_name: str
    chunk_index: int
    text: str

    @property
    def tag(self) -> str:
        return f"{self.doc_name} §{self.chunk_index}"


def build_retriever(docs: list[ReviewDocument]) -> BM25Retriever:
    corpus = [
        Document(
            page_content=chunk,
            metadata={"doc_name": doc.name, "chunk_index": i},
        )
        for doc in docs
        for i, chunk in enumerate(doc.chunks, start=1)
    ]
    retriever = BM25Retriever.from_documents(corpus)
    retriever.k = min(TOP_K, len(corpus))
    return retriever


def retrieve(retriever: BM25Retriever, question: str) -> list[RetrievedExcerpt]:
    results = retriever.invoke(question)
    return [
        RetrievedExcerpt(
            doc_name=d.metadata["doc_name"],
            chunk_index=d.metadata["chunk_index"],
            text=d.page_content,
        )
        for d in results
    ]


def build_chat_messages(
    history: list[dict],
    question: str,
    excerpts: list[RetrievedExcerpt],
) -> list:
    """Assemble the message list for a chat turn.

    `history` is a list of {"role": "user"|"assistant", "content": str}.
    """
    excerpt_block = "\n\n".join(
        f'<excerpt tag="{e.tag}">\n{e.text}\n</excerpt>' for e in excerpts
    )
    messages: list = [SystemMessage(content=SYSTEM_PROMPT + CHAT_INSTRUCTIONS)]
    for turn in history:
        cls = HumanMessage if turn["role"] == "user" else AIMessage
        messages.append(cls(content=turn["content"]))
    messages.append(
        HumanMessage(
            content=f"<excerpts>\n{excerpt_block}\n</excerpts>\n\nQuestion: {question}"
        )
    )
    return messages
