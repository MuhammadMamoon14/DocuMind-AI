"""LangGraph RAG workflow.

    START -> retrieve -> grade_documents -> [relevant chunks?]
                                              yes -> generate   -> END
                                              no  -> no_context -> END
"""

from functools import lru_cache
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.vector_store import search

SYSTEM_PROMPT = """You are a careful document Q&A assistant.
Answer the question using ONLY the numbered context passages below.
- If the passages do not contain the answer, say you could not find it in the documents.
- Never invent facts or use outside knowledge.
- Cite the passages you used inline like [1] or [2][3].
- Be concise and clear.

Context:
{context}"""

NO_CONTEXT_ANSWER = (
    "I couldn't find relevant information in the uploaded documents to answer that. "
    "Try rephrasing the question or uploading a document that covers this topic."
)

prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])


class RAGState(TypedDict, total=False):
    question: str
    doc_ids: list[str] | None
    retrieved: list[tuple[Document, float]]
    relevant: list[tuple[Document, float]]
    answer: str
    sources: list[dict]


def get_llm() -> ChatOllama:
    s = get_settings()
    return ChatOllama(
        model=s.ollama_model, base_url=s.ollama_base_url, temperature=s.ollama_temperature
    )


# ---- nodes ---------------------------------------------------------------------------


def retrieve(state: RAGState) -> dict:
    results = search(state["question"], k=get_settings().top_k, doc_ids=state.get("doc_ids"))
    return {"retrieved": results}


def grade_documents(state: RAGState) -> dict:
    """Drop chunks whose similarity is below the configured threshold."""
    threshold = get_settings().relevance_threshold
    return {"relevant": [(d, s) for d, s in state.get("retrieved", []) if s >= threshold]}


def route_after_grading(state: RAGState) -> str:
    return "generate" if state.get("relevant") else "no_context"


def _format_context(relevant: list[tuple[Document, float]]) -> str:
    blocks = []
    for i, (doc, _) in enumerate(relevant, start=1):
        page = doc.metadata.get("page")
        where = f"{doc.metadata.get('source', 'unknown')}" + (f", page {page}" if page else "")
        blocks.append(f"[{i}] ({where})\n{doc.page_content}")
    return "\n\n".join(blocks)


def _to_sources(relevant: list[tuple[Document, float]]) -> list[dict]:
    return [
        {
            "source": d.metadata.get("source", "unknown"),
            "page": d.metadata.get("page"),
            "chunk_index": d.metadata.get("chunk_index"),
            "score": round(float(score), 3),
            "snippet": d.page_content[:300].strip(),
        }
        for d, score in relevant
    ]


def generate(state: RAGState) -> dict:
    relevant = state["relevant"]
    chain = prompt | get_llm()
    response = chain.invoke({"context": _format_context(relevant), "question": state["question"]})
    return {"answer": str(response.content).strip(), "sources": _to_sources(relevant)}


def no_context(state: RAGState) -> dict:
    return {"answer": NO_CONTEXT_ANSWER, "sources": []}


# ---- graph ---------------------------------------------------------------------------


def build_graph():
    g = StateGraph(RAGState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_documents", grade_documents)
    g.add_node("generate", generate)
    g.add_node("no_context", no_context)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges(
        "grade_documents", route_after_grading, {"generate": "generate", "no_context": "no_context"}
    )
    g.add_edge("generate", END)
    g.add_edge("no_context", END)
    return g.compile()


@lru_cache
def get_graph():
    return build_graph()


def ask_question(question: str, doc_ids: list[str] | None = None) -> dict:
    result = get_graph().invoke({"question": question, "doc_ids": doc_ids})
    return {"answer": result["answer"], "sources": result.get("sources", [])}
