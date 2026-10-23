from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app import graph


def _doc(text="Paris is the capital of France.", page=2):
    return Document(page_content=text, metadata={"source": "geo.pdf", "page": page, "chunk_index": 0})


def test_grading_filters_low_scores():
    state = {"retrieved": [(_doc(), 0.9), (_doc("noise"), 0.01)]}
    relevant = graph.grade_documents(state)["relevant"]
    assert len(relevant) == 1 and relevant[0][1] == 0.9


def test_routing():
    assert graph.route_after_grading({"relevant": [(_doc(), 0.9)]}) == "generate"
    assert graph.route_after_grading({"relevant": []}) == "no_context"


def fake_llm():
    return RunnableLambda(lambda _: AIMessage(content="Paris [1]"))


def test_full_graph_with_sources(monkeypatch):
    monkeypatch.setattr(graph, "search", lambda *a, **k: [(_doc(), 0.8)])
    monkeypatch.setattr(graph, "get_llm", fake_llm)
    result = graph.build_graph().invoke({"question": "Capital of France?", "doc_ids": None})
    assert result["answer"] == "Paris [1]"
    assert result["sources"][0]["source"] == "geo.pdf"
    assert result["sources"][0]["page"] == 2


def test_full_graph_without_context(monkeypatch):
    monkeypatch.setattr(graph, "search", lambda *a, **k: [])
    result = graph.build_graph().invoke({"question": "Anything?", "doc_ids": None})
    assert result["answer"] == graph.NO_CONTEXT_ANSWER
    assert result["sources"] == []
