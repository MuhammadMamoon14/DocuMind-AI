"""ChromaDB vector store helpers (embeddings via Sentence Transformers)."""

from collections import defaultdict
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.config import get_settings


@lru_cache
def get_embeddings():
    # Imported lazily so the heavy model only loads when first needed.
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=get_settings().embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache
def get_vector_store() -> Chroma:
    s = get_settings()
    return Chroma(
        collection_name=s.chroma_collection,
        embedding_function=get_embeddings(),
        persist_directory=s.chroma_dir,
        collection_metadata={"hnsw:space": "cosine"},
        # Cosine distance -> similarity in [0, 1] for normalised embeddings.
        relevance_score_fn=lambda distance: 1.0 - distance,
    )


def _build_filter(doc_ids: list[str] | None) -> dict | None:
    if not doc_ids:
        return None
    if len(doc_ids) == 1:
        return {"doc_id": doc_ids[0]}
    return {"doc_id": {"$in": doc_ids}}


def add_chunks(chunks: list[Document], doc_id: str, batch_size: int = 500) -> None:
    store = get_vector_store()
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        ids = [f"{doc_id}:{start + i}" for i in range(len(batch))]
        store.add_documents(batch, ids=ids)


def delete_by_source(filename: str) -> int:
    """Remove every chunk that came from a file with this name (used on re-upload)."""
    store = get_vector_store()
    ids = store.get(where={"source": filename})["ids"]
    if ids:
        store.delete(ids=ids)
    return len(ids)


def delete_document(doc_id: str) -> int:
    store = get_vector_store()
    ids = store.get(where={"doc_id": doc_id})["ids"]
    if ids:
        store.delete(ids=ids)
    return len(ids)


def list_documents() -> list[dict]:
    metadatas = get_vector_store().get(include=["metadatas"])["metadatas"] or []
    docs: dict[str, dict] = defaultdict(lambda: {"chunks": 0, "pages": None})
    for meta in metadatas:
        entry = docs[meta["doc_id"]]
        entry["filename"] = meta.get("source", "unknown")
        entry["chunks"] += 1
        if meta.get("page") is not None:
            entry["pages"] = max(entry["pages"] or 0, meta["page"])
    return sorted(
        ({"doc_id": k, **v} for k, v in docs.items()), key=lambda d: d["filename"].lower()
    )


def search(
    query: str, k: int, doc_ids: list[str] | None = None
) -> list[tuple[Document, float]]:
    """Return (chunk, similarity) pairs, most similar first."""
    return get_vector_store().similarity_search_with_relevance_scores(
        query, k=k, filter=_build_filter(doc_ids)
    )
