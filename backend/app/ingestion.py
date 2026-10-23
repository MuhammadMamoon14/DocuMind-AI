"""Document loading and chunking, then storage in ChromaDB."""

import uuid
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.vector_store import add_chunks, delete_by_source

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def load_file(path: Path) -> list[Document]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(path))
        return [
            Document(page_content=page.extract_text() or "", metadata={"page": i})
            for i, page in enumerate(reader.pages)
        ]
    if ext in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        return [Document(page_content=text, metadata={})]
    raise ValueError(f"Unsupported file type: {ext or 'unknown'}")


def prepare_chunks(path: Path, original_name: str, doc_id: str) -> tuple[list[Document], int | None]:
    """Load a file and split it into clean, metadata-tagged chunks."""
    s = get_settings()
    pages = load_file(path)
    is_pdf = path.suffix.lower() == ".pdf"

    cleaned: list[Document] = []
    for page in pages:
        if not page.page_content.strip():
            continue
        meta = {"source": original_name, "doc_id": doc_id}
        if is_pdf and page.metadata.get("page") is not None:
            meta["page"] = int(page.metadata["page"]) + 1  # 1-indexed for humans
        cleaned.append(Document(page_content=page.page_content, metadata=meta))

    if not cleaned:
        raise ValueError(
            "No extractable text found (scanned or image-only PDFs are not supported)."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap, add_start_index=True
    )
    chunks = [c for c in splitter.split_documents(cleaned) if c.page_content.strip()]
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    return chunks, (len(pages) if is_pdf else None)


def ingest_file(path: Path, original_name: str) -> dict:
    """Chunk + embed + store a file. Re-uploading a file with the same name replaces it."""
    doc_id = uuid.uuid4().hex
    chunks, pages = prepare_chunks(path, original_name, doc_id)
    delete_by_source(original_name)
    add_chunks(chunks, doc_id)
    return {"doc_id": doc_id, "filename": original_name, "pages": pages, "chunks": len(chunks)}
