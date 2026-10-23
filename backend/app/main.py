"""FastAPI application: document ingestion + grounded question answering."""

import logging
import tempfile
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ollama import ResponseError

from app.config import get_settings
from app.graph import ask_question
from app.ingestion import SUPPORTED_EXTENSIONS, ingest_file
from app.schemas import (
    AskRequest,
    AskResponse,
    DocumentInfo,
    HealthResponse,
    UploadError,
    UploadResponse,
    UploadResult,
)
from app.vector_store import delete_document, list_documents

logger = logging.getLogger("rag")
settings = get_settings()

app = FastAPI(
    title="RAG Document Q&A Assistant",
    description="Ask questions about your PDF / text documents, answered locally with Ollama.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    available, ready = False, False
    try:
        resp = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=2.0)
        resp.raise_for_status()
        available = True
        names = [m.get("name", "") for m in resp.json().get("models", [])]
        ready = any(n == settings.ollama_model or n.startswith(f"{settings.ollama_model}:") for n in names)
    except Exception:  # noqa: BLE001 - health check must never raise
        pass
    return HealthResponse(
        status="ok" if available and ready else "degraded",
        ollama_available=available,
        ollama_model=settings.ollama_model,
        ollama_model_ready=ready,
    )


@app.post("/documents/upload", response_model=UploadResponse, tags=["documents"])
def upload_documents(files: list[UploadFile] = File(...)):
    max_bytes = settings.max_upload_mb * 1024 * 1024
    results: list[UploadResult] = []
    errors: list[UploadError] = []

    for upload in files:
        name = Path(upload.filename or "").name
        if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            errors.append(UploadError(
                filename=name or "unknown",
                error=f"Unsupported type. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
            ))
            continue
        data = upload.file.read()
        if not data:
            errors.append(UploadError(filename=name, error="File is empty."))
            continue
        if len(data) > max_bytes:
            errors.append(UploadError(filename=name, error=f"File exceeds {settings.max_upload_mb} MB."))
            continue

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_bytes(data)
            try:
                results.append(UploadResult(**ingest_file(path, name)))
            except ValueError as exc:
                errors.append(UploadError(filename=name, error=str(exc)))
            except Exception:  # noqa: BLE001
                logger.exception("Failed to ingest %s", name)
                errors.append(UploadError(filename=name, error="Failed to process this file."))

    if not results:
        raise HTTPException(400, "; ".join(f"{e.filename}: {e.error}" for e in errors))
    return UploadResponse(results=results, errors=errors)


@app.get("/documents", response_model=list[DocumentInfo], tags=["documents"])
def get_documents():
    return list_documents()


@app.delete("/documents/{doc_id}", tags=["documents"])
def remove_document(doc_id: str):
    removed = delete_document(doc_id)
    if removed == 0:
        raise HTTPException(404, "Document not found.")
    return {"deleted_chunks": removed}


@app.post("/ask", response_model=AskResponse, tags=["qa"])
def ask(req: AskRequest):
    try:
        result = ask_question(req.question.strip(), req.doc_ids)
    except (httpx.ConnectError, ConnectionError) as exc:
        raise HTTPException(
            503, f"Cannot reach Ollama at {settings.ollama_base_url}. Is `ollama serve` running?"
        ) from exc
    except ResponseError as exc:
        raise HTTPException(
            502, f"Ollama error: {exc}. Did you run `ollama pull {settings.ollama_model}`?"
        ) from exc
    return AskResponse(answer=result["answer"], sources=result["sources"], model=settings.ollama_model)
