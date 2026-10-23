"""Pydantic request / response models for the API."""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    doc_ids: list[str] | None = Field(
        default=None, description="Restrict retrieval to these document IDs."
    )


class Source(BaseModel):
    source: str
    page: int | None = None
    chunk_index: int | None = None
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    model: str


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    chunks: int
    pages: int | None = None


class UploadResult(BaseModel):
    doc_id: str
    filename: str
    pages: int | None = None
    chunks: int


class UploadError(BaseModel):
    filename: str
    error: str


class UploadResponse(BaseModel):
    results: list[UploadResult]
    errors: list[UploadError] = []


class HealthResponse(BaseModel):
    status: str
    ollama_available: bool
    ollama_model: str
    ollama_model_ready: bool
