from fastapi.testclient import TestClient

from app import main

client = TestClient(main.app)


def test_health_never_raises():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] in {"ok", "degraded"}


def test_list_documents(monkeypatch):
    monkeypatch.setattr(
        main, "list_documents", lambda: [{"doc_id": "a", "filename": "x.txt", "chunks": 3, "pages": None}]
    )
    r = client.get("/documents")
    assert r.status_code == 200 and r.json()[0]["filename"] == "x.txt"


def test_upload_rejects_unsupported_type():
    r = client.post("/documents/upload", files=[("files", ("evil.exe", b"MZ", "application/octet-stream"))])
    assert r.status_code == 400
    assert "Unsupported" in r.json()["detail"]


def test_upload_success(monkeypatch):
    monkeypatch.setattr(
        main, "ingest_file",
        lambda path, name: {"doc_id": "d1", "filename": name, "pages": None, "chunks": 2},
    )
    r = client.post("/documents/upload", files=[("files", ("a.txt", b"hello world", "text/plain"))])
    assert r.status_code == 200
    assert r.json()["results"][0]["chunks"] == 2


def test_ask(monkeypatch):
    monkeypatch.setattr(
        main, "ask_question",
        lambda q, ids: {"answer": "42", "sources": [{"source": "a.txt", "score": 0.9, "snippet": "..."}]},
    )
    r = client.post("/ask", json={"question": "meaning of life?"})
    assert r.status_code == 200 and r.json()["answer"] == "42"


def test_ask_validates_input():
    assert client.post("/ask", json={"question": ""}).status_code == 422
