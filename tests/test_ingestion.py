from app.ingestion import prepare_chunks


def test_text_file_is_chunked_with_metadata(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text(("Retrieval augmented generation grounds answers in documents. " * 80), encoding="utf-8")

    chunks, pages = prepare_chunks(f, "notes.txt", "doc123")

    assert pages is None
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "notes.txt" for c in chunks)
    assert all(c.metadata["doc_id"] == "doc123" for c in chunks)
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_empty_file_raises(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("   \n", encoding="utf-8")
    try:
        prepare_chunks(f, "empty.txt", "x")
    except ValueError as exc:
        assert "No extractable text" in str(exc)
    else:
        raise AssertionError("expected ValueError")
