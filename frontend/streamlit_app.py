"""Streamlit UI for the RAG Document Q&A Assistant."""

import os

import requests
import streamlit as st

API_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="RAG Document Q&A", page_icon="📚", layout="wide")


# ---- API helpers ---------------------------------------------------------------------


def api_error(resp: requests.Response) -> str:
    try:
        return resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text


@st.cache_data(ttl=5, show_spinner=False)
def fetch_health():
    try:
        return requests.get(f"{API_URL}/health", timeout=4).json()
    except requests.RequestException:
        return None


def fetch_documents() -> list[dict]:
    try:
        resp = requests.get(f"{API_URL}/documents", timeout=15)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return []


# ---- session state -------------------------------------------------------------------

st.session_state.setdefault("messages", [])
st.session_state.setdefault("uploader_key", 0)

# ---- sidebar -------------------------------------------------------------------------

with st.sidebar:
    st.title("📚 RAG Q&A")
    health = fetch_health()
    if health is None:
        st.error(f"Backend unreachable at {API_URL}")
    else:
        if health["ollama_available"] and health["ollama_model_ready"]:
            st.success(f"Ollama ready · {health['ollama_model']}")
        elif health["ollama_available"]:
            st.warning(f"Model missing. Run: ollama pull {health['ollama_model']}")
        else:
            st.error("Ollama not running. Start it with: ollama serve")

    st.subheader("Upload documents")
    uploads = st.file_uploader(
        "PDF, TXT or Markdown",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )
    if st.button("Process documents", disabled=not uploads, use_container_width=True):
        files = [("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in uploads]
        with st.spinner("Chunking and embedding..."):
            try:
                resp = requests.post(f"{API_URL}/documents/upload", files=files, timeout=600)
            except requests.RequestException as exc:
                st.error(f"Upload failed: {exc}")
            else:
                if resp.ok:
                    data = resp.json()
                    for r in data["results"]:
                        st.success(f"{r['filename']}: {r['chunks']} chunks")
                    for e in data["errors"]:
                        st.warning(f"{e['filename']}: {e['error']}")
                    st.session_state.uploader_key += 1
                    st.rerun()
                else:
                    st.error(api_error(resp))

    st.subheader("Your documents")
    documents = fetch_documents()
    if not documents:
        st.caption("No documents yet. Upload one to get started.")
    for doc in documents:
        c1, c2 = st.columns([5, 1])
        pages = f" · {doc['pages']} pages" if doc.get("pages") else ""
        c1.markdown(f"**{doc['filename']}**  \n<small>{doc['chunks']} chunks{pages}</small>", unsafe_allow_html=True)
        if c2.button("🗑", key=f"del_{doc['doc_id']}", help="Delete document"):
            requests.delete(f"{API_URL}/documents/{doc['doc_id']}", timeout=30)
            st.rerun()

    st.subheader("Search scope")
    options = {d["filename"]: d["doc_id"] for d in documents}
    selected = st.multiselect("Limit to documents (empty = all)", list(options))

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---- chat ----------------------------------------------------------------------------


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, start=1):
            page = f" · page {s['page']}" if s.get("page") else ""
            st.markdown(f"**[{i}] {s['source']}**{page} · similarity {s['score']:.2f}")
            st.caption(s["snippet"] + ("..." if len(s["snippet"]) >= 300 else ""))


st.header("Ask your documents")
st.caption("Answers are generated locally by Llama 3.2 and grounded in your uploaded files.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_sources(msg.get("sources", []))

if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and thinking..."):
            try:
                payload = {"question": question, "doc_ids": [options[n] for n in selected] or None}
                resp = requests.post(f"{API_URL}/ask", json=payload, timeout=300)
                if resp.ok:
                    data = resp.json()
                    answer, sources = data["answer"], data["sources"]
                else:
                    answer, sources = f"⚠️ {api_error(resp)}", []
            except requests.RequestException as exc:
                answer, sources = f"⚠️ Could not reach the backend: {exc}", []
        st.markdown(answer)
        render_sources(sources)
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
