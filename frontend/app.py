import os

import requests
import streamlit as st

# Locally: talk to uvicorn on 8000. In Docker we'll set BACKEND_URL=http://backend:8000
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Document Q&A (RAG)", page_icon=":material/description:")

# Chat history survives reruns because it lives in session_state
if "messages" not in st.session_state:
    st.session_state.messages = []


def api_get(path: str) -> dict:
    response = requests.get(f"{BACKEND_URL}{path}", timeout=10)
    response.raise_for_status()
    return response.json()


def error_detail(response: requests.Response) -> str:
    """Pull FastAPI's error message out of a failed response."""
    try:
        return response.json().get("detail", response.text)
    except ValueError:
        return response.text


def show_sources(sources: list[dict] | None) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", icon=":material/menu_book:"):
        for s in sources:
            st.markdown(f"**[{s['id']}] {s['source']}**, page {s['page']} · distance {s['distance']}")
            st.caption(s["snippet"])


# ---------------- Sidebar: status, upload, settings ----------------
with st.sidebar:
    st.header("Documents")

    # 1. Check that the backend is reachable before showing anything else
    try:
        health = api_get("/health")
        stats = api_get("/stats")
    except requests.exceptions.RequestException:
        st.error(f"Start the backend, then refresh this page. URL: {BACKEND_URL}",
                 title="Backend not reachable", icon=":material/cloud_off:")
        st.stop()  # don't render the rest of the app

    st.success(f"{stats['chunks_in_db']} chunks indexed", title="Backend connected",
               icon=":material/check_circle:")
    if not health["openai_key_loaded"]:
        st.warning("Check the .env file.", title="OpenAI key not loaded", icon=":material/key:")

    # 2. Upload a document to the backend
    uploaded = st.file_uploader("Upload a document", type=["pdf", "txt", "md"])
    if uploaded and st.button("Upload and index", icon=":material/upload:", width="stretch"):
        with st.spinner("Extracting, chunking and embedding..."):
            response = requests.post(
                f"{BACKEND_URL}/upload",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                timeout=300,
            )
        if response.ok:
            data = response.json()
            st.success(f"{data['pages']} pages, {data['chunks_stored']} chunks",
                       title=f"Indexed {data['filename']}", icon=":material/task_alt:")
        else:
            st.error(error_detail(response), title="Upload failed", icon=":material/error:")

    st.divider()

    # 3. Settings
    k = st.slider("Chunks to retrieve (k)", min_value=1, max_value=10, value=4,
                  help="How many document chunks are sent to the LLM for each question")
    if st.button("Clear chat", icon=":material/delete:", width="stretch"):
        st.session_state.messages = []
        st.rerun()


# ---------------- Main area: chat ----------------
st.title("Ask your documents")
st.caption("Answers come only from the files you upload, with sources you can check.")

# Redraw the whole conversation on every rerun
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("sources"))

# New question
if prompt := st.chat_input("Ask a question about your documents", submit_mode="disable"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        sources = []
        with st.spinner("Searching documents and thinking..."):
            try:
                response = requests.post(
                    f"{BACKEND_URL}/query",
                    json={"question": prompt, "k": k},
                    timeout=120,
                )
                if response.ok:
                    data = response.json()
                    answer, sources = data["answer"], data["sources"]
                else:
                    answer = f"Backend error: {error_detail(response)}"
            except requests.exceptions.RequestException as e:
                answer = f"Could not reach the backend: {e}"

        st.markdown(answer)
        show_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})