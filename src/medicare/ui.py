"""Streamlit chat UI. Talks to the FastAPI backend over HTTP only.

Run: poetry run streamlit run src/medicare/ui.py
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
STATUS_LABELS = {
    "answered": None,
    "insufficient": "Nincs elegendő információ / Not enough information",
    "false_premise": "Téves előfeltevés / Unsupported premise",
}


def api() -> httpx.Client:
    return httpx.Client(base_url=API_URL, timeout=httpx.Timeout(300.0, connect=5.0))


def error_detail(response: httpx.Response) -> str:
    try:
        return str(response.json().get("detail", response.text))
    except ValueError:
        return response.text


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Források / Sources ({len(sources)})"):
        for s in sources:
            pages = (
                f"p. {s['page_start']}"
                if s["page_start"] == s["page_end"]
                else f"pp. {s['page_start']}–{s['page_end']}"
            )
            st.markdown(f"**{s['doc_name']}**, {pages} · score {s['score']:.2f}")
            st.text(s["text"])


def render_answer(message: dict) -> None:
    label = STATUS_LABELS.get(message.get("status", "answered"))
    if label:
        st.warning(label)
    st.markdown(message["content"])
    render_sources(message.get("sources", []))


def sidebar() -> None:
    st.sidebar.header("Dokumentumok / Documents")
    uploads = st.sidebar.file_uploader("PDF feltöltése", type=["pdf"], accept_multiple_files=True)
    if uploads and st.sidebar.button("Feldolgozás / Process"):
        with api() as client:
            for upload in uploads:
                with st.sidebar.status(f"{upload.name}…"):
                    try:
                        response = client.post(
                            "/documents",
                            files={"file": (upload.name, upload.getvalue(), "application/pdf")},
                        )
                    except httpx.HTTPError as exc:
                        st.sidebar.error(f"{upload.name}: backend unreachable ({exc})")
                        continue
                if response.is_success:
                    info = response.json()
                    st.sidebar.success(
                        f"{info['doc_name']}: {info['pages']} pages, {info['chunks']} chunks"
                    )
                else:
                    st.sidebar.error(f"{upload.name}: {error_detail(response)}")

    try:
        with api() as client:
            docs = client.get("/documents").json()
    except httpx.HTTPError as exc:
        st.sidebar.error(f"Backend unreachable at {API_URL}: {exc}")
        return
    if docs:
        for doc in docs:
            st.sidebar.markdown(f"- {doc['doc_name']} ({doc['chunks']} chunks)")
    else:
        st.sidebar.info("Még nincs feltöltött dokumentum. / No documents yet.")


def main() -> None:
    st.set_page_config(page_title="Mini tudásbázis", page_icon="📚")
    st.title("Mini tudásbázis / Mini knowledge base")
    sidebar()

    history: list[dict] = st.session_state.setdefault("history", [])
    for message in history:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                render_answer(message)
            else:
                st.markdown(message["content"])

    question = st.chat_input("Kérdezz a dokumentumokról… / Ask about the documents…")
    if not question:
        return
    history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Keresés… / Searching…"):
            try:
                with api() as client:
                    response = client.post("/chat", json={"question": question})
            except httpx.HTTPError as exc:
                st.error(f"Backend unreachable: {exc}")
                return
        if not response.is_success:
            st.error(f"Error {response.status_code}: {error_detail(response)}")
            return
        body = response.json()
        message = {
            "role": "assistant",
            "content": body["answer"],
            "status": body["status"],
            "sources": body["sources"],
        }
        render_answer(message)
        history.append(message)


main()
