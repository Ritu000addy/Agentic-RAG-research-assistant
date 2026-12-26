from attr.filters import include
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd 
import streamlit as st 

from src.docintel.agent.graph import build_graph
from src.docintel.ingestion.pipeline import ingest_pdf
from src.docintel.retrieval.stores import get_store

st.set_page_config(page_title="Research Paper Assistant", layout="wide")
st.title("Research Paper Assistant")
st.caption("Agentic RAG over ophthalmology/OCT and AI research papers")

@st.cache_resource
def get_app():
    return build_graph()

@st.cache_data
def load_corpus() -> pd.DataFrame:
    metas = get_store("chroma").col.get(include=["metadatas"])["metadatas"]
    return pd.DataFrame(metas)

def bibtex(history) -> str:
    seen, entries = set(), []
    for item in history:
        for s in item["sources"]:
            t = s.get("raw_title") or s["title"]
            if t in seen:
                continue
            seen.add(t)
            key = f"ref{len(entries) + 1}"
            fields = [f" title = {{{t}}}", f"  year = {{{s.get('year') or ''}}}"]
            if s.get("doi"):
                fields.append(f"   doi = {{{s['doi']}}}")
            if s.get("url"):
                fields.append(f"   url = {{{s['url']}}}")
            entries.append("@article{" + key + ",\n" + ",\n".join(fields) + "\n}")
    return "\n\n".join(entries)


if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Search filters")
    min_year = st.slider("Published from year", 2015, 2026, 2022)
    sources = st.multiselect("Sources", ["arxiv", "europepmc", "pubmed", "upload"],
                             default=["arxiv", "europepmc", "pubmed", "upload"])
    only_uploads = st.checkbox("Search only my uploads")

    st.header("Add your own PDFs")
    files = st.file_uploader("Text-based PDFs only", type="pdf", accept_multiple_files=True)
    if files and st.button("Index uploads"):
        store = get_store("chroma")
        n = sum(ingest_pdf(store, f.name, f.getvalue()) for f in files)
        get_app.clear()
        load_corpus.clear()
        st.success(f"Indexed {n} chunks")

    if st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()


tab_chat, tab_corpus = st.tabs(["Chat", "Corpus explorer"])


with tab_chat:
    for item in st.session_state.history:
        with st.chat_message("user"):
            st.write(item["q"])
        with st.chat_message("assistant"):
            st.write(item["answer"])
            st.caption(f"route: {item['route']} | confidence: {item['confidence']}")
            for s in item["sources"]:
                link = f"[{s['title']}]({s['url']})" if s.get("url") else s["title"]
                st.markdown(f"[{s['n']}] {link} . {s['section']}")

    if st.session_state.history:
        bib = bibtex(st.session_state.history)
        if bib:
            st.download_button("Download BibTeX of cited papers", bib, "references.bib")


    q = st.chat_input("Ask about the papers, or say 'summarize <paper title>'...")
    if q:
        hist = [{"q": h["q"], "a": h["answer"][:300]} for h in st.session_state.history[-3:]]
        with st.spinner("Thinking..."):
            out = get_app().invoke({
                "question": q, "history": hist, "only_uploads": only_uploads,
                "min_year": min_year, "source_filter": sources,
            })
        st.session_state.history.append(
            {
                "q": q,
                "answer": out["answer"],
                "route": out["route"],
                "confidence": out["confidence"],
                "sources": out["sources"],
            })
        st.rerun()


with tab_corpus:
    df = load_corpus()
    papers = df.drop_duplicates(["source", "paper_id"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Papers", len(papers))
    c2.metric("Chunks", len(df))
    c3.metric("Full-text papers", int((papers["parsed_from"] != "abstract").sum()))

    left, right = st.columns(2)
    with left:
        st.subheader("Most common sections")
        st.bar_chart(df["section"].value_counts().head(10))
    with right:
        st.subheader("Parsed from")
        st.bar_chart(papers["parsed_from"].value_counts())

    st.subheader("Browse papers")
    term = st.text_input("Filter by title")
    view = papers[["title", "year", "source", "parsed_from", "url"]]
    if term:
        view = view[view["title"].str.contains(term, case=False, na=False)]
    st.dataframe(view, use_container_width=True, hide_index=True)