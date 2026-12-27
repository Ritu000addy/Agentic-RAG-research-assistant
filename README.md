# Research Paper Assistant: Agentic RAG for Ophthalmic AI Literature

Agentic RAG system that answers questions over ~270 papers on OCT/retinal imaging, medical AI,
and LLM evaluation, with citations, confidence scores, and paper summaries.

## Features
- LangGraph agent that routes each query: retrieve, summarize, chit-chat, off-topic, or clarify
- Hybrid retrieval: dense vectors (Chroma / FAISS / Pinecone, swappable) + BM25, fused with reciprocal rank fusion
- Multi-source ingestion: arXiv, PubMed, Europe PMC (full-text XML) with parallel PDF parsing
- Cited answers (one citation per paper), similarity-based confidence, year/source filters
- Conversational follow-ups, PDF upload, BibTeX export, corpus explorer dashboard
- Evaluation with LangSmith: correctness, groundedness, retrieval hit rate
- FastAPI endpoint and Streamlit UI; Docker-ready

## Architecture
Fetchers → parsers → chunking → embeddings (fastembed BGE) → vector store → hybrid retriever → LangGraph agent (Groq router, Gemini answers, Groq fallback) → Streamlit / FastAPI

## Evaluation (18 questions: lookups, multi-paper synthesis, not-in-corpus, off-topic) ; LLM-as-judge
| Metric | Score |
|---|---|
| Correctness | 0.94 |
| Groundedness | 0.83 |
| Retrieval hit | 1.00 |

## Deployment
Dockerized (Python 3.12, uv). The prebuilt Chroma index and the embedding model are baked into the image;
API keys are provided as Space secrets. Deployed on Hugging Face Spaces (Docker SDK).

## Limitations
- Text-based PDFs only (no OCR for scanned files)
- LLM answers must be verified against the cited paper
- Free-tier API rate limits apply; the app falls back across providers

## Stack
Python, LangChain, LangGraph, Gemini, Groq, fastembed, Chroma, FAISS, Pinecone, BM25, FastAPI, Streamlit, LangSmith, Docker