from __future__ import annotations

from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from pydantic import BaseModel

from ..config import settings
from ..retrieval.hybrid import HybridRetriever
from ..retrieval.stores import get_store
from ..agent.llm import answer_llm_with_fallback, router_llm

import re


class Route(BaseModel):
    route: Literal["retrieve", "direct", "clarify"]

class State(TypedDict, total=False):
    question: str
    route: str
    hits: str
    answer: str
    confidence: float
    sources: list[dict]
    history: list
    only_upload: bool
    summary_paper: dict
    min_year: int
    source_filter: list


ROUTER_PROMPT = """
You route questions for a research-paper assistant (ophthalmology/OCT, medical AI, RAG, LLM evaluation).
- retrieve: needs facts from research papers
- summarize: asks to summarize a specific paper or document
- chitchat: greeting or asking what the assistant can do
- offtopic: general knowledge or anything unrelated to research papers (geography, sports, recipes, etc.)
- clarify: too vague to search
Question: {q}
Reply with exactly one word: retrieve, summarize, chitchat, offtopic, or clarify."""

ANSWER_PROMPT = """
Answer using ONLY the context. Cite sources like [1], [2]. If the context is insufficient, say so.
When asked about the latest or recent work, prefer the most recent years in the context and state the years.
Do not add any fact that is not in the context. Omit anything you cannot cite.

Context:
{ctx}

Question: {q}"""

SUMMARY_PROMPT = """Summarize this research paper for a PhD student, using ONLY the text below.
Use these headings: Objective, Data, Method, Key results (with numbers as written), Limitations.
If something is not stated, write "not reported". Do not add outside facts.

Title: {title} ({year})
Text:
{text}"""



def _text(msg) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")


def build_graph():
    corpus = get_store("chroma")
    retriever = HybridRetriever(get_store(settings.vector_backend), get_store("chroma"))
    router = router_llm()
    llm = answer_llm_with_fallback()

    def route_node(s: State) -> State:
        q = s["question"].lower().strip()
        if q in ("hi", "hello", "hey") or "what can you do" in q:
            return {"route": "chitchat"}
        if re.search(r"\bsummari[sz]e\b", q):
            return {"route": "summarize"}
        out = router.invoke(ROUTER_PROMPT.format(q=s["question"])).content.strip().lower()
        route = next((r for r in ("retrieve", "summarize", "chitchat", "offtopic", "clarify") if r in out), "retrieve")
        return {
            "route": route
        }

    def retrieve_node(s: State) -> State:
        only = s.get("only_upload", False)
        hits, per_paper = [], {}
        for h in retriever.search(s["question"], k=300 if only else 40, pool=300 if only else 40):
            if only and h.metadata["source"] != "upload":
                continue
            if (h.metadata.get("year") or 9999) < s.get("min_year", 0):
                continue
            if s.get("source_filter") and h.metadata["source"] not in s["source_filter"]:
                continue
            pid = h.metadata["paper_id"]
            if per_paper.get(pid, 0) >= 2:
                continue
            per_paper[pid] = per_paper.get(pid, 0) + 1
            if h.metadata["dense_score"] >= settings.relevance_threshold:
                hits.append(h)
        hits = hits[:8]
        if re.search(r"\b(latest|recent|newest|state[- ]of[- ]the[- ]art|sota)\b", s["question"], re.I):
            hits.sort(key=lambda h: h.metadata.get("year") or 0, reverse=True)

        return {"hits": hits[:6]}

    def generate_node(s: State) -> State:
        groups: dict[str, list] = {}
        for h in s["hits"]:
            groups.setdefault(f"{h.metadata['source']}:{h.metadata['paper_id']}", []).append(h)
        papers = list(groups.values())

        ctx = "\n\n".join(
            f"[{i+1}] {g[0].metadata['title']} (year {g[0].metadata.get('year')})\n"
            + "\n---\n".join(h.text for h in g)
            for i, g in enumerate(papers)
        )
        answer = _text(llm.invoke(ANSWER_PROMPT.format(ctx=ctx, q=s["question"])))
        top = [h.metadata["dense_score"] for h in s["hits"][:3]]
        sources = [
            {
                "n": i + 1,
                "title": f"{g[0].metadata['title']} ({g[0].metadata.get('year')})",
                "raw_title": g[0].metadata["title"],
                "year": g[0].metadata.get("year"),
                "doi": g[0].metadata.get("doi"),
                "section": ", ".join(sorted({h.metadata["section"] for h in g})),
                "url": g[0].metadata.get("url"),
            }
            for i, g in enumerate(papers)
        ]
        return {"answer": answer, "confidence": round(sum(top) / len(top), 2), "sources": sources}

    def insufficient_node(s: State) -> State:
        return {
            "answer": "I couldn't find enough relevant evidence in the indexed papers.",
            "confidence": 0.0,
            "sources": []
        }
    
    def chitchat_node(s: State) -> State:
        msg = (
            "You are a research assistant that answers questions from indexed ophthalmology/OCT "
            "and AI research papers, with citations. Reply to this in at most 2 sentences: "
            + s["question"]
        )
        return {"answer": _text(llm.invoke(msg)), "confidence": 1.0, "sources": []}

    def offtopic_node(s: State) -> State:
        return {
            "answer": "That is outside the indexed research papers. I can help with questions about "
                      "OCT/retinal imaging, medical AI, RAG, and LLM evaluation, with citations.",
            "confidence": 1.0,
            "sources": [],
        }

    def clarify_node(s: State) -> State:
        msg = f"Ask the user ONE short clarifying question for this vague request: {s['question']}"
        return {
            "answer": _text(llm.invoke(msg)),
            "confidence": 1.0,
            "sources": []
        }

    def rewrite_node(s: State) -> State:
        hist = s.get("history") or []
        if not hist:
            return {}
        convo = "\n".join(f"User: {h['q']}\nAssistant: {h['a']}" for h in hist)
        prompt = (
            "Rewrite the last user question as a standalone question using the conversation. "
            "If it is already standalone, return it unchanged. Reply with the question only.\n\n"
            f"{convo}\nUser: {s['question']}"
        )
        return {"question": _text(llm.invoke(prompt)).strip()}

    def summarize_node(s: State) -> State:
        only = s.get("only_uploads", False)
        top = None
        for h in retriever.search(s["question"], k=300 if only else 10, pool=300 if only else 20):
            if only and h.metadata["source"] != "upload":
                continue
            top = h
            break
        if top is None:
            return {"answer": "I couldn't find that paper in the index.", "confidence": 0.0, "sources": []}

        m = top.metadata
        r = corpus.col.get(
            where={"$and": [{"source": m["source"]}, {"paper_id": m["paper_id"]}]},
            include=["documents", "metadatas"],
        )
        order = {"Abstract": 0, "Introduction": 1, "Methods": 2, "Method": 2, "Results": 3, "Discussion": 4, "Conclusions": 5}
        items = sorted(zip(r["documents"], r["metadatas"]), key=lambda x: order.get(x[1].get("section"), 6))
        text = "\n---\n".join(d for d, _ in items)[:14000]
        answer = _text(llm.invoke(SUMMARY_PROMPT.format(title=m["title"], year=m.get("year"), text=text)))
        return {
            "answer": answer,
            "confidence": round(top.metadata.get("dense_score", 0.0), 2),
            "sources": [{"n": 1, "title": f"{m['title']} ({m.get('year')})", "section": "full paper", "url": m.get("url")}],
        }

    g = StateGraph(State)
    for name, fn in [
        ("route", route_node), 
        ("retrieve", retrieve_node), 
        ("generate", generate_node),
        ("insufficient", insufficient_node),
        ("chitchat", chitchat_node),
        ("offtopic", offtopic_node),
        ("clarify", clarify_node),
        ("rewrite", rewrite_node),
        ("summarize", summarize_node)
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "route")
    g.add_conditional_edges(
        "route",
        lambda s: s["route"],
        {"retrieve": "retrieve", "summarize": "summarize", "chitchat": "chitchat", "offtopic": "offtopic", "clarify": "clarify"}
    )
    g.add_conditional_edges(
        "retrieve",
        lambda s: "generate" if s["hits"] else "insufficient"
    )
    for n in ("generate", "insufficient", "chitchat", "offtopic", "clarify", "summarize"):
        g.add_edge(n, END)
    return g.compile()