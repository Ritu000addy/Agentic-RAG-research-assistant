from fastapi import FastAPI
from pydantic import BaseModel

from ..agent.graph import build_graph

app = FastAPI(title="Research Paper Assistant")

graph = build_graph()


class Query(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(q: Query):
    out = graph.invoke({"question": q.question})
    return {
        "answer": out["answer"],
        "route": out["route"],
        "confidence": out["confidence"],
        "sources": out["sources"],
    }