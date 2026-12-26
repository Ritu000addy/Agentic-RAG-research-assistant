from __future__ import annotations

from sys import meta_path
from abc import ABC, abstractmethod
from dataclasses import dataclass

import chromadb, json, faiss
from pinecone import Pinecone, ServerlessSpec

from pathlib import Path
import numpy as np
import time

from ..config import settings
from ..ingestion.chunking import Chunk
from .embeddings import get_embeddings

@dataclass
class Hit:
    id: str
    text: str
    metadata: dict
    score: float


class VectorStore(ABC):
    @abstractmethod
    def add(
        self,
        chunks: list[Chunk]
    ) -> None:
        ...

    @abstractmethod
    def search(
        self,
        query: str,
        k: int = 5
    ) -> list[Hit]:
        ...

class ChromaStore(VectorStore):
    def __init__(
        self,
        name: str = "papers"
    ):
        client = chromadb.PersistentClient(path=settings.chroma_dir)
        self.col = client.get_or_create_collection(
            name,
            metadata={"hnsw:space": "cosine"}
        )
        self.emb = get_embeddings()

    def add(
        self,
        chunks: list[Chunk],
        batch: int = 64
    ) -> None:
        for i in range(0, len(chunks), batch):
            part= chunks[i : i + batch]
            texts = [c.text for c in part]
            self.col.upsert(
                ids= [c.id for c in part],
                documents= texts,
                embeddings= self.emb.embed_documents(texts),
                metadatas= [
                    {k: v for k, v in c.metadata.items() if v is not None}
                    for c in part
                ],
            )

    def search(
        self,
        query: str,
        k: int = 5
    ) -> list[Hit]:
        r = self.col.query(
            query_embeddings= [self.emb.embed_query(query)],
            n_results= k,
            include= ["documents", "metadatas", "distances"],
        )
        return [
            Hit(id=i, text=d, metadata=m, score=1 - dist)
            for i, d, m, dist in zip(
                r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0]
            )
        ]


class FaissStore(VectorStore):
    def __init__(
        self,
        path: str = "/data/faiss"
    ):
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path, self.meta_path= self.dir / "index.faiss",self.dir / "meta.json"
        self.emb = get_embeddings()
        self.index, self.items = None, []
        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            self.items = json.loads(self.meta_path.read_text(encoding="utf-8"))
        
    @staticmethod
    def _norm(v) -> np.ndarray:
        v = np.asarray(v, dtype="float32")
        faiss.normalize_L2(v)
        return v

    def add_vectors(
        self,
        ids,
        texts,
        metas,
        vectors
    ) -> None:
        have = {i["id"] for i in self.items}
        keep = [n for n, i in enumerate(ids) if i not in have]
        if not keep:
            return
        vecs = self._norm([vectors[n] for n in keep])
        if self.index is None:
            self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self.items += [{"id": ids[n], "text": texts[n], "metadata": metas[n]} for n in keep]
        faiss.write_index(self.index, str(self.index_path))
        self.meta_path.write_text(json.dumps(self.items), encoding="utf-8")

    def add(
        self,
        chunks: list[Chunk]
    ) -> None:
        texts = [c.text for c in chunks]
        self.add_vectors([c.id for c in chunks], texts, [c.metadata for c in chunks],
                        self.emb.embed_documents(texts))

    def search(
        self,
        query: str,
        k: int = 5
    ) -> list[Hit]:
        if self.index is None:
            return []
        D, I = self.index.search(self._norm([self.emb.embed_query(query)]), k)
        return [Hit(self.items[i]["id"], self.items[i]["text"], self.items[i]["metadata"], float(d))
                for d, i in zip(D[0], I[0]) if i >= 0]

class PineconeStore(VectorStore):
    def __init__(
        self,
        name: str | None = None
    ):
        self.name = name or settings.pinecone_index
        self.emb = get_embeddings()
        self.pc = Pinecone(api_key=settings.pinecone_api_key)
        if not self.pc.has_index(self.name):
            dim = len(self.emb.embed_query("dimension probe"))
            self.pc.create_index(
                name=self.name,
                dimension=dim,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            while not self.pc.describe_index(self.name).status["ready"]:
                time.sleep(2)
        self.index = self.pc.Index(self.name)

    def add_vectors(
        self,
        ids,
        texts,
        metas,
        vectors,
        batch: int = 100
    ) -> None:
        for i in range(0, len(ids), batch):
            self.index.upsert(
                vectors = [
                    {
                        "id": ids[j],
                        "values": list(map(float, vectors[j])),
                        "metadata": {**{k: v for k, v in metas[j].items() if v is not None}, "text": texts[j]},
                    }
                    for j in range(i, min(i + batch, len(ids)))
                ]
            )
        
    def add(
        self,
        chunks: list[Chunk]
    ) -> None:
        texts = [c.text for c in chunks]
        self.add_vectors([c.id for c in chunks], texts, [c.metadata for c in chunks],
                        self.emb.embed_documents(texts))

    def search(
        self,
        query: str,
        k: int = 5
    ) -> list[Hit]:
        r = self.index.query(
            vector = self.emb.embed_query(query),
            top_k = k,
            include_metadata = True
        )
        hits = []
        for m in r["matches"]:
            meta = dict(m["metadata"])
            text = meta.pop("text", "")
            hits.append(Hit(m["id"], text, meta, float(m["score"])))
        return hits


STORES = {"chroma": ChromaStore, "faiss": FaissStore, "pinecone": PineconeStore}

def get_store(
    name: str = "chroma"
) -> VectorStore:
    return STORES[name]()