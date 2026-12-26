from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from .stores import ChromaStore, Hit


def _tok(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    def __init__(
        self,
        dense_store,
        corpus_store: ChromaStore
    ):
        self.dense = dense_store
        data = corpus_store.col.get(include= ["documents", "metadatas"])
        self.ids = data["ids"]
        self.docs = data["documents"]
        self.metas = data["metadatas"]
        self.bm25 = BM25Okapi([_tok(d) for d in self.docs])

    def search(
        self,
        query: str,
        k: int = 5,
        pool: int = 20,
        rrf_k: int = 60
    ) -> list[Hit]:
        dense = self.store.search(query, pool)
        scores = self.bm25.get_scores(_tok(query))
        sparse_top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:pool]

        fused: dict[str, float] = {}
        dense_score: dict[str, float] = {}
        for rank, h in enumerate(dense):
            fused[h.id] = fused.get(h.id, 0) + 1 / (rrf_k + rank + 1)
            dense_score[h.id] = h.score
        for rank, i in enumerate(sparse_top):
            fused[self.ids[i]] = fused.get(self.ids[i], 0) + 1 / (rrf_k + rank + 1)

        pos = {cid: n for n , cid in enumerate(self.ids)}
        best = sorted(fused, key=fused.get, reverse=True)[:k]

        return [
            Hit(
                id=cid,
                text=self.docs[pos[cid]],
                metadata={**self.metas[pos[cid]], "dense_score": dense_score.get(cid, 0.0)},
                score=fused[cid],
            )
            for cid in best
        ]