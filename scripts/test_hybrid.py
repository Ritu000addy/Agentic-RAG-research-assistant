from src.docintel.retrieval.stores import get_store
from src.docintel.retrieval.hybrid import HybridRetriever

r = HybridRetriever(get_store("chroma"))
for q in ["U-Net retinal layer segmentation", "RAGAS groundedness faithfulness"]:
    print("\n", q)
    for h in r.search(q, 4):
        print(round(h.score, 4), round(h.metadata["dense_score"], 2), h.metadata["title"][:55], "|", h.metadata["section"])