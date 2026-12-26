from src.docintel.retrieval.stores import get_store

store = get_store("chroma")
for q in [
    "retinal layer segmentation ground truth",
    "how is groundedness of RAG answers evaluated",
    "predicting response to anti-VEGF therapy",
]:
    print("\n", q)
    for h in store.search(q, 3):
        print(round(h.score, 3), h.metadata["source"], h.metadata["title"][:55], "|", h.metadata["section"])