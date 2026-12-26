import time

from src.docintel.retrieval.stores import get_store

q = "retinal fluid segmentation deep learning"
for name in ("chroma", "faiss", "pinecone"):
    store = get_store(name)
    t = time.time()
    hits = store.search(q, 3)
    print(f"\n{name} ({(time.time() - t) * 1000:.0f} ms)")
    for h in hits:
        print(" ", round(h.score, 3), h.metadata["title"][:60])