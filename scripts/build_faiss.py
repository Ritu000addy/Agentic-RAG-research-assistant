from src.docintel.retrieval.stores import FaissStore, get_store

d = get_store("chroma").col.get(include=["documents", "metadatas", "embeddings"])
fs = FaissStore()
fs.add_vectors(d["ids"], d["documents"], d["metadatas"], d["embeddings"])
print(len(fs.items), "vectors in FAISS")