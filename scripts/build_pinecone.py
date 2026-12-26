from src.docintel.retrieval.stores import PineconeStore, get_store

d = get_store("chroma").col.get(include=["documents", "metadatas", "embeddings"])
ps = PineconeStore()
ps.add_vectors(d["ids"], d["documents"], d["metadatas"], d["embeddings"].tolist())
print(len(d["ids"]), "vectors uploaded")