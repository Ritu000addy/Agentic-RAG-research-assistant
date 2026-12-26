from collections import Counter
from src.docintel.retrieval.stores import get_store

metas = get_store("chroma").col.get(include=["metadatas"])["metadatas"]
print(len(metas), "chunks")
print(Counter(m["source"] for m in metas))
print(Counter(m["parsed_from"] for m in metas))
print(len({(m["source"], m["paper_id"]) for m in metas}), "papers")