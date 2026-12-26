from src.docintel.retrieval.stores import get_store

get_store("chroma").col.delete(where={"source": "europepmc"})

print("done")