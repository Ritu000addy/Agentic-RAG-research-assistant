from src.docintel.ingestion.pipeline import ingest
from src.docintel.retrieval.stores import get_store

n = ingest(get_store("chroma"))
print("total chunks:", n)