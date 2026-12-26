from src.docintel.ingestion.fetchers import ArxivFetecher
from src.docintel.ingestion.parsers import parse_paper
from src.docintel.ingestion.chunking import chunk_paper

p = ArxivFetecher().search("optical coherence tomography", 1)[0]
chunks = chunk_paper(parse_paper(p))
print(len(chunks), "chunks")
print(chunks[3].id)
print(chunks[3].text[:300])
print(chunks[3].metadata)