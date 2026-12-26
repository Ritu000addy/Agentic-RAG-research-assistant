from src.docintel.ingestion.fetchers import ArxivFetecher
from src.docintel.ingestion.parsers import parse_paper

for p in ArxivFetecher().search("optical coherence tomography", 2):
    print(p.title, "|", parse_paper(p).parsed_from)