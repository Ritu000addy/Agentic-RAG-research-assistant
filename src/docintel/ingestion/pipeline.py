from __future__ import annotations

from pathlib import Path

from concurrent.futures import ThreadPoolExecutor, as_completed

from ..retrieval.stores import VectorStore
from .chunking import chunk_paper
from .fetchers import fetch_all, Paper
from .parsers import parse_paper, PDF_DIR, parse_pdf, ParsedPaper

TOPICS = [
    "optical coherence tomography retinal layer segmentation deep learning",
    "OCT macular edema intraretinal subretinal fluid segmentation",
    "optic nerve head OCT lamina cribrosa glaucoma deep learning",
    "choroid segmentation OCT",
    "topology consistent layer segmentation OCT",
    "anti-VEGF treatment response OCT biomarkers",
    "explainable AI ophthalmology OCT",
    "foundation model retinal imaging SAM",
    "retrieval augmented generation",
    "large language model evaluation",
    "intraretinal fluid subretinal fluid segmentation OCT deep learning",
    "retinal fluid segmentation RETOUCH challenge",
    "OCT diabetic macular edema fluid quantification",
]

def _existing(store) -> set[tuple[str, str]]:
    metas = store.col.get(include=["metadatas"])["metadatas"]
    return {
        (m["source"], m["paper_id"])
        for m in metas
    }

def _process(paper: Paper):
    return paper, chunk_paper(parse_paper(paper))

def ingest(
    store: VectorStore, 
    topics: list[str] = TOPICS,
    per_source: int = 10,
    workers: int = 8
) -> int:
    done = _existing(store)
    seen: set[str] = set()
    todo: list[Paper] = []

    for topic in topics:
        for p in fetch_all(topic, per_source):
            key = (p.doi or p.title).lower()
            if key in seen or (p.source, p.id) in done:
                continue
            seen.add(key)
            todo.append(p)
    print(f"{len(todo)} new papers to process")

    total = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_process, p) for p in todo]
        for f in as_completed(futures):
            try:
                paper, chunks = f.result()
                if chunks:
                    store.add(chunks)
                    total += len(chunks)
                    print(f"[{paper.source}] {paper.title[:60]} -> {len(chunks)} chunks")
            except Exception as e:
                print("SKIP:", e)

    return total


def ingest_pdf(
    store: VectorStore,
    name: str,
    data: bytes
) -> int:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    path = PDF_DIR / f"upload_{name}"
    path.write_bytes(data)
    sections, tables = parse_pdf(path)
    paper = Paper(id= name, source= "upload", title= Path(name).stem, abstract="")
    chunks = chunk_paper(ParsedPaper(paper, sections, tables, parsed_from="pdf"))
    if chunks:
        store.add(chunks)
    return len(chunks)