from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
import httpx

from .fetchers import Paper

import xml.etree.ElementTree as ET


PDF_DIR = Path("data/pdfs")

SECTION_RE = re.compile(
    r"^(?:\d+\.?s+)?(abstract|introduction|related work|background|"
    r"materials and methods|methods?|methodology|experiments?|results?|"
    r"discussion|conclusions?|references)\s*$",
    re.IGNORECASE,
)

@dataclass
class Section:
    heading: str
    text: str

@dataclass
class ParsedPaper:
    paper: Paper
    sections: list[Section]
    tables: list[str] = field(default_factory=list)
    parsed_from: str = "abstract"

def download_pdf(paper: Paper) -> Path | None:
    if not paper.pdf_url:
        return None
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^\w.-]", "_", f"{paper.source}_{paper.id}")
    path = PDF_DIR / f"{safe_id}.pdf"
    if path.exists():
        return path
    try:
        r = httpx.get(paper.pdf_url, timeout=20, follow_redirects=True)
        r.raise_for_status()
    except httpx.HTTPError:
        return None
    path.write_bytes(r.content)
    return path


def _split_sections(text: str) -> list[Section]:
    sections: list[Section] = []
    heading, buf = "Front matter", []
    for line in text.splitlines():
        m = SECTION_RE.match(line.strip())
        if m:
            if buf:
                sections.append(Section(heading, "\n".join(buf).strip()))
            heading, buf = m.group(1).title(), []
        else:
            buf.append(line)
    if buf:
        sections.append(Section(heading, "\n".join(buf).strip()))
    
    # drop references and empty sections
    return [s for s in sections if s.text and s.heading.lower() != "references"]


def parse_pdf(path: Path) -> tuple[list[Section], list[str]]:
    full_text, tables = [], []
    with pymupdf.open(path) as doc:
        for page in doc:
            if page.number >= 12:
                break
            full_text.append(page.get_text("text"))
            try:
                for t in page.find_tables().tables:
                    md = t.to_markdown()
                    if md.strip():
                        tables.append(md)
            except Exception:
                pass
    return _split_sections("\n".join(full_text)), tables


def parse_europepm_xml(paper: Paper) -> list[Section] | None:
    try:
        r = httpx.get(
            f"https://www.ebi.ac.uk/europepmc/webservices/rest/{paper.pmcid}/fullTextXML",
            timeout=30,
        )
        r.raise_for_status()
        root = ET.fromstring(r.text)
    except Exception:
        return None
    sections = []
    for sec in root.findall(".//body/sec"):
        title = (sec.findtext("title") or "Section").strip().title()
        text = " ".join("".join(p.itertext()).strip() for p in sec.iter("p"))
        if text:
            sections.append(Section(title, text))
    return sections or None


def parse_paper(paper: Paper) -> ParsedPaper:
    if paper.source == "europepmc" and paper.pmcid:
        secs = parse_europepm_xml(paper)
        if secs:
            return ParsedPaper(paper, secs, [], parsed_from="fulltext")
    path = download_pdf(paper)
    if path:
        try:
            sections, tables = parse_pdf(path)
            if sections:
                return ParsedPaper(paper, sections, tables, parsed_from="pdf")
        except Exception:
            pass        # fall back to abstract below

    return ParsedPaper(paper, [Section("Abstract", paper.abstract)])