from __future__ import annotations

from os import name
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import feedparser
import httpx

import time
import re

def _get(
    url: str,
    params: dict,
    timeout: int = 30,
    retries: int = 3
) -> httpx.Response:
    for attempt in range(retries):
        try:
            r = httpx.get(url, params=params, timeout=timeout, follow_redirects=True)
            r.raise_for_status()
            return r
        except httpx.HTTPError:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))

@dataclass
class Paper:
    id: str
    source: str
    title: str
    abstract: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    pdf_url: str | None = None
    url: str | None = None
    pmcid: str | None = None


class BaseFetcher(ABC):
    name: str

    @abstractmethod
    def search(
        self,
        query: str,
        max_results: int = 20
    ) -> list[Paper]:
        ...


class ArxivFetcher(BaseFetcher):
    name = "arxiv"
    API = "https://export.arxiv.org/api/query"

    def search(
        self,
        query: str,
        max_results: int = 20
    ) -> list[Paper]:
        q = query if ":" in query else f'all:"{query}"'
        params = {
            "search_query": q,
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
        }
        r = _get(
            self.API,
            params
        )

        feed = feedparser.parse(r.text)

        papers = []
        for e in feed.entries:
            pdf = next(
                (l.href for l in e.get("links", []) if l.get("type") == "application/pdf"),
            )
            papers.append(
                Paper(
                    id = e.id.split("/abs/")[-1],
                    source= self.name,
                    title= " ".join(e.title.split()),
                    abstract= " ".join(e.summary.split()),
                    authors= [a.name for a in e.get("authors", [])],
                    year= int(e.published[:4]),
                    doi = e.get("arxiv_doi"),
                    pdf_url= pdf,
                    url= e.link,
                )
            )
        return papers


class PubMedFetcher(BaseFetcher):
    name= "pubmed"
    BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    def search(
        self,
        query: str,
        max_results: int = 20
    ) -> list[Paper]:
        s = _get(
            f"{self.BASE}/esearch.fcgi",
            {"db": "pubmed", "term": query, "retmax": max_results, "retmode": "json"},     
        )
        
        ids = s.json()["esearchresult"]["idlist"]
        if not ids:
            return []

        f = _get(
            f"{self.BASE}/efetch.fcgi",
            {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"},
            timeout= 60,
        )
        
        root = ET.fromstring(f.text)

        papers = []
        for art in root.findall(".//PubmedArticle"):
            pmid = art.findtext(".//PMID")
            title = "".join(art.find(".//ArticleTitle").itertext()).strip()
            abstract = " ".join(
                "".join(t.itertext()).strip() for t in art.findall(".//AbstractText")
            )
            authors = [
                f"{a.findtext('ForeName', '')} {a.findtext('LastName', '')}".strip()
                for a in art.findall(".//Author")
                if a.findtext("LastName")
            ]
            year = art.findtext(".//PubDate/Year")
            doi = next(
                (i.text for i in art.findall(".//ArticleId") if i.get("IdType") == "doi"),
                None,
            )
            papers.append(
                Paper(
                    id= pmid,
                    source= self.name,
                    title= title,
                    abstract= abstract,
                    authors= authors,
                    year= int(year) if year else None,
                    doi= doi,
                    url= f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                )
            )
        return papers


class EuropePMCFetcher(BaseFetcher):
    name = "europepmc"
    API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    def search(
        self,
        query:str,
        max_results: int = 20
    ) -> list[Paper]:
        r = _get(
            self.API,
            {
                "query": f"({query}) AND OPEN_ACCESS:y",
                "resultType": "core",
                "format": "json",
                "pageSize": max_results,
            },
            timeout= 60,
        )
        papers = []
        for x in r.json().get("resultList", {}).get("result", []):
            urls = x.get("fullTextUrlList", {}).get("fullTextUrl", [])
            pdf = next(
                (u["url"] for u in urls if u.get("documentStyle") == "pdf"
                and u.get("availability") in ("Open access", "Free")),
                None,
            )
            year = x.get("pubYear")
            papers.append(
                Paper(
                    id= f"{x.get('source')}{x.get('id')}",
                    source=self.name,
                    title=re.sub(r"<[^>]+>", "", x.get("title", "")).strip(),
                    abstract=re.sub(r"<[^>]+>", "", x.get("abstractText", "")).strip(),
                    authors=[a.strip() for a in x.get("authorString", "").split(",") if a.strip()],
                    year=int(year) if year else None,
                    doi=x.get("doi"),
                    pdf_url=pdf,
                    url=f"https://europepmc.org/article/{x.get('source')}/{x.get('id')}",
                    pmcid=x.get("pmcid"),
                )
            )
        return papers



FETCHERS: dict[str, BaseFetcher] = {
    f.name: f for f in (ArxivFetcher(), EuropePMCFetcher(), PubMedFetcher())
}


def fetch_all(
    query: str,
    max_per_source: int = 20
) -> list[Paper]:
    results: list[Paper] = []
    for fetcher in FETCHERS.values():
        try:
            results.extend(fetcher.search(query, max_per_source))
        except Exception as e:
            print(f"SKIP {fetcher.name} for '{query}': {e}")
        time.sleep(0.5)
    return results