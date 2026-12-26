from __future__ import annotations

from dataclasses import dataclass

import tiktoken

from .parsers import ParsedPaper

_enc = tiktoken.get_encoding("cl100k_base")

@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict


def _split_tokens(text: str, size: int, overlap: int) -> list[str]:
    tokens = _enc.encode(text, disallowed_special=())
    if len(tokens) <= size:
        return [text]
    step = size - overlap

    return [
        _enc.decode(tokens[i : i + size])
        for i in range(0, len(tokens), step)
        if tokens[i : i + size]
    ]


def chunk_paper(
    parsed: ParsedPaper, size: int = 400, overlap: int = 60
) -> list[Chunk]:
    p = parsed.paper
    base_meta = {
        "paper_id": p.id,
        "source": p.source,
        "title": p.title,
        "year": p.year,
        "doi": p.doi,
        "url": p.url,
        "parsed_from": parsed.parsed_from,
    }
    chunks: list[Chunk] = []

    for s_idx, section in enumerate(parsed.sections):
        for c_idx, piece in enumerate(_split_tokens(section.text, size, overlap)):
            chunks.append(
                Chunk(
                    id = f"{p.source}:{p.id}:s{s_idx}:c{c_idx}",
                    text= f"{p.title} | {section.heading}\n{piece}",
                    metadata= {**base_meta, "section": section.heading, "type": "text"},
                )
            )

    for t_idx, table in enumerate(parsed.tables):
        chunks.append(
            Chunk(
                id= f"{p.source}:{p.id}:t{t_idx}",
                text= f"{p.title} | Table\n{table[:3000]}",
                metadata= {**base_meta, "section": "Table", "type": "table"},
            )
        )

    return chunks