"""Čistenie textu a chunkovanie PDF strán a ontologických záznamov."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable, Protocol

from . import config


@dataclass(frozen=True)
class SourceChunk:
    """Jeden indexovaný úryvok so zachovanou provenienciou."""

    source_type: str  # "pdf" alebo "ontology"
    source_name: str
    page_number: int | None
    entity_id: str | None
    record_type: str | None
    iri: str | None
    text: str

    @property
    def chunk_key(self) -> str:
        """Deterministický kľúč na deduplikáciu a idempotentnú indexáciu."""
        payload = "|".join(
            [
                self.source_type,
                self.source_name,
                str(self.page_number or ""),
                self.entity_id or "",
                self.record_type or "",
                self.iri or "",
                self.text,
            ]
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RecordLike(Protocol):
    source_name: str
    entity_id: str
    record_type: str
    iri: str
    text: str


_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_END = (". ", "! ", "? ", "; ", ".\n", "!\n", "?\n")


def clean_text(text: str) -> str:
    """Zjednotí biele znaky; zachová čitateľný súvislý text."""
    text = text.replace("\x00", " ")
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def split_text(
    text: str,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
    *,
    min_soft_cut_ratio: float = 0.62,
) -> list[str]:
    """Rozdelí text na približne ``chunk_size`` znakov s prekrytím.

    Hranica sa snaží padnúť na koniec vety alebo medzeru, aby úryvky nekončili
    uprostred slova. Prekrytie je v rozsahu 100–200 znakov pri predvolenom
    nastavení (150).
    """
    text = clean_text(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunk_size = max(200, chunk_size)
    overlap = max(0, min(overlap, chunk_size // 2))

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        hard_end = min(start + chunk_size, text_len)
        end = hard_end

        if hard_end < text_len:
            window = text[start:hard_end]
            best_cut = -1
            for marker in _SENTENCE_END:
                pos = window.rfind(marker)
                if pos > best_cut:
                    best_cut = pos + len(marker) - 1
            if best_cut < int(chunk_size * min_soft_cut_ratio):
                # Skús aspoň koniec slova.
                space = window.rfind(" ")
                if space >= int(chunk_size * min_soft_cut_ratio):
                    best_cut = space
            if best_cut > 0:
                end = start + best_cut

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = end - overlap
        if next_start <= start:
            next_start = start + max(1, chunk_size - overlap)

        # Posuň začiatok na najbližšiu medzeru, aby ďalší chunk nezačínal
        # uprostred slova. Nesmieme však preskočiť celý chunk.
        if next_start > 0:
            space = text.find(" ", next_start, min(end, text_len))
            if space != -1 and space + 1 < end:
                next_start = space + 1

        start = next_start

    # Odstráň prípadné úplne rovnaké susedné úryvky.
    unique: list[str] = []
    for chunk in chunks:
        if not unique or chunk != unique[-1]:
            unique.append(chunk)
    return unique


def chunk_pdf_pages(pages: Iterable[object]) -> list[SourceChunk]:
    """Vytvorí chunky po stranách PDF. Očakáva objekty s atribútmi
    ``source_name``, ``page_number`` a ``text``."""
    chunks: list[SourceChunk] = []
    for page in pages:
        text = getattr(page, "text", "")
        for piece in split_text(
            text,
            chunk_size=config.CHUNK_SIZE,
            overlap=config.CHUNK_OVERLAP,
        ):
            chunks.append(
                SourceChunk(
                    source_type="pdf",
                    source_name=getattr(page, "source_name"),
                    page_number=getattr(page, "page_number"),
                    entity_id=None,
                    record_type="pdf_page",
                    iri=None,
                    text=piece,
                )
            )
    return chunks


def chunk_ontology_records(records: Iterable[RecordLike]) -> list[SourceChunk]:
    """Prevedie čitateľné ontologické záznamy na indexované chunky.

    Krátke záznamy (typicky profil entity) zostávajú celé. Dlhé súhrny sa
    delia, pričom každá časť si zachová rovnakú entitu, typ aj IRI.
    """
    chunks: list[SourceChunk] = []
    for record in records:
        text = clean_text(record.text)
        if not text:
            continue
        if len(text) <= config.ONTOLOGY_CHUNK_SIZE:
            pieces = [text]
        else:
            pieces = split_text(
                text,
                chunk_size=config.ONTOLOGY_CHUNK_SIZE,
                overlap=config.ONTOLOGY_CHUNK_OVERLAP,
            )
        for index, piece in enumerate(pieces, start=1):
            if len(pieces) > 1:
                header = f"{record.entity_id} — časť {index}/{len(pieces)}. "
                piece = header + piece
            chunks.append(
                SourceChunk(
                    source_type="ontology",
                    source_name=record.source_name,
                    page_number=None,
                    entity_id=record.entity_id,
                    record_type=record.record_type,
                    iri=record.iri,
                    text=piece,
                )
            )
    return chunks


def deduplicate_chunks(chunks: Iterable[SourceChunk]) -> list[SourceChunk]:
    """Odstráni duplicitné chunky podľa stabilného kľúča."""
    seen: set[str] = set()
    result: list[SourceChunk] = []
    for chunk in chunks:
        key = chunk.chunk_key
        if key in seen:
            continue
        seen.add(key)
        result.append(chunk)
    return result
