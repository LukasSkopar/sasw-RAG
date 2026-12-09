"""Načítanie PDF dokumentov pomocou pypdf."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PdfPage:
    source_name: str
    page_number: int
    text: str
    path: str


class PdfLoadError(RuntimeError):
    """Chyba, ktorá bráni načítaniu celého priečinka PDF."""


def _clean_page_text(text: str) -> str:
    if not text:
        return ""
    # pypdf niekedy vráti veľa prázdnych riadkov a form-feedov.
    text = text.replace("\x00", " ").replace("\x0c", "\n")
    lines = [line.rstrip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line.strip()).strip()


def load_pdf_pages(pdf_dir: Path | str) -> tuple[list[PdfPage], list[str]]:
    """Načíta všetky PDF v priečinku po stranách.

    Poškodený alebo nečitateľný súbor sa preskočí a vráti sa varovanie.
    Ak priečinok neexistuje, vyhodí sa ``PdfLoadError``.
    """
    directory = Path(pdf_dir)
    if not directory.exists() or not directory.is_dir():
        raise PdfLoadError(f"Priečinok s PDF neexistuje: {directory}")

    pdf_files = sorted(path for path in directory.iterdir() if path.suffix.lower() == ".pdf")
    if not pdf_files:
        return [], [f"V priečinku {directory} sa nenašli žiadne PDF súbory."]

    pages: list[PdfPage] = []
    warnings: list[str] = []

    for pdf_path in pdf_files:
        try:
            reader = PdfReader(str(pdf_path))
        except Exception as exc:  # pypdf používa rôzne výnimky
            warnings.append(
                f"PDF {pdf_path.name} sa nepodarilo otvoriť a bolo preskočené: {exc}"
            )
            logger.warning("PDF sa nepodarilo otvoriť: %s", exc)
            continue

        if getattr(reader, "is_encrypted", False):
            try:
                # Skús prázdne heslo, inak súbor preskoč.
                reader.decrypt("")
            except Exception as exc:
                warnings.append(
                    f"PDF {pdf_path.name} je zašifrované a bolo preskočené: {exc}"
                )
                continue

        file_text_length = 0
        try:
            for page_index, pdf_page in enumerate(reader.pages, start=1):
                try:
                    extracted = pdf_page.extract_text() or ""
                except Exception as exc:
                    warnings.append(
                        f"PDF {pdf_path.name}, strana {page_index}: extrakcia textu zlyhala: {exc}"
                    )
                    continue
                cleaned = _clean_page_text(extracted)
                if not cleaned:
                    warnings.append(
                        f"PDF {pdf_path.name}, strana {page_index}: neobsahuje extrahovateľný text."
                    )
                    continue
                file_text_length += len(cleaned)
                pages.append(
                    PdfPage(
                        source_name=pdf_path.name,
                        page_number=page_index,
                        text=cleaned,
                        path=str(pdf_path),
                    )
                )
        except Exception as exc:
            warnings.append(
                f"PDF {pdf_path.name} sa nepodarilo kompletne prečítať a bolo preskočené: {exc}"
            )
            continue

        if file_text_length == 0:
            warnings.append(
                f"PDF {pdf_path.name} neobsahuje žiadny extrahovateľný text a bolo preskočené."
            )

    return pages, warnings
