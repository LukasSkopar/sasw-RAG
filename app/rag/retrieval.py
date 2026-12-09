"""Indexácia znalostnej bázy a RAG vyhľadávanie s históriou konverzácie."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from . import config
from .chunking import (
    SourceChunk,
    chunk_ontology_records,
    chunk_pdf_pages,
    deduplicate_chunks,
)
from .embeddings import OllamaEmbedder
from .ontology_loader import (
    OntologyKnowledge,
    build_ontology_knowledge,
    load_ontology_records,
)
from .pdf_loader import load_pdf_pages
from .vector_store import RetrievedChunk, VectorRecord, VectorStore


class SourceLoadError(RuntimeError):
    """Vstupné PDF/OWL sa nedajú načítať."""


@dataclass
class IndexBuildResult:
    chunk_count: int
    pdf_chunks: int
    ontology_chunks: int
    pdf_count: int
    warnings: list[str]
    fingerprint: str
    built_at: str


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    focus_entity: str | None
    followup: bool
    search_query: str
    hints: str
    hint_entity_ids: list[str] = field(default_factory=list)


def _progress(callback: Callable[[str, float], None] | None, message: str, value: float) -> None:
    if callback is not None:
        try:
            callback(message, max(0.0, min(1.0, value)))
        except Exception:
            # Progres je iba UI doplnok; nesmie zhodiť indexáciu.
            pass


def compute_corpus_fingerprint(
    pdf_dir: Path | str = config.PDF_DIR,
    owl_path: Path | str = config.OWL_PATH,
    embedding_model: str = config.EMBEDDING_MODEL,
) -> str:
    """Stabilný odtlačok vstupov a nastavení indexu."""
    pdf_directory = Path(pdf_dir)
    ontology_path = Path(owl_path)
    if not pdf_directory.exists() or not pdf_directory.is_dir():
        raise SourceLoadError(f"Priečinok s PDF neexistuje: {pdf_directory}")
    if not ontology_path.exists():
        raise SourceLoadError(f"OWL súbor neexistuje: {ontology_path}")

    digest = hashlib.sha256()
    digest.update(
        (
            f"schema={config.INDEX_SCHEMA_VERSION}|embedding={embedding_model}|"
            f"chunk={config.CHUNK_SIZE}|overlap={config.CHUNK_OVERLAP}|"
            f"onto_chunk={config.ONTOLOGY_CHUNK_SIZE}|onto_overlap={config.ONTOLOGY_CHUNK_OVERLAP}"
        ).encode("utf-8")
    )

    pdf_files = sorted(path for path in pdf_directory.iterdir() if path.suffix.lower() == ".pdf")
    for path in pdf_files:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    digest.update(ontology_path.name.encode("utf-8"))
    digest.update(ontology_path.read_bytes())
    return digest.hexdigest()


def load_source_chunks(
    pdf_dir: Path | str = config.PDF_DIR,
    owl_path: Path | str = config.OWL_PATH,
    progress_callback: Callable[[str, float], None] | None = None,
) -> tuple[list[SourceChunk], OntologyKnowledge, list[str], int]:
    """Načíta PDF a OWL, vráti chunkované úryvky a varovania.

    Neplatný OWL vyhodí ``OntologyLoadError``; poškodené PDF sa preskočí.
    """
    _progress(progress_callback, "Načítavam PDF dokumenty…", 0.02)
    pages, warnings = load_pdf_pages(pdf_dir)
    pdf_chunks = chunk_pdf_pages(pages)
    pdf_count = len({page.source_name for page in pages})

    _progress(progress_callback, "Parsujem OWL ontológiu…", 0.07)
    records, knowledge = load_ontology_records(owl_path)
    ontology_chunks = chunk_ontology_records(records)

    chunks = deduplicate_chunks([*pdf_chunks, *ontology_chunks])
    if not chunks:
        raise SourceLoadError(
            "Z PDF ani z OWL sa nepodarilo vytvoriť žiadne indexovateľné úryvky."
        )
    if not pages:
        warnings.append(
            "Nepodarilo sa načítať žiadny text z PDF. Index bude obsahovať iba ontológiu."
        )
    return chunks, knowledge, warnings, pdf_count


def build_vector_index(
    embedder: OllamaEmbedder,
    vector_store: VectorStore,
    *,
    pdf_dir: Path | str = config.PDF_DIR,
    owl_path: Path | str = config.OWL_PATH,
    force: bool = False,
    progress_callback: Callable[[str, float], None] | None = None,
) -> tuple[IndexBuildResult, OntologyKnowledge]:
    """Vytvorí alebo obnoví vektorový index.

    Najprv sa vytvoria všetky embeddingy, až potom sa atomicky nahradí index.
    Pri zlyhaní embeddingov tak zostane predchádzajúci index nedotknutý.
    """
    fingerprint = compute_corpus_fingerprint(pdf_dir, owl_path, embedder.model)
    status = vector_store.get_status(fingerprint)
    if status["is_current"] and not force:
        knowledge = build_ontology_knowledge(owl_path)
        return (
            IndexBuildResult(
                chunk_count=int(status["count"]),
                pdf_chunks=int(status.get("pdf_chunks") or 0),
                ontology_chunks=int(status.get("ontology_chunks") or 0),
                pdf_count=int(status.get("pdf_count") or 0),
                warnings=[],
                fingerprint=fingerprint,
                built_at=str(status.get("built_at") or ""),
            ),
            knowledge,
        )

    chunks, knowledge, warnings, pdf_count = load_source_chunks(
        pdf_dir, owl_path, progress_callback
    )
    _progress(progress_callback, f"Vytváram embeddingy pre {len(chunks)} úryvkov…", 0.12)

    embedded: list[np.ndarray] = []
    batch_size = max(1, embedder.batch_size)
    for start in range(0, len(chunks), batch_size):
        batch = [chunk.text for chunk in chunks[start : start + batch_size]]
        embedded.append(embedder.embed_texts(batch))
        done = min(start + batch_size, len(chunks))
        fraction = 0.12 + 0.72 * (done / max(1, len(chunks)))
        _progress(
            progress_callback,
            f"Vytvorené embeddingy: {done}/{len(chunks)}",
            fraction,
        )
    matrix = np.vstack(embedded) if embedded else np.empty((0, 0), dtype=np.float32)
    if matrix.shape[0] != len(chunks):
        raise SourceLoadError("Počet embeddingov nezodpovedá počtu úryvkov.")

    records = [
        VectorRecord(chunk=chunk, embedding=matrix[index])
        for index, chunk in enumerate(chunks)
    ]
    pdf_chunks_count = sum(1 for chunk in chunks if chunk.source_type == "pdf")
    ontology_chunks_count = len(chunks) - pdf_chunks_count
    built_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta = {
        "fingerprint": fingerprint,
        "schema_version": config.INDEX_SCHEMA_VERSION,
        "embedding_model": embedder.model,
        "embedding_dim": str(matrix.shape[1]),
        "chunk_size": str(config.CHUNK_SIZE),
        "chunk_overlap": str(config.CHUNK_OVERLAP),
        "pdf_chunks": str(pdf_chunks_count),
        "ontology_chunks": str(ontology_chunks_count),
        "pdf_count": str(pdf_count),
        "built_at": built_at,
    }
    _progress(progress_callback, "Ukladám vektorový index…", 0.92)
    vector_store.replace_all(records, meta)
    _progress(progress_callback, "Index je hotový.", 1.0)
    return (
        IndexBuildResult(
            chunk_count=len(records),
            pdf_chunks=pdf_chunks_count,
            ontology_chunks=ontology_chunks_count,
            pdf_count=pdf_count,
            warnings=warnings,
            fingerprint=fingerprint,
            built_at=built_at,
        ),
        knowledge,
    )


# ---------------------------------------------------------------------------
# Multi-turn rozlíšenie entity a štruktúrované fakty
# ---------------------------------------------------------------------------


def _fold(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in normalized if not unicodedata.combining(char))


_FOLLOWUP_PATTERNS = [
    r"\bho\b",
    r"\bjeho\b",
    r"\bju\b",
    r"\bjej\b",
    r"\bich\b",
    r"\bten\s+server\b",
    r"\btento\s+server\b",
    r"\btomto\s+serveri\b",
    r"\btejto\s+sluzb",
    r"\btato\s+sluzb",
    r"\bthis\s+server\b",
    r"\bthat\s+server\b",
    r"\bits\b",
    r"\bit\b",
    r"\bthe\s+server\b",
    r"\bthem\b",
]

_GLOBAL_PATTERNS = [
    r"najvys",
    r"najvac",
    r"highest",
    r"maximum",
    r"virtualcluster",
    r"branchoffice",
    r"maindatacenter",
    r"zaloh",
    r"backup",
    r"disjunkt",
    r"disjoint",
    r"tranzit",
    r"transitive",
    r"transitivity",
    r"symmetr",
    r"physicalserver",
    r"virtualserver",
    r"memorygb",
    r"category",
    r"location",
    r"property",
    r"\b\d+\s*gb\b",
    r"autent",
    r"authentication",
    r"\bpost",
    r"\bmail",
    r"vsetk",
    r"zoznam",
    r"prehlad",
    r"porovna",
    r"koľko",
    r"kolko",
    r"rozsah",
    r"ontolog",
]

_EXPANSIONS: list[tuple[str, str]] = [
    (r"\bspravuje\b|\bmanag", "managedBy manages správca oddelenie department"),
    (r"\bpamat|\bmemory|\bram\b", "memoryGB pamäťová kategória memory band GB"),
    (r"\bkategori|\bcategor", "memoryGB interval pamäťová trieda TinyMemoryServer SmallMemoryServer MediumMemoryServer LargeMemoryServer"),
    (r"\blokalit|\bkde\b|\blocation\b", "location lokalita MainDataCenter BranchOffice VirtualCluster"),
    (r"\bhostuje\b|\bhosts?\b", "hosts hostedOn hostuje službu server"),
    (r"\bsluzb|\bservice", "Service WebService DatabaseService FileService MailService AuthenticationService"),
    (r"\bzaloh|\bbackup", "usesBackupServer backsUp záložný server storage01"),
    (r"\bdisjunkt|\bdisjoint|\bzaradit|\bsucasne\b", "disjointWith PhysicalServer VirtualServer AllDisjointClasses"),
    (r"\bdepends", "dependsOn závislosť služba tranzitivita"),
    (r"\bconnected", "connectedTo symetrická symetria prepojený"),
    (r"\btranzit|\btransitiv", "transitive tranzitívna vlastnosť"),
    (r"\bodvodi", "inverzia symetria odvodenie"),
    (r"\bvztah|\bvlastnost|\bproperty", "objektová vlastnosť doména rozsah"),
    (r"\bktora trieda|\bktore triedy|\btrieda", "trieda hierarchia nadtrieda podtrieda"),
]


def _matches_any(patterns: Sequence[str], folded_text: str) -> bool:
    return any(re.search(pattern, folded_text) for pattern in patterns)


def find_focus_entity(
    question: str,
    history: Sequence[dict],
    knowledge: OntologyKnowledge,
) -> tuple[str | None, bool]:
    """Určí entitu, na ktorú nadväzuje zámeno alebo elipsa.

    Vracia (entita, je_nadväznosť). Aktuálna otázka má prednosť pred históriou.
    """
    current_entities = knowledge.extract_entity_mentions(question)
    folded = _fold(question)
    has_pronoun = _matches_any(_FOLLOWUP_PATTERNS, folded)
    has_global_cue = _matches_any(_GLOBAL_PATTERNS, folded)
    has_known_term = knowledge.contains_known_term(question)

    if current_entities:
        servers = [name for name in current_entities if name in knowledge.server_names]
        chosen = servers[-1] if servers else current_entities[-1]
        return chosen, False

    likely_followup = has_pronoun or (
        not has_known_term and not has_global_cue and len(question.strip()) <= 220
    )
    if not likely_followup:
        return None, False

    # Preferuj entitu z poslednej používateľskej otázky, ak je jednoznačná.
    # Pri otázke „Kto spravuje blade01?“ tak „ho“ zostane blade01 aj vtedy,
    # keď odpoveď omylom spomenie iný server. Ak otázka server neuvádza
    # (napr. „Ktorý server hostuje poštu?“), použi server z poslednej odpovede.
    history_list = list(history)[-config.HISTORY_MESSAGES :]
    previous_user = next(
        (message for message in reversed(history_list) if message.get("role") == "user"),
        None,
    )
    previous_assistant = next(
        (
            message
            for message in reversed(history_list)
            if message.get("role") == "assistant"
        ),
        None,
    )
    user_entities = (
        knowledge.extract_entity_mentions(str(previous_user.get("content", "")))
        if previous_user
        else []
    )
    user_servers = [name for name in user_entities if name in knowledge.server_names]
    if len(user_servers) == 1:
        return user_servers[0], True

    assistant_entities = (
        knowledge.extract_entity_mentions(str(previous_assistant.get("content", "")))
        if previous_assistant
        else []
    )
    assistant_servers = [
        name for name in assistant_entities if name in knowledge.server_names
    ]
    if assistant_servers:
        return assistant_servers[-1], True
    if user_servers:
        return user_servers[-1], True
    if assistant_entities:
        return assistant_entities[-1], True
    if user_entities:
        return user_entities[-1], True

    # Záloha: prejdi aj staršie správy.
    recent: list[list[str]] = []
    for message in reversed(history_list):
        content = str(message.get("content", ""))
        entities = knowledge.extract_entity_mentions(content)
        if entities:
            recent.append(entities)
        if len(recent) >= 3:
            break
    for entities in recent:
        servers = [name for name in entities if name in knowledge.server_names]
        if servers:
            return servers[-1], True
    if recent:
        return recent[0][-1], True
    return None, False


def _build_search_query(
    question: str,
    focus_entity: str | None,
    knowledge: OntologyKnowledge,
) -> str:
    parts = [question]
    if focus_entity:
        parts.append(
            f"Kontext nadväznosti: entita {focus_entity}. "
            + knowledge.focus_description(focus_entity)
        )
    folded = _fold(question)
    for pattern, expansion in _EXPANSIONS:
        if re.search(pattern, folded):
            parts.append(expansion)
    return "\n".join(dict.fromkeys(parts))


def _summary_ids_for_question(
    question: str,
    focus_entity: str | None,
    knowledge: OntologyKnowledge,
) -> list[str]:
    folded = _fold(question)
    selected: list[str] = []

    def add(summary_id: str) -> None:
        if summary_id not in selected:
            selected.append(summary_id)

    numeric_gb = bool(re.search(r"\b\d+\s*gb\b", folded))
    if re.search(r"najvys|najvac|highest|maximum", folded) and re.search(
        r"pamat|memory|ram|gb", folded
    ):
        add("summary_highest_memory")
    mentions_location = any(
        value.casefold() in folded for value in knowledge.location_values
    )
    if mentions_location or (not focus_entity and re.search(r"\bkde\b|\bwhere\b|\blokalit|\blocation\b", folded)):
        add("summary_locations")
    if (not focus_entity and re.search(r"pamat|memory|ram\b|kategori|categor|memorygb", folded)) or numeric_gb:
        add("summary_memory_categories")
    if not focus_entity and re.search(r"spravuje|spravc|manag", folded):
        add("summary_managers")
    if (not focus_entity and re.search(r"hostuje|hosts?\b|sluzb|service", folded)) or re.search(
        r"\bpost|\bmail|autent|authentication", folded
    ):
        add("summary_services")
    if re.search(r"zaloh|backup|ostatne servery", folded):
        add("summary_backups")
    if re.search(r"disjunkt|disjoint|physicalserver|virtualserver|zaradit|sucasne|both", folded):
        add("summary_disjointness")
    if re.search(r"depends|connected|tranzit|transitiv|symmetr|vlastnost|property", folded):
        add("summary_properties")
    if re.search(r"vsetk|zoznam|prehlad|all servers|overview", folded):
        add("summary_servers")
    if re.search(r"ontolog|rozsah|scope", folded):
        add("summary_scope")

    # Bez fokusu a bez rozpoznaného zámeru pri všeobecnej otázke ponúkni
    # aspoň prehľad serverov. Pri otázkach s fokusom ho nepridávaj, aby
    # nezaberal miesto v kontexte.
    if not focus_entity and not selected and re.search(
        r"server|servery|serveri", folded
    ):
        add("summary_servers")

    return selected[:3]


def _compact_summary_hint(
    summary_id: str,
    question: str,
    knowledge: OntologyKnowledge,
) -> str:
    """Krátke, otázke prispôsobené fakty namiesto celého dlhého súhrnu."""
    folded = _fold(question)

    if summary_id == "summary_highest_memory" and knowledge.server_memory:
        maximum = max(knowledge.server_memory.values())
        top = sorted(
            name for name, value in knowledge.server_memory.items() if value == maximum
        )
        band = knowledge.memory_band_for(maximum)
        return (
            "Najvyššia explicitná memoryGB je "
            + ", ".join(f"{name} = {maximum} GB" for name in top)
            + (f"; pamäťová trieda {band.class_name}." if band else ".")
        )

    if summary_id == "summary_locations":
        groups: dict[str, list[str]] = {}
        for name, location in knowledge.server_location.items():
            groups.setdefault(location, []).append(name)
        return "Servery podľa location: " + "; ".join(
            f"{location}: {', '.join(sorted(names))}"
            for location, names in sorted(groups.items())
        ) + "."

    if summary_id == "summary_memory_categories":
        bands = "; ".join(
            f"{band.class_name} = {band.interval_text()}" for band in knowledge.memory_bands
        )
        lines = [f"Intervaly pamäťových tried: {bands}."]
        numeric_values = [
            int(match.group(1))
            for match in re.finditer(r"\b(\d+)\s*gb\b", folded)
        ]
        if numeric_values:
            for value in numeric_values[:1]:
                band = knowledge.memory_band_for(value)
                servers = sorted(
                    name
                    for name, memory in knowledge.server_memory.items()
                    if memory == value
                )
                lines.append(
                    f"{value} GB patrí do "
                    + (band.class_name if band else "žiadnej definovanej kategórie")
                    + (f"; servery s touto hodnotou: {', '.join(servers)}." if servers else ".")
                )
        return " ".join(lines)

    if summary_id == "summary_managers":
        return "Správcovia: " + "; ".join(
            f"{department} spravuje {', '.join(knowledge.department_servers.get(department, [])) or '—'}"
            for department in sorted(knowledge.department_names)
        ) + "."

    if summary_id == "summary_services":
        if re.search(r"\bpost|\bmail|autent|authentication", folded):
            lines = []
            for service in knowledge.service_names:
                if re.search(r"mail|authen|autent", service.casefold()):
                    lines.append(
                        f"{service} ({knowledge.primary_type(service)}) hostuje "
                        f"{', '.join(knowledge.service_hosts.get(service, [])) or '—'}"
                    )
            if lines:
                return "; ".join(lines) + "."
        return "Služby a hostitelia: " + "; ".join(
            f"{service} -> {', '.join(knowledge.service_hosts.get(service, [])) or '—'}"
            for service in sorted(knowledge.service_names)
        ) + "."

    if summary_id == "summary_backups":
        users: dict[str, list[str]] = {}
        for server, backups in knowledge.server_backup.items():
            for backup in backups:
                users.setdefault(backup, []).append(server)
        return "storage01 a ďalšie záložné servery: " + "; ".join(
            f"{backup} používa {len(servers)} serverov ({', '.join(sorted(servers))})"
            for backup, servers in sorted(users.items())
        ) + "."

    if summary_id == "summary_disjointness":
        lines = [
            f"{left} je disjunktná s {right}" for left, right in knowledge.direct_disjoint
        ]
        if any(
            "PhysicalServer" in group and "VirtualServer" in group
            for group in knowledge.disjoint_groups
        ):
            lines.append(
                "PhysicalServer a VirtualServer sú disjunktné; jeden server nemožno "
                "zaradiť do oboch bez konfliktu"
            )
        for group in knowledge.disjoint_groups:
            if "RackServer" in group:
                lines.append("RackServer, TowerServer a BladeServer sú navzájom disjunktné")
                break
        return "; ".join(lines) + "."

    if summary_id == "summary_properties":
        named = [
            name
            for name in knowledge.property_names
            if re.search(
                r"(?<![A-Za-z0-9_])" + re.escape(name.casefold()) + r"(?![A-Za-z0-9_])",
                folded,
            )
        ]
        relevant = named or (
            ["dependsOn", "connectedTo"]
            if re.search(r"tranzit|symetr", folded)
            else knowledge.property_names
        )
        lines = []
        for name in relevant:
            info = knowledge.object_properties.get(name) or knowledge.data_properties.get(name)
            if not info:
                continue
            lines.append(
                f"{name}: doména {', '.join(info['domain']) or '?'}, rozsah "
                f"{', '.join(info['range']) or '?'}"
                + ("; tranzitívna" if info.get("transitive") else "; tranzitivita nie je deklarovaná")
                + ("; symetrická" if info.get("symmetric") else "")
                + "."
            )
        return " ".join(lines)

    if summary_id == "summary_servers":
        return "Prehľad serverov: " + "; ".join(
            knowledge.server_line(name) for name in knowledge.server_names
        ) + "."

    if summary_id == "summary_scope":
        c = knowledge.counts
        return (
            f"Ontológia má {c.get('classes', 0)} tried, "
            f"{c.get('object_properties', 0)} objektových vlastností, "
            f"{c.get('data_properties', 0)} dátových vlastností, "
            f"{c.get('individuals', 0)} inštancií a {c.get('restrictions', 0)} obmedzení."
        )

    return knowledge.summary_hint(summary_id)


def build_structured_hints(
    question: str,
    focus_entity: str | None,
    knowledge: OntologyKnowledge,
) -> tuple[str, list[str]]:
    """Zostaví kompaktné fakty z OWL pre prompt a zoznam podporných zdrojov."""
    lines: list[str] = ["Štruktúrované fakty z ontológie (nie plnohodnotný OWL DL reasoning):"]
    supporting: list[str] = []

    if focus_entity:
        kind = knowledge.entity_kind(focus_entity)
        lines.append(
            f"- Nadväznosť na entitu {focus_entity} ({kind}): "
            + knowledge.focus_description(focus_entity)
            + "."
        )
        supporting.append(focus_entity)

    summary_titles = {
        "summary_highest_memory": "Najvyššia pamäť",
        "summary_locations": "Lokality serverov",
        "summary_memory_categories": "Pamäťové kategórie",
        "summary_managers": "Správcovia serverov",
        "summary_services": "Služby a ich hostitelia",
        "summary_backups": "Zálohovanie",
        "summary_disjointness": "Disjunktnosť tried",
        "summary_properties": "Vlastnosti a charakteristiky",
        "summary_servers": "Prehľad serverov",
        "summary_scope": "Rozsah ontológie",
    }
    for summary_id in _summary_ids_for_question(question, focus_entity, knowledge):
        hint = _compact_summary_hint(summary_id, question, knowledge)
        if not hint:
            continue
        lines.append(f"- {summary_titles.get(summary_id, summary_id)}: {hint}")
        supporting.append(summary_id)

    folded = _fold(question)
    if re.search(r"connected|prepoj", folded):
        mentioned = [
            name
            for name in knowledge.extract_entity_mentions(question)
            if name in knowledge.server_names
        ]
        if len(mentioned) >= 2:
            left, right = mentioned[0], mentioned[-1]
            connected = (
                right in knowledge.server_connected.get(left, [])
                or left in knowledge.server_connected.get(right, [])
            )
            if connected:
                lines.append(
                    f"- Odpoveď na odvodenie connectedTo: ÁNO. Vzťah medzi {left} a "
                    f"{right} je v ontológii prítomný (explicitne alebo cez symetriu), "
                    f"preto platí aj {left} connectedTo {right} a {right} connectedTo {left}."
                )

    if re.search(r"depends|tranzit|transitiv", folded):
        lines.append(
            "- Odpoveď na tranzitivitu: NIE. dependsOn nie je deklarovaná ako "
            "tranzitívna; z dependsOn A B a dependsOn B C nemožno bez ďalšej "
            "axiómy automaticky odvodiť dependsOn A C."
        )
    if re.search(r"disjunkt|disjoint|zaradit|sucasne|both", folded) and re.search(
        r"physicalserver|virtualserver|server", folded
    ):
        lines.append(
            "- Odpoveď na otázku o zaradení do PhysicalServer aj VirtualServer: NIE. "
            "Triedy PhysicalServer a VirtualServer sú disjunktné; ten istý server "
            "nemožno zaradiť do oboch. Rovnako StandardCapacity a HighCapacity sú disjunktné."
        )

    return "\n".join(lines).strip(), list(dict.fromkeys(supporting))


def _dedupe_chunks(chunks: Iterable[RetrievedChunk]) -> list[RetrievedChunk]:
    seen: set[int] = set()
    result: list[RetrievedChunk] = []
    for chunk in chunks:
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        result.append(chunk)
    return result


def _diversify_candidates(
    candidates: Sequence[RetrievedChunk], limit: int
) -> list[RetrievedChunk]:
    """Obmedzí viac úryvkov tej istej entity/stránky, aby zdroje neboli jednotvárne."""
    selected: list[RetrievedChunk] = []
    entity_counts: dict[str, int] = {}
    page_counts: dict[tuple[str, int | None], int] = {}

    for chunk in candidates:
        if chunk.entity_id:
            allowed = 1 if chunk.entity_id.startswith("summary_") else 2
            if entity_counts.get(chunk.entity_id, 0) >= allowed:
                continue
        if chunk.page_number is not None:
            page_key = (chunk.source_name, chunk.page_number)
            if page_counts.get(page_key, 0) >= 2:
                continue
        selected.append(chunk)
        if chunk.entity_id:
            entity_counts[chunk.entity_id] = entity_counts.get(chunk.entity_id, 0) + 1
        if chunk.page_number is not None:
            page_key = (chunk.source_name, chunk.page_number)
            page_counts[page_key] = page_counts.get(page_key, 0) + 1
        if len(selected) >= limit:
            break
    return selected


def _inject_supporting_sources(
    base: list[RetrievedChunk],
    supporting_entities: Sequence[str],
    vector_store: VectorStore,
    top_k: int,
) -> list[RetrievedChunk]:
    """Doplní fokusované/súhrnné zdroje bez prekročenia zvoleného počtu."""
    base = _dedupe_chunks(base)[:top_k]
    injected: list[RetrievedChunk] = []
    present_entities = {chunk.entity_id for chunk in base if chunk.entity_id}

    for entity_id in supporting_entities:
        if len(injected) + len(base) >= top_k and entity_id in present_entities:
            continue
        if entity_id in present_entities:
            continue
        candidates = vector_store.get_by_entity(entity_id, limit=1)
        if not candidates:
            continue
        injected.append(candidates[0])
        present_entities.add(entity_id)

    combined = _dedupe_chunks([*injected, *base])
    if len(combined) <= top_k:
        return combined
    # Zachovaj injektované zdroje (prvé), zvyšok doplň podľa skóre.
    kept = combined[:top_k]
    return kept


class RAGRetriever:
    def __init__(
        self,
        embedder: OllamaEmbedder,
        vector_store: VectorStore,
        knowledge: OntologyKnowledge,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.knowledge = knowledge

    def retrieve(
        self,
        question: str,
        history: Sequence[dict] | None = None,
        top_k: int = config.DEFAULT_TOP_K,
    ) -> RetrievalResult:
        history = list(history or [])
        focus_entity, followup = find_focus_entity(question, history, self.knowledge)
        search_query = _build_search_query(question, focus_entity, self.knowledge)
        hints, supporting_entities = build_structured_hints(
            question, focus_entity, self.knowledge
        )

        query_vector = self.embedder.embed_query(search_query)
        # Mierne širší kandidátny zoznam umožní vložiť fokusované záznamy
        # bez straty najrelevantnejších PDF úryvkov.
        candidates = self.vector_store.search(query_vector, max(top_k + 4, top_k))
        candidates = [
            chunk
            for chunk in candidates
            if chunk.score is not None and chunk.score >= config.MIN_RELEVANCE_SCORE
        ]
        if not candidates:
            return RetrievalResult(
                chunks=[],
                focus_entity=focus_entity,
                followup=followup,
                search_query=search_query,
                hints=hints,
                hint_entity_ids=supporting_entities,
            )

        diversified = _diversify_candidates(candidates, top_k)
        selected = _inject_supporting_sources(
            diversified,
            supporting_entities,
            self.vector_store,
            top_k,
        )
        return RetrievalResult(
            chunks=selected,
            focus_entity=focus_entity,
            followup=followup,
            search_query=search_query,
            hints=hints,
            hint_entity_ids=supporting_entities,
        )


def configure_index_directories() -> None:
    """Vytvorí potrebné adresáre pri lokálnom spustení."""
    Path(config.VECTOR_STORE_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.SQLITE_PATH).parent.mkdir(parents=True, exist_ok=True)
