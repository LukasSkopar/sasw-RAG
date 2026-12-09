#!/usr/bin/env python3
"""Benchmark the existing local RAG application against its 3 configured models.

The script deliberately reuses the project's own ingestion, retrieval, prompt and
Ollama-call implementation:

  app/rag/ontology_loader.py  - OWL ingestion
  app/rag/pdf_loader.py       - PDF ingestion
  app/rag/retrieval.py        - chunking-aware index build + RAGRetriever
  app/rag/prompts.py          - project prompt packing / context limits
  app/rag/llm.py              - Ollama model serving and metrics
  app/rag/vector_store.py     - existing SQLite+numpy vector index

It creates a **new benchmark-only vector index** in the timestamped output
directory. It never deletes, replaces or writes to the app's production
`rag_index` volume. No BIOS, iGPU allocation, Docker configuration, GPU driver
or power setting is changed.

Measured workload:
    3 models x 5 questions x 3 context sizes x 3 chunk settings = 135 requests

One warm-up request is additionally sent for every model/context/chunk
combination (27 warm-ups) and is excluded from the report.

Typical Docker invocation from the repository root:

    docker compose run --rm -v "$PWD:/work" -w /work \
        rag-app python benchmark_rag.py

If the container image does not yet have matplotlib, install the project
requirements and rebuild the image first:
    docker compose build rag-app
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCRIPT_VERSION = "1.0.0"
PROJECT_ROOT = Path(__file__).resolve().parent
APP_DIR = PROJECT_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests

from rag import config
from rag.embeddings import OllamaEmbedder
from rag.llm import (
    ModelNotAvailableError,
    OllamaError,
    OllamaUnavailableError,
    ensure_only_generative_model,
    generate_answer,
    list_available_models,
    model_matches,
    preload_model,
    unload_model,
)
from rag.ontology_loader import build_ontology_knowledge, load_ontology_records
from rag.pdf_loader import load_pdf_pages
from rag.chunking import chunk_ontology_records, chunk_pdf_pages
from rag.prompts import build_prompt, format_source_label
from rag.retrieval import RAGRetriever, build_vector_index
from rag.vector_store import RetrievedChunk, VectorStore


# The benchmark fixes the primary output budget for comparability. The project
# itself has a context-dependent budget (1024/1400/3072) for the Qwen thinking
# model; this override applies only inside this benchmark process. The existing
# Qwen emergency fallback can still add a short second call, which is recorded
# in the CSV rather than hidden.
BENCHMARK_OUTPUT_TOKEN_LIMIT = 512
config.max_output_tokens = lambda _context_tokens: BENCHMARK_OUTPUT_TOKEN_LIMIT


# ---------------------------------------------------------------------------
# Fixed benchmark definition
# ---------------------------------------------------------------------------

DOMAIN_TOPIC = "správy serverov a oddelení"
QUESTIONS: tuple[dict[str, str], ...] = (
    {
        "id": "q1",
        "text": "Aké sú hlavné témy alebo pojmy pokryté v dokumentoch a ontológii?",
    },
    {
        "id": "q2",
        "text": "Porovnaj kľúčové pojmy alebo koncepty uvedené v dokumentoch a vysvetli ich vzťah.",
    },
    {
        "id": "q3",
        "text": (
            "Ktoré časti dokumentov alebo ontológie sa týkajú "
            f"{DOMAIN_TOPIC}? Uveď konkrétne zdroje."
        ),
    },
    {
        "id": "q4",
        "text": "Zhrň najdôležitejšie zistenia z poskytnutých dokumentov.",
    },
    {
        "id": "q5",
        "text": (
            "Aké obmedzenia, výnimky alebo neurčité oblasti sa objavujú "
            "v dokumentoch alebo ontológii?"
        ),
    },
)
CONTEXT_SIZES = [2048, 4096, 8192]
CHUNK_COUNTS = [4, 6, 8]
EXPECTED_REQUESTS = (
    len(config.GENERATION_MODELS) * len(QUESTIONS) * len(CONTEXT_SIZES) * len(CHUNK_COUNTS)
)
REFERENCE_CONTEXT = 32768

CSV_FIELDS = [
    "run_id",
    "request_index",
    "timestamp_utc",
    "igpu_allocation_gb",
    "igpu_detection_source",
    "model",
    "model_display_name",
    "context_window_tokens",
    "retrieved_chunk_setting",
    "retrieved_chunks_actual",
    "chunks_used_in_prompt",
    "context_truncated",
    "question_id",
    "question",
    "retrieved_sources",
    "retrieved_source_files",
    "retrieved_pages",
    "retrieved_identifiers",
    "used_sources",
    "input_tokens",
    "output_tokens",
    "output_token_limit",
    "output_limit_exceeded",
    "context_window_exceeded",
    "retrieval_time_seconds",
    "model_load_time_seconds",
    "prompt_processing_time_seconds",
    "answer_generation_time_seconds",
    "model_serving_call_time_seconds",
    "total_application_time_seconds",
    "generation_tokens_per_second",
    "prompt_tokens_per_second",
    "ollama_total_duration_seconds",
    "prompt_chars",
    "reference_prompt_chars",
    "prompt_build_time_seconds",
    "success",
    "error_message",
    "attempts",
    "first_attempt_error",
    "retry_attempt_error",
    "retry_succeeded",
    "qwen_fallback_used",
    "ollama_ps_size_gb",
    "ollama_ps_size_vram_gb",
    "gpu_offload_ratio",
    "question_language",
    "warmup_excluded",
]

WARMUP_FIELDS = [
    "run_id",
    "timestamp_utc",
    "model",
    "context_window_tokens",
    "retrieved_chunk_setting",
    "duration_seconds",
    "success",
    "error_message",
    "ollama_ps_size_gb",
    "ollama_ps_size_vram_gb",
    "gpu_offload_ratio",
    "excluded_from_benchmark",
]


class BenchmarkSetupError(RuntimeError):
    """Fatal error before the 135 measured requests can begin."""


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_id() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _command_output(command: Sequence[str], timeout: float = 5.0) -> str:
    try:
        completed = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return (completed.stdout or "") + (completed.stderr or "")
    except (OSError, subprocess.SubprocessError):
        return ""


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_or_none(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _fmt(value: Any, digits: int = 3, suffix: str = "") -> str:
    number = _float_or_none(value)
    if number is None:
        return "—"
    return f"{number:.{digits}f}{suffix}"


def _fmt_int(value: Any) -> str:
    number = _int_or_none(value)
    return str(number) if number is not None else "—"


def _median(values: Iterable[float]) -> float | None:
    data = [float(value) for value in values if value is not None]
    return statistics.median(data) if data else None


def _mean(values: Iterable[float]) -> float | None:
    data = [float(value) for value in values if value is not None]
    return statistics.fmean(data) if data else None


def _min(values: Iterable[float]) -> float | None:
    data = [float(value) for value in values if value is not None]
    return min(data) if data else None


def _max(values: Iterable[float]) -> float | None:
    data = [float(value) for value in values if value is not None]
    return max(data) if data else None


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(str(value) for value in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _source_short_id(chunk: RetrievedChunk) -> str:
    if chunk.source_type == "ontology":
        return f"company_server.owl:{chunk.entity_id or '?'}"
    return f"{chunk.source_name}:p{chunk.page_number or '?'}"


def _source_details(chunks: Sequence[RetrievedChunk]) -> dict[str, str]:
    sources = [_source_short_id(chunk) for chunk in chunks]
    files = sorted(
        {
            "company_server.owl" if chunk.source_type == "ontology" else chunk.source_name
            for chunk in chunks
        }
    )
    pages = [
        f"{chunk.source_name}:p{chunk.page_number}"
        for chunk in chunks
        if chunk.page_number is not None
    ]
    identifiers = [
        chunk.entity_id for chunk in chunks if chunk.entity_id is not None
    ] + pages
    return {
        "retrieved_sources": "; ".join(sources),
        "retrieved_source_files": "; ".join(files),
        "retrieved_pages": "; ".join(pages),
        "retrieved_identifiers": "; ".join(identifiers),
    }


def _sources_for_answer(
    chunks: Sequence[RetrievedChunk], used_chunk_ids: set[int]
) -> str:
    if not chunks:
        return "  (no source chunks retrieved)"
    lines: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        usage = "USED IN PROMPT" if chunk.chunk_id in used_chunk_ids else "retrieved, not packed"
        score = f"{chunk.score:.4f}" if chunk.score is not None else "—"
        lines.append(
            f"  [S{index}] {format_source_label(chunk)} | score={score} | {usage}"
        )
        text = chunk.text.strip()
        lines.extend("      " + line for line in text.splitlines())
    return "\n".join(lines)


def _base_row(
    *,
    run_id: str,
    request_index: int,
    igpu: Mapping[str, Any],
    model: str,
    context_tokens: int,
    chunk_setting: int,
    question: Mapping[str, str],
    ps: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "request_index": request_index,
        "timestamp_utc": _now_utc(),
        "igpu_allocation_gb": igpu.get("allocation_gb", "unknown"),
        "igpu_detection_source": igpu.get("detection_source", "unknown"),
        "model": model,
        "model_display_name": config.model_display_name(model),
        "context_window_tokens": context_tokens,
        "retrieved_chunk_setting": chunk_setting,
        "question_id": question["id"],
        "question": question["text"],
        "question_language": "sk",
        "warmup_excluded": False,
        "output_token_limit": config.max_output_tokens(context_tokens),
        **{
            "ollama_ps_size_gb": ps.get("size_gb"),
            "ollama_ps_size_vram_gb": ps.get("size_vram_gb"),
            "gpu_offload_ratio": ps.get("gpu_offload_ratio"),
        },
    }


# ---------------------------------------------------------------------------
# System / iGPU metadata (read-only)
# ---------------------------------------------------------------------------


def detect_system_and_igpu() -> dict[str, Any]:
    cpu_text = _read_text(Path("/proc/cpuinfo"))
    cpu_model = ""
    for line in cpu_text.splitlines():
        if line.lower().startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break

    meminfo = _read_text(Path("/proc/meminfo"))
    mem_total_kb = None
    for line in meminfo.splitlines():
        if line.startswith("MemTotal:"):
            try:
                mem_total_kb = int(line.split()[1])
            except (IndexError, ValueError):
                pass
            break

    cards: list[dict[str, Any]] = []
    drm_root = Path("/sys/class/drm")
    if drm_root.exists():
        for memfile in sorted(drm_root.glob("card*/device/mem_info_vram_total")):
            try:
                vram_bytes = int(_read_text(memfile).strip())
            except ValueError:
                continue
            card_dir = memfile.parent.parent
            uevent = _read_text(card_dir / "device" / "uevent")
            cards.append(
                {
                    "card": card_dir.name,
                    "vram_total_bytes": vram_bytes,
                    "vram_total_gb": round(vram_bytes / (1024**3), 2),
                    "detection_source": str(memfile),
                    "uevent": uevent.strip(),
                }
            )

    # Prefer an AMD/amdgpu card; fall back to the largest reported VRAM.
    selected = None
    for card in cards:
        if "amdgpu" in card.get("uevent", "").lower():
            selected = card
            break
    if selected is None and cards:
        selected = max(cards, key=lambda card: card["vram_total_bytes"])

    gpu_lines = [
        line.strip()
        for line in _command_output(["lspci", "-nn"]).splitlines()
        if re.search(r"(vga|display|3d controller)", line, re.IGNORECASE)
    ]
    if not gpu_lines:
        # Minimal fallback: identify the card from sysfs PCI ids.
        for card in cards:
            uevent = card.get("uevent", "")
            pci = " ".join(
                part for part in uevent.splitlines() if part.startswith("PCI_ID=")
            )
            if pci:
                gpu_lines.append(f"{card['card']}: {pci}")

    igpu: dict[str, Any] = {
        "detected": selected is not None,
        "allocation_gb": selected["vram_total_gb"] if selected else None,
        "detection_source": selected["detection_source"] if selected else "unknown",
        "cards": cards,
        "gpu_lspci": gpu_lines,
        "note": (
            "Read-only detection from Linux sysfs; no BIOS, driver, Docker or "
            "iGPU allocation setting was changed by this script."
        ),
    }
    system: dict[str, Any] = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_model": cpu_model,
        "cpu_logical_threads": os.cpu_count(),
        "memory_total_gb": round(mem_total_kb / (1024**2), 2)
        if mem_total_kb
        else None,
        "running_in_docker": Path("/.dockerenv").exists(),
    }
    return {"igpu": igpu, "system": system}


def _ps_snapshot(base_url: str, model: str) -> dict[str, Any]:
    """Read /api/ps (read-only) and report loaded size and VRAM size."""
    try:
        response = requests.get(f"{base_url}/api/ps", timeout=15)
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        return {
            "error": f"{type(exc).__name__}: {exc}",
            "size_gb": None,
            "size_vram_gb": None,
            "gpu_offload_ratio": None,
            "loaded_models": [],
        }

    loaded: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    for item in payload.get("models", []) or []:
        name = str(item.get("name") or item.get("model") or "")
        size = item.get("size")
        size_vram = item.get("size_vram")
        size_gb = round(float(size) / (1024**3), 3) if size else None
        size_vram_gb = (
            round(float(size_vram) / (1024**3), 3) if size_vram is not None else None
        )
        ratio = (
            round(float(size_vram) / float(size), 3)
            if size and size_vram is not None
            else None
        )
        entry = {
            "name": name,
            "size_gb": size_gb,
            "size_vram_gb": size_vram_gb,
            "gpu_offload_ratio": ratio,
        }
        loaded.append(entry)
        if model_matches(name, model):
            selected = entry
    selected = selected or {
        "name": model,
        "size_gb": None,
        "size_vram_gb": None,
        "gpu_offload_ratio": None,
    }
    return {
        "error": None,
        "loaded_models": loaded,
        **{
            "size_gb": selected.get("size_gb"),
            "size_vram_gb": selected.get("size_vram_gb"),
            "gpu_offload_ratio": selected.get("gpu_offload_ratio"),
        },
    }


# ---------------------------------------------------------------------------
# Source resolution and ingestion
# ---------------------------------------------------------------------------


def _resolve_source_paths(args: argparse.Namespace) -> tuple[Path, Path, str]:
    notes: list[str] = []

    if args.pdf_dir:
        pdf_dir = Path(args.pdf_dir).expanduser().resolve()
        pdf_source = "CLI --pdf-dir"
    else:
        data_pdf = PROJECT_ROOT / "data" / "pdfs"
        project_pdf = PROJECT_ROOT / "PDFs"
        config_pdf = Path(config.PDF_DIR)
        if data_pdf.exists():
            pdf_dir = data_pdf
            pdf_source = "requested project layout ./data/pdfs"
        elif project_pdf.exists():
            pdf_dir = project_pdf
            pdf_source = "existing project fallback ./PDFs"
            notes.append(
                "./data/pdfs was not present; reused the existing project "
                "./PDFs directory (the same 10 source PDFs)."
            )
        else:
            pdf_dir = config_pdf
            pdf_source = f"config.PDF_DIR {config.PDF_DIR}"
            notes.append(
                "./data/pdfs and ./PDFs were not present; used config.PDF_DIR."
            )

    if args.owl:
        owl_path = Path(args.owl).expanduser().resolve()
        owl_source = "CLI --owl"
    else:
        data_owl = PROJECT_ROOT / "data" / "ontology" / "knowledge_base.owl"
        project_owl = PROJECT_ROOT / "company_server.owl"
        config_owl = Path(config.OWL_PATH)
        if data_owl.exists():
            owl_path = data_owl
            owl_source = "requested project layout ./data/ontology/knowledge_base.owl"
        elif project_owl.exists():
            owl_path = project_owl
            owl_source = "existing project fallback ./company_server.owl"
            notes.append(
                "./data/ontology/knowledge_base.owl was not present; reused the "
                "existing project ./company_server.owl."
            )
        else:
            owl_path = config_owl
            owl_source = f"config.OWL_PATH {config.OWL_PATH}"
            notes.append(
                "./data/ontology/knowledge_base.owl and ./company_server.owl were "
                "not present; used config.OWL_PATH."
            )

    note = (
        f"PDF source: {pdf_source}; OWL source: {owl_source}. "
        "No source file was modified."
    )
    if notes:
        note += " " + " ".join(notes)
    return pdf_dir, owl_path, note


def _validate_and_index(
    *,
    pdf_dir: Path,
    owl_path: Path,
    run_dir: Path,
    base_url: str,
    progress_callback: Any,
) -> dict[str, Any]:
    pdf_files = sorted(
        path for path in pdf_dir.iterdir() if path.suffix.lower() == ".pdf"
    ) if pdf_dir.is_dir() else []
    if len(pdf_files) != 10:
        raise BenchmarkSetupError(
            f"Expected exactly 10 PDF files in {pdf_dir}, found {len(pdf_files)}."
        )
    if not owl_path.is_file():
        raise BenchmarkSetupError(f"OWL file does not exist: {owl_path}")

    print(f"PDF source: {pdf_dir} ({len(pdf_files)} files)")
    print(f"OWL source: {owl_path}")

    pages, pdf_warnings = load_pdf_pages(pdf_dir)
    pages_by_file: dict[str, int] = {}
    for page in pages:
        pages_by_file[page.source_name] = pages_by_file.get(page.source_name, 0) + 1
    missing_pdf = [
        path.name for path in pdf_files if pages_by_file.get(path.name, 0) == 0
    ]
    if missing_pdf:
        raise BenchmarkSetupError(
            "These PDF files produced no readable text and cannot be indexed: "
            + ", ".join(missing_pdf)
        )

    pdf_chunks = chunk_pdf_pages(pages)
    chunks_by_file: dict[str, int] = {}
    for chunk in pdf_chunks:
        chunks_by_file[chunk.source_name] = chunks_by_file.get(chunk.source_name, 0) + 1
    missing_chunks = [
        path.name for path in pdf_files if chunks_by_file.get(path.name, 0) == 0
    ]
    if missing_chunks:
        raise BenchmarkSetupError(
            "These PDF files produced no indexable chunks: "
            + ", ".join(missing_chunks)
        )

    records, knowledge = load_ontology_records(owl_path)
    if not records:
        raise BenchmarkSetupError(f"OWL file produced no ontology records: {owl_path}")
    ontology_chunks = chunk_ontology_records(records)
    if not ontology_chunks:
        raise BenchmarkSetupError(
            f"OWL file produced no indexable chunks: {owl_path}"
        )

    print(
        f"Validated corpus: {len(pdf_chunks)} PDF chunks from "
        f"{len(pages_by_file)}/10 PDFs; {len(records)} OWL records / "
        f"{len(ontology_chunks)} OWL chunks."
    )
    if pdf_warnings:
        print(f"PDF warnings ({len(pdf_warnings)}):")
        for warning in pdf_warnings:
            print(f"  - {warning}")

    embedder = OllamaEmbedder(model=config.EMBEDDING_MODEL, base_url=base_url)
    vector_store = VectorStore(run_dir / "vector_store")
    print("Building benchmark-only vector index (production rag_index untouched)…")
    index_result, index_knowledge = build_vector_index(
        embedder,
        vector_store,
        pdf_dir=pdf_dir,
        owl_path=owl_path,
        force=True,
        progress_callback=progress_callback,
    )
    if index_result.pdf_count != len(pdf_files):
        raise BenchmarkSetupError(
            f"Index verification failed: expected {len(pdf_files)} PDF sources, "
            f"got {index_result.pdf_count}."
        )
    if index_result.pdf_chunks <= 0 or index_result.ontology_chunks <= 0:
        raise BenchmarkSetupError(
            "Index verification failed: expected both PDF and OWL chunks."
        )
    if not vector_store.get_status(index_result.fingerprint)["is_current"]:
        raise BenchmarkSetupError("Index verification failed: index is not current.")

    print(
        f"Index ready: {index_result.chunk_count} chunks "
        f"({index_result.pdf_chunks} PDF + {index_result.ontology_chunks} OWL)."
    )
    source_info = {
        "pdf_dir": str(pdf_dir),
        "owl_path": str(owl_path),
        "pdf_files": [
            {
                "name": path.name,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "pages": pages_by_file.get(path.name, 0),
                "chunks": chunks_by_file.get(path.name, 0),
            }
            for path in pdf_files
        ],
        "pdf_warnings": pdf_warnings,
        "pdf_files_indexed": sum(
            1 for path in pdf_files if chunks_by_file.get(path.name, 0) > 0
        ),
        "owl_records": len(records),
        "owl_chunks": len(ontology_chunks),
        "owl_indexed": True,
        "index": {
            "path": str(run_dir / "vector_store"),
            "chunk_count": index_result.chunk_count,
            "pdf_chunks": index_result.pdf_chunks,
            "ontology_chunks": index_result.ontology_chunks,
            "pdf_count": index_result.pdf_count,
            "built_at": index_result.built_at,
            "fingerprint": index_result.fingerprint,
            "embedding_model": config.EMBEDDING_MODEL,
            "production_index_untouched": str(config.VECTOR_STORE_DIR),
        },
    }
    return {
        "pdf_dir": pdf_dir,
        "owl_path": owl_path,
        "pdf_files": pdf_files,
        "pdf_warnings": pdf_warnings,
        "vector_store": vector_store,
        "embedder": embedder,
        "knowledge": index_knowledge,
        "source_info": source_info,
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def _validate_models(
    *,
    models: Sequence[str],
    base_url: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    try:
        available = list_available_models(base_url)
    except (OllamaUnavailableError, OllamaError) as exc:
        raise BenchmarkSetupError(str(exc)) from exc
    missing = [
        model for model in models if not any(model_matches(name, model) for name in available)
    ]
    if missing:
        commands = "\n".join(
            f"  docker compose exec ollama ollama pull {model}" for model in missing
        )
        raise BenchmarkSetupError(
            "These configured models are not available in Ollama:\n"
            f"{', '.join(missing)}\nPull them with:\n{commands}"
        )

    validation: list[dict[str, Any]] = []
    for model in models:
        print(f"Validating model {model} …")
        started = time.perf_counter()
        try:
            ensure_only_generative_model(
                model,
                base_url=base_url,
                generation_models=list(models),
            )
            preload_model(model, 2048, base_url=base_url)
            elapsed = time.perf_counter() - started
            ps = _ps_snapshot(base_url, model)
            validation.append(
                {
                    "model": model,
                    "success": True,
                    "duration_seconds": round(elapsed, 3),
                    "error": None,
                    "ps": ps,
                }
            )
            print(f"  OK in {elapsed:.1f}s")
        except Exception as exc:
            elapsed = time.perf_counter() - started
            validation.append(
                {
                    "model": model,
                    "success": False,
                    "duration_seconds": round(elapsed, 3),
                    "error": f"{type(exc).__name__}: {exc}",
                    "ps": None,
                }
            )
            raise BenchmarkSetupError(
                f"Model {model} could not be loaded: {exc}. "
                f"Try: docker compose exec ollama ollama pull {model}"
            ) from exc
    return validation, available


# ---------------------------------------------------------------------------
# Warm-up and measured requests
# ---------------------------------------------------------------------------


def _warmup(
    *,
    model: str,
    context_tokens: int,
    chunk_setting: int,
    base_url: str,
    run_id: str,
    writer: csv.DictWriter,
    file_handle: Any,
    warmups: list[dict[str, Any]],
) -> dict[str, Any]:
    started = time.perf_counter()
    error = None
    try:
        preload_model(model, context_tokens, base_url=base_url)
        success = True
    except Exception as exc:
        success = False
        error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - started
    ps = _ps_snapshot(base_url, model)
    row = {
        "run_id": run_id,
        "timestamp_utc": _now_utc(),
        "model": model,
        "context_window_tokens": context_tokens,
        "retrieved_chunk_setting": chunk_setting,
        "duration_seconds": round(elapsed, 3),
        "success": success,
        "error_message": error or "",
        "ollama_ps_size_gb": ps.get("size_gb"),
        "ollama_ps_size_vram_gb": ps.get("size_vram_gb"),
        "gpu_offload_ratio": ps.get("gpu_offload_ratio"),
        "excluded_from_benchmark": True,
    }
    writer.writerow({key: _csv_value(row.get(key)) for key in WARMUP_FIELDS})
    file_handle.flush()
    try:
        os.fsync(file_handle.fileno())
    except OSError:
        pass
    warmups.append({**row, "ps": ps})
    status = "OK" if success else f"FAILED: {error}"
    print(
        f"  Warm-up (excluded) context={context_tokens} chunks={chunk_setting}: "
        f"{elapsed:.1f}s — {status}"
    )
    return ps


def _perform_request(
    *,
    run_id: str,
    request_index: int,
    igpu: Mapping[str, Any],
    model: str,
    context_tokens: int,
    chunk_setting: int,
    question: Mapping[str, str],
    retriever: RAGRetriever,
    ps: Mapping[str, Any],
    base_url: str,
) -> tuple[dict[str, Any], list[RetrievedChunk], list[str]]:
    """Run one logical measured request, retrying at most once on failure."""
    row = _base_row(
        run_id=run_id,
        request_index=request_index,
        igpu=igpu,
        model=model,
        context_tokens=context_tokens,
        chunk_setting=chunk_setting,
        question=question,
        ps=ps,
    )
    errors: list[str] = []
    last_retrieval: list[RetrievedChunk] = []
    last_prompt = None
    last_retrieval_time: float | None = None
    last_prompt_time: float | None = None
    last_call_time: float | None = None

    for attempt in (1, 2):
        retrieval: Any = None
        prompt: Any = None
        try:
            retrieval_started = time.perf_counter()
            retrieval = retriever.retrieve(
                question["text"], history=[], top_k=chunk_setting
            )
            retrieval_time = time.perf_counter() - retrieval_started
            last_retrieval_time = retrieval_time
            last_retrieval = list(retrieval.chunks)
            if not retrieval.chunks:
                raise RuntimeError(
                    "No relevant chunks were retrieved from the benchmark index."
                )

            prompt_started = time.perf_counter()
            prompt = build_prompt(
                question["text"],
                retrieval.chunks,
                [],
                retrieval.hints,
                context_tokens,
            )
            reference = build_prompt(
                question["text"],
                retrieval.chunks,
                [],
                retrieval.hints,
                REFERENCE_CONTEXT,
            )
            prompt_build_time = time.perf_counter() - prompt_started
            last_prompt = prompt
            last_prompt_time = prompt_build_time
            context_truncated = bool(
                len(prompt.included_chunks) < len(reference.included_chunks)
                or prompt.prompt_chars < reference.prompt_chars
            )

            call_started = time.perf_counter()
            try:
                response = generate_answer(
                    model,
                    prompt.messages,
                    context_tokens,
                    base_url=base_url,
                )
            finally:
                last_call_time = time.perf_counter() - call_started

            output_tokens = response.eval_count
            input_tokens = response.prompt_eval_count
            generation_tps = None
            if (
                output_tokens is not None
                and response.eval_duration_seconds is not None
                and response.eval_duration_seconds > 0
            ):
                generation_tps = round(
                    output_tokens / response.eval_duration_seconds, 2
                )
            elif response.tokens_per_second is not None:
                generation_tps = response.tokens_per_second
            prompt_tps = None
            if (
                input_tokens is not None
                and response.prompt_eval_duration_seconds is not None
                and response.prompt_eval_duration_seconds > 0
            ):
                prompt_tps = round(
                    input_tokens / response.prompt_eval_duration_seconds, 2
                )

            used_ids = {chunk.chunk_id for chunk in prompt.included_chunks}
            details = _source_details(retrieval.chunks)
            fallback_used = bool(
                isinstance(response.raw, dict)
                and "primary" in response.raw
                and "fallback" in response.raw
            )
            row.update(
                {
                    "retrieved_chunks_actual": len(retrieval.chunks),
                    "chunks_used_in_prompt": len(prompt.included_chunks),
                    "context_truncated": context_truncated,
                    "retrieved_sources": details["retrieved_sources"],
                    "retrieved_source_files": details["retrieved_source_files"],
                    "retrieved_pages": details["retrieved_pages"],
                    "retrieved_identifiers": details["retrieved_identifiers"],
                    "used_sources": "; ".join(
                        _source_short_id(chunk) for chunk in prompt.included_chunks
                    ),
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "output_limit_exceeded": (
                        output_tokens is not None
                        and output_tokens > config.max_output_tokens(context_tokens)
                    ),
                    "context_window_exceeded": (
                        input_tokens is not None
                        and output_tokens is not None
                        and input_tokens + output_tokens > context_tokens
                    ),
                    "retrieval_time_seconds": round(retrieval_time, 3),
                    "model_load_time_seconds": response.load_duration_seconds,
                    "prompt_processing_time_seconds": response.prompt_eval_duration_seconds,
                    "answer_generation_time_seconds": response.eval_duration_seconds,
                    "model_serving_call_time_seconds": round(last_call_time, 3),
                    "total_application_time_seconds": round(
                        retrieval_time + last_call_time, 3
                    ),
                    "generation_tokens_per_second": generation_tps,
                    "prompt_tokens_per_second": prompt_tps,
                    "ollama_total_duration_seconds": response.total_duration_seconds,
                    "prompt_chars": prompt.prompt_chars,
                    "reference_prompt_chars": reference.prompt_chars,
                    "prompt_build_time_seconds": round(prompt_build_time, 3),
                    "success": True,
                    "error_message": "",
                    "attempts": attempt,
                    "first_attempt_error": errors[0] if errors else "",
                    "retry_attempt_error": errors[1] if len(errors) > 1 else "",
                    "retry_succeeded": bool(attempt == 2),
                    "qwen_fallback_used": fallback_used,
                    "_answer_text": response.content,
                }
            )
            return row, retrieval.chunks, errors
        except Exception as exc:
            error = f"attempt {attempt}: {type(exc).__name__}: {exc}"
            errors.append(error)
            print(f"  [WARN] {error}")
            if attempt == 1:
                time.sleep(2)

    # Both attempts failed. Keep any context that was retrieved before the failure.
    if last_retrieval:
        details = _source_details(last_retrieval)
        row.update(
            {
                "retrieved_chunks_actual": len(last_retrieval),
                "retrieved_sources": details["retrieved_sources"],
                "retrieved_source_files": details["retrieved_source_files"],
                "retrieved_pages": details["retrieved_pages"],
                "retrieved_identifiers": details["retrieved_identifiers"],
            }
        )
    if last_prompt is not None:
        row["chunks_used_in_prompt"] = len(last_prompt.included_chunks)
        row["prompt_chars"] = last_prompt.prompt_chars
    if last_retrieval_time is not None:
        row["retrieval_time_seconds"] = round(last_retrieval_time, 3)
    if last_prompt_time is not None:
        row["prompt_build_time_seconds"] = round(last_prompt_time, 3)
    if last_call_time is not None:
        row["model_serving_call_time_seconds"] = round(last_call_time, 3)
        if last_retrieval_time is not None:
            row["total_application_time_seconds"] = round(
                last_retrieval_time + last_call_time, 3
            )
    row.update(
        {
            "success": False,
            "error_message": "; ".join(errors),
            "attempts": len(errors),
            "first_attempt_error": errors[0] if errors else "",
            "retry_attempt_error": errors[1] if len(errors) > 1 else "",
            "retry_succeeded": False,
        }
    )
    return row, last_retrieval, errors


def _answer_block(
    row: Mapping[str, Any],
    chunks: Sequence[RetrievedChunk],
    used_chunk_ids: Mapping[str, Any] | set[int] | None,
    answer: str,
) -> str:
    used_ids = set(used_chunk_ids or [])
    lines = [
        "=" * 100,
        f"REQUEST {row.get('request_index', '?')} | "
        f"MODEL {row.get('model')} | CONTEXT {row.get('context_window_tokens')} | "
        f"CHUNKS SETTING {row.get('retrieved_chunk_setting')} | "
        f"QUESTION {row.get('question_id')}",
        "=" * 100,
        f"Timestamp: {row.get('timestamp_utc')}",
        f"Question: {row.get('question')}",
        f"Success: {row.get('success')}",
        f"Attempts: {row.get('attempts', 1)}",
        f"iGPU allocation: {row.get('igpu_allocation_gb')} GB "
        f"({row.get('igpu_detection_source')})",
        f"Retrieved chunks: actual={row.get('retrieved_chunks_actual', '—')}, "
        f"used in prompt={row.get('chunks_used_in_prompt', '—')}, "
        f"context truncated={row.get('context_truncated', '—')}",
        f"Sources/files: {row.get('retrieved_source_files') or '—'}",
        f"Identifiers: {row.get('retrieved_identifiers') or '—'}",
        "",
        "Retrieved source chunks:",
        _sources_for_answer(chunks, used_ids),
        "",
        f"Tokens: input={_fmt_int(row.get('input_tokens'))}, "
        f"output={_fmt_int(row.get('output_tokens'))}, "
        f"output limit={row.get('output_token_limit')}, "
        f"output limit exceeded={row.get('output_limit_exceeded')}, "
        f"context window exceeded={row.get('context_window_exceeded')}",
        f"Timing: retrieval={_fmt(row.get('retrieval_time_seconds'))} s, "
        f"load={_fmt(row.get('model_load_time_seconds'))} s, "
        f"prompt={_fmt(row.get('prompt_processing_time_seconds'))} s, "
        f"generation={_fmt(row.get('answer_generation_time_seconds'))} s, "
        f"model call={_fmt(row.get('model_serving_call_time_seconds'))} s, "
        f"total app={_fmt(row.get('total_application_time_seconds'))} s",
        f"Speed: generation={_fmt(row.get('generation_tokens_per_second'), 2)} tok/s, "
        f"prompt={_fmt(row.get('prompt_tokens_per_second'), 2)} tok/s",
        f"Qwen fallback used: {row.get('qwen_fallback_used', False)}",
        f"Ollama /api/ps: model size={_fmt(row.get('ollama_ps_size_gb'), 2)} GB, "
        f"VRAM size={_fmt(row.get('ollama_ps_size_vram_gb'), 2)} GB, "
        f"GPU ratio={_fmt(row.get('gpu_offload_ratio'), 2)}",
    ]
    if row.get("first_attempt_error"):
        lines.append(f"First-attempt error: {row.get('first_attempt_error')}")
    if row.get("retry_attempt_error"):
        lines.append(f"Retry error: {row.get('retry_attempt_error')}")
    if row.get("error_message"):
        lines.append(f"Final error: {row.get('error_message')}")
    lines.extend(["", "Answer:", answer.strip() if answer else "(no answer)", "", ""])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Analysis and output
# ---------------------------------------------------------------------------


def _successful_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [
        row
        for row in rows
        if str(row.get("success", "")).lower() in {"true", "1", "yes"}
    ]


def _dataframe(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows))
    for column in [
        "context_window_tokens",
        "retrieved_chunk_setting",
        "retrieved_chunks_actual",
        "chunks_used_in_prompt",
        "input_tokens",
        "output_tokens",
        "output_token_limit",
        "retrieval_time_seconds",
        "model_load_time_seconds",
        "prompt_processing_time_seconds",
        "answer_generation_time_seconds",
        "model_serving_call_time_seconds",
        "total_application_time_seconds",
        "generation_tokens_per_second",
        "prompt_tokens_per_second",
        "ollama_total_duration_seconds",
        "prompt_build_time_seconds",
        "gpu_offload_ratio",
    ]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "success" in frame.columns:
        frame["success_bool"] = frame["success"].astype(str).str.lower() == "true"
    else:
        frame["success_bool"] = False
    if "context_truncated" in frame.columns:
        frame["context_truncated_bool"] = (
            frame["context_truncated"].astype(str).str.lower() == "true"
        )
    return frame


def _group_means(
    df: pd.DataFrame,
    group_columns: Sequence[str],
    metrics: Sequence[str],
) -> pd.DataFrame:
    available = [column for column in metrics if column in df.columns]
    if df.empty:
        return pd.DataFrame(columns=[*group_columns, *available, "n_success"])
    grouped = (
        df.groupby(list(group_columns), dropna=False)
        .agg(**{metric: (metric, "mean") for metric in available}, n_success=("success_bool", "sum"))
        .reset_index()
    )
    return grouped


def _stats_text(values: Iterable[Any], digits: int = 2) -> str:
    data = [
        float(value)
        for value in values
        if value is not None and not (isinstance(value, float) and math.isnan(value))
    ]
    if not data:
        return "—"
    return (
        f"{statistics.fmean(data):.{digits}f} / {statistics.median(data):.{digits}f} / "
        f"{min(data):.{digits}f} / {max(data):.{digits}f}"
    )


def _effect_direction(values: Mapping[int, float | None]) -> str:
    ordered = [(key, values[key]) for key in sorted(values) if values[key] is not None]
    if len(ordered) < 2:
        return "nedostatok úspešných dát"
    names = " → ".join(f"{key}: {value:.2f}" for key, value in ordered)
    first = ordered[0][1]
    last = ordered[-1][1]
    if last > first * 1.02:
        direction = "rastie"
    elif last < first * 0.98:
        direction = "klesá"
    else:
        direction = "je približne stabilný"
    return f"{names} ({direction})"


def _build_summary(
    *,
    run_config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    warmups: Sequence[Mapping[str, Any]],
    setup_error: str | None,
    chart_files: Sequence[Path],
) -> str:
    df = _dataframe(rows)
    successes = df[df["success_bool"]] if not df.empty else df
    failures = df[~df["success_bool"]] if not df.empty else df
    model_order = list(run_config.get("models", []))
    context_order = list(run_config.get("context_sizes", []))
    chunk_order = list(run_config.get("chunk_counts", []))
    expected = int(run_config.get("expected_requests", EXPECTED_REQUESTS))

    lines: list[str] = [
        "# RAG benchmark summary",
        "",
        f"- Run: `{run_config.get('run_id')}`",
        f"- Script version: `{run_config.get('script_version')}`",
        f"- Started: {run_config.get('started_at_utc')}",
        f"- Finished: {run_config.get('finished_at_utc') or 'not finished'}",
        f"- Status: **{run_config.get('status')}**",
        f"- iGPU allocation: **{run_config.get('igpu', {}).get('allocation_gb', 'unknown')} GB** "
        f"(source: `{run_config.get('igpu', {}).get('detection_source', 'unknown')}`)",
        f"- CPU: {run_config.get('system', {}).get('cpu_model', 'unknown')}",
        f"- System RAM: {run_config.get('system', {}).get('memory_total_gb', 'unknown')} GB",
        f"- Models: {', '.join(model_order)}",
        f"- Context sizes: {', '.join(str(value) for value in context_order)}",
        f"- Retrieved-chunk settings: {', '.join(str(value) for value in chunk_order)}",
        f"- Measured logical requests defined: {expected}",
        f"- Measured logical requests completed: {len(df)}",
        f"- Successful: {len(successes)}",
        f"- Failed: {len(failures)}",
        f"- Warm-up requests excluded: {len(warmups)}",
        "",
    ]

    if setup_error:
        lines.extend(
            [
                "## Setup failure",
                "",
                "The benchmark did not start the measured workload because setup failed:",
                "",
                "```text",
                setup_error.strip(),
                "```",
                "",
                "**No benchmark numbers below should be treated as valid.**",
                "",
            ]
        )

    if df.empty:
        lines.extend(["## Result", "", "No measured request rows were produced.", ""])
        return "\n".join(lines)

    successful_text = "135/135" if len(successes) == expected else f"{len(successes)}/{expected}"
    lines.extend(
        [
            "## Executive result",
            "",
            f"- **{successful_text} measured API-level requests successful.**",
            f"- Failed requests: **{len(failures)}**.",
            f"- Strict context-window validity: **"
            f"{'YES' if run_config.get('strict_context_valid') else 'NO'}** "
            f"({run_config.get('counts', {}).get('context_window_overruns', '?')} "
            f"rows had input+output > selected context).",
            f"- Strict primary output-limit validity: **"
            f"{'YES' if run_config.get('strict_output_limit_valid') else 'NO'}** "
            f"({run_config.get('counts', {}).get('output_limit_overruns', '?')} "
            f"rows exceeded the 512 primary limit via Qwen fallback).",
            f"- The CSV has one row per logical request; retries are recorded in the "
            f"`attempts`, `first_attempt_error`, `retry_attempt_error` and "
            f"`retry_succeeded` columns.",
            f"- Only successful rows are used for metric statistics.",
            "",
        ]
    )

    # Overall by model.
    if not successes.empty:
        overall_rows = []
        for model in model_order:
            subset = successes[successes["model"] == model]
            all_subset = df[df["model"] == model]
            if subset.empty:
                overall_rows.append([model, len(all_subset), 0, "—", "—", "—", "—"])
                continue
            overall_rows.append(
                [
                    model,
                    len(all_subset),
                    len(subset),
                    _stats_text(subset["generation_tokens_per_second"], 2),
                    _stats_text(subset["answer_generation_time_seconds"], 2),
                    _stats_text(subset["total_application_time_seconds"], 2),
                    _stats_text(subset["prompt_processing_time_seconds"], 2),
                ]
            )
        lines.extend(
            [
                "## Generation speed and timing by model",
                "",
                "Speed/time cells are `average / median / min / max` over successful requests.",
                "",
                _markdown_table(
                    [
                        "Model",
                        "Rows",
                        "Successful",
                        "Generation tok/s",
                        "Generation time s",
                        "Total app time s",
                        "Prompt processing s",
                    ],
                    overall_rows,
                ),
                "",
            ]
        )

        # By model & context.
        context_rows = []
        for model in model_order:
            for context in context_order:
                subset = successes[
                    (successes["model"] == model)
                    & (successes["context_window_tokens"] == context)
                ]
                context_rows.append(
                    [
                        model,
                        context,
                        len(subset),
                        _fmt(subset["generation_tokens_per_second"].mean(), 2)
                        if not subset.empty
                        else "—",
                        _fmt(subset["answer_generation_time_seconds"].mean(), 3)
                        if not subset.empty
                        else "—",
                        _fmt(subset["prompt_processing_time_seconds"].mean(), 3)
                        if not subset.empty
                        else "—",
                        _fmt(subset["total_application_time_seconds"].mean(), 3)
                        if not subset.empty
                        else "—",
                        _fmt(subset["input_tokens"].mean(), 1)
                        if not subset.empty
                        else "—",
                        _fmt(subset["output_tokens"].mean(), 1)
                        if not subset.empty
                        else "—",
                    ]
                )
        lines.extend(
            [
                "## By model and context size",
                "",
                _markdown_table(
                    [
                        "Model",
                        "Context",
                        "n",
                        "Gen tok/s",
                        "Gen s",
                        "Prompt s",
                        "Total app s",
                        "Input tok",
                        "Output tok",
                    ],
                    context_rows,
                ),
                "",
            ]
        )

        # By model & chunks.
        chunk_rows = []
        for model in model_order:
            for chunks in chunk_order:
                subset = successes[
                    (successes["model"] == model)
                    & (successes["retrieved_chunk_setting"] == chunks)
                ]
                chunk_rows.append(
                    [
                        model,
                        chunks,
                        len(subset),
                        _fmt(subset["generation_tokens_per_second"].mean(), 2)
                        if not subset.empty
                        else "—",
                        _fmt(subset["answer_generation_time_seconds"].mean(), 3)
                        if not subset.empty
                        else "—",
                        _fmt(subset["retrieval_time_seconds"].mean(), 3)
                        if not subset.empty
                        else "—",
                        _fmt(subset["total_application_time_seconds"].mean(), 3)
                        if not subset.empty
                        else "—",
                        _fmt(subset["input_tokens"].mean(), 1)
                        if not subset.empty
                        else "—",
                        _fmt(subset["output_tokens"].mean(), 1)
                        if not subset.empty
                        else "—",
                    ]
                )
        lines.extend(
            [
                "## By model and retrieved-chunk setting",
                "",
                _markdown_table(
                    [
                        "Model",
                        "Chunks",
                        "n",
                        "Gen tok/s",
                        "Gen s",
                        "Retrieval s",
                        "Total app s",
                        "Input tok",
                        "Output tok",
                    ],
                    chunk_rows,
                ),
                "",
            ]
        )

        # Token/time statistics overall.
        token_rows = []
        for model in model_order:
            subset = successes[successes["model"] == model]
            token_rows.append(
                [
                    model,
                    _fmt(subset["input_tokens"].mean(), 1) if not subset.empty else "—",
                    _fmt(subset["input_tokens"].median(), 1) if not subset.empty else "—",
                    _fmt(subset["output_tokens"].mean(), 1) if not subset.empty else "—",
                    _fmt(subset["output_tokens"].median(), 1) if not subset.empty else "—",
                    _fmt(subset["retrieval_time_seconds"].mean(), 3) if not subset.empty else "—",
                    _fmt(subset["retrieval_time_seconds"].median(), 3) if not subset.empty else "—",
                    _fmt(subset["prompt_processing_time_seconds"].mean(), 3)
                    if not subset.empty
                    else "—",
                    _fmt(subset["total_application_time_seconds"].mean(), 3)
                    if not subset.empty
                    else "—",
                ]
            )
        lines.extend(
            [
                "## Token and timing statistics",
                "",
                _markdown_table(
                    [
                        "Model",
                        "Avg input",
                        "Median input",
                        "Avg output",
                        "Median output",
                        "Avg retrieval s",
                        "Median retrieval s",
                        "Avg prompt s",
                        "Avg total app s",
                    ],
                    token_rows,
                ),
                "",
            ]
        )

        # Chunk effect.
        chunk_effect_rows = []
        for chunks in chunk_order:
            subset = successes[
                successes["retrieved_chunk_setting"] == chunks
            ]
            chunk_effect_rows.append(
                [
                    chunks,
                    len(subset),
                    _fmt(subset["generation_tokens_per_second"].mean(), 2)
                    if not subset.empty
                    else "—",
                    _fmt(subset["answer_generation_time_seconds"].mean(), 3)
                    if not subset.empty
                    else "—",
                    _fmt(subset["retrieval_time_seconds"].mean(), 3)
                    if not subset.empty
                    else "—",
                    _fmt(subset["total_application_time_seconds"].mean(), 3)
                    if not subset.empty
                    else "—",
                ]
            )
        lines.extend(
            [
                "## Effect of retrieved-chunk setting (all models)",
                "",
                _markdown_table(
                    [
                        "Chunks",
                        "n",
                        "Gen tok/s",
                        "Gen s",
                        "Retrieval s",
                        "Total app s",
                    ],
                    chunk_effect_rows,
                ),
                "",
                "Generation time by chunk setting: "
                + _effect_direction(
                    {
                        chunks: (
                            float(
                                successes[
                                    successes["retrieved_chunk_setting"] == chunks
                                ]["answer_generation_time_seconds"].mean()
                            )
                            if not successes[
                                successes["retrieved_chunk_setting"] == chunks
                            ].empty
                            else None
                        )
                        for chunks in chunk_order
                    }
                ),
                "",
            ]
        )

        # Context effect.
        context_effect_rows = []
        for context in context_order:
            subset = successes[
                successes["context_window_tokens"] == context
            ]
            context_effect_rows.append(
                [
                    context,
                    len(subset),
                    _fmt(subset["generation_tokens_per_second"].mean(), 2)
                    if not subset.empty
                    else "—",
                    _fmt(subset["answer_generation_time_seconds"].mean(), 3)
                    if not subset.empty
                    else "—",
                    _fmt(subset["prompt_processing_time_seconds"].mean(), 3)
                    if not subset.empty
                    else "—",
                    _fmt(subset["input_tokens"].mean(), 1)
                    if not subset.empty
                    else "—",
                    _fmt(subset["total_application_time_seconds"].mean(), 3)
                    if not subset.empty
                    else "—",
                ]
            )
        lines.extend(
            [
                "## Effect of context-window size (all models)",
                "",
                _markdown_table(
                    [
                        "Context",
                        "n",
                        "Gen tok/s",
                        "Gen s",
                        "Prompt s",
                        "Input tok",
                        "Total app s",
                    ],
                    context_effect_rows,
                ),
                "",
                "Generation speed by context: "
                + _effect_direction(
                    {
                        context: (
                            float(
                                successes[
                                    successes["context_window_tokens"] == context
                                ]["generation_tokens_per_second"].mean()
                            )
                            if not successes[
                                successes["context_window_tokens"] == context
                            ].empty
                            else None
                        )
                        for context in context_order
                    }
                ),
                "",
            ]
        )

        # Fastest/slowest.
        group = (
            successes.groupby(
                ["model", "context_window_tokens", "retrieved_chunk_setting"],
                dropna=False,
            )["total_application_time_seconds"]
            .mean()
            .reset_index()
        )
        if not group.empty:
            group = group.sort_values("total_application_time_seconds")
            fastest = group.iloc[0]
            slowest = group.iloc[-1]
            lines.extend(
                [
                    "## Fastest and slowest configuration",
                    "",
                    f"- Fastest average total application time: **{fastest['model']} / "
                    f"context {int(fastest['context_window_tokens'])} / "
                    f"chunks {int(fastest['retrieved_chunk_setting'])}** — "
                    f"{fastest['total_application_time_seconds']:.3f} s.",
                    f"- Slowest average total application time: **{slowest['model']} / "
                    f"context {int(slowest['context_window_tokens'])} / "
                    f"chunks {int(slowest['retrieved_chunk_setting'])}** — "
                    f"{slowest['total_application_time_seconds']:.3f} s.",
                    "",
                ]
            )

        # Truncation.
        if "context_truncated_bool" in df.columns:
            trunc_rows = []
            for context in context_order:
                subset = successes[successes["context_window_tokens"] == context]
                truncated = int(subset["context_truncated_bool"].sum()) if not subset.empty else 0
                overrun = 0
                output_overrun = 0
                if not subset.empty:
                    if "context_window_exceeded" in subset.columns:
                        overrun = int(
                            (
                                subset["context_window_exceeded"]
                                .astype(str)
                                .str.lower()
                                == "true"
                            ).sum()
                        )
                    if "output_limit_exceeded" in subset.columns:
                        output_overrun = int(
                            (
                                subset["output_limit_exceeded"]
                                .astype(str)
                                .str.lower()
                                == "true"
                            ).sum()
                        )
                trunc_rows.append(
                    [
                        context,
                        len(subset),
                        truncated,
                        len(subset) - truncated,
                        _fmt(subset["chunks_used_in_prompt"].mean(), 2)
                        if not subset.empty
                        else "—",
                        overrun,
                        output_overrun,
                    ]
                )
            lines.extend(
                [
                    "## Context truncation",
                    "",
                    "`context_truncated=true` means the existing prompt packer used fewer "
                    "chunks or shorter excerpts than the maximum reference pack for the "
                    "same retrieval. This is expected especially at 2048 tokens.",
                    "",
                    _markdown_table(
                        [
                            "Context",
                            "Successful rows",
                            "Truncated",
                            "Not truncated",
                            "Avg chunks used in prompt",
                            "Input+output > context",
                            "Output > primary limit",
                        ],
                        trunc_rows,
                    ),
                    "",
                    "`Input+output > context` counts rows where input and output "
                    "tokens together exceeded the selected context window; "
                    "`Output > primary limit` counts Qwen fallback rows where the "
                    "combined output exceeded the project's primary per-context "
                    "output budget.",
                    "",
                ]
            )

    # iGPU / CPU offload.
    ps_rows = []
    for model in model_order:
        snapshots = [
            warmup["ps"]
            for warmup in warmups
            if warmup.get("model") == model and warmup.get("ps")
        ]
        ratios = [
            snapshot.get("gpu_offload_ratio")
            for snapshot in snapshots
            if snapshot.get("gpu_offload_ratio") is not None
        ]
        sizes = [
            snapshot.get("size_gb")
            for snapshot in snapshots
            if snapshot.get("size_gb") is not None
        ]
        vrams = [
            snapshot.get("size_vram_gb")
            for snapshot in snapshots
            if snapshot.get("size_vram_gb") is not None
        ]
        ps_rows.append(
            [
                model,
                _fmt(statistics.mean(sizes), 2) if sizes else "—",
                _fmt(statistics.mean(vrams), 2) if vrams else "—",
                _fmt(min(ratios), 2) if ratios else "—",
                _fmt(max(ratios), 2) if ratios else "—",
                (
                    "CPU-only (0 GiB in VRAM)"
                    if ratios and max(ratios) <= 0.0
                    else (
                        "partial CPU offload"
                        if ratios and min(ratios) < 0.95
                        else ("fully in VRAM" if ratios else "unknown")
                    )
                ),
            ]
        )
    lines.extend(
        [
            "## iGPU allocation and Ollama offload",
            "",
            f"- Detected iGPU allocation: **{run_config.get('igpu', {}).get('allocation_gb', 'unknown')} GB**.",
            f"- Detection source: `{run_config.get('igpu', {}).get('detection_source', 'unknown')}`.",
            "- Ollama `/api/ps` `size_vram / size` ratio below 0.95 indicates that "
            "some model layers were kept outside dedicated VRAM (CPU/shared memory).",
            "- No BIOS, driver, Docker or iGPU allocation setting was changed.",
            "",
            _markdown_table(
                [
                    "Model",
                    "Avg model size GB",
                    "Avg VRAM size GB",
                    "Min GPU ratio",
                    "Max GPU ratio",
                    "Interpretation",
                ],
                ps_rows,
            ),
            "",
        ]
    )

    # Failures.
    lines.extend(["## Failures and retries", ""])
    if failures.empty:
        lines.append("No failed measured requests.")
    else:
        failure_rows = []
        for _, failure in failures.iterrows():
            failure_rows.append(
                [
                    failure.get("request_index"),
                    failure.get("model"),
                    failure.get("context_window_tokens"),
                    failure.get("retrieved_chunk_setting"),
                    failure.get("question_id"),
                    str(failure.get("error_message", ""))[:240],
                ]
            )
        lines.append(
            _markdown_table(
                ["#", "Model", "Context", "Chunks", "Question", "Error"],
                failure_rows,
            )
        )
    retry_count = sum(
        1 for row in rows if _int_or_none(row.get("attempts")) == 2
    )
    lines.extend(
        [
            "",
            f"- Logical requests with a retry: **{retry_count}**.",
            f"- Warm-ups excluded from all tables: **{len(warmups)}**.",
            "",
        ]
    )

    # Notes.
    lines.extend(
        [
            "## Notes",
            "",
            "- The measured workload is 3 models × 5 questions × 3 contexts × "
            "3 chunk settings = 135 logical requests. Warm-up and validation calls "
            "are not part of the 135.",
            "- One warm-up request per model/context/chunk combination uses the "
            "project's existing `preload_model` path at the selected context size. "
            "It is recorded in `warmups.csv` and excluded from all metric tables.",
            "- Output limit policy: "
            f"`{run_config.get('output_token_limit_policy')}`. The app's own UI "
            "still uses its context-dependent project budget; this benchmark opts "
            "for a fixed primary limit to compare contexts and models.",
            "- Temperature and seed are the project settings: "
            f"{run_config.get('temperature')} / {run_config.get('seed')}.",
            "- The benchmark index is a new SQLite+numpy index inside the run directory. "
            "The production app index and chat database were not deleted, recreated or "
            "modified.",
            f"- PDF source used: `{run_config.get('corpus', {}).get('pdf_dir')}`. "
            f"OWL source used: `{run_config.get('corpus', {}).get('owl_path')}`.",
            "- The user may rerun the script after manually changing the iGPU allocation "
            "(e.g. 4, 6 or 8 GB). The script records the value it detects, if any, and "
            "never changes it.",
            "- A failed request is recorded with `success=false`; the script retries "
            "once and records both errors. Results are not declared valid if any "
            "request failed.",
            "",
        ]
    )
    if chart_files:
        lines.extend(
            [
                "## Charts",
                "",
                *[f"- `charts/{path.name}`" for path in chart_files],
                "",
            ]
        )
    return "\n".join(lines)


def _chart_line_grid(
    successes: pd.DataFrame,
    *,
    metric: str,
    ylabel: str,
    title: str,
    filename: Path,
    models: Sequence[str],
    contexts: Sequence[int],
    chunks: Sequence[int],
) -> Path | None:
    if successes.empty:
        return None
    fig, axes = plt.subplots(1, len(models), figsize=(5.0 * len(models), 4.6), squeeze=False)
    for index, model in enumerate(models):
        axis = axes[0][index]
        subset_model = successes[successes["model"] == model]
        plotted = False
        for chunk in chunks:
            subset = (
                subset_model[subset_model["retrieved_chunk_setting"] == chunk]
                .groupby("context_window_tokens")[metric]
                .mean()
                .reindex(contexts)
            )
            if subset.notna().any():
                axis.plot(
                    [str(value) for value in contexts],
                    subset.values,
                    marker="o",
                    label=f"{chunk} chunks",
                )
                plotted = True
        axis.set_title(model)
        axis.set_xlabel("Context window (tokens)")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        if plotted:
            axis.legend(fontsize=8)
        else:
            axis.text(0.5, 0.5, "no successful data", ha="center", va="center")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filename


def _generate_charts(
    *,
    run_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    models: Sequence[str],
    contexts: Sequence[int],
    chunks: Sequence[int],
) -> list[Path]:
    charts_dir = run_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    df = _dataframe(rows)
    successes = df[df["success_bool"]] if not df.empty else df
    files: list[Path] = []

    chart_specs = [
        (
            "generation_tokens_per_second",
            "Generation speed (tokens/s)",
            "Generation speed by model, context and chunk setting",
            "01_generation_speed_by_model_context_chunks.png",
        ),
        (
            "answer_generation_time_seconds",
            "Answer generation time (s)",
            "Generation time by model, context and chunk setting",
            "02_generation_time_by_model_context_chunks.png",
        ),
        (
            "total_application_time_seconds",
            "Total application time (s)",
            "Total application time by model, context and chunk setting",
            "03_total_application_time_by_model_context_chunks.png",
        ),
        (
            "prompt_processing_time_seconds",
            "Prompt processing time (s)",
            "Prompt processing time by model, context and chunk setting",
            "04_prompt_processing_time_by_model_context_chunks.png",
        ),
    ]
    for metric, ylabel, title, filename in chart_specs:
        path = _chart_line_grid(
            successes,
            metric=metric,
            ylabel=ylabel,
            title=title,
            filename=charts_dir / filename,
            models=models,
            contexts=contexts,
            chunks=chunks,
        )
        if path:
            files.append(path)

    # Retrieval time by chunk setting.
    if not successes.empty and "retrieval_time_seconds" in successes.columns:
        grouped = (
            successes.groupby("retrieved_chunk_setting")["retrieval_time_seconds"]
            .agg(["mean", "std", "count"])
            .reindex(chunks)
        )
        fig, axis = plt.subplots(figsize=(7.5, 4.6))
        axis.bar(
            [str(value) for value in grouped.index],
            grouped["mean"].fillna(0).values,
            yerr=grouped["std"].fillna(0).values,
            capsize=5,
            color="#4c72b0",
        )
        for index, (mean, count) in enumerate(zip(grouped["mean"], grouped["count"])):
            if not pd.isna(mean):
                axis.text(index, float(mean), f"n={int(count)}", ha="center", va="bottom")
        axis.set_xlabel("Retrieved-chunk setting")
        axis.set_ylabel("Mean retrieval time (s)")
        axis.set_title("Retrieval time by retrieved-chunk setting (successful requests)")
        axis.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        path = charts_dir / "05_retrieval_time_by_chunks.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        files.append(path)

    # Input tokens by context and chunk setting.
    if not successes.empty and "input_tokens" in successes.columns:
        grouped = (
            successes.groupby(["context_window_tokens", "retrieved_chunk_setting"])[
                "input_tokens"
            ]
            .mean()
            .reset_index()
        )
        labels = [
            f"{int(row['context_window_tokens'])}/{int(row['retrieved_chunk_setting'])}"
            for _, row in grouped.iterrows()
        ]
        fig, axis = plt.subplots(figsize=(10.0, 4.8))
        axis.bar(labels, grouped["input_tokens"].values, color="#55a868")
        axis.set_xlabel("Context / retrieved chunks")
        axis.set_ylabel("Mean input tokens")
        axis.set_title("Input-token count by context and retrieved-chunk setting")
        axis.tick_params(axis="x", rotation=45)
        axis.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        path = charts_dir / "06_input_tokens_by_context_chunks.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        files.append(path)

    if not files:
        (charts_dir / "NO_SUCCESSFUL_DATA.txt").write_text(
            "No successful measured requests, so no metric charts were generated.\n",
            encoding="utf-8",
        )
    return files


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the 135-request RAG benchmark against the three configured "
            "Ollama models, using the existing project pipeline."
        )
    )
    parser.add_argument("--pdf-dir", type=Path, default=None)
    parser.add_argument("--owl", type=Path, default=None)
    parser.add_argument(
        "--ollama-url",
        default=None,
        help="Ollama base URL. Defaults to OLLAMA_BASE_URL from the environment.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "benchmark_results",
        help="Root output directory; a timestamped run_* folder is created inside.",
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        default=None,
        help="Development smoke-test limit; the default runs all 135 requests.",
    )
    return parser.parse_args(argv)


def _resolve_ollama_url(args: argparse.Namespace) -> str:
    if args.ollama_url:
        base = args.ollama_url.rstrip("/")
    else:
        env_url = os.environ.get("OLLAMA_BASE_URL", "").strip()
        if env_url:
            base = env_url.rstrip("/")
        else:
            # Host-side convenience; the Docker service uses http://ollama:11434.
            try:
                requests.get("http://localhost:11434/api/tags", timeout=3).raise_for_status()
                base = "http://localhost:11434"
            except Exception:
                base = config.OLLAMA_BASE_URL.rstrip("/")
    print(f"Ollama URL: {base}")
    return base


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    base_url = _resolve_ollama_url(args)
    config.OLLAMA_READ_TIMEOUT = max(900, int(config.OLLAMA_READ_TIMEOUT))

    models = list(config.GENERATION_MODELS)
    if len(models) != 3:
        print(
            f"ERROR: expected exactly 3 configured generation models, got {len(models)}: "
            f"{models}",
            file=sys.stderr,
        )
        return 2
    contexts = list(config.CONTEXT_TOKEN_OPTIONS)
    chunks = list(config.TOP_K_OPTIONS)
    if set(contexts) != set(CONTEXT_SIZES) or set(chunks) != set(CHUNK_COUNTS):
        print(
            f"ERROR: project config context/chunk options are {contexts}/{chunks}, "
            f"expected {CONTEXT_SIZES}/{CHUNK_COUNTS}.",
            file=sys.stderr,
        )
        return 2

    run_id = _run_id()
    output_root = args.output_dir.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / f"run_{run_id}"
    suffix = 1
    while run_dir.exists():
        run_dir = output_root / f"run_{run_id}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True)
    charts_dir = run_dir / "charts"
    charts_dir.mkdir()

    csv_path = run_dir / "benchmark_results.csv"
    answers_path = run_dir / "answers.txt"
    summary_path = run_dir / "summary.md"
    config_path = run_dir / "run_config.json"
    warmups_path = run_dir / "warmups.csv"

    started_at = _now_utc()
    system_info = detect_system_and_igpu()
    igpu = system_info["igpu"]
    system = system_info["system"]
    run_config: dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "run_id": run_id,
        "started_at_utc": started_at,
        "finished_at_utc": None,
        "status": "starting",
        "success": False,
        "models": models,
        "context_sizes": contexts,
        "chunk_counts": chunks,
        "questions": list(QUESTIONS),
        "domain_topic": DOMAIN_TOPIC,
        "question_language": "sk",
        "temperature": config.TEMPERATURE,
        "seed": config.SEED,
        "output_token_limit_policy": (
            "fixed 512 primary output tokens for every model and every context "
            "so the benchmark is comparable; the existing Qwen emergency fallback "
            "is allowed but flagged when it exceeds the primary limit"
        ),
        "output_token_limits": {
            str(context): BENCHMARK_OUTPUT_TOKEN_LIMIT for context in contexts
        },
        "max_output_tokens_default_if_missing": None,
        "ollama_base_url": base_url,
        "embedding_model": config.EMBEDDING_MODEL,
        "request_timeout_seconds": config.OLLAMA_READ_TIMEOUT,
        "expected_requests": EXPECTED_REQUESTS,
        "warmups_per_combination": 1,
        "igpu": igpu,
        "system": system,
        "source_resolution": None,
        "corpus": None,
        "model_validation": [],
        "warmups": [],
        "warmup_count": 0,
        "counts": {
            "completed": 0,
            "successful": 0,
            "failed": 0,
            "retries": 0,
        },
        "failures": [],
        "files": {
            "run_dir": str(run_dir),
            "csv": str(csv_path),
            "answers": str(answers_path),
            "summary": str(summary_path),
            "run_config": str(config_path),
            "warmups": str(warmups_path),
            "charts_dir": str(charts_dir),
            "benchmark_index": str(run_dir / "vector_store"),
        },
        "notes": [
            "The existing project pipeline was reused; no new inference backend, "
            "vector database or retrieval method was introduced.",
            "A new benchmark-only index was created. The production rag_index and "
            "chat_db were not modified or deleted.",
            "BIOS/iGPU allocation was only read (sysfs); it was never changed.",
            "Warm-up requests are excluded from the 135 measured requests.",
        ],
    }
    _write_json_atomic(config_path, run_config)

    rows: list[dict[str, Any]] = []
    warmups: list[dict[str, Any]] = []
    setup_error: str | None = None
    source_info_holder: dict[str, Any] = {}
    chart_files: list[Path] = []
    answer_header = (
        f"RAG benchmark run {run_id}\n"
        f"Models: {', '.join(models)}\n"
        f"Contexts: {contexts}\n"
        f"Retrieved chunks: {chunks}\n"
        f"iGPU allocation: {igpu.get('allocation_gb', 'unknown')} GB "
        f"({igpu.get('detection_source', 'unknown')})\n"
        "Grouped by model, context size, retrieved-chunk setting, question.\n"
        f"{'=' * 100}\n\n"
    )
    answers_path.write_text(answer_header, encoding="utf-8")

    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
    csv_writer.writeheader()
    csv_file.flush()
    try:
        os.fsync(csv_file.fileno())
    except OSError:
        pass

    warmup_file = warmups_path.open("w", newline="", encoding="utf-8")
    warmup_writer = csv.DictWriter(warmup_file, fieldnames=WARMUP_FIELDS)
    warmup_writer.writeheader()
    warmup_file.flush()

    answers_file = answers_path.open("a", encoding="utf-8")

    def append_row(row: Mapping[str, Any]) -> None:
        csv_writer.writerow({field: _csv_value(row.get(field)) for field in CSV_FIELDS})
        csv_file.flush()
        try:
            os.fsync(csv_file.fileno())
        except OSError:
            pass

    def append_answer(text: str) -> None:
        answers_file.write(text)
        answers_file.flush()
        try:
            os.fsync(answers_file.fileno())
        except OSError:
            pass

    try:
        pdf_dir, owl_path, source_note = _resolve_source_paths(args)
        run_config["source_resolution"] = source_note
        print(source_note)
        _write_json_atomic(config_path, run_config)
        prepared = _validate_and_index(
            pdf_dir=pdf_dir,
            owl_path=owl_path,
            run_dir=run_dir,
            base_url=base_url,
            progress_callback=lambda message, fraction: print(
                f"  index [{fraction * 100:3.0f}%] {message}"
            ),
        )
        source_info_holder = prepared
        run_config["corpus"] = prepared["source_info"]
        run_config["status"] = "validating models"
        _write_json_atomic(config_path, run_config)

        validation, available = _validate_models(models=models, base_url=base_url)
        run_config["model_validation"] = validation
        run_config["ollama_available_models"] = available
        run_config["status"] = "running measured requests"
        _write_json_atomic(config_path, run_config)

        retriever = RAGRetriever(
            prepared["embedder"], prepared["vector_store"], prepared["knowledge"]
        )

        request_index = 0
        last_used_model: str | None = None
        target_requests = (
            min(EXPECTED_REQUESTS, args.max_requests)
            if args.max_requests is not None
            else EXPECTED_REQUESTS
        )
        stop = False
        for model_index, model in enumerate(models, start=1):
            last_used_model = model
            print(f"\n{'=' * 90}\nModel {model_index}/{len(models)}: {model}\n{'=' * 90}")
            try:
                unloaded = ensure_only_generative_model(
                    model,
                    base_url=base_url,
                    generation_models=models,
                )
                if unloaded:
                    print(f"Unloaded previous generative model(s): {', '.join(unloaded)}")
            except Exception as exc:
                raise BenchmarkSetupError(
                    f"Could not switch to model {model}: {exc}"
                ) from exc

            for context in contexts:
                for chunk_setting in chunks:
                    if request_index >= target_requests:
                        stop = True
                        break
                    ps = _warmup(
                        model=model,
                        context_tokens=context,
                        chunk_setting=chunk_setting,
                        base_url=base_url,
                        run_id=run_id,
                        writer=warmup_writer,
                        file_handle=warmup_file,
                        warmups=warmups,
                    )
                    for question_index, question in enumerate(QUESTIONS, start=1):
                        if request_index >= target_requests:
                            stop = True
                            break
                        request_index += 1
                        print(
                            f"Running model {model_index}/{len(models)} | "
                            f"context: {context} | chunks: {chunk_setting} | "
                            f"question {question_index}/{len(QUESTIONS)} "
                            f"[request {request_index}/{target_requests}]"
                        )
                        row, retrieved_chunks, errors = _perform_request(
                            run_id=run_id,
                            request_index=request_index,
                            igpu=igpu,
                            model=model,
                            context_tokens=context,
                            chunk_setting=chunk_setting,
                            question=question,
                            retriever=retriever,
                            ps=ps,
                            base_url=base_url,
                        )
                        rows.append(row)
                        append_row(row)
                        used_ids: set[int] = set()
                        if row.get("success"):
                            used_source_strings = {
                                value.strip()
                                for value in str(row.get("used_sources", "")).split(";")
                                if value.strip()
                            }
                            used_ids = {
                                chunk.chunk_id
                                for chunk in retrieved_chunks
                                if _source_short_id(chunk) in used_source_strings
                            }
                        answer_text = str(row.get("_answer_text", ""))
                        append_answer(
                            _answer_block(
                                row,
                                retrieved_chunks,
                                used_ids,
                                answer_text,
                            )
                        )
                        status = "OK" if row.get("success") else "FAIL"
                        print(
                            f"  [{status}] total_app={row.get('total_application_time_seconds')}s "
                            f"gen={row.get('answer_generation_time_seconds')}s "
                            f"speed={row.get('generation_tokens_per_second')} tok/s"
                        )
                        if row.get("first_attempt_error"):
                            print(f"  first attempt error: {row.get('first_attempt_error')}")
                        if stop:
                            break
                    if stop:
                        break
                if stop:
                    break
            if stop:
                break

        if prepared and prepared.get("vector_store") is not None and last_used_model:
            try:
                unload_model(last_used_model, base_url)
                print(f"Unloaded last model {last_used_model}.")
            except Exception as exc:
                print(f"WARN: could not unload last model: {exc}")
    except Exception as exc:
        setup_error = f"{type(exc).__name__}: {exc}"
        print(f"\nBENCHMARK SETUP/RUN ERROR: {setup_error}", file=sys.stderr)
        traceback.print_exc()
    finally:
        answers_file.close()
        warmup_file.close()
        csv_file.close()

    status = "completed"
    if setup_error:
        status = "setup_failed"
    elif args.max_requests is not None:
        status = "debug_partial"
    success_count = sum(
        1 for row in rows if str(row.get("success", "")).lower() == "true"
    )
    failed_count = len(rows) - success_count
    if status == "completed" and (len(rows) != EXPECTED_REQUESTS or failed_count > 0):
        status = "completed_with_failures"

    chart_error: str | None = None
    try:
        chart_files = _generate_charts(
            run_dir=run_dir,
            rows=rows,
            models=models,
            contexts=contexts,
            chunks=chunks,
        )
    except Exception as exc:
        chart_error = f"{type(exc).__name__}: {exc}"
        print(f"WARN: chart generation failed: {chart_error}")
        chart_files = []
    run_config["chart_error"] = chart_error
    run_config["finished_at_utc"] = _now_utc()
    run_config["status"] = status
    run_config["success"] = bool(
        not setup_error
        and len(rows) == EXPECTED_REQUESTS
        and success_count == EXPECTED_REQUESTS
    )
    context_overrun_count = sum(
        1
        for row in rows
        if str(row.get("context_window_exceeded", "")).lower() == "true"
    )
    output_limit_overrun_count = sum(
        1
        for row in rows
        if str(row.get("output_limit_exceeded", "")).lower() == "true"
    )
    run_config["counts"] = {
        "completed": len(rows),
        "successful": success_count,
        "failed": failed_count,
        "retries": sum(
            1 for row in rows if _int_or_none(row.get("attempts")) == 2
        ),
        "context_window_overruns": context_overrun_count,
        "output_limit_overruns": output_limit_overrun_count,
    }
    run_config["strict_context_valid"] = context_overrun_count == 0
    run_config["strict_output_limit_valid"] = output_limit_overrun_count == 0
    run_config["api_success"] = bool(
        not setup_error
        and len(rows) == EXPECTED_REQUESTS
        and success_count == EXPECTED_REQUESTS
    )
    run_config["warmup_count"] = len(warmups)
    run_config["warmups"] = warmups
    run_config["failures"] = [
        {
            "request_index": row.get("request_index"),
            "model": row.get("model"),
            "context_window_tokens": row.get("context_window_tokens"),
            "retrieved_chunk_setting": row.get("retrieved_chunk_setting"),
            "question_id": row.get("question_id"),
            "error": row.get("error_message"),
        }
        for row in rows
        if str(row.get("success", "")).lower() != "true"
    ]
    run_config["chart_files"] = [str(path) for path in chart_files]
    _write_json_atomic(config_path, run_config)

    try:
        summary = _build_summary(
            run_config=run_config,
            rows=rows,
            warmups=warmups,
            setup_error=setup_error,
            chart_files=chart_files,
        )
    except Exception as exc:
        summary = (
            "# RAG benchmark summary\n\n"
            f"The benchmark finished, but summary generation failed: "
            f"`{type(exc).__name__}: {exc}`.\n\n"
            f"- Completed rows: {len(rows)}\n"
            f"- Successful: {success_count}\n"
            f"- Failed: {failed_count}\n"
            f"- CSV: `{csv_path}`\n"
            f"- Answers: `{answers_path}`\n"
        )
        run_config["summary_error"] = f"{type(exc).__name__}: {exc}"
        _write_json_atomic(config_path, run_config)
    summary_path.write_text(summary, encoding="utf-8")

    print("\n" + "=" * 90)
    print("BENCHMARK RESULT")
    print("=" * 90)
    if setup_error:
        print(f"SETUP/RUN FAILED: {setup_error}")
    print(f"Measured logical requests: {len(rows)}/{EXPECTED_REQUESTS}")
    print(f"Successful: {success_count}")
    print(f"Failed: {failed_count}")
    print(f"Status: {status}")
    print(f"Output directory: {run_dir}")
    print(f"CSV: {csv_path}")
    print(f"Answers: {answers_path}")
    print(f"Summary: {summary_path}")
    print(f"Run config: {config_path}")
    print(f"Warm-ups: {warmups_path}")
    print(f"Charts: {charts_dir}")

    if success_count == EXPECTED_REQUESTS and len(rows) == EXPECTED_REQUESTS and not setup_error:
        print(f"{success_count}/{EXPECTED_REQUESTS} API-level requests successful")
        if context_overrun_count or output_limit_overrun_count:
            print(
                "STRICT VALIDITY WARNING: "
                f"{context_overrun_count} context-window overrun(s), "
                f"{output_limit_overrun_count} output-limit overrun(s); "
                "see summary.md. Results are not claimed as strictly valid for "
                "those cells."
            )
        return 0
    print(f"{success_count}/{EXPECTED_REQUESTS} requests successful — benchmark is NOT valid")
    if failed_count:
        print("Failed requests:")
        for row in rows:
            if str(row.get("success", "")).lower() != "true":
                print(
                    f"  - {row.get('request_index')} | {row.get('model')} | "
                    f"context {row.get('context_window_tokens')} | "
                    f"chunks {row.get('retrieved_chunk_setting')} | "
                    f"{row.get('question_id')} | {row.get('error_message')}"
                )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
