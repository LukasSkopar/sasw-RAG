"""Centrálna konfigurácia lokálnej RAG aplikácie.

Predvolené cesty zodpovedajú Docker Compose nasadeniu. Pri spustení mimo
Dockeru ich možno prepísať premennými prostredia (PDF_DIR, OWL_PATH,
VECTOR_STORE_DIR, SQLITE_PATH, OLLAMA_BASE_URL).
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_model_list(name: str, default: list[str]) -> list[str]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    models = [part.strip() for part in raw.split(",") if part.strip()]
    return models or default


# ---------------------------------------------------------------------------
# Vstupné zdroje
# ---------------------------------------------------------------------------

PDF_DIR = Path(_env_str("PDF_DIR", "/app/PDFs"))
OWL_PATH = Path(_env_str("OWL_PATH", "/app/company_server.owl"))
ONTOLOGY_SOURCE_NAME = "company_server.owl"

# ---------------------------------------------------------------------------
# Ollama a modely
# ---------------------------------------------------------------------------

OLLAMA_BASE_URL = _env_str("OLLAMA_BASE_URL", "http://ollama:11434").rstrip("/")
EMBEDDING_MODEL = _env_str("EMBEDDING_MODEL", "bge-m3")

GENERATION_MODELS: list[str] = _env_model_list(
    "GENERATION_MODELS",
    [
        "qwen3:4b",
        "gemma3:4b",
        "llama3.1:8b-instruct-q4_K_M",
    ],
)

MODEL_DISPLAY_NAMES = {
    "qwen3:4b": "Qwen3 4B",
    "gemma3:4b": "Gemma3 4B",
    "llama3.1:8b-instruct-q4_K_M": "Llama 3.1 8B Instruct",
}

DEFAULT_GENERATION_MODEL = _env_str("DEFAULT_GENERATION_MODEL", "qwen3:4b")
if DEFAULT_GENERATION_MODEL not in GENERATION_MODELS:
    DEFAULT_GENERATION_MODEL = GENERATION_MODELS[0]

# Predvolené a povolené hodnoty podľa zadania.
CONTEXT_TOKEN_OPTIONS: tuple[int, ...] = (2048, 4096, 8192)
DEFAULT_CONTEXT_TOKENS = 4096

TOP_K_OPTIONS: tuple[int, ...] = (4, 6, 8)
DEFAULT_TOP_K = 6

HISTORY_MESSAGES = 8

# Generovanie – rovnaké nastavenia pre všetky modely.
#
# Qwen3 model dostupný pod tagom qwen3:4b je "thinking" variant. Potrebuje
# viac výstupných tokenov na dokončenie úvahy a finálnu odpoveď. Rezerva sa
# preto odvodzuje od zvoleného kontextu; pri rovnakom kontexte ju dostanú
# všetky tri modely rovnako.
TEMPERATURE = 0.1
TOP_P = 0.9
REPEAT_PENALTY = 1.05
SEED = 42
MODEL_KEEP_ALIVE = _env_str("MODEL_KEEP_ALIVE", "5m")

OLLAMA_CONNECT_TIMEOUT = 10.0
OLLAMA_READ_TIMEOUT = _env_int("OLLAMA_READ_TIMEOUT", 900)
EMBEDDING_READ_TIMEOUT = _env_int("EMBEDDING_READ_TIMEOUT", 300)
EMBEDDING_BATCH_SIZE = _env_int("EMBEDDING_BATCH_SIZE", 8)

# ---------------------------------------------------------------------------
# Index a chunkovanie
# ---------------------------------------------------------------------------

CHUNK_SIZE = _env_int("CHUNK_SIZE", 800)
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 150)
ONTOLOGY_CHUNK_SIZE = 1200
ONTOLOGY_CHUNK_OVERLAP = 150

VECTOR_STORE_DIR = Path(_env_str("VECTOR_STORE_DIR", "/app/vector_store"))
VECTOR_INDEX_FILENAME = "rag_index.sqlite3"

SQLITE_PATH = Path(_env_str("SQLITE_PATH", "/app/data/rag_chat.db"))

INDEX_SCHEMA_VERSION = "1"
MIN_RELEVANCE_SCORE = 0.10

PROMPT_SAFETY_TOKENS = 128

APP_TITLE = "Lokálny RAG — Company Server Ontology"
APP_ICON = "🖥️"


def max_output_tokens(context_tokens: int) -> int:
    """Rezerva na výstup generatívneho modelu podľa kontextového okna.

    Pri 4096 tokenoch musí zostať dosť miesta na "thinking" Qwen3 a finálnu
    odpoveď; pri 2048 je priestor nevyhnutne menší.
    """
    if context_tokens <= 2048:
        return 1024
    if context_tokens <= 4096:
        return 1400
    return 3072


def model_display_name(model: str) -> str:
    """Vráti čitateľný názov modelu pre UI."""
    return MODEL_DISPLAY_NAMES.get(model, model)


def pull_command(model: str) -> str:
    """Príkaz na stiahnutie modelu do Ollama kontajnera."""
    return f"docker compose exec ollama ollama pull {model}"
