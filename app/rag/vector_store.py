"""Lokálny vektorový index v SQLite + numpy.

ChromaDB nie je potrebná; pre malý korpus (stovky úryvkov) stačí SQLite
s uloženými normalizovanými float32 vektormi a kosínusovou podobnosťou.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from . import config
from .chunking import SourceChunk


class VectorStoreError(RuntimeError):
    """Index sa nedá otvoriť, zapísať alebo vyhľadať."""


@dataclass
class RetrievedChunk:
    chunk_id: int
    source_type: str
    source_name: str
    page_number: int | None
    entity_id: str | None
    record_type: str | None
    iri: str | None
    text: str
    score: float | None

    @property
    def source_label(self) -> str:
        if self.source_type == "ontology":
            entity = self.entity_id or "?"
            record_type = f" ({self.record_type})" if self.record_type else ""
            return f"{self.source_name} — {entity}{record_type}"
        page = f" — strana {self.page_number}" if self.page_number is not None else ""
        return f"PDFs/{self.source_name}{page}"


@dataclass
class VectorRecord:
    chunk: SourceChunk
    embedding: np.ndarray


class VectorStore:
    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory)
        self.db_path = self.directory / config.VECTOR_INDEX_FILENAME
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise VectorStoreError(
                f"Priečinok vektorového indexu sa nedá vytvoriť ({self.directory}): {exc}"
            ) from exc
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        try:
            connection = sqlite3.connect(str(self.db_path), timeout=30.0)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            return connection
        except sqlite3.Error as exc:
            raise VectorStoreError(
                f"Vektorový index sa nedá otvoriť ({self.db_path}): {exc}"
            ) from exc

    def _init_schema(self) -> None:
        try:
            with self._connect() as connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS vector_chunks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        chunk_key TEXT NOT NULL UNIQUE,
                        source_type TEXT NOT NULL,
                        source_name TEXT NOT NULL,
                        page_number INTEGER,
                        entity_id TEXT,
                        record_type TEXT,
                        iri TEXT,
                        chunk_text TEXT NOT NULL,
                        embedding BLOB NOT NULL,
                        embedding_dim INTEGER NOT NULL,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS index_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT
                    );

                    CREATE INDEX IF NOT EXISTS idx_vector_chunks_entity
                    ON vector_chunks(entity_id);
                    CREATE INDEX IF NOT EXISTS idx_vector_chunks_source
                    ON vector_chunks(source_type, source_name);
                    """
                )
        except sqlite3.Error as exc:
            raise VectorStoreError(
                f"Vektorový index sa nedá inicializovať ({self.db_path}): {exc}"
            ) from exc

    # -- stav indexu -----------------------------------------------------

    def count(self) -> int:
        try:
            with self._connect() as connection:
                row = connection.execute("SELECT COUNT(*) AS n FROM vector_chunks").fetchone()
                return int(row["n"]) if row else 0
        except sqlite3.Error as exc:
            raise VectorStoreError(f"Počet úryvkov v indexe sa nedá zistiť: {exc}") from exc

    def get_meta(self) -> dict[str, str]:
        try:
            with self._connect() as connection:
                rows = connection.execute("SELECT key, value FROM index_meta").fetchall()
                return {row["key"]: row["value"] for row in rows}
        except sqlite3.Error as exc:
            raise VectorStoreError(f"Metadáta indexu sa nedajú načítať: {exc}") from exc

    def get_status(self, fingerprint: str | None = None) -> dict:
        count = self.count()
        meta = self.get_meta()
        current = bool(
            count > 0
            and fingerprint
            and meta.get("fingerprint") == fingerprint
            and meta.get("schema_version") == config.INDEX_SCHEMA_VERSION
            and meta.get("embedding_model") == config.EMBEDDING_MODEL
        )
        return {
            "count": count,
            "meta": meta,
            "is_current": current,
            "exists": count > 0,
            "built_at": meta.get("built_at"),
            "embedding_model": meta.get("embedding_model"),
            "fingerprint": meta.get("fingerprint"),
            "pdf_chunks": meta.get("pdf_chunks"),
            "ontology_chunks": meta.get("ontology_chunks"),
            "pdf_count": meta.get("pdf_count"),
        }

    def replace_all(
        self,
        records: Iterable[VectorRecord],
        meta: dict[str, str],
    ) -> int:
        """Atomicky nahradí celý index. Starý index zostane pri chybe zachovaný."""
        records = list(records)
        if not records:
            raise VectorStoreError("Indexovanie nevyprodukovalo žiadne úryvky.")
        dimension = int(records[0].embedding.shape[0])
        if dimension <= 0:
            raise VectorStoreError("Embeddingy majú neplatnú dimenziu.")
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        rows = []
        for record in records:
            embedding = np.asarray(record.embedding, dtype=np.float32)
            if embedding.ndim != 1 or embedding.shape[0] != dimension:
                raise VectorStoreError("Embeddingy v dávke majú nekonzistentnú dimenziu.")
            chunk = record.chunk
            rows.append(
                (
                    chunk.chunk_key,
                    chunk.source_type,
                    chunk.source_name,
                    chunk.page_number,
                    chunk.entity_id,
                    chunk.record_type,
                    chunk.iri,
                    chunk.text,
                    embedding.tobytes(),
                    dimension,
                    now,
                )
            )

        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("DELETE FROM vector_chunks")
                connection.execute("DELETE FROM index_meta")
                connection.executemany(
                    """
                    INSERT INTO vector_chunks
                    (chunk_key, source_type, source_name, page_number, entity_id,
                     record_type, iri, chunk_text, embedding, embedding_dim, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                connection.executemany(
                    "INSERT INTO index_meta(key, value) VALUES (?, ?)",
                    list(meta.items()),
                )
                connection.commit()
        except sqlite3.Error as exc:
            raise VectorStoreError(f"Uloženie vektorového indexu zlyhalo: {exc}") from exc
        return len(rows)

    # -- vyhľadávanie ----------------------------------------------------

    def _row_to_retrieved(self, row: sqlite3.Row, score: float | None) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=int(row["id"]),
            source_type=row["source_type"],
            source_name=row["source_name"],
            page_number=row["page_number"],
            entity_id=row["entity_id"],
            record_type=row["record_type"],
            iri=row["iri"],
            text=row["chunk_text"],
            score=score,
        )

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[RetrievedChunk]:
        if top_k <= 0:
            return []
        query = np.asarray(query_embedding, dtype=np.float32)
        if query.ndim != 1 or query.size == 0:
            raise VectorStoreError("Dotazový embedding má neplatný tvar.")
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT id, source_type, source_name, page_number, entity_id,
                           record_type, iri, chunk_text, embedding, embedding_dim
                    FROM vector_chunks
                    ORDER BY id
                    """
                ).fetchall()
        except sqlite3.Error as exc:
            raise VectorStoreError(f"Vyhľadávanie v indexe zlyhalo: {exc}") from exc

        if not rows:
            return []

        matrix = np.vstack(
            [np.frombuffer(row["embedding"], dtype=np.float32) for row in rows]
        )
        if matrix.shape[1] != query.shape[0]:
            raise VectorStoreError(
                "Dimenzia dotazu nezodpovedá indexu. Index treba vytvoriť znova."
            )
        scores = matrix @ query
        order = np.argsort(-scores)[:top_k]
        return [
            self._row_to_retrieved(rows[int(index)], float(scores[int(index)]))
            for index in order
        ]

    def get_by_entity(self, entity_id: str, limit: int = 4) -> list[RetrievedChunk]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT id, source_type, source_name, page_number, entity_id,
                           record_type, iri, chunk_text
                    FROM vector_chunks
                    WHERE entity_id = ?
                    ORDER BY id
                    LIMIT ?
                    """,
                    (entity_id, max(1, limit)),
                ).fetchall()
        except sqlite3.Error as exc:
            raise VectorStoreError(f"Načítanie entity z indexu zlyhalo: {exc}") from exc
        return [self._row_to_retrieved(row, None) for row in rows]

    def get_by_id(self, chunk_id: int) -> RetrievedChunk | None:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    """
                    SELECT id, source_type, source_name, page_number, entity_id,
                           record_type, iri, chunk_text
                    FROM vector_chunks WHERE id = ?
                    """,
                    (int(chunk_id),),
                ).fetchone()
        except sqlite3.Error as exc:
            raise VectorStoreError(f"Načítanie úryvku z indexu zlyhalo: {exc}") from exc
        return self._row_to_retrieved(row, None) if row else None
