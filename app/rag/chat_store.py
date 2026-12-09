"""Perzistentná SQLite história konverzácií a benchmarkov."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

from . import config


class ChatStoreError(RuntimeError):
    """SQLite databázu sa nepodarilo otvoriť alebo použiť."""


BENCHMARK_FIELDS = [
    "id",
    "conversation_id",
    "message_id",
    "model",
    "context_tokens",
    "retrieved_chunks",
    "retrieval_time_seconds",
    "llm_time_seconds",
    "load_duration_seconds",
    "prompt_eval_duration_seconds",
    "eval_duration_seconds",
    "total_duration_seconds",
    "total_app_time_seconds",
    "prompt_eval_count",
    "eval_count",
    "tokens_per_second",
    "created_at",
]

EXPORT_FIELDS = [*BENCHMARK_FIELDS, "question", "answer"]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ChatStore:
    def __init__(self, db_path: Path | str = config.SQLITE_PATH) -> None:
        self.db_path = Path(db_path)
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ChatStoreError(
                f"Priečinok pre SQLite databázu sa nedá vytvoriť "
                f"({self.db_path.parent}): {exc}"
            ) from exc
        self._init_schema()

    # -- pripojenie a schéma -------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        try:
            connection = sqlite3.connect(str(self.db_path), timeout=30.0)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            return connection
        except sqlite3.Error as exc:
            raise ChatStoreError(
                f"SQLite databázu sa nepodarilo otvoriť ({self.db_path}): {exc}. "
                "Skontrolujte práva a Docker volume chat_db."
            ) from exc

    def _init_schema(self) -> None:
        try:
            with self._connect() as connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS conversations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        title TEXT,
                        model TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id INTEGER NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        model TEXT,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (conversation_id) REFERENCES conversations(id)
                    );

                    CREATE TABLE IF NOT EXISTS retrieved_chunks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        message_id INTEGER NOT NULL,
                        source_type TEXT NOT NULL,
                        source_name TEXT NOT NULL,
                        page_number INTEGER,
                        entity_id TEXT,
                        chunk_text TEXT NOT NULL,
                        score REAL,
                        record_type TEXT,
                        iri TEXT,
                        FOREIGN KEY (message_id) REFERENCES messages(id)
                    );

                    CREATE TABLE IF NOT EXISTS benchmark_results (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id INTEGER NOT NULL,
                        message_id INTEGER NOT NULL,
                        model TEXT NOT NULL,
                        context_tokens INTEGER NOT NULL,
                        retrieved_chunks INTEGER NOT NULL,
                        retrieval_time_seconds REAL NOT NULL,
                        llm_time_seconds REAL,
                        load_duration_seconds REAL,
                        prompt_eval_duration_seconds REAL,
                        eval_duration_seconds REAL,
                        total_duration_seconds REAL NOT NULL,
                        total_app_time_seconds REAL NOT NULL,
                        prompt_eval_count INTEGER,
                        eval_count INTEGER,
                        tokens_per_second REAL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (conversation_id) REFERENCES conversations(id),
                        FOREIGN KEY (message_id) REFERENCES messages(id)
                    );

                    CREATE INDEX IF NOT EXISTS idx_messages_conversation
                    ON messages(conversation_id, id);
                    CREATE INDEX IF NOT EXISTS idx_chunks_message
                    ON retrieved_chunks(message_id);
                    CREATE INDEX IF NOT EXISTS idx_benchmark_message
                    ON benchmark_results(message_id);
                    CREATE INDEX IF NOT EXISTS idx_benchmark_model
                    ON benchmark_results(model, context_tokens, retrieved_chunks);
                    """
                )
                # Migrácia staršej verzie tabuľky retrieved_chunks.
                columns = {
                    row["name"]
                    for row in connection.execute(
                        "PRAGMA table_info(retrieved_chunks)"
                    ).fetchall()
                }
                if "record_type" not in columns:
                    connection.execute(
                        "ALTER TABLE retrieved_chunks ADD COLUMN record_type TEXT"
                    )
                if "iri" not in columns:
                    connection.execute(
                        "ALTER TABLE retrieved_chunks ADD COLUMN iri TEXT"
                    )
                benchmark_columns = {
                    row["name"]
                    for row in connection.execute(
                        "PRAGMA table_info(benchmark_results)"
                    ).fetchall()
                }
                if "llm_time_seconds" not in benchmark_columns:
                    connection.execute(
                        "ALTER TABLE benchmark_results ADD COLUMN llm_time_seconds REAL"
                    )
        except sqlite3.Error as exc:
            raise ChatStoreError(
                f"SQLite schému sa nepodarilo vytvoriť ({self.db_path}): {exc}. "
                "Skontrolujte práva a Docker volume chat_db."
            ) from exc

    # -- konverzácie -----------------------------------------------------

    def create_conversation(self, model: str, title: str | None = None) -> int:
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    "INSERT INTO conversations(created_at, title, model) VALUES (?, ?, ?)",
                    (utc_now(), title, model),
                )
                connection.commit()
                return int(cursor.lastrowid)
        except sqlite3.Error as exc:
            raise ChatStoreError(f"Konverzáciu sa nepodarilo vytvoriť: {exc}") from exc

    def get_conversation(self, conversation_id: int) -> dict | None:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
                ).fetchone()
                return dict(row) if row else None
        except sqlite3.Error as exc:
            raise ChatStoreError(f"Konverzáciu sa nepodarilo načítať: {exc}") from exc

    def list_conversations(self) -> list[dict]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT c.*,
                           (SELECT COUNT(*) FROM messages m
                            WHERE m.conversation_id = c.id) AS message_count,
                           (SELECT m.content FROM messages m
                            WHERE m.conversation_id = c.id AND m.role = 'user'
                            ORDER BY m.id DESC LIMIT 1) AS last_question
                    FROM conversations c
                    ORDER BY c.id DESC
                    """
                ).fetchall()
                return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            raise ChatStoreError(f"Zoznam konverzácií sa nepodarilo načítať: {exc}") from exc

    def set_conversation_model(self, conversation_id: int, model: str) -> None:
        try:
            with self._connect() as connection:
                connection.execute(
                    "UPDATE conversations SET model = ? WHERE id = ?",
                    (model, conversation_id),
                )
                connection.commit()
        except sqlite3.Error as exc:
            raise ChatStoreError(f"Model konverzácie sa nepodarilo uložiť: {exc}") from exc

    def update_conversation_title(self, conversation_id: int, title: str) -> None:
        try:
            with self._connect() as connection:
                connection.execute(
                    "UPDATE conversations SET title = ? WHERE id = ?",
                    (title, conversation_id),
                )
                connection.commit()
        except sqlite3.Error as exc:
            raise ChatStoreError(f"Názov konverzácie sa nepodarilo uložiť: {exc}") from exc

    def set_title_from_question_if_default(self, conversation_id: int, question: str) -> None:
        conversation = self.get_conversation(conversation_id)
        if not conversation:
            return
        title = (conversation.get("title") or "").strip()
        if not title or title.casefold() in {"nová konverzácia", "nova konverzacia"}:
            cleaned = " ".join(question.split())
            self.update_conversation_title(conversation_id, cleaned[:70] or "Nová konverzácia")

    # -- správy a história ----------------------------------------------

    def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        model: str | None = None,
    ) -> int:
        if role not in {"user", "assistant", "system"}:
            raise ChatStoreError(f"Nepodporovaná rola správy: {role}")
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    INSERT INTO messages(conversation_id, role, content, model, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (conversation_id, role, content, model, utc_now()),
                )
                connection.commit()
                return int(cursor.lastrowid)
        except sqlite3.Error as exc:
            raise ChatStoreError(f"Správu sa nepodarilo uložiť: {exc}") from exc

    def get_messages(self, conversation_id: int) -> list[dict]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT id, conversation_id, role, content, model, created_at
                    FROM messages
                    WHERE conversation_id = ?
                    ORDER BY id ASC
                    """,
                    (conversation_id,),
                ).fetchall()
                return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            raise ChatStoreError(f"Správy konverzácie sa nepodarilo načítať: {exc}") from exc

    def get_history(
        self,
        conversation_id: int,
        limit: int = config.HISTORY_MESSAGES,
        exclude_message_id: int | None = None,
    ) -> list[dict]:
        limit = max(0, int(limit))
        if limit == 0:
            return []
        try:
            with self._connect() as connection:
                if exclude_message_id is not None:
                    rows = connection.execute(
                        """
                        SELECT id, conversation_id, role, content, model, created_at
                        FROM messages
                        WHERE conversation_id = ? AND id != ?
                        ORDER BY id DESC LIMIT ?
                        """,
                        (conversation_id, exclude_message_id, limit),
                    ).fetchall()
                else:
                    rows = connection.execute(
                        """
                        SELECT id, conversation_id, role, content, model, created_at
                        FROM messages
                        WHERE conversation_id = ?
                        ORDER BY id DESC LIMIT ?
                        """,
                        (conversation_id, limit),
                    ).fetchall()
                return [dict(row) for row in reversed(rows)]
        except sqlite3.Error as exc:
            raise ChatStoreError(f"Históriu konverzácie sa nepodarilo načítať: {exc}") from exc

    # -- použité úryvky ---------------------------------------------------

    def save_retrieved_chunks(self, message_id: int, chunks: Iterable[object]) -> None:
        rows = []
        for chunk in chunks:
            rows.append(
                (
                    message_id,
                    getattr(chunk, "source_type", "unknown"),
                    getattr(chunk, "source_name", "unknown"),
                    getattr(chunk, "page_number", None),
                    getattr(chunk, "entity_id", None),
                    getattr(chunk, "text", getattr(chunk, "chunk_text", "")),
                    getattr(chunk, "score", None),
                    getattr(chunk, "record_type", None),
                    getattr(chunk, "iri", None),
                )
            )
        if not rows:
            return
        try:
            with self._connect() as connection:
                connection.executemany(
                    """
                    INSERT INTO retrieved_chunks
                    (message_id, source_type, source_name, page_number, entity_id,
                     chunk_text, score, record_type, iri)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                connection.commit()
        except sqlite3.Error as exc:
            raise ChatStoreError(f"Použité úryvky sa nepodarilo uložiť: {exc}") from exc

    def get_retrieved_chunks(self, message_id: int) -> list[dict]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT id, message_id, source_type, source_name, page_number,
                           entity_id, chunk_text, score, record_type, iri
                    FROM retrieved_chunks
                    WHERE message_id = ?
                    ORDER BY id ASC
                    """,
                    (message_id,),
                ).fetchall()
                return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            raise ChatStoreError(f"Použité úryvky sa nepodarilo načítať: {exc}") from exc

    # -- benchmark --------------------------------------------------------

    def save_benchmark(
        self,
        *,
        conversation_id: int,
        message_id: int,
        model: str,
        context_tokens: int,
        retrieved_chunks: int,
        retrieval_time_seconds: float,
        llm_time_seconds: float,
        load_duration_seconds: float | None,
        prompt_eval_duration_seconds: float | None,
        eval_duration_seconds: float | None,
        total_duration_seconds: float,
        total_app_time_seconds: float,
        prompt_eval_count: int | None,
        eval_count: int | None,
        tokens_per_second: float | None,
    ) -> int:
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    INSERT INTO benchmark_results
                    (conversation_id, message_id, model, context_tokens, retrieved_chunks,
                     retrieval_time_seconds, llm_time_seconds, load_duration_seconds,
                     prompt_eval_duration_seconds, eval_duration_seconds,
                     total_duration_seconds, total_app_time_seconds,
                     prompt_eval_count, eval_count, tokens_per_second, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conversation_id,
                        message_id,
                        model,
                        int(context_tokens),
                        int(retrieved_chunks),
                        float(retrieval_time_seconds),
                        float(llm_time_seconds),
                        None if load_duration_seconds is None else float(load_duration_seconds),
                        None
                        if prompt_eval_duration_seconds is None
                        else float(prompt_eval_duration_seconds),
                        None if eval_duration_seconds is None else float(eval_duration_seconds),
                        float(total_duration_seconds),
                        float(total_app_time_seconds),
                        prompt_eval_count,
                        eval_count,
                        None if tokens_per_second is None else float(tokens_per_second),
                        utc_now(),
                    ),
                )
                connection.commit()
                return int(cursor.lastrowid)
        except sqlite3.Error as exc:
            raise ChatStoreError(f"Benchmark sa nepodarilo uložiť: {exc}") from exc

    def get_benchmark(self, message_id: int) -> dict | None:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT * FROM benchmark_results WHERE message_id = ? ORDER BY id DESC LIMIT 1",
                    (message_id,),
                ).fetchone()
                return dict(row) if row else None
        except sqlite3.Error as exc:
            raise ChatStoreError(f"Benchmark sa nepodarilo načítať: {exc}") from exc

    def get_benchmark_rows(
        self,
        *,
        model: str | None = None,
        context_tokens: int | None = None,
        retrieved_chunks: int | None = None,
        conversation_id: int | None = None,
    ) -> list[dict]:
        where = ["1 = 1"]
        params: list[object] = []
        if model:
            where.append("b.model = ?")
            params.append(model)
        if context_tokens is not None:
            where.append("b.context_tokens = ?")
            params.append(int(context_tokens))
        if retrieved_chunks is not None:
            where.append("b.retrieved_chunks = ?")
            params.append(int(retrieved_chunks))
        if conversation_id is not None:
            where.append("b.conversation_id = ?")
            params.append(int(conversation_id))
        sql = f"""
            SELECT b.*, m.content AS answer, c.title AS conversation_title,
                   (SELECT um.content FROM messages um
                    WHERE um.conversation_id = b.conversation_id
                      AND um.role = 'user' AND um.id < b.message_id
                    ORDER BY um.id DESC LIMIT 1) AS question
            FROM benchmark_results b
            JOIN messages m ON m.id = b.message_id
            LEFT JOIN conversations c ON c.id = b.conversation_id
            WHERE {' AND '.join(where)}
            ORDER BY b.id ASC
        """
        try:
            with self._connect() as connection:
                rows = connection.execute(sql, params).fetchall()
                return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            raise ChatStoreError(f"Benchmarky sa nepodarilo načítať: {exc}") from exc

    def get_comparison_summary(self, rows: list[dict]) -> list[dict]:
        groups: dict[tuple, list[dict]] = {}
        for row in rows:
            key = (
                row.get("model", ""),
                int(row.get("context_tokens") or 0),
                int(row.get("retrieved_chunks") or 0),
            )
            groups.setdefault(key, []).append(row)

        result: list[dict] = []
        for (model, context_tokens, chunks), items in sorted(groups.items()):
            def values(field: str) -> list[float]:
                return [
                    float(item[field])
                    for item in items
                    if item.get(field) is not None
                ]

            total = values("total_duration_seconds")
            evaluation = values("eval_duration_seconds")
            speed = values("tokens_per_second")
            prompt_tokens = values("prompt_eval_count")
            eval_tokens = values("eval_count")
            questions = {
                " ".join(str(item.get("question") or "").split()).casefold()
                for item in items
                if item.get("question")
            }

            def average(data: list[float]) -> float | None:
                return round(statistics.fmean(data), 3) if data else None

            def median(data: list[float]) -> float | None:
                return round(statistics.median(data), 3) if data else None

            result.append(
                {
                    "model": model,
                    "model_display": config.model_display_name(model),
                    "context_tokens": context_tokens,
                    "retrieved_chunks": chunks,
                    "measurement_count": len(items),
                    "question_count": len(questions),
                    "avg_total_duration_seconds": average(total),
                    "median_total_duration_seconds": median(total),
                    "avg_eval_duration_seconds": average(evaluation),
                    "median_eval_duration_seconds": median(evaluation),
                    "avg_tokens_per_second": average(speed),
                    "median_tokens_per_second": median(speed),
                    "avg_prompt_eval_count": average(prompt_tokens),
                    "avg_eval_count": average(eval_tokens),
                }
            )
        return result

    # -- export -----------------------------------------------------------

    @staticmethod
    def export_rows(rows: Iterable[Mapping]) -> list[dict]:
        exported: list[dict] = []
        for row in rows:
            data = {field: row.get(field) for field in EXPORT_FIELDS}
            data["question"] = row.get("question")
            data["answer"] = row.get("answer")
            exported.append(data)
        return exported

    @classmethod
    def benchmark_csv(cls, rows: Iterable[Mapping]) -> str:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=EXPORT_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in cls.export_rows(rows):
            writer.writerow(row)
        return buffer.getvalue()

    @classmethod
    def benchmark_json(cls, rows: Iterable[Mapping]) -> str:
        return json.dumps(
            cls.export_rows(rows),
            ensure_ascii=False,
            indent=2,
            default=str,
        )
