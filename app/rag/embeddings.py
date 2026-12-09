"""Embeddingy cez Ollama model bge-m3."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import requests

from . import config
from .llm import (
    ModelNotAvailableError,
    OllamaUnavailableError,
    _read_error,
    _url,
)


class EmbeddingError(RuntimeError):
    """Chyba pri vytváraní embeddingov."""


class OllamaEmbedder:
    """Embeddingový klient s podporou novšieho aj staršieho Ollama API."""

    def __init__(
        self,
        model: str = config.EMBEDDING_MODEL,
        base_url: str | None = None,
        batch_size: int = config.EMBEDDING_BATCH_SIZE,
        timeout: float = float(config.EMBEDDING_READ_TIMEOUT),
    ) -> None:
        self.model = model
        self.base_url = (base_url or config.OLLAMA_BASE_URL).rstrip("/")
        self.batch_size = max(1, batch_size)
        self.timeout = timeout

    # -- HTTP ----------------------------------------------------------

    def _post(self, path: str, payload: dict) -> dict:
        url = _url(path, self.base_url)
        try:
            response = requests.post(
                url,
                json=payload,
                timeout=(config.OLLAMA_CONNECT_TIMEOUT, self.timeout),
            )
        except requests.ConnectionError as exc:
            raise OllamaUnavailableError(
                f"Ollama API nie je dostupné na adrese {self.base_url}. "
                "Spustite: docker compose up -d ollama"
            ) from exc
        except requests.Timeout as exc:
            raise EmbeddingError(
                f"Embeddingový model {self.model} neodpovedal v časovom limite."
            ) from exc
        except requests.RequestException as exc:
            raise EmbeddingError(f"Chyba komunikácie s Ollama: {exc}") from exc

        if response.status_code >= 400:
            message = _read_error(response)
            if "not found" in message.lower() and "model" in message.lower():
                raise ModelNotAvailableError(
                    f"Embeddingový model {self.model} nie je stiahnutý. "
                    f"Stiahnite ho príkazom:\n{config.pull_command(self.model)}"
                )
            if response.status_code == 404:
                raise EmbeddingError(
                    f"Ollama nepodporuje embedding endpoint {path}. "
                    "Aktualizujte Ollama na novšiu verziu."
                )
            raise EmbeddingError(f"Ollama vrátila HTTP {response.status_code}: {message}")

        try:
            return response.json()
        except ValueError as exc:
            raise EmbeddingError("Ollama vrátila neplatnú JSON odpoveď pre embedding.") from exc

    @staticmethod
    def _normalize(vector: Sequence[float]) -> np.ndarray:
        array = np.asarray(vector, dtype=np.float32)
        if array.ndim != 1 or array.size == 0:
            raise EmbeddingError("Embedding má neplatný tvar.")
        if not np.all(np.isfinite(array)):
            raise EmbeddingError("Embedding obsahuje nečíselné hodnoty.")
        norm = float(np.linalg.norm(array))
        if norm <= 0 or not math.isfinite(norm):
            raise EmbeddingError("Embedding má nulovú normu.")
        return array / norm

    def _embed_batch_new_api(self, texts: list[str]) -> list[np.ndarray]:
        data = self._post(
            "/api/embed",
            {"model": self.model, "input": texts, "truncate": True},
        )
        raw = data.get("embeddings")
        if not isinstance(raw, list) or len(raw) != len(texts):
            raise EmbeddingError(
                "Ollama /api/embed nevrátila očakávaný počet embeddingov."
            )
        return [self._normalize(item) for item in raw]

    def _embed_one_legacy(self, text: str) -> np.ndarray:
        data = self._post(
            "/api/embeddings",
            {"model": self.model, "prompt": text},
        )
        raw = data.get("embedding")
        if not isinstance(raw, list):
            raise EmbeddingError("Ollama /api/embeddings nevrátila embedding.")
        return self._normalize(raw)

    def _embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        try:
            return self._embed_batch_new_api(texts)
        except EmbeddingError as exc:
            # Staršie Ollama verzie majú iba /api/embeddings. Skúsime fallback,
            # ale chybu modelu (napr. 404 model not found) neprehĺžime.
            message = str(exc).lower()
            if any(marker in message for marker in ("http 400", "http 404", "endpoint")):
                return [self._embed_one_legacy(text) for text in texts]
            raise

    # -- verejné API ----------------------------------------------------

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Vytvorí normalizované embeddingy; vracia maticu (n, dim)."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        cleaned = [text if text.strip() else " " for text in texts]
        vectors: list[np.ndarray] = []
        for start in range(0, len(cleaned), self.batch_size):
            batch = cleaned[start : start + self.batch_size]
            vectors.extend(self._embed_batch(batch))
        if not vectors:
            raise EmbeddingError("Nepodarilo sa vytvoriť žiadny embedding.")
        dimension = vectors[0].shape[0]
        if any(vector.shape[0] != dimension for vector in vectors):
            raise EmbeddingError("Embeddingy majú nekonzistentnú dimenziu.")
        return np.vstack(vectors).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """Vytvorí jeden normalizovaný embedding otázky."""
        if not text.strip():
            raise EmbeddingError("Otázka pre embedding je prázdna.")
        return self.embed_texts([text])[0]
