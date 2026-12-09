"""Tenký klient pre Ollama HTTP API (chat, embeddings modely, unload)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

import requests

from . import config


class OllamaError(RuntimeError):
    """Všeobecná chyba komunikácie s Ollama."""


class OllamaUnavailableError(OllamaError):
    """Ollama API nie je dostupné."""


class ModelNotAvailableError(OllamaError):
    """Požadovaný model nie je stiahnutý v Ollama."""


@dataclass
class LLMResponse:
    content: str
    total_duration_seconds: float | None
    load_duration_seconds: float | None
    prompt_eval_duration_seconds: float | None
    eval_duration_seconds: float | None
    prompt_eval_count: int | None
    eval_count: int | None
    tokens_per_second: float | None
    model: str
    raw: dict[str, Any]


def _url(path: str, base_url: str | None = None) -> str:
    base = (base_url or config.OLLAMA_BASE_URL).rstrip("/")
    return base + path


def _read_error(response: requests.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            error = payload.get("error") or payload.get("message")
            if error:
                return str(error)
    except Exception:
        pass
    return response.text.strip()[:500] or f"HTTP {response.status_code}"


def _request(
    method: str,
    path: str,
    *,
    base_url: str | None = None,
    timeout: tuple[float, float] | float | None = None,
    **kwargs: Any,
) -> requests.Response:
    url = _url(path, base_url)
    try:
        response = requests.request(method, url, timeout=timeout, **kwargs)
    except requests.ConnectionError as exc:
        raise OllamaUnavailableError(
            f"Ollama API nie je dostupné na adrese {base_url or config.OLLAMA_BASE_URL}. "
            "Skontrolujte, či beží kontajner: docker compose up -d ollama"
        ) from exc
    except requests.Timeout as exc:
        raise OllamaError(
            f"Ollama API na adrese {url} neodpovedalo v časovom limite."
        ) from exc
    except requests.RequestException as exc:
        raise OllamaError(f"Chyba komunikácie s Ollama ({url}): {exc}") from exc

    if response.status_code >= 400:
        message = _read_error(response)
        if "not found" in message.lower() and "model" in message.lower():
            model_match = re.search(r"model\s+['\"]?([^'\"]+)['\"]?", message, re.IGNORECASE)
            model = model_match.group(1) if model_match else "?"
            raise ModelNotAvailableError(
                f"Model {model} nie je stiahnutý v Ollama. Stiahnite ho príkazom:\n"
                f"{config.pull_command(model)}"
            )
        raise OllamaError(f"Ollama vrátila HTTP {response.status_code}: {message}")
    return response


def _canonical(model: str) -> str:
    return model if ":" in model else model + ":latest"


def model_matches(left: str, right: str) -> bool:
    return _canonical(left).casefold() == _canonical(right).casefold()


def _model_names_from_tags(payload: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for item in payload.get("models", []) or []:
        name = item.get("name") or item.get("model")
        if name:
            names.append(str(name))
    return names


def list_available_models(base_url: str | None = None, timeout: float = 10.0) -> list[str]:
    """Vráti zoznam stiahnutých modelov. Pri nedostupnej Ollame vyhodí chybu."""
    response = _request(
        "GET",
        "/api/tags",
        base_url=base_url,
        timeout=(min(timeout, 5.0), timeout),
    )
    data = response.json()
    return _model_names_from_tags(data)


def is_model_available(model: str, base_url: str | None = None) -> bool:
    return any(model_matches(name, model) for name in list_available_models(base_url))


def pull_command(model: str) -> str:
    return config.pull_command(model)


def list_loaded_models(base_url: str | None = None) -> list[str]:
    response = _request(
        "GET",
        "/api/ps",
        base_url=base_url,
        timeout=(5.0, 15.0),
    )
    data = response.json()
    names: list[str] = []
    for item in data.get("models", []) or []:
        name = item.get("name") or item.get("model")
        if name:
            names.append(str(name))
    return names


def _wait_until_unloaded(
    model: str,
    base_url: str | None = None,
    timeout_seconds: float = 30.0,
) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            loaded = list_loaded_models(base_url)
        except OllamaError:
            return False
        if not any(model_matches(name, model) for name in loaded):
            return True
        time.sleep(0.5)
    return False


def unload_model(model: str, base_url: str | None = None) -> None:
    """Uvoľní model z pamäte Ollamy. Ak nie je načítaný, nič sa nedeje."""
    # Ollama pri keep_alive=0 uvoľní model po dokončení požiadavky.
    _request(
        "POST",
        "/api/generate",
        base_url=base_url,
        timeout=(5.0, 60.0),
        json={"model": model, "keep_alive": 0, "stream": False},
    )


def _preload_payload(model: str, context_tokens: int) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "Toto je zahrievacia požiadavka. Odpovedz jedným slovom: pripravený.",
            }
        ],
        "stream": False,
        "keep_alive": config.MODEL_KEEP_ALIVE,
        "options": {
            "num_ctx": int(context_tokens),
            "num_predict": 2,
            "temperature": 0.0,
        },
    }


def preload_model(
    model: str,
    context_tokens: int,
    base_url: str | None = None,
    timeout_seconds: float = 900.0,
) -> dict[str, Any]:
    """Načíta model do pamäte Ollamy s požadovaným kontextom.

    Vykoná minimálnu zahrievaciu požiadavku. Nejde o benchmarkové meranie.
    """
    response = _request(
        "POST",
        "/api/chat",
        base_url=base_url,
        timeout=(config.OLLAMA_CONNECT_TIMEOUT, timeout_seconds),
        json=_preload_payload(model, context_tokens),
    )
    data = response.json()
    if data.get("error"):
        raise OllamaError(str(data["error"]))
    return data


def ensure_only_generative_model(
    selected_model: str,
    *,
    base_url: str | None = None,
    generation_models: list[str] | None = None,
) -> list[str]:
    """Uvoľní všetky načítané generatívne modely okrem vybraného.

    Vracia zoznam uvoľnených modelov. Embedding model (bge-m3) sa neunloaduje,
    pretože nie je generatívny model a môže bežať súčasne.
    """
    generation = generation_models or config.GENERATION_MODELS
    loaded = list_loaded_models(base_url)
    unloaded: list[str] = []
    for loaded_name in loaded:
        if not any(model_matches(loaded_name, gen) for gen in generation):
            continue
        if model_matches(loaded_name, selected_model):
            continue
        unload_model(loaded_name, base_url)
        if not _wait_until_unloaded(loaded_name, base_url):
            raise OllamaError(
                f"Ollama nepotvrdila uvoľnenie modelu {loaded_name} z pamäte. "
                "Nový model sa nenačíta, aby sa predišlo súčasnému behu viacerých "
                "generatívnych modelov."
            )
        unloaded.append(loaded_name)
    return unloaded


def switch_generation_model(
    selected_model: str,
    context_tokens: int,
    *,
    previous_model: str | None = None,
    base_url: str | None = None,
    generation_models: list[str] | None = None,
) -> list[str]:
    """Prepne generatívny model v správnom poradí.

    1. Overí, že nový model je stiahnutý.
    2. Uvoľní predchádzajúci model (a všetky ostatné generatívne modely).
    3. Až potom načíta nový model.
    """
    if not is_model_available(selected_model, base_url):
        raise ModelNotAvailableError(
            f"Model {selected_model} nie je stiahnutý v Ollama. Stiahnite ho príkazom:\n"
            f"{config.pull_command(selected_model)}"
        )

    unloaded: list[str] = []
    if previous_model and not model_matches(previous_model, selected_model):
        try:
            loaded = list_loaded_models(base_url)
        except OllamaError:
            loaded = []
        if any(model_matches(name, previous_model) for name in loaded):
            unload_model(previous_model, base_url)
            if not _wait_until_unloaded(previous_model, base_url):
                raise OllamaError(
                    f"Predchádzajúci model {previous_model} sa nepodarilo uvoľniť. "
                    "Nový model sa nenačíta."
                )
            unloaded.append(previous_model)

    unloaded.extend(
        ensure_only_generative_model(
            selected_model,
            base_url=base_url,
            generation_models=generation_models,
        )
    )
    preload_model(selected_model, context_tokens, base_url)
    return list(dict.fromkeys(unloaded))


def _seconds_from_ns(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return round(int(value) / 1_000_000_000.0, 3)
    except (TypeError, ValueError):
        return None


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _build_options(context_tokens: int, *, num_predict: int | None = None) -> dict[str, Any]:
    return {
        "num_ctx": int(context_tokens),
        "num_predict": int(num_predict or config.max_output_tokens(context_tokens)),
        "temperature": config.TEMPERATURE,
        "top_p": config.TOP_P,
        "repeat_penalty": config.REPEAT_PENALTY,
        "seed": config.SEED,
    }


def _chat_request(
    model: str,
    messages: list[dict[str, Any]],
    context_tokens: int,
    *,
    base_url: str | None,
    think: bool | None = None,
    num_predict: int | None = None,
    stop: list[str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": config.MODEL_KEEP_ALIVE,
        "options": _build_options(context_tokens, num_predict=num_predict),
    }
    if think is not None:
        payload["think"] = think
    if stop:
        payload["options"]["stop"] = stop
    response = _request(
        "POST",
        "/api/chat",
        base_url=base_url,
        timeout=(config.OLLAMA_CONNECT_TIMEOUT, float(config.OLLAMA_READ_TIMEOUT)),
        json=payload,
    )
    try:
        data = response.json()
    except ValueError as exc:
        raise OllamaError("Ollama vrátila neplatnú JSON odpoveď.") from exc
    if data.get("error"):
        message = str(data["error"])
        if "not found" in message.lower():
            raise ModelNotAvailableError(
                f"Model {model} nie je stiahnutý v Ollama. Stiahnite ho príkazom:\n"
                f"{config.pull_command(model)}"
            )
        raise OllamaError(f"Ollama vrátila chybu: {message}")
    return data


def _response_from_data(data: dict[str, Any], model: str) -> LLMResponse:
    message = data.get("message") or {}
    content = (message.get("content") or "").strip()
    eval_count = _int_or_none(data.get("eval_count"))
    eval_duration_seconds = _seconds_from_ns(data.get("eval_duration"))
    tokens_per_second = None
    raw_eval_duration = data.get("eval_duration")
    if eval_count is not None and raw_eval_duration:
        try:
            raw = int(raw_eval_duration)
            if raw > 0:
                tokens_per_second = round(eval_count / (raw / 1_000_000_000.0), 2)
        except (TypeError, ValueError):
            tokens_per_second = None
    return LLMResponse(
        content=content,
        total_duration_seconds=_seconds_from_ns(data.get("total_duration")),
        load_duration_seconds=_seconds_from_ns(data.get("load_duration")),
        prompt_eval_duration_seconds=_seconds_from_ns(data.get("prompt_eval_duration")),
        eval_duration_seconds=eval_duration_seconds,
        prompt_eval_count=_int_or_none(data.get("prompt_eval_count")),
        eval_count=eval_count,
        tokens_per_second=tokens_per_second,
        model=model,
        raw=data,
    )


def _sum_optional(left: float | None, right: float | None) -> float | None:
    if left is None and right is None:
        return None
    return round((left or 0.0) + (right or 0.0), 3)


def _combine_responses(primary: LLMResponse, fallback: LLMResponse) -> LLMResponse:
    """Spojí merania dvoch volaní; obsah berie z úspešného fallbacku."""
    eval_count = (primary.eval_count or 0) + (fallback.eval_count or 0)
    eval_duration = _sum_optional(
        primary.eval_duration_seconds, fallback.eval_duration_seconds
    )
    tokens_per_second = None
    if eval_duration and eval_duration > 0:
        tokens_per_second = round(eval_count / eval_duration, 2)
    return LLMResponse(
        content=fallback.content,
        total_duration_seconds=_sum_optional(
            primary.total_duration_seconds, fallback.total_duration_seconds
        ),
        load_duration_seconds=max(
            primary.load_duration_seconds or 0.0,
            fallback.load_duration_seconds or 0.0,
        ),
        prompt_eval_duration_seconds=_sum_optional(
            primary.prompt_eval_duration_seconds,
            fallback.prompt_eval_duration_seconds,
        ),
        eval_duration_seconds=eval_duration,
        prompt_eval_count=(primary.prompt_eval_count or 0)
        + (fallback.prompt_eval_count or 0),
        eval_count=eval_count,
        tokens_per_second=tokens_per_second,
        model=fallback.model,
        raw={"primary": primary.raw, "fallback": fallback.raw},
    )


def generate_answer(
    model: str,
    messages: list[dict[str, str]],
    context_tokens: int,
    *,
    base_url: str | None = None,
) -> LLMResponse:
    """Zavolá Ollama /api/chat a vráti odpoveď spolu s metadátami.

    Pri Qwen3 (Ollama tag qwen3:4b je "thinking" variant) môže model vyčerpať
    výstupný limit počas uvažovania. V takom prípade sa aplikácia opýta ešte
    raz s krátkym prefilled markerom "Krátka odpoveď:" a stop na novom riadku.
    Merania oboch volaní sa spočítajú, aby benchmark nepodhodnocoval čas.
    """
    is_qwen3 = model.casefold().startswith("qwen3")
    data = _chat_request(
        model,
        messages,
        context_tokens,
        base_url=base_url,
        think=True if is_qwen3 else None,
    )
    response = _response_from_data(data, model)
    if response.content:
        return response

    message = data.get("message") or {}
    if is_qwen3 and message.get("thinking"):
        fallback_messages = [
            *messages,
            {"role": "assistant", "content": "Krátka odpoveď: "},
        ]
        fallback_data = _chat_request(
            model,
            fallback_messages,
            context_tokens,
            base_url=base_url,
            think=True,
            num_predict=128,
            stop=["\n"],
        )
        fallback = _response_from_data(fallback_data, model)
        if fallback.content:
            return _combine_responses(response, fallback)
        raise OllamaError(
            f"Model {model} vyčerpal výstupný limit počas uvažovania a "
            "nepodarilo sa získať ani krátku finálnu odpoveď. Skúste väčšie "
            "kontextové okno, menší počet úryvkov alebo iný model."
        )

    if message.get("thinking"):
        raise OllamaError(
            f"Model {model} vyčerpal výstupný limit počas uvažovania a "
            "nevygeneroval finálnu odpoveď. Skúste väčšie kontextové okno, "
            "menší počet úryvkov alebo iný model."
        )
    raise OllamaError(
        f"Model {model} vrátil prázdnu odpoveď. Skúste iný model alebo kratší kontext."
    )
