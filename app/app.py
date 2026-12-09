"""Streamlit UI lokálnej RAG aplikácie o ontológii firemných serverov."""

from __future__ import annotations

import sys
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import pandas as pd
import streamlit as st

from rag import config
from rag.chat_store import ChatStore, ChatStoreError
from rag.embeddings import EmbeddingError, OllamaEmbedder
from rag.llm import (
    ModelNotAvailableError,
    OllamaError,
    OllamaUnavailableError,
    ensure_only_generative_model,
    generate_answer,
    list_available_models,
    model_matches,
    switch_generation_model,
)
from rag.ontology_loader import OntologyKnowledge, OntologyLoadError, build_ontology_knowledge
from rag.prompts import PromptBundle, build_prompt
from rag.retrieval import (
    RAGRetriever,
    SourceLoadError,
    build_vector_index,
    compute_corpus_fingerprint,
)
from rag.vector_store import VectorStore, VectorStoreError

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=config.APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cachované zdroje
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def _get_chat_store(path: str) -> ChatStore:
    return ChatStore(path)


@st.cache_resource(show_spinner=False)
def _get_vector_store(directory: str) -> VectorStore:
    return VectorStore(directory)


@st.cache_resource(show_spinner=False)
def _get_embedder(base_url: str, model: str) -> OllamaEmbedder:
    return OllamaEmbedder(model=model, base_url=base_url)


@st.cache_resource(show_spinner=False)
def _get_ontology_knowledge(path: str, mtime_ns: int, size: int) -> OntologyKnowledge:
    # mtime a size sú súčasťou cache kľúča, aby sa zmena OWL prejavila.
    _ = (mtime_ns, size)
    return build_ontology_knowledge(path)


@st.cache_data(ttl=10, show_spinner=False)
def _get_ollama_models(base_url: str) -> dict:
    try:
        return {
            "ok": True,
            "models": list_available_models(base_url),
            "error": None,
        }
    except Exception as exc:
        return {"ok": False, "models": [], "error": str(exc)}


# ---------------------------------------------------------------------------
# Pomocné funkcie
# ---------------------------------------------------------------------------


def _init_session_state() -> None:
    defaults = {
        "conversation_id": None,
        "selected_generation_model": config.DEFAULT_GENERATION_MODEL,
        "context_tokens": config.DEFAULT_CONTEXT_TOKENS,
        "top_k": config.DEFAULT_TOP_K,
        "loaded_generation_model": None,
        "_model_widget_previous": None,
        "_context_widget_previous": config.DEFAULT_CONTEXT_TOKENS,
        "auto_index_attempted": False,
        "index_warnings": [],
        "flash_error": None,
        "flash_success": None,
        "flash_warning": None,
        "clear_question_input": False,
        "model_switch_message": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    if st.session_state.selected_generation_model not in config.GENERATION_MODELS:
        st.session_state.selected_generation_model = config.DEFAULT_GENERATION_MODEL
    if int(st.session_state.context_tokens) not in config.CONTEXT_TOKEN_OPTIONS:
        st.session_state.context_tokens = config.DEFAULT_CONTEXT_TOKENS
    if int(st.session_state.top_k) not in config.TOP_K_OPTIONS:
        st.session_state.top_k = config.DEFAULT_TOP_K


def _model_available(models: list[str], model: str) -> bool:
    return any(model_matches(name, model) for name in models)


def _format_seconds(value: float | None) -> str:
    return f"{float(value):.3f} s" if value is not None else "—"


def _format_int(value: int | None) -> str:
    return str(int(value)) if value is not None else "—"


def _flash(kind: str, message: str) -> None:
    key = {
        "error": "flash_error",
        "success": "flash_success",
        "warning": "flash_warning",
    }[kind]
    st.session_state[key] = message


def _render_flash() -> None:
    for key, renderer in [
        ("flash_error", st.error),
        ("flash_warning", st.warning),
        ("flash_success", st.success),
    ]:
        message = st.session_state.get(key)
        if message:
            renderer(message)
            st.session_state[key] = None


def _source_label_from_db(chunk: dict) -> str:
    if chunk.get("source_type") == "ontology":
        record_type = chunk.get("record_type")
        suffix = f" ({record_type})" if record_type else ""
        return f"company_server.owl — {chunk.get('entity_id') or '?'}{suffix}"
    page = (
        f" — strana {chunk['page_number']}"
        if chunk.get("page_number") is not None
        else ""
    )
    return f"PDFs/{chunk.get('source_name') or '?'}{page}"


def _shorten(text: str, limit: int = 320) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


def _benchmark_markdown(benchmark: dict) -> str:
    lines = [
        f"**Benchmark** · model: {config.model_display_name(benchmark['model'])} "
        f"(`{benchmark['model']}`) · kontext: {benchmark['context_tokens']} tokenov "
        f"· úryvky: {benchmark['retrieved_chunks']}",
        f"Celkový čas: {_format_seconds(benchmark.get('total_duration_seconds'))}",
        f"Čas načítania modelu: {_format_seconds(benchmark.get('load_duration_seconds'))}",
        f"Čas spracovania promptu: {_format_seconds(benchmark.get('prompt_eval_duration_seconds'))}",
        f"Čas generovania odpovede: {_format_seconds(benchmark.get('eval_duration_seconds'))}",
        f"Čas vyhľadávania: {_format_seconds(benchmark.get('retrieval_time_seconds'))}",
        f"Čas volania Ollama: {_format_seconds(benchmark.get('llm_time_seconds'))}",
        f"Celkový čas aplikácie: {_format_seconds(benchmark.get('total_app_time_seconds'))}",
        f"Vstupné tokeny: {_format_int(benchmark.get('prompt_eval_count'))}",
        f"Výstupné tokeny: {_format_int(benchmark.get('eval_count'))}",
    ]
    if benchmark.get("tokens_per_second") is not None:
        lines.append(
            f"Rýchlosť generovania: {float(benchmark['tokens_per_second']):.2f} tokenov/s"
        )
    return "  \n".join(lines)


def _render_sources(sources: list[dict]) -> None:
    st.markdown(f"**Použité zdroje ({len(sources)})**")
    if not sources:
        st.caption("Žiadne zdroje.")
        return
    labels = [f"S{i}: {_source_label_from_db(src)}" for i, src in enumerate(sources, start=1)]
    st.caption(" | ".join(labels))
    for index, source in enumerate(sources, start=1):
        with st.container(border=True):
            st.markdown(f"**S{index} — {_source_label_from_db(source)}**")
            score = source.get("score")
            if score is None:
                st.caption("Kontextová injekcia z ontológie (bez kosínusového skóre).")
            else:
                st.caption(f"Kosínusová podobnosť: {float(score):.3f}")
            st.markdown(_shorten(source.get("chunk_text", "")))
            with st.expander("Zobraziť celý úryvok", expanded=False):
                st.text(source.get("chunk_text", ""))


def _render_benchmark(benchmark: dict) -> None:
    with st.container(border=True):
        st.markdown(_benchmark_markdown(benchmark))


def _render_history(store: ChatStore, conversation_id: int) -> None:
    messages = store.get_messages(conversation_id)
    if not messages:
        st.info(
            "Konverzácia je prázdna. Napíšte otázku o firemných serveroch, "
            "oddeleniach, službách alebo ontológii."
        )
        return
    assistant_ids = [msg["id"] for msg in messages if msg["role"] == "assistant"]
    last_assistant_id = assistant_ids[-1] if assistant_ids else None
    for message in messages:
        role = message["role"]
        if role == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        elif role == "assistant":
            with st.chat_message("assistant"):
                st.markdown(message["content"])
                try:
                    sources = store.get_retrieved_chunks(message["id"])
                    benchmark = store.get_benchmark(message["id"])
                except ChatStoreError as exc:
                    st.error(str(exc))
                    continue
                if sources:
                    _render_sources(sources)
                if benchmark:
                    _render_benchmark(benchmark)
                elif sources:
                    st.caption("Benchmark pre túto odpoveď nie je uložený.")


def _run_index(
    embedder: OllamaEmbedder,
    vector_store: VectorStore,
    *,
    force: bool,
    embedding_available: bool,
    ontology_ok: bool,
) -> bool:
    if not ontology_ok:
        st.error("OWL súbor nie je platný. Indexácia sa nevykoná.")
        return False
    if not embedding_available:
        st.error(
            f"Embeddingový model {config.EMBEDDING_MODEL} nie je stiahnutý. "
            f"Stiahnite ho príkazom:\n\n`{config.pull_command(config.EMBEDDING_MODEL)}`"
        )
        return False
    try:
        with st.status("Indexujem PDF a OWL ontológiu…", expanded=True) as status:
            progress = st.progress(0, text="Pripravujem index…")

            def callback(message: str, fraction: float) -> None:
                status.write(message)
                progress.progress(
                    max(0, min(100, int(round(fraction * 100)))), text=message
                )

            result, _knowledge = build_vector_index(
                embedder,
                vector_store,
                force=force,
                progress_callback=callback,
            )
            progress.progress(100, text="Index je hotový.")
            status.update(
                label=(
                    f"Index hotový: {result.chunk_count} úryvkov "
                    f"({result.pdf_chunks} PDF + {result.ontology_chunks} OWL)."
                ),
                state="complete",
                expanded=False,
            )
        st.session_state.index_warnings = result.warnings
        st.session_state.auto_index_attempted = True
        _flash(
            "success",
            f"Index bol úspešne vytvorený: {result.chunk_count} úryvkov. "
            "Ďalšie spustenie použije existujúci index.",
        )
        return True
    except (OntologyLoadError, SourceLoadError) as exc:
        st.error(str(exc))
    except ModelNotAvailableError as exc:
        st.error(str(exc))
    except OllamaUnavailableError as exc:
        st.error(str(exc))
    except (EmbeddingError, VectorStoreError, OllamaError, OSError) as exc:
        st.error(f"Indexovanie zlyhalo: {exc}")
    except Exception as exc:  # ochrana UI pred neznámou chybou
        st.error(f"Indexovanie zlyhalo neočakávanou chybou: {exc}")
    st.session_state.auto_index_attempted = True
    return False


def _handle_question(
    *,
    store: ChatStore,
    embedder: OllamaEmbedder,
    vector_store: VectorStore,
    knowledge: OntologyKnowledge,
    conversation_id: int | None,
    question: str,
    selected_model: str,
    context_tokens: int,
    top_k: int,
    ollama_ok: bool,
    available_models: list[str],
) -> None:
    started = time.perf_counter()
    try:
        if not question.strip():
            _flash("warning", "Otázka je prázdna.")
            return
        if not ollama_ok:
            raise OllamaUnavailableError(
                f"Ollama API nie je dostupné na adrese {config.OLLAMA_BASE_URL}. "
                "Spustite: docker compose up -d ollama"
            )
        if not _model_available(available_models, selected_model):
            raise ModelNotAvailableError(
                f"Model {selected_model} nie je stiahnutý v Ollama. "
                f"Stiahnite ho príkazom:\n{config.pull_command(selected_model)}"
            )

        if conversation_id is None:
            conversation_id = store.create_conversation(
                model=selected_model, title=None
            )
            st.session_state.conversation_id = conversation_id
            st.session_state["conversation_selector"] = conversation_id
        store.set_conversation_model(conversation_id, selected_model)
        store.set_title_from_question_if_default(conversation_id, question)
        user_message_id = store.add_message(
            conversation_id, "user", question, model=None
        )
        history = store.get_history(
            conversation_id,
            limit=config.HISTORY_MESSAGES,
            exclude_message_id=user_message_id,
        )

        with st.spinner("Vyhľadávam relevantné úryvky v PDF a ontológii…"):
            retrieval_started = time.perf_counter()
            retriever = RAGRetriever(embedder, vector_store, knowledge)
            retrieval = retriever.retrieve(
                question, history=history, top_k=top_k
            )
            retrieval_time = time.perf_counter() - retrieval_started

        if not retrieval.chunks:
            message = (
                "V indexe sa nenašli žiadne relevantné úryvky pre túto otázku. "
                "Odpoveď nebola vygenerovaná, aby aplikácia nepredstierala "
                "podloženú odpoveď. Skúste otázku preformulovať alebo obnoviť index."
            )
            assistant_id = store.add_message(
                conversation_id, "assistant", message, model=selected_model
            )
            _ = assistant_id
            _flash("warning", message)
            return

        prompt: PromptBundle = build_prompt(
            question,
            retrieval.chunks,
            history,
            retrieval.hints,
            context_tokens,
        )

        with st.spinner(
            "Pripravujem generatívny model. Prepnutie alebo načítanie modelu "
            "môže chvíľu trvať…"
        ):
            ensure_only_generative_model(
                selected_model,
                base_url=config.OLLAMA_BASE_URL,
                generation_models=config.GENERATION_MODELS,
            )

        with st.spinner(
            f"Model {config.model_display_name(selected_model)} generuje odpoveď… "
            "Na CPU to môže trvať dlhšie."
        ):
            llm_started = time.perf_counter()
            response = generate_answer(
                selected_model,
                prompt.messages,
                context_tokens,
                base_url=config.OLLAMA_BASE_URL,
            )
            llm_time = time.perf_counter() - llm_started

        st.session_state.loaded_generation_model = selected_model
        assistant_id = store.add_message(
            conversation_id, "assistant", response.content, model=selected_model
        )
        store.save_retrieved_chunks(assistant_id, prompt.included_chunks)

        total_app_time = time.perf_counter() - started
        total_duration = (
            response.total_duration_seconds
            if response.total_duration_seconds is not None
            else round(llm_time, 3)
        )
        benchmark_error: str | None = None
        try:
            store.save_benchmark(
                conversation_id=conversation_id,
                message_id=assistant_id,
                model=selected_model,
                context_tokens=context_tokens,
                retrieved_chunks=len(prompt.included_chunks),
                retrieval_time_seconds=round(retrieval_time, 3),
                llm_time_seconds=round(llm_time, 3),
                load_duration_seconds=response.load_duration_seconds,
                prompt_eval_duration_seconds=response.prompt_eval_duration_seconds,
                eval_duration_seconds=response.eval_duration_seconds,
                total_duration_seconds=round(float(total_duration), 3),
                total_app_time_seconds=round(total_app_time, 3),
                prompt_eval_count=response.prompt_eval_count,
                eval_count=response.eval_count,
                tokens_per_second=response.tokens_per_second,
            )
        except ChatStoreError as exc:
            benchmark_error = str(exc)

        if benchmark_error:
            _flash(
                "warning",
                f"Odpoveď bola uložená, ale benchmark sa nepodarilo uložiť: {benchmark_error}",
            )
        else:
            _flash(
                "success",
                f"Odpoveď vygenerovaná za {total_app_time:.3f} s "
                f"(model {config.model_display_name(selected_model)}).",
            )
    except ModelNotAvailableError as exc:
        _flash("error", str(exc))
    except OllamaUnavailableError as exc:
        _flash("error", str(exc))
    except (EmbeddingError, VectorStoreError, ChatStoreError, OllamaError, SourceLoadError) as exc:
        _flash("error", f"Chyba pri spracovaní otázky: {exc}")
    except ValueError as exc:
        _flash("error", f"Chybu nebolo možné spracovať: {exc}")
    except Exception as exc:
        _flash("error", f"Neočakávaná chyba: {exc}")


# ---------------------------------------------------------------------------
# Aplikácia
# ---------------------------------------------------------------------------


def main() -> None:
    _init_session_state()

    try:
        store = _get_chat_store(str(config.SQLITE_PATH))
    except ChatStoreError as exc:
        st.error(str(exc))
        st.info(
            "Skontrolujte, či má aplikácia právo zápisu do priečinka s databázou "
            "a či je pripojený Docker volume `chat_db`."
        )
        st.stop()

    try:
        vector_store = _get_vector_store(str(config.VECTOR_STORE_DIR))
    except VectorStoreError as exc:
        st.error(str(exc))
        st.info("Skontrolujte Docker volume `rag_index` a práva k priečinku.")
        st.stop()

    ollama_status = _get_ollama_models(config.OLLAMA_BASE_URL)
    ollama_ok = bool(ollama_status.get("ok"))
    available_models: list[str] = list(ollama_status.get("models") or [])
    embedding_available = _model_available(available_models, config.EMBEDDING_MODEL)

    knowledge: OntologyKnowledge | None = None
    ontology_error: str | None = None
    try:
        stat = config.OWL_PATH.stat()
        knowledge = _get_ontology_knowledge(
            str(config.OWL_PATH), stat.st_mtime_ns, stat.st_size
        )
    except FileNotFoundError:
        ontology_error = f"OWL súbor neexistuje: {config.OWL_PATH}"
    except OntologyLoadError as exc:
        ontology_error = str(exc)
    except Exception as exc:
        ontology_error = f"OWL súbor sa nepodarilo načítať: {exc}"

    source_error: str | None = None
    fingerprint: str | None = None
    index_status: dict = {"count": 0, "is_current": False, "meta": {}}
    try:
        fingerprint = compute_corpus_fingerprint(
            config.PDF_DIR, config.OWL_PATH, config.EMBEDDING_MODEL
        )
        index_status = vector_store.get_status(fingerprint)
    except (SourceLoadError, OSError, VectorStoreError) as exc:
        source_error = str(exc)

    # Automaticky vytvor index pri prvom spustení, ak sú dostupné vstupy
    # aj embeddingový model. Pri zmene vstupov sa index neobnoví sám;
    # používateľ dostane výzvu na opätovnú indexáciu.
    if (
        not source_error
        and not ontology_error
        and index_status.get("count", 0) == 0
        and not index_status.get("is_current")
        and embedding_available
        and ollama_ok
        and not st.session_state.auto_index_attempted
    ):
        st.session_state.auto_index_attempted = True
        embedder = _get_embedder(config.OLLAMA_BASE_URL, config.EMBEDDING_MODEL)
        st.info("Index sa vytvára prvýkrát. Môže to chvíľu trvať.")
        if _run_index(
            embedder,
            vector_store,
            force=False,
            embedding_available=embedding_available,
            ontology_ok=not bool(ontology_error),
        ):
            st.rerun()

    index_current = bool(
        index_status.get("is_current") and int(index_status.get("count", 0)) > 0
    )

    st.title(f"{config.APP_ICON} {config.APP_TITLE}")
    st.caption(
        "Lokálna RAG aplikácia nad `company_server.owl` a 10 PDF dokumentmi. "
        "Beží bez cloudových služieb; RAG nie je plnohodnotný OWL DL reasoner."
    )

    # -- sidebar --------------------------------------------------------
    with st.sidebar:
        st.header("Nastavenia")

        selected_model = st.selectbox(
            "Generatívny model",
            options=config.GENERATION_MODELS,
            format_func=config.model_display_name,
            key="selected_generation_model",
        )
        st.caption(
            "Prepnutie modelu môže chvíľu trvať: aplikácia najprv uvoľní "
            "predchádzajúci model z pamäte Ollamy a až potom načíta nový."
        )

        previous_widget_model = st.session_state.get("_model_widget_previous")
        if previous_widget_model is None:
            st.session_state["_model_widget_previous"] = selected_model
        elif previous_widget_model != selected_model:
            st.session_state["_model_widget_previous"] = selected_model
            context_now = int(st.session_state.context_tokens)
            if not ollama_ok:
                st.error(
                    f"Ollama nie je dostupná na {config.OLLAMA_BASE_URL}. "
                    "Model nie je možné prepnúť."
                )
            elif not _model_available(available_models, selected_model):
                st.error(
                    f"Model {selected_model} nie je stiahnutý. "
                    f"Stiahnite ho príkazom:\n\n`{config.pull_command(selected_model)}`"
                )
            else:
                with st.spinner(
                    "Prepínam model: uvoľňujem predchádzajúci a načítavam nový. "
                    "Môže to chvíľu trvať…"
                ):
                    try:
                        switch_generation_model(
                            selected_model,
                            context_now,
                            previous_model=st.session_state.loaded_generation_model,
                            base_url=config.OLLAMA_BASE_URL,
                            generation_models=config.GENERATION_MODELS,
                        )
                        st.session_state.loaded_generation_model = selected_model
                        st.session_state.model_switch_message = (
                            f"Model {config.model_display_name(selected_model)} je načítaný."
                        )
                        _flash(
                            "success",
                            f"Model {config.model_display_name(selected_model)} "
                            "bol načítaný po uvoľnení predchádzajúceho modelu.",
                        )
                        st.rerun()
                    except Exception as exc:
                        st.session_state.loaded_generation_model = None
                        _flash("error", f"Prepnutie modelu zlyhalo: {exc}")
                        st.rerun()

        if st.session_state.get("model_switch_message"):
            st.success(st.session_state.model_switch_message)
            st.session_state.model_switch_message = None

        context_tokens = st.radio(
            "Kontextové okno",
            options=list(config.CONTEXT_TOKEN_OPTIONS),
            format_func=lambda value: f"{value} tokenov",
            horizontal=True,
            key="context_tokens",
        )
        if int(st.session_state.get("_context_widget_previous", context_tokens)) != int(context_tokens):
            st.caption(
                "Zmena kontextu spôsobí, že Ollama pri ďalšej otázke načíta "
                "model s novým `num_ctx`. Vyšší kontext zvyšuje spotrebu RAM."
            )
            st.session_state["_context_widget_previous"] = int(context_tokens)

        top_k = st.radio(
            "Počet vyhľadaných úryvkov",
            options=list(config.TOP_K_OPTIONS),
            horizontal=True,
            key="top_k",
        )

        st.divider()
        st.subheader("Konverzácie")
        if st.button("➕ Nová konverzácia", use_container_width=True):
            try:
                new_id = store.create_conversation(model=selected_model, title=None)
                st.session_state.conversation_id = new_id
                st.session_state["conversation_selector"] = new_id
                st.rerun()
            except ChatStoreError as exc:
                st.error(str(exc))

        try:
            conversations = store.list_conversations()
        except ChatStoreError as exc:
            st.error(str(exc))
            conversations = []
        conversations_by_id = {int(item["id"]): item for item in conversations}
        conversation_ids = [int(item["id"]) for item in conversations]
        if conversation_ids:
            if st.session_state.conversation_id not in conversation_ids:
                st.session_state.conversation_id = conversation_ids[0]
            if st.session_state.get("conversation_selector") not in conversation_ids:
                st.session_state["conversation_selector"] = st.session_state.conversation_id

            def conversation_label(conversation_id: int) -> str:
                item = conversations_by_id[conversation_id]
                title = (item.get("title") or "Bez názvu").strip()
                count = item.get("message_count", 0)
                return f"#{conversation_id} · {title[:46]} · {count} správ"

            selected_conversation = st.selectbox(
                "Existujúca konverzácia",
                options=conversation_ids,
                format_func=conversation_label,
                key="conversation_selector",
            )
            st.session_state.conversation_id = int(selected_conversation)
        else:
            st.session_state.conversation_id = None
            st.caption("Zatiaľ žiadna konverzácia. Prvá otázka ju vytvorí.")

        st.divider()
        st.subheader("Index")
        if source_error:
            st.error(source_error)
        elif ontology_error:
            st.error(ontology_error)
        elif index_status.get("count", 0) == 0:
            st.warning(
                "Index zatiaľ neexistuje. Pri prvom použití sa vytvorí "
                "z PDF a OWL (embedding model bge-m3)."
            )
        elif index_current:
            st.success(
                f"Používa sa existujúci index: {index_status['count']} úryvkov."
            )
        else:
            st.warning(
                "Index existuje, ale je zastaraný (zmenili sa PDF/OWL alebo "
                "nastavenia indexu). Vytvorte ho znova."
            )

        if index_status.get("count", 0):
            meta = index_status.get("meta", {})
            st.caption(
                f"Úryvky: {index_status['count']} "
                f"(PDF {index_status.get('pdf_chunks') or '?'}, "
                f"OWL {index_status.get('ontology_chunks') or '?'}) · "
                f"embedding: {index_status.get('embedding_model') or config.EMBEDDING_MODEL} · "
                f"vytvorené: {index_status.get('built_at') or '—'}"
            )
            if meta.get("chunk_size"):
                st.caption(
                    f"Chunk: {meta.get('chunk_size')} znakov, "
                    f"prekrytie {meta.get('chunk_overlap')} znakov."
                )

        reindex_disabled = not (
            ollama_ok and embedding_available and not ontology_error and not source_error
        )
        if st.button(
            "🔄 Opätovná indexácia",
            use_container_width=True,
            disabled=reindex_disabled,
        ):
            embedder = _get_embedder(config.OLLAMA_BASE_URL, config.EMBEDDING_MODEL)
            if _run_index(
                embedder,
                vector_store,
                force=True,
                embedding_available=embedding_available,
                ontology_ok=not bool(ontology_error),
            ):
                st.rerun()

        index_warnings = st.session_state.get("index_warnings") or []
        if index_warnings:
            with st.expander(f"⚠️ Varovania pri indexovaní ({len(index_warnings)})"):
                for warning in index_warnings:
                    st.warning(warning)

        st.divider()
        with st.expander("Stav Ollama a modelov"):
            if ollama_ok:
                st.success(f"Ollama je dostupná: {config.OLLAMA_BASE_URL}")
            else:
                st.error(
                    f"Ollama nie je dostupná: {ollama_status.get('error') or 'neznáma chyba'}"
                )
                st.code("docker compose up -d ollama", language="bash")
            st.markdown(f"**Embedding:** `{config.EMBEDDING_MODEL}`")
            if embedding_available:
                st.success("Embeddingový model je dostupný.")
            else:
                st.warning(
                    "Embeddingový model nie je stiahnutý. "
                    f"Použite `{config.pull_command(config.EMBEDDING_MODEL)}`."
                )
            st.markdown("**Generatívne modely:**")
            for model in config.GENERATION_MODELS:
                if _model_available(available_models, model):
                    st.markdown(f"- ✅ `{model}` — {config.model_display_name(model)}")
                else:
                    st.markdown(f"- ❌ `{model}` — {config.model_display_name(model)}")
                    st.code(config.pull_command(model), language="bash")
            if st.button("Skontrolovať pripojenie znova", use_container_width=True):
                _get_ollama_models.clear()
                st.rerun()

        if not embedding_available:
            st.warning(
                f"Bez modelu {config.EMBEDDING_MODEL} nie je možné indexovať ani "
                "vyhľadávať."
            )
        selected_model_available = _model_available(available_models, selected_model)
        if ollama_ok and not selected_model_available:
            st.warning(
                f"Vybraný model {selected_model} chýba:\n\n"
                f"`{config.pull_command(selected_model)}`"
            )

        st.divider()
        st.caption(
            "Hardvér: AMD Ryzen 7 8845HS / 32 GB RAM / Radeon 780M. "
            "4B modely by mali bežať pohodlne; 8B model môže byť pomalší a "
            "náročnejší na RAM. GPU akcelerácia je voliteľná, nie podmienka."
        )

    # -- hlavný obsah ----------------------------------------------------
    if source_error:
        st.error(f"Vstupné zdroje nie sú dostupné: {source_error}")
    if ontology_error:
        st.error(f"OWL súbor nie je platný: {ontology_error}")
        st.stop()
    if not ollama_ok:
        st.error(
            f"Ollama API nie je dostupné na `{config.OLLAMA_BASE_URL}`. "
            "Spustite `docker compose up -d ollama` a obnovte stránku."
        )
    elif not embedding_available:
        st.warning(
            f"Chýba embeddingový model `{config.EMBEDDING_MODEL}`. "
            f"Stiahnite ho príkazom `{config.pull_command(config.EMBEDDING_MODEL)}`."
        )

    selected_model_available = _model_available(available_models, selected_model)
    can_answer = bool(
        knowledge is not None
        and ollama_ok
        and embedding_available
        and index_current
        and selected_model_available
        and not source_error
    )

    tab_chat, tab_compare = st.tabs(["💬 Chat", "📊 Porovnanie modelov"])

    with tab_chat:
        _render_flash()
        if not index_current and not source_error:
            if index_status.get("count", 0) == 0:
                st.info(
                    "Index sa ešte nevytvoril. Ak je stiahnutý `bge-m3`, vytvorte ho "
                    "tlačidlom **Opätovná indexácia** v bočnom paneli."
                )
            else:
                st.warning(
                    "Index je zastaraný. Pred otázkami ho obnovte tlačidlom "
                    "**Opätovná indexácia**."
                )

        if st.session_state.conversation_id:
            st.subheader("História konverzácie")
            try:
                _render_history(store, int(st.session_state.conversation_id))
            except ChatStoreError as exc:
                st.error(str(exc))

        if st.session_state.get("clear_question_input"):
            st.session_state["question_input"] = ""
            st.session_state["clear_question_input"] = False

        st.markdown("### Nová otázka")
        st.caption(
            f"Model: **{config.model_display_name(selected_model)}** · "
            f"kontext: {context_tokens} tokenov · úryvky: {top_k} · "
            f"embedding: {config.EMBEDDING_MODEL}"
        )
        if int(context_tokens) == 2048:
            st.caption(
                "Pri kontexte 2048 sa do promptu môže zmestiť menej úryvkov, "
                "než sa našlo; benchmark zobrazí skutočný počet použitých úryvkov."
            )
        question = st.text_area(
            "Otázka",
            key="question_input",
            height=100,
            placeholder=(
                "Napríklad: Ktorý server má najvyššiu hodnotu memoryGB? "
                "Alebo nadväzne: Kto ho spravuje?"
            ),
        )
        if not can_answer:
            if not index_current:
                st.caption("Odpovedať možno až po vytvorení aktuálneho indexu.")
            elif not embedding_available:
                st.caption("Odpovedať možno až po stiahnutí embeddingového modelu.")
            elif not selected_model_available:
                st.caption(
                    f"Odpovedať možno až po stiahnutí modelu `{selected_model}`."
                )
            elif not ollama_ok:
                st.caption("Odpovedať možno až po spustení Ollamy.")
        if st.button(
            "Odpovedz",
            type="primary",
            disabled=not can_answer,
            use_container_width=False,
        ):
            _handle_question(
                store=store,
                embedder=_get_embedder(config.OLLAMA_BASE_URL, config.EMBEDDING_MODEL),
                vector_store=vector_store,
                knowledge=knowledge,  # type: ignore[arg-type]
                conversation_id=st.session_state.conversation_id,
                question=question,
                selected_model=selected_model,
                context_tokens=int(context_tokens),
                top_k=int(top_k),
                ollama_ok=ollama_ok,
                available_models=available_models,
            )
            st.session_state["clear_question_input"] = True
            st.rerun()

    with tab_compare:
        st.subheader("Porovnanie modelov")
        st.caption(
            "Rovnaký embedding `bge-m3`, rovnaký počet úryvkov, rovnaké kontextové "
            "okno a rovnaká sada otázok. Zahrievacie odpovede sa do benchmarku "
            "neukladajú. Pre fair porovnanie spúšťajte každú otázku aspoň trikrát "
            "a nemiešajte rôzne nastavenia bez označenia."
        )
        filter_cols = st.columns(3)
        with filter_cols[0]:
            model_filter = st.selectbox(
                "Filter modelu",
                options=["__all__", *config.GENERATION_MODELS],
                format_func=lambda value: (
                    "Všetky modely"
                    if value == "__all__"
                    else config.model_display_name(value)
                ),
            )
        with filter_cols[1]:
            context_filter = st.selectbox(
                "Filter kontextu",
                options=["__all__", *config.CONTEXT_TOKEN_OPTIONS],
                format_func=lambda value: (
                    "Všetky kontexty" if value == "__all__" else f"{value} tokenov"
                ),
            )
        with filter_cols[2]:
            chunks_filter = st.selectbox(
                "Filter počtu úryvkov",
                options=["__all__", *config.TOP_K_OPTIONS],
                format_func=lambda value: (
                    "Všetky počty" if value == "__all__" else f"{value} úryvkov"
                ),
            )

        try:
            rows = store.get_benchmark_rows(
                model=None if model_filter == "__all__" else str(model_filter),
                context_tokens=None if context_filter == "__all__" else int(context_filter),
                retrieved_chunks=None if chunks_filter == "__all__" else int(chunks_filter),
            )
        except ChatStoreError as exc:
            st.error(str(exc))
            rows = []
        for row in rows:
            row["_source_db"] = "app"
        test_db_path = Path(config.SQLITE_PATH).parent / "test_rag.db"
        include_test = st.checkbox(
            "Zahrnúť merania z test_rag.py (test_rag.db)",
            value=False,
            help=(
                "Načíta benchmarky z testovacej SQLite, ktorú vytvára testovací "
                "skript. Produkčná história sa tým nezmení."
            ),
        )
        if include_test:
            if not test_db_path.exists():
                st.warning(
                    f"Testovacia databáza sa nenašla: {test_db_path}. "
                    "Najprv spustite `python test_rag.py`."
                )
            elif test_db_path.resolve() != store.db_path.resolve():
                try:
                    test_store = _get_chat_store(str(test_db_path))
                    test_rows = test_store.get_benchmark_rows(
                        model=None if model_filter == "__all__" else str(model_filter),
                        context_tokens=None
                        if context_filter == "__all__"
                        else int(context_filter),
                        retrieved_chunks=None
                        if chunks_filter == "__all__"
                        else int(chunks_filter),
                    )
                    for row in test_rows:
                        row["_source_db"] = "test"
                    rows = [*rows, *test_rows]
                except ChatStoreError as exc:
                    st.error(f"Testovaciu databázu sa nepodarilo načítať: {exc}")
        if not rows:
            st.info(
                "Zatiaľ nie sú uložené žiadne benchmarky pre zvolené filtre. "
                "Položte otázky v chate alebo spustite `test_rag.py`."
            )
        else:
            summary = store.get_comparison_summary(rows)
            summary_df = pd.DataFrame(
                [
                    {
                        "Model": item["model_display"],
                        "Model ID": item["model"],
                        "Kontext (tokeny)": item["context_tokens"],
                        "Úryvky": item["retrieved_chunks"],
                        "Merania": item["measurement_count"],
                        "Otázky": item["question_count"],
                        "Ø celkový čas (s)": item["avg_total_duration_seconds"],
                        "Medián celk. času (s)": item["median_total_duration_seconds"],
                        "Ø čas generovania (s)": item["avg_eval_duration_seconds"],
                        "Medián času gen. (s)": item["median_eval_duration_seconds"],
                        "Ø tokenov/s": item["avg_tokens_per_second"],
                        "Medián tokenov/s": item["median_tokens_per_second"],
                        "Ø vstupné tokeny": item["avg_prompt_eval_count"],
                        "Ø výstupné tokeny": item["avg_eval_count"],
                    }
                    for item in summary
                ]
            )
            st.markdown("#### Súhrn podľa modelu a nastavení")
            st.dataframe(
                summary_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Kontext (tokeny)": st.column_config.NumberColumn(format="%d"),
                    "Úryvky": st.column_config.NumberColumn(format="%d"),
                    "Merania": st.column_config.NumberColumn(format="%d"),
                    "Otázky": st.column_config.NumberColumn(format="%d"),
                    "Ø celkový čas (s)": st.column_config.NumberColumn(format="%.3f"),
                    "Medián celk. času (s)": st.column_config.NumberColumn(format="%.3f"),
                    "Ø čas generovania (s)": st.column_config.NumberColumn(format="%.3f"),
                    "Medián času gen. (s)": st.column_config.NumberColumn(format="%.3f"),
                    "Ø tokenov/s": st.column_config.NumberColumn(format="%.2f"),
                    "Medián tokenov/s": st.column_config.NumberColumn(format="%.2f"),
                    "Ø vstupné tokeny": st.column_config.NumberColumn(format="%.1f"),
                    "Ø výstupné tokeny": st.column_config.NumberColumn(format="%.1f"),
                },
            )

            raw_df = pd.DataFrame(
                [
                    {
                        "ID": row["id"],
                        "DB": row.get("_source_db", "app"),
                        "Model": config.model_display_name(row["model"]),
                        "Model ID": row["model"],
                        "Kontext": row["context_tokens"],
                        "Úryvky": row["retrieved_chunks"],
                        "Celkový čas (s)": row["total_duration_seconds"],
                        "Generovanie (s)": row["eval_duration_seconds"],
                        "Tokeny/s": row["tokens_per_second"],
                        "Vstupné tokeny": row["prompt_eval_count"],
                        "Výstupné tokeny": row["eval_count"],
                        "Otázka": row.get("question"),
                        "Odpoveď": row.get("answer"),
                        "Čas": row["created_at"],
                    }
                    for row in rows
                ]
            )
            with st.expander(f"Jednotlivé merania ({len(rows)})"):
                st.dataframe(raw_df, hide_index=True, use_container_width=True)

            csv_data = store.benchmark_csv(rows)
            json_data = store.benchmark_json(rows)
            download_cols = st.columns(2)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            with download_cols[0]:
                st.download_button(
                    "⬇️ Export benchmarku do CSV",
                    data=csv_data,
                    file_name=f"benchmark_{timestamp}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with download_cols[1]:
                st.download_button(
                    "⬇️ Export benchmarku do JSON",
                    data=json_data,
                    file_name=f"benchmark_{timestamp}.json",
                    mime="application/json",
                    use_container_width=True,
                )
            st.caption(
                "Export obsahuje všetky polia benchmark_results vrátane "
                "`llm_time_seconds`, názov otázky a odpoveď modelu."
            )

    st.divider()
    st.caption(
        "RAG odpovedá z explicitných tvrdení a bezpečných odvodení. "
        "Nepredstavuje plnohodnotný OWL DL reasoner ani certifikát konzistencie ontológie."
    )


if __name__ == "__main__":
    main()
