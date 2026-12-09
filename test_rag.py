#!/usr/bin/env python3
"""Kontrolný a benchmarkový test lokálnej RAG aplikácie.

Predvolene overí 5 kontrolných otázok pre každý model, každú trikrát.
Prepínačom --all-questions sa spustí všetkých 10 otázok. Test vyžaduje
bežiacu Ollamu so stiahnutým bge-m3 a generatívnymi modelmi; bez nich
zlyhá s konkrétnym pull príkazom.

Použitie v Dockeri:
    docker compose exec rag-app python test_rag.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))

import numpy as np

from rag import config
from rag.chat_store import BENCHMARK_FIELDS, EXPORT_FIELDS, ChatStore, ChatStoreError
from rag.chunking import chunk_ontology_records, chunk_pdf_pages
from rag.embeddings import OllamaEmbedder
from rag.llm import (
    ModelNotAvailableError,
    OllamaError,
    OllamaUnavailableError,
    ensure_only_generative_model,
    generate_answer,
    list_available_models,
    model_matches,
    unload_model,
)
from rag.ontology_loader import (
    OntologyLoadError,
    build_ontology_knowledge,
    load_ontology_records,
    ontology_summary,
)
from rag.pdf_loader import load_pdf_pages
from rag.prompts import build_prompt
from rag.retrieval import (
    RAGRetriever,
    build_vector_index,
    compute_corpus_fingerprint,
    find_focus_entity,
)
from rag.vector_store import VectorStore


@dataclass
class TestState:
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def check(self, condition: bool, message: str) -> bool:
        if condition:
            print(f"  [OK] {message}")
            return True
        print(f"  [FAIL] {message}")
        self.failures.append(message)
        return False


def _normalize_answer(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _answer_has_all(answer: str, groups: Sequence[Sequence[str]]) -> bool:
    normalized = _normalize_answer(answer)
    return all(any(term.casefold() in normalized for term in group) for group in groups)


@dataclass(frozen=True)
class TestQuestion:
    text: str
    expected_groups: tuple[tuple[str, ...], ...]
    note: str

    def passes(self, answer: str) -> bool:
        return _answer_has_all(answer, self.expected_groups)


TEST_QUESTIONS: tuple[TestQuestion, ...] = (
    TestQuestion(
        "Ktorý server má najvyššiu explicitnú hodnotu memoryGB?",
        (("compute01",),),
        "compute01 = 512 GB; ExtremeMemoryServer (stačí správna entita)",
    ),
    TestQuestion(
        "Ktoré servery sú vo VirtualCluster?",
        (("production_vm01",), ("test_vm01",), ("development_vm01",)),
        "production_vm01, test_vm01, development_vm01",
    ),
    TestQuestion(
        "Ktorý server je explicitne v BranchOffice?",
        (("edge01",),),
        "edge01",
    ),
    TestQuestion(
        "Kto spravuje blade01?",
        (("finance_department", "finance department"),),
        "finance_department; inverzne manages",
    ),
    TestQuestion(
        "Ktorý server hostuje poštu a autentifikáciu?",
        (("management01",),),
        "management01 hostuje company_mail a company_authentication (stačí server)",
    ),
    TestQuestion(
        "Ktorý server používajú ostatné servery na zálohovanie?",
        (("storage01",),),
        "storage01; deväť vzťahov usesBackupServer",
    ),
    TestQuestion(
        "Akú kategóriu má server s 8 GB?",
        (("smallmemoryserver",),),
        "SmallMemoryServer, nie TinyMemoryServer",
    ),
    TestQuestion(
        "Je možné odvodiť management01 connectedTo rack01?",
        (("ano", "yes", "mozne", "mozno"),),
        "Áno, zo symetrie connectedTo (stačí kladná odpoveď)",
    ),
    TestQuestion(
        "Je dependsOn automaticky tranzitívna?",
        (("nie", "no", "nema", "neplati", "not"), ("tranzit", "transit")),
        "Nie; tranzitivita nie je deklarovaná",
    ),
    TestQuestion(
        "Je možné zaradiť ten istý server do PhysicalServer aj VirtualServer?",
        (("nie", "no", "nemozno", "not"),),
        "Nie; triedy sú disjunktné (stačí záporná odpoveď)",
    ),
)


def _default_dirs() -> tuple[Path, Path, Path, Path]:
    pdf_dir = Path(config.PDF_DIR)
    if not pdf_dir.exists():
        pdf_dir = ROOT / "PDFs"
    owl_path = Path(config.OWL_PATH)
    if not owl_path.exists():
        owl_path = ROOT / "company_server.owl"

    candidate = Path(config.SQLITE_PATH).parent
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        test_dir = candidate
    except OSError:
        test_dir = ROOT / "test_artifacts"
    return pdf_dir, owl_path, test_dir / "test_rag.db", test_dir / "test_vector_store"


def _clean(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink(missing_ok=True)
    for suffix in ("-wal", "-shm"):
        candidate = Path(str(path) + suffix)
        if candidate.exists():
            candidate.unlink(missing_ok=True)


def _print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78, flush=True)


def _test_pdfs(pdf_dir: Path, state: TestState) -> list:
    _print_header("1) PDF dokumenty")
    state.check(pdf_dir.exists(), f"PDF priečinok existuje: {pdf_dir}")
    if not pdf_dir.exists():
        return []
    expected = {
        "01_prehlad_ontologie.pdf",
        "02_hierarchia_tried.pdf",
        "03_objektove_vlastnosti.pdf",
        "04_datove_vlastnosti.pdf",
        "05_katalog_obmedzeni.pdf",
        "06_pamatove_kategorie.pdf",
        "07_katalog_serverov.pdf",
        "08_oddelenia_a_sluzby.pdf",
        "09_disjunktnost_a_modelovanie.pdf",
        "10_kontrola_a_otazky.pdf",
    }
    present = {path.name for path in pdf_dir.glob("*.pdf")}
    state.check(expected.issubset(present), "Všetkých 10 očakávaných PDF je prítomných.")
    pages, warnings = load_pdf_pages(pdf_dir)
    state.warnings.extend(warnings)
    for warning in warnings:
        print(f"  [WARN] {warning}")
    state.check(len(pages) >= 10, f"Načítaných strán: {len(pages)} (očakávané aspoň 10).")
    state.check(all(page.text.strip() for page in pages), "Každá načítaná strana má neprázdny text.")
    loaded_files = {page.source_name for page in pages}
    state.check(
        expected.issubset(loaded_files),
        f"Text sa načítal z {len(loaded_files)}/10 PDF súborov.",
    )
    chunks = chunk_pdf_pages(pages)
    state.check(len(chunks) > 20, f"PDF chunkov: {len(chunks)}.")
    if chunks:
        lengths = [len(chunk.text) for chunk in chunks]
        state.check(
            max(lengths) <= 1100,
            f"Maximálna dĺžka PDF chunku: {max(lengths)} znakov.",
        )
        state.check(
            sum(1 for length in lengths if 600 <= length <= 1000) >= len(chunks) // 2,
            "Väčšina PDF chunkov má približne 600–1000 znakov.",
        )

    # Poškodené PDF sa má preskočiť s varovaním, nie zhodiť celú indexáciu.
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        (temp_path / "pokazene.pdf").write_bytes(b"toto nie je PDF")
        first_pdf = next(pdf_dir.glob("*.pdf"), None)
        if first_pdf:
            shutil.copy(first_pdf, temp_path / first_pdf.name)
        bad_pages, bad_warnings = load_pdf_pages(temp_path)
        state.check(bool(bad_warnings), "Poškodené PDF vyprodukovalo varovanie.")
        state.check(len(bad_pages) > 0, "Poškodené PDF nezabránilo načítaniu platného PDF.")
    return pages


def _test_ontology(owl_path: Path, state: TestState):
    _print_header("2) OWL ontológia")
    state.check(owl_path.exists(), f"OWL súbor existuje: {owl_path}")
    if not owl_path.exists():
        return None, None
    try:
        knowledge = build_ontology_knowledge(owl_path)
    except OntologyLoadError as exc:
        state.check(False, f"OWL sa načítal: {exc}")
        return None, None
    summary = ontology_summary(knowledge)
    state.check(summary["classes"] == 36, f"Pomenované triedy: {summary['classes']} (36).")
    state.check(
        summary["object_properties"] == 10,
        f"Objektové vlastnosti: {summary['object_properties']} (10).",
    )
    state.check(
        summary["data_properties"] == 2,
        f"Dátové vlastnosti: {summary['data_properties']} (2).",
    )
    state.check(
        summary["individuals"] == 20,
        f"Pomenované inštancie: {summary['individuals']} (20).",
    )
    state.check(
        summary["restrictions"] == 77,
        f"Uzly owl:Restriction: {summary['restrictions']} (77).",
    )
    state.check(len(knowledge.server_names) == 10, "Identifikovaných 10 serverov.")
    state.check(len(knowledge.memory_bands) == 8, "Identifikovaných 8 pamäťových tried.")
    state.check(
        knowledge.server_memory.get("compute01") == 512,
        "compute01 má memoryGB = 512.",
    )
    state.check(
        knowledge.memory_band_for(8) is not None
        and knowledge.memory_band_for(8).class_name == "SmallMemoryServer",
        "8 GB patrí do SmallMemoryServer.",
    )
    state.check(
        knowledge.server_managers.get("blade01") == ["finance_department"],
        "blade01 je spravovaný finance_department.",
    )
    state.check(
        set(knowledge.server_location[name] for name in ("production_vm01", "test_vm01", "development_vm01"))
        == {"VirtualCluster"},
        "Tri VM servery majú location VirtualCluster.",
    )
    state.check(
        any(
            left == "PhysicalServer" and right == "VirtualServer"
            for left, right in knowledge.direct_disjoint
        ),
        "PhysicalServer a VirtualServer sú disjunktné.",
    )
    state.check(
        knowledge.object_properties["dependsOn"].get("transitive") is False,
        "dependsOn nie je deklarovaná ako tranzitívna.",
    )
    state.check(
        knowledge.object_properties["connectedTo"].get("symmetric") is True,
        "connectedTo je symetrická.",
    )

    records, knowledge2 = load_ontology_records(owl_path)
    state.check(len(records) > 100, f"Vytvorené ontologické záznamy: {len(records)}.")
    record_types = {record.record_type for record in records}
    state.check(
        {"instancia", "trieda", "vlastnost", "obmedzenie", "definicia"}.issubset(record_types),
        f"Typy ontologických záznamov: {sorted(record_types)}.",
    )
    state.check(
        all(record.iri and record.source_name == "company_server.owl" for record in records),
        "Každý ontologický záznam má IRI a zdroj company_server.owl.",
    )
    ontology_chunks = chunk_ontology_records(records)
    state.check(len(ontology_chunks) >= len(records), "Ontologické záznamy boli nachunkované.")

    with tempfile.NamedTemporaryFile("w", suffix=".owl", delete=False) as handle:
        handle.write("<rdf:RDF><toto nie je OWL")
        bad_owl = Path(handle.name)
    try:
        try:
            build_ontology_knowledge(bad_owl)
        except OntologyLoadError:
            state.check(True, "Neplatný OWL vyhodil OntologyLoadError.")
        else:
            state.check(False, "Neplatný OWL nevyhodil OntologyLoadError.")
    finally:
        bad_owl.unlink(missing_ok=True)
    return knowledge2, records


def _test_embeddings(embedder: OllamaEmbedder, state: TestState) -> bool:
    _print_header("3) Embeddingy bge-m3")
    try:
        matrix = embedder.embed_texts(
            [
                "firemný server rack01",
                "company server ontology",
                "Kto spravuje blade01?",
            ]
        )
    except Exception as exc:
        state.check(False, f"Embeddingy sa vytvorili: {exc}")
        print(f"  [HINT] Stiahnite model: {config.pull_command(config.EMBEDDING_MODEL)}")
        return False
    state.check(matrix.shape[0] == 3, f"Počet embeddingov: {matrix.shape[0]}.")
    state.check(matrix.shape[1] > 0, f"Dimenzia embeddingu: {matrix.shape[1]}.")
    norms = np.linalg.norm(matrix, axis=1)
    state.check(
        np.allclose(norms, 1.0, atol=1e-4),
        f"Embeddingy sú normalizované (normy {norms.round(4).tolist()}).",
    )
    query = embedder.embed_query("Kto spravuje blade01?")
    state.check(query.shape[0] == matrix.shape[1], "Dotaz má rovnakú dimenziu.")
    return True


def _test_index(
    embedder: OllamaEmbedder,
    vector_store: VectorStore,
    pdf_dir: Path,
    owl_path: Path,
    knowledge,
    state: TestState,
):
    _print_header("4) Vektorový index a vyhľadávanie")
    try:
        fingerprint = compute_corpus_fingerprint(pdf_dir, owl_path, embedder.model)
        state.check(bool(fingerprint), "Vypočítaný fingerprint vstupov.")
        result, _ = build_vector_index(
            embedder,
            vector_store,
            pdf_dir=pdf_dir,
            owl_path=owl_path,
            force=True,
        )
    except Exception as exc:
        state.check(False, f"Index sa vytvoril: {exc}")
        return None
    state.check(result.chunk_count > 150, f"Počet úryvkov v indexe: {result.chunk_count}.")
    state.check(result.pdf_count == 10, f"Počet PDF zdrojov v indexe: {result.pdf_count}.")
    state.check(result.ontology_chunks > 100, f"Počet OWL úryvkov: {result.ontology_chunks}.")
    status = vector_store.get_status(result.fingerprint)
    state.check(status["is_current"], "Index je aktuálny podľa fingerprintu.")
    state.check(int(status["count"]) == result.chunk_count, "Stav indexu súhlasí s počtom.")
    state.check(
        status.get("embedding_model") == embedder.model,
        f"Index použil embedding model {embedder.model}.",
    )

    # Druhé volenie bez force musí použiť existujúci index.
    again, _ = build_vector_index(
        embedder,
        vector_store,
        pdf_dir=pdf_dir,
        owl_path=owl_path,
        force=False,
    )
    state.check(again.chunk_count == result.chunk_count, "Opakované použitie indexu nespadlo.")
    state.check(again.built_at == result.built_at, "Nezmenené PDF/OWL nespustili nové indexovanie.")

    retriever = RAGRetriever(embedder, vector_store, knowledge)
    retrieval = retriever.retrieve("Kto spravuje blade01?", history=[], top_k=6)
    state.check(len(retrieval.chunks) >= 4, f"Vyhľadaných úryvkov: {len(retrieval.chunks)}.")
    state.check(
        any(
            chunk.entity_id == "blade01" or "blade01" in chunk.text.casefold()
            for chunk in retrieval.chunks
        ),
        "Vyhľadávanie pre 'Kto spravuje blade01?' našlo blade01.",
    )
    state.check(
        "finance_department" in retrieval.hints.casefold(),
        "Štruktúrované fakty obsahujú finance_department.",
    )

    # Nadväzná otázka: „ho“ musí odkázať na blade01 z histórie.
    history = [
        {"role": "user", "content": "Kto spravuje blade01?"},
        {"role": "assistant", "content": "blade01 spravuje finance_department."},
    ]
    followup, is_followup = find_focus_entity(
        "Kto ho spravuje?", history, knowledge
    )
    state.check(is_followup, "Otázka 'Kto ho spravuje?' je rozpoznaná ako nadväzná.")
    state.check(followup == "blade01", f"Zámeno 'ho' sa priradilo entite: {followup}.")
    follow_retrieval = retriever.retrieve("Kto ho spravuje?", history=history, top_k=6)
    state.check(
        any(chunk.entity_id == "blade01" for chunk in follow_retrieval.chunks),
        "Nadväzné vyhľadávanie obsahuje zdroj blade01.",
    )
    state.check(
        "finance_department" in follow_retrieval.hints.casefold(),
        "Nadväzné fakty obsahujú správcu finance_department.",
    )

    # Kontrola rozpočtu promptu.
    for context_tokens in (2048, 4096, 8192):
        bundle = build_prompt(
            "Kto spravuje blade01?",
            retrieval.chunks,
            history,
            retrieval.hints,
            context_tokens,
        )
        budget = (
            context_tokens
            - config.max_output_tokens(context_tokens)
            - config.PROMPT_SAFETY_TOKENS
        )
        state.check(
            bundle.estimated_prompt_tokens <= budget,
            f"Prompt pre kontext {context_tokens} sa zmestil "
            f"({bundle.estimated_prompt_tokens} <= {budget} odhadovaných tokenov).",
        )
    return retriever


def _test_chat_store(test_dir: Path, state: TestState) -> bool:
    _print_header("5) SQLite história a benchmark")
    unit_db = test_dir / "unit_chat_store.db"
    _clean(unit_db)
    try:
        store = ChatStore(unit_db)
    except ChatStoreError as exc:
        state.check(False, f"SQLite sa otvorila: {exc}")
        return False
    state.check(True, "SQLite databáza sa vytvorila.")
    conversation_id = store.create_conversation(model="qwen3:4b", title=None)
    state.check(conversation_id > 0, "Vytvorená konverzácia.")
    user_id = store.add_message(conversation_id, "user", "Kto spravuje blade01?")
    assistant_id = store.add_message(
        conversation_id, "assistant", "blade01 spravuje finance_department.", "qwen3:4b"
    )
    state.check(user_id > 0 and assistant_id > 0, "Uložené správy používateľa a asistenta.")
    history = store.get_history(conversation_id, limit=8, exclude_message_id=assistant_id)
    state.check(len(history) == 1 and history[0]["role"] == "user", "Načítaná história.")
    state.check(
        store.get_history(conversation_id, limit=8)[0]["content"].startswith("Kto spravuje"),
        "História je zoradená chronologicky.",
    )
    store.set_title_from_question_if_default(conversation_id, "Kto spravuje blade01?")
    state.check(
        (store.get_conversation(conversation_id) or {}).get("title") == "Kto spravuje blade01?",
        "Názov konverzácie sa nastavil z prvej otázky.",
    )

    benchmark_id = store.save_benchmark(
        conversation_id=conversation_id,
        message_id=assistant_id,
        model="qwen3:4b",
        context_tokens=4096,
        retrieved_chunks=6,
        retrieval_time_seconds=0.1,
        llm_time_seconds=2.0,
        load_duration_seconds=1.0,
        prompt_eval_duration_seconds=0.2,
        eval_duration_seconds=0.8,
        total_duration_seconds=2.0,
        total_app_time_seconds=2.2,
        prompt_eval_count=100,
        eval_count=20,
        tokens_per_second=25.0,
    )
    state.check(benchmark_id > 0, "Benchmark sa uložil.")
    benchmark = store.get_benchmark(assistant_id)
    state.check(benchmark is not None and benchmark["model"] == "qwen3:4b", "Benchmark sa načítal.")
    state.check(
        benchmark is not None and benchmark.get("llm_time_seconds") == 2.0,
        "Vlastný llm_time sa uložil.",
    )
    dummy_chunk = SimpleNamespace(
        source_type="ontology",
        source_name="company_server.owl",
        page_number=None,
        entity_id="blade01",
        text="blade01 je spravovaný finance_department.",
        score=0.9,
        record_type="instancia",
        iri="https://example.org/company-server#blade01",
    )
    store.save_retrieved_chunks(assistant_id, [dummy_chunk])
    saved_chunks = store.get_retrieved_chunks(assistant_id)
    state.check(
        len(saved_chunks) == 1 and saved_chunks[0]["entity_id"] == "blade01",
        "Použité úryvky sa uložili a načítali.",
    )
    rows = store.get_benchmark_rows()
    state.check(len(rows) == 1 and rows[0]["question"] and rows[0]["answer"], "Join otázky a odpovede.")
    required = set(BENCHMARK_FIELDS).union({"question", "answer"})
    exported = store.export_rows(rows)
    state.check(required.issubset(exported[0].keys()), "Export obsahuje všetky polia benchmarku.")
    csv_text = store.benchmark_csv(rows)
    json_text = store.benchmark_json(rows)
    state.check(csv_text.splitlines()[0].split(",") == EXPORT_FIELDS, "CSV hlavička je správna.")
    parsed = json.loads(json_text)
    state.check(len(parsed) == 1 and parsed[0]["answer"], "JSON export je platný.")
    state.check(
        store.get_comparison_summary(rows)[0]["measurement_count"] == 1,
        "Súhrn porovnania obsahuje meranie.",
    )
    # Chybová cesta: nepoužiteľný adresár.
    try:
        ChatStore("/proc/rag-test-nedostupne/db.sqlite")
    except ChatStoreError:
        state.check(True, "Neotvoriteľná SQLite cesta vyhodila ChatStoreError.")
    else:
        state.check(False, "Neotvoriteľná SQLite cesta nevyhodila chybu.")
    return True


def _test_llm_models(
    *,
    state: TestState,
    retriever: RAGRetriever,
    knowledge,
    benchmark_store: ChatStore,
    ollama_url: str,
    models: list[str],
    questions: list[TestQuestion],
    runs: int,
    context_tokens: int,
    top_k: int,
    skip_llm: bool,
) -> dict[str, dict]:
    _print_header("6) Odpovede generatívnych modelov")
    if skip_llm:
        print("  [SKIP] --skip-llm: generovanie sa preskočilo.")
        return {}

    try:
        available = list_available_models(ollama_url)
    except OllamaUnavailableError as exc:
        state.check(False, f"Ollama je dostupná: {exc}")
        return {}
    state.check(True, f"Ollama je dostupná: {ollama_url}")

    stats: dict[str, dict] = {}
    previous_model: str | None = None
    for model in models:
        _print_header(f"Model {model}")
        if not any(model_matches(name, model) for name in available):
            state.check(
                False,
                f"Model {model} je stiahnutý. Stiahnite ho: {config.pull_command(model)}",
            )
            stats[model] = {
                "available": False,
                "passed_questions": set(),
                "runs": 0,
                "stored_runs": 0,
                "failed_runs": 0,
            }
            continue

        try:
            unloaded = ensure_only_generative_model(
                model,
                base_url=ollama_url,
                generation_models=models,
            )
            if unloaded:
                print(f"  [INFO] Uvoľnené predchádzajúce modely: {', '.join(unloaded)}")
            print("  [WARMUP] Zahrievacia otázka (neukladá sa do benchmarku)…", flush=True)
            warm_started = time.perf_counter()
            warm_response = generate_answer(
                model,
                [
                    {
                        "role": "user",
                        "content": "Zahrievacia otázka: odpovedz jedným slovom: pripravený.",
                    }
                ],
                context_tokens,
                base_url=ollama_url,
            )
            warm_time = time.perf_counter() - warm_started
            print(f"  [WARMUP] hotová za {warm_time:.3f} s: {warm_response.content[:80]!r}")
        except Exception as exc:
            state.check(False, f"Zahrievanie modelu {model}: {exc}")
            stats[model] = {
                "available": True,
                "passed_questions": set(),
                "runs": 0,
                "stored_runs": 0,
                "failed_runs": 0,
            }
            continue

        passed_questions: set[str] = set()
        run_count = 0
        stored_runs = 0
        failed_runs = 0
        benchmark_before = len(benchmark_store.get_benchmark_rows())
        for question in questions:
            for run_index in range(1, runs + 1):
                run_count += 1
                started = time.perf_counter()
                try:
                    conversation_id = benchmark_store.create_conversation(
                        model=model, title=f"test {model} {question.text[:45]}"
                    )
                    benchmark_store.add_message(
                        conversation_id, "user", question.text
                    )
                    retrieval_started = time.perf_counter()
                    retrieval = retriever.retrieve(
                        question.text, history=[], top_k=top_k
                    )
                    retrieval_time = time.perf_counter() - retrieval_started
                    if not retrieval.chunks:
                        raise RuntimeError("Nenašli sa relevantné úryvky.")
                    prompt = build_prompt(
                        question.text,
                        retrieval.chunks,
                        [],
                        retrieval.hints,
                        context_tokens,
                    )
                    llm_started = time.perf_counter()
                    response = generate_answer(
                        model,
                        prompt.messages,
                        context_tokens,
                        base_url=ollama_url,
                    )
                    llm_time = time.perf_counter() - llm_started
                    assistant_id = benchmark_store.add_message(
                        conversation_id, "assistant", response.content, model=model
                    )
                    benchmark_store.save_retrieved_chunks(
                        assistant_id, prompt.included_chunks
                    )
                    total_app_time = time.perf_counter() - started
                    total_duration = (
                        response.total_duration_seconds
                        if response.total_duration_seconds is not None
                        else round(llm_time, 3)
                    )
                    benchmark_store.save_benchmark(
                        conversation_id=conversation_id,
                        message_id=assistant_id,
                        model=model,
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
                    stored_runs += 1
                    passed = question.passes(response.content)
                    if passed:
                        passed_questions.add(question.text)
                    else:
                        failed_runs += 1
                    speed = (
                        f"{response.tokens_per_second:.2f} tok/s"
                        if response.tokens_per_second is not None
                        else "—"
                    )
                    print(
                        f"  [{'PASS' if passed else 'FAIL'}] q={question.text[:44]!r} "
                        f"run={run_index}/{runs} total={total_app_time:.3f}s "
                        f"gen={llm_time:.3f}s {speed}"
                    )
                    if not passed:
                        print(f"         odpoveď: {response.content[:240]!r}")
                except (ModelNotAvailableError, OllamaUnavailableError) as exc:
                    failed_runs += 1
                    print(f"  [FAIL] q={question.text[:44]!r}: {exc}")
                    state.failures.append(f"{model}: {exc}")
                except Exception as exc:
                    failed_runs += 1
                    print(f"  [FAIL] q={question.text[:44]!r}: {exc}")
                    state.failures.append(f"{model}: {exc}")
        benchmark_after = len(benchmark_store.get_benchmark_rows())
        added = benchmark_after - benchmark_before
        state.check(
            added == stored_runs,
            f"Model {model}: počet uložených meraní {added} zodpovedá "
            f"úspešne dokončeným behom {stored_runs}.",
        )
        if stored_runs != run_count:
            state.check(
                False,
                f"Model {model}: {run_count - stored_runs} behov sa nedokončilo.",
            )
        if runs < 3:
            state.warnings.append(
                f"Model {model}: runs={runs} (<3), nejde o plnohodnotný fair benchmark."
            )
        min_required = min(5, len(questions))
        state.check(
            len(passed_questions) >= min_required,
            f"Model {model}: správne zodpovedané otázky "
            f"{len(passed_questions)}/{len(questions)} (minimum {min_required}).",
        )
        stats[model] = {
            "available": True,
            "passed_questions": passed_questions,
            "runs": run_count,
            "stored_runs": stored_runs,
            "failed_runs": failed_runs,
        }
        previous_model = model

    # Uvoľni posledný model, aby test nenechal generatívny model v pamäti.
    if previous_model:
        try:
            unload_model(previous_model, ollama_url)
            print(f"\n  [INFO] Posledný model {previous_model} bol uvoľnený.")
        except OllamaError as exc:
            print(f"  [WARN] Posledný model sa nepodarilo uvoľniť: {exc}")
            state.warnings.append(str(exc))
    return stats


def _print_benchmark_summary(store: ChatStore, state: TestState, stats: dict[str, dict]) -> None:
    _print_header("7) Súhrn benchmarku")
    rows = store.get_benchmark_rows()
    if not rows:
        print("  Žiadne uložené benchmarky.")
        return
    summary = store.get_comparison_summary(rows)
    print(
        f"  {'Model':<34} {'Kontext':>8} {'Úryvky':>7} {'Merania':>8} "
        f"{'Otázky':>7} {'Ø celk.':>9} {'Ø gen.':>8} {'Ø tok/s':>8}"
    )
    for item in summary:
        print(
            f"  {item['model']:<34} {item['context_tokens']:>8} "
            f"{item['retrieved_chunks']:>7} {item['measurement_count']:>8} "
            f"{item['question_count']:>7} "
            f"{item['avg_total_duration_seconds'] or 0:>9.3f} "
            f"{item['avg_eval_duration_seconds'] or 0:>8.3f} "
            f"{item['avg_tokens_per_second'] or 0:>8.2f}"
        )
    if stats:
        print("\n  Kontrola správnosti odpovedí:")
        for model, data in stats.items():
            if not data.get("available"):
                print(f"  - {model}: model nebol dostupný")
                continue
            passed = len(data["passed_questions"])
            print(
                f"  - {model}: {passed} správne otázok, "
                f"{data['runs']} behov, {data['failed_runs']} neúspešných behov"
            )
    test_dir = store.db_path.parent
    csv_path = test_dir / "benchmark_export_test.csv"
    json_path = test_dir / "benchmark_export_test.json"
    csv_path.write_text(store.benchmark_csv(rows), encoding="utf-8")
    json_path.write_text(store.benchmark_json(rows), encoding="utf-8")
    state.check(csv_path.exists() and csv_path.stat().st_size > 0, f"CSV export: {csv_path}")
    state.check(json_path.exists() and json_path.stat().st_size > 0, f"JSON export: {json_path}")
    try:
        parsed = json.loads(json_path.read_text(encoding="utf-8"))
        state.check(
            set(BENCHMARK_FIELDS).union({"question", "answer"}).issubset(parsed[0].keys()),
            "Export obsahuje všetky polia benchmarku, otázku a odpoveď.",
        )
    except Exception as exc:
        state.check(False, f"JSON export sa nedá parsovať: {exc}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    pdf_default, owl_default, db_default, vector_default = _default_dirs()
    parser = argparse.ArgumentParser(
        description="Test a benchmark lokálnej RAG aplikácie o ontológii serverov."
    )
    parser.add_argument("--pdf-dir", type=Path, default=pdf_default)
    parser.add_argument("--owl", type=Path, default=owl_default)
    parser.add_argument("--db", type=Path, default=db_default)
    parser.add_argument("--vector-dir", type=Path, default=vector_default)
    parser.add_argument("--ollama-url", default=config.OLLAMA_BASE_URL)
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(config.GENERATION_MODELS),
        help="Zoznam generatívnych modelov (predvolene všetky tri).",
    )
    parser.add_argument(
        "--questions",
        type=int,
        default=5,
        help="Počet kontrolných otázok z celkového zoznamu 10 (predvolene 5).",
    )
    parser.add_argument(
        "--all-questions",
        action="store_true",
        help="Použiť všetkých 10 kontrolných otázok.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Počet behov každej otázky pre každý model (predvolene 3).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Rýchly režim: 5 otázok a 1 beh (nie je fair benchmark).",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Preskočiť generovanie; otestovať PDF, OWL, embeddingy, index a SQLite.",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Nevymazávať existujúcu testovaciu DB/index pred testom.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.all_questions:
        args.questions = 10
    if args.quick:
        args.runs = 1
    args.questions = max(1, min(10, int(args.questions)))
    args.runs = max(1, int(args.runs))
    selected_questions = list(TEST_QUESTIONS[: args.questions])

    state = TestState()
    print("Lokálny RAG test")
    print(f"  PDF: {args.pdf_dir}")
    print(f"  OWL: {args.owl}")
    print(f"  SQLite: {args.db}")
    print(f"  Vektorový index: {args.vector_dir}")
    print(f"  Ollama: {args.ollama_url}")
    print(f"  Modely: {', '.join(args.models)}")
    print(f"  Otázky: {len(selected_questions)}, behy/otázku: {args.runs}")
    if args.runs < 3:
        print("  [WARN] Menej ako 3 behy na otázku – výsledok nie je fair benchmark.")
        state.warnings.append("Menej ako 3 behy na otázku.")

    if not args.keep:
        _clean(args.db)
        _clean(args.vector_dir)
    args.db.parent.mkdir(parents=True, exist_ok=True)
    args.vector_dir.mkdir(parents=True, exist_ok=True)

    _test_pdfs(args.pdf_dir, state)
    knowledge, _records = _test_ontology(args.owl, state)
    if knowledge is None:
        print("\n[STOP] OWL sa nepodarilo načítať; ďalšie testy nemajú zmysel.")
        return 1

    embedder = OllamaEmbedder(
        model=config.EMBEDDING_MODEL,
        base_url=args.ollama_url,
    )
    embeddings_ok = _test_embeddings(embedder, state)
    retriever = None
    if embeddings_ok:
        vector_store = VectorStore(args.vector_dir)
        retriever = _test_index(
            embedder, vector_store, args.pdf_dir, args.owl, knowledge, state
        )
    _test_chat_store(args.db.parent, state)

    stats: dict[str, dict] = {}
    benchmark_store: ChatStore | None = None
    if retriever is not None:
        benchmark_store = ChatStore(args.db)
        available_models = []
        try:
            available_models = list_available_models(args.ollama_url)
        except OllamaError:
            pass
        for model in args.models:
            if not any(model_matches(name, model) for name in available_models):
                print(
                    f"\n  [HINT] Model {model} chýba. Stiahnite: "
                    f"{config.pull_command(model)}"
                )
        stats = _test_llm_models(
            state=state,
            retriever=retriever,
            knowledge=knowledge,
            benchmark_store=benchmark_store,
            ollama_url=args.ollama_url,
            models=args.models,
            questions=selected_questions,
            runs=args.runs,
            context_tokens=config.DEFAULT_CONTEXT_TOKENS,
            top_k=config.DEFAULT_TOP_K,
            skip_llm=args.skip_llm,
        )
        _print_benchmark_summary(benchmark_store, state, stats)
    elif not args.skip_llm:
        state.failures.append("Generovanie sa nespustilo, pretože embeddingy/index zlyhali.")

    _print_header("VÝSLEDOK TESTU")
    if state.warnings:
        print("Varovania:")
        for warning in state.warnings:
            print(f"  - {warning}")
    if state.failures:
        print(f"\nZLYHALO: {len(state.failures)} kontrol")
        for failure in state.failures:
            print(f"  - {failure}")
        print(
            "\nTip: overte, že Ollama beží a modely sú stiahnuté:\n"
            f"  docker compose exec ollama ollama pull {config.EMBEDDING_MODEL}\n"
            f"  docker compose exec ollama ollama pull qwen3:4b\n"
            f"  docker compose exec ollama ollama pull gemma3:4b\n"
            f"  docker compose exec ollama ollama pull llama3.1:8b-instruct-q4_K_M"
        )
        return 1
    print("VŠETKY KONTROLY PREŠLI.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
