#!/usr/bin/env python3
"""Generovanie technickej dokumentácie k projektu lokálneho RAG.

Použitie:
    python3 -m venv /tmp/ragdocs-venv
    /tmp/ragdocs-venv/bin/pip install reportlab matplotlib pypdf
    /tmp/ragdocs-venv/bin/python docs/generate_docs.py

Skript je read-only voči zdrojovým dátam projektu. Zapisuje iba do
adresára docs/ (PDF, grafy a pomocné obrázky).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import textwrap
from collections import defaultdict
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CHART_DIR = DOCS / "grafy"
BENCH_ROOT = ROOT / "benchmark_results"

OUT_PDF = DOCS / "Dokumentacia_RAG.pdf"
UI_SCREENSHOT_CHAT = DOCS / "Používateľské rozhranie.png"
UI_SCREENSHOT_COMPARE = DOCS / "Používateľské rozhranie 1.png"
UI_SCREENSHOT_WIDTH_CM = 13.5

FONT_REGULAR = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FONT_BOLD = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
FONT_OBLIQUE = FONT_REGULAR
FONT_BOLD_OBLIQUE = FONT_BOLD
FONT_MONO = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")

NAVY = colors.HexColor("#18324B")
BLUE = colors.HexColor("#2B5F86")
TEAL = colors.HexColor("#2A7F7A")
LIGHT_BLUE = colors.HexColor("#EAF1F7")
LIGHT_GREY = colors.HexColor("#F4F6F8")
MID_GREY = colors.HexColor("#6B7785")
DARK = colors.HexColor("#1F2933")
WHITE = colors.white

MODEL_LABELS = {
    "qwen3:4b": "Qwen3 4B",
    "gemma3:4b": "Gemma3 4B",
    "llama3.1:8b-instruct-q4_K_M": "Llama 3.1 8B Instruct Q4_K_M",
}

# Reálne údaje z read-only čítania /app/data/test_rag.db.
# Ide o 10 kontrolných otázok x 1 beh x 3 modely, kontext 4096, top-k 6.
TEST_SUMMARY = [
    {
        "model": "qwen3:4b",
        "auto": "10/10",
        "manual": "10/10",
        "avg_total": 59.597,
        "median_total": 49.678,
        "tps": 13.92,
        "input": 1639.7,
        "output": 672.0,
        "note": "Všetky odpovede vecne zodpovedali očakávaniu.",
    },
    {
        "model": "gemma3:4b",
        "auto": "9/10",
        "manual": "9/10",
        "avg_total": 12.779,
        "median_total": 11.899,
        "tps": 17.44,
        "input": 1355.9,
        "output": 48.0,
        "note": "q10 bez podkladu; q6 a q9 začali falošným odmietnutím, potom doplnili správny fakt.",
    },
    {
        "model": "llama3.1:8b-instruct-q4_K_M",
        "auto": "10/10",
        "manual": "9/10",
        "avg_total": 20.195,
        "median_total": 19.629,
        "tps": 10.12,
        "input": 1339.4,
        "output": 46.2,
        "note": "q10 je vecne protirečivá; q5 uvádza iba mail, nie autentifikáciu.",
    },
]

# Automatické vyhodnotenie test_rag.py (keyword checker).
TEST_QUESTIONS = [
    ("1", "Ktorý server má najvyššiu explicitnú hodnotu memoryGB?", "compute01", "Áno", "Áno", "Áno"),
    ("2", "Ktoré servery sú vo VirtualCluster?", "production_vm01, test_vm01, development_vm01", "Áno", "Áno", "Áno"),
    ("3", "Ktorý server je explicitne v BranchOffice?", "edge01", "Áno", "Áno", "Áno"),
    ("4", "Kto spravuje blade01?", "finance_department", "Áno", "Áno", "Áno"),
    ("5", "Ktorý server hostuje poštu a autentifikáciu?", "management01", "Áno", "Áno", "Áno"),
    ("6", "Ktorý server používajú ostatné servery na zálohovanie?", "storage01", "Áno", "Áno", "Áno"),
    ("7", "Akú kategóriu má server s 8 GB?", "SmallMemoryServer", "Áno", "Áno", "Áno"),
    ("8", "Je možné odvodiť management01 connectedTo rack01?", "Áno, zo symetrie", "Áno", "Áno", "Áno"),
    ("9", "Je dependsOn automaticky tranzitívna?", "Nie", "Áno", "Áno", "Áno"),
    ("10", "Je možné zaradiť ten istý server do PhysicalServer aj VirtualServer?", "Nie, triedy sú disjunktné", "Áno", "Nie", "Áno"),
]


def ensure_fonts() -> None:
    for font_file in (FONT_REGULAR, FONT_BOLD, FONT_OBLIQUE, FONT_BOLD_OBLIQUE, FONT_MONO):
        if not font_file.exists():
            raise FileNotFoundError(f"Chýba font s podporou slovenčiny: {font_file}")
    pdfmetrics.registerFont(TTFont("DejaVuSans", str(FONT_REGULAR)))
    pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(FONT_BOLD)))
    pdfmetrics.registerFont(TTFont("DejaVuSans-Oblique", str(FONT_OBLIQUE)))
    pdfmetrics.registerFont(TTFont("DejaVuSans-BoldOblique", str(FONT_BOLD_OBLIQUE)))
    pdfmetrics.registerFont(TTFont("DejaVuSansMono", str(FONT_MONO)))
    pdfmetrics.registerFontFamily(
        "DejaVuSans",
        normal="DejaVuSans",
        bold="DejaVuSans-Bold",
        italic="DejaVuSans-Oblique",
        boldItalic="DejaVuSans-BoldOblique",
    )
    font_manager.fontManager.addfont(str(FONT_REGULAR))
    font_manager.fontManager.addfont(str(FONT_BOLD))
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


def num(value, default=None):
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def mean(values):
    vals = [v for v in values if v is not None]
    return statistics.fmean(vals) if vals else None


def median(values):
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None


def fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def pct(value):
    return "—" if value is None else f"{value * 100:.1f} %".replace(".", ",")


def display_model(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def load_complete_runs() -> list[tuple[Path, dict, list[dict]]]:
    runs = []
    for run_dir in sorted(BENCH_ROOT.glob("run_*")):
        csv_path = run_dir / "benchmark_results.csv"
        config_path = run_dir / "run_config.json"
        if not csv_path.exists() or not config_path.exists():
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
        except Exception:
            continue
        if len(rows) == 135 and config.get("status") == "completed":
            runs.append((run_dir, config, rows))
    return runs


def aggregate_benchmark(rows: list[dict], models: list[str]) -> dict:
    by_model: dict[str, list[dict]] = {m: [] for m in models}
    successes = []
    for row in rows:
        if str(row.get("success", "")).lower() != "true":
            continue
        successes.append(row)
        model = row.get("model", "")
        by_model.setdefault(model, []).append(row)

    model_stats = {}
    for model in models:
        items = by_model.get(model, [])
        model_stats[model] = {
            "rows": sum(1 for row in rows if row.get("model") == model),
            "success": len(items),
            "total_avg": mean([num(row.get("total_application_time_seconds")) for row in items]),
            "total_median": median([num(row.get("total_application_time_seconds")) for row in items]),
            "gen_avg": mean([num(row.get("answer_generation_time_seconds")) for row in items]),
            "gen_median": median([num(row.get("answer_generation_time_seconds")) for row in items]),
            "speed_avg": mean([num(row.get("generation_tokens_per_second")) for row in items]),
            "speed_median": median([num(row.get("generation_tokens_per_second")) for row in items]),
            "speed_min": min([num(row.get("generation_tokens_per_second")) for row in items if num(row.get("generation_tokens_per_second")) is not None], default=None),
            "speed_max": max([num(row.get("generation_tokens_per_second")) for row in items if num(row.get("generation_tokens_per_second")) is not None], default=None),
            "prompt_avg": mean([num(row.get("prompt_processing_time_seconds")) for row in items]),
            "input_avg": mean([num(row.get("input_tokens")) for row in items]),
            "output_avg": mean([num(row.get("output_tokens")) for row in items]),
            "fallback": sum(1 for row in items if str(row.get("qwen_fallback_used", "")).lower() == "true"),
            "context_over": sum(1 for row in items if str(row.get("context_window_exceeded", "")).lower() == "true"),
            "output_over": sum(1 for row in items if str(row.get("output_limit_exceeded", "")).lower() == "true"),
            "ps_size": mean([num(row.get("ollama_ps_size_gb")) for row in items]),
            "ps_vram": mean([num(row.get("ollama_ps_size_vram_gb")) for row in items]),
            "gpu_ratio": mean([num(row.get("gpu_offload_ratio")) for row in items]),
        }

    context_stats = []
    for context in (2048, 4096, 8192):
        items = [row for row in successes if int(num(row.get("context_window_tokens"), 0)) == context]
        context_stats.append(
            {
                "context": context,
                "n": len(items),
                "gen": mean([num(row.get("answer_generation_time_seconds")) for row in items]),
                "speed": mean([num(row.get("generation_tokens_per_second")) for row in items]),
                "prompt": mean([num(row.get("prompt_processing_time_seconds")) for row in items]),
                "total": mean([num(row.get("total_application_time_seconds")) for row in items]),
                "input": mean([num(row.get("input_tokens")) for row in items]),
                "context_over": sum(1 for row in items if str(row.get("context_window_exceeded", "")).lower() == "true"),
                "output_over": sum(1 for row in items if str(row.get("output_limit_exceeded", "")).lower() == "true"),
            }
        )

    chunk_stats = []
    for chunks in (4, 6, 8):
        items = [row for row in successes if int(num(row.get("retrieved_chunk_setting"), 0)) == chunks]
        chunk_stats.append(
            {
                "chunks": chunks,
                "n": len(items),
                "gen": mean([num(row.get("answer_generation_time_seconds")) for row in items]),
                "speed": mean([num(row.get("generation_tokens_per_second")) for row in items]),
                "retrieval": mean([num(row.get("retrieval_time_seconds")) for row in items]),
                "total": mean([num(row.get("total_application_time_seconds")) for row in items]),
                "input": mean([num(row.get("input_tokens")) for row in items]),
            }
        )

    combo = defaultdict(list)
    for row in successes:
        key = (
            row.get("model", ""),
            int(num(row.get("context_window_tokens"), 0)),
            int(num(row.get("retrieved_chunk_setting"), 0)),
        )
        combo[key].append(num(row.get("total_application_time_seconds")))
    combo_means = [(key, mean(values)) for key, values in combo.items()]
    fastest = min(combo_means, key=lambda item: item[1]) if combo_means else (("", 0, 0), None)
    slowest = max(combo_means, key=lambda item: item[1]) if combo_means else (("", 0, 0), None)

    per_model_context = {model: [] for model in models}
    for model in models:
        for context in (2048, 4096, 8192):
            items = [
                row
                for row in by_model.get(model, [])
                if int(num(row.get("context_window_tokens"), 0)) == context
            ]
            per_model_context[model].append(
                {
                    "context": context,
                    "total": mean([num(row.get("total_application_time_seconds")) for row in items]),
                    "speed": mean([num(row.get("generation_tokens_per_second")) for row in items]),
                }
            )

    per_model_chunks = {model: [] for model in models}
    for model in models:
        for chunks in (4, 6, 8):
            items = [
                row
                for row in by_model.get(model, [])
                if int(num(row.get("retrieved_chunk_setting"), 0)) == chunks
            ]
            per_model_chunks[model].append(
                {
                    "chunks": chunks,
                    "gen": mean([num(row.get("answer_generation_time_seconds")) for row in items]),
                }
            )

    return {
        "successes": successes,
        "model_stats": model_stats,
        "context_stats": context_stats,
        "chunk_stats": chunk_stats,
        "fastest": fastest,
        "slowest": slowest,
        "per_model_context": per_model_context,
        "per_model_chunks": per_model_chunks,
    }


def module_mean_by_model(rows: list[dict], model: str, metric: str) -> float | None:
    return mean(
        [
            num(row.get(metric))
            for row in rows
            if row.get("model") == model and str(row.get("success", "")).lower() == "true"
        ]
    )


def make_charts(agg: dict, models: list[str]) -> dict[str, Path]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    stats = agg["model_stats"]
    labels = [display_model(model) for model in models]
    colors_main = ["#2B5F86", "#2A7F7A", "#C47A2C"]

    # 1. Priemerný a mediánový celkový čas.
    fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=170)
    x = list(range(len(models)))
    width = 0.34
    avg_values = [stats[model]["total_avg"] or 0 for model in models]
    med_values = [stats[model]["total_median"] or 0 for model in models]
    bars1 = ax.bar([i - width / 2 for i in x], avg_values, width, label="Priemer", color="#2B5F86")
    bars2 = ax.bar([i + width / 2 for i in x], med_values, width, label="Medián", color="#9DB7CC")
    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + 0.8, f"{height:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Celkový čas aplikácie (s)", fontsize=9)
    ax.set_title("Priemerný a mediánový celkový čas podľa modelu", fontsize=11, pad=10)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    path1 = CHART_DIR / "01_cas_model.png"
    fig.savefig(path1, bbox_inches="tight")
    plt.close(fig)

    # 2. Rýchlosť generovania.
    fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=170)
    speed_avg = [stats[model]["speed_avg"] or 0 for model in models]
    speed_med = [stats[model]["speed_median"] or 0 for model in models]
    bars1 = ax.bar([i - width / 2 for i in x], speed_avg, width, label="Priemer", color="#2A7F7A")
    bars2 = ax.bar([i + width / 2 for i in x], speed_med, width, label="Medián", color="#A8CBC7")
    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + 0.25, f"{height:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Tokeny za sekundu", fontsize=9)
    ax.set_title("Rýchlosť generovania podľa modelu", fontsize=11, pad=10)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    path2 = CHART_DIR / "02_rychlost_model.png"
    fig.savefig(path2, bbox_inches="tight")
    plt.close(fig)

    # 3. Vplyv kontextu na celkový čas.
    fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=170)
    for index, model in enumerate(models):
        points = agg["per_model_context"].get(model, [])
        ax.plot(
            [str(item["context"]) for item in points],
            [item["total"] or 0 for item in points],
            marker="o",
            linewidth=2,
            color=colors_main[index],
            label=display_model(model),
        )
    ax.set_xlabel("Kontextové okno (tokeny)", fontsize=9)
    ax.set_ylabel("Priemerný celkový čas (s)", fontsize=9)
    ax.set_title("Vplyv kontextového okna na celkový čas", fontsize=11, pad=10)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path3 = CHART_DIR / "03_kontext_cas.png"
    fig.savefig(path3, bbox_inches="tight")
    plt.close(fig)

    # 4. Vplyv počtu chunkov na generovanie.
    fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=170)
    for index, model in enumerate(models):
        points = agg["per_model_chunks"].get(model, [])
        ax.plot(
            [str(item["chunks"]) for item in points],
            [item["gen"] or 0 for item in points],
            marker="o",
            linewidth=2,
            color=colors_main[index],
            label=display_model(model),
        )
    ax.set_xlabel("Počet vyhľadaných chunkov", fontsize=9)
    ax.set_ylabel("Priemerný čas generovania (s)", fontsize=9)
    ax.set_title("Vplyv počtu chunkov na čas generovania", fontsize=11, pad=10)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path4 = CHART_DIR / "04_chunky_generovanie.png"
    fig.savefig(path4, bbox_inches="tight")
    plt.close(fig)

    return {"cas": path1, "rychlost": path2, "kontext": path3, "chunky": path4}


def make_architecture_image(path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.2, 10.8), dpi=180)
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.95, 12.80)
    ax.axis("off")

    def box(x, y, w, h, title, body, fill="#EAF1F7", edge="#2B5F86"):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.025,rounding_size=0.10",
            linewidth=1.2,
            edgecolor=edge,
            facecolor=fill,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.19, title, ha="center", va="top", fontsize=8.5, weight="bold", color="#18324B")
        if body:
            ax.text(x + w / 2, y + h - 0.46, body, ha="center", va="top", fontsize=7.2, color="#1F2933", linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=1.2,
                color="#5B7083",
                shrinkA=1,
                shrinkB=2,
            )
        )

    box(0.25, 10.65, 4.4, 1.05, "PDFs/ (10 súborov)", "27 strán, 52 chunkov")
    box(5.35, 10.65, 4.4, 1.05, "company_server.owl", "36 tried, 20 inštancií, 77 restrictions")
    box(0.25, 8.95, 4.4, 1.05, "Extrakcia textu", "pypdf, čistenie po stranách")
    box(5.35, 8.95, 4.4, 1.05, "Čitateľné OWL záznamy", "rdflib, triedy, vlastnosti, inštancie")
    box(2.05, 7.25, 5.9, 1.05, "Embeddingy bge-m3", "Ollama, 1024 dimenzií, normalizácia")
    box(1.65, 5.55, 6.7, 1.05, "SQLite + numpy index", "212 chunkov: 52 PDF + 160 OWL")
    box(0.85, 3.85, 8.3, 1.05, "Retrieval", "embedding otázky, top-k + 4, prah 0,10, diverzifikácia, fokus entity")
    box(0.45, 2.15, 9.1, 1.05, "Prompt", "systém + história + OWL fakty + [S1]...[Sn] + otázka")
    box(0.85, 0.55, 8.3, 1.05, "Ollama /api/chat", "jeden model: qwen3:4b, gemma3:4b alebo llama3.1:8b")
    box(0.85, -0.70, 8.3, 0.90, "Odpoveď, zdroje, benchmark", "SQLite chat_db + Streamlit UI", fill="#F5EFE4", edge="#C47A2C")

    arrow(2.45, 10.65, 2.45, 10.0)
    arrow(7.55, 10.65, 7.55, 10.0)
    arrow(2.45, 8.95, 2.45, 8.30)
    arrow(7.55, 8.95, 7.55, 8.30)
    arrow(2.45, 8.95, 4.45, 8.30)
    arrow(7.55, 8.95, 5.55, 8.30)
    arrow(5.0, 8.30, 5.0, 8.30)
    arrow(5.0, 7.25, 5.0, 6.60)
    arrow(5.0, 5.55, 5.0, 4.90)
    arrow(5.0, 3.85, 5.0, 3.20)
    arrow(5.0, 2.15, 5.0, 1.60)
    arrow(5.0, 0.55, 5.0, 0.20)

    ax.text(5.0, 12.62, "Architektúra RAG aplikácie", ha="center", va="top", fontsize=11, weight="bold", color="#18324B")
    fig.tight_layout(pad=0.2)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def safe(text: str) -> str:
    return escape(str(text)).replace("\n", "<br/>")


def make_doc() -> BaseDocTemplate:
    ensure_fonts()
    doc = DocsDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
        title="Lokálny RAG nad ontológiou firemných serverov — Technická dokumentácia",
        author="Lukáš Skopár",
        subject="Technická dokumentácia k školskému zadaniu",
        creator="docs/generate_docs.py",
    )
    frame = Frame(
        doc.leftMargin,
        doc.bottomMargin,
        doc.width,
        doc.height,
        id="normal",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=page_decoration)])
    return doc


class DocsDocTemplate(BaseDocTemplate):
    """DocTemplate, ktorý dopĺňa položky do obsahu."""

    def afterFlowable(self, flowable):
        if not isinstance(flowable, Paragraph):
            return
        style = flowable.style.name
        text = flowable.getPlainText()
        if style == "H1":
            self.notify("TOCEntry", (0, text, self.page, None))
        elif style == "H2":
            self.notify("TOCEntry", (1, text, self.page, None))


def page_decoration(canvas, doc):
    canvas.saveState()
    if doc.page == 1:
        canvas.setFillColor(NAVY)
        canvas.rect(0, 0, 0.55 * cm, A4[1], fill=1, stroke=0)
        canvas.setFillColor(BLUE)
        canvas.rect(0.12 * cm, 0, 0.12 * cm, A4[1], fill=1, stroke=0)
        canvas.restoreState()
        return
    canvas.setStrokeColor(colors.HexColor("#DCE4EC"))
    canvas.setLineWidth(0.5)
    canvas.line(2.0 * cm, 1.55 * cm, A4[0] - 2.0 * cm, 1.55 * cm)
    canvas.setFont("DejaVuSans", 7.6)
    canvas.setFillColor(MID_GREY)
    canvas.drawString(2.0 * cm, 1.12 * cm, "Lokálny RAG nad ontológiou firemných serverov")
    canvas.drawRightString(A4[0] - 2.0 * cm, 1.12 * cm, f"Strana {doc.page}")
    canvas.restoreState()


def styles():
    body = ParagraphStyle(
        "Body",
        fontName="DejaVuSans",
        fontSize=9.5,
        leading=14.0,
        alignment=TA_LEFT,
        textColor=DARK,
        spaceAfter=6,
    )
    body_left = ParagraphStyle(
        "BodyLeft",
        parent=body,
        alignment=TA_LEFT,
    )
    h1 = ParagraphStyle(
        "H1",
        fontName="DejaVuSans-Bold",
        fontSize=18,
        leading=22,
        textColor=NAVY,
        spaceBefore=0,
        spaceAfter=10,
        keepWithNext=1,
    )
    h2 = ParagraphStyle(
        "H2",
        fontName="DejaVuSans-Bold",
        fontSize=12.5,
        leading=16,
        textColor=BLUE,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=1,
    )
    small = ParagraphStyle(
        "Small",
        fontName="DejaVuSans",
        fontSize=8.2,
        leading=11.2,
        textColor=DARK,
        spaceAfter=4,
    )
    caption = ParagraphStyle(
        "Caption",
        fontName="DejaVuSans-Oblique",
        fontSize=8.2,
        leading=10.5,
        alignment=TA_CENTER,
        textColor=MID_GREY,
        spaceBefore=3,
        spaceAfter=9,
    )
    shot_caption = ParagraphStyle(
        "ShotCaption",
        fontName="DejaVuSans-Oblique",
        fontSize=8.0,
        leading=10.0,
        alignment=TA_CENTER,
        textColor=MID_GREY,
        spaceBefore=2,
        spaceAfter=3,
    )
    table_cell = ParagraphStyle(
        "TableCell",
        fontName="DejaVuSans",
        fontSize=7.6,
        leading=9.6,
        textColor=DARK,
    )
    table_header = ParagraphStyle(
        "TableHeader",
        fontName="DejaVuSans-Bold",
        fontSize=7.5,
        leading=9.3,
        textColor=WHITE,
    )
    table_small = ParagraphStyle(
        "TableSmall",
        fontName="DejaVuSans",
        fontSize=7.0,
        leading=8.8,
        textColor=DARK,
    )
    code = ParagraphStyle(
        "Code",
        fontName="DejaVuSansMono",
        fontSize=7.1,
        leading=9.0,
        textColor=colors.HexColor("#1F2933"),
        backColor=LIGHT_GREY,
        borderColor=colors.HexColor("#DCE4EC"),
        borderWidth=0.5,
        borderPadding=6,
        spaceBefore=4,
        spaceAfter=8,
    )
    note = ParagraphStyle(
        "Note",
        fontName="DejaVuSans-Oblique",
        fontSize=8.5,
        leading=11.5,
        textColor=DARK,
        backColor=colors.HexColor("#FFF8E8"),
        borderColor=colors.HexColor("#E7C98A"),
        borderWidth=0.6,
        borderPadding=6,
        spaceBefore=6,
        spaceAfter=8,
    )
    cover_title = ParagraphStyle(
        "CoverTitle",
        fontName="DejaVuSans-Bold",
        fontSize=27,
        leading=33,
        textColor=NAVY,
        spaceAfter=10,
    )
    cover_sub = ParagraphStyle(
        "CoverSub",
        fontName="DejaVuSans",
        fontSize=13,
        leading=18,
        textColor=BLUE,
        spaceAfter=6,
    )
    cover_kicker = ParagraphStyle(
        "CoverKicker",
        fontName="DejaVuSans-Bold",
        fontSize=9,
        leading=12,
        textColor=TEAL,
        spaceAfter=14,
    )
    toc_h = ParagraphStyle(
        "TocH",
        fontName="DejaVuSans-Bold",
        fontSize=18,
        leading=22,
        textColor=NAVY,
        spaceAfter=12,
    )
    toc0 = ParagraphStyle(
        "TOC0",
        fontName="DejaVuSans-Bold",
        fontSize=9.6,
        leading=13,
        textColor=NAVY,
        spaceBefore=3,
        rightIndent=26,
    )
    toc1 = ParagraphStyle(
        "TOC1",
        fontName="DejaVuSans",
        fontSize=8.4,
        leading=11,
        textColor=DARK,
        leftIndent=14,
        firstLineIndent=-8,
        rightIndent=26,
    )
    return {
        "body": body,
        "body_left": body_left,
        "h1": h1,
        "h2": h2,
        "small": small,
        "caption": caption,
        "shot_caption": shot_caption,
        "table_cell": table_cell,
        "table_header": table_header,
        "table_small": table_small,
        "code": code,
        "note": note,
        "cover_title": cover_title,
        "cover_sub": cover_sub,
        "cover_kicker": cover_kicker,
        "toc_h": toc_h,
        "toc0": toc0,
        "toc1": toc1,
    }


def para(text: str, style) -> Paragraph:
    return Paragraph(text, style)


def table(headers, rows, widths, st, header=True, small=False, repeat=1):
    cell_style = st["table_small"] if small else st["table_cell"]
    header_style = st["table_header"]
    data = []
    if header:
        data.append([Paragraph(safe(h), header_style) for h in headers])
    for row in rows:
        data.append([Paragraph(safe(c), cell_style) for c in row])
    widths = [w * cm for w in widths]
    tbl = Table(data, colWidths=widths, repeatRows=repeat)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D6DEE7")),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        style.extend(
            [
                ("BACKGROUND", (0, 1), (-1, -1), WHITE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, colors.HexColor("#F7F9FC")]),
            ]
        )
    tbl.setStyle(TableStyle(style))
    return tbl


def image_flowable(path: Path, max_width_cm=16.2, max_height_cm=18.8) -> Image:
    reader = ImageReader(str(path))
    iw, ih = reader.getSize()
    width = max_width_cm * cm
    height = width * ih / iw
    if height > max_height_cm * cm:
        height = max_height_cm * cm
        width = height * iw / ih
    return Image(str(path), width=width, height=height)


def code_block(code: str, st) -> Preformatted:
    return Preformatted(code.strip("\n"), st["code"])


def add_chapter(story, number, title, st, first=False):
    if not first:
        story.append(PageBreak())
    story.append(para(f"{number}. {title}", st["h1"]))


def add_section(story, number, title, st):
    story.append(para(f"{number} {title}", st["h2"]))


def build_story(agg, run_dir, config, charts, arch_path, st):
    story = []

    # Titulná strana
    story.append(Spacer(1, 2.1 * cm))
    story.append(para("TECHNICKÁ DOKUMENTÁCIA", st["cover_kicker"]))
    story.append(para("Lokálny RAG nad ontológiou<br/>firemných serverov", st["cover_title"]))
    story.append(para("Retrieval-Augmented Generation nad OWL ontológiou a desiatimi PDF dokumentmi", st["cover_sub"]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(Table([[""]], colWidths=[7.5 * cm], rowHeights=[0.12 * cm], style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), TEAL)])))
    story.append(Spacer(1, 1.0 * cm))
    cover_rows = [
        ("Predmet", "Sémantický a sociálny web"),
        ("Typ práce", "Školské zadanie — lokálna RAG aplikácia"),
        ("Autor", "Lukáš Skopár"),
        ("Dátum", "9. december 2026"),
        ("Verzia dokumentu", "1.0"),
        ("Rozsah", "Technická dokumentácia k implementácii, testom a benchmarku"),
    ]
    cover_data = [[Paragraph(safe(a), st["table_header"]), Paragraph(safe(b), st["table_cell"])] for a, b in cover_rows]
    cover_tbl = Table(cover_data, colWidths=[4.2 * cm, 10.6 * cm])
    cover_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), NAVY),
                ("BACKGROUND", (1, 0), (1, -1), LIGHT_BLUE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#C7D4E0")),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(cover_tbl)
    story.append(Spacer(1, 1.4 * cm))
    story.append(
        para(
            "Dokument opisuje skutočnú implementáciu v projekte. Čísla výsledkov "
            "pochádzajú z uložených benchmarkov a testovacích artefaktov, nie z odhadov. "
            "Súčasťou dokumentácie sú aj screenshoty používateľského rozhrania.",
            st["small"],
        )
    )
    story.append(PageBreak())

    # Obsah
    story.append(para("Obsah", st["toc_h"]))
    toc = TableOfContents()
    toc.levelStyles = [st["toc0"], st["toc1"]]
    toc.dotsMinLevel = 0
    story.append(toc)
    story.append(PageBreak())

    # 1 Úvod
    add_chapter(story, 1, "Úvod a cieľ zadania", st, first=True)
    story.append(
        para(
            "Cieľom zadania bolo vytvoriť lokálnu aplikáciu typu RAG, ktorá odpovedá na otázky "
            "o firemných serveroch, oddeleniach a službách. Znalostnú základňu tvoria dva typy "
            "vstupov: ontológia <b>company_server.owl</b> a desať PDF dokumentov v adresári "
            "<b>PDFs/</b>. Aplikácia nemá používať cloudové API ani platené služby; všetky "
            "modely a dáta majú zostať na lokálnom počítači.",
            st["body"],
        )
    )
    story.append(
        para(
            "RAG (Retrieval-Augmented Generation) znamená, že sa pred generovaním vyhľadajú "
            "relevantné časti dokumentov a vložia sa do promptu. Model tak nemusí mať celú "
            "ontológiu vo svojich váhach. Výhodou je aktuálnosť, možnosť ukázať zdroj a "
            "jednoduchá aktualizácia po zmene dokumentov. Nevýhodou je, že kvalita odpovede "
            "závisí od vyhľadávania a že model môže kontext nesprávne interpretovať.",
            st["body"],
        )
    )
    story.append(
        table(
            ["Vstup alebo výstup", "Skutočný stav v projekte"],
            [
                ("PDF dokumenty", "10 PDF súborov, 27 strán, 52 chunkov"),
                ("OWL ontológia", "1 súbor company_server.owl; 36 tried, 10 objektových a 2 dátové vlastnosti, 20 inštancií, 77 restrictions"),
                ("Aplikácia", "Streamlit UI, Docker Compose, Ollama; zdrojový kód v app/"),
                ("Dokumentácia", "tento PDF dokument; zdrojový generátor docs/generate_docs.py"),
                ("Testy a benchmark", "test_rag.py, benchmark_rag.py; uložené behy v benchmark_results/"),
            ],
            [4.0, 13.0],
            st,
        )
    )
    story.append(Spacer(1, 0.3 * cm))
    story.append(
        para(
            "Dokument je určený na odovzdanie aj na obhajobu. Preto pri každej technickej "
            "časti uvádza súbor a funkciu, kde je implementácia, a pri výsledkoch uvádza "
            "konkrétny beh alebo databázu, z ktorej číslo pochádza.",
            st["body"],
        )
    )

    # 2 Technológie
    add_chapter(story, 2, "Použité technológie", st)
    story.append(
        para(
            "Verzie sú prevzaté z requirements.txt a Dockerfile. Ollama image nie je v "
            "docker-compose.yml pinovaný digestom, preto je verzia Ollamy prevádzkový údaj, "
            "nie pevná závislosť projektu.",
            st["body"],
        )
    )
    tech_rows = [
        ("Python", "3.11-slim v Docker image", "Beh aplikácie, testov a benchmarku"),
        ("Streamlit", "1.41.1", "Webové používateľské rozhranie"),
        ("pandas", "2.2.3", "Tabuľky a exporty v UI"),
        ("numpy", "2.4.6", "Vektorové operácie a kosínusová podobnosť"),
        ("pypdf", "7.1.1", "Extrakcia textu z PDF"),
        ("rdflib", "7.6.0", "Parsovanie OWL/RDF/XML"),
        ("requests", "2.34.2", "HTTP komunikácia s Ollama"),
        ("matplotlib", "3.11.2", "Grafy benchmarku a dokumentácie"),
        ("Ollama", "image ollama/ollama, bez digestu", "Lokálny model server"),
        ("bge-m3", "embedding model", "Embeddingy dokumentov a otázok"),
        ("SQLite", "súčasť Pythonu", "História, benchmarky a vektorový index"),
        ("Docker Compose", "formát Compose", "Služby ollama a rag-app"),
    ]
    story.append(table(["Technológia", "Verzia / podoba", "Účel"], tech_rows, [4.3, 4.4, 8.3], st, small=True))
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        para(
            "Generatívne modely sú tri: qwen3:4b, gemma3:4b a llama3.1:8b-instruct-q4_K_M. "
            "Všetky používajú rovnaký embedding model bge-m3. Modely neboli trénované ani "
            "dotrénované; v projekte nie je tréningový kód, LoRA ani Modelfile. Menia sa iba "
            "inferenčné parametre a prompt.",
            st["body"],
        )
    )

    # 3 Architektúra
    add_chapter(story, 3, "Architektúra riešenia", st)
    story.append(
        para(
            "Tok dát začína v PDF a OWL. PDF sa extrahuje po stranách, OWL sa prevedie na "
            "čitateľné záznamy. Oba zdroje sa rozdelia na chunky, vytvoria sa embeddingy a "
            "uložia sa do vlastného SQLite+numpy indexu. Otázka sa embeduje rovnakým modelom, "
            "vyhľadá sa top-k chunkov, doplnia sa štruktúrované fakty a história a prompt sa "
            "pošle do Ollamy. Odpoveď, zdroje a meranie sa uložia do SQLite.",
            st["body"],
        )
    )
    story.append(image_flowable(arch_path, max_width_cm=15.6, max_height_cm=18.2))
    story.append(para("Obrázok 1: Architektúra riešenia a tok dát. Zdroj: vlastný diagram z kódu a konfigurácie.", st["caption"]))
    module_rows = [
        ("app/app.py", "Streamlit UI, orchestration, automatická indexácia, chat, benchmark tab"),
        ("app/rag/config.py", "Cesty, modely, kontexty, top-k, história, teploty, timeouty, chunk parametre"),
        ("app/rag/pdf_loader.py", "Načítanie PDF cez pypdf, čistenie textu, varovania"),
        ("app/rag/ontology_loader.py", "Parsovanie OWL cez rdflib, tvorba čitateľných záznamov"),
        ("app/rag/chunking.py", "Delenie PDF a OWL textov na chunky s overlapom"),
        ("app/rag/embeddings.py", "Klient pre bge-m3, normalizácia vektorov"),
        ("app/rag/vector_store.py", "SQLite+numpy index, ukladanie a kosínusové hľadanie"),
        ("app/rag/retrieval.py", "Fingerprint, stav indexu, retrieval, fokus entity, štruktúrované fakty"),
        ("app/rag/prompts.py", "Systémový prompt, výber histórie, skladanie promptu"),
        ("app/rag/llm.py", "Ollama API, generovanie, prepínanie a uvoľňovanie modelov"),
        ("app/rag/chat_store.py", "SQLite história, zdroje, benchmarky, exporty"),
        ("test_rag.py", "Kontrolné testy a orientačný benchmark"),
        ("benchmark_rag.py", "135-požiadavkový benchmark a analytické výstupy"),
    ]
    story.append(Spacer(1, 0.25 * cm))
    story.append(table(["Súbor", "Zodpovednosť"], module_rows, [4.7, 12.3], st, small=True))

    story.append(Spacer(1, 0.22 * cm))
    story.append(
        table(
            ["Docker služba", "Port / adresa", "Volume alebo mount", "Úloha"],
            [
                ("ollama", "11434:11434", "ollama_data → /root/.ollama", "Beh modelov, /api/chat, /api/embed, /api/ps"),
                ("rag-app", "8501:8501", "rag_index → /app/vector_store; chat_db → /app/data", "Streamlit aplikácia a orchestrácia"),
                ("PDF/OWL", "—", "./PDFs a company_server.owl, read-only", "Nemenné zdroje znalostí"),
            ],
            [3.0, 3.1, 6.5, 4.4],
            st,
            small=True,
        )
    )
    story.append(
        para(
            "Služby komunikujú po internej Docker sieti; aplikácia používa adresu "
            "http://ollama:11434. PDF a OWL sú read-only mounty, aby ich aplikácia nemohla "
            "zmeniť. Index a história sú oddelené volumes, pretože majú odlišný životný cyklus. "
            "Reálne názvy volumes v tomto prostredí sú sasw_ollama_data, sasw_rag_index a "
            "sasw_chat_db.",
            st["body"],
        )
    )

    # 4 Spracovanie dát
    add_chapter(story, 4, "Spracovanie dát", st)
    add_section(story, "4.1", "Spracovanie PDF", st)
    story.append(
        para(
            "PDF sa načítavajú knižnicou pypdf. Každá stránka sa extrahuje samostatne, "
            "vyčistia sa nulové znaky, form-feed a prázdne riadky. Výsledkom je objekt "
            "PdfPage s názvom súboru, číslom strany, textom a cestou. Poškodené PDF sa "
            "preskočí s varovaním, aby nezablokovalo ostatné súbory.",
            st["body"],
        )
    )
    story.append(code_block("""
for pdf_path in pdf_files:
    reader = PdfReader(str(pdf_path))
    for page_index, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        cleaned = _clean_page_text(extracted)
        if cleaned:
            pages.append(PdfPage(...))
""", st))
    story.append(
        para(
            "PDF chunk má približne 800 znakov a overlap 150 znakov; hranica sa snaží "
            "padnúť na koniec vety alebo slova. Pri každom chunku sa zachová názov PDF, "
            "číslo strany a text. V projekte je 10 PDF, 27 strán a 52 PDF chunkov.",
            st["body"],
        )
    )
    add_section(story, "4.2", "Využitie OWL súboru", st)
    story.append(
        para(
            "OWL sa načíta cez rdflib ako RDF/XML graf. Aplikácia z neho nevytvára univerzálny "
            "preklad každého tripletu; generuje cielené čitateľné záznamy pre triedy, "
            "vlastnosti, inštancie, obmedzenia, disjunktnosť a pamäťové definície. Každý "
            "záznam má source_name, entity_id, record_type, iri a text.",
            st["body"],
        )
    )
    story.append(code_block("""
graph = Graph()
graph.parse(str(path), format="xml")
# triedy, vlastnosti, inštancie
for name in individual_names:
    text = _instance_record(knowledge, name)
    records.append(OntologyRecord(...))
""", st))
    story.append(
        para(
            "Reálny príklad entity rack01: je inštancia triedy RackServer, nadtriedy "
            "PhysicalServer a Server, spravuje ho it_department, hostuje company_web, "
            "používa storage01, má 8 GB a lokalitu MainDataCenter. Z toho sa odvodí "
            "SmallMemoryServer a inverzné tvrdenie it_department manages rack01.",
            st["body"],
        )
    )
    story.append(
        para(
            "Druhý príklad blade01: je BladeServer, nadtriedy PhysicalServer a Server, "
            "spravuje ho finance_department, hostuje company_database, má 64 GB a "
            "MainDataCenter; odvodená kategória je VeryLargeMemoryServer. Tieto entity "
            "sú priamo v company_server.owl; test ich overuje.",
            st["body"],
        )
    )
    story.append(
        table(
            ["Časť OWL", "Ako sa spracúva", "Indexuje sa"],
            [
                ("Triedy a hierarchia", "nadtriedy, podtriedy, equivalentClass", "áno"),
                ("Objektové a dátové vlastnosti", "doména, rozsah, inverzia, symetria, tranzitivita, príklady", "áno"),
                ("Inštancie", "typy, explicitné vzťahy, dátové hodnoty, inverzné odvodenia", "áno"),
                ("Restrictions", "someValuesFrom, allValuesFrom, hasValue, dátové intervaly", "áno, textovo"),
                ("Disjunktnosť", "disjointWith a AllDisjointClasses", "áno, súhrn a triedy"),
                ("Pamäťové triedy", "equivalentClass a intervaly memoryGB", "áno, 8 definícií"),
                ("Cardinality", "v tomto OWL sa nevyskytujú", "nie je čo indexovať"),
                ("AllDifferent", "parsuje sa do knowledge.all_different", "nepoužíva sa v odpovediach"),
                ("SPARQL a reasoner", "nie sú implementované", "nie"),
            ],
            [4.2, 10.4, 2.4],
            st,
            small=True,
        )
    )
    add_section(story, "4.3", "RAG nad textom OWL nie je OWL DL reasoner", st)
    story.append(
        para(
            "Aplikácia robí iba obmedzené, bezpečné odvodenia: inverzné vlastnosti, symetriu "
            "connectedTo, hierarchiu tried a zaradenie do pamäťovej triedy podľa intervalu. "
            "Nerobí úplné tableau dokazovanie, neoveruje konzistenciu celej ontológie, "
            "nekontroluje splnenie každého someValuesFrom/allValuesFrom a nevypočítava "
            "tranzitívny uzáver dependsOn. Chýbajúci údaj znamená „nie je explicitne "
            "uvedený“, nie „nepravda“.",
            st["body"],
        )
    )
    story.append(
        table(
            ["Úloha", "Táto aplikácia", "OWL DL reasoner (HermiT/Pellet)"],
            [
                ("Inverzné vlastnosti", "odvodí pre deklarované inverzie", "odvodí formálne"),
                ("Symetria connectedTo", "odvodí pre connectedTo", "odvodí formálne"),
                ("Hierarchia tried", "zobrazí nadtriedy v texte", "klasifikuje a realizuje"),
                ("Pamäťová kategória", "vypočíta z intervalu memoryGB", "odvodí z equivalentClass"),
                ("Kontrola konzistencie", "nerobí", "robí"),
                ("someValuesFrom/allValuesFrom", "zobrazí text, neoveruje splnenie", "overuje splnenie"),
                ("Tranzitívny uzáver dependsOn", "nerobí, iba upozorní", "odvodí iba ak je deklarovaný"),
                ("SPARQL", "nepoužíva", "nie je súčasťou reasonera"),
            ],
            [4.4, 6.6, 6.0],
            st,
            small=True,
        )
    )

    # 5 Embeddingy
    add_chapter(story, 5, "Embeddingy a vyhľadávanie", st)
    story.append(
        para(
            "Embedding je normalizovaný vektor významu textu. Dokumentové chunky aj otázka "
            "sa embedujú rovnakým modelom bge-m3. V indexe je 212 vektorov dimenzie 1024; "
            "jeden vektor má 4096 bajtov. Index je vlastný SQLite+numpy, nie Chroma.",
            st["body"],
        )
    )
    story.append(
        table(
            ["Parameter", "Skutočná hodnota", "Miesto v kóde"],
            [
                ("Embedding model", "bge-m3", "config.py:50, embeddings.py:24"),
                ("Dimenzia", "1024", "index_meta; vector_chunks.embedding_dim"),
                ("Normalizácia", "L2, float32", "embeddings.py:80-90"),
                ("Metrika", "kosínusová podobnosť = dot product normalizovaných vektorov", "vector_store.py:228-262"),
                ("Index", "SQLite + numpy, tabuľka vector_chunks", "vector_store.py:77-107"),
                ("Top-k", "4, 6 alebo 8; predvolene 6", "config.py:75-76, app.py:637-642"),
                ("Kandidáti", "top_k + 4", "retrieval.py:779"),
                ("Prah", "0,10", "config.py:112"),
                ("Diverzifikácia", "max. 2 chunky na entitu, max. 2 na stranu; summary max. 1", "retrieval.py:694-719"),
                ("Fokus entity", "pravidlá pre „ho“, „tento server“, história", "retrieval.py:303-387"),
                ("Reindexácia", "fingerprint PDF/OWL/embedding/chunk parametrov", "retrieval.py:66-94"),
            ],
            [4.0, 9.0, 4.0],
            st,
            small=True,
        )
    )
    story.append(
        para(
            "Vyhľadávanie načíta všetky vektory, vypočíta maticový súčin s vektorom otázky "
            "a zoradí výsledky. Pri 212 chunkoch je to rýchle a presné; nejde o ANN index. "
            "Ak sa zmení PDF, OWL, embedding model alebo chunk parametre, fingerprint "
            "prestane sedieť a index je označený ako zastaraný. Automatická reindexácia sa "
            "však nespustí; používateľ musí použiť tlačidlo Opätovná indexácia.",
            st["body"],
        )
    )
    story.append(
        para(
            "Príklad reálneho retrieval pre otázku „Kto spravuje blade01?“ z uloženého "
            "qwen testu (top-k 6). Prvé štyri zdroje sú relevantné, ďalšie dva sú šum:",
            st["body"],
        )
    )
    story.append(
        table(
            ["Poradie", "Zdroj", "Skóre", "Relevancia"],
            [
                ("1", "company_server.owl — blade01 (inštancia)", "0,8676", "priamy fakt"),
                ("2", "company_server.owl — summary_servers (definícia)", "0,8237", "súhrn serverov"),
                ("3", "company_server.owl — summary_managers (definícia)", "0,7663", "súhrn správcov"),
                ("4", "PDFs/07_katalog_serverov.pdf — strana 2", "0,7641", "priamy fakt v PDF"),
                ("5", "company_server.owl — edge01 (inštancia)", "0,7475", "šum"),
                ("6", "company_server.owl — management01 (inštancia)", "0,7445", "šum"),
            ],
            [1.5, 8.9, 2.2, 4.4],
            st,
            small=True,
        )
    )
    story.append(
        para(
            "Odpoveď qwen3:4b bola finance_department. Príklad ukazuje, že retrieval nemusí "
            "mať všetkých šesť chunkov relevantných; dôležité je, aby správny zdroj bol "
            "medzi nimi a aby prompt dostal aj štruktúrovaný fakt.",
            st["body"],
        )
    )

    # 6 Generovanie
    add_chapter(story, 6, "Generovanie odpovede", st)
    story.append(
        para(
            "Prompt má systémové pravidlá, históriu, aktuálnu otázku, štruktúrované fakty "
            "z OWL a úryvky označené [S1] až [Sn]. História je posledných 8 správ, ale "
            "vyberajú sa iba správy, ktoré sa zmestia do znakového limitu 300, 900 alebo "
            "2500 znakov podľa kontextu. Prompt sa postupne skracuje, aby sa do okna "
            "zmestil vstup aj výstup.",
            st["body"],
        )
    )
    story.append(code_block("""
AKTUÁLNA OTÁZKA:
...
ŠTRUKTÚROVANÉ FAKTY Z ONTOLÓGIE:
...
POUŽITÉ ÚRYVKY Z INDEXU:
[S1] company_server.owl — blade01 (instancia)
...
Odpovedz výhradne z vyššie uvedeného kontextu a histórie.
Ak informácia chýba, povedz, že nemáš dostatočný podklad.
""", st))
    story.append(
        para(
            "Systémový prompt zakazuje vymýšľanie, prikazuje slovenčinu, odlíšenie "
            "explicitných a odvodených tvrdení a presnú vetu pri nedostatku kontextu. "
            "Ak retrieval nevráti žiadny chunk, aplikácia model vôbec nezavolá a zobrazí "
            "varovanie. Ak model vráti prázdny content pri Qwen3 thinkingu, aplikácia "
            "skúsi krátky fallback s markerom „Krátka odpoveď:“ a stop na novom riadku; "
            "metriky oboch volaní sa spočítajú.",
            st["body"],
        )
    )
    story.append(
        para(
            "Zdroje v UI zodpovedajú chunkom, ktoré boli skutočne v prompte, nie všetkým "
            "kandidátom retrieval. Model však nemusí každý zdroj použiť a aplikácia "
            "neoveruje, či citácia [S3] ukazuje na správny chunk. Toto je dôležité "
            "obmedzenie pri obhajobe.",
            st["body"],
        )
    )
    story.append(
        table(
            ["Stav", "Správanie aplikácie"],
            [
                ("Retrieval vráti 0 chunkov", "model sa nevolá; uloží sa varovanie a používateľ dostane výzvu na preformulovanie"),
                ("Ollama je nedostupná", "UI zobrazí chybu a príkaz docker compose up -d ollama"),
                ("Model chýba", "UI zobrazí presný príkaz ollama pull"),
                ("Qwen3 minie output limit", "krátky fallback „Krátka odpoveď:“; metriky oboch volaní sa spočítajú"),
                ("Odpoveď je prázdna", "OllamaError s odkazom na väčší kontext alebo iný model"),
            ],
            [4.2, 12.8],
            st,
            small=True,
        )
    )

    # 7 Modely
    add_chapter(story, 7, "Modely a ich nastavenia", st)
    model_rows = []
    for model, note, role in [
        ("qwen3:4b", "tag neuvádza kvantizáciu; thinking variant", "Predvolený model, pomalší kvôli uvažovaniu"),
        ("gemma3:4b", "tag neuvádza kvantizáciu", "Rýchly 4B model"),
        ("llama3.1:8b-instruct-q4_K_M", "Q4_K_M", "Väčší 8B model, pomalší na CPU"),
    ]:
        size = agg["model_stats"].get(model, {}).get("ps_size")
        model_rows.append((model, f"približne {fmt(size, 2)} GB", note, role))
    model_rows.append(("bge-m3", "približne 1,16 GB", "embedding model", "Embeddingy, nie generovanie"))
    story.append(table(["Model", "Veľkosť v /api/ps", "Kvantizácia", "Úloha"], model_rows, [4.5, 3.3, 4.7, 4.5], st, small=True))
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        table(
            ["Parameter", "Hodnota", "Miesto v kóde"],
            [
                ("num_ctx", "2048, 4096 alebo 8192 podľa UI; predvolene 4096", "config.py:72-73; llm.py:312-320"),
                ("num_predict", "UI 1024/1400/3072; benchmark 512; Qwen fallback 128", "config.py:120-130; benchmark_rag.py:94-95; llm.py:470"),
                ("temperature", "0,1", "config.py:86"),
                ("top_p", "0,9", "config.py:87"),
                ("repeat_penalty", "1,05", "config.py:88"),
                ("seed", "42", "config.py:89"),
                ("keep_alive", "5m pre generovanie; 0 pri uvoľnení", "config.py:90; llm.py:164-173"),
                ("stream", "false", "llm.py:333-338"),
                ("think", "true pre Qwen3", "llm.py:446-453"),
                ("top_k", "NEPOSIELA sa ako sampler; 4/6/8 je počet retrieval chunkov", "config.py:75-76"),
            ],
            [3.1, 9.8, 4.1],
            st,
            small=True,
        )
    )
    story.append(
        para(
            "Modely neboli trénované ani dotrénované. Rozdiel je zásadný: zmena teploty, "
            "num_ctx alebo promptu mení iba inferenciu, váhy zostávajú rovnaké. Fine-tuning "
            "alebo LoRA by menili váhy a vyžadovali by tréningové dáta, GPU a evaluáciu. "
            "V projekte nie je tréningový kód ani checkpointy.",
            st["body"],
        )
    )
    story.append(
        para(
            "Pri prepnutí modelu aplikácia najprv zistí /api/ps, uvoľní predchádzajúci "
            "generatívny model cez /api/generate s keep_alive=0 a počká, kým zmizne. "
            "Až potom načíta nový model. Embedding bge-m3 môže zostať, pretože nie je "
            "generatívny. Dôvod je pamäť a stabilita na CPU.",
            st["body"],
        )
    )

    # 8 Pamäť a DB
    add_chapter(story, 8, "Pamäť konverzácie a databáza", st)
    story.append(
        para(
            "LLM nemá pamäť medzi volaniami. Aplikácia ju simuluje históriou: pri každej "
            "otázke načíta posledných 8 správ z SQLite, oreže ich podľa kontextu a vloží "
            "do promptu. História sa používa aj na rozlíšenie zámen. Staršie správy sa "
            "zahadzujú; sumarizácia nie je implementovaná.",
            st["body"],
        )
    )
    story.append(
        table(
            ["Tabuľka", "Stĺpce", "Vzťahy a indexy"],
            [
                ("conversations", "id PK, created_at, title, model", "model je NOT NULL; id je PK"),
                ("messages", "id PK, conversation_id FK, role, content, model, created_at", "FK na conversations; idx_messages_conversation(conversation_id, id)"),
                ("retrieved_chunks", "id PK, message_id FK, source_type, source_name, page_number, entity_id, chunk_text, score, record_type, iri", "FK na messages; idx_chunks_message(message_id)"),
                ("benchmark_results", "id PK, conversation_id FK, message_id FK, model, context_tokens, retrieved_chunks, retrieval_time_seconds, llm_time_seconds, load_duration_seconds, prompt_eval_duration_seconds, eval_duration_seconds, total_duration_seconds, total_app_time_seconds, prompt_eval_count, eval_count, tokens_per_second, created_at", "FK na conversations a messages; idx_benchmark_message, idx_benchmark_model"),
            ],
            [3.4, 9.2, 4.4],
            st,
            small=True,
        )
    )
    story.append(
        para(
            "Databáza je /app/data/rag_chat.db vo volume chat_db. Index je samostatný "
            "/app/vector_store/rag_index.sqlite3 vo volume rag_index. História je primárny "
            "záznam používania, index je odvodený artefakt, ktorý sa dá prestavať z PDF/OWL.",
            st["body_left"],
        )
    )
    story.append(
        para(
            "Pri jednej otázke sa v tomto poradí: vytvorí konverzácia, nastaví model a názov, "
            "uloží používateľská správa, načíta história, vyhľadajú chunky, zostaví prompt, "
            "zavolá model, uloží odpoveď, zdroje a benchmark. Nie je to jedna transakcia; "
            "každý krok má vlastný commit. Ak zlyhá LLM, používateľská správa zostane; ak "
            "zlyhá benchmark, odpoveď a zdroje zostanú a UI zobrazí varovanie.",
            st["body"],
        )
    )
    story.append(
        para(
            "História sa orezáva podľa znakového limitu a jednej správy na 1000 znakov. "
            "Pri prekročení kontextu sa najprv skracujú chunky, potom sa uberajú chunky, "
            "história a hints. Výsledkom môže byť, že model stratí staršiu časť rozhovoru. "
            "Toto je vedomé zjednodušenie, nie plnohodnotná pamäť.",
            st["body"],
        )
    )

    # 9 UI
    add_chapter(story, 9, "Používateľské rozhranie", st)
    story.append(
        para(
            "Streamlit aplikácia má bočný panel s výberom generatívneho modelu, kontextového "
            "okna a počtu vyhľadaných úryvkov. Ďalej ponúka novú konverzáciu, výber "
            "existujúcej konverzácie, stav indexu, opätovnú indexáciu a stav Ollama modelov. "
            "Hlavná časť má taby Chat a Porovnanie modelov.",
            st["body"],
        )
    )
    ui_rows = [
        ("Výber modelu", "qwen3:4b, gemma3:4b, llama3.1:8b-instruct-q4_K_M; prepnutie uvoľní predchádzajúci model", "app.py:564-617"),
        ("Kontext", "2048, 4096, 8192 tokenov; predvolene 4096", "app.py:623-635"),
        ("Top-k", "4, 6, 8; predvolene 6", "app.py:637-642"),
        ("Chat", "otázka, história, odpoveď, zdroje, benchmark", "app.py:821-897"),
        ("História", "správy z SQLite, zdroje a benchmark pod odpoveďou", "app.py:219-248"),
        ("Porovnanie", "súhrn, jednotlivé merania, filtre, export CSV/JSON", "app.py:899-1074"),
        ("Reindexácia", "manuálne tlačidlo; automaticky iba pri prázdnom indexe", "app.py:526-548, 724-737"),
    ]
    story.append(table(["Časť UI", "Správanie", "Miesto"], ui_rows, [3.3, 10.0, 3.7], st, small=True))
    story.append(Spacer(1, 0.15 * cm))
    for screenshot in (UI_SCREENSHOT_CHAT, UI_SCREENSHOT_COMPARE):
        if not screenshot.exists():
            raise FileNotFoundError(f"Chýba screenshot používateľského rozhrania: {screenshot}")
    shot_width = UI_SCREENSHOT_WIDTH_CM * cm
    screenshot_table = Table(
        [
            [image_flowable(UI_SCREENSHOT_CHAT, max_width_cm=UI_SCREENSHOT_WIDTH_CM, max_height_cm=9.0)],
            [para("Obrázok 2: Chat s históriou konverzácie a zobrazenými zdrojmi.", st["shot_caption"])],
            [image_flowable(UI_SCREENSHOT_COMPARE, max_width_cm=UI_SCREENSHOT_WIDTH_CM, max_height_cm=9.0)],
            [para("Obrázok 3: Porovnanie modelov s filtrami a exportom CSV/JSON.", st["shot_caption"])],
        ],
        colWidths=[shot_width],
        hAlign="CENTER",
    )
    screenshot_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                para("<b>Ukážky používateľského rozhrania</b>", st["body_left"]),
                Spacer(1, 0.10 * cm),
                screenshot_table,
            ]
        )
    )

    # 10 Docker
    add_chapter(story, 10, "Docker a nasadenie", st)
    story.append(
        para(
            "Dockerfile používa python:3.11-slim, nainštaluje requirements.txt, skopíruje "
            "app/, test_rag.py a benchmark_rag.py, vytvorí /app/data a /app/vector_store a "
            "spustí Streamlit na port 8501. PDF, OWL a modely sa do image nekopírujú.",
            st["body"],
        )
    )
    story.append(
        table(
            ["Súbor / služba", "Kľúčový obsah", "Dôsledok"],
            [
                ("Dockerfile", "python:3.11-slim, pip install, COPY app, test_rag.py, benchmark_rag.py, CMD streamlit", "Image neobsahuje dáta ani modely; kontajner beží ako root"),
                ("ollama", "image ollama/ollama, 11434, ollama_data, healthcheck", "Modely prežijú down, zmiznú pri down -v"),
                ("rag-app", "build ., 8501, rag_index, chat_db, read-only PDF/OWL", "Aplikácia a história prežijú down, zmiznú pri down -v"),
                ("depends_on", "ollama condition: service_healthy", "Aplikácia sa spustí až po healthchecku Ollamy"),
            ],
            [3.0, 9.0, 5.0],
            st,
            small=True,
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(para("Spustenie od nuly:", st["body_left"]))
    story.append(code_block("""
docker compose up -d
docker compose exec ollama ollama pull bge-m3
docker compose exec ollama ollama pull qwen3:4b
docker compose exec ollama ollama pull gemma3:4b
docker compose exec ollama ollama pull llama3.1:8b-instruct-q4_K_M
# http://localhost:8501
""", st))
    story.append(
        para(
            "Pri prvom otvorení sa index vytvorí automaticky, ak je dostupný bge-m3. "
            "Pri zmene PDF/OWL sa index automaticky neobnoví; treba použiť Opätovnú "
            "indexáciu. docker compose down zachová volumes; docker compose down -v "
            "zmaže ollama_data, rag_index aj chat_db.",
            st["body"],
        )
    )
    story.append(
        para(
            "Hardvérové prostredie podľa run_config.json: AMD Ryzen 7 8845HS s Radeon 780M, "
            "v kontajneri videných 27,21 GB RAM. Benchmark zistil iGPU alokáciu 4,0 GB, "
            "ale /api/ps hlásila size_vram 0,0 pre všetky generatívne modely. Beh bol teda "
            "CPU-only; Llama s približne 5,33 GB sa na 4 GB iGPU nezmestí. GPU akcelerácia "
            "nie je v Compose nastavená.",
            st["body"],
        )
    )

    # 11 Testovanie
    add_chapter(story, 11, "Testovanie a benchmark", st)
    add_section(story, "11.1", "Čo testuje test_rag.py", st)
    story.append(
        para(
            "test_rag.py overuje prítomnosť 10 PDF, extrakciu textu, poškodené PDF, OWL "
            "počty a záznamy, embeddingy a normalizáciu, index a jeho opakované použitie, "
            "retrieval blade01, follow-up „Kto ho spravuje?“, prompt budget pre 2048/4096/8192, "
            "SQLite, export a odpovede modelov. Netestuje UI, Docker, súbežnosť, prompt "
            "injection, recall/MRR ani plnú 3-behovú štatistiku v uloženom artefakte.",
            st["body"],
        )
    )
    story.append(code_block("""
docker compose exec rag-app python test_rag.py
docker compose exec rag-app python test_rag.py --quick
docker compose exec rag-app python test_rag.py --all-questions --runs 3
docker compose exec rag-app python test_rag.py --skip-llm
""", st))
    story.append(
        para(
            "Predvolene je 5 otázok × 3 behy × 3 modely = 45 generovaní plus warm-up. "
            "Uložený test_rag.db však obsahuje 30 meraní, teda 10 otázok × 1 beh × 3 modely; "
            "presný CLI príkaz sa v DB neukladá. Preto je správne nazvať ho orientačným "
            "testom, nie plným fair benchmarkom.",
            st["body"],
        )
    )

    add_section(story, "11.2", "Metodika benchmark_rag.py", st)
    story.append(
        para(
            "benchmark_rag.py meria 3 modely × 5 otázok × 3 kontexty × 3 top-k = 135 "
            "logických požiadaviek. Pre každú kombináciu model/kontext/chunky je jeden "
            "warm-up, ktorý sa nezapočítava. Jeden model beží naraz; pri zlyhaní je "
            "maximálne jeden retry. Časový limit je 900 sekúnd. Benchmark používa vlastný "
            "index v run adresári, takže produkčný index a chat_db nemení.",
            st["body"],
        )
    )
    story.append(
        table(
            ["Parameter", "Hodnota"],
            [
                ("Modely", "qwen3:4b, gemma3:4b, llama3.1:8b-instruct-q4_K_M"),
                ("Otázky", "5 slovenských otázok zameraných na doménu správy serverov a oddelení"),
                ("Kontexty", "2048, 4096, 8192"),
                ("Top-k", "4, 6, 8"),
                ("Merané požiadavky", "135"),
                ("Warm-up", "27, vylúčené z metrík"),
                ("Primárny output limit", "512 tokenov pre všetky modely a kontexty"),
                ("Teplota / seed", "0,1 / 42"),
                ("Čas", "Ollama nanosekundy → sekundy; tokeny/s = eval_count / eval_duration"),
                ("Index", "samostatný SQLite+numpy v run adresári, 212 chunkov"),
            ],
            [4.2, 12.8],
            st,
            small=True,
        )
    )
    story.append(
        para(
            "Časové polia: total_duration je celkový čas Ollamy, load_duration načítanie "
            "modelu, prompt_eval_duration spracovanie promptu, eval_duration generovanie, "
            "prompt_eval_count počet vstupných tokenov a eval_count počet výstupných tokenov. "
            "Aplikácia ich delí 1 000 000 000 a zaokrúhľuje na tri desatinné miesta. "
            "Celkový čas aplikácie v benchmarku je retrieval_time + čas HTTP volania; "
            "v UI je to celý čas od otázky po uloženie benchmarku.",
            st["body"],
        )
    )

    add_section(story, "11.3", "Výsledky najnovšieho kompletného behu", st)
    story.append(
        para(
            f"Použitý je najnovší kompletný beh <b>{run_dir.name}</b> z 1. decembra 2026. "
            "Beh má 135/135 API-level úspešných požiadaviek, 0 zlyhaní, 0 retries a 27 "
            "warm-upov. Nejde však o plne strict-validný beh: 24 context overrunov a 45 "
            "output-limit overrunov, všetky pri Qwen3.",
            st["body"],
        )
    )
    model_rows = []
    for model in config.get("models", []):
        s = agg["model_stats"][model]
        model_rows.append(
            (
                display_model(model),
                f"{s['success']}/{s['rows']}",
                fmt(s["total_avg"], 3),
                fmt(s["total_median"], 3),
                fmt(s["gen_avg"], 3),
                f"{fmt(s['speed_avg'], 2)} / {fmt(s['speed_median'], 2)}",
            )
        )
    story.append(
        table(
            ["Model", "Úspech", "Ø celkový čas (s)", "Medián (s)", "Ø generovanie (s)", "tok/s priemer / medián"],
            model_rows,
            [3.3, 1.8, 3.2, 2.9, 3.2, 3.0],
            st,
            small=True,
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        table(
            ["Kontext", "n", "Ø generovanie (s)", "Ø tok/s", "Ø prompt (s)", "Ø celkový čas (s)", "Ø vstupné tokeny", "Context overrun"],
            [
                (
                    str(item["context"]),
                    str(item["n"]),
                    fmt(item["gen"], 2),
                    fmt(item["speed"], 2),
                    fmt(item["prompt"], 2),
                    fmt(item["total"], 2),
                    fmt(item["input"], 1),
                    str(item["context_over"]),
                )
                for item in agg["context_stats"]
            ],
            [1.7, 1.2, 2.8, 2.1, 2.4, 2.8, 2.4, 2.2],
            st,
            small=True,
        )
    )
    story.append(
        para(
            "Vplyv počtu chunkov na generovanie: 4 chunky 22,712 s, 6 chunkov 23,966 s, "
            "8 chunkov 25,395 s. Vplyv kontextu: 2048 → 19,708 s, 4096 → 24,771 s, "
            "8192 → 27,595 s. Rýchlosť s kontextom klesá: 15,91 → 14,79 → 14,31 tok/s. "
            "Najrýchlejšia kombinácia je Gemma3 4B / 2048 / 6 chunkov s 5,502 s; "
            "najpomalšia Qwen3 4B / 4096 / 8 chunkov s 51,894 s.",
            st["body"],
        )
    )
    story.append(KeepTogether([image_flowable(charts["cas"], max_width_cm=15.8), para("Graf 1: Priemerný a mediánový celkový čas podľa modelu. Zdroj: benchmark_results/run_2026-12-01_12-16-19/benchmark_results.csv.", st["caption"])]))
    story.append(KeepTogether([image_flowable(charts["rychlost"], max_width_cm=15.8), para("Graf 2: Rýchlosť generovania podľa modelu. Zdroj: rovnaký CSV.", st["caption"])]))
    story.append(KeepTogether([image_flowable(charts["kontext"], max_width_cm=15.8), para("Graf 3: Vplyv kontextového okna na celkový čas. Zdroj: rovnaký CSV.", st["caption"])]))
    story.append(KeepTogether([image_flowable(charts["chunky"], max_width_cm=15.8), para("Graf 4: Vplyv počtu chunkov na čas generovania. Zdroj: rovnaký CSV.", st["caption"])]))

    add_section(story, "11.4", "Kontrolné otázky a správnosť", st)
    story.append(
        para(
            "Kontrolné otázky sú z PDFs/10_kontrola_a_otazky.pdf. Automatické vyhodnotenie "
            "test_rag.py je keyword checker: hľadá skupiny slov v odpovedi. To je rýchle, "
            "ale nie sémantické. Manuálna kontrola preto rozlišuje aj čiastočné a falošne "
            "pozitívne odpovede.",
            st["body"],
        )
    )
    story.append(
        table(
            ["#", "Otázka", "Očakávané", "Qwen", "Gemma", "Llama"],
            [(q[0], q[1], q[2], q[3], q[4], q[5]) for q in TEST_QUESTIONS],
            [0.75, 6.1, 5.8, 1.45, 1.45, 1.45],
            st,
            small=True,
        )
    )
    story.append(
        para(
            "Podľa automatického checkera: Qwen 10/10, Gemma 9/10, Llama 10/10. Manuálne: "
            "Qwen 10/10, Gemma 9/10, Llama 9/10. Llama q10 je protirečivá: tvrdí, že server "
            "možno zaradiť do PhysicalServer aj VirtualServer, pretože triedy sú disjunktné, "
            "a potom dodá, že nemôže byť súčasne. Checker ju označil ako správnu, lebo "
            "hľadá reťazec „no“ a našiel ho v slove „disjunktnosť“. Gemma q6 a q9 začali "
            "falošným „nemám podklad“, hoci nakoniec uviedli správny fakt. Toto je dôležitý "
            "falošne pozitívny výsledok, ktorý treba pri obhajobe priznať.",
            st["body"],
        )
    )
    test_rows = []
    for item in TEST_SUMMARY:
        test_rows.append(
            (
                display_model(item["model"]),
                item["auto"],
                item["manual"],
                fmt(item["avg_total"], 3),
                fmt(item["median_total"], 3),
                fmt(item["tps"], 2),
                item["note"],
            )
        )
    story.append(
        table(
            ["Model", "Auto", "Manuál", "Ø čas (s)", "Medián (s)", "tok/s", "Poznámka"],
            test_rows,
            [3.2, 1.2, 1.7, 2.4, 2.2, 1.5, 4.5],
            st,
            small=True,
        )
    )
    story.append(
        para(
            "Test_rag.db obsahuje 30 meraní: 10 otázok × 1 beh × 3 modely. Kontext bol "
            "4096 a top-k 6. Nejde o plný 3-behový fair test, hoci test_rag.py predvolene "
            "3 behy podporuje. Pri modeloch teda nemožno robiť silné štatistické závery.",
            st["body"],
        )
    )

    add_section(story, "11.5", "Validita benchmarku", st)
    story.append(
        table(
            ["Kontrola", "Výsledok"],
            [
                ("API-level úspešnosť", "135/135"),
                ("Zlyhania / retries", "0 / 0"),
                ("Strict context valid", "NIE; 24 prekročení, všetko Qwen3"),
                ("Strict output-limit valid", "NIE; 45 prekročení, všetko Qwen3"),
                ("Qwen fallback", "45 volaní"),
                ("Warm-upy", "27, vylúčené"),
                ("Correctness v 135", "nemeraná; iba čas a úspech"),
                ("Opakovania", "1 meranie na bunku model/kontext/chunky/otázka"),
                ("Počet otázok", "5 generických slovenských otázok"),
                ("Prostredie", "jeden stroj, CPU-only, bez GPU offloadu"),
            ],
            [5.8, 11.2],
            st,
            small=True,
        )
    )
    story.append(
        para(
            "Starší kompletný beh 2026-12-01_10-35-03 mal priemerné celkové časy Qwen 52,216 s, "
            "Gemma 15,991 s a Llama 38,780 s; novší beh 43,834 / 14,732 / 38,026 s. Rozdiel "
            "ukazuje prevádzkovú variabilitu (cache, teplota, poradie), nie zmenu modelov. "
            "Preto netreba preceňovať rozdiely na úrovni sekúnd.",
            st["body"],
        )
    )

    # 12 Obmedzenia
    add_chapter(story, 12, "Obmedzenia a známe riziká", st)
    limits = [
        ("OWL reasoning", "Aplikácia nie je OWL DL reasoner. Nerobí úplné odvodzovanie, kontrolu konzistencie ani tranzitívny uzáver dependsOn."),
        ("SPARQL", "SPARQL nie je implementované. OWL sa používa ako textová reprezentácia a štruktúrované fakty, nie ako dotazovací endpoint."),
        ("Retrieval", "Retrieval môže vrátiť nerelevantné chunky; q4 obsahoval edge01 a management01. Reranker ani hybrid BM25 nie sú implementované."),
        ("Citácie", "UI zobrazí chunky, ktoré boli v prompte, ale neoveruje, či model daný chunk použil alebo či citácia [Sx] je správna."),
        ("Prompt injection", "PDF/OWL text sa vkladá ako kontext bez špeciálnej ochrany; model môže poslúchnuť inštrukciu v dokumente."),
        ("História", "História sa pri prekročení limitu orezáva bez sumarizácie; staršie správy sa stratia."),
        ("Index", "Index sa po zmene PDF/OWL neobnovuje automaticky; treba manuálnu reindexáciu."),
        ("SQLite", "SQLite je vhodná pre jedného používateľa; nie je navrhnutá na vysokú konkurenciu."),
        ("Bezpečnosť", "Chýba autentifikácia, autorizácia a šifrovanie DB; porty 8501 a 11434 sú publikované; kontajner beží ako root."),
        ("Benchmark", "135-benchmark nemeria správnosť, má jednu iteráciu na bunku a je z jedného stroja; strict context/output validity je NIE."),
        ("Test", "test_rag má keyword checker s falošným pozitívom pri Llama q10; uložený beh je 10×1, nie 5×3."),
        ("Modely", "Modely sú malé a môžu halucinovať; Qwen3 thinking míňa output limit; Llama je pomalá na CPU."),
        ("Hardvér", "Beh bol CPU-only; 4 GB iGPU sa nevyužila; Llama 5,33 GB sa na 4 GB iGPU nezmestí."),
        ("Verzie", "Ollama image a base image nie sú pinované digestom; reprodukovateľnosť je slabšia."),
        ("Streaming", "Streamovanie odpovede nie je implementované; UI čaká na celú odpoveď."),
        ("OCR", "PDF sa extrahujú textovo; skenované PDF bez textu by sa preskočili."),
        ("AllDifferent", "Parsuje sa do knowledge.all_different, ale nepoužíva sa v odpovediach ani v prompte."),
    ]
    story.append(table(["Oblasť", "Overené obmedzenie"], limits, [4.2, 12.8], st, small=True))
    story.append(
        para(
            "Najväčšie riziko pri obhajobe je tvrdenie, že ide o OWL reasoner alebo že "
            "benchmark meria správnosť. Správna formulácia je: RAG asistent nad textovou "
            "reprezentáciou OWL, s obmedzeným odvodzovaním a samostatným časovým benchmarkom. "
            "Druhé riziko je prezentovať 135/135 ako plnú validitu; správne je „135/135 "
            "API-level, ale strict context/output validita NIE“.",
            st["note"],
        )
    )

    # 13 Vylepšenia
    add_chapter(story, 13, "Možné vylepšenia", st)
    improvements = [
        ("Hybridné vyhľadávanie", "Spojiť BM25 s dense embeddingmi; pomôže presným entitám ako blade01 a management01."),
        ("Reranking", "Cross-encoder alebo LLM reranker na preusporiadanie kandidátov; zníži šum typu edge01."),
        ("SPARQL a reasoner", "Presné OWL fakty riešiť SPARQL/reasonerom a RAG ponechať na PDF vysvetlenia."),
        ("Evaluačný dataset", "Gold chunky a odpovede; recall@k, MRR, nDCG a correctness rubric."),
        ("Overovanie citácií", "Parsovať [Sx], overiť existenciu a vecnú zhodu s chunkom."),
        ("Prompt injection", "Oddeliť dáta od inštrukcií, sanitizovať, pridať injection classifier a výstupnú validáciu."),
        ("Streaming", "Postupné zobrazovanie odpovede a priebežné meranie."),
        ("Autentifikácia", "Používateľské účty, per-user DB, TLS a reverzná proxy."),
        ("Benchmark", "3–5 opakovaní, randomizácia poradia, fixné digesty modelov, meranie správnosti."),
        ("Index", "Automatická detekcia zmien a bezpečná reindexácia s oznámením."),
        ("GPU", "Voliteľný Ollama GPU offload s overením /api/ps; nemeniť BIOS bez súhlasu."),
        ("Logovanie", "Štruktúrované logy, request ID, metriky a audit."),
    ]
    story.append(table(["Vylepšenie", "Prínos"], improvements, [4.2, 12.8], st, small=True))
    story.append(
        table(
            ["Priorita", "Krok", "Prečo"],
            [
                ("1", "Manuálny gold set a correctness rubric", "bez toho nemožno hovoriť o kvalite modelov"),
                ("2", "Reranker alebo hybrid BM25", "zníži šum v retrievale, napr. edge01 pri q4"),
                ("3", "Overovanie citácií a prompt injection", "zníži riziko nesprávneho použitia zdrojov"),
                ("4", "Viac opakovaní benchmarku", "zvýši štatistickú vierohodnosť časov"),
            ],
            [1.5, 7.0, 8.5],
            st,
            small=True,
        )
    )

    # 14 Záver
    add_chapter(story, 14, "Záver", st)
    story.append(
        para(
            "Projekt vytvoril lokálnu RAG aplikáciu, ktorá spracúva 10 PDF a OWL ontológiu, "
            "ukladá 212 chunkov do vlastného vektorového indexu a odpovedá cez tri lokálne "
            "modely. Aplikácia má históriu v SQLite, zobrazenie zdrojov, benchmark a export. "
            "Docker Compose oddelil modely, index a históriu do volumes a PDF/OWL drží "
            "read-only.",
            st["body"],
        )
    )
    story.append(
        para(
            "V 135-benchmarku bolo 135/135 API-level úspešných požiadaviek, ale strict "
            "context/output validita nebola splnená: 24 context overrunov a 45 output-limit "
            "overrunov, všetky pri Qwen3. Najrýchlejšia kombinácia bola Gemma3 4B / 2048 / "
            "6 chunkov s 5,502 s; najpomalšia Qwen3 4B / 4096 / 8 chunkov s 51,894 s. "
            "V kontrolnom teste bol Qwen3 najpresnejší (10/10), Gemma3 rýchla (9/10) a "
            "Llama3.1 8B pomalšia s protirečivou q10 (manuálne 9/10).",
            st["body"],
        )
    )
    story.append(
        table(
            ["Zistenie", "Dôkaz"],
            [
                ("Qwen3 bol najpresnejší v kontrolnom teste", "10/10 manuálne, ale pomalý"),
                ("Gemma3 bola najrýchlejšia", "18,91 tok/s, 14,732 s priemer v 135"),
                ("Llama3.1 8B nebola najlepšia", "10,36 tok/s, manuálne 9/10"),
                ("135/135 API-level úspech", "0 zlyhaní, 0 retries, 27 warm-upov"),
                ("Strict validita nebola splnená", "24 context a 45 output overrunov, všetko Qwen3"),
            ],
            [7.0, 10.0],
            st,
            small=True,
        )
    )
    story.append(
        para(
            "Hlavné zistenie je, že RAG nad textovou reprezentáciou OWL je použiteľný ako "
            "asistent a ukážka práce so zdrojmi, ale nie je náhradou formálneho OWL "
            "reasoneru. Pre obhajobu je dôležité priznať obmedzenia: retrieval, citácie, "
            "prompt injection, CPU-only beh a malý počet testovacích otázok.",
            st["body"],
        )
    )

    # 15 Prílohy
    add_chapter(story, 15, "Prílohy", st)
    add_section(story, "15.1", "Štruktúra projektu", st)
    project_tree = """
.
├── app/
│   ├── app.py
│   └── rag/
│       ├── config.py
│       ├── pdf_loader.py
│       ├── ontology_loader.py
│       ├── chunking.py
│       ├── embeddings.py
│       ├── vector_store.py
│       ├── retrieval.py
│       ├── prompts.py
│       ├── llm.py
│       └── chat_store.py
├── PDFs/                 10 PDF dokumentov
├── company_server.owl
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
├── test_rag.py
├── benchmark_rag.py
├── benchmark_results/
└── docs/
    ├── Dokumentacia_RAG.pdf
    ├── generate_docs.py
    └── grafy/
"""
    story.append(code_block(project_tree, st))
    add_section(story, "15.2", "Podstatný obsah docker-compose.yml", st)
    compose = """
services:
  ollama:
    image: ollama/ollama
    ports: ["11434:11434"]
    volumes: [ollama_data:/root/.ollama]
    environment:
      OLLAMA_KEEP_ALIVE: "5m"
      OLLAMA_NUM_PARALLEL: "1"
  rag-app:
    build: .
    ports: ["8501:8501"]
    depends_on: {ollama: {condition: service_healthy}}
    volumes:
      - ./PDFs:/app/PDFs:ro
      - ./company_server.owl:/app/company_server.owl:ro
      - rag_index:/app/vector_store
      - chat_db:/app/data
volumes: [ollama_data, rag_index, chat_db]
"""
    story.append(code_block(compose, st))
    add_section(story, "15.3", "requirements.txt", st)
    story.append(code_block((ROOT / "requirements.txt").read_text(encoding="utf-8"), st))
    add_section(story, "15.4", "Kontrolné otázky", st)
    story.append(
        table(
            ["#", "Otázka", "Očakávaná odpoveď"],
            [(q[0], q[1], q[2]) for q in TEST_QUESTIONS],
            [0.8, 9.4, 6.8],
            st,
            small=True,
        )
    )
    add_section(story, "15.5", "Umiestnenie exportov a dát", st)
    story.append(
        table(
            ["Artefakt", "Cesta"],
            [
                ("Benchmark CSV", "benchmark_results/run_2026-12-01_12-16-19/benchmark_results.csv"),
                ("Benchmark summary", "benchmark_results/run_2026-12-01_12-16-19/summary.md"),
                ("Benchmark answers", "benchmark_results/run_2026-12-01_12-16-19/answers.txt"),
                ("Run config", "benchmark_results/run_2026-12-01_12-16-19/run_config.json"),
                ("Grafy benchmarku", "benchmark_results/run_2026-12-01_12-16-19/charts/"),
                ("Test SQLite", "/app/data/test_rag.db v Docker volume chat_db"),
                ("Test export", "/app/data/benchmark_export_test.csv a .json"),
                ("Produkčná DB", "/app/data/rag_chat.db v Docker volume chat_db"),
                ("Produkčný index", "/app/vector_store/rag_index.sqlite3 v Docker volume rag_index"),
            ],
            [4.2, 12.8],
            st,
            small=True,
        )
    )
    story.append(
        para(
            "Dokument bol vygenerovaný skriptom docs/generate_docs.py z reálnych CSV, "
            "JSON a testovacích dát. Pri zmene benchmarku alebo testovacej DB treba skript "
            "spustiť znova. Screenshoty používateľského rozhrania sú v kapitole 9.",
            st["small"],
        )
    )
    return story


def main():
    DOCS.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    ensure_fonts()
    runs = load_complete_runs()
    if not runs:
        raise SystemExit("Nenašiel sa žiadny kompletný 135-benchmark v benchmark_results/.")
    run_dir, config, rows = runs[-1]
    models = list(config.get("models", []))
    agg = aggregate_benchmark(rows, models)
    charts = make_charts(agg, models)
    arch_path = make_architecture_image(CHART_DIR / "00_architektura.png")

    st = styles()
    doc = make_doc()
    story = build_story(agg, run_dir, config, charts, arch_path, st)
    doc.multiBuild(story, maxPasses=5)
    print(f"PDF: {OUT_PDF}")
    print(f"Použitý beh: {run_dir.name}")
    print(f"Grafy: {CHART_DIR}")


if __name__ == "__main__":
    main()
