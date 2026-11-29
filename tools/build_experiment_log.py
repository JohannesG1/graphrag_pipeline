#!/usr/bin/env python3
"""Regeneriert experiment_log.md aus allen results_*.json Benchmark-Dateien.

Erkennt zwei Ergebnisformate:
  A) HotpotQA GraphRAG-Runs (hotpotqa_bench/graph_rag/...):
     {"results": [...], "averages": {...}}
  B) HotpotQA VectorRAG-Runs, Baseline & reranked (hotpotqa_bench/vector_rag/...,
     datenaufbereiten/baseline/...):
     {"model", "timestamp", "total_tests", "docs_per_question_config",
      "reranker_enabled"?, "overall_metrics": {...}, "detailed_results": [...]}

Aufruf (vom Projekt-Root aus):
    python3 tools/build_experiment_log.py

Sucht standardmaessig unter hotpotqa_bench/, datenaufbereiten/, qa_dataset_generator/output/
und output/ nach Dateien, die auf "results_*.json" passen, und schreibt eine
zusammenfassende Markdown-Tabelle nach experiment_log.md im Projekt-Root.

Neue Benchmark-Runs muessen nur diesem Namensschema folgen (results_*.json) und
liegen unter einem der durchsuchten Ordner -- dann taucht der Run beim naechsten
Lauf automatisch in der Tabelle auf. Kein manuelles Pflegen noetig.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SEARCH_DIRS = ["hotpotqa_bench", "datenaufbereiten", "qa_dataset_generator/output", "output"]
OUTPUT_FILE = REPO_ROOT / "experiment_log.md"


def find_result_files() -> list[Path]:
    files: list[Path] = []
    for rel in SEARCH_DIRS:
        base = REPO_ROOT / rel
        if not base.exists():
            continue
        for path in base.rglob("results_*.json"):
            if "__pycache__" in path.parts:
                continue
            files.append(path)
    return sorted(set(files))


def fmt(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "ja" if value else "nein"
    if isinstance(value, (int,)):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def parse_graph_rag(path: Path, data: dict) -> dict:
    """Format A: LightRAG / GraphRAG HotpotQA-Runs."""
    averages = data.get("averages", {})
    results = data.get("results", [])
    name = path.name
    # results_graphRag_{type}_k_{k}_model_{model}_questions_{n}_time_{ts}.json
    parts = name.removeprefix("results_graphRag_").removesuffix(".json")
    backend_type, _, rest = parts.partition("_k_")
    k_str, _, rest = rest.partition("_model_")
    model_str, _, rest = rest.partition("_questions_")
    questions_str, _, ts_str = rest.partition("_time_")

    run_time = None
    try:
        run_time = datetime.strptime(ts_str.split(".")[0], "%Y-%m-%dT%H-%M-%S")
    except ValueError:
        run_time = datetime.fromtimestamp(path.stat().st_mtime)

    return {
        "datum": run_time,
        "methode": f"GraphRAG ({backend_type})",
        "parameter": f"k={k_str}",
        "modell": model_str,
        "n_fragen": len(results) or questions_str,
        "em": averages.get("em"),
        "f1": averages.get("f1"),
        "precision": averages.get("precision"),
        "recall": averages.get("recall"),
        "retrieval_recall": averages.get("retrievalRecall"),
        "llm_judge_acc": None,
        "dauer_s": averages.get("duration"),
        "reranker": "-",
        "datei": str(path.relative_to(REPO_ROOT)),
    }


def parse_vector_rag(path: Path, data: dict) -> dict:
    """Format B: VectorRAG HotpotQA-Runs, Baseline & reranked."""
    metrics = data.get("overall_metrics", {})
    is_baseline_dir = "baseline" in path.parts and "reranker_enabled" not in data
    reranker_enabled = data.get("reranker_enabled")
    if reranker_enabled is None:
        reranker_label = "-"
    elif reranker_enabled:
        reranker_label = f"ja ({data.get('reranker_model', '?')})"
    else:
        reranker_label = "nein"

    run_time = None
    ts = data.get("timestamp")
    if ts:
        try:
            run_time = datetime.fromisoformat(ts)
        except ValueError:
            run_time = None
    if run_time is None:
        run_time = datetime.fromtimestamp(path.stat().st_mtime)

    methode = "VectorRAG (baseline)" if is_baseline_dir else "VectorRAG"

    return {
        "datum": run_time,
        "methode": methode,
        "parameter": f"EvidenceNum={data.get('docs_per_question_config')}",
        "modell": data.get("model"),
        "n_fragen": data.get("total_tests"),
        "em": metrics.get("avg_em"),
        "f1": metrics.get("avg_f1"),
        "precision": metrics.get("avg_precision"),
        "recall": metrics.get("avg_recall"),
        "retrieval_recall": metrics.get("avg_retrieval_recall_at_k"),
        "llm_judge_acc": metrics.get("llm_judge_accuracy"),
        "dauer_s": metrics.get("avg_duration_seconds"),
        "reranker": reranker_label,
        "datei": str(path.relative_to(REPO_ROOT)),
    }


def parse_file(path: Path) -> dict | None:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"WARNUNG: {path} konnte nicht gelesen werden ({exc})")
        return None

    if "averages" in data and "results" in data:
        return parse_graph_rag(path, data)
    if "overall_metrics" in data:
        return parse_vector_rag(path, data)

    print(f"WARNUNG: unbekanntes Format in {path}, wird uebersprungen")
    return None


def build_table(rows: list[dict]) -> str:
    rows = sorted(rows, key=lambda r: r["datum"] or datetime.min)

    header_row = (
        "| Datum | Methode | Parameter | Modell | #Fragen | EM | F1 | Precision "
        "| Recall | Retrieval-Recall | LLM-Judge-Acc | Reranker | Ø Dauer (s) | Quelldatei |"
    )
    separator_row = "| " + " | ".join(["---"] * 14) + " |"
    lines = [header_row, separator_row]
    for r in rows:
        datum_str = r["datum"].strftime("%Y-%m-%d %H:%M") if r["datum"] else "-"
        lines.append(
            "| "
            + " | ".join(
                [
                    datum_str,
                    fmt(r["methode"]),
                    fmt(r["parameter"]),
                    fmt(r["modell"]),
                    fmt(r["n_fragen"], 0),
                    fmt(r["em"]),
                    fmt(r["f1"]),
                    fmt(r["precision"]),
                    fmt(r["recall"]),
                    fmt(r["retrieval_recall"]),
                    fmt(r["llm_judge_acc"]),
                    fmt(r["reranker"]),
                    fmt(r["dauer_s"], 2),
                    f"`{r['datei']}`",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    files = find_result_files()
    print(f"{len(files)} results_*.json Dateien gefunden.")

    rows = []
    for path in files:
        row = parse_file(path)
        if row:
            rows.append(row)

    table = build_table(rows)

    content = (
        "# Experiment-Log\n\n"
        "Automatisch generierte Uebersicht aller HotpotQA-Benchmark-Runs. "
        "**Nicht manuell bearbeiten** -- stattdessen `python3 tools/build_experiment_log.py` "
        "erneut ausfuehren, nachdem ein neuer Run in einem der durchsuchten Ordner "
        f"({', '.join(SEARCH_DIRS)}) eine `results_*.json` Datei abgelegt hat.\n\n"
        f"Zuletzt aktualisiert: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
        f"{len(rows)} Runs erfasst.\n\n"
        + table
        + "\n## Hinweise\n\n"
        "- `Retrieval-Recall` ist bei GraphRAG-Runs der Anteil gefundener Gold-Titel "
        "(`retrievalRecall`), bei VectorRAG-Runs `avg_retrieval_recall_at_k`. Die beiden "
        "Zahlen sind nicht 1:1 vergleichbar, da die Grundgesamtheit unterschiedlich "
        "definiert ist -- fuer einen fairen Vergleich im gleichen Diagramm gegenrechnen.\n"
        "- `LLM-Judge-Acc` existiert nur bei VectorRAG-Runs (LLM-as-a-judge Bewertung "
        "zusaetzlich zu EM/F1); bei GraphRAG-Runs steht `-`.\n"
        "- Die vier Baseline-Dateien unter `datenaufbereiten/baseline/` laufen ohne "
        "Reranker und mit dem vollstaendigen Validation-Split; die Dateien unter "
        "`hotpotqa_bench/vector_rag/app/thesisa/` sind kleinere, gezielte Runs "
        "(teilweise mit Reranker) fuer Parametertests.\n"
    )

    OUTPUT_FILE.write_text(content, encoding="utf-8")
    print(f"Geschrieben: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
