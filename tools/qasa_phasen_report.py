"""Phasenzeiten und Zaehler aus den QASA-Diagnosen eines Benchmarklaufs.

Liest `retrieval_diagnostics.execution.phase_seconds` je Frage aus einer
`results_*.json` und berichtet Median, p90 und Summe je Phase - dieselben
Kennzahlen, mit denen die Kostenstellen am 2026-09-18 bestimmt wurden.

Mit zwei Dateien vergleicht es beide Laeufe spaltenweise, etwa 2560 gegen 512
Embedding-Dimensionen. Die Summe ist dabei die aussagekraeftige Groesse, sofern
beide Laeufe gleich viele Fragen beantwortet haben; die Fragezahl steht im Kopf.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def _quantil(werte: list[float], anteil: float) -> float:
    if not werte:
        return 0.0
    sortiert = sorted(werte)
    index = min(int(round(anteil * (len(sortiert) - 1))), len(sortiert) - 1)
    return sortiert[index]


def _eintraege(pfad: Path) -> list[dict[str, Any]]:
    daten = json.loads(pfad.read_text(encoding="utf-8"))
    return daten["results"] if isinstance(daten, dict) else daten


def auswerten(pfad: Path) -> dict[str, Any]:
    """Sammelt Phasenzeiten, Zaehler und QASA-Kennzahlen eines Laufs."""
    phasen: dict[str, list[float]] = {}
    zaehler: dict[str, int] = {}
    aktive_knoten: list[int] = []
    gedeckelt = 0
    mit_diagnose = 0
    gesamtdauer: list[float] = []

    for eintrag in _eintraege(pfad):
        diagnose = eintrag.get("retrieval_diagnostics") or {}
        ausfuehrung = diagnose.get("execution") or {}
        if not ausfuehrung:
            continue
        mit_diagnose += 1

        for name, sekunden in (ausfuehrung.get("phase_seconds") or {}).items():
            phasen.setdefault(name, []).append(float(sekunden))
        for name, wert in (ausfuehrung.get("counters") or {}).items():
            zaehler[name] = zaehler.get(name, 0) + int(wert)
        if ausfuehrung.get("elapsed_seconds") is not None:
            gesamtdauer.append(float(ausfuehrung["elapsed_seconds"]))

        qasa = diagnose.get("qasa") or {}
        if qasa.get("active_node_count") is not None:
            aktive_knoten.append(int(qasa["active_node_count"]))
        if qasa.get("active_nodes_truncated"):
            gedeckelt += 1

    return {
        "datei": pfad.name,
        "fragen_gesamt": len(_eintraege(pfad)),
        "fragen_mit_diagnose": mit_diagnose,
        "elapsed_median": round(statistics.median(gesamtdauer), 3) if gesamtdauer else 0.0,
        "elapsed_summe": round(sum(gesamtdauer), 1),
        "phasen": {
            name: {
                "median": round(statistics.median(werte), 2),
                "p90": round(_quantil(werte, 0.90), 2),
                "summe": round(sum(werte), 1),
            }
            for name, werte in phasen.items()
        },
        "zaehler": zaehler,
        "aktive_knoten_median": statistics.median(aktive_knoten) if aktive_knoten else 0,
        "aktive_knoten_max": max(aktive_knoten) if aktive_knoten else 0,
        "fragen_am_knotendeckel": gedeckelt,
    }


def _tabelle(berichte: list[dict[str, Any]]) -> str:
    """Phasen nach Summe des ersten Laufs sortiert, Spalten je Datei."""
    namen = list(dict.fromkeys(name for b in berichte for name in b["phasen"]))
    if not namen:
        # Nur der QASA-Adapter reicht retrieval_diagnostics durch; andere Backends nicht.
        return (
            "Keine Phasenzeiten gefunden - die Datei enthaelt kein "
            "'retrieval_diagnostics'. Das liefert nur der QASA-Adapter."
        )
    namen.sort(key=lambda n: -berichte[0]["phasen"].get(n, {}).get("summe", 0))

    breite = max(len(n) for n in namen) + 2
    kopf = "Phase".ljust(breite)
    for bericht in berichte:
        kopf += f"{'Median':>9}{'p90':>9}{'Summe':>11}"
    zeilen = [kopf, "-" * len(kopf)]
    for name in namen:
        zeile = name.ljust(breite)
        for bericht in berichte:
            werte = bericht["phasen"].get(name)
            if werte is None:
                zeile += f"{'-':>9}{'-':>9}{'-':>11}"
            else:
                zeile += f"{werte['median']:>9}{werte['p90']:>9}{werte['summe']:>11}"
        zeilen.append(zeile)
    return "\n".join(zeilen)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dateien", nargs="+", help="eine oder zwei results_*.json")
    parser.add_argument("--json", action="store_true", help="Rohbericht als JSON ausgeben")
    args = parser.parse_args()

    berichte = [auswerten(Path(datei)) for datei in args.dateien]

    if args.json:
        print(json.dumps(berichte, indent=2, ensure_ascii=False))
        return 0

    for bericht in berichte:
        print(
            f"{bericht['datei']}\n"
            f"  {bericht['fragen_mit_diagnose']} von {bericht['fragen_gesamt']} Fragen mit Diagnose, "
            f"elapsed Median {bericht['elapsed_median']}s, Summe {bericht['elapsed_summe']}s\n"
            f"  aktive Knoten Median {bericht['aktive_knoten_median']}, max {bericht['aktive_knoten_max']}, "
            f"am Deckel in {bericht['fragen_am_knotendeckel']} Fragen"
        )
    print()
    print(_tabelle(berichte))
    print()

    namen = list(dict.fromkeys(name for b in berichte for name in b["zaehler"]))
    if not namen:
        return 0
    breite = max(len(n) for n in namen) + 2
    print("Zaehler".ljust(breite) + "".join(f"{b['datei'][:18]:>20}" for b in berichte))
    for name in namen:
        zeile = name.ljust(breite)
        for bericht in berichte:
            zeile += f"{bericht['zaehler'].get(name, 0):>20}"
        print(zeile)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
