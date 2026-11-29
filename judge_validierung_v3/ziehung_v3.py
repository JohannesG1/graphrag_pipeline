"""Zieht zusätzliche MACH-Antworten nach Fragetyp und Gemma-Urteil."""

import json
import random
from collections import Counter
from pathlib import Path


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
OLD_KEY = ROOT / "judge_validierung" / "schluessel.json"
BENCH = ROOT / "bench" / "bench_mach_context"
STARTWERT = 20261111
ZIELGROESSEN = {"bridge": 20, "comparison": 12, "fact": 12}
URTEILE = ("no", "partial", "yes")
VERFAHREN = {
    "vektor": ("results_1200_updated_questions_vector", "*k_5_MachContextVectorRetriever*reranked*.json"),
    "hipporag2": (
        "results_1200_updated_questions_graphrag_ontology_not_mach_specific_indexing_reranking",
        "*k_5_MachContextPureHippoRag2*.json",
    ),
}
ERWARTET_NEU = {"vektor": 71, "hipporag2": 72}
MAX_ABWEICHUNG = 10
AUSGABEN = ("faelle_v3.jsonl", "schluessel_v3.json", "ZIEHUNG.md")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_path(procedure, old_key):
    directory, pattern = VERFAHREN[procedure]
    matches = sorted((BENCH / directory).glob(pattern))
    expected_name = Path(old_key["mach_quellen"][procedure]).name
    selected = [path for path in matches if path.name == expected_name]
    if len(selected) != 1:
        raise ValueError(f"Quelle für {procedure} nicht eindeutig oder nicht gefunden")
    return selected[0]


def passage_texts(passages):
    if not isinstance(passages, list):
        raise ValueError("Gold-Passagen sind keine Liste")
    texts = []
    for passage in passages:
        value = passage["text"] if isinstance(passage, dict) else passage
        if not isinstance(value, str):
            raise ValueError("Gold-Passage ohne Text")
        texts.append(value)
    return texts


def load_sources(old_key):
    paths = {}
    data = {}
    for procedure in VERFAHREN:
        path = source_path(procedure, old_key)
        rows = read_json(path)["results"]
        if len(rows) != 1200 or len({row["id"] for row in rows}) != 1200:
            raise ValueError(f"Quelle {procedure} enthält nicht 1.200 eindeutige Antworten")
        if any(row["type"] not in ZIELGROESSEN or row["llm_judge"] not in URTEILE for row in rows):
            raise ValueError(f"Ungültige Zellenwerte in {procedure}")
        for row in rows:
            if not all(isinstance(row[field], str) for field in
                       ("question", "reference_answer", "generated_answer")):
                raise ValueError(f"Antwortfelder in {procedure} fehlen")
            passage_texts(row["gold_passages"])
        paths[procedure] = path.relative_to(ROOT).as_posix()
        data[procedure] = {row["id"]: row for row in rows}
    return paths, data


def old_counts(old_key, data):
    pairs = set()
    counts = Counter()
    for item in old_key["mach"].values():
        procedure, qid = item["verfahren"], item["qid"]
        pair = (procedure, qid)
        if pair in pairs or procedure not in data or qid not in data[procedure]:
            raise ValueError("Alte MACH-Stichprobe enthält doppelte oder unbekannte Antwort")
        source = data[procedure][qid]
        if (item["typ"], item["gemma"]) != (source["type"], source["llm_judge"]):
            raise ValueError("Alte Stichprobe und Ergebnisquelle widersprechen sich")
        pairs.add(pair)
        counts[(procedure, item["typ"], item["gemma"])] += 1
    if len(pairs) != 120:
        raise ValueError("Alte MACH-Stichprobe umfasst nicht 120 Antworten")
    return pairs, counts


def draw(data, old_pairs, existing):
    rng = random.Random(STARTWERT)
    population = Counter()
    for procedure, answers in data.items():
        population.update((procedure, row["type"], row["llm_judge"]) for row in answers.values())
    cells = sorted((procedure, typ, judgement) for procedure in VERFAHREN
                   for typ in ZIELGROESSEN for judgement in URTEILE)
    selected = []
    new_counts = Counter()
    for cell in cells:
        procedure, typ, judgement = cell
        target = min(ZIELGROESSEN[typ], population[cell])
        if existing[cell] > target:
            raise ValueError(f"Bisherige Stichprobe überschreitet die Zielgröße in {cell}")
        needed = target - existing[cell]
        candidates = sorted(qid for qid, row in data[procedure].items()
                            if (row["type"], row["llm_judge"]) == (typ, judgement)
                            and (procedure, qid) not in old_pairs)
        if len(candidates) < needed:
            raise ValueError(f"Zu wenige neue Antworten in {cell}")
        for qid in rng.sample(candidates, needed):
            selected.append((cell, qid))
            new_counts[cell] += 1
    totals = {procedure: sum(value for (name, _, _), value in new_counts.items() if name == procedure)
              for procedure in VERFAHREN}
    if any(abs(totals[name] - ERWARTET_NEU[name]) > MAX_ABWEICHUNG for name in VERFAHREN):
        raise ValueError(f"Unerwartete Zahl neuer Antworten: {totals}")
    rng.shuffle(selected)
    cases = []
    resolution = {}
    for (procedure, typ, judgement), qid in selected:
        fall_id = f"f_{rng.getrandbits(96):024x}"
        if fall_id in resolution:
            raise ValueError("Fall-ID ist doppelt")
        row = data[procedure][qid]
        cases.append({"fall_id": fall_id, "frage": row["question"],
                      "referenz": row["reference_answer"],
                      "gold_passagen": passage_texts(row["gold_passages"]),
                      "antwort": row["generated_answer"]})
        resolution[fall_id] = {"verfahren": procedure, "qid": qid, "typ": typ,
                               "gemma": judgement, "zelle": f"{typ}|{judgement}", "ziehung": 2}
    if len(cases) != len(resolution) or len({(v["verfahren"], v["qid"]) for v in resolution.values()}) != len(cases):
        raise ValueError("Fall-ID oder Antwortpaar ist doppelt")
    if any((v["verfahren"], v["qid"]) in old_pairs for v in resolution.values()):
        raise ValueError("Antwortpaar wurde bereits geprüft")
    if any(existing[cell] + new_counts[cell] != min(ZIELGROESSEN[cell[1]], population[cell]) for cell in cells):
        raise ValueError("Zellensumme verfehlt die Zielgröße")
    if any(set(case) != {"fall_id", "frage", "referenz", "gold_passagen", "antwort"} for case in cases):
        raise ValueError("Ein verblindeter Fall enthält unerwartete Felder")
    return cases, resolution, population, new_counts, cells, totals


def report(population, existing, new_counts, cells, totals, sources):
    lines = ["# Erweiterung der MACH-Judge-Stichprobe", "",
             f"Einheit ist eine generierte Antwort je Verfahren und Frage-ID. Startwert: {STARTWERT}. "
             "Die Zellen wurden lexikografisch nach Verfahren, Fragetyp und Gemma-Urteil mit einem "
             "`random.Random`-Objekt ohne Zurücklegen gezogen; anschließend wurden alle neuen Fälle "
             "mit demselben Generator gemischt. Bereits geprüfte Antworten zählen auf die Zielgröße an.", "",
             f"Ziel je bridge-Zelle: {ZIELGROESSEN['bridge']}; je fact- und comparison-Zelle: "
             f"{ZIELGROESSEN['fact']}. Bei kleinerer Population gilt deren vollständige Größe.", ""]
    for procedure in VERFAHREN:
        lines.extend([f"## {('Vektor-RAG' if procedure == 'vektor' else 'HippoRAG 2')}", "",
                      "| Zelle | Population | bisher geprüft | neu gezogen | Summe |",
                      "|---|---:|---:|---:|---:|"])
        for cell in cells:
            if cell[0] != procedure:
                continue
            lines.append(f"| {cell[1]} × {cell[2]} | {population[cell]} | {existing[cell]} | "
                         f"{new_counts[cell]} | {existing[cell] + new_counts[cell]} |")
        lines.extend([f"| **Gesamt** | **{sum(population[cell] for cell in cells if cell[0] == procedure)}** | "
                      f"**{sum(existing[cell] for cell in cells if cell[0] == procedure)}** | "
                      f"**{totals[procedure]}** | "
                      f"**{sum(existing[cell] + new_counts[cell] for cell in cells if cell[0] == procedure)}** |", ""])
    lines.extend(["Die Quellen sind:", "",
                  f"- Vektor-RAG: `{sources['vektor']}`",
                  f"- HippoRAG 2: `{sources['hipporag2']}`", ""])
    return "\n".join(lines)


def main():
    if any((BASE / filename).exists() for filename in AUSGABEN):
        raise FileExistsError("Die Ziehung wurde bereits ausgeführt")
    old_key = read_json(OLD_KEY)
    sources, data = load_sources(old_key)
    old_pairs, existing = old_counts(old_key, data)
    cases, resolution, population, new_counts, cells, totals = draw(data, old_pairs, existing)
    result_key = {
        "faelle": resolution,
        "population": {procedure: {f"{typ}|{judgement}": population[(procedure, typ, judgement)]
                                    for _, typ, judgement in cells if _ == procedure} for procedure in VERFAHREN},
        "bisher": {procedure: {f"{typ}|{judgement}": existing[(procedure, typ, judgement)]
                               for _, typ, judgement in cells if _ == procedure} for procedure in VERFAHREN},
        "startwert": STARTWERT,
        "zielgroessen": ZIELGROESSEN,
        "quellen": sources,
    }
    description = report(population, existing, new_counts, cells, totals, sources)
    with (BASE / "faelle_v3.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False) + "\n")
    with (BASE / "schluessel_v3.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result_key, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    with (BASE / "ZIEHUNG.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(description)
    print(f"Vektor-RAG: {totals['vektor']} neue Antworten")
    print(f"HippoRAG 2: {totals['hipporag2']} neue Antworten")


if __name__ == "__main__":
    main()
