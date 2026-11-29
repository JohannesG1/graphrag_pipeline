# Prüfstand (`lab/`)

Relative Verbesserungen an Indexierung und Retrieval an einem **Fragen-Subset**
messen: ohne laufendes Neo4j, ohne Chroma, ohne LLM-Aufruf, in Sekunden statt
Stunden.

Konzeptdokument mit Begründung und Kostenrechnung:
<https://claude.ai/code/artifact/b9c74400-b92b-457d-a3d7-38435a94a0b2>

## Der Loop in vier Befehlen

```powershell
$env:PYTHONPATH = "graphRagPipeline\core;graphRagPipeline\core\application"
$py = ".\.venv\Scripts\python.exe"

# 1. Fragenset einmal ziehen und einfrieren (K=1000 Korpus, N=150 Evalfragen)
& $py -m lab.cli questions build --out lab-questions\hotpot_n150.json

# 2. Fragevektoren und LLM-Ausgaben einmal aufzeichnen  -- der einzige Schritt mit Netz
& $py -m lab.cli record --cells lab-cells\sweep.json `
      --questions lab-questions\hotpot_n150.json --cache lab-cache

# 3. Messen -- offline, deterministisch, wiederholbar
& $py -m lab.cli eval --cells lab-cells\sweep.json `
      --questions lab-questions\hotpot_n150.json --cache lab-cache `
      --ks 2,3,5,10 --out lab-runs\2026-08-28

# 4. Gepaart vergleichen
& $py -m lab.cli compare --records lab-runs\2026-08-28\records.jsonl --baseline base
```

Schritt 2 kostet einen API-Aufruf je Frage und Instruktionsvariante — bei 150
Fragen und HippoRAG 2 also 300 Embeddings, einmalig. Danach ist jeder weitere
Lauf gratis und liefert bei identischer Eingabe identische Zahlen.

## Was der Vergleich ausgibt

```
base  ->  pw15
------------------------------------------------------------------------------
  k=2   recall  0.5312 -> 0.6104  Delta +0.0792 [+0.0312, +0.1250]  W/L/T 31/6/113  besser
  k=5   recall  0.7967 -> 0.8071  Delta +0.0104 [-0.0208, +0.0417]  W/L/T 12/9/129  kein belegter Unterschied
```

Gepaart, nicht unabhängig: beide Zellen beantworten dieselben Fragen. Das
Bootstrap-Intervall über die frageweisen Differenzen ist deshalb eng genug,
dass 150 Fragen Unterschiede ab rund **0,04 RR@k** auflösen. Liegt der erwartete
Effekt darunter, sagt der Prüfstand ehrlich „kein belegter Unterschied" — dann
hilft nur der 1000er-Lauf. `detectable_delta()` beziffert die Auflösung eines
Sets vorab.

Metriken je k: `recall` (identisch mit `KgEval.compute_retrieval_recall`),
`hit`, `full`, `mrr`, `zero_gold_rate`, dazu die Aufschlüsselung nach
Fragetyp. **MRR ist kein Beiwerk:** eine Änderung, die nur umsortiert, ist an
Recall@k unsichtbar und an MRR sofort zu sehen — das ist der Unterschied
zwischen „Gold-Passage fehlt im Kandidatenpool" und „nur falsch sortiert".

## Zellen

Eine Zelle ist Snapshot + Backend + Konstruktor- und Anfrageparameter. Weil der
**Snapshot Teil der Zelle** ist, deckt dieselbe Datei beide Vergleichsrichtungen
ab:

```json
{
  "defaults": {
    "snapshot": "lab-snapshots/hotpot1000",
    "backend": "hippo2",
    "retrieve": {"enable_rerank": false, "enable_triple_filter": false}
  },
  "cells": [
    {"name": "base"},
    {"name": "pw15",       "retriever": {"passage_node_weight": 15.0}},
    {"name": "edge_const", "retriever": {"relation_edge_weight_mode": "constant"}},
    {"name": "instr_base", "retriever": {"passage_instruction": "baseline"}},
    {"name": "merged_idx", "snapshot": "lab-snapshots/hotpot1000-merged"}
  ]
}
```

Die ersten vier variieren das Retrieval, die letzte die Indexierung. `sweep()`
erzeugt so eine Liste programmatisch und behält die Kontrollzelle an erster
Stelle.

Backends: `hippo2`, `light`, `hippo1`, `pathrag`, `qasa`. Nur `hippo2` mit
abgeschaltetem Reranker und Tripelfilter kommt ohne aufgezeichnete LLM-Ausgaben
aus; `cell.uses_llm` sagt es je Zelle.

## Indexierungsvergleiche ohne Neuindexierung

`lab derive` leitet aus einem Snapshot einen zweiten mit verändertem Graphen ab:

```powershell
& $py -m lab.cli derive lab-snapshots\hotpot1000 --out lab-snapshots\hotpot1000-merged --merge-aliases
& $py -m lab.cli derive lab-snapshots\hotpot1000 --out lab-snapshots\hotpot1000-m2   --min-mentions 2
```

- `--merge-aliases` fasst Entitäten mit gleichem kanonischem Namen zusammen.
  Der Retrieval-Pfad kollabiert Aliase bereits bei der Suche
  (`_search_nodes`), der Graph selbst nicht: „Titan" und „titan" bleiben zwei
  Knoten, teilen ihre Quellchunks nicht und verteilen die PPR-Masse auf zwei
  Stellen. Die Ableitung beantwortet, was es brächte, das schon beim Indexieren
  zu tun.
- `--min-mentions` verwirft einmal belegte Relationen.
- `--cap-entity-sources` kappt die Quellchunkliste je Entität.

**Grenze:** Das deckt alles ab, was nachträglich auf dem fertigen Graphen
operiert. Ein anderer Extraktionsprompt, eine andere Ontologie oder ein anderes
Chunking gehören nicht dazu — die brauchen einen echten Indexierungslauf
(Stufe 3) oder einen zweiten Export.

## Das Fragenset: K und N sind zwei Zahlen

`--corpus-questions` (K) bestimmt den Korpus, `--eval-questions` (N) die
gestellten Fragen, N ⊂ K. Ein Korpus aus nur 150 Fragen umfasst ~1.500 Passagen
und macht Retrieval künstlich leicht — genau der Korpuseffekt, der im Projekt
schon einmal mit +0,05 bis +0,07 Recall gemessen wurde. Empfehlung: K=1000
(≈9.800 Absätze, der Korpus der publizierten HippoRAG-2-Zahlen), N=150,
stratifiziert nach `type` und größenproportional (HotpotQA ist ~80 % bridge).

Der Runner verwirft Fragen, deren Gold-Titel nicht vollständig im Korpus
liegen, und sagt wie viele. Das ist Absicht: ein fehlender Gold-Titel deckelt
den Recall dieser Frage, und der Vergleich zweier Zellen misst dann teilweise
die Lücke im Index statt den Unterschied im Retrieval.

```powershell
& $py -m lab.cli questions describe --path lab-questions\hotpot_n150.json `
      --snapshot lab-snapshots\hotpot1000
```

## Aufzeichnen und Abspielen

Der Schlüssel ist der **exakte Anfragetext**, also inklusive
`Instruct: …`-Präfix. HippoRAG 2 bettet je Anfrage zwei verschiedene Texte ein,
`passage_instruction=baseline` erzeugt einen dritten — ein Speicher, der nur die
rohe Frage kennt, könnte diese Ablation nicht bedienen. Ein erneuter
`record`-Lauf über dasselbe Set kostet nichts; nur neue Fragen oder eine neue
Instruktionsvariante erzeugen Verkehr.

Fehlt eine Aufzeichnung, ist das ein **Fehler** und kein Rückfall auf einen
Nullvektor oder eine leere Keywordliste — beides liefe durch und würde eine
andere Konfiguration messen als im Zellnamen steht.

## Aufbau

| Datei | Inhalt |
| --- | --- |
| `snapshot.py` | Format, `save_snapshot` / `load_snapshot`, Vektorblöcke |
| `storage.py` | `SnapshotLightRagStorage` — das `LightRagStorage`-Protocol |
| `graph_reader.py` | `SnapshotGraphReader` (HippoRAG/PathRAG) und `SnapshotQasaGraphReader` |
| `export_neo4j.py` | Neo4j → Snapshot, seitenweise, ohne LLM |
| `transform.py` | Abgeleitete Snapshots für Indexierungsvergleiche |
| `synthetic.py` | Deterministischer Miniaturkorpus samt Fragen und Embedder |
| `similarity.py` | Kosinus per Matmul, Score-Konvention, Rangfolge |
| `questions.py` | Fragensets, Stratifizierung, Abdeckungsprüfung |
| `recording.py` | Aufzeichnen und Abspielen von Fragevektoren und LLM-Ausgaben |
| `cells.py` | Zellen, Zellendateien, Sweeps |
| `runner.py` | Zellen über ein Fragenset fahren, Records lesen/schreiben |
| `evaluation.py` | RR@k, Hit@k, Full@k, MRR, Nullgold-Quote, nach Typ |
| `statistics.py` | Gepaarter Bootstrap, Win/Loss/Tie, Auflösungsvermögen |
| `factories.py` | Verdrahtet die fünf Backends gegen einen Snapshot |
| `cli.py` | `export`/`describe`/`check`/`synthetic`/`derive`/`questions`/`record`/`eval`/`compare` |

## Snapshot-Format

Ein Verzeichnis. Die Zeilenreihenfolge der JSONL-Dateien entspricht der
Zeilenreihenfolge der zugehörigen Vektormatrix — das ist die Invariante, auf
der die gesamte Suche aufsetzt.

```
manifest.json               Format, Dimension, dtype, Score-Konvention, Zählungen
documents.jsonl             LightRagDocument, eins pro Zeile
chunks.jsonl                LightRagChunk ohne embedding
entities.jsonl              LightRagEntity ohne embedding
relations.jsonl             LightRagRelation ohne embedding/triple_embedding
vectors_{kind}.npy          Matrix [n, dim]; kind ∈ chunk|entity|relation|relation_triple
usable_{kind}.npy           bool[n] — trennt "kein Vektor" von "Nullvektor"
```

**Größe:** n · dim · 4 Byte je Matrix. Für einen HotpotQA-Index mit ~10.000
Chunks, ~40.000 Entitäten und ~50.000 Relationen (zwei Vektoren je Relation)
grob 1,5 GB. Snapshots gehören deshalb **nicht** ins Repository —
`lab-snapshots/` steht in der `.gitignore`. `--dtype float16` halbiert die
Datei, spart aber keinen Arbeitsspeicher: beim Laden wird ohnehin auf float32
hochgezogen, weil das Matmul dort läuft.

**Gemessene Suchlatenz** (float32, 2560 Dimensionen):

| Matrix | Größe | je Suche |
| --- | ---: | ---: |
| 10.000 Zeilen | 102 MB | 2,4 ms |
| 50.000 Zeilen | 512 MB | 17,5 ms |

Eine HippoRAG-2-Anfrage macht eine Tripel- und eine Chunksuche plus PPR, liegt
also bei 25–50 ms. Zum Vergleich: 4.200 ms Retrieval je Frage im heutigen Lauf
gegen den Core (`bench/graph_rag/results_20_8/`, n=1000, k=5). Ein Sweep über
150 Fragen × 4 k-Werte × 5 Zellen liegt damit in der Größenordnung einer Minute.

## Was noch nicht verifiziert ist

**Der Neo4j-Export ist nie gegen eine laufende Datenbank gelaufen.** Die
Cypher-Abfragen sind Zeile für Zeile gegen `lightRag/storage.py` und
`hippoRagRetrieval/storage.py` abgeglichen, die Mechanik drumherum
(Paginierung, memmap, Modellvalidierung, Manifest) ist mit einer
Fake-Connection getestet — die Abfragen selbst sind es nicht.

**Erster Lauf deshalb:**

1. `lab.cli export --out <dir>` — bei einem großen Index zuerst mit
   `--page-size 50` und die Zählungen gegen die Datenbank prüfen.
2. `$env:LAB_CONFORMANCE_SNAPSHOT = "<dir>"`, dann
   `python -m unittest test_neo4j_conformance -v` aus `test/lab`.
3. Erst wenn der grün ist, sind Prüfstandzahlen belastbar.

Der Konformitätstest ist das Fundament, nicht das Extra: Liefert der Snapshot
eine andere Rangfolge als `Neo4jLightRagStorage`, misst jeder Prüfstandlauf
lautlos etwas anderes als die Produktion.

## Bewusste Abweichungen vom Test-Double

`test/lightRag/test_support/in_memory_storage.py` ist die Referenz für die
Auswahllogik, **nicht** für das Verhalten gegen Neo4j. Drei Unterschiede sind
auf einem Miniaturgraphen unsichtbar und auf einem echten Korpus
rangfolgeverändernd:

1. **Score-Skala.** Neo4j liefert über `db.index.vector.queryNodes` und
   `vector.similarity.cosine` nicht den rohen Kosinus, sondern `(1 + cos) / 2`;
   Orthogonalität ist dort 0,5 statt 0,0. `lightRag/storage.py::_cosine` klemmt
   dagegen auf [0, 1]. Solange beide Skalen im Umlauf sind, bedeutet
   `LightRagRetriever.min_vector_score = 0.2` zwei verschiedene Dinge. Der
   Prüfstand nutzt standardmäßig `neo4j`, umschaltbar über
   `--score-convention raw`. `qasaRetrieval/storage.py::normalized_cosine_to_raw_gate`
   rechnet inzwischen mit derselben Annahme — geprüft gegen die eigene Instanz
   ist sie weiterhin nicht.
2. **Gleichnamige Entitäten.** `_search_nodes` holt `top_k * 3` Kandidaten und
   behält je kanonischem Namen den bestbewerteten. Ohne diesen Schritt belegen
   Alias-Dubletten mehrere Top-k-Plätze.
3. **Vektorsuche in reinem Python.** `_cosine` des Doubles ist eine Schleife;
   bei 50.000 Relationen à 2560 Dimensionen sind das ~128 Mio. Float-Operationen
   je Anfrage. Der Snapshot-Storage ist deshalb keine Unterklasse.

Kleinere dokumentierte Unterschiede: Chunks ohne vergleichbaren Vektor landen
bei den Chunk-Kandidaten am Ende (Cypher zöge NULL bei `ORDER BY DESC` nach
vorn — bei QASA ist genau dieses Verhalten dagegen absichtlich nachgebaut, weil
es dort den Grad-Deckel beeinflusst), und der Rückfall auf gemeinsame
Quellchunks einer Relation wird sortiert zurückgegeben, weil Cypher dort keine
Reihenfolge zusichert.

## Tests

```powershell
$env:PYTHONPATH = "graphRagPipeline\core;graphRagPipeline\core\application"
& .\.venv\Scripts\python.exe -m unittest discover `
    -s graphRagPipeline\core\test\lab -t graphRagPipeline\core\test\lab
```

131 Tests, Laufzeit unter einer Sekunde. Sieben davon sind die
Konformitätstests; sie überspringen sich selbst, solange
`LAB_CONFORMANCE_SNAPSHOT` fehlt oder der Neo4j-Port nicht antwortet. Der Port
wird per Socket mit 2 Sekunden Timeout geprüft und nicht über
`getDbConnection()` — die Factory wartet per Default 120 Sekunden und würde die
Testsammlung bei kaputter Datenbank minutenlang blockieren.

`-t` muss mitgegeben werden: ohne eigenes Top-Level-Verzeichnis würde
`unittest` die Testdateien als Paket `lab.*` importieren und mit diesem Paket
kollidieren.

## Nächste Stufe

3. Replay-Cache auch über `ChatCompletionClient` **und** den
   Indexierungspfad — dann werden auch Extraktions- und Ontologieänderungen
   billig, und `derive` braucht seine Einschränkung nicht mehr.
4. Golden-Files als Sekunden-Regressionstest und `lab serve` als warmer
   Prozess für interaktives Ausprobieren.
