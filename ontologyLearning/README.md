# ontologyLearning

Erzeugt aus beliebig langen Dokumenten eine Domaenenontologie in Turtle.
Eigenstaendige Anwendung neben `graphRagPipeline/` und `bench/`: eigener
FastAPI-Service, eigenes Streamlit-Upload-UI, eigene `requirements.txt`. Der
Core wird nicht importiert und nicht veraendert.

## Ansatz

Die Aufteilung folgt der gemessenen Leistungsgrenze heutiger Verfahren: LLMs
sind stark bei Terminologie und Konzeptualisierung und schwach bei Axiomen,
Disjunktheit und Hierarchietiefe. Also wird die Termschicht gelernt, die obere
Klassenebene vorgegeben und alles Strukturelle deterministisch nachbereitet.

```
Dokument
  1 Ingestion      Ueberschriftenpfad je Chunk erhalten
  2 Extraktion     Terme, Definitionen, Belege je Chunk        (LLM, 1 Aufruf/Chunk)
  3 Abstraktion    Varianten korpusweit zusammenfuehren        (deterministisch, LLM nur bei Blockkonflikt)
  4 Taxonomie      subClassOf je Oberklasse                    (LLM, danach Zyklen/Reduktion deterministisch)
  5 Relationen     Objekteigenschaften mit Domain und Range    (LLM je dichtem Chunk)
  6 Serialisierung Turtle ueber rdflib                         (deterministisch)
  7 Validierung    Syntax, Zyklen, Waisen, Signaturen          (Reasoner optional)
```

Das Modell schreibt nie Turtle. Es liefert JSON, das gegen Pydantic-Modelle und
gegen die Oberklassenmenge des Profils geprueft wird; erst danach entsteht RDF.
Jede Aussage in der Datei ist damit auf genau eine Extraktionsentscheidung
zurueckfuehrbar.

## Profile

Ein Profil legt Sprache, Basis-IRI und die von Hand gesetzte Oberklassenebene
fest. Diese Ebene wird nicht gelernt: sie ist der Merge-Vertrag zwischen
mehreren Modulontologien. Nur wenn alle Module gegen dieselben Oberklassen
modellieren, lassen sie sich spaeter zusammenfuehren.

- `erp_manual` (deutsch) — Modul, Transaktion, Geschaeftsobjekt, Maske, Feld,
  Rolle, Vorgang, Schritt, Voraussetzung, Meldung, Einstellung, Kennzahl.
- `encyclopedic` (englisch) — Person, Organization, Location, Work, Event,
  Artifact, Concept, TemporalEntity, Quantity. Fuer HotpotQA.

Neue Profile kommen in `pipeline/profiles.py` dazu und brauchen keinen weiteren
Code.

## Bedienung

Umgebung: dieselben `LLM_*`-Variablen wie der Core, keine neuen. Ein eigener
Client liegt in `pipeline/llmio.py`, weil `core/application/llm` an den
Modulnamen `utils` und `objects` haengt, die auf dem Suchpfad dieser App
kollidieren wuerden.

```powershell
& ..\.venv\Scripts\pip.exe install -r requirements.txt

# Umfang und Aufrufzahl schaetzen, ohne einen einzigen LLM-Aufruf
& ..\.venv\Scripts\python.exe cli.py plan "..\tmp\hotpot_corpus\hotpotqa_corpus_001.txt"

# Kommandozeile, aus diesem Verzeichnis
& ..\.venv\Scripts\python.exe cli.py run "..\tmp\bhb\finanzbuchhaltung.pdf" --name Finanzbuchhaltung --profile erp_manual
& ..\.venv\Scripts\python.exe cli.py run "..\bench\graph_rag\hotpot_dev.json" --name HotpotQA --profile encyclopedic
& ..\.venv\Scripts\python.exe cli.py list
& ..\.venv\Scripts\python.exe cli.py resume 20260906-114147_finanzbuchhaltung
& ..\.venv\Scripts\python.exe cli.py show 20260906-114147_finanzbuchhaltung
& ..\.venv\Scripts\python.exe cli.py export-core 20260906-114147_finanzbuchhaltung

# Service und Upload-Oberflaeche
& ..\.venv\Scripts\python.exe -m uvicorn api.main:app --port 8100
& ..\.venv\Scripts\python.exe -m streamlit run ui\app.py
```

`startup.ps1` startet beides zusammen.

## Lauf-Ordner und Wiederaufnahme

Jeder Lauf liegt unter `runs/<zeitstempel>_<name>/`:

| Datei | Inhalt |
| --- | --- |
| `manifest.json` | Profil, Dokumente, Stufenstand — einzige Quelle fuer Resume |
| `chunks.jsonl` | Stufe 1 |
| `terms.jsonl` / `terms.done` | Stufe 2, je Chunk eine Zeile plus Fortschrittsmarke |
| `classes.json` | Stufe 3 |
| `taxonomy.json` | Stufe 4 |
| `relations.json` | Stufe 5 |
| `ontology.json` / `ontology.ttl` | Stufe 6 |
| `validation.json` | Stufe 7 |

Stufe 2 schreibt die Marke erst nach dem Ergebnis. Ein Abbruch nach 4000 von
9000 Chunks kostet damit hoechstens einen Chunk, nicht den Lauf. `resume` holt
nur die fehlenden nach.

## Kostenordnung

Ein LLM-Aufruf je Chunk in Stufe 2, je dichtem Chunk in Stufe 5, dazu wenige
Aufrufe je Block in Stufe 3 und je Batch in Stufe 4. Stufe 2 und Stufe 5 laufen
parallel (`--workers`, Vorgabe 8); Stufe 5 laesst sich ueber
`--max-relation-chunks` deckeln, die dichtesten Abschnitte kommen zuerst.

`cli.py plan` nennt die Zahlen vor dem Lauf. **Die Chunkgroesse wirkt nur auf
Fliesstext.** Ein Abschnitt kuerzer als `--chunk-size` wird ein Chunk, egal wie
gross der Parameter steht -- beim HotpotQA-Korpus mit einer Ueberschrift je
Absatz ist die Chunkzahl deshalb konstant gleich der Absatzzahl.

Gemessen an synthetischen 10-MB-Dateien (`plan`, 8 Worker, 3 s je Aufruf
angenommen):

| Form | Chunkgroesse 400 / 700 / 1000 | Aufrufe Stufe 2 |
| --- | --- | --- |
| HotpotQA, eine Ueberschrift je Absatz | 18.000 / 18.000 / 18.000 | 18.000, ca. 1,9 h |
| Handbuch, lange Abschnitte | 4.800 / 2.400 / 2.400 | 2.400, ca. 0,2 h |

**Nicht mit 7000 Seiten anfangen.** Ein Modul vollstaendig durchziehen, Kosten
und Validierungsbericht ansehen, dann hochrechnen.

## Validierung

`rdflib` prueft die Syntax, danach laufen deterministische Pruefungen:
subClassOf-Zyklen, Klassen ohne Anschluss an eine Oberklasse, Domain oder Range
ausserhalb des Klassenraums, mehrdeutige Property-Signaturen (in OWL ein
Schnitt, nicht eine Vereinigung), doppelte Labels, flache Hierarchie, Klassen
ohne Definition. `--reasoner` schaltet HermiT ueber `owlready2` zu und braucht
eine Java-Runtime; ohne sie gibt es eine Warnung statt eines Fehlers.

## Tests

```powershell
& ..\.venv\Scripts\python.exe -m unittest discover -s tests -t . -v
```

`tests/test_pipeline.py` deckt die Stufen 1 bis 5 ohne rdflib ab,
`tests/test_serialization.py` Serialisierung, Validierung und den Gesamtlauf.
Beide laufen ueber `tests/fakes.py` ohne Netz und ohne Modellaufruf.

## Ergebnis im GraphRAG-Prototyp verwenden

`cli.py export-core <lauf-id>` schreibt `learned_ontology.py`: dieselbe Form,
die `Indexing_onthologie/ontology.py` erwartet, als Python-Modul statt Turtle --
der Core kennt keine RDF-Bibliothek und soll keinen Laufzeitparser bekommen.
Der Export ergaenzt, was der Core voraussetzt: die Wurzelklasse `entity` als
`class_fallback` und die Relation `related_to` als `relation_fallback`; die
Oberklassen des Profils haengen unter `entity`, die gelernten Klassen unter
ihrem Elternteil aus der Taxonomie. Relationen, deren Domain oder Range nicht im
Klassenraum liegt, fallen weg statt die Validierung des Cores zu sprengen.

Danach im Core:

1. `learned_ontology.py` nach
   `graphRagPipeline/core/application/Indexing_onthologie/` kopieren.
2. In `indexingTyped/typedIndexing.py` die beiden Vorgaben
   `ontology: HardcodedOntology = HEAVY_REFINED_ONTOLOGY` auf
   `LEARNED_ONTOLOGY` umstellen.
3. **In einer eigenen Datenbank oder einem eigenen Namespace neu indexieren.**
   Eine andere Ontologie ist ein anderer Index; die vorhandenen Ergebnisse
   bleiben sonst nicht vergleichbar.

## Was noch fehlt

- Modul-Merge und Ontology Matching zwischen mehreren Modulontologien
  (Alignment gegen die gemeinsame Oberklassenebene, OLaLa- oder LogMap-Prinzip).
- Competency Questions als Evaluationsstufe mit SPARQL-Pruefung.
- Versionierung ueber ERP-Releasestaende hinweg.
