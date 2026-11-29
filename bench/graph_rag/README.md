# Graph-Retrieval-Benchmark

## Ontologieauswahl fuer Unified

`ONTOLOGY` in `run_hotpotqa.py` legt fuer beide Unified-Adapter das Schema fest:
`small`, `refined`, `yago45` oder `dbpedia`. Der aktuelle Runner verwendet
`dbpedia`, passend zum Ausgabeordner `dbpedia_1000`. Direkt am Adapter geht es so:

```python
HippoRag2UnifiedRetriever(ontology="dbpedia", enable_rerank=False)
LightRagUnifiedRetriever(ontology="dbpedia", enable_rerank=False)
```

Beide senden `ontology` im JSON-Request. Ohne Angabe am Adapter gilt `refined`.
Die Konfigurationsbezeichnung und damit der Ergebnisdateiname enthalten immer
`ontology-<Auswahl>`. Die Auswahl wird im Core an Query-Analyse, Pfad-Prior,
Antworttyp, typisierten Graphleser und Retriever weitergereicht; die Caches
sind nach Ontologie getrennt. Der OGR-Kanal von LightRAG liest die ausgewaehlte
Ontologieversion.

`base_url` bzw. `GRAPHRAG_CORE_URL` muss weiterhin auf den Core mit dem passenden,
bereits indexierten Graphen zeigen. `ontology` waehlt das Retrievalschema,
keine Datenbank, und loest keine Indexierung aus.

## Kombiniertes LightRAG

`indexingTypedBenchmark.LightRagUnifiedRetriever` ruft
`POST /indexingTyped/unified/lightRag/retrieve` auf. Er verbindet typisierte
Query-Expansion, Pfad-Prior, einen streng geprueften OGR-Chunkkanal und ATFA.
Ein optionaler gemeinsamer Reranker verarbeitet die fusionierten Chunks vor
der finalen Chunkauswahl und ATFA. Der Modus ist `mix`.

In `run_hotpotqa.py` stehen zusaetzlich zwei aktive Factories neben den
bestehenden LightRAG-Varianten:

```python
lambda: LightRagUnifiedRetriever(enable_rerank=False),
lambda: LightRagUnifiedRetriever(enable_rerank=True),
```

`enable_typed_query`, `enable_prior`, `enable_ontology_channel` und
`AnswerTypeConfig(enabled=False)` erlauben getrennte Ablationen. Der
Konfigurationsname enthaelt die Schalter; `prior`, `ontology` und
`answer_type` bleiben in den Ergebnissen erhalten. Die Core-Dokumentation
unter `application/indexingTyped/README.md` beschreibt Ablauf und Indexanforderungen.

Die aktuelle Liste umfasst zwoelf Factories: LightRAG, Typed-off, Typed,
ATFA, OGR und Unified jeweils ohne und mit Reranking. Bei
`QUESTION_COUNTS=[7405]`, `K_VALUES=[2,3,5,10]`, `MODELS=["gemma4-31b"]`
und einem Promptmodus entstehen 48 Zellen. Standardausgabe:
`results/reduced512/lightRagVariants_full`. Massgeblich bleibt die Liste im Runner;
die folgenden Abschnitte dokumentieren fruehere Sweep-Konfigurationen.

## Historische Overlay-Auswahl

Eine fruehere Liste in `run_hotpotqa.py` enthielt zwölf aktive Factories: PathRAG und QASA ohne
Reranking sowie je eine Instanz der zehn Retriever, die gespeicherte
Ontologie-Overlay-Annotationen lesen. Die Overlay-Instanzen verwenden
Reranking und ihre bisherigen Adapterdefaults mit folgenden Einstellungen:

| Overlay-Retriever | Aktiver Kanal |
|---|---|
| LightRAG-OGR und -OGR2 | Belegte Assertions, striktes Qualitätsgate |
| HippoRAG2-OGR und -OGR2 | Belegte Assertions, striktes Qualitätsgate |
| LightRAG-Prior | Typisierte Pfade und Kandidatenbonus |
| HippoRAG2-Prior | Typisierte Pfade, Restart-Gewicht 0,1 |
| HippoRAG2-Signaturgewichtung | Modus `signature`, Typed Query aus |
| LightRAG-/HippoRAG2-Antworttyp | Auswahl und Typdarstellung an, Filter und Typed Query aus |
| QASA-Antworttyp | Auswahl und Typdarstellung an, Filter aus |

Die reinen Typed-Query-Adapter und HippoRAG2-OGR3 lesen keine gespeicherten
Overlay-Annotationen und sind deshalb nicht Teil dieser Ergänzung. OGR3
verwendet zusätzliche Vektoranfragen und native Relationskeywords. Bei den
Antworttyp- und Signaturinstanzen bleibt die zusätzliche Typed Query aus,
weil das Overlay die nativen Embeddings unverändert lässt. Die Prior-Endpunkte
verwenden ihren bestehenden Ablauf einschließlich Typed Query.

Die Core-API muss auf den Overlay-Index zeigen; `GRAPHRAG_CORE_URL` bestimmt
ihre Adresse. OGR verwendet standardmäßig Ontologieversion 2.1.0. Für OGR2
muss der Reranker auch im Core aktiviert sein, sonst bleibt die
Ontologieerweiterung wirkungslos.

## Bisherige Untyped-Auswahl

Die aus früheren Läufen ausgewählten HippoRAG-2- und LightRAG-Konfigurationen
stehen weiterhin als auskommentierte Factories im Runner:

| Verfahren | Konfiguration |
|---|---|
| HippoRAG 2 | 60 Entities, Linking 5, matched40, Specificity-Exponent 1, Triple-Filter an |
| LightRAG | mix, Schwelle 0,75, voller Kontext, Specificity-Gewichtung aus |

Bei HippoRAG 2 bleiben 200 Passage-Seeds, Passage-Gewicht 0,05,
min-max-Normierung, Mention-Count-Kantengewichte und Standard-Instruktion fest.
Der zusätzliche Entity-/Linking-Test bestätigte die Auswahl: bei k=10
Judge 0,850, F1 0,7808 und RR@10 0,925 auf 100 Fragen. Die Alternativen
mit 20/40 Entities oder Linking 10 erreichten niedrigere Antwortwerte.

Abweichende Entity-Limits erscheinen als `ent20` bzw. `ent40` im
Konfigurationsnamen; 60 behält die bisherigen Namen. Die Linking-Werte
stehen als `lk5` bzw. `lk10` im Namen. Das verhindert Dateikollisionen.
`matched40` bezeichnet die Obergrenze: Es stehen höchstens so viele
gematchte Relationen zur Verfügung wie über `linking_top_k` gefunden wurden.

## Auswahl aus retrieval_sweep2

Die Auswahl priorisiert Judge und F1; keine Variante maximiert gleichzeitig
jede Metrik bei jedem k. Verglichen wurden dieselben 92 verfügbaren Fragen
über k=2/3/5/10, Reranking an/aus jeweils gleich gewichtet.

| Konfiguration | Mittlerer Judge | Mittleres F1 | Mittlerer Titel-Recall |
|---|---:|---:|---:|
| HippoRAG 2 matched40, spec1 | 0,7921 | 0,7275 | 0,7908 |
| HippoRAG 2 matched40, spec0 | 0,7609 | 0,6864 | 0,7928 |
| LightRAG voller Kontext, Schwelle 0,75 | 0,7255 | 0,6662 | 0,7466 |
| LightRAG voller Kontext, Schwelle 0,6 | 0,7215 | 0,6592 | 0,7473 |

Das sind deskriptive Mittel über acht Bedingungen, keine unabhängigen
zusätzlichen Fragen. LightRAG 0,75 liegt bei Judge/F1 knapp vorne; der
Recall-Unterschied zu 0,6 ist minimal. Die Schwelle 0,75 hatte im Pilot
45 fehlende Frage-Zell-Ergebnisse durch Timeouts. Diese Ausfälle sind in den
Qualitätsmitteln nicht als falsche Antworten enthalten; die Auswahl braucht
daher eine vollständige Bestätigung auf bisher ungenutzten Fragen.

Bei k=10 mit Reranking erreicht HippoRAG 2 matched40 auf 100 Fragen
Judge 0,850, F1 0,7765 und RR@10 0,925. Es liefert hier das höchste
Judge/F1-Paar der HippoRAG-2-Varianten. Alle Ergebnisse beziehen sich auf
Untyped-Retrieval mit derselben DB und demselben Modell; der zusätzliche
Kontext verändert das Tokenbudget.

## Ausführen

`QUESTION_COUNTS=[100]`, `K_VALUES=[2,3,5,10]`, `MODELS=["gemma4-31b"]`
und der Graph-Prompt ergeben 48 Zellen aus den zwölf Factories.
Die Einstellungen stehen direkt unter der Factory-Liste.

Vom Projektverzeichnis aus:

```powershell
Push-Location .\bench\graph_rag
try {
    & ..\..\.venv\Scripts\python.exe .\run_hotpotqa.py
} finally {
    Pop-Location
}
```

Der Ausgabeordner ist standardmäßig `results/full_twostep/pathrags/5`,
relativ zum Arbeitsverzeichnis. `OUTPUT_DIR` kann ihn überschreiben.
Jeder neue Lauf erhält einen Zeitstempel. Bereits vorhandene Ergebnisdateien
derselben Konfiguration werden unabhängig vom Zeitstempel übersprungen;
teilweise erfolgreiche Dateien werden dabei nicht ergänzt. Einzelne fehlgeschlagene Fragen werden
im Log und über die tatsächliche Ergebnisanzahl sichtbar.
