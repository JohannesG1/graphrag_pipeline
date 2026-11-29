# Typed-edge indexing

`indexingTyped` indexiert in denselben LightRAG-Graphen wie `lightRag` und legt
die Ontologie als **Labels und Kantentypen** darauf ab, nicht als eigene
Knotenebene. Extraktion, Ontologie und Prompt sind unveraendert die von
`Indexing_onthologie`; beide Indizes unterscheiden sich damit ausschliesslich
in der Repraesentation.

## API

- `GET /indexingTyped/schema`
- `POST /indexingTyped/index`
- `GET /indexingTyped/documents/{document_id}/status`
- `POST /indexingTyped/retrieve` (HippoRAG 2)
- `POST /indexingTyped/lightRag/retrieve` (LightRAG)
- `POST /indexingTyped/prior/retrieve` (LightRAG mit Ontologie-Prior)
- `POST /indexingTyped/prior/hipporag2/retrieve` (HippoRAG 2 mit Ontologie-Prior)
- `POST /indexingTyped/answerType/lightRag/retrieve`
- `POST /indexingTyped/answerType/hippoRag2/retrieve`
- `POST /indexingTyped/answerType/qasa/retrieve`

## Graphform

- Klasse: die vollstaendige Linie als Labels auf der Entitaet,
  z. B. `(:Entity:Singer:Musician:Artist:Person:Agent)`. Zusaetzlich
  `typedPrimaryType`, `typedTypes`, `typedRawTypes` als Properties.
- Praedikat: eine gerichtete Kante je Faktrichtung,
  `(s)-[:BORN_IN {typedPredicate, typedRawPredicate, typedValidationStatus,
  typedSourceChunkIds, typedMentionCount}]->(t)`.
- Die native `RELATED`-Kante bleibt unveraendert bestehen.

## Retrieval

### LightRAG

`LightRagTypedRetriever` fuehrt den nativen LightRAG-Ablauf unveraendert aus.
Nur die lokale Entitaets- und die globale Relationssuche erhalten jeweils eine
zweite Query-Einbettung, deren Instruktion das gespeicherte typisierte
Vektorformat spiegelt. Die Entitaetsanfrage zielt auf `Name + Ontology types +
Beschreibung`, die Relationsanfrage auf `Praedikat + Subject [Type] + Object
[Type] + Beschreibung`. Der Chunkvektor bleibt die unveraenderte Frage, weil
Chunk-Embeddings keine Ontologietypen enthalten.

Ein paralleler, strukturierter Modellaufruf waehlt dafuer wenige kontrollierte
Klassen- und Praedikatschluessel aus der Indexontologie. Die Klassenlabels
werden in den lokalen Typvektor geschrieben, die Praedikatschluessel und
Endpunkttypen in den globalen Typvektor. Unbekannte Werte und die beiden
Fallbacks `entity`/`related_to` werden verworfen; bei einem ungueltigen
Modelloutput bleiben nur die generischen typisierten Instruktionen aktiv.

Original- und Typvektor werden in derselben ANN-Suche je Entity beziehungsweise
Relation ueber den maximalen Cosinuswert fusioniert. Die Typisierung kann damit
nur Kandidaten ergaenzen; ein Treffer der Originalquery geht nicht verloren.
`enable_typed_query: false` stellt den nativen LightRAG-Pfad auf demselben Index
wieder her. Modus, Specificity-Schalter, Chunkauswahl und Reranker entsprechen
dem `/lightRag/retrieve`-Endpunkt.

Der Prior-Endpunkt verwendet die normalen LightRAG-Requestfelder ohne
`enable_typed_query`; die typisierten Suchvektoren sind dort immer aktiv.
Fragetyp und Pfadplan werden vor dem Retrieval bestimmt. Normaler Typed-Pfad
und Prior-Pfad verwenden dieselben Original- und Typvektoren fuer die
ANN-Kandidatensuche. Vorhandene Zieltypen und Relationspraedikate geben
passenden Kandidaten einen Scorebonus; `applies` ist dabei kein Gate. Nur ein
Prior ohne Typ-, Predicate- und Pfadsignale bleibt ein vollstaendiger No-op.

Enthaelt der Prior Anker und Schritte, erdet der Retriever jeden Anker ueber
seinen kanonischen Namen und Ontologie-Typ. Danach traversiert er die
typisierten Kanten in der vorhergesagten Reihenfolge, Richtung und Zielklasse.
Nur vollstaendige Pfade werden mit den ANN-Kandidaten vereinigt; eine begrenzte
Beam-Suche deckelt den Fanout. `typedValidationStatus` gewichtet den Pfadscore,
und ausgewaehlte Kanten laden ihre exakten `typedSourceChunkIds` erst beim
Aufbau des Retrievalkontexts.

### HippoRAG 2

`HippoRag2TypedRetriever` ist HippoRAG 2 der Basis, mit genau einem
Unterschied in der Erkennung: neben der Originalquery laeuft eine zweite
ANN-Anfrage, deren Instruktion die Tripelform des typisierten Index spiegelt
(`(Subject [Type], predicate, Object [Type])`). Beide Trefferlisten werden je
Relation ueber das Maximum verschmolzen, der Tripelfilter laeuft erst danach.

Max statt Ersetzen ist Absicht: ersetzt man den Originalvektor, verdraengt
eine unpassende Typformulierung korrekte Namensanker; beim Maximum kann die
typisierte Query nur zusaetzlich finden. Der Passagekanal bleibt unberuehrt,
solange die Chunkvektoren keine Typen tragen.

`enable_typed_query: false` im Request schaltet die zweite Query ab und macht
die Zelle zur Kontrolle **auf demselben Index** -- das ist die gepaarte
Messung, die ein Vergleich gegen einen anderen Index nicht liefern kann.

Der Prior-Endpunkt erdet die vorhergesagten Anker und traversiert nur
vollstaendige typisierte Pfade in der vorgegebenen Richtung. Die erreichten
Entitaeten bilden eine eigene, normalisierte Restart-Verteilung fuer den
Personalized PageRank. Sie wird mit der ebenfalls normalisierten nativen
HippoRAG-2-Verteilung als
`(1 - prior_restart_weight) * native + prior_restart_weight * prior` gemischt;
Standard fuer `prior_restart_weight` ist `0.1`. Ein Gewicht von `0`, ein
unvollstaendiger Pfad oder ein nicht in den PPR-Graphen abbildbarer Prior laesst
das native Retrieval unveraendert. Bei Vergleichsfragen greift der Prior nur,
wenn jeder Anker einen vollstaendigen Pfad besitzt; jeder Anker erhaelt dabei
denselben Anteil. Die Antwort liefert Pfade, effektive Restart-Masse,
Seed-Ueberlappung und Gate-Zaehler als Diagnostik mit.

Warum im selben Modul und nicht als eigener Retrieval-Ordner: die Variante
unterscheidet sich vom Basisverfahren ausschliesslich durch das, was diese
Indexierung in die Vektoren geschrieben hat. Verfahren und Vektorformat
gehoeren damit zusammen.

### Antworttypgesteuerter Faktenkontext

Die drei `answerType`-Endpunkte sagen aus der Frage genau eine kontrollierte
Antwortklasse oder eine explizite Abstention voraus. LightRAG und HippoRAG 2
verwenden zuerst unveraendert ihren bestehenden Typed-Pfad, QASA seinen
nativen Aktivierungspfad auf demselben typisierten Graphen. Erst danach wird
der bereits gefundene Faktenkontext bearbeitet:

- Typabdeckung und Selektivitaet der Zielklasse im aktuellen Kandidatenpool
  entscheiden, ob die Policy angewandt wird.
- Ein geschuetzter nativer Listenkopf und ein gedeckeltes Promotionsbudget
  verhindern eine unbeschraenkte Umsortierung.
- Optional entfernt ein eigener, ebenfalls gedeckelter Filter nur eindeutige
  Ontologiekonflikte: spezifische Klassen ausserhalb der Zielklassenlinie,
  inkompatible QASA-Pfadenden und typisierte Kanten, deren Varianten fuer das
  Endpunktpaar durchgehend als Domain-/Range-Verletzung markiert sind.
- Unbekannte und nur grob typisierte Kandidaten bleiben erhalten. Bis zu zwei
  Hops zwischen Query-Ankern und typkompatiblen Antwortkandidaten bilden
  standardmaessig einen geschuetzten Bridge-Korridor.
- Entitaeten und Relationen werden bei allen drei Verfahren, QASA-Pfade
  zusaetzlich ueber ihren Endknoten, typbewusst vorgezogen.
- HippoRAG 2 behaelt alle gematchten Relationen vor den expandierten
  Relationen; die Policy sortiert nur innerhalb der beiden Gruppen und
  filtert keine gematchte Relation.
- Chunks werden weder ergaenzt noch entfernt oder umgeordnet.
- Bei ungueltiger/generischer Prediction, Boolean/Literal, geringer
  Typabdeckung oder fehlendem kompatiblen Kandidaten bleibt der Basiskontext
  unveraendert.

Die Optionen liegen im verschachtelten Requestfeld `answer_type`. Defaults:

```json
{
  "answer_type": {
    "enabled": true,
    "enable_selection": true,
    "enable_filtering": false,
    "render_types": true,
    "min_typed_coverage": 0.5,
    "max_selectivity": 0.5,
    "protected_head_fraction": 0.2,
    "max_promoted_fraction": 0.2,
    "max_filtered_fraction": 0.2,
    "filter_bridge_hops": 2
  }
}
```

`enable_filtering` ist unabhaengig von `enable_selection` und `render_types`.
Damit sind Filter-only, Filter plus Promotion und die Kombination aller drei
Kanaele ueber denselben Endpunkt abbildbar. Das Filterbudget gilt getrennt je
Entitaets-, Relations- und Pfadliste; der geschuetzte native Kopf wird auch
beim Filtern nie entfernt.

Die Antwort enthaelt unter `answer_type` Prediction, Gategrund,
Typabdeckung, Selektivitaet, Informationsgehalt, Predictor-Kosten und die
tatsaechlich verschobenen und gefilterten IDs samt Filtergruenden. `enabled:
false` ist die objektgleiche Kontrollbedingung fuer alle Felder des jeweiligen
Basisretrievals.

Der GraphRAG-Benchmark besitzt dafuer die Adapter
`LightRagAnswerTypeRetriever`, `HippoRag2AnswerTypeRetriever` und
`QasaAnswerTypeRetriever`. Deren `AnswerTypeConfig` kann die bisherigen
Kontroll-, Rendering- und Selection-Zellen nun mit `enable_filtering=true`
kombinieren und erzeugt dafuer kollisionsfreie `filter`-Konfigurationsnamen.
Welche Zellen ein Lauf tatsaechlich misst, bestimmt die aktuelle
`RETRIEVER_FACTORIES`-Liste. Die Einzeldiagnostik wird pro Frage gespeichert
und zusaetzlich zu Gatequote, Fallbackgruenden, Promotionen, Filterwirkung,
Typabdeckung sowie Predictor-Latenz und -Tokens aggregiert.

## Kombiniertes LightRAG-Retrieval

`POST /indexingTyped/unified/lightRag/retrieve` kombiniert die bestehenden
Verfahren auf demselben Index:

1. Native und typisierte Entity-/Relationsqueries; der Chunkvektor bleibt die Frage.
2. Pfad-Prior mit Typbonus und Erweiterung um vollstaendige typisierte Pfade.
3. Round-Robin-Fusion mit Deduplizierung in der Reihenfolge Vektor, Entity,
   Relation, OGR. Der OGR-Kanal liest Assertions der ausgewaehlten Relationen
   und laesst nur `grounded`, `valid` und spezifische Praedikate zu.
4. Optional ein gemeinsames Reranking des fusionierten Kandidatenpools, dann Top-k.
5. ATFA ordnet den Graphkontext um und annotiert Typen; die finalen Chunks
   bleiben einschliesslich Reihenfolge und Scores unveraendert.

```json
{
  "question": "Where was Freddie Mercury born?",
  "mode": "mix",
  "top_k": 40,
  "top_k_chunks": 5,
  "enable_typed_query": true,
  "enable_prior": true,
  "enable_ontology_channel": true,
  "answer_type": {"enabled": true},
  "enable_rerank": false,
  "context_blocks": "expanded",
  "min_vector_score": 0.6,
  "timeout_seconds": 150
}
```

Nur `mix` ist zugelassen. Alle vier Erweiterungen sind einzeln abschaltbar;
gemeinsam ausgeschaltet liefern sie das native Mix-Retrieval auf demselben
Index. Reranking verwendet den vorhandenen Core-Reranker und dessen
Kandidatenmultiplikator. Ohne aktiven Reranker erfolgt die Auswahl direkt
aus der Fusion. Bei kleinem k ist kein Platz fuer OGR reserviert: vierte
Position bei vier nichtleeren, disjunkten Kanaelen. Das Qualitaetsgate
schliesst hier auch `validation_status=fallback` aus; der bestehende
OGR-Endpunkt bleibt unveraendert.

Typisierte Suche, Prior, ATFA und OGR verwenden Heavy Refined 2.1.0. Fuer
OGR muss der Index zusaetzlich die belegten `IndexingOntologyAssertion`-Knoten
dieser Version enthalten, etwa aus der Overlay-Indexierung. Die reine
`indexingTyped`-Indexierung erzeugt diese nicht. Ohne passende Assertions
bleibt der vierte Kanal leer. `grounded` bezeichnet den gespeicherten
Textstellenabgleich, keine neue semantische Pruefung beim Retrieval.

Die Antwort enthaelt `prior`, `ontology` und `answer_type` mit den bestehenden
Diagnosen. Ein Fehler der Prior-Vorhersage laesst die typisierte Suche weiterlaufen
und steht in `prior.expansion_error`. `context_blocks` und das Zeichenbudget
gelten auch nach ATFA. Der Benchmarkadapter `LightRagUnifiedRetriever`
speichert alle drei Diagnosebloecke.

## Verhalten

1. Chunking, Embedding und der native LightRAG-Pfad laufen ungefiltert; die
   Kantenmenge entspricht der eines Basisindex.
2. Eine Nachlese (Gleaning) fragt das Modell im selben JSON-Schema nach
   uebersehenen Entitaeten und Relationen; Standard ist ein Durchgang, wie in
   der Basis. `INDEXING_ONTOLOGY_MAX_GLEANING=0` schaltet sie ab. Validiert
   wird erst auf der Vereinigung beider Durchgaenge - eine in der Nachlese
   gefundene Entitaet kann eine Relation aus dem ersten Durchgang erst
   typgueltig machen.
3. Klassen und Praedikate werden gegen die hart codierte Ontologie aufgeloest,
   Praedikate zusaetzlich gegen Domain und Range.
4. Eine Domain/Range-Verletzung wird nicht verworfen, sondern unter ihrem
   vorgeschlagenen Praedikat geschrieben und mit
   `typedValidationStatus='domain_range_violation'` markiert. Filtern gehoert
   ins Retrieval, wo es ablatierbar ist.
5. Was auf `related_to` faellt, bekommt keine typisierte Kante -- die
   Information steckt bereits in `RELATED`.
6. Derselbe gerichtete Fakt aus mehreren Chunks merged auf eine Kante und
   sammelt die Quellchunks.
7. Aufgeloeste Typen gehen in den Entitaetsvektor, und die spezifischste
   Klasse je Endpunkt zusaetzlich in Tripel- und Relationsvektor:
   `(Freddie Mercury [Singer], born_in, Zanzibar [City])`. HippoRAG 2 sucht
   `tripleEmbedding`, nicht Entitaetsvektoren -- ohne diesen Schritt bliebe die
   Typebene fuer die Erkennung unsichtbar.

## Bewusst nicht enthalten

- **Keine T-Box im Graphen.** `HardcodedOntology` beantwortet Linie und
  Domain/Range im Code; die Klassenknoten der Assertion-Variante wurden nur als
  Nachschlagetabelle fuer den Klassenschluessel gelesen.
- **Keine Assertion-Knoten.** Faktidentitaet, Richtung und Provenienz traegt
  die Kante selbst -- in einem Hop statt zweien und damit fuer eine
  Graphprojektion sichtbar.
- **Keine Evidenzebene.** Zitatabgleich, `evidence_status` und die
  `EVIDENCE`-Kante hatten keinen Leser im Retrieval.
- **Keine Aliasaufloesung.** `Indexing_onthologie` fuehrt Zweitnennungen auf
  persistierte kanonische Namen zusammen und veraendert damit die Knotenmenge
  gegenueber einem Basisindex. Hier bleibt sie identisch, damit ein Vergleich
  gegen die Basis nicht schon an der Entitaetsmenge konfundiert.
- **Kein Verwurf nicht-konformer Tripel.** Die Kantenmenge des Basisgraphen
  bleibt vollstaendig, sonst waere der gepaarte An/Aus-Vergleich auf einem
  Index nicht mehr moeglich.

Wie bei `Indexing_onthologie` gilt: Varianten in getrennten Datenbankinstanzen
indexieren, damit sich die Projektionen nicht gegenseitig beeinflussen.


## Ontologieauswahl der Unified-Endpunkte

`POST /indexingTyped/unified/lightRag/retrieve` und
`POST /indexingTyped/unified/hippoRag2/retrieve` akzeptieren das Feld `ontology`:
`small`, `refined` (Default), `yago45` oder `dbpedia`. Andere Werte werden mit
HTTP 422 abgelehnt. Beispiel: `{"question": "Who founded Microsoft?", "ontology": "dbpedia"}`.

Die Auswahl gilt fuer alle ontologieabhaengigen Stufen einschliesslich
Pfadvalidierung, Antworttyp-Overrides und typisierter Graphabfragen. Retriever,
Antworttyp-Praediktoren und Graphleser halten getrennte Caches je Ontologie;
der LightRAG-OGR-Kanal verwendet die zugehoerige Ontologieversion. Die angebundene
Datenbank muss bereits das passende Overlay enthalten. Bestehende Requests ohne
Auswahl verwenden weiterhin Refined 2.1. Andere Retrieval-Endpunkte behalten
ihre bisherige Konfiguration.
