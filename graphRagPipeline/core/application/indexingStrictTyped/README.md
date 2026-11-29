# indexingStrictTyped

Schema-strenge Indexierung auf Basis der Heavy-Refined-Ontologie. Jede
gefundene Relation liegt genau einmal im Graphen, als gerichtete Kante ihres
Prädikattyps (`:BORN_IN`, `:MEMBER_OF` ...). Es entstehen weder `RELATED`-Kanten
noch Assertion-Knoten.

## Ablauf je Chunk

1. Extraktion unverändert über `TwoStepOntologyGraphCreator` aus
   `indexingTyped/twoStepTypedIndexing.py` (Entitätsstufe, Relationsstufe,
   Gleaning, `normalize_and_validate_graph`, Evidenzprüfung).
2. `schema_filter.enforce_schema` verwirft, was sich nicht eindeutig abbilden
   lässt. Relationen, in dieser Reihenfolge gezählt:
   `domain_range_violations`, `fallback_relations` (`related_to` oder
   unbekanntes Prädikat), `unverified_relations` (Evidenzzitat nicht im
   Quelltext), `untyped_endpoint_relations` (ein Endpunkt hat nur die
   Fallbackklasse `entity`). Entitäten: `untyped_entities`, danach
   `isolated_entities` (typisiert, aber an keiner verbliebenen Relation).
3. Persistenz: Chunks und `:Entity`-Knoten wie in LightRAG, zusätzlich die
   Klassenlinie als Labels (`indexingTyped.storage`). Je Relation eine Kante
   `(source)-[:PRÄDIKAT {lightRagId}]->(target)`.

## Kanteninhalt

Die Properties heißen wie auf `RELATED`: `description`,
`lightRagDescriptionFragments`, `keywords` (Prädikat zuerst), `weight`,
`mentionCount`, `lightRagAllSourceChunkIds`, `lightRagSourceChunkIds`,
`embedding`, `tripleEmbedding`, `lightRagIndexVersion`. Dazu `typedPredicate`,
`typedRawPredicates`, `typedValidationStatus` (immer `valid`), `typedEvidence`,
`typedSourceChunkIds`, `typedMentionCount`.

Die Id ist `stable_id("its-rel", quelle, prädikat, ziel)`; zwei Prädikate
zwischen denselben Entitäten sind zwei Kanten. Symmetrische Prädikate bekommen
eine feste Richtung (kleinere Entity-Id als Quelle), damit A–B und B–A eine
Kante sind. Beschreibungen werden je Kante über den LightRAG-
`DescriptionAccumulator` zusammengeführt.

## Endpunkte

- `POST /indexingStrictTyped/index` — `{name, text, document_id?}`, Antwort
  `StrictTypedIndexingResult` mit `dropped`-Zählern und Tokenprotokoll.
- `GET /indexingStrictTyped/documents/{document_id}/status`
- `GET /indexingStrictTyped/schema`

Dokument-Ids tragen das Präfix `its-doc`, damit ein Lauf gegen einen `it-doc`-
oder `it2-doc`-Speicher nicht als Duplikat übersprungen wird.

## Grenzen

- Kein Retriever liest diesen Index. LightRAG, HippoRAG 2, QASA und PathRAG
  lesen `:RELATED` und dessen Vektorindizes. Ein Neo4j-Vektorindex auf Kanten
  gilt für genau einen Kantentyp; `ensure_schema` legt je Prädikat nur einen
  Range-Index auf `lightRagId` an.
- Der Index gehört in eine eigene Neo4j-Instanz. Entity-Ids entstehen global
  aus dem Namen; gegen einen bestehenden LightRAG-Graphen geschrieben,
  mischen sich die Knoten.

Tests: `test/indexingStrictTyped/test_strict_typed_indexing.py`.
