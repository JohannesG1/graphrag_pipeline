# ERP-BHB-Retrieval

Die Retrieval-Endpunkte unter `/meinERP` lesen denselben Graphen, den
`POST /meinERP/index` schreibt:

| Endpunkt | Verfahren |
| --- | --- |
| `POST /meinERP/hippoRag2/retrieve` | Natives HippoRAG 2 |
| `POST /meinERP/prior/hippoRag2/retrieve` | HippoRAG 2 mit ERP-Pfad-Prior, ohne Typed Query, Signaturgewichtung oder ATFA |
| `POST /meinERP/typed/hippoRag2/retrieve` | HippoRAG 2 mit typisierter Fact-Query, ohne ATFA, Signaturgewichtung oder Pfad-Prior |
| `POST /meinERP/signatureWeights/hippoRag2/retrieve` | HippoRAG 2 mit ERP-Signaturgewichtung der PPR-Kanten, ohne Pfad-Prior |
| `POST /meinERP/answerType/hippoRag2/retrieve` | HippoRAG 2 mit typisierter Fact-Query und ERP-Antworttypsteuerung, ohne Pfad-Prior |
| `POST /meinERP/unified/hippoRag2/retrieve` | HippoRAG 2 mit Pfad-Prior, Signaturgewichtung und Antworttyp-Gate auf `ERP_MEDIUM_ONTOLOGY` |
| `POST /meinERP/lightRag/retrieve` | Natives LightRAG, standardmäßig im `mix`-Modus |
| `POST /meinERP/typed/lightRag/retrieve` | LightRAG nur mit ERP-typisierter Query Expansion |
| `POST /meinERP/answerType/lightRag/retrieve` | LightRAG nur mit ERP-Antworttypsteuerung (ATFA) |
| `POST /meinERP/prior/lightRag/retrieve` | LightRAG nur mit ERP-Pfad-Prior |
| `POST /meinERP/evidenceFusion/lightRag/retrieve` | LightRAG nur mit zusätzlicher Fusion belegter Assertion-Chunks |
| `POST /meinERP/unified/lightRag/retrieve` | Unified LightRAG mit Typed Query, Pfad-Prior, Ontologie-Kanal und Antworttyp-Selektion auf `ERP_MEDIUM_ONTOLOGY` |
| `POST /meinERP/unified/lightRag/parallel/retrieve` | Dasselbe Verfahren, aber Keyword-Analyse, Typed-Query-Analyse und die Kette Fragetyp → Pfad-Prior laufen gleichzeitig |
| `POST /meinERP/qasa/fast/retrieve` | Natives QASA mit Frontier-Limit 25 und gemeinsamem Top-k für Text- und Tabellenchunks |

Die Requests übernehmen die Parameter der jeweiligen Basis-Endpunkte. Bei den bisherigen LightRAG- und HippoRAG-2-Endpunkten
begrenzt `top_k_table_chunks` den unabhängigen Vektorkanal für Tabellenzeilen
(Standard `3`, `0` schaltet ihn ab). Der ERP-Kanal sucht über den separaten
`erp_table_chunk_embedding_index`; die ursprünglichen Chunks und Scores der
Basisverfahren bleiben erhalten.

Jede Antwort enthält `table_chunks` und `tables`. `table_chunks` zeigt die
Treffer des separaten Kanals. `tables` enthält die vollständige Tabelle für
jeden ausgewählten Tabellenzeilen-Chunk, auch wenn dieser über das native
Verfahren gefunden wurde. Pro Tabelle werden Titel, Abschnitt, Spalten,
Original-AsciiDoc, alle strukturierten Zeilen, die passenden Zeilennummern,
Chunk-IDs sowie Dokument-URL und Quellzeilen ausgegeben. Zusätzliche
Tabellenzeilen stehen am Anfang von `context` innerhalb des angeforderten
Zeichenbudgets.

Fast QASA verwendet denselben nativen Retriever wie `/qasa/retrieve`, mit
`max_frontier_nodes=25`: Pro Schritt werden höchstens 25 aktive Entitäten
expandiert. Der Wert ist als positiver Request-Parameter veränderbar. Es
verwendet keine Ontologiefilter aus `qasaOntologyFast` und funktioniert auch
auf dem OpenIE-Index. Tabellenzeilen gelangen über ihre Entitäten und
Relationen in denselben Kandidatenpool wie Textabsätze. `top_k_chunks=5`
liefert daher insgesamt höchstens fünf Chunks; `enable_rerank` sortiert bei
Aktivierung den gemeinsamen Pool vor der Auswahl.

Dieser Endpunkt akzeptiert ausschließlich `top_k_table_chunks=0`. `table_chunks`
bleibt leer; `tables` rekonstruiert nur Tabellen zu den ausgewählten nativen
Chunks. Die vollständigen Tabellen bleiben Metadaten und erweitern weder
`chunks` noch `context`. Das entspricht der Tabellenbehandlung der Pure-Adapter.
Das Request-Budget umfasst Initialisierung, QASA und das Nachladen der Metadaten.

## Einzelne LightRAG-Erweiterungen

Die vier isolierten LightRAG-Routen sind in `light_rag_api.py` implementiert,
ihre ERP-Factories in `light_rag_retrieval.py`. Jeder Endpunkt aktiviert nur
seinen eigenen Baustein; Parameter der anderen Bausteine werden abgelehnt.
Alle verwenden `mode="mix"`, die nativen LightRAG-Parameter einschließlich
`enable_rerank`, `min_vector_score` und `context_blocks` sowie ein Budget von
standardmäßig 240 Sekunden. `top_k` begrenzt den Graphkontext,
`top_k_chunks` die gesamte Chunkmenge. Text- und Tabellenchunks teilen diese
Menge; ausschließlich `top_k_table_chunks=0` ist erlaubt. Vollständige
Tabellen werden nur unter `tables` zurückgegeben.

- **Typed Query:** `enable_typed_query=True` ergänzt die normalen Entity- und
  Relationsqueries um ERP-Typen und Prädikate aus einem eigenen Query-Analyzer.
  Die native Chunkquery bleibt gleich. `False` schaltet auf native Queries zurück.
- **Antworttypsteuerung:** `answer_type.enabled=True` sagt den ERP-Antworttyp
  voraus und ordnet nach der endgültigen Chunkauswahl passende Entitäten und
  Relationen im Graphkontext um. Das bestehende Coverage-/Selektivitätsgate
  entscheidet über die Anwendung. Identität, Reihenfolge und Scores der Chunks
  bleiben erhalten. `answer_type.enabled=False` deaktiviert auch die Vorhersage;
  Diagnostik steht unter `answer_type`. Typed Query ist in dieser Route aus.
- **Pfad-Prior:** `enable_prior=True` verwendet die ERP-Fragetyp-/Pfadvorhersage
  für den bestehenden Typ-/Prädikatbonus und die Erweiterung entlang gerichteter
  ERP-Pfade. Das ist der LightRAG-Prior mit Faktor `1.2`, kein PPR-Restartgewicht.
  `question_type` kann die Fragetypvorhersage ersetzen. `enable_prior=False`
  deaktiviert beide Vorhersagen. Vorhersagefehler führen zu nativem Retrieval
  mit Fehlerdiagnostik unter `prior`; ein abgelaufenes Budget bleibt ein Timeout.
- **Belegchunk-Fusion:** `enable_ontology_channel=True` lädt zu den gefundenen
  Relationen belegte Assertions aus dem ERP-Overlay. Nur `grounded`, valide
  Assertions mit regulärem Prädikat passieren das Gate. Ihre Quellchunks
  bilden eine vierte Liste neben Vektor-, Entity- und Relationschunks, die
  per Round-Robin gemeinsam dedupliziert und ausgewählt werden. Optionales
  Reranking läuft genau einmal über den gemeinsamen Kandidatenpool.
  `False` entfernt den Zusatzkanal; fehlen geeignete Assertions, bleibt die
  native Chunkauswahl erhalten. Diagnostik steht unter `ontology`.

Prior und ATFA benötigen die ERP-Typannotation; die Fusion benötigt belegte
Assertions samt Quellchunk-IDs. Die bestehenden Unified-Routen kombinieren
die Bausteine weiterhin. Einstellungen einzelner Anfragen verändern keine
gecachten Retriever.

## HippoRAG 2 nur mit Pfad-Prior

`POST /meinERP/prior/hippoRag2/retrieve` verwendet direkt
`HippoRag2PriorRetriever`. Pfadprädiktor und Graphleser sind an
`ERP_MEDIUM_ONTOLOGY` gebunden. Nach der Fragetypvorhersage schlägt der
Prädiktor Anker, gerichtete Prädikate und Zieltypen vor. Vollständig im Graph
gefundene Pfade liefern zusätzliche Entitätsseeds für den PPR-Restart.
`prior_restart_weight` bestimmt deren Anteil, standardmäßig `0.1` im Bereich
`0` bis `1`. Bei `0` entfallen beide Vorhersagen; bei fehlenden passenden
Pfaden bleibt der native Retrievalpfad erhalten. Ein optionales
`question_type` (`bridge`, `comparison`, `unclear`) ersetzt die Fragetypvorhersage.

Typed Query ist hier fest aus (`enable_typed_query=False`); der Request
akzeptiert weder `True` noch Signatur- oder ATFA-Parameter. Die nativen
HippoRAG-2-Parameter einschließlich Reranking bleiben verfügbar. Das gesamte
Request-Budget beträgt standardmäßig 240 Sekunden. Text- und Tabellenchunks
teilen sich `top_k_chunks`; ausschließlich `top_k_table_chunks=0` ist erlaubt.
Vollständige Tabellen stehen nur unter `tables`, Pfad- und Restartdiagnostik
unter `prior`. Die Variante benötigt die ERP-Typen und gerichteten Kanten
des Overlay-Index für die Pfadsuche.

## HippoRAG 2 ohne Pfad-Prior

Die Endpunkte für Signaturgewichtung und Antworttypsteuerung verwenden
`ERP_MEDIUM_ONTOLOGY` für Typen, Kantensignaturen und Antworttypvorhersage.
Zusätzlich steht die reine Typed-Query-Variante bereit. Alle drei instanziieren
keinen Prior-Retriever und rufen keinen Pfad-Prädiktor auf. Requests mit
`prior_restart_weight` werden abgelehnt. Alle drei übernehmen die nativen
HippoRAG-2-Parameter einschließlich `enable_rerank` und `enable_triple_filter`;
`timeout_seconds` begrenzt den gesamten Aufruf auf standardmäßig 240 Sekunden.

`/typed/hippoRag2/retrieve` verwendet direkt `HippoRag2TypedRetriever` mit
`enable_typed_query=True`: dieselbe Frage wird zusätzlich mit einer Instruktion
für typisierte Tripel eingebettet. Original- und Typquery suchen im vorhandenen
Triple-Index; die Treffer werden je Relations-ID mit dem höchsten Score
vereinigt und einmal durch den Recognition-Memory-Filter geführt. Der
Passage-Vektorkanal und die anschließende Kontextdarstellung bleiben nativ.
Es gibt keine Antworttypvorhersage oder ATFA-Nachverarbeitung und keine
Signaturgewichtung. Der Retriever benötigt keinen separaten Ontologie-Reader;
die Typinformationen stammen aus den indexierten Tripeln. Für eine Ablation
schaltet `enable_typed_query=False` auf die native Fact-Query zurück.
`answer_type`- und `signature_weights`-Parameter werden abgelehnt.

`/signatureWeights/hippoRag2/retrieve` gewichtet die gerichteten Übergänge der
PPR-Matrix nach Fragetyp und passendem Antworttyp. Die beiden Vorhersagen
liefern nur Gewichtungssignale; es folgt keine zusätzliche Antworttyp-Selektion.
`enable_typed_query=False` ist hier der Standard, damit der Vergleich zunächst
nur die Signaturgewichtung ergänzt. `signature_weights` übernimmt die
vorhandenen Einstellungen mit den Modi `signature`, `permuted` und `off`.
Bei `off` entfallen auch die beiden Vorhersagen. `question_type` und
`answer_type` können sie einzeln ersetzen; `answer_type` muss eine gültige
ERP-Klasse sein, etwa `field_definition` oder `source_table`.

`/answerType/hippoRag2/retrieve` aktiviert standardmäßig die zusätzliche
typisierte Fact-Query (`enable_typed_query=True`) und die Antworttypsteuerung
(`answer_type.enabled=True`). Die zusätzliche Query ist dieselbe Frage mit
einer Instruktion für typisierte Tripel; beide Trefferlisten werden nach
Relations-ID mit dem höchsten Score vereinigt und einmal gefiltert. Der
Passage-Vektorkanal bleibt unverändert. Nach der Chunkauswahl ordnet die
Antworttypsteuerung passende Entitäten und Relationen im Graphkontext um und
ergänzt Typangaben, sofern das bestehende Coverage-/Selektivitätsgate sie
zulässt. Sie verändert die bereits ausgewählten Chunks nicht. Typisierte
Query und Antworttypsteuerung sind unabhängig abschaltbar; Signaturgewichtung
ist in diesem Endpunkt nicht enthalten.

Alle drei Endpunkte akzeptieren wie Fast QASA ausschließlich
`top_k_table_chunks=0`: Text- und Tabellenchunks teilen sich Top-k, vollständige
Tabellen erscheinen nur als Metadaten zu den ausgewählten Chunks. Signatur-
und Antworttypdiagnostik stehen in `signature_weights` beziehungsweise
`answer_type`; die reine Typed-Query-Variante gibt keine dieser Diagnostiken aus.
Signaturgewichtung und Antworttypsteuerung benötigen die typisierten Annotationen des
ERP-Overlay-Index; ohne passende Typinformationen greifen die bestehenden
Fallbacks.

Der Tabellenindex wird beim ersten ERP-Indexierungs- oder Retrievalaufruf
angelegt. Dabei erhalten bereits gespeicherte Chunks mit `SOURCE_ROW` die
`ERPTableChunk`-Markierung. Dokumente, die vor der tabellenbewussten
Indexierung ohne `ERPTable`/`ERPTableRow` entstanden sind, müssen erneut über
`/meinERP/index` eingespielt werden.

## Indexierung

| Endpunkt | Graph Creator | Ontologie-Overlay |
| --- | --- | --- |
| `POST /meinERP/index` | `TwoStepPromptGraphCreator` | `ERP_MEDIUM_ONTOLOGY`, ohne T-Box |
| `POST /meinERP/machSpecific/index` | `TwoStepMachSpecificPromptGraphCreator` | `ERP_MEDIUM_ONTOLOGY`, ohne T-Box |
| `POST /meinERP/machSpecific/openIe/index` | `TwoStepMachSpecificPromptGraphCreator` | keins |

Alle drei verwenden `BhbChunker`, das tabellenbewusste Chunking aus
`ErpTableChunkingMixin` (Zeilenchunks, qualifiziertes Zeilensubjekt,
`ERPTable`/`ERPTableRow`) und dieselben Dokument-IDs. Der OpenIE-Endpunkt
schreibt nur den nativen LightRAG-Graphen (Entitäten, `RELATED`, Chunks) und
gibt die Tokenkosten wie das Overlay zurück; Protokollscope ist `machOpenIe`.
Weil die IDs übereinstimmen, überspringt er Dokumente, die in derselben
Datenbank bereits über einen Overlay-Endpunkt indexiert wurden. Für einen
Vergleich mit/ohne Overlay deshalb eine eigene Neo4j-Instanz verwenden.
`/meinERP/unified/hippoRag2/retrieve` und `/meinERP/unified/lightRag/retrieve`
brauchen die Typed-Ebene des Overlays und sind auf einem OpenIE-Index nicht
sinnvoll. Der MACH-Ontologie-Reader liest Assertion-Knoten und die ohne T-Box
am Entity gespeicherten Typen. Unified LightRAG akzeptiert nur `mode="mix"`;
Typed Query, Prior, Ontologie-Kanal und Antworttyp-Selektion sind im Request
einzeln abschaltbar.

`/meinERP/unified/lightRag/parallel/retrieve` nimmt denselben Request und
liefert dieselbe Antwort wie der sequentielle Unified-Endpunkt. Die drei
LLM-Stränge brauchen keine Eingaben voneinander; erst die Graphsuche
verbindet Query-Analyse und Prior. Jeder Strang läuft in einer eigenen Kopie
des Request-Kontexts, damit das Retrieval-Budget auch dort jeden LLM-Call
begrenzt. Im sequentiellen Endpunkt laufen Keyword- und Typed-Analyse in
Worker-Threads ohne Budget. Die Phasenzeiten heißen deshalb anders:
`query_analysis_and_prior` enthält Analyse, Embeddings und Prior,
`graph_retrieval` nur noch die Graphsuche. Die `chat`-Summe kann bei
parallelen Calls die Wanduhrzeit übersteigen.
Die nativen Retriever und der Tabellenkanal funktionieren auch auf dem
OpenIE-Index.
