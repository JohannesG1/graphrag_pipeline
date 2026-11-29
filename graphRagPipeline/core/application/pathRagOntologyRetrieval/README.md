# Ontologiegefuehrtes PathRAG

`POST /pathRagOntology/retrieve` erweitert PathRAG auf dem vorhandenen nativen
Entity-/RELATED-Graphen. Es liest die Assertions und Klassen des Overlays mit
`HEAVY_REFINED_ONTOLOGY` 2.1.0. Native Topologie, Embeddings und der bestehende
Endpunkt `/pathRag/retrieve` werden nicht geaendert. Es wird nichts nachindexiert.

## Aufruf

Nach einem Core-Neustart zuerst `POST /pathRagOntology/prepare` aufrufen und
`GET /pathRagOntology/ready` bis `status: ready` abfragen. Diese Routen teilen
sich die Vorbereitung mit `/pathRag/prepare` und `/pathRag/ready`. Kalte
Retrieval-Aufrufe starten die Vorbereitung und antworten vor dem ersten
Modellaufruf mit HTTP 503 und `Retry-After: 2`.

Minimaler Request fuer die erste Ablation, nur fruehe Suchsteuerung:

```json
{
  "question": "Where was the director of Film X born?",
  "top_k_chunks": 5,
  "enable_rerank": false,
  "ontology": {"mode": "guided"}
}
```

Alle Erweiterungen einschalten:

```json
{
  "question": "Where was the director of Film X born?",
  "top_k_nodes": 40,
  "top_k_paths": 15,
  "top_k_chunks": 5,
  "max_context_characters": 30000,
  "timeout_seconds": 150,
  "enable_rerank": false,
  "ontology": {
    "mode": "guided",
    "strength": 0.5,
    "expand_targets": true,
    "evidence_selection": true,
    "render_ontology": true
  }
}
```

Die uebrigen Requestfelder entsprechen `/pathRag/retrieve`. `enable_rerank`
hat wie dort den API-Default `true`, wird aber nur bei verfuegbarem Core-Reranker
wirksam. Der Beispielname Film X muss durch einen Namen im eigenen Korpus ersetzt
werden. Es gibt keine neuen Umgebungsvariablen.

## Ablationen

| `ontology.mode` | Suchverhalten |
| --- | --- |
| `off` | Ruft natives PathRAG auf; alle Ontologieoptionen werden ignoriert, ohne Planner-/Overlay-Aufruf. |
| `rerank` | Native Kandidatenpfade und native Flow-Scores; ontologische Bewertung vor dem finalen Pfadlimit. |
| `guided` | Ontologische Nachbarreihenfolge vor Nachbar-/Pfadlimits, gewichteter Fluss und abschliessende Pfadbewertung. |
| `permuted` | Wie `guided`, aber mit deterministisch permutierten spezifischen Entity-Typen als Negativkontrolle. |

`strength` liegt in `[0, 1)`, Default 0.5. Ohne weitere Erweiterung ist
`strength=0` ebenfalls ein exakter nativer Retrievalpfad. Die drei Erweiterungen
`expand_targets`, `evidence_selection` und `render_ontology` sind standardmaessig
ausgeschaltet und einzeln ablatierbar. `expand_targets=true` ist nur fuer
`guided` und `permuted` zugelassen. `permutation_seed` hat den Default 42.
Die Typpermutation bildet spezifische Klassen bijektiv auf andere Klassen ab;
Klassenhierarchie, Praedikate, Quellen und native Topologie bleiben unveraendert.
Der Planner sieht auch bei dieser Kontrolle die echten Typen.

Fuer die erste Messung alle drei Erweiterungen ausschalten und `off`, `rerank`,
`guided`, `permuted` auf denselben Fragen, demselben Index und mit identischen
Budgets vergleichen. Danach Zielerweiterung, Belegauswahl und Rendering separat
hinzunehmen. Die Implementierung ist kein gemessener Qualitaetsnachweis.

## Ablauf und Grenzen

1. Unveraendertes natives Node Linking liefert die Seed-IDs. Ein zusaetzlicher
   Planner-Aufruf beschreibt bis zu vier Plaene mit je ein bis zwei Schritten
   aus Praedikat, Richtung und erwarteten Zielklassen. Unbekannte Anker oder
   ungueltige Schritte werden nicht in erfundene Fakten umgesetzt. Ein Fehler
   im generierten Plan fuehrt mit Diagnose zum nativen Pfad. Ein explizit
   uebergebener ungueltiger `plan` fuehrt zu HTTP 422.
2. Der Leser holt fuer einen besuchten Knoten alle inzidenten Assertions der
   richtigen Version, bevor die Nachbarliste gekappt wird. Er liest ueber die
   native Entity-ID, fuehrt keine DDL-Operationen aus und hat keinen globalen
   Assertion-Scan. Typen, Annotationen und Schrittbewertungen werden innerhalb
   einer Anfrage wiederverwendet. Hochgradige Knoten koennen trotzdem teuer
   sein; das gemeinsame Requestbudget gilt auch fuer diese Datenbankabfragen.
3. Nur Assertions mit `validation_status=valid`, `evidence_status=grounded`
   und mindestens einer Quelle beeinflussen die Steuerung. Assertions fuer
   nicht vorhandene native Verbindungen werden ignoriert. Ein Schritt bekommt
   den Faktor `1 + strength * confidence * signal`, mit Signal -1, 0 oder 1.
   Quelle, Praedikat, Richtung und Zielklasse werden beruecksichtigt. Fehlende
   oder nur zu allgemeine Typen bleiben neutral; Unterklassen erfuellen
   Oberklassenanforderungen. Negative Faktoren werden nie erzeugt.
4. Bei mehreren Aussagen zu einem Entity-Paar gewinnt die am besten passende
   Assertion fuer diesen Planschritt. Nachbarn werden zuerst nach Faktor,
   dann nach nativem Gewicht und ID sortiert. Der Walk besucht bevorzugte
   Nachbarn zuerst. Pro Plan und Ziel gilt das vorhandene Pfadlimit. Die
   Erreichbarkeitspruefung verwendet konservative, ungekappt berechnete
   Rueckwaertsdistanzen, damit eine geaenderte Nachbarauswahl gueltige Pfade
   nicht faelschlich ausschliesst.
5. Der Fluss wird pro Quelle, Ziel und Plan proportional zu den Faktoren
   aufgeteilt. Der Zustand enthaelt Knoten und Hopposition; Distanzdaempfung
   und Pruningschwelle stammen aus PathRAG. Der endgueltige Score ist der
   Flow-Score mal dem mittleren Faktor des Pfades. Native Quellen ohne
   eigenen Plan werden weiterhin durchsucht. Pfadidentitaeten enthalten
   Entity- und Assertion-IDs, sodass unterschiedliche Praedikate zwischen
   denselben Endpunkten erhalten bleiben.
6. Mit `expand_targets` kann ein vollstaendig kompatibler Plan an einer bisher
   ungelinkten Antwortentitaet enden. Die Suche bleibt auf nativen Kanten und
   innerhalb der Hop-/Nachbarlimits. Bei Vergleichen erhaelt nach Moeglichkeit
   jeder geplante Anker einen Pfadplatz innerhalb des gesamten Pfadbudgets.
7. Mit `evidence_selection` kommen Kandidaten aus den Belegchunks der
   konkreten Assertions; unannotierte Hops verwenden Entity-Quellen. Die
   Auswahl bevorzugt neue Hopabdeckung und bei Vergleichen beide Anker.
   Fehlende Chunks werden nachgefuellt. Fehlen alle Belegtexte, greift der
   native Quellenpfad. Ein eingeschalteter Reranker ordnet den Kandidatenpool;
   die endgueltige Auswahl priorisiert weiterhin Abdeckung, sodass dies eine
   eigenstaendige Auswahl-Ablation ist.
8. Mit `render_ontology` enthaelt der Kontext vollstaendige Quellenbloecke und
   gerichtete Pfade mit Chunk-IDs. Ein Pfad wird nur dargestellt, wenn alle
   Hops durch tatsaechlich im Kontext enthaltene Quellen belegt sind. Zu grosse
   Quellenbloecke werden ausgelassen und als Trunkierung gemeldet. Ohne diese
   Option gilt das bisherige PathRAG-Rendering.

Das Requestbudget umfasst Initialisierung, Modellaufrufe, DB und Suche.
Timeouts werden als HTTP 504 gemeldet und nicht als erfolgreicher Fallback
verschluckt. Es gibt keine eigene Hintergrundarbeit ausser der bereits
vorhandenen gemeinsamen Graphvorbereitung.

## Diagnose

Die Antwort behaelt `nodes`, `paths`, `chunks`, `context`, `message` und
`execution`. Unter `ontology` stehen Einstellungen, Ontologieversion,
effektive native Parameter, der verwendete Plan, Fallbackgrund und Zaehler.
`neighbours_considered/retained` zaehlen unterschiedliche Knoten-/Schrittabfragen;
Transitionszaehler zaehlen deren Nutzung im Walk. `expanded_paths` zaehlt
Kandidaten vor Deduplizierung, `candidate_paths` danach.

Jeder ausgewaehlte Pfad liefert `flow_reliability`, `ontology_multiplier`,
`ontology_hops`, `expanded_target` und einen stabilen `path_id`. Die Hops
enthalten die ausgewaehlte gerichtete Assertion samt Quellen. Hopabdeckung
und `fully_supported_paths` beziehen sich auf die zurueckgegebenen Chunks,
nicht auf Gold-Supporting-Facts. `context_chunk_ids` und `context_truncated`
beschreiben zusaetzlich die Belegdarstellung bei `render_ontology=true`.
Fuer Gold-Recall und Full-Chain Recall muss der Evaluator weiterhin die
zurueckgegebenen Titel mit dem Datensatz vergleichen.

Optional kann `plan` im Request denselben Aufbau wie `ontology.plan` in der
Antwort haben. Damit lassen sich identische Plaene fuer gepaarte Laeufe
wiederverwenden; die Anker muessen auch im neuen Aufruf gelinkt sein.

## Offline-Tests

Vom Projekt-Root in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\graphRagPipeline\core\application;$PWD\graphRagPipeline\core\test\lightRag"
& .\.venv\Scripts\python.exe -m unittest discover -s graphRagPipeline/core/test/pathRagOntologyRetrieval -p "test_*.py" -v
```
