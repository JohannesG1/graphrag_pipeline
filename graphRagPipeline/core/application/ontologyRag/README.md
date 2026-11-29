# OntologyRag

`ontologyRag` indexiert Handbücher mit austauschbaren RDF-Ontologien und kombiniert
verifizierte Keyword-Treffer, Volltext, optionale Embeddings und strukturierte
Abfragen. Das ERP-Profil behandelt Tabellenfelder, Feldfacetten, Schritte und
Hinweise als Dokumentwissen. Der Router ist im Core unter `/ontologyRag` eingebunden.

## Start und erster Import

Es gelten die vorhandenen `DB_*`, `EMBEDDING_*` und `LLM_*`-Einstellungen des Core.
Neue Umgebungsvariablen sind nicht erforderlich. Abhängigkeiten stehen in
`../../requirements.txt`. Neo4j 5.26 wird benötigt; APOC wird nicht verwendet.
Für umfangreiche BHB-Läufe eine eigene Neo4j-Instanz vorsehen. Innerhalb einer
Instanz verwendet das Modul ausschließlich `ORRecord`, `ORItem`, `ORCorpus`,
`ORKeyword`, `ORGraphItem` und eigene Suchlabels `ORS_*`.

Der normale Core-Start stellt den Router bereit. Ein separater Dienst lässt sich
vom Repository-Root ohne die übrigen Retrieval-Warmups starten:

```powershell
.\.venv\Scripts\python.exe -m uvicorn ontologyRag.app:create_app --factory --app-dir graphRagPipeline/core/application --port 8001
```

Die API-Beschreibung steht dann unter `http://localhost:8001/docs`. Folgendes
Python-Beispiel importiert eine Markdown-Datei samt Ontologie. `source_key` ist
der stabile logische Dokumentname, `release` die bekannte fachliche Version;
eine unbekannte Version bleibt `null`.

```python
from pathlib import Path
import time
import requests

api = "http://localhost:8001/ontologyRag"

def post(path, data):
    response = requests.post(api + path, json=data, timeout=300)
    response.raise_for_status()
    return response.json()

bundle = post("/ontologies", {
    "name": "BHB-RW-Belege",
    "documents": [{
        "name": "bhb_rwbelege.ttl", "format": "turtle",
        "text": Path("ontologyLearning/referenzontologie/bhb_rwbelege.ttl").read_text(encoding="utf-8")
    }]
})
source = post("/sources", {
    "corpus_id": "bhb", "source_key": "benutzerhandbuch", "name": "BHB",
    "format": "markdown", "release": None,
    "content": Path("handbuch.md").read_text(encoding="utf-8-sig")
})
job = post("/index-jobs", {
    "corpus_id": "bhb", "source_ids": [source["id"]], "bundle_id": bundle["id"],
    "options": {"use_embeddings": False, "allow_partial": True}
})
deadline = time.monotonic() + 3600
while job["state"] in {"pending", "running"}:
    if time.monotonic() > deadline:
        raise TimeoutError("Job läuft weiter; Status über seine ID abrufen")
    time.sleep(2)
    response = requests.get(api + "/index-jobs/" + job["id"], timeout=30)
    response.raise_for_status()
    job = response.json()
if job["state"] != "succeeded":
    raise RuntimeError(job["error"] or job["state"])
print(job["findings"])
```

`allow_partial: true` ist für den vorhandenen, verlustbehafteten BHB-Markdownexport
eine bewusste Entscheidung. Sie erlaubt die Veröffentlichung mit Warnungen;
Validierungsfehler bleiben eine Sperre. Vor der Veröffentlichung die Findings
prüfen. Mit `allow_partial: false` müssen auch Strukturwarnungen behoben werden.

```python
publication = post("/publications", {
    "job_id": job["id"], "expected_snapshot_id": None
})
result = post("/retrieve", {
    "corpus_id": "bhb", "question": "Welche Felder hat DruckMetaInfoPO?",
    "options": {"keyword_search": {"mode": "auto"}}
})
print(result["status"], result["resources"], result["bundles"])
```

Bei einem Update enthält `expected_snapshot_id` die bisher aktive ID aus
`GET /corpora/bhb/publication`. Ändert ein anderer Import zwischenzeitlich den
aktiven Stand, antwortet die Veröffentlichung mit HTTP 409. Alte veröffentlichte
Snapshots bleiben über `snapshot_id` abfragbar. Eine neue Publikation enthält
genau die angegebenen Quellrevisionen; ausgelassene Quellen verschwinden aus dem
neuen Stand. Es gibt keine automatische Löschung alter Snapshots oder Suchindizes.

## Zuschaltbare Keyword-Suche

| Modus | Verhalten |
|---|---|
| `off` | Keyword-Kanal abgeschaltet; Volltext und optional Vektoren bleiben aktiv. |
| `auto` | Aktiviert sich durch explizite Begriffe, Zitate/Backticks oder technische Kennungen wie `DruckMetaInfoPO` und `DB_AUTO_X9`. ERP-Default. |
| `on` | Wie Auto, ergänzt im Fragetext wörtlich vorhandene registrierte Bezeichnungen. |
| `only` | Nur verifizierte Keyword-Treffer dürfen Startbelege liefern; zugehörige Tabellenköpfe und Hinweise dürfen hinzukommen. |

```json
{
  "corpus_id": "bhb",
  "question": "Was bedeutet Status in diesem Objekt?",
  "owner_id": "ID des gewünschten Abschnitts aus resources",
  "options": {
    "keyword_search": {
      "mode": "only",
      "terms": [{"text": "Status", "match": "token_exact"}]
    }
  }
}
```

`identifier_exact` wahrt Groß-/Kleinschreibung und Kennungsgrenzen, einschließlich
Punkt, Bindestrich, Slash und Unterstrich. `token_exact` verwendet Wortgrenzen,
`phrase_exact` eine unveränderte Zeichenfolge mit Wortgrenzen. Nur
`normalized_match` ignoriert Groß-/Kleinschreibung und Unterschiede zwischen
Whitespace-Sequenzen. Unicode-Normalisierung, Stemming, Alias- und Fuzzy-Suche
sind keine exakten Treffer.

Neo4j hält ein invertiertes Wortregister mit belegten Vorkommen. Für Interpunktion
und Phrasen dient ein eingeschränkter Scan als Kandidatenquelle; normalisierte
Phrasen verwenden ebenfalls einen Scan. Jeder Treffer wird anschließend am
Originalblock verifiziert. Treffer enthalten lokale Zeichenpositionen; zusammen
mit `block.start` ergibt sich die Position im Quelltext. Ein nicht extrahierter
Fachbegriff kann dadurch trotzdem gefunden werden.

Die Suchgrenze ist pro Begriff `max(500, candidate_limit * 10)` untersuchte
Kandidaten. Begrenzte Suche meldet `diagnostics.truncated`; ein fehlender Treffer
beweist dann keine Abwesenheit. Bei `only` ohne Begriffe folgt eine Rückfrage,
ohne belegte Treffer `insufficient_evidence`. Es gibt keinen stillen Wechsel zur
Vektorsuche. Einmalige automatische Nachsuche und Fuzzy-Suche sind noch nicht
implementiert. Gemeinsames RRF-Ranking vereinigt die Kanäle; bis zu vier
Ankerbelege bleiben vor dem optionalen Reranking geschützt.

## Ontologien und fachliche Aussagen

Ein Bundle kann mehrere Turtle- oder RDF/XML-Dokumente und SHACL-Dateien enthalten.
Seine ID bindet Inhalte, Namen, Compilerstand und Anforderungen. `owl:imports`
werden nur aus mitgelieferten, entsprechend deklarierten Ontologien aufgelöst;
Netzwerkimporte, XML-DTD und externe Entities werden nicht ausgeführt.

| Bereich | Ausführung |
|---|---|
| Klassen | Volle IRIs, mehrere Eltern, benannte äquivalente Klassen, transitive Elternsuche. |
| Instanzen | Explizit und über deklarierte Fachklassen typisierte Individuen; getrennt von Dokumentressourcen. |
| Literale | Datentyp/Sprache, numerische ERP-Facetten, Typprüfung unabhängig vom Belegstatus. |
| Domain/Range | Benannte Typen, Union/Intersection; mehrere Axiome werden gemeinsam geprüft. Fehlende Typinformationen bleiben `unknown`; explizite Disjunktheit kann eine Verletzung belegen. |
| Gerichtete Pfade | Maximal zwei Schritte, inverse und symmetrische Eigenschaften, Untereigenschaften und Zieltypen. |
| SHACL | Direkte Property-Pfade, targetClass/targetNode, min/maxCount, class, datatype, IRI/Literal, in, or/and, deactivated. Prüfung des gesamten Snapshot-Datenbestands. |
| Komplexes OWL | Restriktionen/Kardinalitäten, property chains, sameAs und weitere Konstrukte bleiben im RDF erhalten; kein vollständiger OWL-Reasoner. |

`GET /ontologies/{id}` zeigt `capabilities` und `findings`, einschließlich
`preserved_only`. Mit `required_capabilities` können benötigte Fähigkeiten beim
Import verbindlich gefordert werden. Nicht unterstützte SHACL-Constraints
verhindern die Indexierung; sie werden nicht als erfolgreich validiert behandelt.
`GET /ontologies/{id}/rdf` exportiert das zusammengeführte RDF als Turtle.
Die ursprünglichen Dokumenttexte einschließlich ihrer lexikalischen Schreibweise
bleiben unter `documents` erhalten; der Turtle-Export kann Literale normalisieren.

Das ERP-Strukturschema verwendet `urn:ontology-rag:erp:`. Felddefinitionen sind
Instanzen mit einem Abschnitt als Eigentümer. `class_mapping`, etwa
`{"field": "urn:fachschema:Felddefinition"}`, ordnet Strukturtypen vorhandenen
Ontologieklassen zu. Das Modul lernt oder ersetzt keine Fachontologie.
Ressourcen mit gleichem Namen in verschiedenen Abschnitten haben verschiedene
IDs. Wiederholte Überschriften bleiben verschiedene Vorkommen; verschobene
Abschnitte können zwischen Revisionen neue IDs erhalten.

Die Tabellenauswertung erzeugt belegte `hasField`-Beziehungen und Facetten wie
`description`, `datatype`, `length`, `controlType`, `requiredness`, `origin` und
`defaultValue`. Optionales `extract_with_llm` erzeugt lediglich Kandidaten mit
`support: unassessed`; ein enthaltenes Zitat beweist noch keine semantische
Unterstützung. Diese Kandidaten sind im Export sichtbar, aber kein Antwortbeleg.

Geprüfte Aussagen können im Quellenrequest als `assertions` mitgegeben werden:

```json
{
  "subject_name": "Status", "owner_name": "DruckMetaInfoPO",
  "predicate": "urn:ontology-rag:erp:editable",
  "object": {
    "kind": "literal", "value": "false",
    "datatype": "http://www.w3.org/2001/XMLSchema#boolean"
  },
  "quote": "Bei Archivdruck ist keine Änderung erlaubt.",
  "condition": {"op": "eq", "key": "archive", "value": true},
  "polarity": "positive"
}
```

Subjekt und Zitat müssen jeweils eindeutig auflösbar sein. Die fachliche
Prüfung dieser Eingabe liegt beim Importeur; die Software prüft Identität,
Quellenposition und Schema, nicht die Bedeutung des Zitats. Objektverweise
verwenden vorhandene Ressourcen-IDs beziehungsweise Individuen-IRIs.
`all`, `any`, `not`, `eq/ne/gt/ge/lt/le` bilden Bedingungen. Fehlende Situationsdaten
bleiben unbekannt. Regelfragen melden sie in `missing_context`; mit
`situation: {"archive": true}` steht die Anwendbarkeit in `diagnostics.applicability`.
Allgemeine automatische Regelinterpretation und eine Review-Oberfläche fehlen.

## Retrieval und Quellenkontext

Der deterministische Planner erkennt Feldlisten, Schritte, Regelfragen und
Unter-/Oberklassen. Einfache Längenfilter wie „Länge größer als 40“ werden direkt
übersetzt. Komplexere Abfragen erhalten einen expliziten `plan` mit `anchor_ids`,
`owner_id`, `steps`, `schema_iri` oder `literal_filter`. Es wird kein frei
generiertes Cypher ausgeführt. Beispiel für eine gerichtete Rückwärtsabfrage:

```json
{
  "corpus_id": "bhb", "question": "Welche Objekte verweisen darauf?",
  "plan": {
    "intent": "graph", "anchor_ids": ["urn:fachschema:konkretesObjekt"],
    "steps": [{"predicate": "urn:fachschema:verweistAuf", "direction": "incoming"}]
  }
}
```

Listen verwenden die gespeicherten Feldzuordnungen und `offset`/`page_size` mit
`next_offset`, unabhängig vom Text-Top-k. `complete_for_declared_scope` gilt nur
für vollständig zugeordnete Tabellenzeilen des gewählten Abschnitts, ohne
Strukturwarnungen im Snapshot. Es beweist keine fachliche Vollständigkeit des
Originalhandbuchs. Schrittlisten behalten die Quellenreihenfolge, beanspruchen
derzeit aber keine Vollständigkeit. Begrenzte Graphpfade sind ebenfalls keine
vollständige transitive Erreichbarkeitsabfrage.

Tabellenzeilen führen Tabellenkopf, Elternüberschrift und Hinweise desselben
Abschnitts als zusammengehörigen Kontext. Hinweise werden dabei konservativ als
Abschnittskontext beigegeben; eine fachliche Geltung für jede Zeile wird daraus
nicht abgeleitet. Das Budget verwirft ganze Bündel. Seine konservative Rechnung
verwendet UTF-8-Bytes als Tokenobergrenze. Zu große Bündel erscheinen als
begrenzte Abdeckung. Ein modellabhängiger Tokenizer ist noch nicht angebunden.

PDF-Import erwartet Base64 unter `content` und `format: pdf_base64`. Er liefert
seitenbezogenen Text, keine geprüfte Tabellenrekonstruktion und kein OCR.
`start/end` sind dann Positionen im extrahierten Seitentext. Markdown behält
Originalspannen; bei nivellierten BHB-Überschriften wird die Kapitelnummerntiefe
berücksichtigt. Original-AsciiDoc mit Includes, PDF-Linkziele und Screenshot-
Retrieval sind noch keine unterstützten Importpfade.

`ontology_enabled: false` schaltet Ontologieressourcen, Schemafragen und
ontologiegeleitete Traversierung ab. Dokumentstruktur bleibt abfragbar.
Vektoren sind optional und brauchen das zum Snapshot passende Modell und die
passende Dimension. Jeder Snapshot hat eigene Volltext- und Vektorindizes.
Bei einem zusätzlichen `release`-Filter in einem Snapshot mit mehreren Releases
wird Vektorsuche derzeit ausgelassen; Volltext, Keyword und Struktur filtern
auf die gewünschte Version. Für Vektorvergleiche je Release einen eigenen
Snapshot verwenden. Das Modul verwendet keinen globalen Entity-Graph-Cache.

`POST /answer` liefert standardmäßig belegte Textauszüge. `generate: true`
aktiviert den vorhandenen Chat-Provider. Unbekannte Zitat-IDs oder Modellfehler
führen zu den Auszügen zurück. Die Zitat-ID-Prüfung ist keine automatische
semantische Prüfung einer generierten Antwort. Bei offenen Kontextfragen wird
keine Antwortgenerierung gestartet.

## API, Wiederaufnahme und Betrieb

| Endpunkt nach `/ontologyRag` | Zweck |
|---|---|
| `POST /ontologies`, `GET /ontologies/{id}` | Bundle importieren und Fähigkeiten prüfen. |
| `GET /ontologies/{id}/rdf`, `/terms` | RDF und paginiertes Schema. |
| `POST /sources`, `GET /sources/{id}` | Unveränderliche Quellrevision; Metadaten ohne Rohtext in der Antwort. |
| `POST /index-jobs`, `GET /index-jobs/{id}` | Dauerhaften Job starten/status lesen. |
| `POST /index-jobs/{id}/retry`, `/cancel` | Fehlgeschlagenen/abgebrochenen Job wiederaufnehmen oder laufenden Job abbrechen. |
| `POST /publications`, `GET /corpora/{id}/publication` | Stand atomar freigeben/aktive ID lesen. |
| `POST /retrieve`, `/answer` | Belege beziehungsweise Antwort. |
| `GET /snapshots/{id}/{resource|fact|block}` | Export mit `corpus_id`, `after`, `limit`, `next_after`. |
| `GET /evidence/{snapshot}/{block}` | Originalbeleg mit `corpus_id`. |

Job-ID und Fingerprint machen identische Importaufträge idempotent. Ein Worker
beansprucht den Job mit Epochennummer und 300-Sekunden-Lease; ein Heartbeat
verlängert sie während langsamer Modellaufrufe. Jede Projektionsmutation prüft
die Lease. Ein abgelöster Worker kann keine weiteren Fakten oder Blöcke schreiben.
Fertige Quellen und unveränderliche Extraktionsstufen werden bei Wiederaufnahme
verwendet. Ein Fehler markiert den Job als `failed`, niemals als abgeschlossen.
Ein abweichendes Embedding-Modell kann einen bestehenden Job nicht fortsetzen.

Ein Prozess bearbeitet jeweils einen Job; mehrere Core-Prozesse koordinieren
sich über die Datenbank. Abbruch verhindert weitere Schreibvorgänge, beendet
einen bereits laufenden externen Modellrequest aber nicht sofort. Herunterfahren
wartet höchstens fünf Sekunden auf den Worker; nach Prozessende ermöglicht der
Lease-Ablauf die Wiederaufnahme. Neuindizierung kostet weiterhin einen eigenen
Snapshot einschließlich Embeddings. Eine automatische Aufbewahrungsregel und
Wiederverwendung identischer Embeddings über Snapshots hinweg fehlen.

Der Dienst übernimmt die Zugriffsgrenze des vorhandenen Core. `corpus_id` prüft
die Zuordnung, ist aber keine Benutzerberechtigung. Ein öffentliches oder
mehrmandantenfähiges Deployment benötigt dessen Authentisierung/Zugriffskontrolle.

## Codegrenzen und Prüfung

`ontology.py` kompiliert das Schema, `ingestion.py` erhält Dokumentstruktur,
`knowledge.py` projiziert Dokumentwissen und Regeln, `validation.py` prüft Typen.
`indexing.py` steuert Jobs, `storage.py` implementiert Memory-/Neo4j-Speicherung,
`keywords.py` prüft Wortlaut, `retrieval.py` plant und bündelt Belege.
`runtime.py` bindet die bestehenden DB-/Modellclients ein, `api.py` den Router.
Das Modul liegt vollständig im Core-Buildkontext; ein gemeinsames installierbares
Paket mit `ontologyLearning` ist noch nicht herausgelöst.

Offline-Abnahme vom Repository-Root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s graphRagPipeline/core/test/ontologyRag -p test_module.py -v
```

Dieselben Pipeline-Verträge können gegen eine leere, wegwerfbare Neo4j-Instanz
ohne Authentisierung geprüft werden. Der Runner verweigert einen nicht leeren
Datenbestand und verwendet keine Deployment-Einstellungen:

```powershell
.\.venv\Scripts\python.exe -m graphRagPipeline.core.test.ontologyRag.run_neo4j --uri bolt://127.0.0.1:TESTPORT
```

Tests prüfen Schemaidentität, Quellenpositionen, Gleichnamigkeit, Bedingungen,
Keyword-Modi, Mengen-/Literalfragen, SHACL-Sperren, Job-Fencing, Wiederaufnahme,
Snapshot-Wechsel, Vektoren, Quellenzitate und den API-Durchlauf. Sie ersetzen
keinen Retrievalbenchmark auf fachlich annotierten BHB-Fragen. Modellaufrufe
verwenden dort Testimplementierungen; ein Leistungsgewinn durch echte Embeddings,
Reranking oder generierte Antworten wird damit nicht nachgewiesen.
