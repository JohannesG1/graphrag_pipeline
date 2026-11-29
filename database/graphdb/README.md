# Graph-DB und isolierte Indexlaeufe

## Warum eine zweite Instanz und keine zweite Datenbank

Neo4j Community kennt neben `system` nur die Datenbank `neo4j`; `CREATE
DATABASE` gehoert zur Enterprise Edition. Eine Indexvariante bekommt deshalb
einen eigenen Container mit eigenem Volume und eigenen Ports. Das ist ohnehin
die schaerfere Isolation: zwei Instanzen teilen weder Page-Cache noch
Vektorindizes, und ein versehentlicher Seeder-Lauf kann die andere Variante
nicht erreichen.

`start-local-instance.ps1` baut aus dem `Dockerfile` in diesem Ordner, also mit
derselben APOC-Allowlist wie die Clusterinstanz.

## Lauf fuer 500 HotpotQA-Fragen auf dem typisierten Index

Drei Terminals, der Reihe nach. Alle Pfade relativ zum Projekt-Root.

**1. Leere Instanz starten**

```powershell
.\database\graphdb\start-local-instance.ps1 `
    -InstanceName neo4j-typed-hotpot500 -BoltPort 7690 -HttpPort 7475
```

Warten, bis <http://localhost:7475> antwortet.

**2. Core gegen diese Instanz starten**

```powershell
.\graphRagPipeline\core\startup-typed.ps1 -DbPort 7690 -ApiPort 8001
```

Der regulaere Core auf 8000 laeuft unberuehrt weiter und sieht die neue
Instanz nicht.

**3. Seeder auf den typisierten Endpunkt richten**

```powershell
.\database\graphdb\seeder\seed-local.ps1
```

Setzt Endpunkt, Port und Fragenbereich in einem Aufruf und prueft vorher, dass
unter der Adresse ein bereiter Core mit genau diesem Pfad laeuft. Defaults:
`/indexingTyped/index` auf Port 8001, Fragen 0-499, 8 Worker.

Ohne dieses Skript greifen die Modul-Defaults - `/lightRag/index` auf Port
8000 - und der Lauf landet in der Baseline-Instanz. Wer die Variablen von Hand
setzt, braucht **beide** im selben PowerShell-Fenster:

```powershell
$env:API_BASE_URL = "http://127.0.0.1:8001"
$env:API_PATH     = "/indexingTyped/index"
$env:DATASET_COUNT = "500"
$env:DATASET_START = "0"
$env:MAX_WORKERS  = "8"

cd .\database\graphdb\seeder
& ..\..\..\.venv\Scripts\python.exe -m graphdbseeder.HotpotQqGraphDbSeeder
```

`DATASET_COUNT=500` indexiert die ersten 500 Validation-Fragen mit **allen
zehn** Absaetzen je Frage, Gold wie Distraktoren. Ueber alle Fragen hinweg
wiederholte Titel werden serverseitig an der stabilen Dokument-ID uebersprungen;
erwartbar sind daher rund 4.000-5.000 statt 5.000 Dokumente.

`MAX_WORKERS` bewusst niedriger als die 40 des Cluster-Jobs: lokal ist der
LLM-Endpunkt der Engpass, und ein Ueberholen erzeugt nur Retries.

## Endpunkte

| Variante | `API_PATH` |
|---|---|
| Basis (LightRAG) | `/lightRag/index` (Default) |
| Ontologie mit Assertion-Ebene | `/indexingOntology/index` |
| Typisierte Kanten | `/indexingTyped/index` |

Der Default steht bewusst auf der Basis: ein unkonfigurierter Lauf soll nie
eine Indexvariante in eine Baseline-Instanz schreiben.

## Danach pruefen

Im Browser auf <http://localhost:7475>:

```cypher
MATCH (d:Document) RETURN count(d) AS dokumente;
MATCH (c:Chunk)    RETURN count(c) AS chunks;
MATCH (e:Entity)   RETURN count(e) AS entitaeten;
MATCH ()-[r:RELATED]-() RETURN count(r) AS related_kanten;

// Typebene: Kanten je Praedikat
MATCH ()-[r]->() WHERE r.typedPredicate IS NOT NULL
RETURN r.typedPredicate AS praedikat, r.typedValidationStatus AS status,
       count(*) AS anzahl
ORDER BY anzahl DESC;

// Typebene: Entitaeten je Primaerklasse
MATCH (e:Entity) WHERE e.typedPrimaryType IS NOT NULL
RETURN e.typedPrimaryType AS klasse, count(*) AS anzahl
ORDER BY anzahl DESC LIMIT 20;

// Kontrolle: kein Rest der Assertion-Variante in dieser Instanz
MATCH (n) WHERE n:IndexingOntologyAssertion OR n:IndexingOntologyClass
RETURN count(n) AS darf_null_sein;
```

## Zuruecksetzen

```powershell
docker rm -f neo4j-typed-hotpot500
docker volume rm neo4j-typed-hotpot500-data neo4j-typed-hotpot500-logs
```

## Sichern und Wiederherstellen

Community kann nicht online dumpen. `backup-instance.ps1` stoppt die Instanz,
dumpt `neo4j` und `system` in einem Wegwerf-Container mit `--volumes-from`,
verifiziert beide Dumps mit `load --info` und startet die Instanz wieder.

```powershell
.\database\graphdb\backup-instance.ps1 `
    -ContainerName neo4j-typed-hotpot500 -Label typed-hotpot500
```

Ziel ist `D:\neo4j-backups\<Label>-<Zeitstempel>` mit einem `BACKUP.md`, das
die Kennzahlen **vor** dem Dump festhaelt.

`restore-instance.ps1` ist das Gegenstueck: Dump lesen, in leere Volumes laden,
danach erst starten. `-Label` waehlt den juengsten Stand dieses Labels.

```powershell
.\database\graphdb\restore-instance.ps1 -Label full-indexed-light-ontology
```

Wiederhergestellt wird nur `neo4j`. Der `system`-Dump traegt Nutzer und
Datenbankregister der Quellinstanz und wird nur mit `-IncludeSystem` geladen.

Am Ende werden die Kennzahlen der geladenen Instanz und die Sollwerte aus dem
`BACKUP.md` nebeneinander ausgegeben, dazu jeder Index, der nicht `ONLINE` ist
-- ein Index im Zustand `FAILED` bleibt es und blockiert spaeter den Core-Start.

## Weitere Varianten

Fuer eine Vergleichszelle dieselbe Prozedur mit anderem Namen, Port und
`API_PATH`, zum Beispiel:

```powershell
.\database\graphdb\start-local-instance.ps1 `
    -InstanceName neo4j-base-hotpot500 -BoltPort 7692 -HttpPort 7476
```

Nur Instanzen mit **identischem Fragenbereich** (`DATASET_START`,
`DATASET_COUNT`) sind gegeneinander auswertbar.
