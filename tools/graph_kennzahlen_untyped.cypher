// Kennzahlen des untypisierten LightRAG-Graphen (HotpotQA)
// Neo4j 5.26 Community, APOC Core (allowlist: apoc.path.*, apoc.version) -- kein GDS.
// Schema: (:Document)<-[:PART_OF]-(:Chunk)<-[:referenced_in]-(:Entity)-[:RELATED]->(:Entity)
//         (:Chunk)-[:next]->(:Chunk);  c.document = HotpotQA-Titel
// Laufzeit: Abschnitte 1-6 sind Sekunden bis wenige Minuten. Abschnitt 7 (Kanten
// mit Dokumentkontext) und 8 (Komponente) sind die teuren Laeufe -- einzeln fahren.


// ===========================================================================
// 1  Grundgroessen und abgeleitete Dichte
// ===========================================================================

MATCH (d:Document)        WITH count(d) AS documents
MATCH (c:Chunk)           WITH documents, count(c) AS chunks
MATCH (e:Entity)          WITH documents, chunks, count(e) AS entities
MATCH ()-[r:RELATED]->()  WITH documents, chunks, entities, count(r) AS relations
MATCH ()-[m:referenced_in]->()
WITH documents, chunks, entities, relations, count(m) AS references
RETURN documents, chunks, entities, relations, references,
       round(1.0*relations/entities, 4)           AS relationen_je_entitaet,
       round(2.0*relations/entities, 4)           AS mittlerer_grad,
       2.0*relations/(1.0*entities*(entities-1))  AS dichte,
       round(1.0*references/entities, 4)          AS chunks_je_entitaet,
       round(1.0*entities/chunks, 4)              AS entitaeten_je_chunk_brutto;

// Vollstaendigkeit des Index -- unverarbeitete Dokumente verfaelschen jeden Nenner
MATCH (d:Document)
RETURN coalesce(d.lightRagStatus,'<ohne>') AS status, count(*) AS n
ORDER BY n DESC;


// ===========================================================================
// 2  Gradverteilung (ungerichtet ueber RELATED)
// ===========================================================================

MATCH (e:Entity)
WITH e, COUNT { (e)-[:RELATED]-() } AS deg
RETURN count(e)                    AS entitaeten,
       round(avg(deg), 4)          AS grad_avg,
       percentileDisc(deg, 0.5)    AS grad_median,
       percentileDisc(deg, 0.75)   AS grad_p75,
       percentileDisc(deg, 0.90)   AS grad_p90,
       percentileDisc(deg, 0.99)   AS grad_p99,
       percentileDisc(deg, 0.999)  AS grad_p999,
       max(deg)                    AS grad_max,
       round(stDev(deg), 4)        AS grad_sd,
       sum(CASE WHEN deg = 0 THEN 1 ELSE 0 END) AS isoliert,
       sum(CASE WHEN deg = 1 THEN 1 ELSE 0 END) AS blaetter,
       sum(CASE WHEN deg = 2 THEN 1 ELSE 0 END) AS grad_2;

// Vollstaendiges Gradhistogramm -- Export fuer den Log-Log-Plot (Power-Law-Pruefung)
MATCH (e:Entity)
WITH COUNT { (e)-[:RELATED]-() } AS deg
RETURN deg, count(*) AS n
ORDER BY deg;

// Richtungsasymmetrie: LightRAG-Relationen sind semantisch ungerichtet, aber
// gerichtet gespeichert. Starke Asymmetrie heisst, dass die Extraktion eine
// feste Argumentreihenfolge erzwingt -- relevant fuer PPR ohne Symmetrisierung.
MATCH (e:Entity)
WITH e, COUNT { (e)-[:RELATED]->() } AS out_deg, COUNT { (e)<-[:RELATED]-() } AS in_deg
RETURN round(avg(out_deg),4) AS out_avg, percentileDisc(out_deg,0.5) AS out_median, max(out_deg) AS out_max,
       round(avg(in_deg),4)  AS in_avg,  percentileDisc(in_deg,0.5)  AS in_median,  max(in_deg)  AS in_max;


// ===========================================================================
// 3  Hubs und Konzentration der Kantenmasse
// ===========================================================================

// Anteil aller Kantenenden, der auf die obersten x % der Entitaeten entfaellt.
// Das ist die belastbare Hub-Aussage: nicht "wie viele Hubs", sondern
// "wie viel Graph haengt an ihnen".
MATCH (e:Entity)
WITH e, COUNT { (e)-[:RELATED]-() } AS deg
ORDER BY deg DESC
WITH collect(deg) AS degs
WITH degs, size(degs) AS n, reduce(s = 0, d IN degs | s + d) AS summe
WITH degs, n, summe,
     toInteger(n * 0.001) AS k001, toInteger(n * 0.01) AS k01, toInteger(n * 0.1) AS k10
RETURN n AS entitaeten, summe / 2 AS kanten,
       round(1.0 * reduce(s=0, d IN degs[0..k001] | s+d) / summe, 4) AS anteil_top_0_1_prozent,
       round(1.0 * reduce(s=0, d IN degs[0..k01]  | s+d) / summe, 4) AS anteil_top_1_prozent,
       round(1.0 * reduce(s=0, d IN degs[0..k10]  | s+d) / summe, 4) AS anteil_top_10_prozent;

// Hub-Schwellen: wie viele Entitaeten liegen ueber welchem Grad
MATCH (e:Entity)
WITH COUNT { (e)-[:RELATED]-() } AS deg
WITH collect(deg) AS degs
UNWIND [5, 10, 20, 50, 100, 200, 500, 1000] AS schwelle
RETURN schwelle AS min_grad,
       size([d IN degs WHERE d >= schwelle]) AS entitaeten,
       round(100.0 * size([d IN degs WHERE d >= schwelle]) / size(degs), 4) AS prozent
ORDER BY schwelle;

// Die 50 groessten Hubs namentlich -- fuer die qualitative Einordnung im Text
// (sind das echte Entitaeten oder Extraktionsartefakte wie "United States", "film"?)
MATCH (e:Entity)
WITH e, COUNT { (e)-[:RELATED]-() } AS deg
ORDER BY deg DESC LIMIT 50
RETURN e.name AS name,
       e.lightRagEntityType AS typ,
       deg AS grad,
       COUNT { (e)-[:referenced_in]->(:Chunk) } AS chunks,
       size(coalesce(e.descriptions, [])) AS beschreibungsfragmente;


// ===========================================================================
// 4  Referenzen: Entitaeten je Chunk / Dokument und umgekehrt
// ===========================================================================

MATCH (e:Entity)
WITH e, COUNT { (e)-[:referenced_in]->(:Chunk) } AS refs
RETURN round(avg(refs),4) AS refs_avg, percentileDisc(refs,0.5) AS refs_median,
       percentileDisc(refs,0.9) AS refs_p90, percentileDisc(refs,0.99) AS refs_p99,
       max(refs) AS refs_max,
       sum(CASE WHEN refs = 0 THEN 1 ELSE 0 END) AS ohne_chunk,
       sum(CASE WHEN refs = 1 THEN 1 ELSE 0 END) AS genau_ein_chunk;

// Extraktionsdichte je Chunk; leere Chunks sind stille Extraktionsausfaelle
MATCH (c:Chunk)
WITH c, COUNT { (:Entity)-[:referenced_in]->(c) } AS ents
RETURN count(c) AS chunks, round(avg(ents),4) AS avg, percentileDisc(ents,0.5) AS median,
       percentileDisc(ents,0.9) AS p90, max(ents) AS max,
       sum(CASE WHEN ents = 0 THEN 1 ELSE 0 END) AS chunks_ohne_entitaet;

MATCH (d:Document)
WHERE NOT EXISTS { (:Entity)-[:referenced_in]->(:Chunk)-[:PART_OF]->(d) }
RETURN count(d) AS dokumente_ohne_entitaet;

// Chunks je Dokument (Chunking-Verhalten bei HotpotQA-Absaetzen)
MATCH (c:Chunk)-[:PART_OF]->(d:Document)
WITH d, count(c) AS n
RETURN round(avg(n),4) AS avg, percentileDisc(n,0.5) AS median, max(n) AS max,
       sum(CASE WHEN n = 1 THEN 1 ELSE 0 END) AS ein_chunk_dokumente;


// ===========================================================================
// 5  Brueckenentitaeten -- der Multi-Hop-relevante Kern
// ===========================================================================

// Nur Entitaeten in mindestens zwei Dokumenten koennen HotpotQA-Bruecken tragen.
// c.document ist der HotpotQA-Titel, spart den Hop ueber PART_OF.
MATCH (e:Entity)-[:referenced_in]->(c:Chunk)
WITH e, count(DISTINCT c.document) AS docs
RETURN count(e) AS entitaeten_mit_dokument,
       round(avg(docs),4) AS docs_avg, percentileDisc(docs,0.5) AS docs_median,
       percentileDisc(docs,0.99) AS docs_p99, max(docs) AS docs_max,
       sum(CASE WHEN docs = 1  THEN 1 ELSE 0 END) AS nur_ein_dokument,
       sum(CASE WHEN docs >= 2 THEN 1 ELSE 0 END) AS brueckenkandidaten,
       sum(CASE WHEN docs >= 5 THEN 1 ELSE 0 END) AS docs_ab_5,
       sum(CASE WHEN docs >= 50 THEN 1 ELSE 0 END) AS docs_ab_50;

// Die staerksten Bruecken namentlich
MATCH (e:Entity)-[:referenced_in]->(c:Chunk)
WITH e, count(DISTINCT c.document) AS docs
ORDER BY docs DESC LIMIT 40
RETURN e.name AS name, e.lightRagEntityType AS typ, docs,
       COUNT { (e)-[:RELATED]-() } AS grad;

// Erreichbarkeitsdeckel fuer ein konkretes Gold-Paar (Vorlage; ueber den Treiber
// fuer alle Gold-Paare des Splits schleifen und die Trefferquote berichten).
// shared_entities > 0  -> Ein-Knoten-Bruecke; one_hop -> Kante zwischen den Mengen.
MATCH (:Document {lightRagName:$titleA})<-[:PART_OF]-(:Chunk)<-[:referenced_in]-(ea:Entity)
WITH collect(DISTINCT ea) AS A
MATCH (:Document {lightRagName:$titleB})<-[:PART_OF]-(:Chunk)<-[:referenced_in]-(eb:Entity)
WITH A, collect(DISTINCT eb) AS B
RETURN size(A) AS entitaeten_a, size(B) AS entitaeten_b,
       size([x IN A WHERE x IN B]) AS gemeinsame_entitaeten,
       EXISTS { MATCH (x)-[:RELATED]-(y) WHERE x IN A AND y IN B } AS ein_hop_verbunden;


// ===========================================================================
// 6  Kantenqualitaet: Parallelkanten, Reziprozitaet, Belegstaerke, Vokabular
// ===========================================================================

MATCH (e:Entity)-[r:RELATED]->(e)
RETURN count(r) AS selbstschleifen;

// MERGE laeuft auf r.lightRagId, nicht auf dem Endpunktpaar -- Parallelkanten
// zwischen demselben Paar sind moeglich und blaehen die Kantenzahl auf.
MATCH (a:Entity)-[r:RELATED]->(b:Entity)
WITH a, b, count(r) AS c
RETURN sum(c) AS relationen, count(*) AS geordnete_paare,
       sum(CASE WHEN c > 1 THEN c - 1 ELSE 0 END) AS ueberzaehlige_parallelkanten,
       max(c) AS max_parallel;

MATCH (a:Entity)-[:RELATED]->(b:Entity)
WHERE elementId(a) < elementId(b) AND EXISTS { (b)-[:RELATED]->(a) }
RETURN count(DISTINCT [elementId(a), elementId(b)]) AS reziproke_paare;

// Distinkte ungerichtete Paare -- die Zahl, die man als "Kanten" berichten sollte,
// wenn PPR ohnehin symmetrisiert
MATCH (a:Entity)-[:RELATED]-(b:Entity)
WHERE elementId(a) < elementId(b)
RETURN count(DISTINCT [elementId(a), elementId(b)]) AS distinkte_ungerichtete_paare;

// Belegstaerke: Kanten mit genau einem Beleg sind nicht korroboriert
MATCH ()-[r:RELATED]->()
RETURN round(avg(r.weight),4) AS weight_avg, percentileDisc(r.weight,0.5) AS weight_median,
       min(r.weight) AS weight_min, max(r.weight) AS weight_max,
       round(avg(r.mentionCount),4) AS mentions_avg,
       percentileDisc(r.mentionCount,0.5) AS mentions_median, max(r.mentionCount) AS mentions_max,
       sum(CASE WHEN coalesce(r.mentionCount,1) = 1 THEN 1 ELSE 0 END) AS nur_ein_beleg,
       sum(CASE WHEN coalesce(r.mentionCount,1) >= 3 THEN 1 ELSE 0 END) AS ab_drei_belegen;

// Emergentes Typvokabular -- direkte Gegenzahl zu den 56 Klassen der Heavy-Ontologie
MATCH (e:Entity)
WITH coalesce(e.lightRagEntityType, '<ohne>') AS typ, count(*) AS n
RETURN count(*) AS distinkte_typen,
       sum(CASE WHEN n = 1 THEN 1 ELSE 0 END) AS typen_nur_einmal_vergeben,
       max(n) AS groesster_typ,
       sum(n) AS entitaeten;

MATCH (e:Entity)
WITH coalesce(e.lightRagEntityType, '<ohne>') AS typ, count(*) AS n
RETURN typ, n ORDER BY n DESC LIMIT 40;

// Emergentes Praedikatsvokabular -- Gegenzahl zu den 30 Praedikaten
MATCH ()-[r:RELATED]->()
UNWIND coalesce(r.keywords, []) AS kw
WITH trim(toLower(kw)) AS kw WHERE kw <> ''
WITH kw, count(*) AS n
RETURN count(*) AS distinkte_keywords,
       sum(CASE WHEN n = 1 THEN 1 ELSE 0 END) AS nur_einmal,
       sum(n) AS vorkommen;

MATCH ()-[r:RELATED]->()
UNWIND coalesce(r.keywords, []) AS kw
WITH trim(toLower(kw)) AS kw WHERE kw <> ''
RETURN kw, count(*) AS n ORDER BY n DESC LIMIT 40;


// ===========================================================================
// 7  Namens- und Mergequalitaet (traegt die Aussage "einzigartige Entitaeten")
// ===========================================================================

// Der Constraint liegt auf lightRagId, auf lightRagCanonicalName nur ein Index.
// Doppelte kanonische Namen sind also moeglich und relativieren die 388.571.
MATCH (e:Entity)
WHERE e.lightRagCanonicalName IS NOT NULL
WITH e.lightRagCanonicalName AS c, count(*) AS n
WHERE n > 1
RETURN count(*) AS doppelte_kanonische_namen,
       sum(n) AS betroffene_entitaeten,
       sum(n - 1) AS ueberzaehlig,
       max(n) AS schlimmster_fall;

MATCH (e:Entity)
RETURN round(avg(size(e.name)),4) AS namenslaenge_avg,
       percentileDisc(size(e.name),0.5) AS namenslaenge_median,
       max(size(e.name)) AS namenslaenge_max,
       sum(CASE WHEN size(e.name) > 60 THEN 1 ELSE 0 END) AS sehr_lang,
       sum(CASE WHEN size(split(e.name,' ')) >= 6 THEN 1 ELSE 0 END) AS satzartig,
       sum(CASE WHEN e.name =~ '^[0-9 .,\\-]+$' THEN 1 ELSE 0 END) AS rein_numerisch;

// Mergegrad: wie viele Entitaeten haben Beschreibungen aus mehreren Chunks
MATCH (e:Entity)
WITH size(coalesce(e.descriptions, [])) AS n
RETURN round(avg(n),4) AS avg, percentileDisc(n,0.5) AS median, max(n) AS max,
       sum(CASE WHEN n > 1 THEN 1 ELSE 0 END) AS zusammengefuehrt,
       sum(CASE WHEN n = 0 THEN 1 ELSE 0 END) AS ohne_beschreibung;


// ===========================================================================
// 8  Dokumentuebergreifende Kanten  -- TEUER, einzeln fahren
// ===========================================================================

// Extraktion laeuft je Chunk; eine Kante zwischen Entitaeten ohne gemeinsames
// Dokument entsteht nur durch Namensmerge. Der Anteil beziffert, wie viel
// Graphstruktur ueberhaupt ueber Dokumentgrenzen hinweg neu ist.
MATCH (a:Entity)-[r:RELATED]->(b:Entity)
CALL {
  WITH a, b
  MATCH (a)-[:referenced_in]->(ca:Chunk)
  WITH collect(DISTINCT ca.document) AS da, b
  MATCH (b)-[:referenced_in]->(cb:Chunk)
  WITH da, collect(DISTINCT cb.document) AS db
  RETURN size([x IN da WHERE x IN db]) AS gemeinsam
}
RETURN sum(CASE WHEN gemeinsam = 0 THEN 1 ELSE 0 END) AS dokumentuebergreifend,
       sum(CASE WHEN gemeinsam > 0 THEN 1 ELSE 0 END) AS innerhalb_dokument,
       count(*) AS kanten;


// ===========================================================================
// 9  Konnektivitaet ohne GDS  -- TEUER, einzeln fahren
// ===========================================================================

// Groesste Zusammenhangskomponente ab dem staerksten Hub. apoc.path.* ist als
// einziges Paket allowlisted und unrestricted (database/graphdb/Dockerfile).
// Bei Heap-Problemen: maxLevel schrittweise erhoehen statt -1.
MATCH (e:Entity)
WITH e, COUNT { (e)-[:RELATED]-() } AS deg
ORDER BY deg DESC LIMIT 1
CALL apoc.path.subgraphNodes(e, {relationshipFilter:'RELATED', maxLevel:-1, bfs:true, limit:-1})
YIELD node
RETURN count(node) AS groesste_komponente;

// BFS-Schalenprofil ab einem Hub: wie schnell saettigt der Graph
MATCH (e:Entity)
WITH e, COUNT { (e)-[:RELATED]-() } AS deg
ORDER BY deg DESC LIMIT 1
CALL apoc.path.spanningTree(e, {relationshipFilter:'RELATED', maxLevel:5, bfs:true})
YIELD path
RETURN length(path) AS hops, count(*) AS knoten
ORDER BY hops;

// Fuer Komponentenzahl, Clusterkoeffizient, Dreiecke, PageRank und mittlere
// Pfadlaenge gibt es in dieser Instanz keine Prozedur. Kantenliste exportieren
// und in igraph/networkx rechnen -- 675k Kanten sind dort trivial:
//   MATCH (a:Entity)-[:RELATED]->(b:Entity)
//   RETURN a.lightRagId AS src, b.lightRagId AS dst;
