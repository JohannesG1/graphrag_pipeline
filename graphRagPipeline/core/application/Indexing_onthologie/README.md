# Ontology-constrained indexing

`Indexing_onthologie` indexes documents into the shared LightRAG graph and
adds a versioned ontology layer. The first schema is hard coded and contains
56 entity classes and 30 relation predicates.

## API

- `GET /indexingOntology/schema`
- `POST /indexingOntology/index`
- `GET /indexingOntology/documents/{document_id}/status`

## Indexing behavior

1. Split and embed a document with the standard LightRAG pipeline.
2. Extract typed entities and directed relations in one grounded LLM call.
   Retry malformed JSON once with the validation error and unchanged source.
3. Resolve class and predicate aliases against the hard-coded ontology.
4. Validate every predicate against its domain and range.
5. Validate quoted evidence independently from schema conformance.
6. Keep unverified assertions in probationary metadata; by default their native
   LightRAG `RELATED` edge remains for topology parity, while only grounded
   assertions explicitly annotate that edge with ontology metadata.
7. Add resolved ontology types to entity embedding texts and controlled
   predicates to relation/triple embedding texts.
8. Use one directed assertion identity per subject-predicate-object fact and
   attach all supporting chunk descriptions and quotes to it.
9. Fall back to `entity` or `related_to` for grounded source facts whose schema
   values cannot be resolved.
10. Persist native LightRAG entities and grounded `RELATED` relations for
    compatibility alongside class memberships and directed assertion nodes.

The ontology version is part of generated document identifiers. Experimental
ontology variants must still use isolated database instances or namespaces so
that their graph projections cannot influence one another.

## Small comparison ontology

`ontology_small.py` defines `SMALL_ONTOLOGY` with 12 classes and the 34
predicates of Refined 2.1. It is a class-granularity projection, not the
historical 12-class schema. `SMALL_CLASS_BY_REFINED` maps every Refined 2.1
class explicitly; predicate keys, labels, descriptions, aliases and direction
are preserved while domain and range classes are projected. This keeps
question-critical distinctions such as `born_on` versus `died_on` and `won`
versus `nominated_for` available to retrieval.

The definition and mapping are available for a controlled granularity study.
The indexing and retrieval endpoints still use their configured ontologies;
importing `SMALL_ONTOLOGY` alone does not change a running pipeline.

## Refined Extended comparison ontology

`ontology_refined_extended.py` defines `HEAVY_REFINED_EXTENDED_ONTOLOGY`
(version 2.3.0). It preserves all 59 Refined 2.1 classes and all 34 existing
predicates, adds the `material` class, and adds 39 predicates (60 classes / 73
predicates in total). `REFINED_EXTENDED_CLASSES` and
`REFINED_EXTENDED_RELATIONS` identify exactly what was added.

The additions cover family, residence, language and cause of death; ownership,
leadership and organization history; authorship-adjacent work roles, setting,
translation and distribution; event venue, start/end dates and award grantors;
geographic adjacency and watercourses; and biological, medical and product
relations. Inheritance makes each predicate applicable to subclasses, so the
vocabulary does not need a separate predicate for every pair of the 60 classes.
The vocabulary is intended for the HotpotQA comparison, not as a complete
description of every possible real-world relation.

Adding predicates can also increase ambiguity during extraction and path
planning. The definition alone does not create assertions in an existing graph
or switch the indexing and retrieval defaults. Compare it with Refined 2.1 in
separate graph namespaces and measure grounded predicate use, fallback rate,
domain/range violations, path branching, and question-answer quality on the
same questions.

## YAGO 4.5 upper ontology

`ontology_yago45.py` defines `YAGO45_ONTOLOGY` as a normal `HardcodedOntology`
with short class and relation keys. It contains 40 YAGO entity classes plus
`literal_value`, and 106 YAGO-derived property names plus the required
`related_to` fallback. Examples are `person`, `creative_work`, `birth_place`
and `birth_date`. The definitions are static Python data; importing the module
does not read or parse a schema file.

This is an adaptation of the upper schema from the official
[YAGO 4.5.0.2 archive](https://yago-knowledge.org/data/yago4.5/), not an exact
RDF/SHACL copy. Literal properties target `literal_value` nodes because
`HardcodedOntology` only accepts entity targets. Domain and range alternatives
are merged per property; disjointness, cardinality and source mappings are not
represented by this project model. The published 108-predicate KB count is
different from the 106 property names in this schema file.

The indexing endpoints still select their existing ontology. This variant is
defined but not wired into an indexing run.

## DBpedia core profile

`ontology_dbpedia_core.py` defines `DBPEDIA_CORE_ONTOLOGY` (version `dbpedia-core-1.0.0`) as a
`HardcodedOntology` with 84 classes and 131 relations, including the `entity`
and `related_to` fallbacks. It is a documented selection from the DBpedia
ontology OWL file (versionInfo 4.2-SNAPSHOT, Git commit `e3dfe8bb`, CC BY-SA
3.0), not the full ontology with its 768 classes. Only `owl:ObjectProperty`
relations are included, because the overlay step cannot add literal target
nodes. Reified targets such as `PersonFunction` or `SportCompetitionResult` are
excluded.

Class parents follow DBpedia's own hierarchy: each class keeps its nearest
selected superclass. This means `person` sits under `animal`, not under
`agent`. Domain and range are mapped to the nearest selected class, or to
`entity` when DBpedia leaves them open. As a result, relations with an `agent`
range (`creator`, `founded_by`, `owner`, `producer`, `publisher`, `developer`,
`artist`) and `hometown` with an `agent` domain do not accept persons.
Relation keys are DBpedia local names in snake_case. Several keys also exist
as class keys (`award`, `genre`, `species`, `family`). The descriptions were
written for this profile, because DBpedia has no English comment for most
terms. Three labels were corrected (`writer`, `location_country`, `artist`).

The definition is static; importing it does not read the OWL file. It is not
wired into an indexing endpoint.
