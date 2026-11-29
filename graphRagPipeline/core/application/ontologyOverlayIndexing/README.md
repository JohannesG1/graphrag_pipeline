# Ontology overlay indexing

This module builds the native schema-free two-step LightRAG graph first and
adds ontology metadata afterwards. The ontology stage receives immutable IDs
for the native entities and relations, so it can classify them and select a
direction but cannot change the base topology.

`POST /ontologyOverlay/index` accepts the same `name`, `text` and optional
`document_id` fields as `/lightRag/index`. Its default document ID deliberately
uses the native `lr-doc` namespace. On an empty database the endpoint builds
and annotates the graph in one pass. If the native document already exists, it
reloads its chunks, repeats the deterministic-temperature native extraction,
intersects every annotation with persisted entity and relation IDs, and writes
only the matches. A versioned marker on the document makes retries idempotent.

Annotation requests contain at most 24 target items, with stable IDs across
batches and additional endpoint context for relations. Entity types and
relations are combined before domain/range and evidence validation. Malformed
JSON gets one fresh regeneration without copying the broken response into the
prompt; if that also fails, the batch is split recursively. An invalid single
item still fails the document and leaves it eligible for retry. No partial JSON
is accepted and the overlay completion marker is written only after all chunks
succeed. Requests retain the 8,192-token output limit and ask for compact
annotations with short evidence quotes.

The overlay writes both existing ontology representations:

- `typedPrimaryType`, `typedTypes`, class labels and directed typed edges for
  the typed-query, path-prior, signature and answer-type retrievers;
- `IndexingOntologyAssertion`, `INSTANCE_OF` and ontology schema nodes for the
  OGR retrievers.

The structural typed readers and path-based priors can consume the overlay
unchanged. The OGR defaults now resolve the same ontology version as the
overlay; `ONTOLOGY_RETRIEVAL_VERSION=1.0.0` remains available for legacy
indexes. Pure native retrieval also remains unchanged.

Native entity and relation embeddings remain schema-free. `related_to` stays
only on the native `RELATED` edge, and a domain/range violation is retained as
a marked typed edge under its proposed predicate. The response exposes match,
fallback and skip counts so partial overlay coverage is measurable.

Vector-only typed query channels still search the native embeddings. They are
compatible, but no longer receive ontology terms that the old typed index put
into those vectors. A future overlay-specific vector channel should therefore
store and search separate annotation embeddings instead of modifying the
native vectors.

For a controlled benchmark, use an empty database and set the seeder's
existing `API_PATH` to `/ontologyOverlay/index`. Reusing a pre-existing native
index is a migration convenience, not an equivalent extraction experiment,
because its original graph-creator configuration may differ.

## One endpoint pair per ontology

The ontology and the metadata store are chosen only in `api.py`
(`OVERLAY_ENDPOINTS`). Every entry gets the same `schema` and `index` routes
through `ontology_overlay_indexer_dependency`, so the pairs differ only in the
schema and in whether a T-Box is written:

| Path | Ontology | Version | T-Box |
| --- | --- | --- | --- |
| `/ontologyOverlay/index` | Refined 2.1 (`HEAVY_REFINED_ONTOLOGY`) | `2.1.0` | yes |
| `/ontologyOverlay/small/index` | `SMALL_ONTOLOGY` (12 classes / 34 predicates) | `hotpotqa-small-1.0.0` | no |
| `/ontologyOverlay/yago45/index` | `YAGO45_ONTOLOGY` (41 / 107) | `4.5.0.2-graph-1` | no |
| `/ontologyOverlay/dbpedia/index` | `DBPEDIA_CORE_ONTOLOGY` (84 / 131) | `dbpedia-core-1.0.0` | no |

The three endpoints without a T-Box use `Neo4jOntologyIndexMetadataStoreNoTbox`
(see below). They write no `INSTANCE_OF` edges either, so readers that follow
`INSTANCE_OF` (the HippoRAG2-OGR2 target-type check, the `INSTANCE_OF` queries
in `ontologyRetrieval/storage.py` and `pathRagOntologyRetrieval/storage.py`)
find no types on these indexes. The version guard against a foreign schema in
the database exists only in the T-Box store; without a T-Box it is checked
per process only.

Everything below the API derives from that one argument:
`build_ontology_overlay_indexer` requires it and passes it to the annotator,
the document processor, `ensure_schema` of the metadata store and the overlay
completion marker. The typed store holds no ontology; callers pass the full
class lineage and only non-fallback predicates, and the store checks each key
against a safe identifier pattern before using it as a label or edge type.

The ontology version is the database identity of T-Box nodes, assertions and
the completion marker. Two schemas must therefore never share a version. The
metadata store rejects a second schema under a known version in the same
process, and the T-Box store also rejects it when the database already holds
class nodes of that version with a different `ontologyName`.

Running several endpoints against the same Neo4j database mixes their typed
layer: class labels (`Person`) and typed edge types (`BIRTH_PLACE`) carry no
version, and `typedPrimaryType` is overwritten by the last annotation. The
assertion layer stays separated by version. For a comparison, index each
ontology into its own database copy.

## No-T-Box variant

The no-T-Box store runs the identical pipeline (same graph
creator, same annotator, same typed-store and assertion writes) through
`Neo4jOntologyIndexMetadataStoreNoTbox`. The only difference from
`/ontologyOverlay/index` is that it never creates `IndexingOntologyClass` or
`IndexingOntologyPredicate` nodes, nor the `SUBCLASS_OF`/`DOMAIN`/`RANGE`
edges between them, and `IndexingOntologyAssertion` nodes get no `PREDICATE`
edge (the predicate stays as a property on the assertion). No retriever reads
those T-Box nodes or edges, so this endpoint is retrieval-equivalent to the
T-Box-carrying one while writing less graph structure per document.
`IndexingOntologyAssertion` nodes and the typed-query layer are unaffected.
`INSTANCE_OF` is not written (it would point to class nodes that do not
exist); entity types remain in `indexingOntologyTypes` and the typed labels.

## Edge-only variant

`POST /ontologyOverlay/indexEdgeOnly` goes one step further than the
no-T-Box variant: it also never creates `IndexingOntologyAssertion` nodes.
`Neo4jOntologyIndexMetadataStoreEdgeOnly` writes predicate, validation
status, evidence status and source chunk ids directly onto the native
`RELATED` edge that the assertion always corresponds to (the overlay only
ever creates an assertion for a relation id that already exists in the
native graph, so this is never a lossy substitution). Multiple predicates
for the same edge are kept as parallel encoded entries in
`indexingOntologyFacts` (`"<predicate>\x01<validation_status>\x01<evidence_status>"`),
merged with the same sticky-grounded logic the assertion node used to apply.

`ontologyRetrieval.storage.Neo4jOntologyRetrievalStoreFromEdges` is the
matching read side: same `OntologyRetrievalStore` protocol, same quality
ordering and per-entity/per-relation caps as the assertion-backed store, but
reading from `RELATED` properties and `Entity.indexingOntologyTypes`
instead of `IndexingOntologyAssertion`/`IndexingOntologyClass`. It is not
yet wired into `hippoRag2OgrRetrieval`, `hippoRag2Ogr2Retrieval`,
`lightRagOgrRetrieval` or `lightRagOgr2Retrieval` - those four still default
to the assertion-backed `Neo4jOntologyRetrievalStore`, so a document
indexed through `/indexEdgeOnly` is not yet retrievable through them without
also switching their store dependency.
