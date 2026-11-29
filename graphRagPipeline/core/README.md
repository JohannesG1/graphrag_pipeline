# GraphRAG Core

## OntologyRag für Handbücher

Das neue Modul unter `/ontologyRag` bietet ontologiegestützte Indexierung,
zuschaltbare exakte Keyword-Suche, Feldlisten und belegtes Retrieval mit
versionierten Snapshots. Einrichtung, Importbeispiele, API und Grenzen stehen
im [Modul-README](application/ontologyRag/README.md).

## LLM provider

The Core uses one process-wide LLM provider for both DSPy and LightRAG. The
TH Luebeck OpenAI-compatible endpoint is the default:

```powershell
$env:LLM_PROVIDER = "openai_compatible"
$env:LLM_API_BASE = "https://your-llm-server.example/v1"
$env:LLM_API_KEY = "ignored"
$env:LLM_MODEL = "gemma4-31b"
```

All connection settings are read from environment variables. API keys must not
be committed.

Embeddings use the independent TH Luebeck embedding endpoint:

```powershell
$env:EMBEDDING_API_URL = "https://your-llm-server.example/v1/embeddings"
$env:EMBEDDING_MODEL = "qwen3-embedding-4b"
$env:EMBEDDING_DIMENSIONS = "2560"
```

Additional providers can implement `LlmProvider` and be registered with
`register_llm_provider`; Core call sites do not need to change.

Embeddings have their own `EMBEDDING_*` configuration and are intentionally
independent of the chat provider.

## Retrieval cache warmup

Startup warms the shared HippoRAG/PathRAG caches in the background. Server
logs show a five-phase progress bar: Neo4j entity edges, entity/chunk sources,
PPR graph, both PPR transition matrices, and PathRAG adjacency. Each phase
reports elapsed time every ten seconds, including while waiting for Neo4j.
The bar counts completed phases; it does not estimate remaining runtime.

Chunk sources stream through a single property scan, with entity counts and
percentages in the progress log. Only entities with empty or missing
`lightRagAllSourceChunkIds` use batched `referenced_in` lookups. Completed source
mappings are saved atomically under `core/.cache/hipporag/source-chunks.json`.
Restarts reuse that file only when the database ID and its opaque transaction
bookmark still match; writes invalidate reuse, and changes during a load prevent
the result from being saved. Missing/corrupt files or unavailable bookmarks fall
back to Neo4j. Explicit reader invalidation removes the file as well.

The first load on a cold database still depends on disk I/O; the persistent
cache avoids repeating it on unchanged data. Matrix construction happens
during warmup instead of the first PPR request.
Requests arriving before their cache is ready can still wait for it.

`HIPPORAG_WARMUP_ENABLED` (default `true`) turns the whole five-phase warmup
off:

```powershell
$env:HIPPORAG_WARMUP_ENABLED = "false"
```

The caches themselves are untouched -- they are lazy singletons and build on
the first `/hippoRag`, `/hippoRag2`, `/pathRag` or signature-weight request
instead. Skipping the warmup is only for runs whose retriever list provably
uses none of those: the warmup holds the entity edges, the chunk-source
mapping, the PPR graph, both transition matrices and the PathRAG adjacency at
the same time, which is the process memory peak, and a LightRAG-only sweep
pays it without ever reading any of it. Leave it on otherwise -- building
those structures inside the first request is what produced the QASA request
timeouts.

## LightRAG retrieval

The `mode` parameter accepts `local` (entity lookup), `global` (relation
lookup), `hybrid` (both), or `mix` (hybrid plus direct chunk vector search).
The Core API defaults to `hybrid`; each request uses the specified mode.

`min_vector_score` sets the minimum entity and relation vector score for one
request, defaults to `0.6`, and accepts finite values from `0.0` to `1.0`.
The independent chunk vector search in `mix` remains unfiltered. An override
does not change the retriever default or other concurrent requests.
Typed LightRAG, prior and answer-type endpoints accept the same field.

```json
{"question": "Where was Marie Curie born?", "mode": "mix", "top_k_chunks": 5, "min_vector_score": 0.2, "enable_rerank": false}
```

Retrieved entities expose an optional `entity_type`. Existing
`typedPrimaryType` or `indexingOntologyPrimaryType` metadata takes precedence
over a directly stored `lightRagEntityType`; without a stored type the field is
`null`. Native entity writes preserve a known type when no new type is supplied.
Snapshot exports include this field; older snapshots must be exported again to
load types that were not included before.

## LightRAG reranking

LightRAG reranks the chunk candidates from the requested retrieval mode.
In `mix` mode, these include direct vector-search candidates. The default reranker
uses the TH Luebeck `chat-fast` model and preserves the original graph ranking
if the model is unavailable or returns an invalid response.

```powershell
$env:LIGHTRAG_RERANKER_ENABLED = "true"
$env:LIGHTRAG_RERANKER_MODEL = "chat-fast"
$env:LIGHTRAG_RERANKER_CANDIDATE_MULTIPLIER = "4"
$env:LIGHTRAG_RERANKER_MAX_CANDIDATES = "20"
$env:LIGHTRAG_RERANKER_MAX_CHARS_PER_CHUNK = "1600"
$env:LIGHTRAG_RERANKER_MAX_OUTPUT_TOKENS = "1024"
```

The `/lightRag/retrieve` request enables reranking by default. Set
`enable_rerank` to `false` for an individual request or
`LIGHTRAG_RERANKER_ENABLED=false` for the complete Core process.

## QASA retrieval

`POST /qasa/retrieve` runs query-aware spreading activation over the same
`Entity`/`RELATED`/`Chunk` graph that LightRAG and HippoRAG 2 use. It creates
no retrieval state in Neo4j and needs no separate corpus index. Question
entities are matched by canonical name with a fallback to the existing entity
vector index. The active frontier is expanded for three steps by default; the
positive raw cosine between the question and each target entity gates every
increment.

The reference defaults and the full-graph safety bounds can be configured:

```powershell
$env:QASA_MAX_STEPS = "3"
$env:QASA_DECAY = "0.7"
$env:QASA_THRESHOLD = "0.01"
$env:QASA_ENABLE_GATE = "true"
$env:QASA_TOP_K_ENTITIES = "30"
$env:QASA_TOP_K_PATHS = "30"
$env:QASA_MAX_NEIGHBOURS_PER_NODE = "80"
$env:QASA_MAX_ACTIVE_NODES = "2000"
$env:QASA_MAX_ACTIVE_EDGES = "20000"
```

The faithful retrieval comparison uses `enable_rerank=false`. Enabling it
applies the same optional chunk reranker and candidate multiplier as the other
graph retrievers. The response diagnostics report when an active-node, edge,
or path-candidate safety bound changed the result.

## Ontology-aligned LightRAG

The optional `lightrag_onthologie` backend adds controlled entity classes,
aliases, relation predicates, hierarchical query expansion, and ontology-aware
ranking without changing the normal LightRAG response models. Its endpoints
are available below `/lightRagOntology`; the active upper ontology can be
inspected through `GET /lightRagOntology/schema`.

## LightRAG OGR2 retrieval experiment

`POST /lightRagOgr2/retrieve` is an isolated successor to
`POST /lightRagOgr/retrieve`; the original endpoint and its round-robin
ontology channel remain unchanged. OGR2 first builds the complete native
LightRAG candidate pool, removes ontology candidates already present there,
and appends only novel candidates for the common query-dependent reranker.
Ontology candidates retain query/chunk similarity, assertion-gate weight, and
the LightRAG relation rank. If reranking is disabled, OGR2 returns the native
selection unchanged instead of letting uncalibrated ontology candidates
displace it.

The experiment reads the existing LightRAG chunks and ontology assertions, so
it requires no separate index. Its independent limits are configurable:

```powershell
$env:LIGHTRAG_OGR2_RERANKER_MAX_CANDIDATES = "32"
$env:LIGHTRAG_OGR2_MAX_ONTOLOGY_CANDIDATES = "12"
$env:LIGHTRAG_OGR2_MIN_ONTOLOGY_SCORE = "0.05"
```

The combined reranker limit must exceed the native pool
(`top_k_chunks * LIGHTRAG_RERANKER_CANDIDATE_MULTIPLIER`) for ontology
candidates to be appended. Response diagnostics report native, overlapping,
novel, appended, and finally selected ontology candidates separately.

## HippoRAG2 OGR2 directed evidence expansion

`POST /hippoRag2Ogr2/retrieve` is a separate successor to
`POST /hippoRag2Ogr/retrieve`; both the original OGR1 endpoint and normal
`/hippoRag2/retrieve` remain unchanged. OGR2 uses the endpoints of the
Recognition-Memory triples only as anchors. A structured planner selects
ontology predicates, anchor IDs, direction and expected target types, then
traverses at most two directed assertion hops through the existing ontology
metadata.

The native PPR candidate pool is built first and never shortened for the
ontology channel. Assertion source chunks must be novel relative to that pool,
pass the assertion gate and type constraints, and exceed a query-to-chunk
similarity threshold. They are appended only when a common reranker has free
capacity. Final selection admits at most one ontology chunk per assertion,
coverage step and document, with a default ontology-only quota of
`ceil(top_k_chunks / 3)`. Disabling reranking, an empty or invalid plan, store
failure, or combined-reranker failure falls back to the native HippoRAG2 path.

The endpoint reads the existing assertions, `INSTANCE_OF` links and chunk
embeddings, so it requires no reindexing. It adds one planner model call when
the channel and reranker are enabled. Independent limits are configurable:

```powershell
$env:HIPPORAG2_OGR2_RERANKER_MAX_CANDIDATES = "32"
$env:HIPPORAG2_OGR2_MAX_ONTOLOGY_CANDIDATES = "8"
$env:HIPPORAG2_OGR2_MIN_ONTOLOGY_SCORE = "0.03"
$env:HIPPORAG2_OGR2_MAX_FINAL_FRACTION = "0.333333"
```

The separate benchmark adapter is
`bench/graph_rag/hippoRag2Ogr2Benchmark/HippoRag2Ogr2Retriever.py`. Its config
slug records the gate, ontology-candidate limit, score threshold, final quota
and any HippoRAG2 seeding overrides. It is intentionally not activated in the
current sweep configuration; every real experiment must include the same
adapter with `enable_ontology_channel=False` as a paired control.

## Token cost of building the index

Every LLM call made inside an indexing request is appended, as it happens, to
a JSON Lines file under `output/token_usage/`. One file per Core process, named
after its start time and PID, so a restarted Core never mixes its lines into
the run before it. Nothing needs to be switched on and there is no environment
variable: the file is written whenever a document is indexed, and only then -
retrieval traffic on the same Core stays out of it.

The file count follows processes, not calls: `startup.ps1` runs one uvicorn
worker, and the seeder's 40 workers are threads inside one seeder process, so
a normal build produces exactly one file. Several Cores on several ports, or
`--workers`, produce one file each - a per-process file is what makes the
concurrent writing safe, since a lock only spans threads. The report reads
every `*.jsonl` in the directory and sums across them. A forked worker
notices the changed PID and opens its own file rather than appending to its
parent's.

At roughly 300 bytes per line, a build of a few hundred thousand calls writes
well under a gigabyte. Because the report sums whatever it finds, keep two
different builds apart: pass the files of one run explicitly, or move the
previous run's files aside before starting the next.

Each line carries the timestamp, the indexer (`scope`), the document and its
id, the extraction stage (`label`, e.g. `entity_extraction`,
`relation_extraction`, `gleaning_1`, `summary.entity`), the model and the
three token counts. A call whose endpoint reported no `usage` block still
produces a line, marked `usage_reported: false`, so a missing report stays
distinguishable from a missing call. The write is flushed per line - an
aborted run loses at most its last line - and a failing write is counted and
reported, never raised into the indexing path.

Aggregate a run with:

```powershell
& .\.venv\Scripts\python.exe .\tools\token_usage_report.py
```

The report prints totals, tokens per document and the split by indexer, stage
and model; `--scope indexingTypedTwoStep` restricts it to one indexer,
`--json report.json` writes the numbers out for further use.

Not covered, and to be named as such when the numbers are quoted: embeddings
(`utils/embedding.py` does not run through the chat client), the legacy DSPy
path in `hippoRag/indexing/`, and documents that were skipped because the
store already had them - those cost nothing and are absent from the file.

## PathRAG and QASA retrieval budgets

Both retrieval endpoints accept `timeout_seconds` (default 150, maximum 600).
The budget includes worker queueing, initialization, model calls, database
queries, cache waits and graph traversal. Database transactions and HTTP model
calls use the remaining time; an expired budget returns HTTP 504 with partial
`execution` diagnostics. Worker cancellation is cooperative: an already running
driver or HTTP call can finish its cleanup after the response deadline, but
subsequent retrieval work checks cancellation before continuing. Benchmark
adapters send a server budget below their client timeout; PathRAG does not retry
read timeouts or HTTP 504 responses.

PathRAG reads complete chunk sources only for selected entities, including the
`referenced_in` fallback. Its adjacency cache follows the reader's edge snapshot
and TTL; `invalidate()` also makes a changed graph with the same edge count
require preparation again. Reverse reachability uses the incoming edges of
the same capped adjacency as the forward walk. Descriptions are fetched only
for selected endpoint pairs, with weight and relation ID resolving parallel edges.

Call `POST /pathRag/prepare` before a question run and poll `GET /pathRag/ready`
until `status` is `ready`. One background job builds adjacency and traversal
with an independent 600-second budget, shared by all callers. It does not load
the global entity-to-chunk map or build PPR. A cold `/pathRag/retrieve` starts
preparation and returns HTTP 503 before model calls; a failed preparation needs
an explicit new POST to retry. HotpotQA, 2Wiki and the retrieval load tool perform
this preflight automatically and save its duration separately from question times.

`POST /pathRagOntology/retrieve` adds ontology-guided PathRAG on the same native
graph and the existing 2.1.0 assertion overlay. It supports `off`, `rerank`,
`guided` and `permuted` comparison modes, with separate switches for new answer
targets, assertion evidence selection and grounded path rendering. Its
`/prepare` and `/ready` routes share PathRAG preparation. Defaults enable only
early search guidance; request settings, the plan and coverage diagnostics are
returned under `ontology`. See
[the endpoint documentation](application/pathRagOntologyRetrieval/README.md)
for requests, ablations and limitations.

QASA caches each source expansion within one question, including empty results.
It still re-emits activation each step and sums incoming contributions before
thresholding. Expansion first reads topology without properties, then scores
distinct target embeddings in Neo4j. A question-local cache also retains targets
that did not enter a source's Top-K and targets with missing or incompatible
embeddings. Transactions contain up to 16 sources or 512 target scores; these
batch sizes do not cut the candidate set. Ranking properties are fetched only
above the per-source cosine cutoff, including every tie at that cutoff, before
the original weight/target-ID/relation-ID ordering. Descriptions are fetched for
selected edges. Disabling the gate still admits targets without embeddings.
Chunk scoring runs once per distinct chunk within each entity or
relation query and retains per-item selection and support. The final candidate
ranking precedes text retrieval; missing chunks are replenished in rank order.
Both backends use `get_chunk_texts`, while `get_chunks` retains embeddings for
retrievers that use them. These caches assume a stable graph during a question.

Responses include `execution.request_id`, phase durations and work counters;
QASA also includes per-step source reuse and expansion time. These diagnostics
reach the benchmark result JSON. Server logs record phase starts and ends and
QASA steps with the request ID, including work preceding a failed request.
Expansion phases distinguish topology, gates, ranking properties and descriptions;
work counters distinguish scanned edges and loaded/reused target scores.
Nested phase durations overlap and must not be added to infer total latency.

For a concurrency comparison, start the updated Core and use a fixed JSON list
or JSONL question set with `question` and optional HotpotQA `supporting_facts`.
Run from the repository root:

```powershell
& .\.venv\Scripts\python.exe .\bench\graph_rag\benchmark_retrieval_load.py .\questions.json --workers 1 2 4 8 --limit 100
```

The tool records every request, including error responses, p50/p95 latency and
successful requests per minute under `output/retrieval_load/`. It makes no
retries and does not generate answers. It records PathRAG preparation separately.
Compare the same questions on an unchanged index with indexing and global graph
statistics paused. Record the actual Neo4j/Core CPU and memory allocations with the run;
local Docker measurements do not determine suitable heap/page-cache values for
the Kubernetes deployment. Worker count and memory sizing remain measurements,
not assumed speedups from these code changes.

## Possible future work

### Synonym detection between entities

HippoRAG adds synonymy edges between phrase nodes whose embeddings exceed a
cosine threshold (0.8 upstream), so that its Personalized PageRank walk can
cross name variants such as "Marie Curie" and "Madame Curie". The same
mechanism was considered for LightRAG retrieval and deliberately not built:

- The benefit scales with how far the retriever walks. `LightRagRetriever`
  takes exactly one hop (vector hit -> `get_relations_for_entities` ->
  `get_graph_chunk_candidates`), so a synonym edge would place the richer
  node's content at distance 2 and out of reach.
- Seeding does not need it. `search_entities` is already an embedding search,
  so two entities similar enough to warrant a synonym edge are also similar
  enough to be returned as separate hits. Raising `top_k` is the cheaper fix.
- The variant that would help LightRAG is merging near-duplicate entities
  rather than linking them, because merging consolidates
  `description_fragments`, `source_chunk_ids` and the relation degree. That is
  irreversible and risky at a 0.8 threshold - disambiguation pages such as
  "Michael Jordan" collapse into one node. A higher threshold plus lexical
  evidence (shared head word, substring relation) would be required.

Before revisiting this, measure how many near-duplicate entity pairs actually
exist in the graph. Do so only after a full re-index: passing the document
title into extraction removes part of the name variance at the source, so
counts from an earlier index are not representative. If the share is small,
the effect disappears below the observed run-to-run variance of the
benchmarks.
