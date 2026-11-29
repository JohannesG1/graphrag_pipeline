"""One router for the experimental API surfaces.

`/hybridKG` and `/pureKG` predate the current pipeline: both build their own
graph through `GraphCreation`/`EntityProcessService` and query it through the
old `hippoRag/` module, which was never adapted to the LightRAG schema.
Nothing in the benchmark calls them any more - HippoRAG retrieval reuses the graph LightRAG indexes, so the
separate HippoRAG indexing endpoint the seeder used is obsolete too.

They stay reachable for manual experiments, but behind `/testing` so the
production surface (`/lightRag`, `/hippoRag`, ontology, visualization) is
what an API consumer sees first. Deliberately only a prefix: the handlers and
their modules are untouched, so this is trivially reversible.

Paths become:
    /testing/hybridKG/process_text
    /testing/hybridKG/hippo_rag/graph
    /testing/hybridKG/hippo_rag
    /testing/pureKG/graph
    /testing/pureKG/pure_k_retrieve
    /testing/pureKG/walk_on_graph_retrieve
    /testing/pureKG/hippo_rag
"""

from fastapi import APIRouter

from hybrid_kg.hybrid_router import hybridRouter

testingRouter = APIRouter(prefix="/testing", tags=["testing"])
testingRouter.include_router(hybridRouter)
