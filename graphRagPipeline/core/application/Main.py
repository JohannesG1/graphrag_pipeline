import os
import threading
import time
from contextlib import asynccontextmanager

import dspy
import uvicorn
from anyio import to_thread
from fastapi import FastAPI, HTTPException, status

from db.DbConnection import getDbConnection
from Indexing_onthologie.api import indexingOntologyRouter
from indexingTyped.api import indexingTypedRouter
from indexingStrictTyped.api import indexingStrictTypedRouter
from hippoRag2Ogr2Retrieval.api import hippoRag2Ogr2Router
from hippoRag2Ogr3Retrieval.api import hippoRag2Ogr3Router
from hippoRag2OgrRetrieval.api import hippoRag2OgrRouter
from lightRagOgr2Retrieval.api import lightRagOgr2Router
from lightRagOgrRetrieval.api import lightRagOgrRouter
from Indexing_onthologie.storage import clear_ontology_index_metadata_store
from graph_visualization.api import graphVisualizationRouter
from hippoRag2Retrieval.api import hippoRag2Router
from hippoRag2Retrieval.graph_cache import clear_ppr_graph, get_ppr_graph
from hippoRagRetrieval.api import hippoRagRouter
from hippoRagRetrieval.storage import (
    clear_hippo_rag_graph_reader,
    get_hippo_rag_graph_reader,
)
from lightRag.api import lightRagRouter
from lightRag2Retrieval.api import lightRag2Router
from lightRag.storage import clear_light_rag_storage, get_light_rag_storage
from mach.BhbDocumentProcessor import get_bhb_chunker
from mach.api import meinERPRouter
from llm import get_llm_provider
from ontologyOverlayIndexing.api import ontologyOverlayRouter
from ontologyOverlayIndexing.storage import clear_ontology_overlay_state_store
from ontologyRag.api import ontologyRagRouter
from ontologyRag.runtime import clear_runtime as clear_ontology_rag_runtime
from pathRagRetrieval.api import pathRagRouter
from pathRagOntologyRetrieval.api import pathRagOntologyRouter
from pathRagRetrieval.graph_cache import clear_path_graph, get_path_graph
from pathRagRetrieval.preparation import path_graph_preparation
from qasaRetrieval.api import qasaRouter
from qasaOntologyGuided.api import qasaOntologyRouter
from qasaOntologyFast.api import qasaOntologyFastRouter
from qasaRetrieval.chunk_storage import get_qasa_storage
from qasaRetrieval.storage import (
    clear_qasa_graph_reader,
    get_qasa_graph_reader,
)
from testing.api import testingRouter
from utils.startup_progress import StartupProgress



REQUEST_THREAD_LIMIT = 70


def configure_request_thread_limit() -> None:
    """Set the thread pool size that serves synchronous endpoints."""
    limiter = to_thread.current_default_thread_limiter()
    limiter.total_tokens = REQUEST_THREAD_LIMIT
    print(f"Threadpool fuer synchrone Endpunkte: {limiter.total_tokens}", flush=True)


def configure_dspy() -> None:
    """Configure the LLM used by the legacy API modules that still use DSPy."""
    dspy.configure(lm=get_llm_provider().create_dspy_lm())


def _hippo_rag_warmup_enabled() -> bool:
    enabled = os.getenv("HIPPORAG_WARMUP_ENABLED", "true").strip().casefold()
    return enabled not in {"0", "false", "no", "off"}


def _warm_up_hippo_rag_graph_cache() -> None:
    """Pull shared retrieval graphs before the first request reaches a cold cache."""
    started_at = time.monotonic()
    progress = StartupProgress("HippoRAG-Warmup", total=5)
    try:
        with progress.phase("Entity-Kanten aus Neo4j laden"):
            graph_reader = get_hippo_rag_graph_reader()
            edge_count = len(graph_reader.get_entity_relation_edges())
        with progress.phase("Entity-Chunk-Zuordnung laden"):
            entity_count = len(graph_reader.get_entity_chunk_sources(progress=progress.items))
        with progress.phase("PPR-Graph aufbauen"):
            ppr_graph = get_ppr_graph(graph_reader, passage_edge_weight=1.0)
        ppr_nodes = ppr_graph.graph.number_of_nodes()
        ppr_edges = ppr_graph.graph.number_of_edges()
        with progress.phase("PPR-Matrizen aufbauen"):
            if ppr_nodes:
                ppr_graph.matrix("mention_count")
                ppr_graph.matrix("constant")
        with progress.phase("PathRAG-Adjazenz aufbauen"):
            path_nodes = len(get_path_graph(graph_reader).adjacency)
    except Exception as error:
        print(f"HippoRAG-Graph-Cache konnte nicht vorgewärmt werden: {error}", flush=True)
        return
    print(
        f"HippoRAG-Graph-Cache vorgewärmt: {edge_count} Kanten, "
        f"{entity_count} Entities mit Quell-Chunks, PPR-Graph "
        f"{ppr_nodes} Knoten / {ppr_edges} Kanten, PathRAG-Adjazenz "
        f"{path_nodes} Knoten in "
        f"{time.monotonic() - started_at:.1f}s",
        flush=True,
    )


def _warm_up_bhb_chunker() -> None:
    """Laedt das BhbChunker-Tokenizer-Modell einmalig beim Hochfahren statt beim ersten Request."""
    started_at = time.monotonic()
    try:
        get_bhb_chunker()
    except Exception as error:
        print(f"BHB-Chunker-Modell konnte nicht vorgewärmt werden: {error}", flush=True)
        return
    print(
        f"BHB-Chunker-Modell vorgewärmt in {time.monotonic() - started_at:.1f}s",
        flush=True,
    )


def _warm_up_qasa_storage() -> None:
    started_at = time.monotonic()
    try:
        get_qasa_storage()
        get_qasa_graph_reader()
    except Exception as error:
        print(f"QASA-Storage konnte nicht vorgewärmt werden: {error}")
        return
    print(
        f"QASA-Storage vorgewärmt (Index qasa_related_id online) in "
        f"{time.monotonic() - started_at:.1f}s"
    )


@asynccontextmanager
async def api_lifespan(app: FastAPI):
    configure_request_thread_limit()
    configure_dspy()
    db_connection = getDbConnection()
    db_connection.initialize_schema()
    storage = get_light_rag_storage()

    if _hippo_rag_warmup_enabled():
        # Derselbe Schalter wie beim Graph-Cache: ein Indexierungslauf soll keine Retrievalcaches laden.
        storage.warm_up_chunk_vectors()
        threading.Thread(
            target=_warm_up_hippo_rag_graph_cache,
            name="hipporag-warmup",
            daemon=True,
        ).start()
    else:
        print(
            "HippoRAG-Warmup übersprungen (HIPPORAG_WARMUP_ENABLED); die "
            "Graph-Caches bauen sich beim ersten Request auf",
            flush=True,
        )

    threading.Thread(
        target=_warm_up_qasa_storage,
        name="qasa-warmup",
        daemon=True,
    ).start()
    threading.Thread(
        target=_warm_up_bhb_chunker,
        name="bhb-chunker-warmup",
        daemon=True,
    ).start()
    try:
        yield
    finally:
        path_graph_preparation.clear()
        clear_ontology_rag_runtime()
        clear_ontology_index_metadata_store()
        clear_ontology_overlay_state_store()
        clear_light_rag_storage()
        clear_hippo_rag_graph_reader()
        clear_ppr_graph()
        clear_path_graph()
        clear_qasa_graph_reader()
        db_connection.close()
        getDbConnection.cache_clear()


def create_app() -> FastAPI:
    app = FastAPI(
        title="GraphRAG Pipeline API",
        lifespan=api_lifespan,
    )
    app.include_router(graphVisualizationRouter)
    app.include_router(lightRagRouter)
    app.include_router(lightRag2Router)
    app.include_router(ontologyOverlayRouter)
    app.include_router(ontologyRagRouter)
    app.include_router(indexingOntologyRouter)
    app.include_router(indexingTypedRouter)
    app.include_router(indexingStrictTypedRouter)
    app.include_router(hippoRagRouter)
    app.include_router(hippoRag2Router)
    app.include_router(lightRagOgrRouter)
    app.include_router(lightRagOgr2Router)
    app.include_router(hippoRag2OgrRouter)
    app.include_router(hippoRag2Ogr2Router)
    app.include_router(hippoRag2Ogr3Router)
    app.include_router(pathRagRouter)
    app.include_router(pathRagOntologyRouter)
    app.include_router(qasaRouter)
    app.include_router(qasaOntologyRouter)
    app.include_router(qasaOntologyFastRouter)
    # Legacy/experimental surfaces (/hybridKG, /pureKG) - see testing/api.py
    app.include_router(testingRouter)

    app.include_router(meinERPRouter)

    @app.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/live", tags=["system"], include_in_schema=False)
    def liveness() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready", tags=["system"], include_in_schema=False)
    def readiness() -> dict[str, str]:
        try:
            getDbConnection().execute_query("RETURN 1 AS ready")
        except Exception as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Neo4j is not ready",
            ) from error
        return {"status": "ready"}

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
