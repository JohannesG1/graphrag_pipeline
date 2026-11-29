from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse

from .models import AnswerRequest, AnswerResult, IndexJob, IndexRequest, OntologyBundle, OntologyRequest, Publication, PublicationRequest, RetrievalRequest, RetrievalResult, SourceRequest, SourceRevision
from .runtime import Runtime, get_runtime
from .storage import ConflictError, MissingError


ontologyRagRouter = APIRouter(prefix="/ontologyRag", tags=["ontology-rag"])


def invoke(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except MissingError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@ontologyRagRouter.post("/ontologies", response_model=OntologyBundle)
def register_ontology(request: OntologyRequest, runtime: Runtime = Depends(get_runtime)):
    return invoke(runtime.indexing.register_ontology, request)


@ontologyRagRouter.get("/ontologies/{bundle_id}", response_model=OntologyBundle)
def get_ontology(bundle_id: str, runtime: Runtime = Depends(get_runtime)):
    return invoke(runtime.store.get, "bundle", bundle_id)


@ontologyRagRouter.get("/ontologies/{bundle_id}/rdf", response_class=PlainTextResponse)
def export_ontology(bundle_id: str, runtime: Runtime = Depends(get_runtime)):
    return PlainTextResponse(invoke(runtime.store.get, "bundle", bundle_id)["rdf_turtle"], media_type="text/turtle")


@ontologyRagRouter.get("/ontologies/{bundle_id}/terms")
def get_terms(bundle_id: str, q: str = "", offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500), runtime: Runtime = Depends(get_runtime)):
    bundle = OntologyBundle.model_validate(invoke(runtime.store.get, "bundle", bundle_id))
    terms = [term for term in bundle.terms if not q or q.casefold() in " ".join([term.iri, *term.labels, *term.aliases]).casefold()]
    return {"terms": terms[offset:offset+limit], "total": len(terms), "next_offset": offset+limit if len(terms) > offset+limit else None}


@ontologyRagRouter.post("/sources")
def register_source(request: SourceRequest, runtime: Runtime = Depends(get_runtime)):
    source = invoke(runtime.indexing.register_source, request)
    return source.model_dump(exclude={"content"})


@ontologyRagRouter.get("/sources/{source_id}")
def get_source(source_id: str, runtime: Runtime = Depends(get_runtime)):
    source = SourceRevision.model_validate(invoke(runtime.store.get, "source", source_id))
    return source.model_dump(exclude={"content"})


@ontologyRagRouter.post("/index-jobs", status_code=202, response_model=IndexJob)
def create_job(request: IndexRequest, runtime: Runtime = Depends(get_runtime)):
    job = invoke(runtime.indexing.create_job, request)
    if runtime.worker:
        runtime.worker.wakeup.set()
    return job


@ontologyRagRouter.get("/index-jobs/{job_id}", response_model=IndexJob)
def job_status(job_id: str, runtime: Runtime = Depends(get_runtime)):
    return invoke(runtime.store.get, "job", job_id)


@ontologyRagRouter.post("/index-jobs/{job_id}/retry", response_model=IndexJob)
def retry_job(job_id: str, runtime: Runtime = Depends(get_runtime)):
    invoke(runtime.store.transition, job_id, "pending")
    if runtime.worker:
        runtime.worker.wakeup.set()
    return invoke(runtime.store.get, "job", job_id)


@ontologyRagRouter.post("/index-jobs/{job_id}/cancel", response_model=IndexJob)
def cancel_job(job_id: str, runtime: Runtime = Depends(get_runtime)):
    invoke(runtime.store.transition, job_id, "cancelled")
    return invoke(runtime.store.get, "job", job_id)


@ontologyRagRouter.post("/publications", response_model=Publication)
def publish(request: PublicationRequest, runtime: Runtime = Depends(get_runtime)):
    return invoke(runtime.indexing.publish, request)


@ontologyRagRouter.get("/corpora/{corpus_id}/publication", response_model=Publication)
def current_publication(corpus_id: str, runtime: Runtime = Depends(get_runtime)):
    snapshot = invoke(runtime.store.active_snapshot, corpus_id)
    return invoke(runtime.store.get, "publication", snapshot)


@ontologyRagRouter.get("/snapshots/{snapshot_id}/{kind}")
def snapshot_items(snapshot_id: str, kind: Literal["resource", "fact", "block"], corpus_id: str, after: str = "", limit: int = Query(100, ge=1, le=500), runtime: Runtime = Depends(get_runtime)):
    publication = invoke(runtime.store.get, "publication", snapshot_id)
    if publication["corpus_id"] != corpus_id:
        raise HTTPException(status_code=404, detail="Unknown snapshot in corpus")
    items = invoke(runtime.store.list_items, snapshot_id, kind, after=after, limit=limit+1)
    page = [{key: value for key, value in item.items() if key != "embedding"} for item in items[:limit]]
    return {"items": page, "next_after": page[-1]["id"] if len(items) > limit else None}


@ontologyRagRouter.post("/retrieve", response_model=RetrievalResult)
def retrieve(request: RetrievalRequest, runtime: Runtime = Depends(get_runtime)):
    return invoke(runtime.retrieval.retrieve, request)


@ontologyRagRouter.post("/answer", response_model=AnswerResult)
def answer(request: AnswerRequest, runtime: Runtime = Depends(get_runtime)):
    return invoke(runtime.retrieval.answer, request)


@ontologyRagRouter.get("/evidence/{snapshot_id}/{block_id}")
def evidence(snapshot_id: str, block_id: str, corpus_id: str, runtime: Runtime = Depends(get_runtime)):
    publication = invoke(runtime.store.get, "publication", snapshot_id)
    if publication["corpus_id"] != corpus_id:
        raise HTTPException(status_code=404, detail="Unknown evidence in corpus")
    blocks = runtime.store.list_items(snapshot_id, "block", ids=[block_id], limit=1)
    if not blocks:
        raise HTTPException(status_code=404, detail="Unknown evidence block")
    return {key: value for key, value in blocks[0].items() if key != "embedding"}
