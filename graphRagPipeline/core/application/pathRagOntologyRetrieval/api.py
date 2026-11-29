from dataclasses import replace
from functools import partial

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import ConfigDict, Field

from hippoRag2Ogr2Retrieval.models import OntologyQueryPlan
from pathRagRetrieval.api import PathRagRetrieveRequest, path_rag_readiness, prepare_path_rag
from pathRagRetrieval.preparation import path_graph_preparation
from utils.retrieval_budget import phase
from utils.retrieval_http import run_retrieval

from .models import PathOntologySettings, PathRagOntologyRetrieval
from .retrieval import get_path_rag_ontology_retriever


pathRagOntologyRouter = APIRouter(prefix="/pathRagOntology", tags=["path-rag-ontology"])
pathRagOntologyRouter.add_api_route("/prepare", prepare_path_rag, methods=["POST"])
pathRagOntologyRouter.add_api_route("/ready", path_rag_readiness, methods=["GET"])


class PathRagOntologyRetrieveRequest(PathRagRetrieveRequest):
    model_config = ConfigDict(extra="forbid")

    ontology: PathOntologySettings = Field(default_factory=PathOntologySettings)
    plan: OntologyQueryPlan | None = None


async def _retriever_factory():
    return get_path_rag_ontology_retriever


@pathRagOntologyRouter.post("/retrieve", response_model=PathRagOntologyRetrieval)
async def retrieve_path_rag_ontology(
    request: PathRagOntologyRetrieveRequest,
    http_request: Request,
    retriever_factory=Depends(_retriever_factory),
):
    return await run_retrieval(
        http_request, "pathrag_ontology", request.timeout_seconds,
        partial(_retrieve, retriever_factory, request),
    )


def _retrieve(factory, request):
    with phase("initialization"):
        retriever = factory()
    with phase("graph_readiness"):
        native = retriever.native
        graph = path_graph_preparation.graph(native.graph_reader, native.max_neighbours_per_node)
        if graph is None:
            path_graph_preparation.start(native.graph_reader, native.max_neighbours_per_node)
            raise HTTPException(503, detail={
                "message": "PathRAG graph is not ready; call /pathRagOntology/prepare first",
                "preparation": path_graph_preparation.status(native.graph_reader, native.max_neighbours_per_node),
            }, headers={"Retry-After": "2"})
        retriever = replace(retriever, native=replace(native, prepared_graph=graph))
    try:
        return retriever.retrieve(
            **request.model_dump(exclude={"timeout_seconds", "ontology", "plan"}),
            settings=request.ontology, plan=request.plan,
        )
    except ValueError as error:
        raise HTTPException(422, detail=str(error)) from error
