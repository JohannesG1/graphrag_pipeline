from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from neo4j.exceptions import Neo4jError, ServiceUnavailable, SessionExpired

from .models import CypherGraphRequest, GraphVisualizationResult
from .service import (
    EmptyGraphResultError,
    GraphResultTooLargeError,
    GraphVisualizationService,
    WriteCypherNotAllowedError,
    get_graph_visualization_service,
)


graphVisualizationRouter = APIRouter(
    prefix="/graphVisualization",
    tags=["graph-visualization"],
)


@graphVisualizationRouter.post(
    "",
    response_class=Response,
    responses={
        200: {"content": {"image/svg+xml": {}}},
        413: {"description": "Cypher result graph exceeds the safety limit"},
        422: {"description": "Invalid Cypher or result contains no graph values"},
        503: {"description": "Neo4j is unavailable"},
    },
)
def render_cypher_result_as_svg(
    request: CypherGraphRequest,
    service: GraphVisualizationService = Depends(
        get_graph_visualization_service
    ),
) -> Response:
    try:
        result = service.visualize(request)
    except EmptyGraphResultError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except GraphResultTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except WriteCypherNotAllowedError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (ServiceUnavailable, SessionExpired) as error:
        raise HTTPException(
            status_code=503,
            detail="Neo4j is unavailable",
        ) from error
    except Neo4jError as error:
        raise HTTPException(
            status_code=422,
            detail=f"Cypher execution failed: {error}",
        ) from error
    return _svg_response(result, request.title)


def _svg_response(
    result: GraphVisualizationResult,
    title: str,
) -> Response:
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("._")
    safe_name = safe_name or "cypher-graph"
    return Response(
        content=result.svg,
        media_type="image/svg+xml",
        headers={
            "Content-Disposition": f'inline; filename="{safe_name}.svg"',
            "X-Graph-Nodes": str(result.rendered_nodes),
            "X-Graph-Relationships": str(result.rendered_relationships),
            "X-Graph-Omitted-Nodes": str(result.omitted_nodes),
            "X-Graph-Omitted-Relationships": str(
                result.omitted_relationships
            ),
            "Cache-Control": "no-store",
        },
    )
