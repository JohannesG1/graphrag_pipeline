from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field


class CypherGraphRequest(BaseModel):
    cypher: str = Field(min_length=1, max_length=100_000)
    parameters: dict[str, Any] = Field(default_factory=dict)
    title: str = Field(default="Cypher result", min_length=1, max_length=300)
    max_nodes: int = Field(default=100, ge=1, le=500)
    max_relationships: int = Field(default=200, ge=0, le=1_000)
    width: int = Field(default=1400, ge=500, le=4000)
    height: int = Field(default=900, ge=400, le=3000)


@dataclass(frozen=True)
class GraphNode:
    element_id: str
    caption: str
    labels: tuple[str, ...]
    tooltip: str


@dataclass(frozen=True)
class GraphRelationship:
    element_id: str
    source: str
    target: str
    relationship_type: str
    tooltip: str


@dataclass(frozen=True)
class QueryGraph:
    nodes: tuple[GraphNode, ...]
    relationships: tuple[GraphRelationship, ...]


@dataclass(frozen=True)
class GraphVisualizationResult:
    svg: str
    total_nodes: int
    total_relationships: int
    rendered_nodes: int
    rendered_relationships: int

    @property
    def omitted_nodes(self) -> int:
        return max(0, self.total_nodes - self.rendered_nodes)

    @property
    def omitted_relationships(self) -> int:
        return max(0, self.total_relationships - self.rendered_relationships)
