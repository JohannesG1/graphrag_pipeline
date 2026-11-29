from __future__ import annotations

from pydantic import BaseModel, Field

from lightRag.models import LightRagChunk


class PathRagNode(BaseModel):
    """A graph entity the query keywords were linked to."""

    entity_id: str
    name: str
    similarity: float
    link_source: str


class PathRagPath(BaseModel):
    """A relational path between two linked nodes, plus its reliability.

    `edge_descriptions` holds one entry per hop, so it is always one shorter
    than `names`."""

    entity_ids: list[str]
    names: list[str]
    edge_descriptions: list[str] = Field(default_factory=list)
    reliability: float

    @property
    def hops(self) -> int:
        return max(0, len(self.entity_ids) - 1)


class PathRagRankedChunk(BaseModel):
    chunk: LightRagChunk
    score: float
    supporting_entity_ids: list[str] = Field(default_factory=list)


class PathRagRetrieval(BaseModel):
    execution: dict = Field(default_factory=dict)
    question: str
    nodes: list[PathRagNode] = Field(default_factory=list)
    paths: list[PathRagPath] = Field(default_factory=list)
    chunks: list[PathRagRankedChunk] = Field(default_factory=list)
    context: str = ""
    # Set when retrieval stopped early instead of raising - callers get an
    # empty-but-valid result plus the reason.
    message: str | None = None
