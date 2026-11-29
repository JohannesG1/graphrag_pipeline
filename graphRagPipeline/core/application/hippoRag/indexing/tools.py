import math
from typing import Sequence

from objects import Entity


def selectNearestEntitiesByEmbedding(
    entity: Entity,
    entities: Sequence[Entity],
    min_similarity: float = 0.85,
    same_type_only: bool = True,
    candidate_limit: int | None = None,
) -> list[Entity]:
    query_embedding = entity.embedding or []
    query_norm = _norm(query_embedding)
    if query_norm == 0.0:
        return []

    matches: list[tuple[float, Entity]] = []
    for candidate in entities:
        if (
            candidate.entityName == entity.entityName
            and candidate.type == entity.type
        ):
            continue
        if same_type_only and candidate.type != entity.type:
            continue
        candidate_embedding = candidate.embedding or []
        if len(candidate_embedding) != len(query_embedding):
            continue
        candidate_norm = _norm(candidate_embedding)
        if candidate_norm == 0.0:
            continue
        similarity = sum(
            left * right
            for left, right in zip(query_embedding, candidate_embedding)
        ) / (query_norm * candidate_norm)
        if similarity >= min_similarity:
            matches.append((similarity, candidate))

    matches.sort(
        key=lambda match: (-match[0], match[1].entityName, match[1].type)
    )
    if candidate_limit is not None:
        matches = matches[:candidate_limit]
    return [
        candidate.model_copy(update={"retrievalScore": float(score)})
        for score, candidate in matches
    ]


def _norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))
