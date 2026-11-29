from __future__ import annotations

import numpy as np

from qasaRetrieval.storage import (
    QasaExpansionEdge,
    QasaGraphEdge,
    normalized_cosine_to_raw_gate,
)

from .similarity import apply_score_convention, cosine_against_matrix
from .snapshot import GraphSnapshot


class SnapshotGraphReader:
    """`HippoRagGraphReader` ueber einem Snapshot.

    Spiegelt die beiden Cypher-Abfragen in
    `hippoRagRetrieval/storage.py::Neo4jHippoRagGraphReader`: Kanten zwischen
    Entitaeten ohne Selbstschleifen mit `r.weight` als Gewicht, und je
    Entitaet die Quellchunks aus `lightRagAllSourceChunkIds` - mit den
    `referenced_in`-Kanten als Rueckfall, die im Snapshot dieselbe Liste sind.

    Kein TTL-Cache: der Snapshot aendert sich zur Laufzeit nicht, und
    `graph_cache.get_ppr_graph` schluesselt ohnehin auf die Groesse der beiden
    Rueckgaben.
    """

    def __init__(self, snapshot: GraphSnapshot) -> None:
        self._edges = [
            (relation.source_entity_id, relation.target_entity_id, float(relation.weight))
            for relation in snapshot.relations
            if relation.source_entity_id != relation.target_entity_id
        ]
        self._chunk_sources = {
            entity.id: list(entity.source_chunk_ids)
            for entity in snapshot.entities
            if entity.source_chunk_ids
        }

    def get_entity_relation_edges(self) -> list[tuple[str, str, float]]:
        return list(self._edges)

    def get_entity_chunk_sources(self) -> dict[str, list[str]]:
        return {key: list(value) for key, value in self._chunk_sources.items()}

    def invalidate(self) -> None:
        return None


class SnapshotQasaGraphReader:
    """`QasaGraphReader` ueber einem Snapshot.

    Spiegelt `qasaRetrieval/storage.py::Neo4jQasaGraphReader`. Drei
    Eigenheiten der Cypher-Abfragen sind dabei verhaltensrelevant und hier
    absichtlich nachgebaut statt "vernuenftig" korrigiert - sonst misst der
    Prüfstand etwas anderes als die Produktion:

    1. Nur `-[r:RELATED]-` wird expandiert. Der Snapshot-Export traegt jede
       Entity-Entity-Kante, also filtert der Reader auf `native_type`.
    2. Bei aktivem Gate faellt ein Nachbar ohne (oder mit falsch
       dimensioniertem) Vektor schon im `WHERE` heraus, wie in der Referenz
       ueber `dst.description_embedding IS NOT NULL`. Ohne Gate greift der
       Filter nicht - `_PROPAGATION_UNIFORM` kennt ihn dort ebenfalls nicht.
    3. Die Aehnlichkeit kommt in Neo4j-Skala `(1 + cos) / 2`; das Gate rechnet
       sie ueber `normalized_cosine_to_raw_gate` auf `max(0, cos)` zurueck.
    """

    def __init__(self, snapshot: GraphSnapshot) -> None:
        self._snapshot = snapshot
        self._entity_index = {
            entity.id: index for index, entity in enumerate(snapshot.entities)
        }
        self._related = [
            relation
            for relation in snapshot.relations
            if relation.native_type == "RELATED"
        ]
        self._by_entity: dict[str, list] = {}
        for relation in self._related:
            self._by_entity.setdefault(relation.source_entity_id, []).append(relation)
            if relation.target_entity_id != relation.source_entity_id:
                self._by_entity.setdefault(
                    relation.target_entity_id, []
                ).append(relation)

    def expand(
        self,
        frontier: list[tuple[str, float]],
        query_embedding: list[float],
        enable_gate: bool,
        max_neighbours_per_node: int,
    ) -> list[QasaExpansionEdge]:
        if not frontier or max_neighbours_per_node < 1:
            return []
        similarity = (
            self._entity_similarity(query_embedding) if enable_gate else None
        )
        edges: list[QasaExpansionEdge] = []
        for entity_id, _activation in frontier:
            if entity_id not in self._entity_index:
                continue
            candidates = [
                (self._other_end(relation, entity_id), relation)
                for relation in self._by_entity.get(entity_id, ())
            ]
            scored = [
                (
                    target_id,
                    relation,
                    None if similarity is None else similarity.get(target_id),
                )
                for target_id, relation in candidates
            ]
            if enable_gate:
                scored = [item for item in scored if item[2] is not None]
            scored.sort(key=_expansion_order)
            for target_id, relation, score in scored[:max_neighbours_per_node]:
                edges.append(
                    QasaExpansionEdge(
                        source_id=entity_id,
                        target_id=target_id,
                        relation_id=relation.id,
                        gate=(
                            normalized_cosine_to_raw_gate(score)
                            if enable_gate
                            else 1.0
                        ),
                        relation_description=_relation_text(relation),
                    )
                )
        return edges

    def get_active_edges(
        self, activations: dict[str, float], max_edges: int
    ) -> tuple[list[QasaGraphEdge], bool]:
        if not activations or max_edges < 1:
            return [], False
        rows = []
        for relation in self._related:
            source_id, target_id = sorted(
                (relation.source_entity_id, relation.target_entity_id)
            )
            # `source_id < target_id` verwirft Selbstschleifen und haelt jede
            # Kante genau einmal, unabhaengig von der gespeicherten Richtung.
            if source_id >= target_id:
                continue
            if source_id not in activations or target_id not in activations:
                continue
            mean_activation = (
                activations[source_id] + activations[target_id]
            ) / 2.0
            rows.append((mean_activation, relation, source_id, target_id))
        rows.sort(
            key=lambda item: (
                -item[0],
                -float(item[1].weight),
                item[2],
                item[3],
                item[1].id,
            )
        )
        truncated = len(rows) > max_edges
        return (
            [
                QasaGraphEdge(
                    source_id=source_id,
                    target_id=target_id,
                    relation_id=relation.id,
                    relation_description=_relation_text(relation),
                )
                for _mean, relation, source_id, target_id in rows[:max_edges]
            ],
            truncated,
        )

    def _entity_similarity(self, query_embedding: list[float]) -> dict[str, float]:
        """`null` fuer jede Entitaet ohne oder mit falsch langem Vektor."""
        block = self._snapshot.vectors["entity"]
        if not query_embedding or len(query_embedding) != block.dimensions:
            return {}
        cosine = cosine_against_matrix(
            np.asarray(query_embedding, dtype=np.float32), block.matrix, block.norms
        )
        scores = apply_score_convention(cosine, "neo4j")
        return {
            entity.id: float(scores[index])
            for index, entity in enumerate(self._snapshot.entities)
            if block.usable[index]
        }

    @staticmethod
    def _other_end(relation, entity_id: str) -> str:
        if relation.source_entity_id == entity_id:
            return relation.target_entity_id
        return relation.source_entity_id


def _expansion_order(item) -> tuple:
    """`ORDER BY normalized_similarity DESC, r.weight DESC, target_id`.

    Ohne Gate ist die Aehnlichkeit konstant 1.0; dann entscheidet allein das
    Kantengewicht, wie im `CASE` der Abfrage.
    """
    target_id, relation, score = item
    return (
        -(1.0 if score is None else float(score)),
        -float(relation.weight),
        target_id,
        relation.id,
    )


def _relation_text(relation) -> str:
    keywords = ", ".join(str(item) for item in relation.keywords if item)
    return keywords or str(relation.description or "")
