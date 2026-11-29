"""Graph-Reader, der die Ontologiefilter in die Topologie-Query einsetzt.

Hüllt den nativen `Neo4jQasaGraphReader`. Liegt kein Filter im Kontext, ruft er
unverändert die native Expansion — die Kontrollzelle fährt damit exakt den
alten Pfad, ohne Zusatzarbeit.

`get_active_edges` bleibt bewusst auf der nativen `RELATED`-Schicht. Der
Kantenfilter ändert, welche Knoten aktiviert werden; Relations- und Pfadblock
entstehen weiterhin aus denselben nativen Kanten wie in der Kontrollzelle. So
unterscheidet sich zwischen den Zellen die Traversierung, nicht die
Kontextform.
"""

from __future__ import annotations

from dataclasses import dataclass

from utils.retrieval_budget import count_work

from qasaRetrieval.expansion import expand_frontier
from qasaRetrieval.storage import (
    QasaExpansionEdge,
    QasaGraphEdge,
    Neo4jQasaGraphReader,
    normalized_cosine_to_raw_gate,
)
# Bewusst das Original, nicht nachgebaut: es bevorzugt Stichworte vor der
# Beschreibung. Eine eigene Fassung wuerde den Kontexttext zwischen den Zellen
# veraendern und den Vergleich verfaelschen.
from qasaRetrieval.storage import _relation_text

from .filters import aktiver_filter, baue_topologie_query


@dataclass
class FilteringQasaGraphReader:
    """Delegiert an den nativen Reader und tauscht nur die Topologie-Query."""

    base: Neo4jQasaGraphReader

    @property
    def query_timeout_seconds(self) -> float | None:
        return self.base.query_timeout_seconds

    def expand(
        self,
        frontier: list[tuple[str, float]],
        query_embedding: list[float],
        enable_gate: bool,
        max_neighbours_per_node: int,
        *,
        similarity_cache: dict[str, float | None] | None = None,
        include_descriptions: bool = True,
        neighbour_cap: int | None = None,
    ) -> list[QasaExpansionEdge]:
        filter_ = aktiver_filter()
        if filter_ is None or not filter_.aktiv:
            return self.base.expand(
                frontier,
                query_embedding,
                enable_gate,
                max_neighbours_per_node,
                similarity_cache=similarity_cache,
                include_descriptions=include_descriptions,
                neighbour_cap=neighbour_cap,
            )
        if not frontier:
            return []

        query, parameter = baue_topologie_query(filter_)
        count_work("ontology_filtered_expansions", 1)
        # neighbour_cap greift nur bei der Standard-Topologiequery, siehe
        # expand_frontier - hier ignoriert, weil die Ontologiequery eigene ist.
        rows = expand_frontier(
            self.base.connection,
            frontier,
            query_embedding,
            enable_gate,
            max_neighbours_per_node,
            self.base.query_timeout_seconds,
            similarity_cache if similarity_cache is not None else {},
            include_descriptions=include_descriptions,
            topology_query=query,
            topology_params=parameter,
        )
        return [
            QasaExpansionEdge(
                source_id=row["source_id"],
                target_id=row["target_id"],
                relation_id=row["relation_id"],
                gate=(
                    normalized_cosine_to_raw_gate(row.get("normalized_similarity"))
                    if enable_gate
                    else 1.0
                ),
                relation_description=_relation_text(row),
            )
            for row in rows
        ]

    def get_active_edges(self, *args, **kwargs) -> tuple[list[QasaGraphEdge], bool]:
        return self.base.get_active_edges(*args, **kwargs)
