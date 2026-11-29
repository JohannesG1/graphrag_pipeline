from __future__ import annotations

import heapq
from collections import defaultdict

from utils.retrieval_budget import check_budget, count_work, phase


FRONTIER_BATCH_SIZE = 16
TARGET_BATCH_SIZE = 512

_TOPOLOGY_QUERY = """UNWIND $frontier AS item
    MATCH (src:Entity)
    WHERE src.lightRagId=item.id OR elementId(src)=item.id
    MATCH (src)-[r:RELATED]-(dst:Entity)
    RETURN item.position AS source_position, item.id AS source_id,
           elementId(dst) AS target_element_id,
           elementId(r) AS relation_element_id"""

_SIMILARITY_QUERY = """UNWIND $target_ids AS target_id
    MATCH (dst:Entity) WHERE elementId(dst)=target_id
    WITH dst, dst.embedding AS embedding
    WHERE embedding IS NOT NULL AND size(embedding)=size($query_embedding)
    RETURN elementId(dst) AS target_element_id,
           vector.similarity.cosine(embedding,$query_embedding) AS normalized_similarity"""

# Randomisierter Fan-out-Deckel je Quellknoten gegen die Frontier-Explosion; nur bei der Standard-Topologiequery aktiv, siehe Docstring.
_TOPOLOGY_QUERY_CAPPED = """UNWIND $frontier AS item
    MATCH (src:Entity)
    WHERE src.lightRagId=item.id OR elementId(src)=item.id
    CALL (src) {
        MATCH (src)-[r:RELATED]-(dst:Entity)
        RETURN r, dst
        ORDER BY rand()
        LIMIT $neighbour_cap
    }
    RETURN item.position AS source_position, item.id AS source_id,
           elementId(dst) AS target_element_id,
           elementId(r) AS relation_element_id"""

# Ohne Typangabe, damit auch typisierte Kanten gefunden werden; die Suche
# geht ohnehin ueber elementId und nicht ueber den Kantentyp.
_DESCRIPTIONS_QUERY = """UNWIND $relation_ids AS relation_id
    MATCH ()-[r]-() WHERE elementId(r)=relation_id
    RETURN DISTINCT elementId(r) AS relation_element_id,
           coalesce(r.description,'') AS description,
           coalesce(r.keywords,[]) AS keywords"""

_RANKING_QUERY = """UNWIND $relation_ids AS relation_id
    MATCH (src)-[r]->(dst) WHERE elementId(r)=relation_id
    RETURN elementId(r) AS relation_element_id,
           coalesce(r.lightRagId,elementId(r)) AS relation_id,
           toFloat(coalesce(r.weight,1.0)) AS weight,
           elementId(src) AS source_element_id,
           coalesce(src.lightRagId,elementId(src)) AS source_id,
           elementId(dst) AS target_element_id,
           coalesce(dst.lightRagId,elementId(dst)) AS target_id"""


def expand_frontier(connection, frontier, query_embedding, enable_gate, limit, timeout, similarity_cache, include_descriptions=True, topology_query=None, topology_params=None, neighbour_cap=None):
    """Score each physical target once per question without changing per-source Top-K.

    Topology reads omit properties. Cosines remain in Neo4j,
    preserving its numerical scoring; missing or incompatible embeddings are
    cached as ineligible. Batches bound transactions, not the candidate set.
    The caller owns the cache and must not reuse it for another question.

    `neighbour_cap`, if set and no custom `topology_query` is given, switches
    to `_TOPOLOGY_QUERY_CAPPED`: a hub source node otherwise returns its full,
    unbounded `RELATED` neighbourhood before `limit` ever applies, so every
    neighbour pays for a similarity lookup it may not need. The cap samples
    `neighbour_cap` neighbours per source via `ORDER BY rand()` before `limit`
    trims to the final top-k by similarity, bounding cost by a constant
    instead of by node degree.
    """
    selected = []
    for offset in range(0, len(frontier), FRONTIER_BATCH_SIZE):
        check_budget()
        batch = frontier[offset:offset + FRONTIER_BATCH_SIZE]
        with phase("expansion_topology"):
            # Austauschbar, damit ein Ontologiefilter im MATCH stehen kann.
            parameters = {
                "frontier": [{"id": node_id, "position": index} for index, (node_id, _) in enumerate(batch)],
                **(topology_params or {}),
            }
            if topology_query is None and neighbour_cap:
                query = _TOPOLOGY_QUERY_CAPPED
                parameters["neighbour_cap"] = neighbour_cap
            else:
                query = topology_query or _TOPOLOGY_QUERY
            rows = connection.execute_query(query, parameters, timeout_seconds=timeout)
        count_work("expansion_edges_scanned", len(rows))
        if enable_gate:
            targets = list(dict.fromkeys(row["target_element_id"] for row in rows))
            missing = [target for target in targets if target not in similarity_cache]
            count_work("gate_targets_reused", len(targets) - len(missing))
            with phase("expansion_gates"):
                for start in range(0, len(missing), TARGET_BATCH_SIZE):
                    check_budget()
                    target_ids = missing[start:start + TARGET_BATCH_SIZE]
                    scores = connection.execute_query(_SIMILARITY_QUERY, {
                        "target_ids": target_ids, "query_embedding": query_embedding,
                    }, timeout_seconds=timeout)
                    similarity_cache.update(dict.fromkeys(target_ids))
                    similarity_cache.update({row["target_element_id"]: row["normalized_similarity"] for row in scores})
                    count_work("gate_targets_loaded", len(target_ids))
        by_source = defaultdict(list)
        for index, row in enumerate(rows):
            if index % 256 == 0:
                check_budget()
            score = similarity_cache.get(row["target_element_id"]) if enable_gate else 1.0
            if score is None:
                continue
            row["normalized_similarity"] = score
            by_source[row["source_position"]].append(row)
        candidates = {}
        for position, edges in by_source.items():
            if len(edges) > limit:
                cutoff = heapq.nlargest(limit, (row["normalized_similarity"] for row in edges))[-1]
                edges = [row for row in edges if row["normalized_similarity"] >= cutoff]
            candidates[position] = edges
        relation_ids = list(dict.fromkeys(row["relation_element_id"] for edges in candidates.values() for row in edges))
        metadata = {}
        with phase("expansion_ranking"):
            for start in range(0, len(relation_ids), TARGET_BATCH_SIZE):
                check_budget()
                rows = connection.execute_query(_RANKING_QUERY, {
                    "relation_ids": relation_ids[start:start + TARGET_BATCH_SIZE],
                }, timeout_seconds=timeout)
                metadata.update({row["relation_element_id"]: row for row in rows})
        for position in range(len(batch)):
            eligible = []
            for row in candidates.get(position, []):
                properties = metadata.get(row["relation_element_id"])
                if properties is None:
                    continue
                row["relation_id"] = properties["relation_id"]
                row["weight"] = properties["weight"]
                row["target_id"] = properties["source_id"] if row["target_element_id"] == properties["source_element_id"] else properties["target_id"]
                eligible.append(row)
            selected.extend(heapq.nsmallest(limit, eligible, key=_order))
    if not include_descriptions:
        return selected
    relation_ids = list(dict.fromkeys(row["relation_element_id"] for row in selected))
    descriptions = {}
    with phase("expansion_descriptions"):
        for offset in range(0, len(relation_ids), TARGET_BATCH_SIZE):
            check_budget()
            rows = connection.execute_query(_DESCRIPTIONS_QUERY, {
                "relation_ids": relation_ids[offset:offset + TARGET_BATCH_SIZE],
            }, timeout_seconds=timeout)
            descriptions.update({row["relation_element_id"]: row for row in rows})
    for row in selected:
        description = descriptions.get(row["relation_element_id"], {})
        row["description"] = description.get("description", "")
        row["keywords"] = description.get("keywords", [])
    return selected


def _order(row):
    weight = row["weight"]
    return (-row["normalized_similarity"], weight is not None, -weight if weight is not None else 0, row["target_id"], row["relation_id"])
