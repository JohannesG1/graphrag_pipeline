from __future__ import annotations

from collections import defaultdict
from typing import Callable

from lightRag.models import LightRagEntity, LightRagRelation

from .snapshot import GraphSnapshot, build_snapshot


def transform_snapshot(
    snapshot: GraphSnapshot,
    *,
    entities: Callable[[list[LightRagEntity]], list[LightRagEntity]] | None = None,
    relations: Callable[[list[LightRagRelation]], list[LightRagRelation]] | None = None,
    notes: str = "",
) -> GraphSnapshot:
    """Leitet aus einem Snapshot einen zweiten mit veraendertem Graphen ab.

    Damit wird eine ganze Klasse von Indexierungsaenderungen messbar, ohne
    neu zu indexieren: alles, was nachtraeglich auf dem fertigen Graphen
    operiert - Kantengewichte, Kappungsgrenzen, das Verwerfen schwacher
    Relationen, das Zusammenfassen gleichnamiger Entitaeten.

    Was damit **nicht** geht: alles, was die Extraktion selbst betrifft -
    ein anderer Prompt, eine andere Ontologie, ein anderes Chunking. Solche
    Aenderungen brauchen einen echten Indexierungslauf (Stufe 3) oder einen
    zweiten Export.

    Die Vektoren werden aus den Matrizen des Ausgangssnapshots
    zurueckgeschrieben, damit der abgeleitete Snapshot in derselben Geometrie
    liegt und die beiden gepaart vergleichbar bleiben.
    """
    restored_entities = _with_vectors(snapshot, "entity", snapshot.entities)
    restored_relations = _with_vectors(snapshot, "relation", snapshot.relations)
    restored_relations = _with_vectors(
        snapshot, "relation_triple", restored_relations,
        attribute="triple_embedding",
    )
    restored_chunks = _with_vectors(snapshot, "chunk", snapshot.chunks)

    if entities is not None:
        restored_entities = list(entities(restored_entities))
    if relations is not None:
        restored_relations = list(relations(restored_relations))

    known_entities = {entity.id for entity in restored_entities}
    # Eine Relation auf eine entfernte Entitaet waere eine Kante ins Leere:
    # der PPR-Graph bekaeme einen Knoten, den `get_entities` nie aufloest.
    restored_relations = [
        relation
        for relation in restored_relations
        if relation.source_entity_id in known_entities
        and relation.target_entity_id in known_entities
    ]

    return build_snapshot(
        snapshot.documents,
        restored_chunks,
        restored_entities,
        restored_relations,
        embedding_dimensions=snapshot.embedding_dimensions,
        vector_dtype=snapshot.manifest.vector_dtype,
        score_convention=snapshot.manifest.score_convention,
        max_source_ids_per_entity=snapshot.manifest.max_source_ids_per_entity,
        max_source_ids_per_relation=snapshot.manifest.max_source_ids_per_relation,
        source=f"transform:{snapshot.manifest.source}",
        notes=notes or snapshot.manifest.notes,
    )


def drop_weak_relations(minimum_mentions: int):
    """Verwirft Relationen unterhalb einer Belegzahl.

    Die Frage dahinter: traegt eine einmal erwaehnte Relation Signal oder
    Rauschen? Im PPR-Graphen zieht jede Kante Masse ab, und
    `relation_edge_weight_mode` beantwortet nur, *wie stark* - nicht, ob es
    sie geben sollte.
    """
    if minimum_mentions < 1:
        raise ValueError("minimum_mentions must be at least 1")

    def apply(relations: list[LightRagRelation]) -> list[LightRagRelation]:
        return [item for item in relations if item.mention_count >= minimum_mentions]

    return apply


def cap_entity_sources(limit: int):
    """Kappt die Quellchunkliste je Entitaet auf `limit`, FIFO wie die Produktion.

    Aendert nicht nur `get_graph_chunk_candidates`, sondern auch die
    Entity-Chunk-Kanten des PPR-Graphen - eine Hub-Entitaet mit 300 Quellen
    verteilt ihre Masse sonst auf 300 Passagen.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")

    def apply(entities: list[LightRagEntity]) -> list[LightRagEntity]:
        return [
            entity.model_copy(
                update={"source_chunk_ids": entity.source_chunk_ids[-limit:]}
            )
            for entity in entities
        ]

    return apply


def merge_alias_entities(snapshot: GraphSnapshot, *, notes: str = "") -> GraphSnapshot:
    """Fasst Entitaeten mit gleichem kanonischem Namen zu einer zusammen.

    Der Retrieval-Pfad kollabiert Aliase bereits bei der Suche
    (`_search_nodes`), der Graph selbst aber nicht: zwei Knoten "Titan" und
    "titan" bleiben getrennt, teilen ihre Quellchunks nicht und verteilen die
    PPR-Masse auf zwei Stellen. Diese Ableitung beantwortet, was es braechte,
    das schon bei der Indexierung zu tun.

    Der Ueberlebende ist der Knoten mit den meisten Quellchunks, bei
    Gleichstand der mit der kleineren ID - deterministisch, damit zwei Laeufe
    denselben Graphen ergeben.
    """
    groups: dict[str, list[LightRagEntity]] = defaultdict(list)
    for entity in snapshot.entities:
        groups[_canonical(entity.name)].append(entity)

    survivor_by_id: dict[str, str] = {}
    survivors: list[LightRagEntity] = []
    for members in groups.values():
        winner = sorted(
            members, key=lambda item: (-len(item.source_chunk_ids), item.id)
        )[0]
        merged_sources = list(
            dict.fromkeys(
                source
                for member in sorted(members, key=lambda item: item.id)
                for source in member.source_chunk_ids
            )
        )
        survivors.append(winner.model_copy(update={"source_chunk_ids": merged_sources}))
        for member in members:
            survivor_by_id[member.id] = winner.id

    def rewrite(relations: list[LightRagRelation]) -> list[LightRagRelation]:
        rewritten: dict[str, LightRagRelation] = {}
        for relation in relations:
            source = survivor_by_id.get(relation.source_entity_id, relation.source_entity_id)
            target = survivor_by_id.get(relation.target_entity_id, relation.target_entity_id)
            if source == target:
                # Aus zwei Aliasknoten wird eine Selbstschleife - der
                # PPR-Graph und die QASA-Expansion verwerfen die ohnehin.
                continue
            updated = relation.model_copy(
                update={"source_entity_id": source, "target_entity_id": target}
            )
            existing = rewritten.get(updated.id)
            if existing is None:
                rewritten[updated.id] = updated
            else:
                rewritten[updated.id] = _combined(existing, updated)
        return list(rewritten.values())

    def pick(current: list[LightRagEntity]) -> list[LightRagEntity]:
        """Nimmt die Vektoren aus `current` - `survivors` traegt keine.

        `transform_snapshot` reicht die bereits aus den Matrizen
        wiederhergestellten Entitaeten herein; die hier gebaute Auswahl kennt
        nur IDs und Quellchunks.
        """
        by_id = {entity.id: entity for entity in current}
        return sorted(
            (
                by_id[item.id].model_copy(
                    update={"source_chunk_ids": item.source_chunk_ids}
                )
                for item in survivors
                if item.id in by_id
            ),
            key=lambda item: item.id,
        )

    return transform_snapshot(
        snapshot,
        entities=pick,
        relations=rewrite,
        notes=notes or "Aliasknoten zusammengefasst (merge_alias_entities)",
    )


def _combined(left: LightRagRelation, right: LightRagRelation) -> LightRagRelation:
    sources = list(dict.fromkeys([*left.source_chunk_ids, *right.source_chunk_ids]))
    return left.model_copy(
        update={
            "source_chunk_ids": sources,
            "mention_count": max(1, len(sources)),
            "weight": float(max(left.weight, right.weight)),
        }
    )


def _with_vectors(
    snapshot: GraphSnapshot, kind: str, records: list, attribute: str = "embedding"
) -> list:
    block = snapshot.vectors[kind]
    return [
        record.model_copy(
            update={
                attribute: (
                    block.matrix[index].astype(float).tolist()
                    if block.usable[index]
                    else []
                )
            }
        )
        for index, record in enumerate(records)
    ]


def _canonical(value: str) -> str:
    return " ".join((value or "").casefold().split())
