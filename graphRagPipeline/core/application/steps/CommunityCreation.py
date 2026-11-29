from graspologic_native import hierarchical_leiden
from objects import Entity, CommunityNode, EntityRelation


def _getTuples(entities: list[Entity]) -> list[tuple[str, str, float]]:
    relations: list[EntityRelation] = []
    # add relations
    for entity in entities:
        for relation in entity.relations:
            relations.append(relation)
    tuples = [relation.toTuple() for relation in relations]

    return tuples


def findCommunities(
        entities: list[Entity],
        max_cluster_size: int = 20,
        random_seed: int | None = 0xDEADBEEF, ) -> list[CommunityNode]:
    edges = _getTuples(entities)
    communities: dict[int, CommunityNode] = {}
    clusters = hierarchical_leiden(
        edges=edges,
        max_cluster_size=max_cluster_size,
        seed=random_seed,
        starting_communities=None,
        resolution=1.0,
        randomness=0.001,
        use_modularity=True,
        iterations=5,
    )
    for cluster in clusters:
        if cluster.cluster in communities.keys():
            communities[cluster.cluster].entitiesIDs.append(cluster.node)
        else:
            communities[cluster.cluster] = CommunityNode(
                cluster=cluster.cluster,
                level=cluster.level,
                parent=cluster.parent_cluster,
                entitiesIDs=[(cluster.node, "")]) # todo
        
    return list(communities.values())
        


# def final_membership(clusters: list[HierarchicalCluster]) -> dict[str, int]:
#     return {
#         c.node: c.cluster
#         for c in clusters
#         if c.is_final_cluster
#     }
# 
# def edges_by_community(
#     edges: list[tuple[str, str, float]],
#     membership: dict[str, int],
# ) -> dict[int, list[tuple[str, str, float]]]:
#     result = defaultdict(list)
#     for s, o, w in edges:
#         cs = membership.get(s)
#         co = membership.get(o)
#         if cs is not None and cs == co:
#             result[cs].append((s, o, w))
#     return dict(result)
# 
# 
# def intercommunity_edges(
#     edges: list[tuple[str, str, float]],
#     membership: dict[str, int],
# ) -> dict[tuple[int, int], list[tuple[str, str, float]]]:
#     result = defaultdict(list)
#     for s, o, w in edges:
#         cs = membership.get(s)
#         co = membership.get(o)
#         if cs is None or co is None or cs == co:
#             continue
#         key = tuple(sorted((cs, co)))
#         result[key].append((s, o, w))
#     return dict(result)