"""One-off diagnostic: does the graph even contain the entities the failing
HotpotQA questions are about, and why do the same few irrelevant entities keep
showing up as high-similarity seeds for unrelated queries?

Answers three questions the /hippoRag/retrieve output cannot:
  1. coverage    - is there an Entity node named like the expected answer at
                   all? If not, no amount of retrieval tuning helps.
  2. attractors  - are the recurring noise entities degenerate (zero/short
                   embedding) or just very well connected?
  3. embeddings  - are there entities whose embedding is missing, zero or of
                   the wrong dimension? Those pollute every vector search.

Read-only, no writes. Run from graphRagPipeline/core/application with the same
DB_* env vars the Core API uses:

    python graph_coverage_diagnose.py
"""

from __future__ import annotations

from db.DbConnection import getDbConnection

# Entities the four failing diagnostic questions need. Substring match, case
# insensitive - the extractor's naming ("Big Stone Gap (film)") is unknown.
EXPECTED_ENTITY_NAMES = [
    "Corliss Archer",
    "Kiss and Tell",
    "Shirley Temple",
    "Big Stone Gap",
    "Adriana Trigiani",
    "Scott Derrickson",
    "Ed Wood",
    "Animorphs",
    "Hork-Bajir",
]

# Entities that surfaced as top seeds for several unrelated questions across
# both diagnostic runs - the thing we want explained.
SUSPECTED_ATTRACTORS = [
    "LibraTax",
    "CNN World Weather",
]


def main() -> None:
    connection = getDbConnection()
    _report_totals(connection)
    _report_embedding_health(connection)
    _report_coverage(connection)
    _report_attractors(connection)
    _report_highest_degree_entities(connection)
    _report_duplicate_documents(connection)
    _report_description_length(connection)
    try:
        _report_missing_chunk_links(connection)
    except Exception as error:  # needs APOC; skip rather than abort the run
        print(f"(skipped missing-chunk-link check: {error})\n")


def _report_totals(connection) -> None:
    rows = connection.execute_query(
        """MATCH (e:Entity)
           RETURN count(e) AS entities,
                  count(e.embedding) AS with_embedding"""
    )
    row = rows[0]
    print("=" * 90)
    print("TOTALS")
    print(f"  Entity nodes           : {row['entities']}")
    print(f"  ... with an embedding  : {row['with_embedding']}")
    chunk_rows = connection.execute_query(
        "MATCH (c:Chunk) RETURN count(c) AS chunks"
    )
    print(f"  Chunk nodes            : {chunk_rows[0]['chunks']}")
    print()


def _report_embedding_health(connection) -> None:
    """Wrong-dimension or all-zero embeddings are returned by the vector index
    with meaningless scores and can dominate unrelated queries."""
    rows = connection.execute_query(
        """MATCH (e:Entity) WHERE e.embedding IS NOT NULL
           WITH size(e.embedding) AS dimension, count(*) AS entities
           RETURN dimension, entities ORDER BY entities DESC LIMIT 10"""
    )
    print("=" * 90)
    print("EMBEDDING DIMENSIONS (a split here means a mixed/partial re-index)")
    for row in rows:
        print(f"  dim={row['dimension']:>6}  entities={row['entities']}")

    degenerate = connection.execute_query(
        """MATCH (e:Entity) WHERE e.embedding IS NOT NULL
           WITH e, reduce(total=0.0, value IN e.embedding | total + value*value)
                AS squared_norm
           WHERE squared_norm < 1e-12
           RETURN coalesce(e.name,'') AS name LIMIT 25"""
    )
    print(f"  zero-vector embeddings : {len(degenerate)}"
          + (" (showing up to 25)" if degenerate else ""))
    for row in degenerate:
        print(f"    - {row['name']!r}")
    print()


def _report_coverage(connection) -> None:
    print("=" * 90)
    print("COVERAGE - do the entities the failing questions need exist?")
    for name in EXPECTED_ENTITY_NAMES:
        rows = _find_entities_like(connection, name)
        if not rows:
            print(f"  [MISSING] {name!r} - no Entity node matches")
            continue
        print(f"  [FOUND  ] {name!r} -> {len(rows)} node(s)")
        for row in rows[:5]:
            print(
                f"      {row['name']!r} chunks={row['chunk_count']} "
                f"degree={row['degree']} has_embedding={row['has_embedding']}"
            )
    print()


def _report_attractors(connection) -> None:
    print("=" * 90)
    print("ATTRACTORS - why do these keep winning unrelated queries?")
    for name in SUSPECTED_ATTRACTORS:
        rows = _find_entities_like(connection, name)
        if not rows:
            print(f"  {name!r} - not found (name differs from the API output?)")
            continue
        for row in rows[:5]:
            print(
                f"  {row['name']!r}\n"
                f"      chunks={row['chunk_count']} degree={row['degree']} "
                f"embedding_dim={row['embedding_dim']} "
                f"embedding_norm={row['embedding_norm']:.4f}\n"
                f"      description={(row['description'] or '')[:160]!r}"
            )
    print()


def _report_highest_degree_entities(connection) -> None:
    """If the attractors are simply the graph's hubs, PPR will always drift to
    them no matter which seeds it starts from."""
    rows = connection.execute_query(
        """MATCH (e:Entity)
           RETURN coalesce(e.name,'') AS name,
                  count { (e)--(:Entity) } AS degree
           ORDER BY degree DESC LIMIT 20"""
    )
    print("=" * 90)
    print("TOP-20 ENTITIES BY DEGREE (PPR drifts here regardless of the seeds)")
    for row in rows:
        print(f"  degree={row['degree']:>6}  {row['name']!r}")
    print()


def _find_entities_like(connection, name: str) -> list[dict]:
    return connection.execute_query(
        """MATCH (e:Entity) WHERE toLower(coalesce(e.name,'')) CONTAINS $needle
           RETURN coalesce(e.name,'') AS name,
                  coalesce(e.lightRagDescription, e.description, '')
                    AS description,
                  count { (e)-[:referenced_in]->(:Chunk) } AS chunk_count,
                  count { (e)--(:Entity) } AS degree,
                  e.embedding IS NOT NULL AS has_embedding,
                  size(coalesce(e.embedding,[])) AS embedding_dim,
                  sqrt(reduce(total=0.0, value IN coalesce(e.embedding,[]) |
                       total + value*value)) AS embedding_norm
           ORDER BY degree DESC LIMIT 25""",
        {"needle": name.lower()},
    )




def _report_duplicate_documents(connection) -> None:
    """The seeder posts every HotpotQA paragraph of every sample, and the same
    title reappears across samples. index_document keys on (name, content
    hash), so a title whose text differs even slightly between samples becomes
    two Document nodes - two near-identical chunks then compete for the same
    k=2 slots, and entity->chunk mass is split across both."""
    rows = connection.execute_query(
        """MATCH (d:Document) WHERE d.lightRagName IS NOT NULL
           WITH d.lightRagName AS name, count(*) AS copies
           WHERE copies > 1
           RETURN name, copies ORDER BY copies DESC LIMIT 15"""
    )
    total = connection.execute_query(
        """MATCH (d:Document) WHERE d.lightRagName IS NOT NULL
           WITH d.lightRagName AS name, count(*) AS copies
           WHERE copies > 1 RETURN count(*) AS duplicated_titles"""
    )
    print("=" * 90)
    print("DUPLICATE DOCUMENT TITLES (same title indexed more than once)")
    print(f"  titles with >1 Document node: {total[0]['duplicated_titles']}")
    for row in rows:
        print(f"    {row['copies']:>4}x  {row['name']!r}")
    print()


def _report_description_length(connection) -> None:
    """Entity vectors are embeddings of "name\\ndescription", and descriptions
    accumulate one fragment per source chunk until they are summarized. The
    longer the description, the less the entity's own name contributes to its
    vector - which is exactly what a short query phrase has to match."""
    rows = connection.execute_query(
        """MATCH (e:Entity) WHERE e.lightRagDescription IS NOT NULL
           WITH size(split(e.lightRagDescription,' ')) AS words
           RETURN
             count(*) AS entities,
             avg(words) AS mean_words,
             percentileCont(words,0.5) AS p50,
             percentileCont(words,0.9) AS p90,
             percentileCont(words,0.99) AS p99,
             max(words) AS max_words"""
    )
    row = rows[0]
    print("=" * 90)
    print("ENTITY DESCRIPTION LENGTH (drives how much the name still matters)")
    print(f"  entities={row['entities']} mean={row['mean_words']:.1f} "
          f"p50={row['p50']:.0f} p90={row['p90']:.0f} "
          f"p99={row['p99']:.0f} max={row['max_words']}")
    print()


def _report_missing_chunk_links(connection) -> None:
    """LightRagDocumentProcessor._ensure_relation_endpoint returns early when
    the entity already exists, without adding the current chunk to its source
    list. An entity that appears in a later chunk only as a relation endpoint
    is therefore never linked to that chunk - which both retrievers need."""
    rows = connection.execute_query(
        """MATCH (e:Entity)-[r:RELATED]-(:Entity)
           WITH e,
                size(coalesce(e.lightRagAllSourceChunkIds,[])) AS linked,
                apoc.coll.toSet(apoc.coll.flatten(
                  collect(coalesce(r.lightRagAllSourceChunkIds,[])))) AS via_relations
           WITH e.name AS name, linked, size(via_relations) AS cited
           WHERE cited > linked
           RETURN name, linked, cited ORDER BY cited - linked DESC LIMIT 15"""
    )
    print("=" * 90)
    print("ENTITIES CITED BY MORE CHUNKS THAN THEY ARE LINKED TO")
    for row in rows:
        print(f"  linked={row['linked']:>4} cited_by_relations={row['cited']:>4}"
              f"  {row['name']!r}")
    print()


if __name__ == "__main__":
    main()
