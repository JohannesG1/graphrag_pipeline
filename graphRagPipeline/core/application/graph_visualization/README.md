# Cypher graph visualization

The module executes a Cypher query against the configured Neo4j database in a
read transaction and renders the graph values returned by the query as an SVG.
It exposes exactly one endpoint:

```http
POST /graphVisualization
Content-Type: application/json

{
  "cypher": "MATCH path = (entity:Entity)-[relation]-(neighbor) RETURN path LIMIT $limit",
  "parameters": {"limit": 25},
  "title": "Entity neighborhood",
  "max_nodes": 100,
  "max_relationships": 200,
  "width": 1400,
  "height": 900
}
```

The response is an `image/svg+xml` file and can be saved directly:

```bash
curl -X POST http://127.0.0.1:8000/graphVisualization \
  -H "Content-Type: application/json" \
  --data '{"cypher":"MATCH path = (n)-[r]-(m) RETURN path LIMIT 25"}' \
  --output graph.svg
```

Cypher must return nodes, relationships, or paths. Scalar-only projections such
as `RETURN n.name` cannot reconstruct graph topology and result in HTTP 422.
Write queries are rejected because execution uses a Neo4j read transaction.
Large result graphs are rejected; use `WHERE` and `LIMIT` to bound the query.

The SVG assigns a stable, print-friendly color to each primary Neo4j node
label and includes a legend with the number of visible nodes per type. The
generic `Entity` label is ignored for color selection when a more specific
label such as `Person` is present. Relationship arrows remain neutral so node
types are easy to compare even in dense graphs.
