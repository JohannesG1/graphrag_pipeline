from typing import List
import json
import requests
from db.DbConnection import getDbConnection, Neo4jConnection
from objects import TextChunk
from utils.embedding import get_question_embedding


# Configuration for the embedding service


class PureGraphRetrievalService:
    def __init__(self, db_connection: Neo4jConnection):
        self.db_connection = db_connection

    def retrieve_subgraph_for_question(
            self,
            question: str,
            seed_k: int = 5,
            expansion_depth: int = 2,
            min_relation_confidence: float = 0.0,  # Not used yet, but planned
            final_k: int = 10
    ) -> List[TextChunk]:
        """
        Executes the vector-seeded, relation-guided local subgraph retrieval.
        """
        question_embedding = get_question_embedding(question)
        if not question_embedding:
            return []

        # 1. & 2. Vector search for seed chunks and get their entities
        seed_chunks_query = """
        CALL db.index.vector.queryNodes('chunk_embedding_index', $seed_k, $embedding)
        YIELD node AS seedChunk, score
        RETURN seedChunk, score
        """
        seed_chunk_results = self.db_connection.execute_query(
            seed_chunks_query,
            {"seed_k": seed_k, "embedding": question_embedding}
        )

        if not seed_chunk_results:
            return []

        seed_chunks = [TextChunk.model_validate(res['seedChunk']) for res in seed_chunk_results]
        seed_chunk_ids = [f"{chunk.document}_{chunk.chunkNr}" for chunk in seed_chunks]

        # 3. & 4. & 5. & 6. Graph expansion to find evidence chunks
        # This query uses the fallback of finding chunks where both entities of a relation are mentioned.
        expansion_query = f"""
        MATCH (seedChunk:Chunk)
        WHERE seedChunk.documentId + '_' + seedChunk.chunkNr IN $seed_chunk_ids
        MATCH (seedEntity:Entity)-[:referenced_in]->(seedChunk)

        MATCH path = (seedEntity)-[relations*1..{expansion_depth}]-(targetEntity:Entity)
        WHERE ALL(rel IN relations WHERE type(rel) <> 'referenced_in')

        UNWIND relations AS relation
        WITH startNode(relation) AS startNode, endNode(relation) AS endNode

        MATCH (evidenceChunk:Chunk)<-[:referenced_in]-(startNode)
        WHERE (evidenceChunk)<-[:referenced_in]-(endNode)

        RETURN DISTINCT evidenceChunk
        """

        evidence_chunk_results = self.db_connection.execute_query(
            expansion_query,
            {"seed_chunk_ids": seed_chunk_ids}
        )

        evidence_chunks = [TextChunk.model_validate(res['evidenceChunk']) for res in evidence_chunk_results]

        # 7. & 8. Combine, deduplicate, and select final chunks
        final_chunks = {chunk.document + str(chunk.chunkNr): chunk for chunk in seed_chunks}
        for chunk in evidence_chunks:
            final_chunks[chunk.document + str(chunk.chunkNr)] = chunk

        # For now, just return up to final_k chunks without complex ranking
        return list(final_chunks.values())[:final_k]


def get_graph_retrieval_service() -> PureGraphRetrievalService:
    """Factory function to get an instance of the GraphRetrievalService."""
    db_connection = getDbConnection()
    return PureGraphRetrievalService(db_connection)
