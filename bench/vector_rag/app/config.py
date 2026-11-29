import os

# ChromaDB Verbindung
CHROMA_HOST = "localhost"
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))

COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME", "distractor_pooled_for_baseline_validation_v4"
) #"whole_hotpotqa_paragraphs"
#""hotpotqa_paragraphs" #"hotpotqa_paragraphs_hard_complete_articles_with_original_paragraphs"#"hotpotqa_paragraphs_hard_complete_articles" #hotpotqa_paragraphs_hard, hotpotqa_paragraphs_hard_complete_articles, hotpotqa_paragraphs
#hotpotqa_paragraphs_hard_complete_articles_with_original_paragraphs
# Embedding Konfiguration
EMBEDDING_MODEL = "qwen3-embedding-4b"
EMBEDDING_URL = "https://your-llm-server.example/v1/embeddings"
# Qwen3-Embedding is instruction-aware and asymmetric: this goes on the
# QUERY only, never on the indexed documents ("No need to add instruction
# for retrieval documents", Qwen3-Embedding model card). Must stay identical
# to QUERY_TASK in the seeder.
QUERY_INSTRUCTION_TASK = (
    "Given a question, retrieve Wikipedia passages containing "
    "the facts needed to answer the question."
)

# LLM Konfiguration
LLM_API_BASE = os.getenv(
    "LLM_API_BASE",
    "https://your-llm-server.example/v1",
)
LLM_API_KEY = os.getenv("LLM_API_KEY", "ignored")

# Gleiche Reranker-Konfiguration wie im LightRAG-Core
RERANKER_MODEL = os.getenv("LIGHTRAG_RERANKER_MODEL", "chat-fast")
RERANKER_CANDIDATE_MULTIPLIER = int(
    os.getenv("LIGHTRAG_RERANKER_CANDIDATE_MULTIPLIER", "4")
)
RERANKER_MAX_CANDIDATES = int(
    os.getenv("LIGHTRAG_RERANKER_MAX_CANDIDATES", "20")
)
RERANKER_MAX_CHARS_PER_CHUNK = int(
    os.getenv("LIGHTRAG_RERANKER_MAX_CHARS_PER_CHUNK", "1600")
)
RERANKER_MAX_OUTPUT_TOKENS = int(
    os.getenv("LIGHTRAG_RERANKER_MAX_OUTPUT_TOKENS", "1024")
)
