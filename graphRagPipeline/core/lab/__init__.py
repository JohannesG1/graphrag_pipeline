"""Prüfstand: Retrieval gegen einen eingefrorenen Index, ohne Neo4j und ohne LLM.

Stufe 1 traegt Snapshot, Storage und Export; Stufe 2 Fragensets, Zellen,
Metriken und den gepaarten Vergleich. Siehe `README.md`.
"""

from .cells import Cell, build_retriever, load_cells, save_cells, sweep
from .evaluation import RetrievalRecord, retrieval_recall, summarize
from .factories import (
    SnapshotBackend,
    StaticQueryAnalyzer,
    build_hippo_rag_1,
    build_hippo_rag_2,
    build_light_rag,
    build_path_rag,
    build_qasa,
    open_snapshot,
)
from .graph_reader import SnapshotGraphReader, SnapshotQasaGraphReader
from .questions import (
    Question,
    QuestionSet,
    build_hotpotqa_question_set,
    load_question_set,
    restrict_to_snapshot,
    save_question_set,
)
from .recording import (
    JsonRecordStore,
    MissingRecording,
    RecordingEmbedder,
    ReplayEmbedder,
    TextVectorStore,
)
from .runner import load_records, records_by_cell, run_cells, save_records
from .snapshot import (
    GraphSnapshot,
    SnapshotManifest,
    build_snapshot,
    load_snapshot,
    save_snapshot,
)
from .statistics import compare_cells, detectable_delta, paired_bootstrap
from .storage import SnapshotLightRagStorage
from .transform import (
    cap_entity_sources,
    drop_weak_relations,
    merge_alias_entities,
    transform_snapshot,
)

__all__ = [
    "Cell",
    "GraphSnapshot",
    "JsonRecordStore",
    "MissingRecording",
    "Question",
    "QuestionSet",
    "RecordingEmbedder",
    "ReplayEmbedder",
    "RetrievalRecord",
    "SnapshotBackend",
    "SnapshotGraphReader",
    "SnapshotLightRagStorage",
    "SnapshotManifest",
    "SnapshotQasaGraphReader",
    "StaticQueryAnalyzer",
    "TextVectorStore",
    "build_hippo_rag_1",
    "build_hippo_rag_2",
    "build_hotpotqa_question_set",
    "build_light_rag",
    "build_path_rag",
    "build_qasa",
    "build_retriever",
    "build_snapshot",
    "cap_entity_sources",
    "compare_cells",
    "detectable_delta",
    "drop_weak_relations",
    "load_cells",
    "load_question_set",
    "load_records",
    "load_snapshot",
    "merge_alias_entities",
    "open_snapshot",
    "paired_bootstrap",
    "records_by_cell",
    "restrict_to_snapshot",
    "retrieval_recall",
    "run_cells",
    "save_cells",
    "save_question_set",
    "save_records",
    "save_snapshot",
    "summarize",
    "sweep",
    "transform_snapshot",
]
