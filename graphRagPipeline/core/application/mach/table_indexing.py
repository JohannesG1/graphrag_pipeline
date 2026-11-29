"""Table-aware processor installed only by the ERP indexing factory."""
from dataclasses import dataclass
from functools import lru_cache
import re

from lightRag.LightRagDocumentProcessor import sha256, stable_id
from lightRag.graph_creation import ExtractedEntity, ExtractedGraph, ExtractedRelation, canonical_name, normalize_extracted_graph
from lightRag.models import LightRagChunk
from ontologyOverlayIndexing.indexing import OntologyOverlayDocumentProcessor
from mach.tables import TABLE_INDEX_VERSION, TOKENIZER_MODEL, SourceTable, parse_tables, table_units


def has_table_source(text):
    return bool(re.search(r"(?m)^[ \t]*[|,:!]===+[ \t]*\r?$", text))


@lru_cache(maxsize=1)
def table_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_pretrained(TOKENIZER_MODEL)


def count_table_tokens(text):
    return len(table_tokenizer().encode(text, add_special_tokens=False).ids)


class ErpTableChunk(LightRagChunk):
    table_number: int
    row_numbers: list[int]
    table_kind: str
    table_caption: str
    row_key: str
    scoped_name: str


def scoped_table_graph(graph, chunk):
    """Qualify the documented row subject without globally renaming unrelated concepts."""
    aliases = {canonical_name(chunk.row_key), canonical_name(chunk.scoped_name)}
    rename = lambda name: chunk.scoped_name if canonical_name(name) in aliases else name
    entities = [entity.model_copy(update={"name": rename(entity.name)}) for entity in graph.entities]
    entities.append(ExtractedEntity(name=chunk.scoped_name, description=chunk.text))
    relations = [relation.model_copy(update={"source": rename(relation.source), "target": rename(relation.target)}) for relation in graph.relationships]
    return normalize_extracted_graph(ExtractedGraph(entities=entities, relationships=relations))


class ErpTableChunkingMixin:
    """Tabellenbewusstes Chunking fuer jeden LightRAG-Prozessor; die Unterklasse stellt `table_store` und `token_counter` bereit."""

    def _split_embed_and_store_chunks(self, document, text):
        if not has_table_source(text):
            return super()._split_embed_and_store_chunks(document, text)
        tables = parse_tables(text)
        if not tables:
            return super()._split_embed_and_store_chunks(document, text)
        chunks = []
        lines = text.splitlines(keepends=True)
        cursor = 0

        def append_chunk(content, **metadata):
            position = len(chunks)
            cls = ErpTableChunk if metadata else LightRagChunk
            chunks.append(cls(id=stable_id("lr-chunk", document.id, str(position), content), document_id=document.id, document_name=document.name, position=position, text=content, url=document.url, **metadata))

        for table in tables:
            for content in self.chunker.split("".join(lines[cursor:table.start_line - 1])):
                append_chunk(content)
            for unit in table_units(table, document.name, self.token_counter):
                row = table.rows[unit.row_numbers[0] - 1]
                scoped = f"{document.name} :: {table.caption} [{table.number}] :: {row.key}"
                append_chunk(unit.text, table_number=table.number, row_numbers=unit.row_numbers, table_kind=unit.kind, table_caption=table.caption, row_key=row.key, scoped_name=scoped)
            cursor = table.end_line
        for content in self.chunker.split("".join(lines[cursor:])):
            append_chunk(content)
        embeddings = self._embed_documents([f"{chunk.document_name}\n{chunk.text}" for chunk in chunks])
        if len(embeddings) != len(chunks):
            raise ValueError("Embedding result count does not match ERP chunks")
        chunks = [chunk.model_copy(update={"embedding": vector}) for chunk, vector in zip(chunks, embeddings)]
        self.storage.upsert_chunks(document, chunks)
        self.table_store.save(document, tables, chunks)
        return chunks


@dataclass
class ErpTableDocumentProcessor(ErpTableChunkingMixin, OntologyOverlayDocumentProcessor):
    table_store: object = None
    token_counter: object = count_table_tokens

    def _index_and_annotate_chunk(self, chunk):
        if not isinstance(chunk, ErpTableChunk):
            return super()._index_and_annotate_chunk(chunk)
        graph = scoped_table_graph(self.graph_creator.create(chunk.text, chunk.document_name), chunk)
        entities = {canonical_name(entity.name): entity for entity in graph.entities}
        entity_count = self._index_entities(graph.entities, chunk.id)
        endpoints, relation_count = self._index_relations(graph.relationships, chunk.id, entities)
        counts = self._annotate_base_graph(chunk, graph)
        counts.entities = entity_count + endpoints
        counts.relations = relation_count
        return counts


class ErpTableIndexer:
    def __init__(self, base, table_store):
        self.base = base
        self.table_store = table_store
        self.base.document_processor = ErpTableDocumentProcessor(**vars(base.document_processor), table_store=table_store)

    def index_document(self, name, text, document_id=None, url=None):
        if has_table_source(text):
            document_id = document_id or stable_id("erp-doc", TABLE_INDEX_VERSION, name.strip(), sha256(text))
            self.table_store.assert_compatible(document_id)
            self.table_store.ensure_schema()
        return self.base.index_document(name=name, text=text, document_id=document_id, url=url)
