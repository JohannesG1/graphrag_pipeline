import logging
import threading
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO

from Indexing_onthologie.storage import get_ontology_index_metadata_store_no_tbox
from lightRag.llm import create_light_rag_chat_client
from lightRag.models import LightRagChunk
from lightRag.twoStepGraphCreation import TwoStepPromptGraphCreator
from mach.TwoStepMachSpecificGraphCreation import TwoStepMachSpecificPromptGraphCreator
from mach.ontology_erp_medium import ERP_MEDIUM_ONTOLOGY
from ontologyOverlayIndexing.indexing import (
    build_ontology_overlay_indexer,
)
from mach.table_indexing import ErpTableIndexer

logger = logging.getLogger(__name__)


class BhbChunk(LightRagChunk):
    url: str
    type: str


def _word_boundary_tail(text: str, max_chars: int) -> str:
    """Die letzten max_chars Zeichen von text, an der naechsten Wortgrenze abgeschnitten."""
    tail = text[-max_chars:]
    if len(text) > max_chars:
        space_index = tail.find(" ")
        if space_index != -1:
            tail = tail[space_index + 1:]
    return tail.strip()


@dataclass(frozen=True)
class BhbChunker:
    chunk_size: int = 1000
    tokenizer_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    merge_peers: bool = True
    include_headings: bool = False
    overlap: int = 100

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        if self.overlap < 0:
            raise ValueError("overlap must be >= 0")

    @cached_property
    def _converter(self):
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import DocumentConverter

        return DocumentConverter(
            allowed_formats=[InputFormat.ASCIIDOC],
        )

    @cached_property
    def _chunker(self):
        from docling.chunking import HybridChunker
        from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

        tokenizer = HuggingFaceTokenizer.from_pretrained(
            model_name=self.tokenizer_model,
            max_tokens=self.chunk_size,
            model_max_length=10**9,
        )

        return HybridChunker(
            tokenizer=tokenizer,
            merge_peers=self.merge_peers,
            repeat_table_header=True,
            omit_header_on_overflow=False,
        )

    def split(self, text: str) -> list[str]:
        from docling.datamodel.base_models import DocumentStream

        if not text or not text.strip():
            return []
        source = DocumentStream(
            name="document.adoc",
            stream=BytesIO(text.encode("utf-8")),
        )
        try:
            result = self._converter.convert(source)
        except Exception as error:
            logger.warning(
                "Docling-AsciiDoc-Parsing fehlgeschlagen, falle auf "
                "einfaches Chunking ohne Struktur zurueck: %s",
                error,
            )
            return self._apply_overlap(self._naive_split(text))
        chunks: list[str] = []
        for chunk in self._chunker.chunk(result.document):
            if self.include_headings:
                content = self._chunker.contextualize(chunk)
            else:
                content = chunk.text
            content = content.strip()
            if content:
                chunks.append(content)
        return self._apply_overlap(chunks)

    def _naive_split(self, text: str) -> list[str]:
        """Fallback ohne Docling: Absaetze werden gierig bis zu einem Zeichenbudget
        zusammengefasst (Heuristik ~4 Zeichen/Token). Greift nur, wenn Docling das
        Dokument nicht als AsciiDoc parsen kann (z.B. leere/kaputte Tabellenblöcke)."""
        char_budget = max(self.chunk_size * 4, 1)
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [text.strip()]
        chunks: list[str] = []
        current = ""
        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}" if current else paragraph
            if len(candidate) <= char_budget or not current:
                current = candidate
            else:
                chunks.append(current)
                current = paragraph
            while len(current) > char_budget:
                chunks.append(current[:char_budget])
                current = current[char_budget:]
        if current:
            chunks.append(current)
        return chunks

    def _apply_overlap(self, chunks: list[str]) -> list[str]:
        """Haengt jedem Chunk ausser dem ersten das wortgrenzen-abgeschnittene Ende des Vorgaengers voran."""
        if self.overlap <= 0 or len(chunks) < 2:
            return chunks
        overlapped = [chunks[0]]
        for previous, current in zip(chunks, chunks[1:]):
            tail = _word_boundary_tail(previous, self.overlap)
            overlapped.append(f"{tail} {current}" if tail else current)
        return overlapped


_BHB_CHUNKER: "BhbChunker | None" = None
_BHB_CHUNKER_LOCK = threading.Lock()


def get_bhb_chunker() -> BhbChunker:
    """Singleton: laedt Tokenizer/HybridChunker beim ersten Zugriff, haelt sie danach im Prozess vor."""
    global _BHB_CHUNKER
    if _BHB_CHUNKER is None:
        with _BHB_CHUNKER_LOCK:
            if _BHB_CHUNKER is None:
                chunker = BhbChunker()
                _BHB_CHUNKER = chunker
    return _BHB_CHUNKER


def clear_bhb_chunker() -> None:
    global _BHB_CHUNKER
    with _BHB_CHUNKER_LOCK:
        _BHB_CHUNKER = None



def get_mach_specific_bhb_indexer() -> ErpTableIndexer:
    """Baut das aktuelle No-T-Box-Overlay mit BHB-Chunker und ERP-Profil."""
    metadata_store = get_ontology_index_metadata_store_no_tbox()
    from db.DbConnection import getDbConnection
    from mach.table_storage import ErpTableStore

    base = build_ontology_overlay_indexer(
        metadata_store,
        graph_creator=TwoStepMachSpecificPromptGraphCreator(
            create_light_rag_chat_client(),
            max_gleaning=1
        ),
        ontology=ERP_MEDIUM_ONTOLOGY,
        chunker=get_bhb_chunker(),
    )
    return ErpTableIndexer(base, ErpTableStore(getDbConnection()))


def get_bhb_indexer() -> ErpTableIndexer:
    """Baut das aktuelle No-T-Box-Overlay mit BHB-Chunker und ERP-Profil."""
    metadata_store = get_ontology_index_metadata_store_no_tbox()
    from db.DbConnection import getDbConnection
    from mach.table_storage import ErpTableStore

    base = build_ontology_overlay_indexer(
        metadata_store,
        graph_creator=TwoStepPromptGraphCreator(
            create_light_rag_chat_client(),
            max_gleaning=1,
            use_chain_of_thought=False,
        ),
        ontology=ERP_MEDIUM_ONTOLOGY,
        chunker=get_bhb_chunker(),
    )
    return ErpTableIndexer(base, ErpTableStore(getDbConnection()))
