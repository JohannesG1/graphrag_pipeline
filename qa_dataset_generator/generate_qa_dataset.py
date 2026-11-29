"""Generate synthetic QA datasets with Ragas, 1 bis 4 benoetigte Passagen je Frage."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

try:
    from .benchmark_dataset import (
        OpenAIEvidenceVerifier,
        _as_list,
        build_benchmark_records,
        build_canonical_passages,
        build_canonical_passages_from_evidence_units,
        write_jsonl,
    )
    from .bhb_corpus import BHB_SUFFIXES, build_bhb_evidence_units, is_bhb_document
except ImportError:
    from benchmark_dataset import (
        OpenAIEvidenceVerifier,
        _as_list,
        build_benchmark_records,
        build_canonical_passages,
        build_canonical_passages_from_evidence_units,
        write_jsonl,
    )
    from bhb_corpus import BHB_SUFFIXES, build_bhb_evidence_units, is_bhb_document


logger = logging.getLogger(__name__)

PROGRAM_DIR = Path(__file__).resolve().parent
BHB_DOCUMENTS_DIR = (
    PROGRAM_DIR.parent / "database" / "graphdb" / "seeder" / "mach_bhb_seeder" / "docs"
)
SUPPORTED_SUFFIXES = {".docx", ".md", ".pdf", ".rst", ".txt", *BHB_SUFFIXES}
OUTPUT_SUFFIXES = {".csv", ".json", ".jsonl"}
# Reihenfolge, in der freie Plaetze nach Ausschoepfen der Quoten aufgefuellt
# werden: schwere Fragen zuerst, weil sie am seltensten die Pruefung bestehen.
HARD_FIRST_HOP_ORDER = (4, 3, 2, 1)


@dataclass(frozen=True)
class SourceDocument:
    """Text and source metadata used to construct a Ragas document node."""

    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class GenerationSettings:
    """Runtime settings for model access and test-set generation."""

    input_path: Path
    output_path: Path
    testset_size: int
    language: str
    llm_model: str
    embedding_model: str
    llm_api_key: str
    embedding_api_key: str
    base_url: str | None
    embedding_base_url: str | None
    passage_max_words: int
    passage_overlap_words: int
    max_passages_per_keyphrase: int
    max_candidate_neighbors: int
    max_candidate_relationships: int
    hop_weights: dict[int, float]
    max_candidate_chains: int
    max_chains_per_start_node: int
    knowledge_graph_path: Path | None
    corpus_output_path: Path
    questions_output_path: Path
    rejections_output_path: Path
    require_distinct_source_documents: bool
    max_questions_per_passage_pair: int
    candidate_oversample_factor: float
    evidence_validation_attempts: int
    sample_generation_attempts: int
    hop_oversample_factors: dict[int, float] = field(default_factory=dict)
    max_refill_rounds: int = 2
    refill_safety_factor: float = 1.2
    refill_min_acceptance_rate: float = 0.1
    max_refill_candidates_per_hop: int = 1000
    # Seed fuer die Zufallsauswahl innerhalb eines Hops.
    selection_seed: int = 42
    # Alle gueltigen Fragen aller Runden, vor der Auswahl.
    pool_output_path: Path | None = None


def _openai_base_url(endpoint: str | None) -> str | None:
    """Normalize a full embeddings endpoint to an OpenAI client base URL."""

    if not endpoint:
        return None
    normalized = endpoint.strip().rstrip("/")
    if normalized.lower().endswith("/embeddings"):
        normalized = normalized[: -len("/embeddings")]
    return normalized or None


def discover_document_paths(input_path: Path) -> list[Path]:
    """Return supported documents below *input_path* in deterministic order."""

    if not input_path.exists():
        raise FileNotFoundError(
            f"Eingabepfad existiert nicht: {input_path}. "
            f"Lege dort ein Dokument mit einem der Formate "
            f"{', '.join(sorted(SUPPORTED_SUFFIXES))} ab."
        )

    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(
                f"Nicht unterstütztes Dateiformat: {input_path.suffix or '<ohne Endung>'}"
            )
        return [input_path]

    paths = sorted(
        (
            path
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        ),
        key=lambda path: str(path).lower(),
    )
    if not paths:
        raise ValueError(
            f"Keine unterstützten Dokumente in {input_path} gefunden. "
            f"Unterstützt: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
        )
    return paths


def _read_text_document(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"{path} ist nicht UTF-8-kodiert. Bitte speichere die Datei als UTF-8."
        ) from exc


def _read_pdf(path: Path) -> tuple[str, dict[str, Any]]:
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PDF-Unterstützung fehlt. Installiere die Abhängigkeiten aus requirements.txt."
        ) from exc

    reader = PdfReader(path)
    pages: list[str] = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()
        if page_text and page_text.strip():
            pages.append(f"## Seite {page_number}\n\n{page_text.strip()}")

    if not pages:
        raise ValueError(
            f"Aus {path} konnte kein Text extrahiert werden. "
            "Für gescannte PDFs ist vorab OCR erforderlich."
        )
    return "\n\n".join(pages), {"page_count": len(reader.pages)}


def _read_docx(path: Path) -> tuple[str, dict[str, Any]]:
    try:
        from docx import Document
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "DOCX-Unterstützung fehlt. Installiere die Abhängigkeiten aus requirements.txt."
        ) from exc

    document = Document(path)
    blocks = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                blocks.append(" | ".join(cells))
    return "\n\n".join(blocks), {"paragraph_count": len(document.paragraphs)}


def load_document(path: Path) -> SourceDocument:
    """Extract text and stable metadata from one supported source document."""

    suffix = path.suffix.lower()
    format_metadata: dict[str, Any] = {}
    if suffix == ".pdf":
        text, format_metadata = _read_pdf(path)
    elif suffix == ".docx":
        text, format_metadata = _read_docx(path)
    elif suffix in {".md", ".rst", ".txt", *BHB_SUFFIXES}:
        text = _read_text_document(path)
    else:
        raise ValueError(f"Nicht unterstütztes Dateiformat: {suffix or '<ohne Endung>'}")

    text = text.strip()
    if not text:
        raise ValueError(f"Dokument enthält keinen extrahierbaren Text: {path}")

    metadata: dict[str, Any] = {
        "source": str(path.resolve()),
        "filename": path.name,
        "file_type": suffix.removeprefix("."),
    }
    metadata.update(format_metadata)
    return SourceDocument(text=text, metadata=metadata)


def load_documents(input_path: Path) -> list[SourceDocument]:
    paths = discover_document_paths(input_path)
    base_path = input_path.parent if input_path.is_file() else input_path
    documents: list[SourceDocument] = []
    for path in paths:
        document = load_document(path)
        try:
            relative_source = path.resolve().relative_to(base_path.resolve())
        except ValueError:
            relative_source = Path(path.name)
        document.metadata["relative_source"] = relative_source.as_posix()
        documents.append(document)
    return documents


def build_passages(
    documents: Iterable[SourceDocument],
    *,
    max_words: int,
    overlap_words: int,
) -> list[Any]:
    """Build generic passages and provenance-preserving BHB evidence units."""
    document_list = list(documents)
    bhb_documents = [document for document in document_list if is_bhb_document(document)]
    generic_documents = [document for document in document_list if not is_bhb_document(document)]
    passages = build_canonical_passages(
        generic_documents,
        max_words=max_words,
        overlap_words=overlap_words,
    )
    passages.extend(
        build_canonical_passages_from_evidence_units(
            build_bhb_evidence_units(bhb_documents, max_words=max_words)
        )
    )
    passage_ids = [passage.passage_id for passage in passages]
    if len(passage_ids) != len(set(passage_ids)):
        raise ValueError("Der Korpus enthält doppelte Passage-IDs.")
    return passages


def _load_ragas_dependencies(sample_generation_attempts: int = 3) -> dict[str, Any]:
    try:
        from openai import OpenAI
        from ragas.dataset_schema import SingleTurnSample
        from ragas.embeddings import OpenAIEmbeddings
        from ragas.llms import llm_factory
        from ragas.testset import TestsetGenerator
        from ragas.testset.graph import KnowledgeGraph, Node, NodeType, Relationship
        from ragas.testset.persona import Persona
        from ragas.testset.synthesizers.multi_hop.specific import (
            MultiHopSpecificQuerySynthesizer,
        )
        from ragas.testset.synthesizers.single_hop.specific import (
            SingleHopSpecificQuerySynthesizer,
        )
        from ragas.testset.synthesizers.prompts import ThemesPersonasInput
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Ragas konnte wegen des fehlenden Moduls '{exc.name}' nicht geladen "
            "werden. Installiere die kompatiblen Versionen mit: "
            "python -m pip install -r qa_dataset_generator/requirements.txt"
        ) from exc

    class IdAwareMultiHopSpecificQuerySynthesizer(
        MultiHopSpecificQuerySynthesizer
    ):
        """Keep stable passage IDs and scenario lineage in every sample."""

        def prepare_combinations(
            self,
            nodes: Any,
            combinations: Any,
            personas: Any,
            persona_item_mapping: Any,
            property_name: str,
        ) -> Any:
            prepared = super().prepare_combinations(
                nodes,
                combinations,
                personas,
                persona_item_mapping,
                property_name,
            )
            for item in prepared:
                item["nodes"] = list(nodes)
            return prepared

        async def _generate_sample(self, scenario: Any, callbacks: Any) -> Any:
            attempts = max(1, sample_generation_attempts)
            sample = None
            for attempt in range(1, attempts + 1):
                try:
                    sample = await super()._generate_sample(scenario, callbacks)
                    break
                except Exception as exc:
                    print(
                        f"Warnung: QA-Kandidat fehlgeschlagen "
                        f"(Versuch {attempt}/{attempts}): "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                    if attempt == attempts:
                        sample = SingleTurnSample(
                            user_input="",
                            reference="",
                            reference_contexts=self.make_contexts(scenario),
                        )
            passage_ids = [
                str(node.properties.get("passage_id") or node.id)
                for node in scenario.nodes
            ]
            source_document_ids = [
                str(node.properties.get("document_id") or "")
                for node in scenario.nodes
            ]
            rubrics = dict(sample.rubrics or {})
            rubrics.update(
                {
                    "relationship_type": "keyphrases_overlap",
                    "bridge_terms": json.dumps(
                        list(scenario.combinations), ensure_ascii=False
                    ),
                    "source_document_ids": json.dumps(
                        source_document_ids, ensure_ascii=False
                    ),
                }
            )
            return sample.model_copy(
                update={
                    "reference_context_ids": passage_ids,
                    "rubrics": rubrics,
                }
            )

    @dataclass
    class IdAwareChainMultiHopQuerySynthesizer(
        IdAwareMultiHopSpecificQuerySynthesizer
    ):
        """Wie IdAwareMultiHopSpecificQuerySynthesizer, aber fuer Ketten aus mehr
        als zwei Knoten (hop_count 3 oder 4) ueber denselben begrenzten
        keyphrases_overlap-Kanten wie der 2-Hop-Fall."""

        hop_count: int = 3
        max_candidate_chains: int = 300
        max_chains_per_start_node: int = 8
        chain_seed: int | None = None

        async def _generate_scenarios(
            self,
            n: int,
            knowledge_graph: Any,
            persona_list: Any,
            callbacks: Any,
        ) -> Any:
            relationships = [
                rel
                for rel in knowledge_graph.relationships
                if rel.type == self.relation_type
            ]
            if not relationships:
                raise ValueError(
                    f"Keine {self.relation_type}-Kanten fuer {self.hop_count}-Hop-"
                    "Ketten im Kandidatengraphen gefunden."
                )
            pairs = [
                (
                    str(rel.source.properties.get("passage_id")),
                    str(rel.target.properties.get("passage_id")),
                    tuple(
                        item[0] if isinstance(item, (list, tuple)) else str(item)
                        for item in (
                            rel.properties.get(self.relation_overlap_property) or []
                        )
                    ),
                )
                for rel in relationships
            ]
            chains = find_candidate_chains(
                pairs,
                hop_count=self.hop_count,
                max_chains=self.max_candidate_chains,
                max_chains_per_start_node=self.max_chains_per_start_node,
                seed=self.chain_seed,
            )
            logger.info("found %d %d-hop chains", len(chains), self.hop_count)
            if not chains:
                raise ValueError(
                    f"Keine {self.hop_count}-Hop-Ketten im begrenzten Kandidaten"
                    "graphen gefunden. Kappungen lockern oder Gewicht senken."
                )

            node_by_passage_id = {
                str(node.properties.get("passage_id")): node
                for node in knowledge_graph.nodes
            }
            num_sample_per_chain = int(math.ceil(n / len(chains)))
            scenarios = []
            for node_ids, edge_phrases in chains:
                if len(scenarios) >= n:
                    break
                chain_nodes = [node_by_passage_id[node_id] for node_id in node_ids]
                themes = list(
                    dict.fromkeys(phrase for phrase in edge_phrases if phrase)
                )
                if not themes:
                    continue
                prompt_input = ThemesPersonasInput(
                    themes=themes, personas=persona_list
                )
                persona_concepts = await self.theme_persona_matching_prompt.generate(
                    data=prompt_input, llm=self.llm, callbacks=callbacks
                )
                combinations = [[theme] for theme in themes]
                base_scenarios = self.prepare_combinations(
                    chain_nodes,
                    combinations,
                    personas=persona_list,
                    persona_item_mapping=persona_concepts.mapping,
                    property_name=self.property_name,
                )
                base_scenarios = self.sample_diverse_combinations(
                    base_scenarios, num_sample_per_chain
                )
                scenarios.extend(base_scenarios)
            return scenarios

    return {
        "OpenAI": OpenAI,
        "SingleTurnSample": SingleTurnSample,
        "OpenAIEmbeddings": OpenAIEmbeddings,
        "llm_factory": llm_factory,
        "TestsetGenerator": TestsetGenerator,
        "KnowledgeGraph": KnowledgeGraph,
        "Node": Node,
        "NodeType": NodeType,
        "Relationship": Relationship,
        "Persona": Persona,
        "MultiHopSpecificQuerySynthesizer": MultiHopSpecificQuerySynthesizer,
        "IdAwareMultiHopSpecificQuerySynthesizer": (
            IdAwareMultiHopSpecificQuerySynthesizer
        ),
        "IdAwareChainMultiHopQuerySynthesizer": IdAwareChainMultiHopQuerySynthesizer,
        "SingleHopSpecificQuerySynthesizer": SingleHopSpecificQuerySynthesizer,
    }


def _create_personas(persona_class: Any) -> list[Any]:

    return [
        persona_class(
            name="Einsteigerin",
            role_description=(
                "Hat wenig Vorwissen und benötigt verständliche, klar formulierte "
                "Erklärungen sowie die Einordnung von Fachbegriffen."
            ),
        ),
        persona_class(
            name="Fachexperte",
            role_description=(
                "Kennt das Themengebiet und stellt präzise, detailorientierte Fragen "
                "zu Definitionen, Zusammenhängen und Verfahren."
            ),
        )
    ]


def build_knowledge_graph(
    passages: Iterable[Any],
    dependencies: dict[str, Any],
) -> Any:
    graph = dependencies["KnowledgeGraph"]()
    for passage in passages:
        graph.nodes.append(
            dependencies["Node"](
                type=dependencies["NodeType"].CHUNK,
                properties={
                    "page_content": passage.text,
                    "passage_id": passage.passage_id,
                    "document_id": passage.document_id,
                    "keyphrases": extract_local_keyphrases(passage.sentences),
                    "document_metadata": {
                        "source": passage.source,
                        "relative_source": passage.relative_source,
                        "filename": passage.source_title,
                        "position": passage.position,
                        "content_hash": passage.content_hash,
                    },
                },
            )
        )
    return graph


_TERM = re.compile(r"[\wÄÖÜäöüß]+(?:[-/][\wÄÖÜäöüß]+)*", re.UNICODE)
_STOPWORDS = {
    "aber", "adresse", "alle", "auch", "bei", "damit", "dann", "dass", "dem", "den",
    "der", "des", "die", "dies", "diese", "durch", "eine", "einem", "einen",
    "einer", "eines", "einstellungen", "für", "hat", "hier", "im", "in", "ist",
    "image", "kann", "können", "link", "mit", "muss", "müssen", "nach", "nbsp", "nicht", "oder", "sich",
    "quelle", "sie", "sind", "tabelle", "und", "unter", "von", "wird", "werden", "wie", "zeile", "zu", "zur",
}


def extract_local_keyphrases(evidence_units: Iterable[str]) -> list[str]:
    """Derive stable lexical bridge terms without one model call per passage."""
    phrases: list[str] = []
    for evidence in evidence_units:
        text = str(evidence)
        phrases.extend(match.group(1).strip() for match in re.finditer(r"\[\[([^\]]+)\]\]", text))
        phrases.extend(match.group(1).strip() for match in re.finditer(r"\*([^*]+)\*", text))
        tokens = [token.casefold() for token in _TERM.findall(text)]
        useful = []
        for token in tokens:
            if token != token.strip("_"):
                continue
            if len(token) < 4 or token in _STOPWORDS or token.isdigit():
                continue
            useful.append(token)
        phrases.extend(useful)
        phrases.extend(
            f"{left} {right}"
            for left, right in zip(useful, useful[1:])
            if left != right
        )
    unique: list[str] = []
    seen: set[str] = set()
    for phrase in phrases:
        normalized = _normalize_keyphrase(phrase)
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(phrase)
        if len(unique) >= 32:
            break
    return unique


def select_candidate_pairs(
    keyphrases_by_passage: Mapping[str, Iterable[Any]],
    *,
    max_passages_per_keyphrase: int,
    max_candidate_neighbors: int,
    max_candidate_relationships: int,
) -> list[tuple[str, str, tuple[str, ...]]]:
    """Bound multi-hop candidates through an inverted keyphrase index."""
    if max_passages_per_keyphrase < 2:
        raise ValueError("max_passages_per_keyphrase muss mindestens 2 sein")
    if max_candidate_neighbors < 1:
        raise ValueError("max_candidate_neighbors muss mindestens 1 sein")
    if max_candidate_relationships < 1:
        raise ValueError("max_candidate_relationships muss mindestens 1 sein")

    postings: dict[str, set[str]] = {}
    display_terms: dict[str, str] = {}
    for passage_id, values in keyphrases_by_passage.items():
        for value in values or []:
            normalized = _normalize_keyphrase(value)
            if normalized:
                postings.setdefault(normalized, set()).add(passage_id)
                display_terms.setdefault(normalized, str(value).strip())

    pairs: dict[tuple[str, str], set[str]] = {}
    neighbor_counts = {passage_id: 0 for passage_id in keyphrases_by_passage}
    for phrase, passage_ids in sorted(
        postings.items(),
        key=lambda item: hashlib.sha256(item[0].encode("utf-8")).hexdigest(),
    ):
        if len(pairs) >= max_candidate_relationships:
            break
        ordered_ids = sorted(passage_ids)
        if len(ordered_ids) < 2 or len(ordered_ids) > max_passages_per_keyphrase:
            continue
        for left_position, left_id in enumerate(ordered_ids):
            for right_id in ordered_ids[left_position + 1 :]:
                if len(pairs) >= max_candidate_relationships:
                    break
                pair = (left_id, right_id)
                if pair in pairs:
                    pairs[pair].add(phrase)
                    continue
                if neighbor_counts[left_id] >= max_candidate_neighbors:
                    break
                if neighbor_counts[right_id] >= max_candidate_neighbors:
                    continue
                pairs[pair] = set()
                neighbor_counts[left_id] += 1
                neighbor_counts[right_id] += 1
                pairs[pair].add(phrase)

    return [
        (
            left_id,
            right_id,
            tuple(display_terms[phrase] for phrase in sorted(phrases)),
        )
        for (left_id, right_id), phrases in sorted(pairs.items())
    ]


def add_candidate_relationships(
    graph: Any,
    dependencies: Mapping[str, Any],
    settings: GenerationSettings,
) -> int:
    """Add bounded exact-keyphrase links after the LLM extraction step."""
    nodes_by_passage_id = {
        str(node.properties.get("passage_id")): node
        for node in graph.nodes
        if node.properties.get("passage_id")
    }
    pairs = select_candidate_pairs(
        {
            passage_id: node.properties.get("keyphrases") or []
            for passage_id, node in nodes_by_passage_id.items()
        },
        max_passages_per_keyphrase=settings.max_passages_per_keyphrase,
        max_candidate_neighbors=settings.max_candidate_neighbors,
        max_candidate_relationships=settings.max_candidate_relationships,
    )
    relationship_class = dependencies["Relationship"]
    for left_id, right_id, phrases in pairs:
        graph.relationships.append(
            relationship_class(
                source=nodes_by_passage_id[left_id],
                target=nodes_by_passage_id[right_id],
                type="keyphrases_overlap",
                properties={
                    "keyphrases_overlap_score": float(len(phrases)),
                    "overlapped_items": [(phrase, phrase) for phrase in phrases],
                },
            )
        )
    return len(pairs)


def find_candidate_chains(
    pairs: Iterable[tuple[str, str, tuple[str, ...]]],
    *,
    hop_count: int,
    max_chains: int,
    max_chains_per_start_node: int,
    seed: int | None = None,
) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Komponiert einfache Ketten der Laenge hop_count aus den vorhandenen Paar-Kanten.

    Jede Kante aus pairs (z.B. das Ergebnis von select_candidate_pairs) wird als
    ungerichtete Adjazenz behandelt. Ketten sind einfache Pfade ohne Knotenwieder-
    holung, dedupliziert ueber die beteiligte Knotenmenge, damit A-B-C und C-B-A
    nicht doppelt zaehlen. Die Kappung pro Startknoten und insgesamt haelt die
    Suche selbst auf einem dichteren Graphen begrenzt, ohne neue Abhaengigkeiten.

    Ohne seed werden die Startknoten sortiert abgearbeitet (deterministisch,
    bisheriges Verhalten). Mit seed wird ihre Reihenfolge gemischt, damit
    Nachgenerierungsrunden andere Ketten erreichen als die erste Runde.
    """
    if hop_count < 2:
        raise ValueError("hop_count muss fuer Kettenbildung mindestens 2 sein")
    if max_chains < 1 or max_chains_per_start_node < 1:
        raise ValueError(
            "max_chains und max_chains_per_start_node muessen mindestens 1 sein"
        )

    adjacency: dict[str, list[tuple[str, str]]] = {}
    for left_id, right_id, phrases in pairs:
        phrase = phrases[0] if phrases else ""
        adjacency.setdefault(left_id, []).append((right_id, phrase))
        adjacency.setdefault(right_id, []).append((left_id, phrase))

    seen_node_sets: set[frozenset[str]] = set()
    chains: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    start_ids = sorted(adjacency)
    if seed is not None:
        random.Random(seed).shuffle(start_ids)
    for start_id in start_ids:
        if len(chains) >= max_chains:
            break
        produced = 0
        stack: list[tuple[tuple[str, ...], tuple[str, ...]]] = [((start_id,), ())]
        while stack and produced < max_chains_per_start_node and len(chains) < max_chains:
            node_ids, edge_phrases = stack.pop()
            if len(node_ids) == hop_count:
                node_set = frozenset(node_ids)
                if node_set not in seen_node_sets:
                    seen_node_sets.add(node_set)
                    chains.append((node_ids, edge_phrases))
                    produced += 1
                continue
            for neighbor_id, phrase in adjacency[node_ids[-1]]:
                if neighbor_id in node_ids:
                    continue
                stack.append((node_ids + (neighbor_id,), edge_phrases + (phrase,)))

    return chains


def _normalize_keyphrase(value: Any) -> str:
    text = str(value).casefold().strip()
    text = re.sub(r"[^\wäöüß]+", " ", text, flags=re.IGNORECASE)
    return " ".join(text.split())


def save_dataframe(dataframe: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix == ".csv":
        dataframe.to_csv(output_path, index=False)
    elif suffix == ".json":
        dataframe.to_json(output_path, orient="records", force_ascii=False, indent=2)
    elif suffix == ".jsonl":
        dataframe.to_json(output_path, orient="records", force_ascii=False, lines=True)
    else:
        raise ValueError(f"Nicht unterstütztes Ausgabeformat: {suffix}")


def create_synthesizers_by_hop(
    dependencies: dict[str, Any],
    generator_llm: Any,
    settings: GenerationSettings,
) -> dict[int, Any]:
    """Ein Synthesizer je Hop-Zahl mit hop_weight > 0."""

    synthesizers: dict[int, Any] = {}

    if settings.hop_weights.get(1, 0.0) > 0:
        single_hop_class = dependencies["SingleHopSpecificQuerySynthesizer"]
        synthesizers[1] = single_hop_class(
            llm=generator_llm,
            property_name="keyphrases",
        )

    if settings.hop_weights.get(2, 0.0) > 0:
        multi_hop_class = dependencies["IdAwareMultiHopSpecificQuerySynthesizer"]
        synthesizers[2] = multi_hop_class(
            llm=generator_llm,
            property_name="keyphrases",
            relation_type="keyphrases_overlap",
            relation_overlap_property="overlapped_items",
        )

    chain_class = dependencies["IdAwareChainMultiHopQuerySynthesizer"]
    for hop_count in (3, 4):
        if settings.hop_weights.get(hop_count, 0.0) <= 0:
            continue
        synthesizers[hop_count] = chain_class(
            llm=generator_llm,
            property_name="keyphrases",
            relation_type="keyphrases_overlap",
            relation_overlap_property="overlapped_items",
            hop_count=hop_count,
            max_candidate_chains=settings.max_candidate_chains,
            max_chains_per_start_node=settings.max_chains_per_start_node,
        )
    return synthesizers


def create_query_distribution(
    dependencies: dict[str, Any],
    generator_llm: Any,
    settings: GenerationSettings,
) -> list[tuple[Any, float]]:
    """Create the configured mix of 1- bis 4-Hop-Synthesizern nach hop_weights."""

    synthesizers = create_synthesizers_by_hop(dependencies, generator_llm, settings)
    return [
        (synthesizer, settings.hop_weights[hop_count])
        for hop_count, synthesizer in synthesizers.items()
    ]


def compute_hop_quotas(
    testset_size: int,
    hop_weights: Mapping[int, float],
) -> dict[int, int]:
    """Verteilt testset_size nach hop_weights (Methode des groessten Rests).

    Bei gleichem Rest bekommt der schwerere Hop den zusaetzlichen Platz.
    """
    if testset_size < 0:
        raise ValueError("testset_size darf nicht negativ sein")
    active = {int(hop): float(weight) for hop, weight in hop_weights.items() if weight > 0}
    if not active:
        raise ValueError("Mindestens ein hop_weight muss groesser als 0 sein.")
    total_weight = sum(active.values())
    exact = {hop: testset_size * weight / total_weight for hop, weight in active.items()}
    quotas = {hop: math.floor(value) for hop, value in exact.items()}
    remainder = testset_size - sum(quotas.values())
    by_remainder = sorted(active, key=lambda hop: (-(exact[hop] - quotas[hop]), -hop))
    for hop in by_remainder[:remainder]:
        quotas[hop] += 1
    return dict(sorted(quotas.items()))


def initial_candidate_counts(
    quotas: Mapping[int, int],
    oversample_factors: Mapping[int, float],
    default_factor: float,
) -> dict[int, int]:
    """Kandidatenzahl je Hop fuer die erste Runde: Quote mal Oversample-Faktor."""
    return {
        hop: math.ceil(quota * oversample_factors.get(hop, default_factor))
        for hop, quota in quotas.items()
        if quota > 0
    }


def plan_refill_counts(
    quotas: Mapping[int, int],
    valid_counts: Mapping[int, int],
    attempted_counts: Mapping[int, int],
    *,
    safety_factor: float,
    min_acceptance_rate: float,
    max_candidates_per_hop: int,
) -> dict[int, int]:
    """Kandidatenzahl je Hop fuer eine Nachgenerierungsrunde.

    Nur Hops unter ihrer Quote bekommen neue Kandidaten. Die Menge ergibt sich
    aus dem Defizit geteilt durch die bisher beobachtete Akzeptanzrate dieses
    Hops (nach unten durch min_acceptance_rate begrenzt), mal safety_factor,
    gekappt auf max_candidates_per_hop.
    """
    if min_acceptance_rate <= 0:
        raise ValueError("min_acceptance_rate muss groesser als 0 sein")
    plan: dict[int, int] = {}
    for hop, quota in quotas.items():
        valid = valid_counts.get(hop, 0)
        deficit = quota - valid
        if deficit <= 0:
            continue
        attempted = attempted_counts.get(hop, 0)
        rate = valid / attempted if attempted else 1.0
        rate = max(rate, min_acceptance_rate)
        count = math.ceil(deficit / rate * safety_factor)
        plan[hop] = max(1, min(count, max_candidates_per_hop))
    return plan


def interleave_by_hop(groups: Mapping[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Mischt die Hop-Gruppen so, dass jedes Praefix ihre Anteile moeglichst trifft.

    Benchmarks lesen oft nur die ersten N Fragen; ohne diese Anordnung waere
    ein Praefix wieder nach Hop-Zahl verzerrt.
    """
    keyed: list[tuple[float, int, int, dict[str, Any]]] = []
    for hop, items in groups.items():
        count = len(items)
        for index, record in enumerate(items):
            keyed.append(((index + 0.5) / count, -int(hop), index, record))
    keyed.sort(key=lambda item: item[:3])
    return [record for *_, record in keyed]


def select_stratified(
    pool: Iterable[dict[str, Any]],
    quotas: Mapping[int, int],
    testset_size: int,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """Waehlt testset_size Fragen nach Hop-Quoten aus dem gueltigen Pool.

    Innerhalb eines Hops wird per seed zufaellig gezogen. Bleibt ein Hop unter
    seiner Quote, werden die freien Plaetze vom schwersten Hop abwaerts
    aufgefuellt (HARD_FIRST_HOP_ORDER).
    """
    rng = random.Random(seed)
    by_hop: dict[int, list[dict[str, Any]]] = {}
    for record in pool:
        by_hop.setdefault(int(record["hop_count"]), []).append(record)
    for hop in sorted(by_hop):
        rng.shuffle(by_hop[hop])

    selected = {hop: items[: quotas.get(hop, 0)] for hop, items in by_hop.items()}
    leftovers = {hop: items[quotas.get(hop, 0):] for hop, items in by_hop.items()}
    missing = testset_size - sum(len(items) for items in selected.values())
    fill_order = list(HARD_FIRST_HOP_ORDER) + sorted(
        (hop for hop in leftovers if hop not in HARD_FIRST_HOP_ORDER), reverse=True
    )
    for hop in fill_order:
        if missing <= 0:
            break
        extra = leftovers.get(hop, [])[:missing]
        selected.setdefault(hop, []).extend(extra)
        missing -= len(extra)
    return interleave_by_hop({hop: items for hop, items in selected.items() if items})


def candidate_hop_count(row: Mapping[str, Any]) -> int:
    """Hop-Zahl eines Roh-Kandidaten aus seinen Kontext-IDs bzw. Kontexten."""
    for key in ("reference_context_ids", "reference_contexts"):
        values = _as_list(row.get(key))
        if values:
            return len(values)
    return 0


def _format_hop_counts(counts: Mapping[int, int]) -> str:
    return ", ".join(f"{hop}-Hop: {counts[hop]}" for hop in sorted(counts))


def _generate_candidate_round(
    generator: Any,
    synthesizers_by_hop: Mapping[int, Any],
    request: Mapping[int, int],
    round_index: int,
) -> Any:
    """Eine Ragas-Runde mit genau den angeforderten Hops.

    Ragas teilt per ceil(n * p) auf; einzelne Hops koennen daher einen
    Kandidaten mehr bekommen. Gezaehlt wird spaeter an den tatsaechlichen Zeilen.
    """
    total = sum(request.values())
    distribution: list[tuple[Any, float]] = []
    for hop, count in sorted(request.items()):
        synthesizer = synthesizers_by_hop[hop]
        if hasattr(synthesizer, "chain_seed"):
            # Runde 0 wie bisher sortiert; Nachgenerierung mit gemischten
            # Startknoten, damit neue Ketten statt der schon gekappten kommen.
            synthesizer.chain_seed = None if round_index == 0 else round_index
        distribution.append((synthesizer, count / total))
    testset = generator.generate(testset_size=total, query_distribution=distribution)
    return testset.to_pandas()


def _save_raw_candidates(frames: list[Any], output_path: Path) -> None:
    import pandas as pd

    save_dataframe(pd.concat(frames, ignore_index=True), output_path)


def generate_dataset(settings: GenerationSettings) -> int:

    documents = load_documents(settings.input_path)
    passages = build_passages(
        documents,
        max_words=settings.passage_max_words,
        overlap_words=settings.passage_overlap_words,
    )
    needs_relationships = any(
        settings.hop_weights.get(hop_count, 0.0) > 0 for hop_count in (2, 3, 4)
    )
    if len(passages) < 2 and needs_relationships:
        raise ValueError(
            "Für Mehr-Hop-Fragen werden mindestens zwei kanonische Passagen benötigt."
        )
    write_jsonl(
        (passage.to_record() for passage in passages),
        settings.corpus_output_path,
    )
    print(
        f"Kanonischer Korpus gespeichert: {settings.corpus_output_path.resolve()} "
        f"({len(passages)} Passagen)"
    )
    dependencies = _load_ragas_dependencies(
        sample_generation_attempts=settings.sample_generation_attempts
    )

    client_options: dict[str, Any] = {"api_key": settings.llm_api_key}
    if settings.base_url:
        client_options["base_url"] = settings.base_url
    llm_client = dependencies["OpenAI"](**client_options)

    embedding_client_options = {
        **client_options,
        "api_key": settings.embedding_api_key,
    }
    if settings.embedding_base_url:
        embedding_client_options["base_url"] = settings.embedding_base_url
    embedding_client = dependencies["OpenAI"](**embedding_client_options)

    generator_llm = dependencies["llm_factory"](
        settings.llm_model,
        provider="openai",
        client=llm_client,
        max_tokens=None,
    )
    generator_embeddings = dependencies["OpenAIEmbeddings"](
        client=embedding_client,
        model=settings.embedding_model,
    )

    graph = build_knowledge_graph(passages, dependencies)
    print(
        f"Baue lokalen Kandidatengraphen aus {len(documents)} Dokument(en) mit "
        f"{len(passages)} stabilen Passagen ..."
    )
    relationship_count = add_candidate_relationships(graph, dependencies, settings)
    print(
        f"Knowledge Graph: {len(graph.nodes)} Knoten, "
        f"{relationship_count} begrenzte Basis-Beziehungen "
        "(Grundlage für 2-, 3- und 4-Hop-Ketten)."
    )
    if needs_relationships and not relationship_count:
        raise ValueError(
            "Keine geeigneten Abschnittspaare für Mehr-Hop-Fragen gefunden. "
            "Erhöhe die Zahl der extrahierten Schlüsselbegriffe oder lockere "
            "die Begrenzung pro Schlüsselbegriff."
        )

    if settings.knowledge_graph_path:
        settings.knowledge_graph_path.parent.mkdir(parents=True, exist_ok=True)
        graph.save(str(settings.knowledge_graph_path))
        print(f"Knowledge Graph gespeichert: {settings.knowledge_graph_path.resolve()}")

    synthesizers_by_hop = create_synthesizers_by_hop(
        dependencies,
        generator_llm,
        settings,
    )

    language_instruction = (
        "Generate every user question and every reference answer exclusively in "
        f"{settings.language}. Preserve established technical terms and proper names. "
        "For a single-context sample, ask a direct factual question answerable from "
        "that one context alone. For a multi-context sample, create a "
        "bridge or comparison question that strictly requires facts from every one "
        "of the provided contexts; no proper subset of them may already be "
        "sufficient. Keep any bridge entity implicit whenever possible and return a "
        "concise, unambiguous reference answer."
    )
    generator = dependencies["TestsetGenerator"](
        llm=generator_llm,
        embedding_model=generator_embeddings,
        knowledge_graph=graph,
        persona_list=_create_personas(dependencies["Persona"]),
        llm_context=language_instruction,
    )

    quotas = compute_hop_quotas(settings.testset_size, settings.hop_weights)
    print(f"Zielquoten: {_format_hop_counts(quotas)}")

    verifier = OpenAIEvidenceVerifier(
        llm_client,
        settings.llm_model,
        max_attempts=settings.evidence_validation_attempts,
    )
    pool: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    raw_frames: list[Any] = []
    attempted: Counter[int] = Counter()
    seen_question_ids: set[str] = set()
    pair_counts: dict[tuple[str, ...], int] = {}
    row_offset = 0

    for round_index in range(settings.max_refill_rounds + 1):
        valid_counts = Counter(int(record["hop_count"]) for record in pool)
        if round_index == 0:
            request = initial_candidate_counts(
                quotas,
                settings.hop_oversample_factors,
                settings.candidate_oversample_factor,
            )
        else:
            request = plan_refill_counts(
                quotas,
                valid_counts,
                attempted,
                safety_factor=settings.refill_safety_factor,
                min_acceptance_rate=settings.refill_min_acceptance_rate,
                max_candidates_per_hop=settings.max_refill_candidates_per_hop,
            )
        request = {
            hop: count
            for hop, count in request.items()
            if count > 0 and hop in synthesizers_by_hop
        }
        if not request:
            break

        label = "Erste Runde" if round_index == 0 else f"Nachgenerierung {round_index}"
        print(
            f"{label}: erzeuge {sum(request.values())} QA-Kandidaten "
            f"({_format_hop_counts(request)}) ..."
        )
        dataframe = _generate_candidate_round(
            generator, synthesizers_by_hop, request, round_index
        )
        dataframe["generation_round"] = round_index
        raw_frames.append(dataframe)
        _save_raw_candidates(raw_frames, settings.output_path)

        rows = dataframe.to_dict(orient="records")
        round_attempted = Counter(candidate_hop_count(row) for row in rows)
        attempted.update(round_attempted)
        round_questions, round_rejected = build_benchmark_records(
            rows,
            passages,
            verifier,
            require_distinct_source_documents=(
                settings.require_distinct_source_documents
            ),
            max_questions_per_passage_pair=(
                settings.max_questions_per_passage_pair
            ),
            seen_question_ids=seen_question_ids,
            pair_counts=pair_counts,
            row_offset=row_offset,
        )
        row_offset += len(rows)
        for record in (*round_questions, *round_rejected):
            record["generation_round"] = round_index
        pool.extend(round_questions)
        rejected.extend(round_rejected)
        if settings.pool_output_path:
            write_jsonl(pool, settings.pool_output_path)
        write_jsonl(rejected, settings.rejections_output_path)

        round_valid = Counter(int(record["hop_count"]) for record in round_questions)
        pool_valid = Counter(int(record["hop_count"]) for record in pool)
        for hop in sorted(quotas):
            tried = round_attempted.get(hop, 0)
            accepted = round_valid.get(hop, 0)
            rate = f"{accepted / tried:.0%}" if tried else "-"
            print(
                f"  {hop}-Hop: {accepted}/{tried} gueltig ({rate}), "
                f"Pool {pool_valid.get(hop, 0)}/{quotas[hop]}"
            )

    print(f"Ragas-Rohdatensatz gespeichert: {settings.output_path.resolve()}")

    questions = select_stratified(
        pool,
        quotas,
        settings.testset_size,
        seed=settings.selection_seed,
    )
    write_jsonl(questions, settings.questions_output_path)
    selected_counts = Counter(int(record["hop_count"]) for record in questions)
    pool_counts = Counter(int(record["hop_count"]) for record in pool)
    print(
        f"Validierte Fragen: {len(questions)} ausgewaehlt "
        f"({_format_hop_counts(selected_counts)}); "
        f"Pool: {len(pool)}; verworfen: {len(rejected)}.\n"
        f"Fragen: {settings.questions_output_path.resolve()}\n"
        + (
            f"Pool: {settings.pool_output_path.resolve()}\n"
            if settings.pool_output_path
            else ""
        )
        + f"Verwerfungen: {settings.rejections_output_path.resolve()}"
    )
    if not questions:
        raise ValueError(
            "Kein QA-Kandidat bestand die strenge Multi-Hop-Evidenzprüfung."
        )
    short_hops = {
        hop: quota
        for hop, quota in quotas.items()
        if pool_counts.get(hop, 0) < quota
    }
    if short_hops:
        print(
            "Warnung: Quote nach "
            f"{settings.max_refill_rounds} Nachgenerierungsrunde(n) nicht erreicht fuer "
            + ", ".join(
                f"{hop}-Hop ({pool_counts.get(hop, 0)}/{quota})"
                for hop, quota in short_hops.items()
            )
            + "; freie Plaetze wurden von schwer nach leicht aufgefuellt.",
            file=sys.stderr,
        )
    if len(questions) < settings.testset_size:
        print(
            f"Warnung: Ziel waren {settings.testset_size} Fragen, aber nur "
            f"{len(questions)} Kandidaten erfüllten alle Qualitätskriterien.",
            file=sys.stderr,
        )
    return len(questions)


def main() -> int:

    input_path = BHB_DOCUMENTS_DIR

    settings = GenerationSettings(
        input_path=input_path,
        output_path=PROGRAM_DIR / "output" / "qa_multihop_raw.csv",
        testset_size=1200,
        language="Deutsch",
        llm_model="gemma4-31b",
        embedding_model="qwen3-embedding-4b",
        llm_api_key="ignored",
        embedding_api_key="ignored",
        base_url="https://your-llm-server.example/v1",
        embedding_base_url=_openai_base_url(
            "https://your-llm-server.example/v1/embeddings"
        ),
        passage_max_words=300,
        passage_overlap_words=0,
        max_passages_per_keyphrase=24,
        max_candidate_neighbors=12,
        max_candidate_relationships=1000,
        hop_weights={1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25},
        max_candidate_chains=300,
        max_chains_per_start_node=8,
        knowledge_graph_path=None,
        corpus_output_path=PROGRAM_DIR / "output" / "corpus.jsonl",
        questions_output_path=PROGRAM_DIR / "output" / "questions.jsonl",
        rejections_output_path=PROGRAM_DIR / "output" / "rejected_candidates.jsonl",
        require_distinct_source_documents=False,
        max_questions_per_passage_pair=3,
        candidate_oversample_factor=2.0,
        evidence_validation_attempts=3,
        sample_generation_attempts=3,
        hop_oversample_factors={1: 1.3, 2: 1.3, 3: 2.2, 4: 4.0},
        max_refill_rounds=2,
        refill_safety_factor=1.2,
        refill_min_acceptance_rate=0.1,
        max_refill_candidates_per_hop=1000,
        selection_seed=42,
        pool_output_path=PROGRAM_DIR / "output" / "questions_pool.jsonl",
    )

    try:
        row_count = generate_dataset(settings)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Fehler: {exc}", file=sys.stderr)
        return 1

    print(f"Fertig: {row_count} Datensätze erzeugt.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
