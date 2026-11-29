from pydantic import BaseModel, Field
from typing import List, Optional, Any, Literal, Tuple
import os
import threading
from pathlib import Path

class Result(BaseModel):
    retrievalRecall: Optional[float] = None,
    duration: float
    duration_retrieval: float
    duration_generator: float
    em: float
    f1: float
    recall: float
    precision: float
    prompt_tokens: float
    completion_tokens: float
    total_tokens: float


class AggregateResult(Result):
    llm_judge_accuracy: float = 0.0
    llm_judge_correct: int = 0
    llm_judge_incorrect: int = 0

class OntologyChannelSummary(BaseModel):
    """Warum der Ontologiekanal gewirkt hat oder nicht.

    Ein Nullergebnis hat drei Ursachen, die sich ohne diese Zahlen nicht
    trennen lassen: Es wurden kaum Assertions zugelassen, ihre Chunks haben im
    Kandidatenbudget nichts verdraengt, oder sie haben verdraengt und waren
    gleichwertig. `questions_with_injection` unterscheidet die ersten beiden
    Faelle vom dritten."""

    questions_with_channel: int = 0
    questions_with_injection: int = 0
    assertions_loaded: float = 0.0
    assertions_admitted: float = 0.0
    rejected_unverified: float = 0.0
    rejected_validation: float = 0.0
    rejected_predicate: float = 0.0
    chunk_candidates: float = 0.0
    chunks_injected: float = 0.0
    native_candidates: float = 0.0
    ontology_overlap_candidates: float = 0.0
    ontology_novel_candidates: float = 0.0
    ontology_candidates_appended: float = 0.0
    final_ontology_selected: float = 0.0
    paths_evaluated: float = 0.0
    rejected_direction: float = 0.0
    rejected_type: float = 0.0
    questions_with_seed_injection: int = 0
    native_relation_hits: float = 0.0
    typed_queries: float = 0.0
    typed_relation_hits: float = 0.0
    typed_relation_overlap: float = 0.0
    typed_relation_novel: float = 0.0
    ontology_seed_candidates: float = 0.0
    ontology_seed_nodes: float = 0.0
    ontology_seed_mass_fraction: float = 0.0
    fallback_reasons: dict = Field(default_factory=dict)


class PriorChannelSummary(BaseModel):
    """Warum der Ontologie-Prior gewirkt hat oder nicht.

    Der Kanal hat zwei Teile mit ganz verschiedener Reichweite, und ein
    Gesamtmittelwert verwischt genau das. Die Pfadexpansion erreicht
    Entitaeten, die die ANN-Suche nicht hatte - sie greift aber nur, wenn ein
    Anker geerdet werden konnte *und* die Kette vollstaendig durchlaeuft. Der
    Typbonus sortiert bereits gefundene Kandidaten um und greift schon, sobald
    das Modell irgendeinen Schritt vorhergesagt hat. `questions_with_path`
    gegen `questions_with_type_boost_only` trennt beide Faelle, und die drei
    Anker-Zaehler sagen, woran die uebrigen Fragen scheitern.

    `path_entities` zaehlt nur die berichteten Pfade (der Retriever deckelt
    sie) und ist damit eine Untergrenze."""

    questions: int = 0
    question_types: dict = Field(default_factory=dict)
    questions_with_steps: int = 0
    questions_with_grounded_anchor: int = 0
    questions_with_path: int = 0
    questions_with_type_boost_only: int = 0
    proposed_anchors: float = 0.0
    grounded_anchors: float = 0.0
    anchors_dropped_unknown_name: float = 0.0
    anchors_dropped_type_mismatch: float = 0.0
    steps: float = 0.0
    completed_paths: float = 0.0
    path_entities: float = 0.0
    type_boosted_entities: float = 0.0
    type_boosted_relations: float = 0.0
    step_predicates: dict = Field(default_factory=dict)
    expansion_errors: dict = Field(default_factory=dict)
    # Woran der Walk stirbt, gemittelt ueber die Fragen mit Schritten - bei
    # Fragen ohne Schritte laeuft er gar nicht und wuerde den Mittelwert
    # verwaessern. `depth_reached` sagt, wie viele Ketten ueberhaupt einen
    # ersten Hop schaffen: nur die haben ein Praefix, das ein Teilpfad retten
    # koennte. `reachable_if_flipped` misst die Richtungslockerung vorab.
    walk_questions: int = 0
    depth_reached: dict = Field(default_factory=dict)
    rejected_predicate: float = 0.0
    rejected_target_type: float = 0.0
    rejected_cycle: float = 0.0
    dropped_by_beam: float = 0.0
    reachable_if_flipped: float = 0.0
    questions_reachable_if_flipped: int = 0


class AnswerTypeChannelSummary(BaseModel):
    """Aggregated ATFA gate, filtering, selection, and cost diagnostics."""

    questions: int = 0
    questions_enabled: int = 0
    questions_gate_admitted: int = 0
    questions_filter_enabled: int = 0
    questions_filter_applied: int = 0
    questions_selection_applied: int = 0
    questions_types_rendered: int = 0
    questions_context_changed: int = 0
    answer_forms: dict = Field(default_factory=dict)
    target_types: dict = Field(default_factory=dict)
    fallback_reasons: dict = Field(default_factory=dict)
    candidate_count: float = 0.0
    typed_candidate_count: float = 0.0
    compatible_candidate_count: float = 0.0
    typed_coverage: float = 0.0
    selectivity: float = 0.0
    information_bits: float = 0.0
    promoted_entities: float = 0.0
    promoted_relations: float = 0.0
    promoted_paths: float = 0.0
    filtered_entities: float = 0.0
    filtered_relations: float = 0.0
    filtered_paths: float = 0.0
    filter_reasons: dict = Field(default_factory=dict)
    filter_warnings: dict = Field(default_factory=dict)
    prediction_latency_ms: float = 0.0
    type_lookup_latency_ms: float = 0.0
    prediction_calls: float = 0.0
    prediction_input_tokens: float = 0.0
    prediction_output_tokens: float = 0.0
    prediction_total_tokens: float = 0.0


class EvaluationResult(Result):
    question_index: Optional[int]
    type: str
    question: str
    ground_truth: str
    answer: Optional[str] = None
    llm_judge_opinion: Optional[str] = None
    llm_judge_normalized: Optional[int] = Field(default=None, ge=0, le=1)
    gold_titles: List[str] = Field(default_factory=list)
    retrieved_titles: List[str] = Field(default_factory=list)
    # Diagnose des Ontologiekanals, None fuer alle anderen Backends.
    ontology: Optional[dict] = None
    prior: Optional[dict] = None
    answer_type: Optional[dict] = None
    # Diagnose der ontologiegefuehrten Kantengewichtung. `applied=false`
    # mit `fallback_reason` trennt "kein Effekt" von "gar nicht
    # gelaufen" - ohne das ist eine Nullwirkung nicht interpretierbar.
    signature_weights: Optional[dict] = None
    retrieval_diagnostics: Optional[dict] = None

class Usage(BaseModel):
    completion_tokens: int
    prompt_tokens: int
    total_tokens: int

class TimeUsage(BaseModel):
    retrieval_time: float
    generator_time: float
    total_time: float

class HybridRagResult(BaseModel):
    timeUsage: TimeUsage
    fetchedTitles: List[str]
    answer: Optional[str] = "Error"
    tokenUsage: Usage
    ontology: Optional[dict] = None
    prior: Optional[dict] = None
    answer_type: Optional[dict] = None
    # Diagnose der ontologiegefuehrten Kantengewichtung. `applied=false`
    # mit `fallback_reason` trennt "kein Effekt" von "gar nicht
    # gelaufen" - ohne das ist eine Nullwirkung nicht interpretierbar.
    signature_weights: Optional[dict] = None
    retrieval_diagnostics: Optional[dict] = None


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def average_results(results: list["EvaluationResult"]) -> "AggregateResult":
    opinions = [
        (item.llm_judge_opinion or "").strip().casefold() for item in results
    ]
    correct = opinions.count("yes")
    incorrect = opinions.count("no")
    judged = correct + incorrect
    return AggregateResult(
        retrievalRecall=_mean([item.retrievalRecall or 0.0 for item in results]),
        duration=_mean([item.duration for item in results]),
        duration_retrieval=_mean([item.duration_retrieval for item in results]),
        duration_generator=_mean([item.duration_generator for item in results]),
        em=_mean([item.em for item in results]),
        f1=_mean([item.f1 for item in results]),
        recall=_mean([item.recall for item in results]),
        precision=_mean([item.precision for item in results]),
        prompt_tokens=_mean([item.prompt_tokens for item in results]),
        completion_tokens=_mean([item.completion_tokens for item in results]),
        total_tokens=_mean([item.total_tokens for item in results]),
        llm_judge_accuracy=correct / judged if judged else 0.0,
        llm_judge_correct=correct,
        llm_judge_incorrect=incorrect,
    )


def summarize_ontology(
    results: list["EvaluationResult"],
) -> Optional["OntologyChannelSummary"]:
    """Mittelt die Kanaldiagnose ueber die Fragen, bei denen er aktiv war.

    Gibt None zurueck, wenn kein Ergebnis eine Diagnose traegt - dann lief ein
    Backend ohne Ontologiekanal und das Feld bleibt aus der Datei heraus."""
    active = [
        item.ontology
        for item in results
        if isinstance(item.ontology, dict) and item.ontology.get("enabled")
    ]
    if not active:
        return None
    reasons: dict = {}
    for item in active:
        reason = item.get("fallback_reason") or "-"
        reasons[reason] = reasons.get(reason, 0) + 1
    field = lambda name: _mean([float(item.get(name, 0) or 0) for item in active])
    return OntologyChannelSummary(
        questions_with_channel=len(active),
        questions_with_injection=sum(
            1 for item in active if (item.get("chunks_injected") or 0) > 0
        ),
        assertions_loaded=field("assertions_loaded"),
        assertions_admitted=field("assertions_admitted"),
        rejected_unverified=field("rejected_unverified"),
        rejected_validation=field("rejected_validation"),
        rejected_predicate=field("rejected_predicate"),
        chunk_candidates=field("chunk_candidates"),
        chunks_injected=field("chunks_injected"),
        native_candidates=field("native_candidates"),
        ontology_overlap_candidates=field("ontology_overlap_candidates"),
        ontology_novel_candidates=field("ontology_novel_candidates"),
        ontology_candidates_appended=field("ontology_candidates_appended"),
        final_ontology_selected=field("final_ontology_selected"),
        paths_evaluated=field("paths_evaluated"),
        rejected_direction=field("rejected_direction"),
        rejected_type=field("rejected_type"),
        questions_with_seed_injection=sum(
            1 for item in active if (item.get("ontology_seed_nodes") or 0) > 0
        ),
        native_relation_hits=field("native_relation_hits"),
        typed_queries=field("typed_queries"),
        typed_relation_hits=field("typed_relation_hits"),
        typed_relation_overlap=field("typed_relation_overlap"),
        typed_relation_novel=field("typed_relation_novel"),
        ontology_seed_candidates=field("ontology_seed_candidates"),
        ontology_seed_nodes=field("ontology_seed_nodes"),
        ontology_seed_mass_fraction=field("ontology_seed_mass_fraction"),
        fallback_reasons=dict(sorted(reasons.items())),
    )


def summarize_prior(
    results: list["EvaluationResult"],
) -> Optional["PriorChannelSummary"]:
    """Mittelt die Priordiagnose ueber alle Fragen, die eine tragen.

    Gibt None zurueck, wenn kein Ergebnis eine Diagnose traegt - dann lief ein
    Backend ohne Priorkanal und das Feld bleibt aus der Datei heraus.
    Gemittelt wird ueber alle Fragen mit Diagnose, nicht nur ueber die mit
    Pfad: die Fragen ohne Pfad sind das Ergebnis, nicht der Ausschuss."""
    active = [item.prior for item in results if isinstance(item.prior, dict)]
    if not active:
        return None

    def _count(values: list) -> dict:
        counted: dict = {}
        for value in values:
            counted[value] = counted.get(value, 0) + 1
        return dict(sorted(counted.items()))

    def _number(item: dict, name: str) -> float:
        return float(item.get(name) or 0)

    field = lambda name: _mean([_number(item, name) for item in active])
    paths_of = lambda item: item.get("paths") or []
    steps_of = lambda item: item.get("steps") or []
    # Der Walk laeuft nur mit geerdetem Anker und mindestens einem Schritt.
    # Ueber alle Fragen gemittelt wuerden die Gate-Zaehler sonst von den
    # Fragen verduennt, in denen der Walk nie gestartet ist.
    walked = [
        item for item in active if steps_of(item) and item.get("anchors")
    ]
    boosted = lambda item: (
        _number(item, "type_boosted_entity_count")
        + _number(item, "type_boosted_relation_count")
    )
    return PriorChannelSummary(
        questions=len(active),
        question_types=_count(
            [item.get("question_type") or "-" for item in active]
        ),
        questions_with_steps=sum(1 for item in active if steps_of(item)),
        questions_with_grounded_anchor=sum(
            1 for item in active if item.get("anchors")
        ),
        questions_with_path=sum(
            1 for item in active if _number(item, "completed_path_count") > 0
        ),
        questions_with_type_boost_only=sum(
            1
            for item in active
            if _number(item, "completed_path_count") == 0 and boosted(item) > 0
        ),
        proposed_anchors=field("proposed_anchor_count"),
        grounded_anchors=_mean(
            [float(len(item.get("anchors") or [])) for item in active]
        ),
        anchors_dropped_unknown_name=field("anchors_dropped_unknown_name"),
        anchors_dropped_type_mismatch=field("anchors_dropped_type_mismatch"),
        steps=_mean([float(len(steps_of(item))) for item in active]),
        completed_paths=field("completed_path_count"),
        path_entities=_mean(
            [
                float(
                    len(
                        {
                            entity_id
                            for path in paths_of(item)
                            for entity_id in (path.get("entity_ids") or [])
                        }
                    )
                )
                for item in active
            ]
        ),
        type_boosted_entities=field("type_boosted_entity_count"),
        type_boosted_relations=field("type_boosted_relation_count"),
        step_predicates=_count(
            [
                f"{step.get('predicate')} {step.get('direction')}"
                for item in active
                for step in steps_of(item)
            ]
        ),
        expansion_errors=_count(
            [
                item["expansion_error"]
                for item in active
                if item.get("expansion_error")
            ]
        ),
        walk_questions=len(walked),
        depth_reached=_count(
            [int(_number(item, "deepest_step_reached")) for item in walked]
        ),
        rejected_predicate=_mean(
            [_number(item, "rejected_predicate") for item in walked]
        ),
        rejected_target_type=_mean(
            [_number(item, "rejected_target_type") for item in walked]
        ),
        rejected_cycle=_mean(
            [_number(item, "rejected_cycle") for item in walked]
        ),
        dropped_by_beam=_mean(
            [_number(item, "dropped_by_beam") for item in walked]
        ),
        reachable_if_flipped=_mean(
            [_number(item, "reachable_if_flipped") for item in walked]
        ),
        questions_reachable_if_flipped=sum(
            1
            for item in walked
            if _number(item, "completed_path_count") == 0
            and _number(item, "reachable_if_flipped") > 0
        ),
    )


def summarize_answer_type(
    results: list["EvaluationResult"],
) -> Optional["AnswerTypeChannelSummary"]:
    active = [
        item.answer_type
        for item in results
        if isinstance(item.answer_type, dict)
    ]
    if not active:
        return None

    def _count(values: list) -> dict:
        counted: dict = {}
        for value in values:
            counted[value] = counted.get(value, 0) + 1
        return dict(sorted(counted.items()))

    def _number(item: dict, name: str) -> float:
        return float(item.get(name) or 0)

    def _nested(item: dict, parent: str, name: str) -> float:
        values = item.get(parent)
        return float(values.get(name) or 0) if isinstance(values, dict) else 0.0

    def _length(item: dict, name: str) -> float:
        values = item.get(name)
        return float(len(values)) if isinstance(values, list) else 0.0

    def _sum_counts(name: str) -> dict:
        counted: dict = {}
        for item in active:
            values = item.get(name)
            if not isinstance(values, dict):
                continue
            for key, value in values.items():
                counted[key] = counted.get(key, 0) + int(value or 0)
        return dict(sorted(counted.items()))

    field = lambda name: _mean([_number(item, name) for item in active])
    nested = lambda parent, name: _mean(
        [_nested(item, parent, name) for item in active]
    )
    predictions = [
        item.get("prediction")
        if isinstance(item.get("prediction"), dict)
        else {}
        for item in active
    ]
    settings = [
        item.get("settings") if isinstance(item.get("settings"), dict) else {}
        for item in active
    ]
    return AnswerTypeChannelSummary(
        questions=len(active),
        questions_enabled=sum(1 for item in settings if item.get("enabled")),
        questions_gate_admitted=sum(
            1 for item in active if item.get("gate_admitted")
        ),
        questions_filter_enabled=sum(
            1 for item in settings if item.get("enable_filtering")
        ),
        questions_filter_applied=sum(
            1 for item in active if item.get("filter_applied")
        ),
        questions_selection_applied=sum(
            1 for item in active if item.get("selection_applied")
        ),
        questions_types_rendered=sum(
            1 for item in active if item.get("types_rendered")
        ),
        questions_context_changed=sum(
            1 for item in active if item.get("context_changed")
        ),
        answer_forms=_count(
            [item.get("answer_form") or "unknown" for item in predictions]
        ),
        target_types=_count(
            [item.get("target_type") or "-" for item in predictions]
        ),
        fallback_reasons=_count(
            [item.get("fallback_reason") or "-" for item in active]
        ),
        candidate_count=field("candidate_count"),
        typed_candidate_count=field("typed_candidate_count"),
        compatible_candidate_count=field("compatible_candidate_count"),
        typed_coverage=field("typed_coverage"),
        selectivity=field("selectivity"),
        information_bits=field("information_bits"),
        promoted_entities=_mean(
            [_length(item, "promoted_entity_ids") for item in active]
        ),
        promoted_relations=_mean(
            [_length(item, "promoted_relation_ids") for item in active]
        ),
        promoted_paths=_mean(
            [_length(item, "promoted_path_ids") for item in active]
        ),
        filtered_entities=_mean(
            [_length(item, "filtered_entity_ids") for item in active]
        ),
        filtered_relations=_mean(
            [_length(item, "filtered_relation_ids") for item in active]
        ),
        filtered_paths=_mean(
            [_length(item, "filtered_path_ids") for item in active]
        ),
        filter_reasons=_sum_counts("filter_reasons"),
        filter_warnings=_count(
            [
                warning
                for item in active
                for warning in (
                    item.get("filter_warnings")
                    if isinstance(item.get("filter_warnings"), list)
                    else []
                )
            ]
        ),
        prediction_latency_ms=field("prediction_latency_ms"),
        type_lookup_latency_ms=field("type_lookup_latency_ms"),
        prediction_calls=nested("prediction_tokens", "calls"),
        prediction_input_tokens=nested("prediction_tokens", "input_tokens"),
        prediction_output_tokens=nested("prediction_tokens", "output_tokens"),
        prediction_total_tokens=nested("prediction_tokens", "total_tokens"),
    )


class BenchmarkResult(BaseModel):
    results: list[EvaluationResult]
    averages: AggregateResult
    # Per question type. Essential on 2WikiMultiHopQA, where
    # `bridge_comparison` questions have 4 gold paragraphs instead of 2 and are
    # therefore capped at 0.5 retrievalRecall at k=2 - the aggregate alone
    # hides that. Harmless (and still informative) on HotpotQA's
    # bridge/comparison split.
    by_type: Optional[dict[str, AggregateResult]] = None
    counts_by_type: Optional[dict[str, int]] = None
    ontology: Optional[OntologyChannelSummary] = None
    prior: Optional[PriorChannelSummary] = None
    answer_type: Optional[AnswerTypeChannelSummary] = None

    @classmethod
    def from_results(
            cls, results: list[EvaluationResult]
    ) -> "BenchmarkResult":
        by_type: dict[str, list[EvaluationResult]] = {}
        for item in results:
            by_type.setdefault(item.type or "unknown", []).append(item)
        return cls(
            results=results,
            averages=average_results(results),
            by_type={
                name: average_results(group)
                for name, group in sorted(by_type.items())
            },
            ontology=summarize_ontology(results),
            prior=summarize_prior(results),
            answer_type=summarize_answer_type(results),
            counts_by_type={
                name: len(group) for name, group in sorted(by_type.items())
            },
        )

    def __str__(self) -> str:
        avg = self.averages

        return (
            "BenchmarkResult(\n"
            f"  results_count={len(self.results)},\n"
            "  averages={\n"
            f"    duration={avg.duration:.4f},\n"
            f"    duration_retrieval={avg.duration_retrieval:.4f},\n"
            f"    duration_generator={avg.duration_generator:.4f},\n"
            f"    em={avg.em:.4f},\n"
            f"    f1={avg.f1:.4f},\n"
            f"    recall={avg.recall:.4f},\n"
            f"    precision={avg.precision:.4f},\n"
            f"    prompt_tokens={avg.prompt_tokens:.2f},\n"
            f"    completion_tokens={avg.completion_tokens:.2f},\n"
            f"    total_tokens={avg.total_tokens:.2f},\n"
            f"    llm_judge_accuracy={avg.llm_judge_accuracy:.4f},\n"
            f"    llm_judge_correct={avg.llm_judge_correct},\n"
            f"    llm_judge_incorrect={avg.llm_judge_incorrect}\n"
            "  }\n"
            + (
                "".join(
                    f"  {name}: n={self.counts_by_type.get(name, 0)}, "
                    f"retrievalRecall={value.retrievalRecall or 0.0:.4f}, "
                    f"em={value.em:.4f}, f1={value.f1:.4f}, "
                    f"llmJudge={value.llm_judge_accuracy:.4f}\n"
                    for name, value in self.by_type.items()
                )
                if self.by_type
                else ""
            )
            + ")"
        )

    def write_json(
            self,
            file_path: str | Path,
            *,
            exclude_none: bool = False,
    ) -> Path:
        output_path = Path(file_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        json_content = self.model_dump_json(
            indent=2,
            exclude_none=exclude_none,
        )

        # Write to a sibling temp file and rename: os.replace is atomic, so a
        # crash or a kill mid-write leaves either the old file or the new one,
        # never a truncated one. The temp name carries the thread id so
        # concurrent sweep cells cannot collide on it.
        temp_path = output_path.with_name(
            f".{output_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        temp_path.write_text(json_content, encoding="utf-8")
        os.replace(temp_path, output_path)

        return output_path.resolve()

EntityType = Literal[
    "PERSON",
    "ORGANIZATION",
    "LOCATION",
    "GPE",  # country, city, state, etc.
    "PRODUCT",
    "EVENT",
    "WORK_OF_ART",
    "LAW",
    "LANGUAGE",
    "NORP",  # nationality, religious, or political group
    "DATE",
    "TIME",
    "MONEY",
    "PERCENT",
    "QUANTITY",
    "ORDINAL",
    "CARDINAL",
    "OTHER",
]


DIRECTION = Literal["outgoing", "incoming"]


class EntityBase(BaseModel):
    entityName: str
    descriptions: List[str] = Field(default_factory=list)
    type: EntityType

    def getKey(self) -> str:
        return f"{self.entityName}_{self.type}"

class EntityRelation(BaseModel):
    description: Optional[str]
    subject: str
    subjectType: EntityType
    predicate: str
    object: str
    objectType: EntityType
    weight: float
    direction: Optional[DIRECTION]


    def toTuple(self) -> tuple[str, str, float]:
        return self.subject, self.object, self.weight

    def toLlmContext (self, nr: Optional[int] = None) -> str:
        if nr:
            response = "\t--- Relation "
        else:
            response = f"\t-- Relation {nr}"
        response += f"({self.subject}, {self.subjectType})"

        response += f"---{self.predicate}---"
        response += f"({self.object}, {self.objectType})\n"
        response += f"\tdescription: {self.description}\n"
        return response

class EntityRef(BaseModel):
    entityName: str
    type: EntityType

    def getKey(self) -> str:
        return f"{self.entityName}_{self.type}"

class RetrievedRelation(EntityRelation):
    relationshipId: str


class Entity(BaseModel):
    relations: List[EntityRelation] = Field(default_factory=list)
    references: List[Any] = Field(default_factory=list)
    descriptions: List[str] = Field(default_factory=list)
    entityName: str
    type: EntityType

class TextEntity(BaseModel):
    entityType: EntityType = Field(description="The entity category. Must be one of the supported EntityType values.")
    name: str = Field(
        description="The exact entity surface form as written in the source text. " "Do not normalize, expand, paraphrase, or include unnecessary articles.")
    description: str = Field( description="A short, source-grounded description that identifies the entity's role " "or context. Do not add facts that are not supported by the source text.", )

    def getKey(self) -> str:
        return f"{self.name}_{self.entityType}"


class TextChunk(BaseModel):
    id: Optional[str] = None
    chunkNr: Optional[int]  = None
    document: Optional[str]  = None
    text: str = ""
    embedding: Optional[List[float]] = None
    meta: Optional[Any] = None




class Retrieval(BaseModel):
    message: Optional[str] = None

    def toLlmContext(self) -> str:
        pass

    def getSomeStats (self):
        pass


class HybridKgRetrieval(Retrieval):
    text: str
    textchunks: List[TextChunk] = Field(default_factory=list)
    context: Optional[str] = None
    # Populated by the benchmark retriever adapters from the Core API
    # response (LightRagRetriever/HippoRagRetriever._to_benchmark_retrieval)
    # - getSomeStats() used to hardcode (0, 0, 0) regardless of what was
    # actually retrieved, so every printed "seedEntities/entities/relations"
    # line was fake.
    seed_entity_count: int = 0
    entity_count: int = 0
    relation_count: int = 0
    # Diagnose des Ontologiekanals der OGR-Adapter. Ein Nullergebnis hat drei
    # moegliche Ursachen - keine Assertions gefunden, Gate hat alles verworfen,
    # oder die Vorschlaege haben im Kandidatenbudget niemanden verdraengt - und
    # ohne diese Trennung ist es nicht interpretierbar. Bleibt None fuer alle
    # anderen Adapter.
    ontology: Optional[dict] = None
    prior: Optional[dict] = None
    answer_type: Optional[dict] = None
    # Diagnose der ontologiegefuehrten Kantengewichtung. `applied=false`
    # mit `fallback_reason` trennt "kein Effekt" von "gar nicht
    # gelaufen" - ohne das ist eine Nullwirkung nicht interpretierbar.
    signature_weights: Optional[dict] = None
    retrieval_diagnostics: Optional[dict] = None

    @staticmethod
    def createEmpty (question: str = "empty"):
        return HybridKgRetrieval(text=question,
                textchunks=[])

    def getSomeStats (self):
        return self.seed_entity_count, self.entity_count, self.relation_count

    def toLlmContext(self) -> str:
        if self.context and self.context.strip():
            return self.context

        context_str = ""
        for idx, chunk in enumerate(self.textchunks):
            context_str += f"Document [{idx + 1}]: {chunk.text}\n"
        return context_str

class HippoRagRetrieval(Retrieval):
    question: str
    seedEntities: List[TextEntity]
    retrievedEntities: List[tuple[float, Entity]]

    def getSomeStats (self):
        numOfSeedEntities = len(self.seedEntities)
        numOfRetrievedEntities = len(self.retrievedEntities)
        numRelations = sum([len(entity.relations) for _, entity in self.retrievedEntities])
        return numOfSeedEntities, numOfRetrievedEntities, numRelations

    def toLlmContext(self) -> str:
        response = ""
        for idx, (score, entity) in enumerate(iterable=self.retrievedEntities, start=1):
            response += f"--- Entity {idx}:\n"
            response += f"Name: {entity.entityName}, Type: {entity.type}\n"
            response += f"Descriptions: \n"
            for descrNr, description in enumerate(iterable=entity.descriptions, start=1):
                response += f"\t {descrNr})\t {description}\n"
            response += f"Relations: \n"
            for nr, relation in enumerate(iterable=entity.relations, start=1):
                relation: EntityRelation = relation
                response += relation.toLlmContext(nr=nr)
            response += "\n"
        return response


class Retriever:
    def retrieve(
            self,
            question: str,
    ) -> Retrieval:
        pass
