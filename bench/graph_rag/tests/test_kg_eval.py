import unittest
from unittest.mock import patch

from graphRagObjects import (
    BenchmarkResult,
    EvaluationResult,
    HybridRagResult,
    TimeUsage,
    Usage,
)
from KgEval import (
    HybridRunner,
    compute_retrieval_recall,
    config_with_prompt_mode,
)


class RetrievalRecallTest(unittest.TestCase):
    def test_duplicate_retrieved_title_counts_once(self):
        recall, gold_titles, retrieved_titles = compute_retrieval_recall(
            ["Gold A", "Gold B"], ["Gold A", "Gold A"]
        )

        self.assertEqual(recall, 0.5)
        self.assertEqual(gold_titles, ["Gold A", "Gold B"])
        self.assertEqual(retrieved_titles, ["Gold A"])

    def test_runner_persists_unique_titles(self):
        generated = HybridRagResult(
            timeUsage=TimeUsage(
                retrieval_time=0.2,
                generator_time=0.1,
                total_time=0.3,
            ),
            fetchedTitles=["Gold B", "Gold A", "Gold A"],
            answer="yes",
            tokenUsage=Usage(
                completion_tokens=1,
                prompt_tokens=10,
                total_tokens=11,
            ),
        )
        row = {
            "question": "Question?",
            "answer": "yes",
            "type": "bridge",
            "supporting_facts": {"title": ["Gold A", "Gold B"]},
        }

        with patch("KgEval.generateAnswerHybrid", return_value=generated), patch(
            "KgEval.llm_as_judge", return_value="yes"
        ):
            result = HybridRunner(retriever=object()).run(
                row=row,
                model="model",
                index=7,
                k=3,
            )

        self.assertEqual(result.retrievalRecall, 1.0)
        self.assertEqual(result.gold_titles, ["Gold A", "Gold B"])
        self.assertEqual(result.retrieved_titles, ["Gold B", "Gold A"])
        self.assertEqual(result.llm_judge_opinion, "yes")
        self.assertEqual(result.llm_judge_normalized, 1)

    def test_runner_forwards_vector_prompt_mode(self):
        generated = HybridRagResult(
            timeUsage=TimeUsage(
                retrieval_time=0.2,
                generator_time=0.1,
                total_time=0.3,
            ),
            fetchedTitles=["Gold A"],
            answer="yes",
            tokenUsage=Usage(
                completion_tokens=1,
                prompt_tokens=10,
                total_tokens=11,
            ),
        )
        row = {
            "question": "Question?",
            "answer": "yes",
            "type": "bridge",
            "supporting_facts": {"title": ["Gold A"]},
        }

        with patch(
            "KgEval.generateAnswerHybrid", return_value=generated
        ) as generate, patch("KgEval.llm_as_judge", return_value="yes"):
            HybridRunner(
                retriever=object(), use_vector_prompt=True
            ).run(row=row, model="model", index=1, k=2)

        self.assertTrue(generate.call_args.kwargs["use_vector_prompt"])

    def test_prompt_mode_has_a_distinct_result_config(self):
        self.assertEqual(config_with_prompt_mode("hippo2", False), "hippo2")
        self.assertEqual(
            config_with_prompt_mode("hippo2", True),
            "hippo2_vectorprompt",
        )


if __name__ == "__main__":
    unittest.main()


class OntologyDiagnosticsTest(unittest.TestCase):
    """Ohne die Diagnose in der Datei ist ein Nulleffekt nicht interpretierbar."""

    @staticmethod
    def _generated(ontology=None):
        return HybridRagResult(
            timeUsage=TimeUsage(
                retrieval_time=0.2, generator_time=0.1, total_time=0.3
            ),
            fetchedTitles=["Gold A"],
            answer="yes",
            tokenUsage=Usage(
                completion_tokens=1, prompt_tokens=10, total_tokens=11
            ),
            ontology=ontology,
        )

    @staticmethod
    def _row():
        return {
            "question": "Question?",
            "answer": "yes",
            "type": "bridge",
            "supporting_facts": {"title": ["Gold A"]},
        }

    def _run(self, generated):
        with patch("KgEval.generateAnswerHybrid", return_value=generated), patch(
            "KgEval.llm_as_judge", return_value="yes"
        ):
            return HybridRunner(retriever=object()).run(
                row=self._row(), model="model", index=1, k=3
            )

    def test_diagnostics_reach_the_evaluation_result(self):
        result = self._run(
            self._generated({"enabled": True, "chunks_injected": 2})
        )

        self.assertEqual(result.ontology["chunks_injected"], 2)

    def test_backends_without_the_channel_stay_none(self):
        self.assertIsNone(self._run(self._generated()).ontology)


class PriorDiagnosticsTest(unittest.TestCase):
    def test_prior_diagnostics_reach_the_result_json(self):
        prior = {
            "question_type": "bridge",
            "anchors": [{"entity_id": "entity-1"}],
            "steps": [{"predicate": "born_in"}],
            "completed_path_count": 1,
        }
        generated = HybridRagResult(
            timeUsage=TimeUsage(
                retrieval_time=0.2, generator_time=0.1, total_time=0.3
            ),
            fetchedTitles=["Gold A"],
            answer="yes",
            tokenUsage=Usage(
                completion_tokens=1, prompt_tokens=10, total_tokens=11
            ),
            prior=prior,
        )
        row = {
            "question": "Question?",
            "answer": "yes",
            "type": "bridge",
            "supporting_facts": {"title": ["Gold A"]},
        }

        with patch("KgEval.generateAnswerHybrid", return_value=generated), patch(
            "KgEval.llm_as_judge", return_value="yes"
        ):
            result = HybridRunner(retriever=object()).run(
                row=row, model="model", index=1, k=3
            )

        self.assertEqual(result.prior, prior)
        self.assertEqual(result.model_dump()["prior"], prior)


class PriorSummaryTest(unittest.TestCase):
    @staticmethod
    def _result(index, prior):
        return EvaluationResult(
            retrievalRecall=1.0,
            question_index=index,
            type="bridge",
            question="q",
            ground_truth="a",
            duration=1.0,
            duration_retrieval=0.8,
            duration_generator=0.2,
            em=1.0,
            f1=1.0,
            recall=1.0,
            precision=1.0,
            prompt_tokens=1.0,
            completion_tokens=1.0,
            total_tokens=2.0,
            prior=prior,
        )

    @staticmethod
    def _prior(**overrides):
        base = {
            "question_type": "bridge",
            "anchors": [],
            "steps": [],
            "completed_path_count": 0,
            "proposed_anchor_count": 0,
            "anchors_dropped_unknown_name": 0,
            "anchors_dropped_type_mismatch": 0,
            "expansion_error": None,
            "paths": [],
            "type_boosted_entity_count": 0,
            "type_boosted_relation_count": 0,
            "deepest_step_reached": 0,
            "rejected_predicate": 0,
            "rejected_target_type": 0,
            "rejected_cycle": 0,
            "dropped_by_beam": 0,
            "reachable_if_flipped": 0,
        }
        base.update(overrides)
        return base

    def test_no_diagnostics_means_no_summary(self):
        results = [self._result(0, None), self._result(1, None)]

        self.assertIsNone(BenchmarkResult.from_results(results).prior)

    def test_path_questions_are_separated_from_type_only_questions(self):
        step = {
            "predicate": "born_in",
            "direction": "outgoing",
            "target_type": "city",
        }
        results = [
            # Pfad gelaufen
            self._result(
                0,
                self._prior(
                    anchors=[{"entity_id": "a"}],
                    steps=[step],
                    proposed_anchor_count=1,
                    completed_path_count=2,
                    paths=[
                        {"entity_ids": ["a", "b"]},
                        {"entity_ids": ["a", "c"]},
                    ],
                    type_boosted_entity_count=3,
                ),
            ),
            # Schritte da, aber kein Pfad - nur der Typbonus wirkt
            self._result(
                1,
                self._prior(
                    steps=[step],
                    proposed_anchor_count=1,
                    anchors_dropped_unknown_name=1,
                    type_boosted_entity_count=5,
                    type_boosted_relation_count=1,
                ),
            ),
            # gar keine Schritte - vollstaendiger No-op
            self._result(
                2, self._prior(question_type="unclear")
            ),
        ]

        summary = BenchmarkResult.from_results(results).prior

        self.assertEqual(summary.questions, 3)
        self.assertEqual(summary.questions_with_steps, 2)
        self.assertEqual(summary.questions_with_path, 1)
        self.assertEqual(summary.questions_with_type_boost_only, 1)
        self.assertEqual(summary.questions_with_grounded_anchor, 1)
        self.assertAlmostEqual(summary.completed_paths, 2 / 3)
        # drei verschiedene Entitaeten ueber beide Pfade der ersten Frage
        self.assertAlmostEqual(summary.path_entities, 1.0)
        self.assertAlmostEqual(summary.anchors_dropped_unknown_name, 1 / 3)
        self.assertAlmostEqual(summary.type_boosted_entities, 8 / 3)
        self.assertEqual(
            summary.question_types, {"bridge": 2, "unclear": 1}
        )
        self.assertEqual(summary.step_predicates, {"born_in outgoing": 2})

    def test_gate_counters_only_average_over_questions_that_walked(self):
        """Fragen ohne Anker oder ohne Schritte starten den Walk nie und
        duerfen die Gate-Mittelwerte nicht verduennen."""
        step = {
            "predicate": "born_in",
            "direction": "outgoing",
            "target_type": "city",
        }
        results = [
            self._result(
                0,
                self._prior(
                    anchors=[{"entity_id": "a"}],
                    steps=[step, step],
                    deepest_step_reached=1,
                    rejected_predicate=40,
                    rejected_target_type=6,
                    rejected_cycle=2,
                    dropped_by_beam=4,
                    reachable_if_flipped=3,
                ),
            ),
            self._result(
                1,
                self._prior(
                    anchors=[{"entity_id": "b"}],
                    steps=[step],
                    deepest_step_reached=0,
                    rejected_predicate=20,
                    rejected_target_type=2,
                ),
            ),
            # kein Anker -> Walk startet nicht
            self._result(2, self._prior(steps=[step])),
            # keine Schritte -> Walk startet nicht
            self._result(3, self._prior(anchors=[{"entity_id": "c"}])),
        ]

        summary = BenchmarkResult.from_results(results).prior

        self.assertEqual(summary.questions, 4)
        self.assertEqual(summary.walk_questions, 2)
        self.assertAlmostEqual(summary.rejected_predicate, 30.0)
        self.assertAlmostEqual(summary.rejected_target_type, 4.0)
        self.assertAlmostEqual(summary.rejected_cycle, 1.0)
        self.assertAlmostEqual(summary.dropped_by_beam, 2.0)
        self.assertAlmostEqual(summary.reachable_if_flipped, 1.5)
        self.assertEqual(summary.depth_reached, {0: 1, 1: 1})
        # nur die Frage, die ohne Pfad blieb und gedrehte Kanten haette
        self.assertEqual(summary.questions_reachable_if_flipped, 1)

    def test_expansion_errors_are_reported_not_swallowed(self):
        results = [
            self._result(0, self._prior(expansion_error="RuntimeError: boom")),
            self._result(1, self._prior(expansion_error="RuntimeError: boom")),
            self._result(2, self._prior()),
        ]

        summary = BenchmarkResult.from_results(results).prior

        self.assertEqual(
            summary.expansion_errors, {"RuntimeError: boom": 2}
        )

    def test_summary_survives_results_without_the_new_fields(self):
        """Alte Laeufe tragen nur die vier urspruenglichen Schluessel."""
        results = [
            self._result(
                0,
                {
                    "question_type": "bridge",
                    "anchors": [{"entity_id": "a"}],
                    "steps": [],
                    "completed_path_count": 0,
                },
            )
        ]

        summary = BenchmarkResult.from_results(results).prior

        self.assertEqual(summary.questions, 1)
        self.assertEqual(summary.questions_with_grounded_anchor, 1)
        self.assertEqual(summary.proposed_anchors, 0.0)
        self.assertEqual(summary.path_entities, 0.0)


class OntologySummaryTest(unittest.TestCase):
    @staticmethod
    def _result(index, ontology):
        return EvaluationResult(
            retrievalRecall=1.0,
            question_index=index,
            type="bridge",
            question="q",
            ground_truth="a",
            duration=1.0,
            duration_retrieval=0.8,
            duration_generator=0.2,
            em=1.0,
            f1=1.0,
            recall=1.0,
            precision=1.0,
            prompt_tokens=1.0,
            completion_tokens=1.0,
            total_tokens=2.0,
            ontology=ontology,
        )

    def test_no_diagnostics_means_no_summary(self):
        results = [self._result(0, None), self._result(1, None)]

        self.assertIsNone(BenchmarkResult.from_results(results).ontology)

    def test_disabled_channel_is_not_counted_as_active(self):
        results = [self._result(0, {"enabled": False})]

        self.assertIsNone(BenchmarkResult.from_results(results).ontology)

    def test_injection_count_separates_the_two_null_causes(self):
        results = [
            self._result(
                0,
                {
                    "enabled": True,
                    "assertions_loaded": 10,
                    "assertions_admitted": 4,
                    "chunk_candidates": 3,
                    "chunks_injected": 2,
                    "ontology_novel_candidates": 4,
                    "ontology_candidates_appended": 3,
                    "final_ontology_selected": 2,
                    "rejected_direction": 1,
                    "fallback_reason": None,
                },
            ),
            self._result(
                1,
                {
                    "enabled": True,
                    "assertions_loaded": 0,
                    "assertions_admitted": 0,
                    "chunk_candidates": 0,
                    "chunks_injected": 0,
                    "fallback_reason": "no_assertions_for_relations",
                },
            ),
        ]

        summary = BenchmarkResult.from_results(results).ontology

        self.assertEqual(summary.questions_with_channel, 2)
        self.assertEqual(summary.questions_with_injection, 1)
        self.assertAlmostEqual(summary.assertions_admitted, 2.0)
        self.assertAlmostEqual(summary.ontology_novel_candidates, 2.0)
        self.assertAlmostEqual(summary.ontology_candidates_appended, 1.5)
        self.assertAlmostEqual(summary.final_ontology_selected, 1.0)
        self.assertAlmostEqual(summary.rejected_direction, 0.5)
        self.assertEqual(
            summary.fallback_reasons,
            {"-": 1, "no_assertions_for_relations": 1},
        )


class AnswerTypeDiagnosticsTest(unittest.TestCase):
    @staticmethod
    def _result(index, answer_type):
        return EvaluationResult(
            retrievalRecall=1.0,
            question_index=index,
            type="bridge",
            question="q",
            ground_truth="a",
            duration=1.0,
            duration_retrieval=0.8,
            duration_generator=0.2,
            em=1.0,
            f1=1.0,
            recall=1.0,
            precision=1.0,
            prompt_tokens=1.0,
            completion_tokens=1.0,
            total_tokens=2.0,
            answer_type=answer_type,
        )

    @staticmethod
    def _diagnostics(**overrides):
        values = {
            "prediction": {
                "answer_form": "typed_entity",
                "target_type": "city",
            },
            "settings": {"enabled": True, "enable_filtering": True},
            "gate_admitted": True,
            "selection_applied": True,
            "filter_applied": True,
            "types_rendered": True,
            "context_changed": True,
            "fallback_reason": None,
            "candidate_count": 10,
            "typed_candidate_count": 8,
            "compatible_candidate_count": 2,
            "typed_coverage": 0.8,
            "selectivity": 0.25,
            "information_bits": 2.0,
            "promoted_entity_ids": ["e1", "e2"],
            "promoted_relation_ids": ["r1"],
            "promoted_path_ids": [],
            "filtered_entity_ids": ["e3", "e4"],
            "filtered_relation_ids": ["r3"],
            "filtered_path_ids": [],
            "filter_reasons": {"answer_type_incompatible": 3},
            "filter_warnings": [],
            "prediction_latency_ms": 12.0,
            "type_lookup_latency_ms": 2.0,
            "prediction_tokens": {
                "calls": 1,
                "input_tokens": 80,
                "output_tokens": 10,
                "total_tokens": 90,
            },
        }
        values.update(overrides)
        return values

    def test_diagnostics_reach_the_evaluation_result(self):
        diagnostics = self._diagnostics()
        generated = HybridRagResult(
            timeUsage=TimeUsage(
                retrieval_time=0.2, generator_time=0.1, total_time=0.3
            ),
            fetchedTitles=["Gold A"],
            answer="yes",
            tokenUsage=Usage(
                completion_tokens=1, prompt_tokens=10, total_tokens=11
            ),
            answer_type=diagnostics,
        )
        row = {
            "question": "Question?",
            "answer": "yes",
            "type": "bridge",
            "supporting_facts": {"title": ["Gold A"]},
        }

        with patch("KgEval.generateAnswerHybrid", return_value=generated), patch(
            "KgEval.llm_as_judge", return_value="yes"
        ):
            result = HybridRunner(retriever=object()).run(
                row=row, model="model", index=1, k=3
            )

        self.assertEqual(result.answer_type, diagnostics)

    def test_gate_and_cost_diagnostics_are_aggregated(self):
        literal = self._diagnostics(
            prediction={"answer_form": "literal", "target_type": None},
            gate_admitted=False,
            selection_applied=False,
            filter_applied=False,
            types_rendered=False,
            context_changed=False,
            fallback_reason="answer_form_literal",
            candidate_count=6,
            typed_coverage=0.6,
            selectivity=0.0,
            promoted_entity_ids=[],
            promoted_relation_ids=[],
            filtered_entity_ids=[],
            filtered_relation_ids=[],
            filter_reasons={},
            prediction_latency_ms=8.0,
            prediction_tokens={
                "calls": 1,
                "input_tokens": 60,
                "output_tokens": 10,
                "total_tokens": 70,
            },
        )
        results = [
            self._result(0, self._diagnostics()),
            self._result(1, literal),
        ]

        summary = BenchmarkResult.from_results(results).answer_type

        self.assertEqual(summary.questions, 2)
        self.assertEqual(summary.questions_gate_admitted, 1)
        self.assertEqual(summary.questions_filter_enabled, 2)
        self.assertEqual(summary.questions_filter_applied, 1)
        self.assertEqual(summary.questions_selection_applied, 1)
        self.assertEqual(summary.answer_forms, {"literal": 1, "typed_entity": 1})
        self.assertEqual(
            summary.fallback_reasons,
            {"-": 1, "answer_form_literal": 1},
        )
        self.assertAlmostEqual(summary.candidate_count, 8.0)
        self.assertAlmostEqual(summary.typed_coverage, 0.7)
        self.assertAlmostEqual(summary.promoted_entities, 1.0)
        self.assertAlmostEqual(summary.filtered_entities, 1.0)
        self.assertAlmostEqual(summary.filtered_relations, 0.5)
        self.assertEqual(
            summary.filter_reasons, {"answer_type_incompatible": 3}
        )
        self.assertAlmostEqual(summary.prediction_latency_ms, 10.0)
        self.assertAlmostEqual(summary.prediction_total_tokens, 80.0)

    def test_no_diagnostics_means_no_summary(self):
        self.assertIsNone(
            BenchmarkResult.from_results([self._result(0, None)]).answer_type
        )


class LlmJudgeSummaryTest(unittest.TestCase):
    @staticmethod
    def _result(index, question_type, opinion):
        return EvaluationResult(
            retrievalRecall=1.0,
            question_index=index,
            type=question_type,
            question="q",
            ground_truth="a",
            answer="a",
            duration=1.0,
            duration_retrieval=0.8,
            duration_generator=0.2,
            em=1.0,
            f1=1.0,
            recall=1.0,
            precision=1.0,
            prompt_tokens=1.0,
            completion_tokens=1.0,
            total_tokens=2.0,
            llm_judge_opinion=opinion,
            llm_judge_normalized=1 if opinion == "yes" else 0,
        )

    def test_accuracy_and_counts_are_aggregated_over_yes_and_no(self):
        results = [
            self._result(0, "bridge", "yes"),
            self._result(1, "bridge", "no"),
            self._result(2, "comparison", "error"),
        ]

        benchmark = BenchmarkResult.from_results(results)

        self.assertEqual(benchmark.averages.llm_judge_correct, 1)
        self.assertEqual(benchmark.averages.llm_judge_incorrect, 1)
        self.assertEqual(benchmark.averages.llm_judge_accuracy, 0.5)
        self.assertEqual(benchmark.by_type["bridge"].llm_judge_accuracy, 0.5)
        self.assertEqual(
            benchmark.by_type["comparison"].llm_judge_accuracy, 0.0
        )

    def test_judge_fields_are_written_to_json(self):
        benchmark = BenchmarkResult.from_results(
            [self._result(0, "bridge", "yes")]
        )

        payload = benchmark.model_dump()

        self.assertEqual(payload["results"][0]["llm_judge_opinion"], "yes")
        self.assertEqual(payload["results"][0]["llm_judge_normalized"], 1)
        self.assertEqual(payload["averages"]["llm_judge_accuracy"], 1.0)
