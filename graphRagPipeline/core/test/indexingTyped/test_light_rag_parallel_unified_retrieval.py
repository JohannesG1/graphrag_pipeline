from __future__ import annotations

import threading
import time
import unittest
from dataclasses import fields
from unittest.mock import patch

from indexingTyped import LightRagParallelUnifiedRetriever as parallel_module
from indexingTyped.LightRagParallelUnifiedRetriever import LightRagParallelUnifiedRetriever
from indexingTyped.LightRagUnifiedRetriever import LightRagUnifiedRetriever
from indexingTyped.models import AnswerTypeSelectionSettings
from lightragOntPriorRetrieval import QuestionTypePrediction
from test_light_rag_unified_retrieval import _retriever
from utils.retrieval_budget import RetrievalTimeout, current_budget, retrieval_budget


OFF = AnswerTypeSelectionSettings(enabled=False)
TIMING_FIELDS = {"answer_type": {"prediction_latency_ms", "type_lookup_latency_ms"}}


def _parallel(sequential: LightRagUnifiedRetriever | None = None) -> LightRagParallelUnifiedRetriever:
    sequential = sequential or _retriever()
    return LightRagParallelUnifiedRetriever(
        **{item.name: getattr(sequential, item.name) for item in fields(sequential)}
    )


def _returning_after(barrier: threading.Barrier, value):
    def call(*args, **kwargs):
        barrier.wait()
        return value
    return call


def _recording(seen: dict, name: str, value):
    def call(*args, **kwargs):
        seen[name] = current_budget()
        return value
    return call


class ParallelUnifiedLightRagTests(unittest.TestCase):
    def test_keyword_typed_and_prior_strands_run_at_the_same_time(self):
        # Sequentiell erreicht kein Aufruf die Barriere, und sie bricht nach dem Timeout.
        barrier = threading.Barrier(3, timeout=5)
        retriever = _parallel()
        for strand in (
            retriever.base.query_analyzer.analyze,
            retriever.base.typed_query_analyzer.analyze,
            retriever.question_type_predictor.predict,
        ):
            strand.side_effect = _returning_after(barrier, strand.return_value)
        result = retriever.retrieve("Where?", enable_rerank=False, answer_type_settings=OFF)
        self.assertEqual(result.prior.completed_path_count, 1)
        retriever.prior_predictor.predict.assert_called_once()

    def test_result_equals_sequential_retriever_for_every_switch(self):
        cases = (
            {},
            {"answer_type_settings": OFF},
            {"enable_prior": False},
            {"enable_typed_query": False},
            {"enable_ontology_channel": False},
            {"enable_typed_query": False, "enable_prior": False,
             "enable_ontology_channel": False, "answer_type_settings": OFF},
        )
        for controls in cases:
            with self.subTest(controls=controls):
                expected = _retriever().retrieve("Where?", enable_rerank=False, **controls)
                actual = _parallel().retrieve("Where?", enable_rerank=False, **controls)
                self.assertEqual(
                    actual.model_dump(exclude=TIMING_FIELDS),
                    expected.model_dump(exclude=TIMING_FIELDS),
                )

    def test_disabled_strands_are_not_started(self):
        retriever = _parallel()
        retriever.retrieve("Where?", enable_rerank=False, enable_typed_query=False,
                           enable_prior=False, answer_type_settings=OFF)
        retriever.base.typed_query_analyzer.analyze.assert_not_called()
        retriever.question_type_predictor.predict.assert_not_called()
        retriever.prior_predictor.predict.assert_not_called()

    def test_every_strand_sees_the_request_budget(self):
        retriever = _parallel()
        seen = {}
        for name, strand in (
            ("keywords", retriever.base.query_analyzer.analyze),
            ("typed", retriever.base.typed_query_analyzer.analyze),
            ("question_type", retriever.question_type_predictor.predict),
            ("prior", retriever.prior_predictor.predict),
        ):
            strand.side_effect = _recording(seen, name, strand.return_value)
        with retrieval_budget("test", 30) as budget:
            retriever.retrieve("Where?", enable_rerank=False, answer_type_settings=OFF)
        self.assertEqual(set(seen), {"keywords", "typed", "question_type", "prior"})
        for name, observed in seen.items():
            self.assertIs(observed, budget, name)
        self.assertIn("query_analysis_and_prior", budget.phases)
        self.assertIn("graph_retrieval", budget.phases)
        self.assertNotIn("query_analysis", budget.phases)

    def test_failed_prior_prediction_keeps_typed_retrieval(self):
        retriever = _parallel()
        retriever.prior_predictor.predict.side_effect = RuntimeError("offline")
        result = retriever.retrieve("Where?", enable_rerank=False, answer_type_settings=OFF)
        control = retriever.retrieve("Where?", enable_prior=False, enable_rerank=False, answer_type_settings=OFF)
        self.assertEqual(result.chunks, control.chunks)
        self.assertIn("prior_prediction", result.prior.expansion_error)

    def test_failed_typed_analysis_matches_sequential_fallback(self):
        sequential, parallel = _retriever(), _parallel()
        for retriever in (sequential, parallel):
            retriever.base.typed_query_analyzer.analyze.side_effect = RuntimeError("offline")
        expected = sequential.retrieve("Where?", enable_rerank=False, answer_type_settings=OFF)
        actual = parallel.retrieve("Where?", enable_rerank=False, answer_type_settings=OFF)
        self.assertEqual(actual.model_dump(exclude=TIMING_FIELDS), expected.model_dump(exclude=TIMING_FIELDS))

    def test_request_deadline_is_not_swallowed_by_strand_fallbacks(self):
        for strand in ("prior", "question_type", "typed"):
            with self.subTest(strand=strand):
                retriever = _parallel()
                target = {
                    "prior": retriever.prior_predictor.predict,
                    "question_type": retriever.question_type_predictor.predict,
                    "typed": retriever.base.typed_query_analyzer.analyze,
                }[strand]
                target.side_effect = RetrievalTimeout("expired")
                with self.assertRaises(RetrievalTimeout):
                    retriever.retrieve("Where?")

    def test_failed_keyword_analysis_does_not_wait_for_prior_chain(self):
        release = threading.Event()
        retriever = _parallel()
        retriever.base.query_analyzer.analyze.side_effect = RuntimeError("offline")

        def slow_question_type(**kwargs):
            release.wait(5)
            return QuestionTypePrediction(question_type="bridge")

        retriever.question_type_predictor.predict.side_effect = slow_question_type
        started = time.monotonic()
        try:
            with self.assertRaisesRegex(RuntimeError, "offline"):
                retriever.retrieve("Where?")
            self.assertLess(time.monotonic() - started, 2)
        finally:
            release.set()

    def test_factory_copies_the_sequential_dependencies(self):
        sequential = _retriever()
        with patch.object(parallel_module, "get_light_rag_unified_retriever", return_value=sequential) as factory:
            retriever = parallel_module.get_light_rag_parallel_unified_retriever("ontology")
        factory.assert_called_once_with("ontology")
        self.assertIsInstance(retriever, LightRagParallelUnifiedRetriever)
        for item in fields(sequential):
            self.assertIs(getattr(retriever, item.name), getattr(sequential, item.name), item.name)


if __name__ == "__main__":
    unittest.main()
