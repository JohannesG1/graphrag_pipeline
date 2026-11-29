from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lightRag"))

import indexingTyped.api as typed_api
from indexingTyped.HippoRag2TypedRetriever import (
    HippoRag2PriorDiagnostics,
    HippoRag2PriorRetrieval,
    HippoRag2PriorRetriever,
)
from indexingTyped.SignatureWeightRetriever import (
    _ACTIVE,
    HippoRag2SignatureWeightRetriever,
    _ActiveWeights,
)
from indexingTyped.UnifiedOntologyRetriever import (
    HippoRag2PriorSignatureRetriever,
    HippoRag2UnifiedRetrieval,
)
from indexingTyped.api import indexingTypedRouter
from indexingTyped.models import AnswerTypeHint
from indexingTyped.signature_weights import SignatureWeightDiagnostics
from lightragOntPriorRetrieval import BRIDGE
from lightragOntPriorRetrieval.questionTypePredictor import (
    QuestionTypePrediction,
)


ENDPOINT = "/indexingTyped/unified/hippoRag2/retrieve"


class CombinedWalkTests(unittest.TestCase):
    """Die Kombination steht und faellt damit, dass die MRO den Prior fuer die
    Seeds und die Gewichtung fuer die Matrix zustaendig laesst."""

    def test_each_stage_keeps_its_own_intervention_point(self) -> None:
        self.assertIs(
            HippoRag2PriorSignatureRetriever._run_personalized_page_rank,
            HippoRag2SignatureWeightRetriever._run_personalized_page_rank,
        )
        self.assertIs(
            HippoRag2PriorSignatureRetriever.retrieve_with_prior,
            HippoRag2PriorRetriever.retrieve_with_prior,
        )

    def test_the_prior_walk_runs_while_the_weights_are_active(self) -> None:
        retriever = HippoRag2PriorSignatureRetriever(
            storage=Mock(), graph_reader=Mock(), embedder=Mock()
        )
        weights = _ActiveWeights("cache-key", np.ones(3, dtype=float))
        seen: dict[str, object] = {}

        def capture(**kwargs):
            seen["active"] = _ACTIVE.get()
            seen["restart"] = kwargs["prior_restart_weight"]
            return HippoRag2PriorRetrieval(
                question=kwargs["question"],
                prior=HippoRag2PriorDiagnostics(question_type=BRIDGE),
            )

        with patch.object(
            HippoRag2PriorSignatureRetriever,
            "_prepare_weights",
            return_value=(
                weights,
                SignatureWeightDiagnostics(applied=True),
            ),
        ), patch.object(
            HippoRag2PriorSignatureRetriever,
            "retrieve_with_prior",
            side_effect=capture,
        ):
            walk, diagnostics = (
                retriever.retrieve_with_prior_and_signature_weights(
                    question="Where was the director of Elephant born?",
                    prior_prediction=Mock(),
                    question_type=BRIDGE,
                    answer_type_hint=AnswerTypeHint(
                        answer_form="typed_entity",
                        target_type="city",
                        status="predicted",
                    ),
                    prior_restart_weight=0.2,
                )
            )

        self.assertIs(seen["active"], weights)
        self.assertEqual(seen["restart"], 0.2)
        self.assertTrue(diagnostics.applied)
        self.assertEqual(walk.prior.question_type, BRIDGE)
        # Der Retriever ist ein Singleton; eine liegengebliebene ContextVar
        # wuerde die naechste Anfrage mit fremden Gewichten fahren.
        self.assertIsNone(_ACTIVE.get())


class UnifiedApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.type_predictor = Mock()
        self.type_predictor.predict.return_value = QuestionTypePrediction(
            question_type=BRIDGE
        )
        self.prior_predictor = Mock()
        self.app = FastAPI()
        self.app.include_router(indexingTypedRouter)
        self.app.dependency_overrides[
            typed_api.getPromptQuestionTypePredictor
        ] = lambda: self.type_predictor
        self.app.dependency_overrides[
            typed_api._unified_prior_predictor
        ] = lambda: self.prior_predictor
        self.retriever = Mock()
        self.retriever.retrieve.return_value = HippoRag2UnifiedRetrieval(
            question="question",
            prior=HippoRag2PriorDiagnostics(question_type=BRIDGE),
        )

    def _post(self, body: dict) -> int:
        with patch.object(
            typed_api,
            "get_unified_ontology_retriever",
            return_value=self.retriever,
        ), patch.object(
            typed_api,
            "run_answer_type_prediction",
            return_value=Mock(
                hint=AnswerTypeHint(
                    answer_form="typed_entity",
                    target_type="city",
                    status="predicted",
                ),
                latency_ms=12.0,
                tokens=Mock(),
            ),
        ) as prediction:
            response = TestClient(self.app).post(ENDPOINT, json=body)
        self.prediction = prediction
        return response.status_code

    def test_one_prediction_per_quantity_reaches_every_stage(self) -> None:
        status = self._post(
            {"question": "Where was the director of Elephant born?"}
        )

        self.assertEqual(status, 200)
        self.type_predictor.predict.assert_called_once()
        self.prediction.assert_called_once()
        self.prior_predictor.predict.assert_called_once()
        kwargs = self.retriever.retrieve.call_args.kwargs
        self.assertEqual(kwargs["question_type"], BRIDGE)
        self.assertEqual(
            kwargs["answer_type_prediction"].hint.target_type, "city"
        )
        self.assertEqual(kwargs["prior_restart_weight"], 0.1)
        self.assertEqual(kwargs["weight_settings"].mode, "signature")
        self.assertTrue(kwargs["answer_type_settings"].enabled)

    def test_all_three_stages_off_costs_no_llm_call(self) -> None:
        """Die Kontrollzelle muss auch im Aufwand die native Zelle sein."""
        status = self._post(
            {
                "question": "Where was the director of Elephant born?",
                "prior_restart_weight": 0.0,
                "signature_weights": {"mode": "off"},
                "answer_type": {"enabled": False},
            }
        )

        self.assertEqual(status, 200)
        self.type_predictor.predict.assert_not_called()
        self.prediction.assert_not_called()
        self.prior_predictor.predict.assert_not_called()

    def test_an_unknown_answer_type_override_is_rejected(self) -> None:
        status = self._post(
            {
                "question": "Where was the director of Elephant born?",
                "answer_type_override": "not-a-class",
            }
        )

        self.assertEqual(status, 422)


if __name__ == "__main__":
    unittest.main()
