from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lightRag"))

import indexingTyped.api as typed_api
from indexingTyped.SignatureWeightRetriever import (
    HippoRag2SignatureWeightRetrieval,
)
from indexingTyped.api import indexingTypedRouter
from indexingTyped.models import AnswerTypeHint
from indexingTyped.signature_weights import (
    SignatureWeightDiagnostics,
    SignatureWeightSettings,
)
from lightragOntPriorRetrieval import BRIDGE, COMPARISON
from lightragOntPriorRetrieval.questionTypePredictor import (
    QuestionTypePrediction,
)


ENDPOINT = "/indexingTyped/signatureWeights/hippoRag2/retrieve"


def _app(type_predictor: Mock) -> FastAPI:
    app = FastAPI()
    app.include_router(indexingTypedRouter)
    app.dependency_overrides[
        typed_api.getPromptQuestionTypePredictor
    ] = lambda: type_predictor
    return app


def _retriever() -> Mock:
    retriever = Mock()
    retriever.retrieve_with_signature_weights.return_value = (
        HippoRag2SignatureWeightRetrieval(
            question="question",
            signature_weights=SignatureWeightDiagnostics(applied=True),
        )
    )
    return retriever


class SignatureWeightApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.type_predictor = Mock()
        self.type_predictor.predict.return_value = QuestionTypePrediction(
            question_type=BRIDGE
        )
        self.app = _app(self.type_predictor)
        self.retriever = _retriever()

    def _post(self, body: dict) -> tuple[int, dict]:
        with patch.object(
            typed_api,
            "get_signature_weight_retriever",
            return_value=self.retriever,
        ) as factory, patch.object(
            typed_api,
            "run_answer_type_prediction",
            return_value=Mock(
                hint=AnswerTypeHint(
                    answer_form="typed_entity",
                    target_type="city",
                    status="predicted",
                )
            ),
        ) as prediction:
            response = TestClient(self.app).post(ENDPOINT, json=body)
        self.factory = factory
        self.prediction = prediction
        return response.status_code, (
            response.json() if response.status_code == 200 else {}
        )

    def test_both_predictors_run_and_their_output_reaches_the_retriever(
        self,
    ) -> None:
        status, _ = self._post(
            {
                "question": "Where was the director of Elephant born?",
                "top_k_entities": 7,
                "top_k_chunks": 2,
                "enable_rerank": False,
                "enable_triple_filter": False,
            }
        )

        self.assertEqual(status, 200)
        self.type_predictor.predict.assert_called_once()
        self.prediction.assert_called_once()
        kwargs = self.retriever.retrieve_with_signature_weights.call_args.kwargs
        self.assertEqual(kwargs["question_type"], BRIDGE)
        self.assertEqual(kwargs["answer_type_hint"].target_type, "city")
        self.assertEqual(kwargs["top_k_entities"], 7)
        self.assertEqual(kwargs["top_k_chunks"], 2)
        self.assertEqual(kwargs["weight_settings"].mode, "signature")

    def test_the_control_cell_costs_no_llm_call(self) -> None:
        """`mode=off` muss nicht nur rechnerisch, sondern auch im Aufwand die
        native Zelle sein - sonst misst der Vergleich die Vorhersage mit."""
        status, _ = self._post(
            {
                "question": "Where was the director of Elephant born?",
                "signature_weights": {"mode": "off"},
            }
        )

        self.assertEqual(status, 200)
        self.type_predictor.predict.assert_not_called()
        self.prediction.assert_not_called()
        kwargs = self.retriever.retrieve_with_signature_weights.call_args.kwargs
        self.assertEqual(kwargs["weight_settings"].mode, "off")
        self.assertEqual(kwargs["answer_type_hint"].status, "abstained")

    def test_overrides_replace_the_predictors(self) -> None:
        status, _ = self._post(
            {
                "question": "Which film is older?",
                "question_type": COMPARISON,
                "answer_type": "city",
            }
        )

        self.assertEqual(status, 200)
        self.type_predictor.predict.assert_not_called()
        self.prediction.assert_not_called()
        kwargs = self.retriever.retrieve_with_signature_weights.call_args.kwargs
        self.assertEqual(kwargs["question_type"], COMPARISON)
        self.assertEqual(kwargs["answer_type_hint"].target_type, "city")

    def test_an_unknown_answer_type_is_rejected(self) -> None:
        status, _ = self._post(
            {"question": "question", "answer_type": "not_a_class"}
        )
        self.assertEqual(status, 422)

    def test_the_typed_query_switch_reaches_the_factory(self) -> None:
        status, _ = self._post(
            {"question": "question", "enable_typed_query": False}
        )
        self.assertEqual(status, 200)
        args = self.factory.call_args.args
        self.assertIs(args[0], False)
        self.assertIsInstance(args[1], SignatureWeightSettings)

    def test_settings_are_validated_by_the_request_model(self) -> None:
        status, _ = self._post(
            {
                "question": "question",
                "signature_weights": {"mode": "nonsense"},
            }
        )
        self.assertEqual(status, 422)

    def test_diagnostics_are_part_of_the_response(self) -> None:
        status, body = self._post({"question": "question"})
        self.assertEqual(status, 200)
        self.assertTrue(body["signature_weights"]["applied"])


if __name__ == "__main__":
    unittest.main()
