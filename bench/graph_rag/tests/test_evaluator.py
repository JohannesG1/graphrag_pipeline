import unittest
from unittest.mock import patch

from evaluator import compute_scores, llm_as_judge


class ComputeScoresTest(unittest.TestCase):
    def test_exact_match_uses_hotpotqa_normalization(self):
        self.assertEqual(
            compute_scores("The Warsaw.", "Warsaw"),
            (1, 1.0, 1.0, 1.0),
        )

    def test_partial_match_computes_token_metrics(self):
        exact_match, f1, precision, recall = compute_scores(
            "Warsaw Poland",
            "Warsaw",
        )

        self.assertEqual(exact_match, 0)
        self.assertEqual(f1, 2 / 3)
        self.assertEqual(precision, 0.5)
        self.assertEqual(recall, 1.0)


class LlmJudgeTest(unittest.TestCase):
    def test_uses_the_vector_benchmark_prompt_and_temperature(self):
        with patch("evaluator.call_llm", return_value=(" YES ", object())) as call:
            opinion = llm_as_judge(
                "Who?", "The answer", "answer", "judge-model"
            )

        self.assertEqual(opinion, "yes")
        prompt = call.call_args.args[0]
        self.assertIn("directly equivalent alternative", prompt)
        self.assertIn("Question: Who?", prompt)
        self.assertEqual(call.call_args.args[1], "judge-model")
        self.assertEqual(call.call_args.kwargs["temperature"], 0.7)

    def test_empty_response_is_recorded_as_error(self):
        with patch("evaluator.call_llm", return_value=("", object())):
            opinion = llm_as_judge("q", "a", "b", "model")

        self.assertEqual(opinion, "error")


if __name__ == "__main__":
    unittest.main()
