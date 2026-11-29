from __future__ import annotations

import os
import unittest
from unittest.mock import Mock, patch

from graphdbseeder.HotpotQqGraphDbSeeder import (
    API_PATH,
    ONTOLOGY_OVERLAY_API_PATH,
    _ABORT,
    SeederConfig,
    build_api_request,
    run,
    wait_for_api,
)

MODULE = "graphdbseeder.HotpotQqGraphDbSeeder"


def _config(**overrides) -> SeederConfig:
    values = {
        "api_base_url": "http://graphrag-api:8000",
        "api_path": "/lightRag/index",
        "dataset_name": "hotpotqa/hotpot_qa",
        "dataset_config": "distractor",
        "dataset_split": "validation",
        "dataset_start": 0,
        "dataset_count": 100,
        "max_workers": 4,
        "api_timeout_seconds": 600.0,
        "api_wait_seconds": 600.0,
        "request_max_attempts": 3,
        "request_backoff_cap_seconds": 30.0,
        "abort_after_consecutive_failures": 50,
    }
    values.update(overrides)
    return SeederConfig(**values)


class SeederConfigurationTests(unittest.TestCase):
    def test_kubernetes_environment_is_loaded(self) -> None:
        with patch.dict(
            os.environ,
            {
                "API_BASE_URL": "http://graphrag-api:8000/",
                "DATASET_START": "20",
                "DATASET_COUNT": "10",
                "MAX_WORKERS": "2",
            },
            clear=False,
        ):
            config = SeederConfig.from_environment()

        self.assertEqual(config.api_base_url, "http://graphrag-api:8000")
        self.assertEqual(config.dataset_start, 20)
        self.assertEqual(config.dataset_count, 10)
        self.assertEqual(config.max_workers, 2)

    def test_stale_hippo_backend_env_var_is_rejected(self) -> None:
        # A deployment still setting RAG_BACKEND=hippo must fail loudly rather
        # than silently seed LightRAG instead.
        with patch.dict(os.environ, {"RAG_BACKEND": "hippo"}, clear=False):
            with self.assertRaisesRegex(ValueError, "no longer supported"):
                SeederConfig.from_environment()

    def test_rag_backend_light_is_still_accepted(self) -> None:
        with patch.dict(os.environ, {"RAG_BACKEND": "light"}, clear=False):
            self.assertIsInstance(SeederConfig.from_environment(), SeederConfig)

    @patch(f"{MODULE}.load_dataset")
    def test_zero_dataset_count_selects_all_remaining_samples(
        self, load_dataset: Mock
    ) -> None:
        from graphdbseeder.HotpotQqGraphDbSeeder import _load_selected_dataset

        dataset = Mock()
        dataset.__len__ = Mock(return_value=5)
        dataset.select.return_value = "selected"
        load_dataset.return_value = dataset

        result = _load_selected_dataset(
            _config(dataset_start=1, dataset_count=0)
        )

        self.assertEqual(result, "selected")
        dataset.select.assert_called_once_with(range(1, 5))


class SeederRequestTests(unittest.TestCase):
    def test_request_uses_document_payload(self) -> None:
        path, payload = build_api_request("Document text", "Document title")

        self.assertEqual(path, API_PATH)
        self.assertEqual(
            payload, {"name": "Document title", "text": "Document text"}
        )

    def test_overlay_endpoint_can_be_selected(self) -> None:
        path, payload = build_api_request(
            "Document text",
            "Document title",
            api_path=ONTOLOGY_OVERLAY_API_PATH,
        )

        self.assertEqual(path, "/ontologyOverlay/index")
        self.assertEqual(
            payload, {"name": "Document title", "text": "Document text"}
        )

    @patch(f"{MODULE}.requests.get")
    def test_wait_for_api_uses_database_readiness_endpoint(self, get: Mock) -> None:
        response = Mock()
        response.json.return_value = {"status": "ready"}
        response.raise_for_status.return_value = None
        get.return_value = response

        wait_for_api(_config())

        get.assert_called_once_with(
            "http://graphrag-api:8000/health/ready", timeout=5.0
        )

    @patch(f"{MODULE}._load_selected_dataset")
    @patch(f"{MODULE}.wait_for_api")
    @patch(f"{MODULE}.send_text_to_api")
    def test_failed_paragraph_makes_job_fail(
        self, send: Mock, wait: Mock, load: Mock
    ) -> None:
        load.return_value = [
            {
                "context": {"title": ["Title"], "sentences": [["Text"]]},
                "supporting_facts": {"title": ["Title"]},
            }
        ]
        send.return_value = (False, "failure")

        with self.assertRaisesRegex(RuntimeError, "1 paragraph"):
            run(_config(max_workers=1, dataset_count=1))

        wait.assert_called_once()

    @patch(f"{MODULE}._load_selected_dataset")
    @patch(f"{MODULE}.wait_for_api")
    @patch(f"{MODULE}.send_text_to_api")
    def test_failure_streak_aborts_before_the_whole_dataset_is_walked(
        self, send: Mock, wait: Mock, load: Mock
    ) -> None:
        load.return_value = [
            {
                "context": {
                    "title": [f"Title {index}" for index in range(20)],
                    "sentences": [[f"Text {index}"] for index in range(20)],
                },
                "supporting_facts": {"title": ["Title 0"]},
            }
        ]
        send.return_value = (False, "failure")

        with self.assertRaisesRegex(RuntimeError, "3 consecutive failures"):
            run(
                _config(
                    max_workers=1,
                    dataset_count=1,
                    abort_after_consecutive_failures=3,
                )
            )

        # Laufende Retries sehen das Flag und geben sofort auf.
        self.assertTrue(_ABORT.is_set())

    @patch(f"{MODULE}._load_selected_dataset")
    @patch(f"{MODULE}.wait_for_api")
    @patch(f"{MODULE}.send_text_to_api")
    def test_a_success_resets_the_failure_streak(
        self, send: Mock, wait: Mock, load: Mock
    ) -> None:
        load.return_value = [
            {
                "context": {
                    "title": [f"Title {index}" for index in range(4)],
                    "sentences": [[f"Text {index}"] for index in range(4)],
                },
                "supporting_facts": {"title": ["Title 0"]},
            }
        ]
        send.side_effect = [
            (False, "failure"),
            (True, {"skipped": False}),
            (False, "failure"),
            (True, {"skipped": False}),
        ]

        with self.assertRaisesRegex(RuntimeError, "2 paragraph"):
            run(
                _config(
                    max_workers=1,
                    dataset_count=1,
                    abort_after_consecutive_failures=2,
                )
            )

        self.assertEqual(send.call_count, 4)
        self.assertFalse(_ABORT.is_set())


if __name__ == "__main__":
    unittest.main()
