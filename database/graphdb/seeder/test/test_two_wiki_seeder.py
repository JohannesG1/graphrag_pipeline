from __future__ import annotations

import os
import unittest
from unittest.mock import Mock, patch

from graphdbseeder.TwoWikiMultiHopGraphDbSeeder import (
    API_PATH,
    SeederConfig,
    build_api_request,
    extract_paragraphs,
    run,
    wait_for_api,
)

MODULE = "graphdbseeder.TwoWikiMultiHopGraphDbSeeder"


def _config(**overrides) -> SeederConfig:
    values = {
        "api_base_url": "http://graphrag-api:8000",
        "api_path": "/lightRag/index",
        "dataset_name": "framolfese/2WikiMultihopQA",
        "dataset_config": "",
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


def _sample(**overrides) -> dict:
    sample = {
        "type": "compositional",
        "context": {
            "title": ["Gold", "Distractor"],
            "sentences": [["Gold sentence."], ["Distractor sentence."]],
        },
        "supporting_facts": {"title": ["Gold"], "sent_id": [0]},
    }
    sample.update(overrides)
    return sample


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
        with patch.dict(os.environ, {"RAG_BACKEND": "hippo"}, clear=False):
            with self.assertRaisesRegex(ValueError, "no longer supported"):
                SeederConfig.from_environment()

    @patch(f"{MODULE}.load_dataset")
    def test_empty_dataset_config_is_not_passed_to_load_dataset(
        self, load_dataset: Mock
    ) -> None:
        # The 2Wiki mirror has no named config - passing "" would make
        # load_dataset look for a config literally called "".
        from graphdbseeder.TwoWikiMultiHopGraphDbSeeder import (
            _load_selected_dataset,
        )

        dataset = Mock()
        dataset.__len__ = Mock(return_value=5)
        load_dataset.return_value = dataset

        _load_selected_dataset(_config())

        load_dataset.assert_called_once_with(
            "framolfese/2WikiMultihopQA", split="validation"
        )

    @patch(f"{MODULE}.load_dataset")
    def test_named_dataset_config_is_forwarded(self, load_dataset: Mock) -> None:
        from graphdbseeder.TwoWikiMultiHopGraphDbSeeder import (
            _load_selected_dataset,
        )

        dataset = Mock()
        dataset.__len__ = Mock(return_value=5)
        load_dataset.return_value = dataset

        _load_selected_dataset(_config(dataset_config="default"))

        load_dataset.assert_called_once_with(
            "framolfese/2WikiMultihopQA", "default", split="validation"
        )

    @patch(f"{MODULE}.load_dataset")
    def test_zero_dataset_count_selects_all_remaining_samples(
        self, load_dataset: Mock
    ) -> None:
        from graphdbseeder.TwoWikiMultiHopGraphDbSeeder import (
            _load_selected_dataset,
        )

        dataset = Mock()
        dataset.__len__ = Mock(return_value=5)
        dataset.select.return_value = "selected"
        load_dataset.return_value = dataset

        result = _load_selected_dataset(
            _config(dataset_start=1, dataset_count=0)
        )

        self.assertEqual(result, "selected")
        dataset.select.assert_called_once_with(range(1, 5))


class DatasetShapeTests(unittest.TestCase):
    def test_paragraphs_are_extracted_from_the_parquet_mirror_shape(self) -> None:
        self.assertEqual(
            extract_paragraphs(_sample()),
            [("Gold", ["Gold sentence."]), ("Distractor", ["Distractor sentence."])],
        )

    def test_paragraphs_are_extracted_from_the_official_script_shape(self) -> None:
        # The official xanhho repo names the same field "content".
        sample = _sample(
            context={"title": ["Gold"], "content": [["Gold sentence."]]}
        )

        self.assertEqual(
            extract_paragraphs(sample), [("Gold", ["Gold sentence."])]
        )

    def test_unknown_context_shape_fails_loudly(self) -> None:
        sample = _sample(context={"title": ["Gold"], "paragraphs": [["Text"]]})

        with self.assertRaisesRegex(KeyError, "context has none of"):
            extract_paragraphs(sample)


class SeederRequestTests(unittest.TestCase):
    def test_request_uses_document_payload(self) -> None:
        path, payload = build_api_request("Document text", "Document title")

        self.assertEqual(path, API_PATH)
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


class SeederRunTests(unittest.TestCase):
    @patch(f"{MODULE}._load_selected_dataset")
    @patch(f"{MODULE}.wait_for_api")
    @patch(f"{MODULE}.send_text_to_api")
    def test_failed_paragraph_makes_job_fail(
        self, send: Mock, wait: Mock, load: Mock
    ) -> None:
        load.return_value = [_sample()]
        send.return_value = (False, "failure")

        with self.assertRaisesRegex(RuntimeError, "2 paragraph"):
            run(_config(max_workers=1, dataset_count=1))

        wait.assert_called_once()

    @patch(f"{MODULE}._load_selected_dataset")
    @patch(f"{MODULE}.wait_for_api")
    @patch(f"{MODULE}.send_text_to_api")
    def test_repeated_paragraphs_are_posted_once(
        self, send: Mock, wait: Mock, load: Mock
    ) -> None:
        # 2Wiki reuses paragraphs heavily across questions; the Core would
        # deduplicate them anyway, but only after the round trip.
        load.return_value = [_sample(), _sample()]
        send.return_value = (True, {})

        run(_config(max_workers=1, dataset_count=2))

        self.assertEqual(send.call_count, 2)

    @patch(f"{MODULE}._load_selected_dataset")
    @patch(f"{MODULE}.wait_for_api")
    @patch(f"{MODULE}.send_text_to_api")
    def test_every_paragraph_is_posted_as_its_own_document(
        self, send: Mock, wait: Mock, load: Mock
    ) -> None:
        load.return_value = [_sample(type="bridge_comparison")]
        send.return_value = (True, {})

        run(_config(max_workers=1, dataset_count=1))

        posted = {(call.args[0], call.args[1]) for call in send.call_args_list}
        self.assertEqual(
            posted,
            {("Gold sentence.", "Gold"), ("Distractor sentence.", "Distractor")},
        )


if __name__ == "__main__":
    unittest.main()
