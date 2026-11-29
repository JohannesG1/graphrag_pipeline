from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path

from llm import (
    OpenAICompatibleChatClient,
    TokenUsageLog,
    collect_token_usage,
    summarize_token_usage,
    token_usage_label,
    token_usage_scope,
    use_token_usage_log,
)


class _UsageResponse:
    """Antwort eines OpenAI-kompatiblen Endpunkts inklusive `usage`-Block."""

    status_code = 200
    headers: dict[str, str] = {}

    def __init__(self, content: str, usage: dict | None) -> None:
        self._payload: dict = {"choices": [{"message": {"content": content}}]}
        if usage is not None:
            self._payload["usage"] = usage

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _QueuedSession:
    def __init__(self, responses: list[_UsageResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def mount(self, prefix: str, adapter: object) -> None:
        return None

    def post(self, url: str, **kwargs):
        self.calls.append({"url": url, **kwargs})
        return self._responses.pop(0)


def _client(responses: list[_UsageResponse]) -> OpenAICompatibleChatClient:
    return OpenAICompatibleChatClient(
        api_base="https://example.test/v1",
        model="test-model",
        max_retries=0,
        session=_QueuedSession(responses),
    )


def _usage(prompt: int, completion: int, total: int | None = None) -> dict:
    counts = {"prompt_tokens": prompt, "completion_tokens": completion}
    if total is not None:
        counts["total_tokens"] = total
    return counts


_QUESTION = [{"role": "user", "content": "frage"}]


class TokenUsageCollectionTests(unittest.TestCase):
    def test_each_call_is_recorded_under_its_label(self) -> None:
        client = _client(
            [
                _UsageResponse("erst", _usage(100, 10, 110)),
                _UsageResponse("dann", _usage(200, 20, 220)),
            ]
        )

        with collect_token_usage() as records:
            with token_usage_label("entity_extraction"):
                client.complete(_QUESTION)
            with token_usage_label("gleaning_1"):
                client.complete(_QUESTION)

        self.assertEqual(
            [(record.label, record.total_tokens) for record in records],
            [("entity_extraction", 110), ("gleaning_1", 220)],
        )

    def test_a_label_carries_the_subject_it_was_opened_for(self) -> None:
        client = _client([_UsageResponse("fasst zusammen", _usage(80, 8, 88))])

        with collect_token_usage() as records:
            with token_usage_label(
                "summary.entity", subject="Alice", subject_id="lr-ent-1"
            ):
                client.complete(_QUESTION)

        self.assertEqual(
            (records[0].subject, records[0].subject_id, records[0].model),
            ("Alice", "lr-ent-1", "test-model"),
        )

    def test_a_call_without_a_label_stays_countable(self) -> None:
        client = _client([_UsageResponse("ohne Anlass", _usage(5, 1, 6))])

        with collect_token_usage() as records:
            client.complete(_QUESTION)

        self.assertEqual(records[0].label, "unlabelled")

    def test_a_missing_total_is_summed_per_record(self) -> None:
        client = _client([_UsageResponse("ohne Summe", _usage(7, 3))])

        with collect_token_usage() as records:
            client.complete(_QUESTION)

        self.assertEqual(records[0].total_tokens, 10)

    def test_a_response_without_usage_is_not_recorded(self) -> None:
        client = _client([_UsageResponse("ohne usage", None)])

        with collect_token_usage() as records:
            client.complete(_QUESTION)

        self.assertEqual(records, [])

    def test_a_scope_does_not_change_what_is_collected(self) -> None:
        client = _client([_UsageResponse("im scope", _usage(4, 2, 6))])

        with collect_token_usage() as records:
            with token_usage_scope("indexingTyped", document_id="it-doc-1"):
                with token_usage_label("entity_extraction"):
                    client.complete(_QUESTION)

        self.assertEqual(
            (records[0].label, records[0].total_tokens), ("entity_extraction", 6)
        )

    def test_collection_outside_a_block_is_a_no_op(self) -> None:
        client = _client([_UsageResponse("ungesammelt", _usage(9, 9, 18))])

        client.complete(_QUESTION)

        with collect_token_usage() as records:
            pass
        self.assertEqual(records, [])

    def test_blocks_do_not_leak_into_each_other(self) -> None:
        client = _client(
            [
                _UsageResponse("erst", _usage(1, 1, 2)),
                _UsageResponse("dann", _usage(2, 2, 4)),
            ]
        )

        with collect_token_usage() as first:
            client.complete(_QUESTION)
            with collect_token_usage() as second:
                client.complete(_QUESTION)

        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)

    def test_totals_sum_the_records(self) -> None:
        client = _client(
            [
                _UsageResponse("erst", _usage(100, 10, 110)),
                _UsageResponse("dann", _usage(200, 20, 220)),
            ]
        )

        with collect_token_usage() as records:
            client.complete(_QUESTION)
            client.complete(_QUESTION)
        totals = summarize_token_usage(records)

        self.assertEqual(
            (totals.calls, totals.input_tokens, totals.output_tokens, totals.total_tokens),
            (2, 300, 30, 330),
        )


class _TemporaryLog:
    """Haelt Protokoll und Ordner eines Tests zusammen."""

    def __init__(self, stack: unittest.TestCase) -> None:
        directory = tempfile.TemporaryDirectory()
        stack.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.log = TokenUsageLog(self.directory)
        stack.addCleanup(self.log.close)

    def lines(self) -> list[dict]:
        if not self.log.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.log.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


class TokenUsageLogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = _TemporaryLog(self)

    def test_a_call_inside_a_scope_becomes_one_line(self) -> None:
        client = _client([_UsageResponse("extrahiert", _usage(120, 30, 150))])

        with use_token_usage_log(self.temporary.log):
            with token_usage_scope(
                "indexingTyped", document="Freddie Mercury", document_id="it-doc-1"
            ):
                with token_usage_label("entity_extraction"):
                    client.complete(_QUESTION)

        line = self.temporary.lines()[0]
        self.assertEqual(
            (
                line["scope"],
                line["document"],
                line["document_id"],
                line["label"],
                line["model"],
                line["input_tokens"],
                line["output_tokens"],
                line["total_tokens"],
                line["usage_reported"],
            ),
            (
                "indexingTyped",
                "Freddie Mercury",
                "it-doc-1",
                "entity_extraction",
                "test-model",
                120,
                30,
                150,
                True,
            ),
        )

    def test_a_call_outside_a_scope_is_not_logged(self) -> None:
        client = _client([_UsageResponse("retrieval", _usage(10, 5, 15))])

        with use_token_usage_log(self.temporary.log):
            client.complete(_QUESTION)

        self.assertEqual(self.temporary.lines(), [])

    def test_logging_does_not_need_a_collection_block(self) -> None:
        client = _client([_UsageResponse("ungesammelt", _usage(7, 3, 10))])

        with use_token_usage_log(self.temporary.log):
            with token_usage_scope("lightRag", document_id="lr-doc-1"):
                client.complete(_QUESTION)

        self.assertEqual(self.temporary.lines()[0]["total_tokens"], 10)

    def test_a_missing_usage_block_is_logged_as_unreported(self) -> None:
        client = _client([_UsageResponse("ohne usage", None)])

        with use_token_usage_log(self.temporary.log):
            with token_usage_scope("lightRag", document_id="lr-doc-1"):
                client.complete(_QUESTION)

        line = self.temporary.lines()[0]
        self.assertEqual(
            (line["usage_reported"], line["total_tokens"], line["input_tokens"]),
            (False, None, None),
        )

    def test_every_call_of_a_document_lands_in_order(self) -> None:
        client = _client(
            [
                _UsageResponse("erst", _usage(1, 1, 2)),
                _UsageResponse("dann", _usage(2, 2, 4)),
                _UsageResponse("nachlese", _usage(3, 3, 6)),
            ]
        )

        with use_token_usage_log(self.temporary.log):
            with token_usage_scope("indexingTyped", document_id="it-doc-1"):
                with token_usage_label("entity_extraction"):
                    client.complete(_QUESTION)
                with token_usage_label("relation_extraction"):
                    client.complete(_QUESTION)
                with token_usage_label("gleaning_1"):
                    client.complete(_QUESTION)

        self.assertEqual(
            [(line["label"], line["total_tokens"]) for line in self.temporary.lines()],
            [
                ("entity_extraction", 2),
                ("relation_extraction", 4),
                ("gleaning_1", 6),
            ],
        )

    def test_parallel_documents_write_whole_lines(self) -> None:
        def index(number: int) -> None:
            client = _client([_UsageResponse("x", _usage(number, number, 2 * number))])
            with token_usage_scope("lightRag", document_id=f"lr-doc-{number}"):
                with token_usage_label("entity_extraction"):
                    client.complete(_QUESTION)

        with use_token_usage_log(self.temporary.log):
            threads = [
                threading.Thread(target=index, args=(number,))
                for number in range(1, 41)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        lines = self.temporary.lines()
        self.assertEqual(len(lines), 40)
        self.assertEqual(
            sorted(line["document_id"] for line in lines),
            sorted(f"lr-doc-{number}" for number in range(1, 41)),
        )

    def test_a_forked_process_gets_its_own_file(self) -> None:
        if not hasattr(os, "fork"):
            self.skipTest("fork gibt es unter Windows nicht")
        log = self.temporary.log
        with token_usage_scope("lightRag", document_id="lr-doc-parent"):
            log.write({"document_id": "lr-doc-parent"})
        parent_path = log.path

        child = os.fork()
        if child == 0:
            log.write({"document_id": "lr-doc-child"})
            os._exit(0)
        os.waitpid(child, 0)

        files = sorted(self.temporary.directory.glob("*.jsonl"))
        self.assertEqual(len(files), 2)
        self.assertEqual(
            json.loads(parent_path.read_text(encoding="utf-8"))["document_id"],
            "lr-doc-parent",
        )
        other = next(path for path in files if path != parent_path)
        self.assertEqual(
            json.loads(other.read_text(encoding="utf-8"))["document_id"],
            "lr-doc-child",
        )

    def test_a_write_failure_never_reaches_the_caller(self) -> None:
        broken = TokenUsageLog(self.temporary.directory / "datei.txt" / "unmoeglich")
        self.addCleanup(broken.close)
        client = _client([_UsageResponse("trotzdem", _usage(1, 1, 2))])
        (self.temporary.directory / "datei.txt").write_text("belegt", encoding="utf-8")

        with use_token_usage_log(broken):
            with token_usage_scope("lightRag", document_id="lr-doc-1"):
                answer = client.complete(_QUESTION)

        self.assertEqual(answer, "trotzdem")
        self.assertGreaterEqual(broken.dropped_lines, 1)


if __name__ == "__main__":
    unittest.main()
