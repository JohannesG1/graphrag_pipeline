from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run_hotpotqa


# Die Zusammensetzung des Sweeps aendert sich staendig; feste Zellzahlen und
# Typlisten haben die Tests deshalb nur veralten lassen. Geprueft werden jetzt
# die Invarianten, deren Verletzung einen Lauf uninterpretierbar macht.
MECHANISM_KEYS = frozenset(
    {
        "enable_rerank",
        "prior_restart_weight",
        "signature_weights",
        "enable_typed_query",
        "answer_type",
        "question_type",
        "enable_ontology_channel",
        "enable_prior",
    }
)


def _payloads_by_backend():
    grouped = {}
    for factory in run_hotpotqa.RETRIEVER_FACTORIES:
        retriever = factory()
        payload = retriever._request_payload("Question", 10)
        grouped.setdefault(retriever.get_backend_name(), []).append(payload)
    return grouped


class CodeConfigurationTests(unittest.TestCase):
    def test_every_factory_has_a_unique_result_configuration(self):
        configs = [
            factory().getConfigInfo()
            for factory in run_hotpotqa.RETRIEVER_FACTORIES
        ]
        self.assertEqual(len(configs), len(set(configs)))

    def test_every_variant_shares_the_retrieval_parameters_of_its_control(self):
        """Der Defekt, den dieser Test verhindert: lightPrior lief ohne
        `min_vector_score` und die typisierten Zellen auf 0,6 statt 0,75, also
        mass der gepaarte Vergleich den Kontext statt der Ontologie."""
        grouped = _payloads_by_backend()
        for control, family in (
            ("hippo2", ("hippo2Prior", "hippo2SigW", "hippo2Typed", "hippo2Atfa")),
            ("light", ("lightPrior", "lightTyped", "lightAtfa", "lightUnified")),
        ):
            if control not in grouped:
                continue
            reference = {
                key: value
                for key, value in grouped[control][0].items()
                if key not in MECHANISM_KEYS
            }
            for backend in family:
                for payload in grouped.get(backend, []):
                    actual = {
                        key: value
                        for key, value in payload.items()
                        if key not in MECHANISM_KEYS and key in reference
                    }
                    self.assertEqual(
                        actual,
                        {key: reference[key] for key in actual},
                        f"{backend} weicht von der Kontrollzelle {control} ab",
                    )

    def test_every_effect_cell_has_its_control_in_the_same_sweep(self):
        configs = [
            factory().getConfigInfo()
            for factory in run_hotpotqa.RETRIEVER_FACTORIES
        ]
        for marker, control in (
            ("hippo2Prior", "restart0"),
            ("hippo2SigW", "sigoff"),
            ("lightTyped", "off"),
        ):
            active = [name for name in configs if name.startswith(marker)]
            if not active:
                continue
            self.assertTrue(
                any(name.endswith(control) for name in active),
                f"{marker} laeuft ohne Kontrollzelle {control}",
            )

    def test_the_sweep_covers_every_factory_at_every_k(self):
        self.assertEqual(run_hotpotqa.MODELS, ["gemma4-31b"])
        self.assertEqual(run_hotpotqa.K_VALUES, [2, 3, 5, 10])
        self.assertEqual(run_hotpotqa.VECTOR_PROMPT_MODES, [False])
        cells = list(
            run_hotpotqa._sweep_cells(
                run_hotpotqa.RETRIEVER_FACTORIES,
                run_hotpotqa.MODELS,
                run_hotpotqa.QUESTION_COUNTS,
                run_hotpotqa.K_VALUES,
                run_hotpotqa.VECTOR_PROMPT_MODES,
                "stamp",
            )
        )
        self.assertEqual(
            len(cells),
            len(run_hotpotqa.RETRIEVER_FACTORIES)
            * len(run_hotpotqa.MODELS)
            * len(run_hotpotqa.QUESTION_COUNTS)
            * len(run_hotpotqa.K_VALUES),
        )
        names = {
            run_hotpotqa.getFileName(
                sanitized_model_name=model,
                questions=questions,
                time=run_time,
                k=k,
                config=run_hotpotqa.config_with_prompt_mode(
                    factory().getConfigInfo(), use_vector_prompt
                ),
            )
            for factory, model, questions, k, use_vector_prompt, run_time in cells
        }
        self.assertEqual(len(names), len(cells))


class RunIdTests(unittest.TestCase):
    def test_environment_run_id_wins(self):
        with mock.patch.dict(os.environ, {"BENCH_RUN_ID": "lauf-7"}):
            self.assertEqual(run_hotpotqa.run_id(), "lauf-7")

    def test_without_environment_a_timestamp_is_generated(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertRegex(run_hotpotqa.run_id(), r"^\d{4}-\d{2}-\d{2}T")


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.paths = {
            cell: str(Path(self.directory.name) / f"results_{cell}.json")
            for cell in ("a", "b", "c")
        }

    def test_cells_with_an_existing_result_file_are_not_measured_again(self):
        Path(self.paths["b"]).write_text("{}", encoding="utf-8")
        done = []

        run_hotpotqa.run_sweep(
            ["a", "b", "c"], self.paths.__getitem__, done.append
        )

        self.assertEqual(done, ["a", "c"])

    def test_skipping_can_be_switched_off(self):
        Path(self.paths["b"]).write_text("{}", encoding="utf-8")
        done = []

        run_hotpotqa.run_sweep(
            ["a", "b", "c"], self.paths.__getitem__, done.append, skip_existing=False
        )

        self.assertEqual(done, ["a", "b", "c"])

    def test_a_failing_cell_does_not_end_the_sweep(self):
        done = []

        def run_cell(cell):
            if cell == "a":
                raise RuntimeError("Core nicht erreichbar")
            done.append(cell)

        run_hotpotqa.run_sweep(["a", "b", "c"], self.paths.__getitem__, run_cell)

        self.assertEqual(done, ["b", "c"])


class TeeTests(unittest.TestCase):
    def test_output_reaches_both_the_stream_and_the_log(self):
        stream, logfile = io.StringIO(), io.StringIO()

        tee = run_hotpotqa.Tee(stream, logfile)
        print("Zelle 1/32", file=tee)

        self.assertEqual(stream.getvalue(), "Zelle 1/32\n")
        self.assertEqual(logfile.getvalue(), "Zelle 1/32\n")


if __name__ == "__main__":
    unittest.main()
