import unittest
from unittest.mock import Mock

from indexingTypedBenchmark import HippoRag2UnifiedRetriever, LightRagUnifiedRetriever
import run_hotpotqa


class UnifiedOntologyBenchmarkTests(unittest.TestCase):
    def test_selected_ontology_is_sent_over_http_and_identifies_result_configuration(self):
        response = {"chunks": [], "context": "", "prior": {}, "ontology": {},
                    "answer_type": {}, "signature_weights": {}}
        for adapter in (HippoRag2UnifiedRetriever, LightRagUnifiedRetriever):
            names = set()
            for ontology in ("small", "refined", "yago45", "dbpedia"):
                with self.subTest(adapter=adapter.__name__, ontology=ontology):
                    http = Mock()
                    http.post.return_value.json.return_value = response
                    retriever = adapter(ontology=ontology, http_client=http, base_url="http://core")
                    retriever.retrieve("Question", topKDocuments=3)
                    self.assertEqual(http.post.call_args.kwargs["json"]["ontology"], ontology)
                    self.assertIn(f"ontology-{ontology}", retriever.getConfigInfo())
                    names.add(retriever.getConfigInfo())
            self.assertEqual(len(names), 4)

    def test_defaults_and_invalid_selection(self):
        for adapter in (HippoRag2UnifiedRetriever, LightRagUnifiedRetriever):
            self.assertEqual(adapter()._request_payload("Question", 3)["ontology"], "refined")
            with self.assertRaises(ValueError):
                adapter(ontology="typo")

    def test_runner_selection_reaches_both_unified_factories(self):
        retrievers = [factory() for factory in run_hotpotqa.RETRIEVER_FACTORIES]
        unified = [r for r in retrievers if isinstance(r, (HippoRag2UnifiedRetriever, LightRagUnifiedRetriever))]
        self.assertTrue(unified)
        for retriever in unified:
            self.assertEqual(retriever.ontology, run_hotpotqa.ONTOLOGY)
            self.assertEqual(retriever._request_payload("Question", 3)["ontology"], run_hotpotqa.ONTOLOGY)


if __name__ == "__main__":
    unittest.main()
