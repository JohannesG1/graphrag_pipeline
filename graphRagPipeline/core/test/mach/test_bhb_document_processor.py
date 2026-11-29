import unittest
from unittest.mock import Mock, patch

from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from mach.BhbDocumentProcessor import (
    get_bhb_indexer,
)
from mach.api import (
    MachOntologyIndexRequest,
    get_indexing_ontology_schema,
    index_bhb_document_with_ontology,
    meinERPRouter,
)
from mach.ontology_erp_medium import ERP_MEDIUM_ONTOLOGY
from ontologyOverlayIndexing.models import OntologyOverlayIndexingResult


class BhbDocumentProcessorTest(unittest.TestCase):
    def test_erp_profile_has_a_distinct_persistence_version(self):
        self.assertNotEqual(
            ERP_MEDIUM_ONTOLOGY.version,
            HEAVY_REFINED_ONTOLOGY.version,
        )
        self.assertIn("erp-medium", ERP_MEDIUM_ONTOLOGY.version)

    def test_schema_route_declares_the_schema_response_model(self):
        route = next(
            route
            for route in meinERPRouter.routes
            if route.path == "/meinERP/schema"
        )

        schema = get_indexing_ontology_schema()

        self.assertIs(route.response_model, type(schema))
        self.assertEqual(schema.version, ERP_MEDIUM_ONTOLOGY.version)

    @patch("db.DbConnection.getDbConnection")
    @patch("mach.BhbDocumentProcessor.ErpTableIndexer")
    @patch("mach.BhbDocumentProcessor.build_ontology_overlay_indexer")
    @patch("mach.BhbDocumentProcessor.TwoStepPromptGraphCreator")
    @patch("mach.BhbDocumentProcessor.create_light_rag_chat_client")
    @patch("mach.BhbDocumentProcessor.get_bhb_chunker")
    @patch("mach.BhbDocumentProcessor.get_ontology_index_metadata_store_no_tbox")
    def test_factory_uses_no_tbox_overlay_with_bhb_configuration(
        self,
        get_metadata_store,
        get_chunker,
        create_chat_client,
        graph_creator_cls,
        build_overlay,
        table_indexer,
        get_connection,
    ):
        expected = table_indexer.return_value

        actual = get_bhb_indexer()

        self.assertIs(actual, expected)
        self.assertIs(table_indexer.call_args.args[0], build_overlay.return_value)
        graph_creator_cls.assert_called_once_with(
            create_chat_client.return_value,
            max_gleaning=1,
            use_chain_of_thought=False,
        )
        build_overlay.assert_called_once_with(
            get_metadata_store.return_value,
            graph_creator=graph_creator_cls.return_value,
            ontology=ERP_MEDIUM_ONTOLOGY,
            chunker=get_chunker.return_value,
        )

    def test_index_route_uses_overlay_response_and_forwards_url(self):
        route = next(
            route
            for route in meinERPRouter.routes
            if route.path == "/meinERP/index"
        )
        indexer = Mock()
        expected = Mock(spec=OntologyOverlayIndexingResult)
        indexer.index_document.return_value = expected
        request = MachOntologyIndexRequest(
            name="Handbuch",
            text="Inhalt",
            document_id="document-1",
            url="Rahmenvertraege/Handbuch.adoc",
        )

        result = index_bhb_document_with_ontology(request, indexer)

        self.assertIs(route.response_model, OntologyOverlayIndexingResult)
        self.assertIs(result, expected)
        indexer.index_document.assert_called_once_with(
            name="Handbuch",
            text="Inhalt",
            document_id="document-1",
            url="Rahmenvertraege/Handbuch.adoc",
        )


if __name__ == "__main__":
    unittest.main()
