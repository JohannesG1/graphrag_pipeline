import json
import unittest
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient
from rdflib import Graph
from rdflib.compare import isomorphic

from graphRagPipeline.core.application.ontologyRag.api import ontologyRagRouter
from graphRagPipeline.core.application.ontologyRag.ingestion import create_source, parse_source
from graphRagPipeline.core.application.ontologyRag.keywords import literal_spans
from graphRagPipeline.core.application.ontologyRag.knowledge import evaluate_condition
from graphRagPipeline.core.application.ontologyRag.models import AnswerRequest, ERP, IndexOptions, IndexRequest, KeywordTerm, OntologyDocument, OntologyRequest, PublicationRequest, RetrievalRequest, SourceRequest
from graphRagPipeline.core.application.ontologyRag.ontology import ancestors, compile_ontology, compatible
from graphRagPipeline.core.application.ontologyRag.runtime import Runtime, get_runtime
from graphRagPipeline.core.application.ontologyRag.storage import ConflictError, MemoryStore, MissingError
from graphRagPipeline.core.application.ontologyRag.validation import validate_facts


TTL = '''@prefix e: <urn:test:> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
e:Root a owl:Class; rdfs:label "Root" .
e:Other a owl:Class .
e:Child a owl:Class; rdfs:subClassOf e:Root, e:Other .
e:Field a owl:Class .
e:p a owl:ObjectProperty; owl:inverseOf e:inverse; rdfs:domain [owl:unionOf (e:Root e:Other)]; rdfs:range e:Root .
e:inverse a owl:ObjectProperty .
e:sub a owl:ObjectProperty; rdfs:subPropertyOf e:p .
e:value a owl:DatatypeProperty .
e:a a e:Child; rdfs:label "Alpha"; e:p e:b; e:value "Text"@de .
e:b a e:Root; rdfs:label "Beta" .
'''
MANUAL = '''# DruckMetaInfoPO
| Name | Beschreibung | Länge |
| --- | --- | --- |
| Status | Zustand des Drucks | 30 |
| Langbezeichnung | Sichtbarer Name | 50 |

Hinweis: Bei Archivdruck ist keine Änderung erlaubt.

# BuchungPO
| Name | Beschreibung | Länge |
| --- | --- | --- |
| Status | Zustand der Buchung | 10 |

# Ablauf
1. Beleg öffnen.
2. Angaben prüfen.
3. Speichern.

Unbekannte Kennung DB_AUTO_X9 bleibt als Text auffindbar.
'''


class Embedder:
    fingerprint = "test-embedding-v1"

    def __init__(self):
        self.fail = False
        self.calls = 0

    def encode_documents(self, texts):
        self.calls += 1
        if self.fail:
            raise RuntimeError("temporary embedding failure")
        return [[1.0, 0.5, 0.25] for _ in texts]

    def encode_query(self, text):
        return [1.0, 0.5, 0.25]


class TestPipeline(unittest.TestCase):
    store_factory = staticmethod(MemoryStore)

    def setUp(self):
        self.corpus = "test-" + uuid.uuid4().hex
        self.store = self.store_factory()
        self.store.initialize()
        self.embedder = Embedder()
        self.runtime = Runtime(self.store, self.embedder)
        self.index = self.runtime.indexing
        self.retrieval = self.runtime.retrieval
        self.bundle = self.index.register_ontology(OntologyRequest(name="ERP", documents=[OntologyDocument(name="erp.ttl", text=TTL)]))

    def source(self, text=MANUAL, key="manual", **kwargs):
        return self.index.register_source(SourceRequest(corpus_id=self.corpus, source_key=key, name=key, content=text, **kwargs))

    def build(self, sources=None, publish=True, **options):
        sources = sources or [self.source()]
        job = self.index.create_job(IndexRequest(corpus_id=self.corpus, source_ids=[source.id for source in sources], bundle_id=self.bundle.id, options=IndexOptions(use_embeddings=options.pop("use_embeddings", False), **options)))
        job = self.index.run(job.id)
        self.assertEqual(job.state, "succeeded", job.error)
        if publish:
            self.index.publish(PublicationRequest(job_id=job.id))
        return job

    def query(self, question, **kwargs):
        return self.retrieval.retrieve(RetrievalRequest(corpus_id=self.corpus, question=question, **kwargs))

    def test_field_list_is_complete_and_keeps_context(self):
        self.build()
        result = self.query("Welche Felder hat DruckMetaInfoPO?")
        self.assertEqual({r.name for r in result.resources}, {"Status", "Langbezeichnung"})
        self.assertEqual(result.coverage, "complete_for_declared_scope")
        self.assertTrue(any("keine Änderung" in block.text for evidence in result.bundles for block in evidence.blocks))
        self.assertTrue(any("Beschreibung" in block.text for evidence in result.bundles for block in evidence.blocks))

    def test_exact_only_finds_identifier_without_entity(self):
        self.build()
        result = self.query("DB_AUTO_X9", options={"keyword_search": {"mode": "only"}})
        self.assertTrue(result.bundles)
        self.assertEqual(set(result.diagnostics["channels"]), {"keyword"})
        self.assertTrue(result.diagnostics["verified_spans"])

    def test_keyword_off_and_only_with_no_hit(self):
        self.build()
        off = self.query("DruckMetaInfoPO", options={"keyword_search": {"mode": "off"}})
        self.assertNotIn("keyword", off.diagnostics["channels"])
        result = self.query("DoesNotExistPO", options={"keyword_search": {"mode": "only"}})
        self.assertEqual(result.status, "insufficient_evidence")

    def test_only_cannot_bypass_missing_keyword_with_owner(self):
        self.build()
        owner = self.query("Welche Felder hat DruckMetaInfoPO?").query_plan.owner_id
        result = self.query("DoesNotExistPO", plan={"intent": "list", "owner_id": owner}, options={"keyword_search": {"mode": "only"}})
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertFalse(result.resources)

    def test_same_field_name_requires_owner(self):
        self.build()
        result = self.query('Was bedeutet "Status"?')
        self.assertEqual(result.status, "needs_clarification")
        self.assertIn("owner_id", result.missing_context)
        self.assertEqual(len({r.id for r in result.resources if r.name == "Status"}), 2)

    def test_numeric_filter_and_pagination(self):
        self.build()
        result = self.query("Welche Felder hat DruckMetaInfoPO?", plan={"intent": "list", "literal_filter": {"predicate": ERP+"length", "operator": "gt", "value": "40"}})
        self.assertEqual([r.name for r in result.resources], ["Langbezeichnung"])
        first = self.query("Welche Felder hat DruckMetaInfoPO?", options={"page_size": 1})
        second = self.query("Welche Felder hat DruckMetaInfoPO?", options={"page_size": 1, "offset": first.next_offset})
        self.assertEqual(len({r.id for r in first.resources+second.resources}), 2)
        self.assertIsNone(second.next_offset)
        natural = self.query("Welche Felder hat DruckMetaInfoPO mit Länge größer als 40?")
        self.assertEqual([r.name for r in natural.resources], ["Langbezeichnung"])

    def test_resume_rejects_different_embedding_model(self):
        source = self.source()
        job = self.index.create_job(IndexRequest(corpus_id=self.corpus, source_ids=[source.id], bundle_id=self.bundle.id))
        self.embedder.fingerprint = "different-model"
        failed = self.index.run(job.id)
        self.assertEqual(failed.state, "failed")
        self.assertIn("fingerprint", failed.error)

    def test_conflicting_field_definitions_are_reported(self):
        self.build([self.source("# ConflictPO\n| Name | Länge |\n| Status | 30 |\n| Status | 40 |\n")])
        result = self.query('Was ist die Länge von "Status"?')
        self.assertEqual(result.status, "conflicting_evidence")

    def test_phrase_and_normalized_keyword(self):
        self.build([self.source("# SearchPO\nEin a+b Wert und Gross geschrieben.\n")])
        phrase = self.query("wörtlich", options={"keyword_search": {"mode": "only", "terms": [{"text": "a+b", "match": "phrase_exact"}]}})
        self.assertTrue(phrase.bundles)
        normalized = self.query("wörtlich", options={"keyword_search": {"mode": "only", "terms": [{"text": "gross GESCHRIEBEN", "match": "normalized_match"}]}})
        self.assertTrue(normalized.bundles)

    def test_fabricated_generation_citations_fall_back(self):
        self.build()
        class Chat:
            def complete(self, messages, **kwargs):
                return json.dumps({"answer": "Erfundene Antwort", "citations": ["invented"]})
        self.retrieval.chat = Chat()
        answer = self.retrieval.answer(AnswerRequest(corpus_id=self.corpus, question="DruckMetaInfoPO", generate=True))
        self.assertFalse(answer.generated)
        self.assertNotIn("Erfundene Antwort", answer.answer)

    def test_schema_multiple_parents_and_inverse_graph(self):
        self.build()
        result = self.query("Unterklassen Root", plan={"intent": "schema", "schema_iri": "urn:test:Root"})
        self.assertEqual([term.iri for term in result.schema_terms], ["urn:test:Child"])
        graph = self.query("Vorgänger", plan={"intent": "graph", "anchor_ids": ["urn:test:b"], "steps": [{"predicate": "urn:test:inverse", "target_types": ["urn:test:Other"]}]})
        self.assertIn("urn:test:a", {r.id for r in graph.resources})
        self.assertEqual(graph.facts[0].authority, "ontology")
        self.assertFalse(graph.facts[0].evidence_ids)

    def test_procedure_has_source_order(self):
        self.build()
        result = self.query("Welche Schritte enthält Ablauf?")
        self.assertEqual([r.name[:2] for r in result.resources], ["1.", "2.", "3."])

    def test_release_filter_and_snapshot_consistency(self):
        old = self.source("# ReleasePO\nAlter Inhalt.\n", release="1")
        new = self.source("# ReleasePO\nNeuer Inhalt.\n", release="2")
        job = self.build([old, new])
        result = self.query("ReleasePO", release="2")
        self.assertTrue(result.bundles)
        self.assertTrue(all(block.source_id == new.id for evidence in result.bundles for block in evidence.blocks))
        self.assertTrue(all(r.release in {"2", None} for r in result.resources))
        with self.assertRaises(ConflictError):
            self.query("ReleasePO", snapshot_id=job.id, bundle_id="wrong")

    def test_publication_compare_and_swap_and_old_snapshot(self):
        first = self.build()
        second = self.build([self.source("# NewPO\nNeuer Inhalt.")], publish=False)
        with self.assertRaises(ConflictError):
            self.index.publish(PublicationRequest(job_id=second.id))
        self.index.publish(PublicationRequest(job_id=second.id, expected_snapshot_id=first.id))
        self.assertEqual(self.store.active_snapshot(self.corpus), second.id)
        self.assertTrue(self.query("DruckMetaInfoPO", snapshot_id=first.id).bundles)
        self.assertFalse(self.query("DruckMetaInfoPO", options={"keyword_search": {"mode": "only"}}).bundles)

    def test_embeddings_resume_without_publishing_failed_work(self):
        source = self.source()
        job = self.index.create_job(IndexRequest(corpus_id=self.corpus, source_ids=[source.id], bundle_id=self.bundle.id))
        self.embedder.fail = True
        failed = self.index.run(job.id)
        self.assertEqual(failed.state, "failed")
        self.assertFalse(failed.completed_sources)
        with self.assertRaises(ConflictError):
            self.index.publish(PublicationRequest(job_id=job.id))
        self.embedder.fail = False
        self.store.transition(job.id, "pending")
        resumed = self.index.run(job.id)
        self.assertEqual(resumed.state, "succeeded", resumed.error)
        self.assertEqual(resumed.embedding_dimensions, 3)
        self.index.publish(PublicationRequest(job_id=job.id))
        result = self.query("DruckMetaInfoPO")
        self.assertIn("vector", result.diagnostics["channels"])
        self.assertTrue(all(not block.embedding for evidence in result.bundles for block in evidence.blocks))

    def test_bad_table_blocks_publication_unless_partial_allowed(self):
        source = self.source("# TablePO\n| Name | Beschreibung |\n| X | zu | viele |\n")
        job = self.build([source], publish=False)
        with self.assertRaises(ConflictError):
            self.index.publish(PublicationRequest(job_id=job.id))
        self.build([source], allow_partial=True)
        self.assertEqual(self.query("TablePO").status, "partial")

    def test_reviewed_condition_requires_situation(self):
        source = self.source(assertions=[{"subject_name": "Status", "owner_name": "DruckMetaInfoPO", "predicate": ERP+"editable", "object": {"kind": "literal", "value": "false", "datatype": "http://www.w3.org/2001/XMLSchema#boolean"}, "quote": "Bei Archivdruck ist keine Änderung erlaubt.", "condition": {"op": "eq", "key": "archive", "value": True}}])
        self.build([source])
        owner = self.query("Welche Felder hat DruckMetaInfoPO?").query_plan.owner_id
        missing = self.query('Darf ich "Status" ändern?', owner_id=owner)
        self.assertIn("archive", missing.missing_context)
        ready = self.query('Darf ich "Status" ändern?', owner_id=owner, situation={"archive": True})
        self.assertFalse(ready.missing_context)
        self.assertIn(True, ready.diagnostics["applicability"].values())

    def test_shacl_violation_prevents_publication(self):
        shapes = '''@prefix sh: <http://www.w3.org/ns/shacl#> .
<urn:shape> a sh:NodeShape; sh:targetClass <urn:test:Field>; sh:property [sh:path <urn:test:missing>; sh:minCount 1] .'''
        self.bundle = self.index.register_ontology(OntologyRequest(name="shaped", documents=[OntologyDocument(name="erp", text=TTL)], shapes=[OntologyDocument(name="shapes", text=shapes)]))
        job = self.build(publish=False, class_mapping={"field": "urn:test:Field"})
        self.assertTrue(any(f.severity == "error" for f in job.findings))
        with self.assertRaises(ConflictError):
            self.index.publish(PublicationRequest(job_id=job.id))

    def test_extractive_answer_contains_exceptions_and_valid_citations(self):
        self.build()
        answer = self.retrieval.answer(AnswerRequest(corpus_id=self.corpus, question="Welche Felder hat DruckMetaInfoPO?"))
        self.assertIn("keine Änderung", answer.answer)
        self.assertTrue(answer.citations)
        self.assertFalse(answer.generated)


class TestContracts(unittest.TestCase):
    def test_schema_type_unknown_and_explicit_disjoint_violation(self):
        from graphRagPipeline.core.application.ontologyRag.models import Fact, Resource, Value
        bundle = compile_ontology(OntologyRequest(name="types", documents=[OntologyDocument(name="types", text=TTL+'\n<urn:test:Field> <http://www.w3.org/2002/07/owl#disjointWith> <urn:test:Root> .')]))
        resources = [Resource(id="a", name="a", kind="field", types=["urn:test:Field"]), Resource(id="b", name="b", kind="individual", types=["urn:test:Root"])]
        fact = Fact(id="fact", subject="b", predicate="urn:test:p", object=Value(kind="resource", value="a"))
        findings = validate_facts(bundle, resources, [fact])
        self.assertEqual(fact.validation, "violation")
        self.assertEqual(findings[0].severity, "error")
        resources[0].types = []
        self.assertFalse(validate_facts(bundle, resources, [fact]))
        self.assertEqual(fact.validation, "unknown")

    def test_ontology_identity_original_rdf_and_open_world(self):
        request = OntologyRequest(name="same", documents=[OntologyDocument(name="schema", text=TTL)])
        first = compile_ontology(request)
        second = compile_ontology(request.model_copy(update={"documents": [OntologyDocument(name="schema", text=TTL+'\n<urn:test:Extra> a <http://www.w3.org/2002/07/owl#Class> .')]}))
        self.assertNotEqual(first.id, second.id)
        self.assertTrue(isomorphic(Graph().parse(data=TTL, format="turtle"), Graph().parse(data=first.rdf_turtle, format="turtle")))
        self.assertTrue({"urn:test:Root", "urn:test:Other"} <= ancestors(first, "urn:test:Child"))
        self.assertIsNone(compatible(first, ["urn:test:Field"], {"kind": "named", "iri": "urn:test:Root"}))

    def test_external_import_and_unsupported_required_constraint(self):
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            compile_ontology(OntologyRequest(name="x", documents=[OntologyDocument(name="x", text='<urn:x> <http://www.w3.org/2002/07/owl#imports> <https://example.invalid/never-fetch> .')]))
        with self.assertRaisesRegex(ValueError, "Required"):
            compile_ontology(OntologyRequest(name="x", documents=[OntologyDocument(name="x", text=TTL+'\n<urn:x> <http://www.w3.org/2002/07/owl#sameAs> <urn:y> .')], required_capabilities=["http://www.w3.org/2002/07/owl#sameAs"]))

    def test_keyword_boundaries_and_explicit_normalization(self):
        text = "DruckMetaInfoPO DruckMetaInfoPOExtra foo.DruckMetaInfoPO status STATUS"
        self.assertEqual(len(literal_spans(text, KeywordTerm(text="DruckMetaInfoPO"))), 1)
        self.assertEqual(len(literal_spans(text, KeywordTerm(text="Status", match="token_exact"))), 0)
        self.assertEqual(len(literal_spans(text, KeywordTerm(text="Status", match="normalized_match"))), 2)
        self.assertEqual(literal_spans("a+b (x)", KeywordTerm(text="a+b", match="phrase_exact")), [(0, 3)])

    def test_block_ids_preserve_occurrences_and_original_spans(self):
        source = create_source(SourceRequest(corpus_id="x", source_key="x", name="x", content="# A\nGleicher Text\n\n# A\nGleicher Text\n"))
        blocks, _ = parse_source(source)
        self.assertEqual(len(blocks), len({block.id for block in blocks}))
        for block in blocks:
            self.assertEqual(block.text, source.content[block.start:block.end])

    def test_condition_unknown_is_not_false(self):
        self.assertEqual(evaluate_condition({"op": "eq", "key": "x", "value": True}, {}), (None, {"x"}))
        self.assertEqual(evaluate_condition({"op": "eq", "key": "x", "value": True}, {"x": 1}), (None, {"x"}))
        expression = {"op": "all", "args": [{"op": "eq", "key": "x", "value": True}, {"op": "eq", "key": "y", "value": True}]}
        self.assertEqual(evaluate_condition(expression, {"x": False}), (False, set()))

    def test_expired_worker_is_fenced_and_cancel_can_resume(self):
        clock = [100.0]
        store = MemoryStore(clock=lambda: clock[0])
        index = Runtime(store).indexing
        bundle = index.register_ontology(OntologyRequest(name="x"))
        source = index.register_source(SourceRequest(corpus_id="x", source_key="x", name="x", content="Text"))
        job = index.create_job(IndexRequest(corpus_id="x", source_ids=[source.id], bundle_id=bundle.id, options={"use_embeddings": False}))
        old = store.claim(job.id, seconds=1)
        clock[0] = 102
        new = store.claim(job.id)
        self.assertGreater(new.epoch, old.epoch)
        with self.assertRaises(ConflictError):
            store.write_items(old, "block", [{"id": "stale"}])
        store.transition(job.id, "cancelled")
        with self.assertRaises(ConflictError):
            store.checkpoint(new)
        store.transition(job.id, "pending")
        self.assertEqual(index.run(job.id).state, "succeeded")

    def test_api_roundtrip_and_errors(self):
        runtime = Runtime(MemoryStore())
        app = FastAPI()
        app.include_router(ontologyRagRouter)
        app.dependency_overrides[get_runtime] = lambda: runtime
        with TestClient(app) as client:
            base = "/ontologyRag"
            bundle = client.post(base+"/ontologies", json={"name": "ERP"}).json()
            self.assertEqual(client.post(base+"/ontologies", json={"name": "broken", "documents": [{"name": "bad.ttl", "text": "not valid turtle"}]}).status_code, 422)
            source = client.post(base+"/sources", json={"corpus_id": "api", "source_key": "m", "name": "m", "content": MANUAL}).json()
            self.assertNotIn("content", source)
            response = client.post(base+"/index-jobs", json={"corpus_id": "api", "bundle_id": bundle["id"], "source_ids": [source["id"]], "options": {"use_embeddings": False}})
            self.assertEqual(response.status_code, 202, response.text)
            id_ = response.json()["id"]
            runtime.indexing.run(id_)
            self.assertEqual(client.post(base+"/publications", json={"job_id": id_}).status_code, 200)
            result = client.post(base+"/retrieve", json={"corpus_id": "api", "question": "DruckMetaInfoPO"})
            self.assertEqual(result.status_code, 200, result.text)
            block = result.json()["bundles"][0]["blocks"][0]
            self.assertEqual(client.get(base+f'/evidence/{id_}/{block["id"]}', params={"corpus_id": "api"}).status_code, 200)
            self.assertEqual(client.get(base+f'/evidence/{id_}/{block["id"]}', params={"corpus_id": "other"}).status_code, 404)
            self.assertEqual(client.post(base+"/retrieve", json={"corpus_id": "unknown", "question": "x"}).status_code, 404)
            self.assertEqual(client.post(base+"/retrieve", json={"corpus_id": "api", "question": "x", "options": {"keyword_search": {"mode": "wrong"}}}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
