import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

from hippoRag2Ogr2Retrieval.models import OntologyQueryPlan
from pathRagOntologyRetrieval.models import OntologyHop, PathOntologyDiagnostics, PathOntologySettings
from pathRagOntologyRetrieval.search import CandidatePath, OntologySearch
from lightRag.models import LightRagChunk, LightRagEntity, QueryKeywords
from pathRagRetrieval.models import PathRagRetrieval
from ontology_path_fixtures import VERSION, assertion, build, plan
from utils.retrieval_budget import RetrievalTimeout


class OntologyRetrievalTest(unittest.TestCase):
    def test_off_matches_native_and_never_calls_overlay_or_planner(self):
        retriever = build(noise=True)
        retriever.store, retriever.planner = Mock(), Mock()
        native = retriever.native.retrieve("q", enable_rerank=False)
        actual = retriever.retrieve("q", enable_rerank=False, settings=PathOntologySettings(mode="off", expand_targets=True, evidence_selection=True, render_ontology=True))
        self.assertEqual(PathRagRetrieval.model_validate(actual.model_dump()).model_dump(exclude={"execution"}), native.model_dump(exclude={"execution"}))
        self.assertEqual(actual.ontology.fallback_reason, "disabled")
        self.assertFalse(retriever.store.mock_calls)
        self.assertFalse(retriever.planner.mock_calls)

    def test_guidance_rescues_path_before_neighbour_cap(self):
        retriever = build(cap=1, noise=True)
        late = retriever.retrieve("q", settings=PathOntologySettings(mode="rerank"), enable_rerank=False)
        early = retriever.retrieve("q", settings=PathOntologySettings(mode="guided"), enable_rerank=False)
        self.assertFalse(any("director" in path.entity_ids for path in late.paths))
        self.assertEqual(early.paths[0].entity_ids, ["film", "director", "place"])
        self.assertGreater(early.ontology.neighbour_selections_changed, 0)
        self.assertGreater(early.ontology.boosted_transitions, 0)

    def test_unknown_answer_is_reached_only_with_target_expansion(self):
        retriever = build(seeds=("film",))
        closed = retriever.retrieve("q", enable_rerank=False)
        expanded = retriever.retrieve("q", enable_rerank=False, settings=PathOntologySettings(expand_targets=True))
        self.assertEqual(closed.paths, [])
        self.assertEqual(expanded.paths[0].entity_ids, ["film", "director", "place"])
        self.assertTrue(expanded.paths[0].expanded_target)

    def test_subclasses_satisfy_person_and_place_constraints(self):
        result = build(seeds=("film",)).retrieve("q", settings=PathOntologySettings(expand_targets=True))
        self.assertTrue(all(hop.compatible for hop in result.paths[0].ontology_hops))

    def test_unknown_types_are_neutral_and_do_not_create_answer_targets(self):
        retriever = build(seeds=("film",))
        retriever.store.types = {}
        result = retriever.retrieve("q", settings=PathOntologySettings(expand_targets=True))
        self.assertEqual(result.paths, [])
        search = self.search(retriever)
        hop = search.hop("film", "director", plan().paths[0].steps[0])
        self.assertEqual(hop.multiplier, 1.0)
        self.assertFalse(hop.compatible)

    def test_assertion_direction_overrides_native_endpoint_order(self):
        retriever = build(seeds=("director",))
        incoming = plan(("director",), [{"predicate": "directed_by", "direction": "incoming", "expected_target_types": ["film"]}])
        result = retriever.retrieve("q", plan=incoming, settings=PathOntologySettings(expand_targets=True, evidence_selection=True, render_ontology=True))
        self.assertEqual(result.paths[0].entity_ids, ["director", "film"])
        self.assertEqual(result.paths[0].ontology_hops[0].direction, "incoming")
        self.assertIn("<-[directed_by;", result.context)

    def test_wrong_direction_does_not_complete_a_plan(self):
        retriever = build(seeds=("film",))
        wrong = plan(steps=[{"predicate": "directed_by", "direction": "incoming", "expected_target_types": ["creative_work"]}])
        result = retriever.retrieve("q", plan=wrong, settings=PathOntologySettings(expand_targets=True))
        self.assertEqual(result.paths, [])

    def test_unverified_and_schema_invalid_assertions_do_not_steer(self):
        for key, value in [("evidence_status", "unverified"), ("validation_status", "domain_range_violation")]:
            with self.subTest(key=key):
                retriever = build()
                retriever.store.assertions = [item.model_copy(update={key: value}) for item in retriever.store.assertions]
                native = retriever.native.retrieve("q", enable_rerank=False)
                result = retriever.retrieve("q", enable_rerank=False)
                self.assertEqual(result.context, native.context)
                self.assertEqual(result.ontology.fallback_reason, "no_usable_annotations")

    def test_missing_overlay_matches_native(self):
        retriever = build(noise=True)
        retriever.store.assertions = []
        native = retriever.native.retrieve("q", enable_rerank=False)
        result = retriever.retrieve("q", enable_rerank=False)
        self.assertEqual(result.context, native.context)
        self.assertEqual([path.reliability for path in result.paths], [path.reliability for path in native.paths])

    def test_overlay_cannot_add_edges_absent_from_native_graph(self):
        retriever = build(seeds=("film",))
        retriever.store.assertions.append(assertion("film", "located_in", "place"))
        request_plan = plan(steps=[{"predicate": "located_in", "direction": "outgoing", "expected_target_types": ["place"]}])
        result = retriever.retrieve("q", plan=request_plan, settings=PathOntologySettings(expand_targets=True))
        self.assertFalse(any(path.entity_ids == ["film", "place"] for path in result.paths))
        self.assertGreater(result.ontology.ignored_non_native_assertions, 0)

    def test_parallel_predicates_keep_distinct_fact_paths(self):
        retriever = build(seeds=("film", "director"))
        retriever.store.assertions.append(assertion("film", "written_by", "director"))
        first = plan(steps=[{"predicate": "directed_by", "direction": "outgoing", "expected_target_types": ["person"]}])
        second = plan(steps=[{"predicate": "written_by", "direction": "outgoing", "expected_target_types": ["person"]}])
        first.paths.extend(second.paths)
        result = retriever.retrieve("q", plan=first)
        pairs = [path for path in result.paths if set(path.entity_ids) == {"film", "director"}]
        self.assertEqual({path.ontology_hops[0].assertion.predicate for path in pairs}, {"directed_by", "written_by"})
        self.assertEqual(len({path.path_id for path in pairs}), 2)

    def test_evidence_selection_uses_relation_sources_not_mentions(self):
        result = build().retrieve("q", top_k_chunks=2, enable_rerank=False, settings=PathOntologySettings(evidence_selection=True, render_ontology=True))
        self.assertEqual({item.chunk.id for item in result.chunks}, {"fact-directed_by", "fact-born_in"})
        self.assertEqual(result.ontology.fully_supported_paths, 1)
        self.assertIn("sources=fact-directed_by", result.context)
        self.assertIn("sources=fact-born_in", result.context)

    def test_rendering_does_not_claim_unselected_evidence(self):
        result = build().retrieve("q", top_k_chunks=1, enable_rerank=False, settings=PathOntologySettings(evidence_selection=True, render_ontology=True))
        self.assertNotIn("-----Relational Paths-----", result.context)
        self.assertEqual(result.ontology.fully_supported_paths, 0)

    def test_context_budget_never_renders_facts_without_source_blocks(self):
        result = build().retrieve("q", max_context_characters=45, settings=PathOntologySettings(evidence_selection=True, render_ontology=True))
        self.assertLessEqual(len(result.context), 45)
        self.assertTrue(result.ontology.context_truncated)
        self.assertNotIn("directed_by", result.context)

    def test_missing_chunks_are_filled_from_remaining_evidence(self):
        retriever = build()
        retriever.store.assertions[0].source_chunk_ids.append("missing")
        result = retriever.retrieve("q", top_k_chunks=2, enable_rerank=False, settings=PathOntologySettings(evidence_selection=True))
        self.assertEqual(len(result.chunks), 2)
        self.assertNotIn("missing", {item.chunk.id for item in result.chunks})

    def test_planner_failure_falls_back_without_repeating_keyword_extraction(self):
        retriever = build()
        retriever.planner.plan.side_effect = ValueError("bad JSON")
        result = retriever.retrieve("q")
        self.assertTrue(result.paths)
        self.assertEqual(retriever.native.query_analyzer.analyze.call_count, 1)
        self.assertEqual(result.ontology.fallback_reason, "ontology_error:ValueError")

    def test_deadline_is_not_swallowed_by_fallback(self):
        retriever = build()
        retriever.planner.plan.side_effect = RetrievalTimeout("deadline")
        with self.assertRaises(RetrievalTimeout):
            retriever.retrieve("q")

    def test_explicit_plan_rejects_unknown_anchors(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            build().retrieve("q", plan=plan(("invented",)))

    def test_permutation_is_repeatable_and_request_local(self):
        retriever = build(noise=True)
        settings = PathOntologySettings(mode="permuted", permutation_seed=8)
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda _: retriever.retrieve("q", settings=settings), range(3)))
        self.assertEqual([path.model_dump() for path in results[0].paths], [path.model_dump() for path in results[1].paths])
        self.assertEqual(retriever.store.types["director"], ["director"])
        self.assertEqual(retriever.native.prepared_graph.neighbours("film")[0][0], "noise")

    def test_each_source_annotation_is_loaded_once_per_request(self):
        retriever = build(noise=True)
        retriever.retrieve("q")
        self.assertEqual(len(retriever.store.incident_calls), len(set(retriever.store.incident_calls)))

    def test_no_plan_can_still_use_evidence_selection(self):
        retriever = build()
        retriever.planner.plan.return_value = OntologyQueryPlan()
        result = retriever.retrieve("q", settings=PathOntologySettings(evidence_selection=True))
        self.assertTrue(result.chunks)
        self.assertTrue(all(item.chunk.id.startswith("fact-") for item in result.chunks))

    def test_zero_strength_is_a_native_control_without_other_features(self):
        retriever = build(noise=True)
        native = retriever.native.retrieve("q")
        result = retriever.retrieve("q", settings=PathOntologySettings(strength=0))
        self.assertEqual(result.context, native.context)
        retriever.planner.plan.assert_not_called()

    def test_flow_is_shared_by_ontology_weights_before_downstream_pruning(self):
        retriever = build()
        search = self.search(retriever)
        def hop(source, target, multiplier):
            return OntologyHop(source_entity_id=source, target_entity_id=target, multiplier=multiplier)
        preferred = CandidatePath(("s", "a", "t"), [hop("s", "a", 1.5), hop("a", "t", 1)])
        weak = CandidatePath(("s", "b", "t"), [hop("s", "b", 0.5), hop("b", "t", 1)])
        search.flow_scores([preferred, weak])
        self.assertAlmostEqual(preferred.flow, (0.75 + 0.75 * 0.8) / 2)
        self.assertAlmostEqual(weak.flow, 0.25 / 2)

    def test_missing_all_evidence_chunks_falls_back_to_entity_sources(self):
        retriever = build()
        for chunk_id in list(retriever.native.storage.chunks):
            if chunk_id.startswith("fact-"):
                del retriever.native.storage.chunks[chunk_id]
        result = retriever.retrieve("q", settings=PathOntologySettings(evidence_selection=True))
        self.assertTrue(result.chunks)
        self.assertTrue(all(item.chunk.id.startswith("mention-") for item in result.chunks))

    def test_comparison_keeps_both_disconnected_anchor_branches(self):
        retriever = build(seeds=("film",))
        native = retriever.native
        native.query_analyzer.analyze.return_value = QueryKeywords(low_level_keywords=["Film", "Other"])
        for entity_id, name, entity_type in [("other", "Other", "film"), ("other-director", "Other Director", "person")]:
            native.storage.upsert_entity(LightRagEntity(id=entity_id, name=name, description="", embedding=[0, 1]))
            retriever.store.types[entity_id] = [entity_type]
        native.prepared_graph.adjacency["other"] = [("other-director", 1)]
        native.prepared_graph.adjacency["other-director"] = [("other", 1)]
        retriever.store.assertions.append(assertion("other", "directed_by", "other-director", ["other-fact"]))
        native.storage.chunks["other-fact"] = LightRagChunk(id="other-fact", document_id="other-doc", document_name="Other", position=0, text="Other director evidence")
        shared = plan(("film", "other"), [{"predicate": "directed_by", "direction": "outgoing", "expected_target_types": ["person"]}], "comparison")
        native.reranker = Mock()
        native.reranker.rerank.side_effect = lambda question, chunks, top_k: list(reversed(chunks))[:top_k]
        result = retriever.retrieve("q", plan=shared, top_k_chunks=2, top_k_paths=2,
                                    settings=PathOntologySettings(expand_targets=True, evidence_selection=True))
        self.assertEqual(result.ontology.selected_anchors, ["film", "other"])
        self.assertEqual({item.chunk.id for item in result.chunks}, {"fact-directed_by", "other-fact"})
        self.assertEqual(result.ontology.fully_supported_paths, 2)
        native.reranker.rerank.assert_called_once()

    def test_class_permutation_changes_semantics_without_changing_topology(self):
        retriever = build(seeds=("film",))
        native_edges = dict(retriever.native.prepared_graph.adjacency)
        regular = retriever.retrieve("q", settings=PathOntologySettings(expand_targets=True))
        permuted = retriever.retrieve("q", settings=PathOntologySettings(mode="permuted", expand_targets=True))
        self.assertTrue(regular.paths)
        self.assertFalse(permuted.paths)
        self.assertEqual(retriever.native.prepared_graph.adjacency, native_edges)

    def test_annotations_from_another_version_are_ignored(self):
        retriever = build()
        retriever.store.assertions = [item.model_copy(update={"ontology_version": "old"}) for item in retriever.store.assertions]
        result = retriever.retrieve("q")
        self.assertEqual(result.ontology.fallback_reason, "no_usable_annotations")

    @staticmethod
    def search(retriever):
        settings = PathOntologySettings()
        return OntologySearch(retriever.native, retriever.native.prepared_graph, retriever.store, retriever.ontology, settings, PathOntologyDiagnostics(settings=settings, ontology_version=VERSION))


if __name__ == "__main__":
    unittest.main()
