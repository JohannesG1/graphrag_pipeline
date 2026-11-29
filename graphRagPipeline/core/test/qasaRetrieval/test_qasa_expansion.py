import unittest
from unittest.mock import Mock

from qasaRetrieval.expansion import _DESCRIPTIONS_QUERY, _RANKING_QUERY, _SIMILARITY_QUERY, _TOPOLOGY_QUERY
from qasaRetrieval.storage import Neo4jQasaGraphReader
from utils.retrieval_budget import RetrievalTimeout, current_budget, retrieval_budget


class ExpansionDatabase:
    def __init__(self, edges, scores):
        self.edges = edges
        self.scores = scores
        self.calls = []
        self.cancel_after_scores = False

    def execute_query(self, query, params, *, timeout_seconds=None):
        self.calls.append((query, params, timeout_seconds))
        if query == _TOPOLOGY_QUERY:
            rows = []
            for item in params["frontier"]:
                for source, target, relation, _weight in self.edges:
                    if item["id"] not in (source, target):
                        continue
                    neighbour = target if source == item["id"] else source
                    rows.append({"source_position": item["position"], "source_id": item["id"], "target_element_id": neighbour, "relation_element_id": relation})
            return rows
        if query == _SIMILARITY_QUERY:
            if self.cancel_after_scores:
                current_budget().cancelled.set()
            return [{"target_element_id": target, "normalized_similarity": self.scores[target]} for target in params["target_ids"] if self.scores.get(target) is not None]
        if query == _RANKING_QUERY:
            return [{"relation_element_id": relation, "relation_id": relation, "weight": weight,
                     "source_element_id": source, "source_id": source,
                     "target_element_id": target, "target_id": target}
                    for source, target, relation, weight in self.edges if relation in params["relation_ids"]]
        if query == _DESCRIPTIONS_QUERY:
            return [{"relation_element_id": relation, "description": "description", "keywords": [relation]} for relation in params["relation_ids"]]
        raise AssertionError(query)

    def parameters(self, query, key):
        return [value for statement, params, _timeout in self.calls if statement == query for value in params[key]]


class QasaExpansionTest(unittest.TestCase):
    def test_unselected_and_ineligible_targets_are_cached_across_sources(self):
        db = ExpansionDatabase([("a", "best", "r1", 1), ("a", "shared", "r2", 1), ("a", "invalid", "r3", 1),
                                ("b", "shared", "r4", 1), ("b", "invalid", "r5", 1)], {"best": .9, "shared": .7, "invalid": None})
        reader = Neo4jQasaGraphReader(db, query_timeout_seconds=12)
        cache = {}
        self.assertEqual(reader.expand([("a", 1)], [1], True, 1, similarity_cache=cache)[0].target_id, "best")
        self.assertEqual(reader.expand([("b", 1)], [1], True, 1, similarity_cache=cache)[0].target_id, "shared")
        self.assertEqual(db.parameters(_SIMILARITY_QUERY, "target_ids"), ["best", "shared", "invalid"])
        self.assertTrue(all(timeout == 12 for _, _, timeout in db.calls))

    def test_all_cutoff_ties_reach_weight_and_identifier_ordering(self):
        db = ExpansionDatabase([("a", "top", "top", 1), ("a", "b", "r-z", 2), ("a", "b", "r-a", 2),
                                ("a", "c", "r-c", 2), ("a", "d", "r-d", 1), ("a", "low", "low", 100)],
                               {"top": .95, "b": .8, "c": .8, "d": .8, "low": .79})
        result = Neo4jQasaGraphReader(db).expand([("a", 1)], [1], True, 3)
        self.assertEqual([edge.relation_id for edge in result], ["top", "r-a", "r-z"])
        self.assertEqual(set(db.parameters(_RANKING_QUERY, "relation_ids")), {"top", "r-a", "r-z", "r-c", "r-d"})
        self.assertEqual(db.parameters(_DESCRIPTIONS_QUERY, "relation_ids"), ["top", "r-a", "r-z"])

    def test_order_uses_unclipped_similarity_and_handles_reverse_edges(self):
        db = ExpansionDatabase([("higher", "a", "r1", 1), ("lower", "a", "r2", 99)], {"higher": .4, "lower": .2})
        result = Neo4jQasaGraphReader(db).expand([("a", 1)], [1], True, 1)
        self.assertEqual(result[0].target_id, "higher")
        self.assertEqual(result[0].gate, 0)
        self.assertEqual(result[0].relation_description, "r1")

    def test_uniform_ablation_keeps_missing_embeddings_and_null_weight_order(self):
        db = ExpansionDatabase([("a", "missing", "r1", None), ("a", "valid", "r2", 99)], {"valid": .9})
        result = Neo4jQasaGraphReader(db).expand([("a", 1)], [1], False, 1)
        self.assertEqual(result[0].target_id, "missing")
        self.assertEqual(result[0].gate, 1)
        self.assertEqual(db.parameters(_SIMILARITY_QUERY, "target_ids"), [])

    def test_batching_preserves_every_source_and_shares_gate_cache(self):
        db = ExpansionDatabase([(f"s{i}", "common", f"r{i}", 1) for i in range(35)], {"common": .8})
        result = Neo4jQasaGraphReader(db).expand([(f"s{i}", 1) for i in range(35)], [1], True, 1)
        self.assertEqual([edge.source_id for edge in result], [f"s{i}" for i in range(35)])
        self.assertEqual(db.parameters(_SIMILARITY_QUERY, "target_ids"), ["common"])
        self.assertEqual(len(db.parameters(_TOPOLOGY_QUERY, "frontier")), 35)

    def test_target_batches_do_not_drop_candidates(self):
        db = ExpansionDatabase([("a", f"t{i}", f"r{i}", 1) for i in range(1100)], {f"t{i}": .6+i/10000 for i in range(1100)})
        result = Neo4jQasaGraphReader(db).expand([("a", 1)], [1], True, 2)
        self.assertEqual([edge.target_id for edge in result], ["t1099", "t1098"])
        self.assertEqual(len(db.parameters(_SIMILARITY_QUERY, "target_ids")), 1100)
        self.assertEqual(len(db.parameters(_RANKING_QUERY, "relation_ids")), 2)

    def test_separate_expansions_do_not_share_cache_by_default(self):
        db = ExpansionDatabase([("a", "b", "r", 1)], {"b": .8})
        reader = Neo4jQasaGraphReader(db)
        reader.expand([("a", 1)], [1], True, 1)
        db.scores["b"] = .7
        self.assertAlmostEqual(reader.expand([("a", 1)], [2], True, 1)[0].gate, .4)
        self.assertEqual(db.parameters(_SIMILARITY_QUERY, "target_ids"), ["b", "b"])

    def test_cancellation_stops_before_the_next_score_batch(self):
        db = ExpansionDatabase([("a", f"t{i}", f"r{i}", 1) for i in range(600)], {f"t{i}": .8 for i in range(600)})
        db.cancel_after_scores = True
        with self.assertRaises(RetrievalTimeout), retrieval_budget("qasa", 2):
            Neo4jQasaGraphReader(db).expand([("a", 1)], [1], True, 1)
        self.assertEqual(len(db.parameters(_SIMILARITY_QUERY, "target_ids")), 512)
        self.assertEqual(db.parameters(_RANKING_QUERY, "relation_ids"), [])


class ActiveEdgeFilterTest(unittest.TestCase):
    def test_resolved_ids_keep_activations_and_element_id_fallbacks(self):
        connection = Mock()
        connection.execute_query.side_effect = [
            [{"input_id": "logical-a", "entity_id": "logical-a", "element_id": "4:a"},
             {"input_id": "4:b", "entity_id": "4:b", "element_id": "4:b"},
             {"input_id": "4:c", "entity_id": "logical-c", "element_id": "4:c"}],
            [],
        ]
        reader = Neo4jQasaGraphReader(connection, query_timeout_seconds=13)
        reader.get_active_edges({"logical-a": 1, "4:b": .5, "4:c": .2, "missing": .1}, 10)
        params = connection.execute_query.call_args.args[1]
        self.assertEqual(params["target_by_element"], {
            "4:a": {"id": "logical-a", "activation": 1}, "4:b": {"id": "4:b", "activation": .5},
        })
        self.assertEqual(params["active"][-1], {"element_id": "4:c", "id": "logical-c", "activation": .2})
        self.assertTrue(all(call.kwargs["timeout_seconds"] == 13 for call in connection.execute_query.call_args_list))

    def test_missing_active_nodes_do_not_expand_the_graph(self):
        connection = Mock()
        connection.execute_query.return_value = []
        self.assertEqual(Neo4jQasaGraphReader(connection).get_active_edges({"missing": 1}, 10), ([], False))
        connection.execute_query.assert_called_once()
