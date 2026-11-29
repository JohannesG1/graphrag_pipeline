from __future__ import annotations

import json
import unittest

from Indexing_onthologie.extraction import (
    OntologyGraphCreator,
    _merged_raw,
    _RawEntity,
    _RawGraph,
    _RawRelation,
    raw_ontology_graph,
)
from Indexing_onthologie.ontology import HEAVY_ONTOLOGY


def _payload(entities: list[dict], relations: list[dict]) -> str:
    return json.dumps({"entities": entities, "relations": relations})


def _entity(name: str, type_key: str = "person") -> dict:
    return {
        "name": name,
        "types": [type_key],
        "aliases": [],
        "description": f"Beschreibung {name}",
        "evidence": name,
    }


def _relation(source: str, predicate: str, target: str) -> dict:
    return {
        "source": source,
        "predicate": predicate,
        "target": target,
        "keywords": [],
        "description": f"{source} {predicate} {target}",
        "evidence": f"{source} {predicate} {target}",
    }


class _ScriptedClient:
    """Gibt der Reihe nach feste Antworten und merkt sich die Prompts."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.calls: list[list[dict]] = []

    def complete(self, messages, temperature=0.0, max_tokens=None):
        self.calls.append(messages)
        if not self.answers:
            raise AssertionError("mehr Modellaufrufe als vorgesehen")
        return self.answers.pop(0)


class MergeTests(unittest.TestCase):
    def test_known_entity_is_not_added_twice(self) -> None:
        accepted = _RawGraph(entities=[_RawEntity(name="Freddie Mercury")])
        additions = _RawGraph(entities=[_RawEntity(name="freddie  mercury")])

        merged = _merged_raw(accepted, additions)

        self.assertEqual(len(merged.entities), 1)

    def test_same_triple_is_not_added_twice(self) -> None:
        relation = _RawRelation(
            source="A", predicate="born_in", target="B"
        )
        merged = _merged_raw(
            _RawGraph(relations=[relation]), _RawGraph(relations=[relation])
        )

        self.assertEqual(len(merged.relations), 1)

    def test_a_new_predicate_between_the_same_pair_is_kept(self) -> None:
        merged = _merged_raw(
            _RawGraph(relations=[_RawRelation(source="A", predicate="born_in", target="B")]),
            _RawGraph(relations=[_RawRelation(source="A", predicate="died_in", target="B")]),
        )

        self.assertEqual(len(merged.relations), 2)


class GleaningTests(unittest.TestCase):
    def test_second_pass_additions_reach_the_graph(self) -> None:
        client = _ScriptedClient(
            [
                _payload([_entity("Freddie Mercury")], []),
                _payload(
                    [_entity("Zanzibar", "city")],
                    [_relation("Freddie Mercury", "born_in", "Zanzibar")],
                ),
                _payload([], []),
            ]
        )
        creator = OntologyGraphCreator(client, HEAVY_ONTOLOGY, max_gleaning=2)

        graph = creator.create("Freddie Mercury born_in Zanzibar", "Freddie Mercury")

        names = {item.name for item in graph.entities}
        self.assertIn("Zanzibar", names)
        self.assertEqual(len(graph.relationships), 1)
        self.assertEqual(graph.relationships[0].predicate, "born_in")

    def test_validation_sees_entities_found_in_the_second_pass(self) -> None:
        """Die Relation aus Durchgang 1 wird erst durch die Entitaet aus
        Durchgang 2 typgueltig - deshalb wird am Ende einmal validiert."""
        client = _ScriptedClient(
            [
                _payload(
                    [_entity("Freddie Mercury")],
                    [_relation("Freddie Mercury", "born_in", "Zanzibar")],
                ),
                _payload([_entity("Zanzibar", "city")], []),
                _payload([], []),
            ]
        )
        creator = OntologyGraphCreator(client, HEAVY_ONTOLOGY, max_gleaning=2)

        graph = creator.create("Freddie Mercury born_in Zanzibar", "")

        self.assertEqual(graph.relationships[0].validation_status, "valid")

    def test_loop_stops_when_nothing_new_arrives(self) -> None:
        client = _ScriptedClient(
            [_payload([_entity("A")], []), _payload([], [])]
        )
        creator = OntologyGraphCreator(client, HEAVY_ONTOLOGY, max_gleaning=3)

        creator.create("A", "")

        self.assertEqual(len(client.calls), 2)

    def test_gleaning_off_makes_exactly_one_call(self) -> None:
        client = _ScriptedClient([_payload([_entity("A")], [])])
        creator = OntologyGraphCreator(client, HEAVY_ONTOLOGY, max_gleaning=0)

        creator.create("A", "")

        self.assertEqual(len(client.calls), 1)

    def test_unusable_gleaning_answer_keeps_the_first_pass(self) -> None:
        client = _ScriptedClient(
            [_payload([_entity("Freddie Mercury")], []), "kein JSON"]
        )
        creator = OntologyGraphCreator(client, HEAVY_ONTOLOGY, max_gleaning=1)

        graph = creator.create("Freddie Mercury", "")

        self.assertEqual([item.name for item in graph.entities], ["Freddie Mercury"])

    def test_gleaning_prompt_carries_the_accepted_records(self) -> None:
        client = _ScriptedClient(
            [_payload([_entity("Freddie Mercury")], []), _payload([], [])]
        )
        creator = OntologyGraphCreator(client, HEAVY_ONTOLOGY, max_gleaning=1)

        creator.create("Freddie Mercury", "")

        gleaning_prompt = client.calls[1][1]["content"]
        self.assertIn("Accepted records:", gleaning_prompt)
        self.assertIn("Freddie Mercury", gleaning_prompt)

    def test_negative_gleaning_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            OntologyGraphCreator(_ScriptedClient([]), HEAVY_ONTOLOGY, max_gleaning=-1)


class RawParseTests(unittest.TestCase):
    def test_raw_graph_is_not_normalized(self) -> None:
        raw = raw_ontology_graph(
            _payload([_entity("A")], [_relation("A", "unbekanntes_praedikat", "B")])
        )

        self.assertEqual(raw.relations[0].predicate, "unbekanntes_praedikat")

    def test_empty_output_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            raw_ontology_graph("")


if __name__ == "__main__":
    unittest.main()
