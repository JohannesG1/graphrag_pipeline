from __future__ import annotations

import json
import unittest

from Indexing_onthologie.extraction import (
    _decode_json_object,
    _salvage_truncated_object,
    lenient_raw_graph,
    parse_ontology_json,
)
from Indexing_onthologie.indexing import align_with_persisted_entities
from Indexing_onthologie.models import (
    OntologyEntityMetadata,
    OntologyExtractedEntity,
    OntologyExtractedGraph,
    OntologyExtractedRelation,
)
from Indexing_onthologie.ontology import HEAVY_ONTOLOGY
from Indexing_onthologie.storage import InMemoryOntologyIndexMetadataStore


def _payload(entity_count: int = 3) -> str:
    return json.dumps(
        {
            "entities": [
                {
                    "name": f"E{index}",
                    "types": ["person"],
                    "aliases": [],
                    "description": f"Beschreibung {index}",
                    "evidence": f"E{index}",
                }
                for index in range(entity_count)
            ],
            "relations": [
                {
                    "source": "E0",
                    "predicate": "related_to",
                    "target": "E1",
                    "keywords": [],
                    "description": "verbunden",
                    "evidence": "verbunden",
                }
            ],
        }
    )


class TruncatedOutputTests(unittest.TestCase):
    """Laeuft die Antwort ins Token-Limit, darf nicht der ganze Chunk verloren
    gehen. Alle beobachteten Fehler lagen bei 12.900-15.500 Zeichen, also genau
    an der Ausgabegrenze."""

    def test_complete_json_is_untouched(self) -> None:
        text = _payload()

        self.assertEqual(_decode_json_object(text), json.loads(text))

    def test_cut_inside_a_string_keeps_the_complete_prefix(self) -> None:
        text = _payload()
        cut = text.index('"E2"')

        recovered = _decode_json_object(text[:cut])

        self.assertEqual(len(recovered["entities"]), 2)
        self.assertEqual(recovered["entities"][0]["name"], "E0")

    def test_cut_between_the_two_arrays_keeps_all_entities(self) -> None:
        text = _payload()
        cut = text.index('"relations"')

        recovered = _decode_json_object(text[:cut])

        self.assertEqual(len(recovered["entities"]), 3)
        self.assertEqual(recovered.get("relations", []), [])

    def test_salvage_never_invents_entries(self) -> None:
        text = _payload(5)
        for cut in range(20, len(text)):
            recovered = _salvage_truncated_object(text[:cut])
            if recovered is None:
                continue
            self.assertLessEqual(len(recovered.get("entities", [])), 5)
            self.assertLessEqual(len(recovered.get("relations", [])), 1)

    def test_unsalvageable_output_still_raises(self) -> None:
        with self.assertRaises(ValueError):
            _decode_json_object('{"entities": [{"name": "A')


class LenientValidationTests(unittest.TestCase):
    """Ein Eintrag ohne `description` hat vorher mit 35 Validierungsfehlern das
    gesamte Dokument gekippt - obwohl `_normalize_entities` solche Eintraege
    ohnehin verwirft."""

    def test_entity_without_description_does_not_kill_the_graph(self) -> None:
        payload = {
            "entities": [
                {"name": "1978", "types": ["year"], "evidence": "1978"},
                {"name": "Walker Percy", "types": ["writer"],
                 "description": "Ein Autor", "evidence": "Walker Percy"},
            ],
            "relations": [],
        }

        raw = lenient_raw_graph(payload)

        self.assertEqual(len(raw.entities), 2)
        self.assertEqual(raw.entities[0].description, "")

    def test_beschreibungslose_entitaet_faellt_erst_in_der_normalisierung_raus(
        self,
    ) -> None:
        payload = json.dumps(
            {
                "entities": [
                    {"name": "1978", "types": ["year"]},
                    {"name": "Walker Percy", "types": ["writer"],
                     "description": "Ein Autor"},
                ],
                "relations": [],
            }
        )

        graph = parse_ontology_json(payload, HEAVY_ONTOLOGY)

        self.assertEqual([item.name for item in graph.entities],
                         ["Walker Percy"])

    def test_a_single_broken_entry_costs_only_itself(self) -> None:
        payload = {
            "entities": [
                {"types": ["person"]},
                {"name": "B", "description": "b"},
            ],
            "relations": [{"source": 5, "target": "B"}],
        }

        raw = lenient_raw_graph(payload)

        self.assertEqual([item.name for item in raw.entities], ["B"])
        self.assertEqual(raw.relations, [])

    def test_completely_unusable_entities_still_raise(self) -> None:
        with self.assertRaises(ValueError):
            lenient_raw_graph({"entities": [{"types": ["person"]}]})


class AliasCollapseTests(unittest.TestCase):
    """`normalize_and_validate_graph` prueft Quelle gegen Ziel *vor* der
    Alias-Aufloesung. Kollabieren zwei Namen erst danach auf denselben Knoten,
    legt der Basis-Prozessor keine Kante an - das Persistieren der Aussage lief
    dann in `Unknown LightRAG relation`."""

    def _store(self) -> InMemoryOntologyIndexMetadataStore:
        store = InMemoryOntologyIndexMetadataStore()
        store.upsert_entity(
            OntologyEntityMetadata(
                entity_id="lr-ent-1",
                canonical_name="Walker Percy",
                primary_type="writer",
                ontology_types=["writer"],
                aliases=["Percy"],
                ontology_version="1.0.0",
            )
        )
        return store

    def _graph(self) -> OntologyExtractedGraph:
        return OntologyExtractedGraph(
            entities=[
                OntologyExtractedEntity(name="Percy", description="a"),
                OntologyExtractedEntity(name="Walker Percy", description="b"),
                OntologyExtractedEntity(name="Mississippi", description="c"),
            ],
            relationships=[
                OntologyExtractedRelation(
                    source="Percy", target="Walker Percy",
                    description="dieselbe Person",
                ),
                OntologyExtractedRelation(
                    source="Percy", target="Mississippi",
                    description="lebte dort",
                ),
            ],
        )

    def test_collapsed_relation_is_dropped(self) -> None:
        graph, collapsed = align_with_persisted_entities(
            self._graph(), self._store()
        )

        self.assertEqual(collapsed, 1)
        self.assertEqual(len(graph.relationships), 1)

    def test_surviving_relation_uses_the_canonical_name(self) -> None:
        graph, _ = align_with_persisted_entities(self._graph(), self._store())

        self.assertEqual(graph.relationships[0].source, "Walker Percy")
        self.assertEqual(graph.relationships[0].target, "Mississippi")

    def test_nothing_collapses_without_aliases(self) -> None:
        store = InMemoryOntologyIndexMetadataStore()

        graph, collapsed = align_with_persisted_entities(self._graph(), store)

        self.assertEqual(collapsed, 0)
        self.assertEqual(len(graph.relationships), 2)


if __name__ == "__main__":
    unittest.main()
