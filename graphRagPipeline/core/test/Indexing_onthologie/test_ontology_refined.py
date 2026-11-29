from __future__ import annotations

import unittest

from Indexing_onthologie.ontology import HEAVY_ONTOLOGY
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY as REFINED


def _specific(ontology):
    """Die generischen entity->entity-Praedikate verbinden trivial alles."""
    return [
        key
        for key, item in ontology.relations.items()
        if not (set(item.domain) == {"entity"} and set(item.range) == {"entity"})
    ]


def _valid(ontology, predicate, direction, source, target):
    if direction == "outgoing":
        return ontology.accepts(predicate, [source], [target])
    return ontology.accepts(predicate, [target], [source])


def _connects(ontology, source, target):
    return any(
        _valid(ontology, key, direction, source, target)
        for key in _specific(ontology)
        for direction in ("outgoing", "incoming")
    )


class RefinedShapeTests(unittest.TestCase):
    def test_stays_small(self):
        self.assertEqual(len(REFINED.classes), len(HEAVY_ONTOLOGY.classes) + 2)
        self.assertEqual(len(REFINED.relations), len(HEAVY_ONTOLOGY.relations) + 2)

    def test_classes_are_a_superset_of_heavy(self):
        self.assertTrue(set(HEAVY_ONTOLOGY.classes) < set(REFINED.classes))
        self.assertEqual(
            set(REFINED.classes) - set(HEAVY_ONTOLOGY.classes), {"taxon", "position"}
        )

    def test_merged_relations_are_gone(self):
        for key in ("has_genre", "released_in", "plays_for", "affiliated_with", "holds_office"):
            self.assertNotIn(key, REFINED.relations)

    def test_merged_relations_survive_as_aliases(self):
        self.assertEqual(REFINED.resolve_relation("played for", use_fallback=False), "member_of")
        self.assertEqual(REFINED.resolve_relation("affiliated with", use_fallback=False), "member_of")
        self.assertEqual(REFINED.resolve_relation("genre", use_fallback=False), "has_type")
        self.assertEqual(REFINED.resolve_relation("released in", use_fallback=False), "dated_on")

    def test_appeared_in_alias_is_removed(self):
        # Dieser Alias zog 23,4 % aller verworfenen Schritte auf participated_in.
        self.assertIsNone(REFINED.resolve_relation("appeared in", use_fallback=False))
        self.assertEqual(
            HEAVY_ONTOLOGY.resolve_relation("appeared in", use_fallback=False),
            "participated_in",
        )


class RefinedCoverageTests(unittest.TestCase):
    def test_dates_are_reachable_from_every_relevant_class(self):
        # In heavy fuehrt der einzige Weg zu einer Zeitangabe ueber released_in,
        # und dessen Domain ist creative_work - film geht, alles andere nicht.
        for source in ("person", "actor", "music_group", "organization", "conflict",
                       "event", "competition", "product"):
            self.assertFalse(
                _connects(HEAVY_ONTOLOGY, source, "year"),
                f"heavy sollte {source} -> year nicht koennen",
            )
        for source in ("person", "actor", "music_group", "organization", "conflict",
                       "event", "competition", "product", "film"):
            self.assertTrue(
                _connects(REFINED, source, "year"), f"refined fehlt {source} -> year"
            )

    def test_birth_and_death_stay_distinguishable(self):
        # time_expression traegt die Bedeutung nicht, deshalb zwei Relationen.
        self.assertIn("born_on", REFINED.relations)
        self.assertIn("died_on", REFINED.relations)
        self.assertTrue(REFINED.accepts("born_on", ["person"], ["year"]))
        self.assertTrue(REFINED.accepts("died_on", ["person"], ["date"]))

    def test_one_relation_carries_every_category_question(self):
        # Die Zielklasse trennt Beruf, Genre und Taxon, also genuegt has_type.
        for target in ("occupation", "genre", "taxon", "discipline", "language"):
            self.assertTrue(REFINED.accepts("has_type", ["person"], [target]))

    def test_position_is_not_the_organization(self):
        self.assertTrue(REFINED.accepts("holds_position", ["politician"], ["position"]))
        self.assertTrue(
            REFINED.accepts("holds_position", ["person"], ["government_organization"])
        )

    def test_newly_covered_question_shapes(self):
        shapes = [
            ("music_group", "genre"),
            ("species", "taxon"),
            ("film", "book"),
            ("musician", "musician"),
            ("song", "music_group"),
            ("athlete", "country"),
            ("athlete", "competition"),
        ]
        for source, target in shapes:
            self.assertTrue(_connects(REFINED, source, target), f"{source} -> {target}")

    def test_a_band_can_perform_a_song(self):
        self.assertTrue(REFINED.accepts("performed_by", ["song"], ["music_group"]))
        self.assertFalse(HEAVY_ONTOLOGY.accepts("performed_by", ["song"], ["music_group"]))


class RefinedSharpnessTests(unittest.TestCase):
    """Weiten erhoeht die Abdeckung und senkt die Trennschaerfe - beides messen."""

    @staticmethod
    def _stats(ontology):
        classes = list(ontology.classes)
        specific = _specific(ontology)
        total = connected = admissible = 0
        for source in classes:
            for target in classes:
                total += 1
                count = sum(
                    1
                    for key in specific
                    for direction in ("outgoing", "incoming")
                    if _valid(ontology, key, direction, source, target)
                )
                if count:
                    connected += 1
                    admissible += count
        return connected / total, admissible / connected

    def test_coverage_rises_without_more_ambiguity_per_pair(self):
        old_connected, old_branching = self._stats(HEAVY_ONTOLOGY)
        new_connected, new_branching = self._stats(REFINED)
        self.assertGreater(new_connected, old_connected)
        # Der Verzweigungsfaktor je verbundenem Paar darf nicht mitwachsen.
        self.assertLessEqual(new_branching, old_branching + 0.1)

    def test_created_by_was_not_widened_to_entity(self):
        # Auf ("entity",) verbindet die Relation fast jedes Paar und filtert nichts.
        self.assertNotIn("entity", REFINED.relations["created_by"].domain)

    def test_a_year_cannot_win_an_event(self):
        self.assertFalse(REFINED.accepts("won", ["year"], ["competition"]))
        self.assertTrue(REFINED.accepts("won", ["athlete"], ["competition"]))


if __name__ == "__main__":
    unittest.main()
