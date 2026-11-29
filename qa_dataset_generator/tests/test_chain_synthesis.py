from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generate_qa_dataset import find_candidate_chains


class ChainSynthesisTests(unittest.TestCase):
    def setUp(self) -> None:
        # Kette A-B-C-D über je einen eigenen Brückenbegriff, plus Abzweigung B-E.
        self.pairs = [
            ("A", "B", ("term1",)),
            ("B", "C", ("term2",)),
            ("C", "D", ("term3",)),
            ("B", "E", ("term4",)),
        ]

    def test_finds_three_node_chains_without_duplicate_node_sets(self) -> None:
        chains = find_candidate_chains(
            self.pairs, hop_count=3, max_chains=100, max_chains_per_start_node=10
        )

        node_sets = {frozenset(nodes) for nodes, _ in chains}
        self.assertEqual(
            node_sets,
            {
                frozenset({"A", "B", "C"}),
                frozenset({"A", "B", "E"}),
                frozenset({"B", "C", "D"}),
                frozenset({"B", "C", "E"}),
            },
        )
        # A-B-C und C-B-A duerfen nicht beide auftauchen.
        self.assertEqual(len(chains), len(node_sets))

    def test_finds_four_node_chains_spanning_the_whole_line(self) -> None:
        chains = find_candidate_chains(
            self.pairs, hop_count=4, max_chains=100, max_chains_per_start_node=10
        )

        node_sets = {frozenset(nodes) for nodes, _ in chains}
        self.assertIn(frozenset({"A", "B", "C", "D"}), node_sets)
        self.assertIn(frozenset({"B", "C", "D", "E"}), node_sets)

    def test_respects_max_chains_cap(self) -> None:
        chains = find_candidate_chains(
            self.pairs, hop_count=3, max_chains=1, max_chains_per_start_node=10
        )

        self.assertEqual(len(chains), 1)

    def test_rejects_hop_count_below_two(self) -> None:
        with self.assertRaisesRegex(ValueError, "mindestens 2"):
            find_candidate_chains(
                self.pairs, hop_count=1, max_chains=10, max_chains_per_start_node=5
            )

    def test_returns_no_chains_on_disconnected_graph(self) -> None:
        chains = find_candidate_chains(
            [("X", "Y", ("only",))],
            hop_count=3,
            max_chains=10,
            max_chains_per_start_node=5,
        )

        self.assertEqual(chains, [])


if __name__ == "__main__":
    unittest.main()
