from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generate_qa_dataset import (
    candidate_hop_count,
    compute_hop_quotas,
    find_candidate_chains,
    initial_candidate_counts,
    interleave_by_hop,
    plan_refill_counts,
    select_stratified,
)


def _pool(counts: dict[int, int]) -> list[dict[str, object]]:
    return [
        {"id": f"{hop}h-{index}", "hop_count": hop}
        for hop, count in counts.items()
        for index in range(count)
    ]


class HopQuotaTests(unittest.TestCase):
    def test_equal_weights_split_evenly(self) -> None:
        quotas = compute_hop_quotas(1200, {1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25})
        self.assertEqual(quotas, {1: 300, 2: 300, 3: 300, 4: 300})

    def test_remainder_goes_to_harder_hops(self) -> None:
        quotas = compute_hop_quotas(10, {1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25})
        self.assertEqual(quotas, {1: 2, 2: 2, 3: 3, 4: 3})
        self.assertEqual(sum(quotas.values()), 10)

    def test_ignores_zero_weights(self) -> None:
        quotas = compute_hop_quotas(100, {1: 0.0, 2: 0.5, 3: 0.5, 4: 0.0})
        self.assertEqual(quotas, {2: 50, 3: 50})

    def test_rejects_all_zero_weights(self) -> None:
        with self.assertRaises(ValueError):
            compute_hop_quotas(10, {1: 0.0, 2: 0.0})

    def test_initial_counts_use_per_hop_factor_with_fallback(self) -> None:
        counts = initial_candidate_counts({1: 300, 4: 300}, {4: 4.0}, 2.0)
        self.assertEqual(counts, {1: 600, 4: 1200})


class RefillPlanTests(unittest.TestCase):
    def test_only_hops_below_quota_are_refilled(self) -> None:
        plan = plan_refill_counts(
            {1: 300, 2: 300, 3: 300, 4: 300},
            {1: 529, 2: 527, 3: 301, 4: 168},
            {1: 600, 2: 600, 3: 600, 4: 600},
            safety_factor=1.2,
            min_acceptance_rate=0.1,
            max_candidates_per_hop=1000,
        )
        # Defizit 132 bei Akzeptanzrate 168/600 = 0,28 -> 132 / 0,28 * 1,2.
        self.assertEqual(plan, {4: 566})

    def test_zero_acceptance_falls_back_to_minimum_rate_and_cap(self) -> None:
        plan = plan_refill_counts(
            {4: 300},
            {},
            {4: 600},
            safety_factor=1.0,
            min_acceptance_rate=0.5,
            max_candidates_per_hop=10_000,
        )
        self.assertEqual(plan, {4: 600})
        capped = plan_refill_counts(
            {4: 300},
            {},
            {4: 600},
            safety_factor=1.0,
            min_acceptance_rate=0.1,
            max_candidates_per_hop=1000,
        )
        self.assertEqual(capped, {4: 1000})

    def test_nothing_to_refill_when_all_quotas_met(self) -> None:
        plan = plan_refill_counts(
            {1: 2, 2: 2},
            {1: 2, 2: 5},
            {1: 3, 2: 6},
            safety_factor=1.2,
            min_acceptance_rate=0.1,
            max_candidates_per_hop=1000,
        )
        self.assertEqual(plan, {})


class StratifiedSelectionTests(unittest.TestCase):
    def test_reproduces_run_from_2026_10_01_without_dropping_hard_questions(self) -> None:
        # Gueltige Fragen des Laufs vom 01.10.: frueher wurden davon die ersten
        # 1200 genommen, also 529/527/144/0.
        pool = _pool({1: 529, 2: 527, 3: 301, 4: 168})
        quotas = {1: 300, 2: 300, 3: 300, 4: 300}

        selected = select_stratified(pool, quotas, 1200, seed=42)

        counts = Counter(record["hop_count"] for record in selected)
        # 4-Hop komplett, 3-Hop komplett, Rest der 132 freien Plaetze aus 2-Hop.
        self.assertEqual(counts, {1: 300, 2: 431, 3: 301, 4: 168})
        self.assertEqual(len({record["id"] for record in selected}), 1200)

    def test_fills_free_slots_from_hardest_hop_first(self) -> None:
        pool = _pool({1: 10, 2: 10, 3: 10, 4: 10})
        selected = select_stratified(pool, {1: 2, 2: 2, 3: 2, 4: 2}, 12, seed=1)
        # Quoten sind voll, die 4 zusaetzlichen Plaetze gehen an 4-Hop.
        counts = Counter(record["hop_count"] for record in selected)
        self.assertEqual(counts, {1: 2, 2: 2, 3: 2, 4: 6})

    def test_selection_is_seeded_and_random_within_hop(self) -> None:
        pool = _pool({1: 100, 2: 100})
        first = select_stratified(pool, {1: 10, 2: 10}, 20, seed=7)
        again = select_stratified(pool, {1: 10, 2: 10}, 20, seed=7)
        other = select_stratified(pool, {1: 10, 2: 10}, 20, seed=8)

        self.assertEqual([r["id"] for r in first], [r["id"] for r in again])
        self.assertNotEqual({r["id"] for r in first}, {r["id"] for r in other})
        # Nicht einfach die ersten zehn je Hop.
        self.assertNotEqual(
            {r["id"] for r in first if r["hop_count"] == 1},
            {f"1h-{index}" for index in range(10)},
        )

    def test_every_prefix_keeps_hop_mix(self) -> None:
        groups = {hop: _pool({hop: 25}) for hop in (1, 2, 3, 4)}
        ordered = interleave_by_hop(groups)

        self.assertEqual(len(ordered), 100)
        for prefix in (4, 20, 40):
            counts = Counter(record["hop_count"] for record in ordered[:prefix])
            self.assertEqual(set(counts.values()), {prefix // 4})


class CandidateHopCountTests(unittest.TestCase):
    def test_prefers_context_ids_and_falls_back_to_contexts(self) -> None:
        self.assertEqual(
            candidate_hop_count({"reference_context_ids": ["a", "b", "c"]}), 3
        )
        self.assertEqual(candidate_hop_count({"reference_contexts": ["text"]}), 1)
        self.assertEqual(candidate_hop_count({}), 0)


class ChainSeedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pairs = [
            (f"N{index}", f"N{index + 1}", (f"t{index}",)) for index in range(12)
        ]

    def test_without_seed_keeps_sorted_start_order(self) -> None:
        chains = find_candidate_chains(
            self.pairs, hop_count=3, max_chains=1, max_chains_per_start_node=1
        )
        self.assertEqual(chains[0][0][0], "N0")

    def test_seed_is_reproducible_and_covers_same_chains_without_cap(self) -> None:
        unseeded = find_candidate_chains(
            self.pairs, hop_count=3, max_chains=100, max_chains_per_start_node=10
        )
        seeded = find_candidate_chains(
            self.pairs, hop_count=3, max_chains=100, max_chains_per_start_node=10, seed=3
        )
        again = find_candidate_chains(
            self.pairs, hop_count=3, max_chains=100, max_chains_per_start_node=10, seed=3
        )
        self.assertEqual(seeded, again)
        self.assertEqual(
            {frozenset(nodes) for nodes, _ in seeded},
            {frozenset(nodes) for nodes, _ in unseeded},
        )

    def test_seeds_reach_different_chains_under_cap(self) -> None:
        reached = {
            frozenset(
                find_candidate_chains(
                    self.pairs,
                    hop_count=3,
                    max_chains=2,
                    max_chains_per_start_node=1,
                    seed=seed,
                )[0][0]
            )
            for seed in range(1, 6)
        }
        self.assertGreater(len(reached), 1)


if __name__ == "__main__":
    unittest.main()
