from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass

from pathRagRetrieval.retrieval import _distance_to_targets
from utils.retrieval_budget import check_budget, count_work

from .models import OntologyHop


@dataclass
class CandidatePath:
    ids: tuple[str, ...]
    hops: list[OntologyHop]
    flow: float = 0.0
    score: float = 0.0
    expanded: bool = False
    anchor: str | None = None

    @property
    def multiplier(self):
        return sum(hop.multiplier for hop in self.hops) / max(1, len(self.hops))

    @property
    def key(self):
        facts = tuple(hop.assertion.assertion_id if hop.assertion else "" for hop in self.hops)
        return min((self.ids, facts), (self.ids[::-1], facts[::-1]))

    @property
    def path_id(self):
        return hashlib.sha256(repr(self.key).encode()).hexdigest()[:20]


class OntologySearch:
    """Request-local annotations and depth-aware traversal over native edges only."""

    def __init__(self, native, graph, store, ontology, settings, diagnostics):
        self.native, self.graph, self.store = native, graph, store
        self.ontology, self.settings, self.diagnostics = ontology, settings, diagnostics
        self.types = {}
        self.loaded = set()
        self.assertions = {}
        self.seen_assertions = set()
        self.options = {}
        self.type_cache = {}
        classes = sorted(key for key in ontology.classes if key != ontology.class_fallback)
        random.Random(settings.permutation_seed).shuffle(classes)
        self.permutation = dict(zip(classes, classes[1:] + classes[:1]))

    def load_types(self, ids):
        missing = sorted(set(ids) - self.types.keys())
        if missing:
            values = self.store.entity_types(self.ontology.version, missing)
            for entity_id in missing:
                types = [value for value in values.get(entity_id, []) if value in self.ontology.classes]
                self.types[entity_id] = types
                self.diagnostics.entities_with_types += bool(types)
        return {entity_id: self.types.get(entity_id, []) for entity_id in ids}

    def load(self, source):
        if source in self.loaded:
            return
        check_budget()
        neighbours = {target for target, _ in self.graph.neighbours(source)}
        annotations = self.store.incident_assertions(self.ontology.version, [source])
        by_target = defaultdict(list)
        for index, item in enumerate(annotations):
            if index % 256 == 0:
                check_budget()
            if item.ontology_version != self.ontology.version:
                continue
            if source not in (item.source_entity_id, item.target_entity_id):
                continue
            target = item.target_entity_id if item.source_entity_id == source else item.source_entity_id
            unseen = item.assertion_id not in self.seen_assertions
            self.seen_assertions.add(item.assertion_id)
            self.diagnostics.assertions_loaded += unseen
            if target not in neighbours:
                self.diagnostics.ignored_non_native_assertions += unseen
                continue
            if item.evidence_status != "grounded" or not item.source_chunk_ids:
                self.diagnostics.rejected_unverified += unseen
                continue
            if item.validation_status != "valid" or item.predicate not in self.ontology.relations or item.predicate == self.ontology.relation_fallback:
                self.diagnostics.rejected_validation += unseen
                continue
            self.diagnostics.assertions_usable += unseen
            by_target[target].append(item)
        self.load_types([source, *by_target])
        self.assertions[source] = by_target
        self.loaded.add(source)

    def scored_types(self, entity_id):
        if entity_id in self.type_cache:
            return self.type_cache[entity_id]
        types = self.types.get(entity_id, [])
        specific = [value for value in types if not any(value != other and self.ontology.is_a(other, value) for other in types)]
        result = [self.permutation.get(value, value) for value in specific] if self.settings.mode == "permuted" else specific
        self.type_cache[entity_id] = result
        return result

    def type_match(self, entity_id, expected):
        actual = [value for value in self.scored_types(entity_id) if value != self.ontology.class_fallback]
        if not actual or not expected:
            return 0
        if any(self.ontology.is_a(a, b) for a in actual for b in expected):
            return 1
        if any(self.ontology.is_a(b, a) for a in actual for b in expected):
            return 0
        return -1

    def hop(self, source, target, step=None):
        self.load(source)
        options = []
        for assertion in self.assertions[source].get(target, []):
            direction = "outgoing" if assertion.source_entity_id == source else "incoming"
            signal = 0
            compatible = False
            if step is not None and step.confidence > 0:
                definition = self.ontology.relations[assertion.predicate]
                relation_match = assertion.predicate == step.predicate
                direction_match = step.direction in ("either", direction) or definition.symmetric
                type_match = self.type_match(target, step.expected_target_types)
                source_constraint = definition.domain if direction == "outgoing" else definition.range
                source_match = self.type_match(source, source_constraint)
                if not relation_match or not direction_match or type_match < 0 or source_match < 0:
                    signal = -1
                else:
                    signal = 1 if (not step.expected_target_types or type_match > 0) and source_match > 0 else 0
                    compatible = signal > 0
            multiplier = 1.0 + self.settings.strength * signal * (step.confidence if step else 0.0)
            options.append(OntologyHop(
                source_entity_id=source, target_entity_id=target,
                assertion=assertion, direction=direction,
                multiplier=multiplier, compatible=compatible,
            ))
        if not options:
            return OntologyHop(source_entity_id=source, target_entity_id=target)
        return min(options, key=lambda item: (-item.multiplier, -int(item.compatible), item.assertion.assertion_id))

    def neighbours(self, source, step):
        key = source, step.model_dump_json() if step else ""
        if key not in self.options:
            neighbours = self.graph.neighbours(source)
            options = []
            for index, (target, weight) in enumerate(neighbours):
                if index % 256 == 0:
                    check_budget()
                options.append((target, weight, self.hop(source, target, step)))
            options.sort(key=lambda item: (-item[2].multiplier, -item[1], item[0]))
            retained = options[:self.native.max_neighbours_per_node]
            self.diagnostics.neighbours_considered += len(options)
            self.diagnostics.neighbours_retained += len(retained)
            self.diagnostics.neighbour_selections_changed += [item[0] for item in retained] != [item[0] for item in neighbours[:len(retained)]]
            self.options[key] = retained
        return self.options[key]

    def annotate(self, ids, pattern=None):
        return [self.hop(source, target, pattern.steps[index] if pattern and index < len(pattern.steps) else None)
                for index, (source, target) in enumerate(zip(ids, ids[1:]))]

    def rerank(self, scored_paths, plan):
        result = []
        for ids, flow in scored_paths:
            check_budget()
            variants = []
            for pattern in plan.paths:
                for oriented in (ids, ids[::-1]):
                    if oriented[0] in pattern.anchor_entity_ids:
                        variants.append(CandidatePath(oriented, self.annotate(oriented, pattern), flow=flow, anchor=oriented[0]))
            if not variants:
                variants = [CandidatePath(ids, self.annotate(ids), flow=flow)]
            for path in variants:
                path.score = flow * path.multiplier
            result.extend(variants)
        return result

    def collect(self, node_ids, plan):
        targets = set(node_ids)
        # Uncapped reverse distances remain admissible for every query-specific neighbour order.
        distance = _distance_to_targets(self.graph, targets, self.native.max_hops - 1)
        result = []
        for source in node_ids:
            patterns = [pattern for pattern in plan.paths if source in pattern.anchor_entity_ids]
            for pattern in patterns or [None]:
                paths = self.walk(source, targets, distance, pattern)
                groups = defaultdict(list)
                for path in paths:
                    groups[path.ids[-1]].append(path)
                for candidates in groups.values():
                    self.flow_scores(candidates)
                    if pattern is None:
                        candidates = self.rerank([(path.ids, path.flow) for path in candidates], plan)
                    result.extend(candidates)
        return result

    def walk(self, source, targets, distance, pattern):
        paths = []
        counts = defaultdict(int)
        expand = self.settings.expand_targets and pattern is not None

        def visit(ids, hops):
            check_budget()
            count_work("ontology_path_states")
            depth = len(hops)
            if depth >= self.native.max_hops:
                return
            step = pattern.steps[depth] if pattern and depth < len(pattern.steps) else None
            retained = self.neighbours(ids[-1], step)
            for target, _, hop in retained:
                if target in ids:
                    continue
                if hop.multiplier > 1:
                    self.diagnostics.boosted_transitions += 1
                elif hop.multiplier < 1:
                    self.diagnostics.penalized_transitions += 1
                else:
                    self.diagnostics.neutral_transitions += 1
                next_ids, next_hops = (*ids, target), [*hops, hop]
                native_goal = target in targets and target != source
                expanded_goal = bool(expand and len(next_hops) == len(pattern.steps) and all(item.compatible for item in next_hops))
                if native_goal or expanded_goal:
                    if counts[target] < self.native.max_paths_per_pair:
                        counts[target] += 1
                        paths.append(CandidatePath(next_ids, next_hops, expanded=not native_goal, anchor=source if pattern else None))
                    else:
                        self.diagnostics.path_limit_drops += 1
                can_expand = bool(expand and len(next_hops) < len(pattern.steps))
                if native_goal and not can_expand:
                    continue
                remaining = self.native.max_hops - len(next_hops)
                reachable = distance.get(target)
                if can_expand or (remaining > 0 and reachable is not None and reachable <= remaining):
                    visit(next_ids, next_hops)

        visit((source,), [])
        return paths

    def flow_scores(self, paths):
        """Share flow among physical successors, keeping the plan position in state."""
        successors = defaultdict(dict)
        for path in paths:
            for depth, hop in enumerate(path.hops):
                values = successors[depth, hop.source_entity_id]
                values[hop.target_entity_id] = max(values.get(hop.target_entity_id, 0.0), hop.multiplier)
        weights = defaultdict(float)

        def propagate(node, depth, incoming):
            check_budget()
            outgoing = successors.get((depth, node), {})
            total = sum(outgoing.values())
            if not total or depth >= self.native.max_hops:
                return
            for target, multiplier in sorted(outgoing.items()):
                key = depth, node, target
                weights[key] += incoming * multiplier / total
                if weights[key] > self.native.pruning_threshold:
                    propagate(target, depth + 1, weights[key] * self.native.decay_rate)

        propagate(paths[0].ids[0], 0, 1.0)
        for path in paths:
            path.flow = sum(weights[index, hop.source_entity_id, hop.target_entity_id] for index, hop in enumerate(path.hops)) / len(path.hops)
            path.score = path.flow * path.multiplier


def select_paths(candidates, limit, comparison_anchors=()):
    best = {}
    for candidate in candidates:
        previous = best.get(candidate.key)
        if previous is None or candidate.score > previous.score:
            best[candidate.key] = candidate
    ordered = sorted(best.values(), key=lambda item: (-item.score, item.key))
    selected = []
    for anchor in comparison_anchors:
        matching = next((path for path in ordered if path.anchor == anchor and path not in selected), None)
        if matching is not None and len(selected) < limit:
            selected.append(matching)
    for path in ordered:
        if len(selected) == limit:
            break
        if path not in selected:
            selected.append(path)
    return sorted(selected, key=lambda item: (-item.score, item.key)), len(ordered)
