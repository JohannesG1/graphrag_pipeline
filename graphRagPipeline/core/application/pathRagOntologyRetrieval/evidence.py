from __future__ import annotations

from collections import defaultdict

from lightRag.models import RankedChunk
from utils.retrieval_budget import check_budget, phase

from .models import OntologyChunk


def select_evidence(native, question, paths, nodes, top_k, enable_rerank, requested_limit, comparison=False):
    """Prefer coverage of actual assertions, falling back per unannotated hop."""
    scores = defaultdict(float)
    covers, assertions, supporters, anchors = (defaultdict(set) for _ in range(4))
    weights = {}
    source_ids = {entity_id for path in paths for entity_id in path.entity_ids}
    sources = native.graph_reader.get_entity_chunk_sources_for(sorted(source_ids))
    for path in paths:
        for index, hop in enumerate(path.ontology_hops):
            key = f"{path.path_id}:{index}"
            weight = path.reliability / max(1, path.hops)
            weights[key] = weight
            assertion = hop.assertion
            chunk_ids = set(assertion.source_chunk_ids) if assertion else set(sources.get(hop.source_entity_id, ())) | set(sources.get(hop.target_entity_id, ()))
            for chunk_id in chunk_ids:
                scores[chunk_id] += weight
                supporters[chunk_id].update((hop.source_entity_id, hop.target_entity_id))
                if assertion:
                    covers[chunk_id].add(key)
                    assertions[chunk_id].add(assertion.assertion_id)
                if path.anchor_entity_id:
                    anchors[chunk_id].add(path.anchor_entity_id)
    if not scores:
        return [OntologyChunk(**item.model_dump()) for item in native._select_chunks(
            question, paths, nodes, top_k, enable_rerank, requested_limit,
        )]
    use_reranker = enable_rerank and native.reranker is not None
    limit = native._rerank_candidate_limit(top_k, requested_limit, use_reranker)
    remaining = set(scores)
    found = {}
    while remaining and len(found) < limit:
        batch = _coverage_order(remaining, limit - len(found), scores, covers, anchors, weights, comparison, already_selected=found)
        for item in native.storage.get_chunk_texts(batch):
            if item.id in remaining:
                found[item.id] = item
        remaining.difference_update(batch)
        check_budget()
    if not found:
        return [OntologyChunk(**item.model_dump()) for item in native._select_chunks(
            question, paths, nodes, top_k, enable_rerank, requested_limit,
        )]
    candidates = [OntologyChunk(
        chunk=chunk, score=scores[chunk_id], supporting_entity_ids=sorted(supporters[chunk_id]),
        supporting_assertion_ids=sorted(assertions[chunk_id]), covered_hops=sorted(covers[chunk_id]),
    ) for chunk_id, chunk in found.items()]
    preference = {}
    if use_reranker:
        with phase("reranking"):
            ranked = native.reranker.rerank(question, [RankedChunk(
                chunk=item.chunk, score=item.score, supporting_item_ids=item.supporting_entity_ids,
            ) for item in candidates], len(candidates))
        preference = {item.chunk.id: index for index, item in enumerate(ranked)}
    ids = _coverage_order(found, top_k, scores, covers, anchors, weights, comparison, preference)
    by_id = {item.chunk.id: item for item in candidates}
    return [by_id[chunk_id] for chunk_id in ids]


def _coverage_order(ids, limit, scores, covers, anchors, weights, comparison, preference=None, already_selected=()):
    remaining, selected = set(ids), []
    covered, seen_anchors = set(), set()
    for chunk_id in already_selected:
        covered.update(covers[chunk_id])
        seen_anchors.update(anchors[chunk_id])
    preference = preference or {}
    while remaining and len(selected) < limit:
        check_budget()
        def key(chunk_id):
            new_anchors = len(anchors[chunk_id] - seen_anchors) if comparison else 0
            gain = sum(weights[value] for value in covers[chunk_id] - covered)
            return (-new_anchors, -gain, preference.get(chunk_id, len(preference)), -scores[chunk_id], chunk_id)
        chosen = min(remaining, key=key)
        selected.append(chosen)
        remaining.remove(chosen)
        covered.update(covers[chosen])
        seen_anchors.update(anchors[chosen])
    return selected


def record_evidence_coverage(paths, chunks, diagnostics):
    selected = {item.chunk.id for item in chunks}
    for path in paths:
        covered = 0
        for hop in path.ontology_hops:
            if hop.assertion is not None:
                diagnostics.evidence_hops += 1
                if selected.intersection(hop.assertion.source_chunk_ids):
                    diagnostics.covered_evidence_hops += 1
                    covered += 1
        diagnostics.fully_supported_paths += bool(path.hops and covered == path.hops)


def render_evidence_context(paths, chunks, max_characters, diagnostics):
    """Only complete source blocks and statements supported by those blocks are rendered."""
    def path_lines(available):
        result = []
        for path in reversed(paths):
            parts = [path.names[0]]
            for index, hop in enumerate(path.ontology_hops):
                assertion = hop.assertion
                sources = sorted(available.intersection(assertion.source_chunk_ids)) if assertion else []
                if not sources:
                    break
                label = f"{assertion.predicate}; sources={','.join(sources)}"
                arrow = f" -[{label}]-> " if hop.direction == "outgoing" else f" <-[{label}]- "
                parts.append(f"{arrow}{path.names[index + 1]}")
            else:
                if path.ontology_hops:
                    result.append("".join(parts) + f" (reliability={path.reliability:.4f})")
        return result

    paths_header = "\n-----Relational Paths-----"
    source_header = "-----Sources-----"
    possible = path_lines({item.chunk.id for item in chunks})
    reserve = min(len(paths_header) + sum(len(line) + 1 for line in possible), max_characters // 2)
    source_budget = max_characters - reserve
    context = source_header if len(source_header) <= source_budget else ""
    for item in chunks:
        check_budget()
        block = f"\n[{item.chunk.document_name}#{item.chunk.position}; chunk_id={item.chunk.id}]\n{item.chunk.text}"
        if len(context) + len(block) <= source_budget:
            context += block
            diagnostics.context_chunk_ids.append(item.chunk.id)
        else:
            diagnostics.context_truncated = True
    lines = path_lines(set(diagnostics.context_chunk_ids))
    if lines and len(context) + len(paths_header) <= max_characters:
        context += paths_header
        for line in lines:
            if len(context) + len(line) + 1 <= max_characters:
                context += "\n" + line
            else:
                diagnostics.context_truncated = True
    return context
