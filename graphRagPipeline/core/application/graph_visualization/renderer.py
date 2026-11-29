from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from html import escape

import networkx as nx

from .models import GraphNode, GraphRelationship, QueryGraph


@dataclass(frozen=True)
class SvgRenderResult:
    svg: str
    rendered_nodes: int
    rendered_relationships: int


@dataclass(frozen=True)
class NodeStyle:
    fill: str
    stroke: str


@dataclass(frozen=True)
class LegendEntry:
    label: str
    count: int
    style: NodeStyle


# Light fills and strong outlines remain distinguishable in print and projection.
_SEMANTIC_NODE_STYLES = {
    "document": NodeStyle(fill="#DCEFE4", stroke="#287A50"),
    "chunk": NodeStyle(fill="#FDE7C7", stroke="#B96800"),
    "entity": NodeStyle(fill="#DCE9F7", stroke="#2F5D8A"),
    "person": NodeStyle(fill="#E8E0F4", stroke="#6F4B8B"),
    "organization": NodeStyle(fill="#D9EFF3", stroke="#26727B"),
    "location": NodeStyle(fill="#F5DEE5", stroke="#9B4A62"),
    "event": NodeStyle(fill="#E8ECD4", stroke="#68752E"),
}

_FALLBACK_NODE_STYLES = (
    NodeStyle(fill="#E1EAF8", stroke="#426A9E"),
    NodeStyle(fill="#F7E0D4", stroke="#A55B3B"),
    NodeStyle(fill="#E4E1F3", stroke="#66558E"),
    NodeStyle(fill="#DDEEEB", stroke="#32786E"),
    NodeStyle(fill="#F3E2EA", stroke="#955571"),
    NodeStyle(fill="#EAEDD8", stroke="#6C7736"),
    NodeStyle(fill="#E8E9EC", stroke="#596373"),
    NodeStyle(fill="#F3E8CF", stroke="#8A6A25"),
)

_GENERIC_LABELS = {"entity", "node"}
_MAX_LEGEND_ENTRIES = 12


@dataclass(frozen=True)
class SvgGraphRenderer:
    layout_seed: int = 42
    layout_iterations: int = 160

    def render(
        self,
        graph: QueryGraph,
        *,
        title: str,
        width: int,
        height: int,
        max_nodes: int,
        max_relationships: int,
    ) -> SvgRenderResult:
        nodes, relationships = _select_visible_graph(
            graph,
            max_nodes=max_nodes,
            max_relationships=max_relationships,
        )
        legend, legend_bottom = _layout_legend(nodes, width)
        graph_top = max(130.0, legend_bottom + 36.0)
        positions = self._layout(
            nodes,
            relationships,
            width,
            height,
            graph_top=graph_top,
        )
        return SvgRenderResult(
            svg=_render_svg(
                nodes,
                relationships,
                positions,
                legend=legend,
                legend_bottom=legend_bottom,
                title=title,
                width=width,
                height=height,
            ),
            rendered_nodes=len(nodes),
            rendered_relationships=len(relationships),
        )

    def _layout(
        self,
        nodes: list[GraphNode],
        relationships: list[GraphRelationship],
        width: int,
        height: int,
        *,
        graph_top: float,
    ) -> dict[str, tuple[float, float]]:
        layout_graph = nx.Graph()
        layout_graph.add_nodes_from(node.element_id for node in nodes)
        layout_graph.add_edges_from(
            (relationship.source, relationship.target)
            for relationship in relationships
            if relationship.source != relationship.target
        )
        if not layout_graph.nodes:
            return {}

        node_sizes = {node.element_id: _node_dimensions(node)[:2] for node in nodes}
        largest_half_width = max(box_width for box_width, _ in node_sizes.values()) / 2
        largest_half_height = max(box_height for _, box_height in node_sizes.values()) / 2
        horizontal_margin = max(
            largest_half_width + 22.0,
            min(150.0, width * 0.12),
        )
        center_top = graph_top + largest_half_height
        center_bottom = max(center_top, height - 55.0 - largest_half_height)
        if len(layout_graph.nodes) == 1:
            only = next(iter(layout_graph.nodes))
            return {str(only): (width / 2, (center_top + center_bottom) / 2)}

        raw_positions = nx.spring_layout(
            layout_graph,
            seed=self.layout_seed,
            iterations=self.layout_iterations,
            k=max(0.35, 1.4 / math.sqrt(len(layout_graph.nodes))),
            weight=None,
        )
        scaled_positions = _scale_positions(
            raw_positions,
            left=horizontal_margin,
            top=center_top,
            right=max(horizontal_margin, width - horizontal_margin),
            bottom=center_bottom,
        )
        return _separate_overlapping_nodes(
            scaled_positions,
            node_sizes,
            left=22.0,
            top=graph_top,
            right=width - 22.0,
            bottom=height - 55.0,
        )


def _select_visible_graph(
    graph: QueryGraph,
    *,
    max_nodes: int,
    max_relationships: int,
) -> tuple[list[GraphNode], list[GraphRelationship]]:
    degree: Counter[str] = Counter()
    for relationship in graph.relationships:
        degree[relationship.source] += 1
        degree[relationship.target] += 1

    ranked_nodes = sorted(
        enumerate(graph.nodes),
        key=lambda item: (-degree[item[1].element_id], item[0]),
    )
    selected_nodes = [node for _, node in ranked_nodes[:max_nodes]]
    selected_ids = {node.element_id for node in selected_nodes}
    selected_relationships = [
        relationship
        for relationship in graph.relationships
        if relationship.source in selected_ids
        and relationship.target in selected_ids
    ][:max_relationships]
    return selected_nodes, selected_relationships


def _primary_label(node: GraphNode) -> str:
    if not node.labels:
        return "Unlabeled"

    # Prefer a domain-specific label over generic labels such as Entity.
    specific_labels = [
        label for label in node.labels if label.casefold() not in _GENERIC_LABELS
    ]
    if specific_labels:
        for preferred in ("document", "chunk"):
            for label in specific_labels:
                if label.casefold() == preferred:
                    return label
        return specific_labels[0]
    return node.labels[0]


def _node_style(label: str) -> NodeStyle:
    semantic_style = _SEMANTIC_NODE_STYLES.get(label.casefold())
    if semantic_style is not None:
        return semantic_style
    digest = hashlib.sha256(label.casefold().encode("utf-8")).digest()
    return _FALLBACK_NODE_STYLES[
        int.from_bytes(digest[:2], byteorder="big") % len(_FALLBACK_NODE_STYLES)
    ]


def _legend_entries(nodes: list[GraphNode]) -> list[LegendEntry]:
    counts = Counter(_primary_label(node) for node in nodes)
    priority = {"document": 0, "chunk": 1, "entity": 2}
    ordered = sorted(
        counts.items(),
        key=lambda item: (
            priority.get(item[0].casefold(), 3),
            -item[1],
            item[0].casefold(),
        ),
    )
    entries = [
        LegendEntry(label=label, count=count, style=_node_style(label))
        for label, count in ordered[:_MAX_LEGEND_ENTRIES]
    ]
    omitted = ordered[_MAX_LEGEND_ENTRIES:]
    if omitted:
        entries.append(
            LegendEntry(
                label=f"Other labels (+{len(omitted)})",
                count=sum(count for _, count in omitted),
                style=NodeStyle(fill="#E8E9EC", stroke="#596373"),
            )
        )
    return entries


def _layout_legend(
    nodes: list[GraphNode],
    width: int,
) -> tuple[list[tuple[LegendEntry, float, float, float]], float]:
    entries = _legend_entries(nodes)
    if not entries:
        return [], 74.0

    positioned: list[tuple[LegendEntry, float, float, float]] = []
    x = 32.0
    y = 91.0
    right = width - 32.0
    for entry in entries:
        text = f"{entry.label} ({entry.count})"
        item_width = max(90.0, 42.0 + len(text) * 6.8)
        if x + item_width > right and x > 32.0:
            x = 32.0
            y += 28.0
        positioned.append((entry, x, y, item_width))
        x += item_width + 12.0
    return positioned, y + 18.0


def _scale_positions(
    positions: dict,
    *,
    left: float,
    top: float,
    right: float,
    bottom: float,
) -> dict[str, tuple[float, float]]:
    xs = [float(value[0]) for value in positions.values()]
    ys = [float(value[1]) for value in positions.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    range_x = max_x - min_x
    range_y = max_y - min_y

    def scale(value: float, minimum: float, span: float, start: float, end: float):
        if span <= 1e-9:
            return (start + end) / 2
        return start + (value - minimum) / span * (end - start)

    return {
        str(node): (
            scale(float(value[0]), min_x, range_x, left, right),
            scale(float(value[1]), min_y, range_y, top, bottom),
        )
        for node, value in positions.items()
    }


def _separate_overlapping_nodes(
    positions: dict[str, tuple[float, float]],
    node_sizes: dict[str, tuple[float, float]],
    *,
    left: float,
    top: float,
    right: float,
    bottom: float,
    padding: float = 16.0,
    iterations: int = 80,
) -> dict[str, tuple[float, float]]:
    adjusted = {node_id: [x, y] for node_id, (x, y) in positions.items()}
    node_ids = sorted(adjusted)

    for _ in range(iterations):
        movements = {node_id: [0.0, 0.0] for node_id in node_ids}
        collision_found = False
        for first_index, first_id in enumerate(node_ids):
            first_width, first_height = node_sizes[first_id]
            first_x, first_y = adjusted[first_id]
            for second_id in node_ids[first_index + 1 :]:
                second_width, second_height = node_sizes[second_id]
                second_x, second_y = adjusted[second_id]
                delta_x = second_x - first_x
                delta_y = second_y - first_y
                overlap_x = (
                    (first_width + second_width) / 2 + padding - abs(delta_x)
                )
                overlap_y = (
                    (first_height + second_height) / 2 + padding - abs(delta_y)
                )
                if overlap_x <= 0 or overlap_y <= 0:
                    continue

                collision_found = True
                if overlap_x < overlap_y:
                    direction = 1.0 if delta_x >= 0 else -1.0
                    if abs(delta_x) < 1e-6:
                        direction = 1.0 if first_id < second_id else -1.0
                    shift = overlap_x / 2 + 0.5
                    movements[first_id][0] -= direction * shift
                    movements[second_id][0] += direction * shift
                else:
                    direction = 1.0 if delta_y >= 0 else -1.0
                    if abs(delta_y) < 1e-6:
                        direction = 1.0 if first_id < second_id else -1.0
                    shift = overlap_y / 2 + 0.5
                    movements[first_id][1] -= direction * shift
                    movements[second_id][1] += direction * shift

        if not collision_found:
            break
        for node_id in node_ids:
            width, height = node_sizes[node_id]
            adjusted[node_id][0] = min(
                right - width / 2,
                max(left + width / 2, adjusted[node_id][0] + movements[node_id][0]),
            )
            adjusted[node_id][1] = min(
                bottom - height / 2,
                max(top + height / 2, adjusted[node_id][1] + movements[node_id][1]),
            )

    return {
        node_id: (position[0], position[1])
        for node_id, position in adjusted.items()
    }


def _node_dimensions(node: GraphNode) -> tuple[float, float, float]:
    lines = _wrap_label(node.caption)
    display_type = _truncate(":".join(node.labels) or "Unlabeled", 28)
    widest_line = max([*(len(line) for line in lines), len(display_type)])
    box_width = min(240.0, max(130.0, widest_line * 7.5 + 34.0))
    box_height = 52.0 + 17.0 * len(lines)
    badge_width = min(
        box_width - 22.0,
        max(58.0, len(display_type) * 6.4 + 20.0),
    )
    return box_width, box_height, badge_width


def _render_svg(
    nodes: list[GraphNode],
    relationships: list[GraphRelationship],
    positions: dict[str, tuple[float, float]],
    *,
    legend: list[tuple[LegendEntry, float, float, float]],
    legend_bottom: float,
    title: str,
    width: int,
    height: int,
) -> str:
    header_bottom = max(82.0, legend_bottom + 10.0)
    degree: Counter[str] = Counter()
    for relationship in relationships:
        degree[relationship.source] += 1
        degree[relationship.target] += 1

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" '
            f'role="img" aria-label="{escape(title, quote=True)}">'
        ),
        "<defs><style>",
        ".background{fill:url(#backgroundGradient)}",
        ".header-panel{fill:#fff;stroke:#dfe5ec;stroke-width:1}",
        ".divider{stroke:#dfe5ec;stroke-width:1}",
        ".edge{fill:none;stroke:#8290a3;stroke-width:1.7;stroke-opacity:.82;marker-end:url(#arrow)}",
        ".edge-label-bg{fill:#fff;fill-opacity:.94;stroke:#d7dee8;stroke-width:.8}",
        ".edge-label{font:600 11px 'Segoe UI',Arial,sans-serif;fill:#475569;text-anchor:middle}",
        ".node{filter:url(#shadow)}",
        ".node-label{font:600 13px 'Segoe UI',Arial,sans-serif;fill:#172033;text-anchor:middle}",
        ".node-badge-text{font:700 10px 'Segoe UI',Arial,sans-serif;fill:#fff;text-anchor:middle;letter-spacing:.25px}",
        ".heading{font:700 22px 'Segoe UI',Arial,sans-serif;fill:#152033}",
        ".meta{font:13px 'Segoe UI',Arial,sans-serif;fill:#64748b}",
        ".legend-text{font:600 12px 'Segoe UI',Arial,sans-serif;fill:#334155}",
        ".footnote{font:11px 'Segoe UI',Arial,sans-serif;fill:#778395}",
        "</style>",
        '<linearGradient id="backgroundGradient" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#f8fafc"/><stop offset="100%" stop-color="#eef3f8"/></linearGradient>',
        '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#8290a3"/></marker>',
        '<filter id="shadow" x="-20%" y="-25%" width="140%" height="155%"><feDropShadow dx="0" dy="3" stdDeviation="3" flood-color="#223047" flood-opacity="0.15"/></filter>',
        "</defs>",
        f'<rect class="background" width="{width}" height="{height}"/>',
        (
            f'<rect class="header-panel" x="18" y="14" width="{width - 36}" '
            f'height="{header_bottom - 14:.1f}" rx="14"/>'
        ),
        f'<text class="heading" x="32" y="39">{escape(title)}</text>',
        (
            f'<text class="meta" x="32" y="63">{len(nodes)} Knoten &#183; '
            f'{len(relationships)} Relationen</text>'
        ),
        '<g class="legend" role="list" aria-label="Legende der Knotentypen">',
    ]

    for entry, x, y, _ in legend:
        parts.extend(
            [
                '<g class="legend-item" role="listitem">',
                (
                    f'<rect x="{x:.1f}" y="{y - 11:.1f}" width="20" height="14" '
                    f'rx="4" fill="{entry.style.fill}" stroke="{entry.style.stroke}" '
                    'stroke-width="1.5"/>'
                ),
                (
                    f'<text class="legend-text" x="{x + 28:.1f}" y="{y:.1f}">'
                    f'{escape(entry.label)} ({entry.count})</text>'
                ),
                "</g>",
            ]
        )
    parts.extend(
        [
            "</g>",
            (
                f'<line class="divider" x1="32" y1="{header_bottom + 12:.1f}" '
                f'x2="{width - 32}" y2="{header_bottom + 12:.1f}"/>'
            ),
        ]
    )

    parallel_edges: dict[tuple[str, str], list[GraphRelationship]] = defaultdict(list)
    for relationship in relationships:
        parallel_edges[
            tuple(sorted((relationship.source, relationship.target)))
        ].append(relationship)

    for edges in parallel_edges.values():
        for index, relationship in enumerate(edges):
            start = positions.get(relationship.source)
            end = positions.get(relationship.target)
            if start is None or end is None:
                continue
            path, label_position = _edge_geometry(
                start,
                end,
                index=index,
                count=len(edges),
            )
            edge_label = _truncate(relationship.relationship_type, 44)
            label_width = min(320.0, max(58.0, len(edge_label) * 6.6 + 18.0))
            parts.extend(
                [
                    '<g class="relationship">',
                    f"<title>{escape(relationship.tooltip)}</title>",
                    f'<path class="edge" d="{path}"/>',
                    (
                        f'<rect class="edge-label-bg" x="{label_position[0] - label_width / 2:.1f}" '
                        f'y="{label_position[1] - 14:.1f}" width="{label_width:.1f}" '
                        'height="19" rx="6"/>'
                    ),
                    (
                        f'<text class="edge-label" x="{label_position[0]:.1f}" '
                        f'y="{label_position[1]:.1f}">{escape(edge_label)}</text>'
                    ),
                    "</g>",
                ]
            )

    for node in nodes:
        position = positions.get(node.element_id)
        if position is None:
            continue
        lines = _wrap_label(node.caption)
        primary_label = _primary_label(node)
        style = _node_style(primary_label)
        display_type = ":".join(node.labels) or "Unlabeled"
        display_type = _truncate(display_type, 28)
        box_width, box_height, badge_width = _node_dimensions(node)
        x, y = position
        label_start_y = y - (len(lines) - 1) * 8.5 - 8.0
        stroke_width = min(3.4, 1.8 + math.log1p(degree[node.element_id]) * 0.35)
        parts.extend(
            [
                (
                    f'<g class="node-group" data-node-type="{escape(primary_label, quote=True)}">'
                ),
                f"<title>{escape(node.tooltip)}</title>",
                (
                    f'<rect class="node" x="{x - box_width / 2:.1f}" '
                    f'y="{y - box_height / 2:.1f}" width="{box_width:.1f}" '
                    f'height="{box_height:.1f}" rx="14" fill="{style.fill}" '
                    f'stroke="{style.stroke}" stroke-width="{stroke_width:.1f}"/>'
                ),
                (
                    f'<text class="node-label" x="{x:.1f}" '
                    f'y="{label_start_y:.1f}">'
                ),
                *[
                    (
                        f'<tspan x="{x:.1f}" dy="{0 if line_index == 0 else 17}">'
                        f"{escape(line)}</tspan>"
                    )
                    for line_index, line in enumerate(lines)
                ],
                "</text>",
                (
                    f'<rect x="{x - badge_width / 2:.1f}" '
                    f'y="{y + box_height / 2 - 26:.1f}" width="{badge_width:.1f}" '
                    f'height="18" rx="9" fill="{style.stroke}"/>'
                ),
                (
                    f'<text class="node-badge-text" x="{x:.1f}" '
                    f'y="{y + box_height / 2 - 13:.1f}">{escape(display_type)}</text>'
                ),
                "</g>",
            ]
        )

    parts.extend(
        [
            (
                f'<text class="footnote" x="{width - 32}" y="{height - 20}" '
                'text-anchor="end">Farbe: primaeres Neo4j-Label &#183; Pfeil: Relationsrichtung</text>'
            ),
            "</svg>",
        ]
    )
    return "".join(parts)


def _edge_geometry(
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    index: int,
    count: int,
) -> tuple[str, tuple[float, float]]:
    x1, y1 = start
    x2, y2 = end
    if math.hypot(x2 - x1, y2 - y1) < 1.0:
        spread = index * 18.0
        return (
            (
                f"M {x1 + 35:.1f},{y1 - 15:.1f} "
                f"C {x1 + 90 + spread:.1f},{y1 - 95 - spread:.1f} "
                f"{x1 - 90 - spread:.1f},{y1 - 95 - spread:.1f} "
                f"{x1 - 35:.1f},{y1 - 15:.1f}"
            ),
            (x1, y1 - 103 - spread),
        )

    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    edge_start = (x1 + ux * 55, y1 + uy * 38)
    edge_end = (x2 - ux * 60, y2 - uy * 42)
    offset = (index - (count - 1) / 2) * 30.0
    control_x = (edge_start[0] + edge_end[0]) / 2 - uy * offset
    control_y = (edge_start[1] + edge_end[1]) / 2 + ux * offset
    label_x = (edge_start[0] + 2 * control_x + edge_end[0]) / 4
    label_y = (edge_start[1] + 2 * control_y + edge_end[1]) / 4 - 7
    return (
        (
            f"M {edge_start[0]:.1f},{edge_start[1]:.1f} "
            f"Q {control_x:.1f},{control_y:.1f} "
            f"{edge_end[0]:.1f},{edge_end[1]:.1f}"
        ),
        (label_x, label_y),
    )


def _wrap_label(value: str, max_characters: int = 24) -> list[str]:
    words = value.split()
    if not words:
        return ["Unnamed node"]
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > max_characters:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    if len(lines) <= 3:
        return lines
    return [*lines[:2], _truncate(" ".join(lines[2:]), max_characters)]


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 3)].rstrip() + "..."
