"""Resolve annotation edge order and gaps together in graph coordinate units."""

from __future__ import annotations

from collections.abc import Sequence

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from neurospatial._exceptions import _format_error
from neurospatial.geometry import zero_gap_problem
from neurospatial.layout.validation import resolve_edge_spacing, validate_edge_spacing


def validate_edge_coverage(
    edges: Sequence[tuple[int, int]],
    expected_edges: Sequence[tuple[int, int]],
    *,
    name: str,
) -> None:
    """Require every undirected edge exactly once, retaining its orientation."""
    actual = [frozenset(edge) for edge in edges]
    expected = {frozenset(edge) for edge in expected_edges}
    if len(actual) != len(set(actual)) or set(actual) != expected:
        msg = (
            f"{name} must contain every track graph edge exactly once "
            "(no missing, duplicate, or unknown edges). "
            "Recompute the edge order after changing the graph."
        )
        raise ValueError(msg)


def resolve_track_layout(
    graph: nx.Graph,
    *,
    start_node: int | None = None,
    edge_order: Sequence[tuple[int, int]] | None = None,
    edge_spacing: float | Sequence[float] | None = None,
) -> tuple[list[tuple[int, int]], NDArray[np.float64]]:
    """Resolve complete oriented edges and their gaps in graph coordinate units.

    Automatic traversal visits the start component first, then every remaining
    component. It is depth first: it follows an arm or loop to its end before
    taking the next, so their pieces are not interleaved on the linear axis.
    Automatic gaps are 15 output units wherever the preceding edge's
    endpoint differs from the following edge's start. Manual gaps already use
    output units and are never scaled by calibration.

    Raises
    ------
    ValueError
        If ``start_node`` is not in the graph, ``edge_order`` does not hold every
        edge once, or ``edge_spacing`` is not one valid gap per pair of
        consecutive edges, greater than 0 where they do not meet: the gaps
        ``Environment.from_graph`` accepts.
    """
    if start_node is not None and start_node not in graph:
        msg = "start_node must identify a node in the track graph."
        raise ValueError(msg)
    if edge_order is None:
        order: list[tuple[int, int]] = []
        visited: set[int] = set()
        roots = ([start_node] if start_node is not None else []) + list(graph.nodes)
        for root in roots:
            if root in visited:
                continue
            order.extend(nx.edge_dfs(graph, source=root))
            visited.update(nx.node_connected_component(graph, root))
    else:
        order = list(edge_order)
    validate_edge_coverage(order, list(graph.edges), name="edge_order")
    gaps: list[float] | None = None
    if edge_spacing is not None:
        gaps = validate_edge_spacing(edge_spacing, len(order)).tolist()
        problem = zero_gap_problem(order, gaps)
        if problem is not None:
            raise ValueError(
                _format_error(
                    f"{problem}.",
                    fix="set a gap greater than 0 there under Edge Order, or click "
                    "Auto for automatic gaps.",
                )
            )
    return order, np.asarray(resolve_edge_spacing(gaps, order), dtype=np.float64)
