"""Automatic edge order and gaps of drawn tracks."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from neurospatial.annotation._track_helpers import build_track_graph_result
from neurospatial.annotation._track_state import TrackBuilderState

RING_ANGLES = np.linspace(0, 2 * np.pi, 12, endpoint=False)


def _arms(*tips, waypoints=1):
    """Straight arms from a shared center, each with waypoints along it."""
    nodes, edges, arms = [(0.0, 0.0)], [], []
    for tip in np.asarray(tips, float):
        arm = [0]
        for fraction in np.linspace(0, 1, waypoints + 2)[1:]:
            nodes.append(tuple(fraction * tip))
            edges.append((arm[-1], len(nodes) - 1))
            arm.append(len(nodes) - 1)
        arms.append(arm)
    return nodes, edges, arms


# Name: nodes, edges, start node, runs an animal makes without leaving an arm or
# loop (as nodes passed), and the fewest gaps a linear axis for it can have.
MAZES = {
    # A lap of the ring.
    "ring": (
        [(100 * np.cos(a), 100 * np.sin(a)) for a in RING_ANGLES],
        [(i, (i + 1) % 12) for i in range(12)],
        0,
        [[*range(12), 0]],
        0,
    ),
    # Stem 0-1-2, then a left and a right arm of three nodes each.
    "T": (
        [(0, 0), (0, 50), (0, 100), (-50, 100), (-100, 100), (50, 100), (100, 100)],
        # Drawn left, right, left, right, as a hand might.
        [(0, 1), (1, 2), (2, 3), (2, 5), (3, 4), (5, 6)],
        0,
        [[0, 1, 2], [2, 3, 4], [2, 5, 6]],
        1,
    ),
    # Center arm 0-1, and side arms that each turn a corner.
    "W": (
        [(100, 0), (100, 100), (0, 100), (0, 0), (200, 100), (200, 0)],
        [(0, 1), (1, 2), (1, 4), (2, 3), (4, 5)],
        0,
        [[0, 1, 2, 3], [0, 1], [1, 4, 5]],
        1,
    ),
    "plus": (
        *(plus := _arms((100, 0), (0, 100), (-100, 0), (0, -100), waypoints=2))[:2],
        3,  # the end of the first arm
        plus[2],
        2,
    ),
    "star": (
        *(
            star := _arms(
                *[
                    (100 * np.cos(a), 100 * np.sin(a))
                    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)
                ]
            )
        )[:2],
        0,  # the center
        star[2],
        7,
    ),
    # Two loops that share node 0.
    "figure eight": (
        [(0, 0), (50, 50), (100, 0), (50, -50), (-50, 50), (-100, 0), (-50, -50)],
        [(0, 1), (0, 4), (1, 2), (4, 5), (2, 3), (5, 6), (3, 0), (6, 0)],
        0,
        [[0, 1, 2, 3, 0], [0, 4, 5, 6, 0]],
        0,
    ),
}


@pytest.mark.parametrize("maze", MAZES)
def test_automatic_layout_keeps_each_arm_and_loop_in_one_piece(maze):
    """Steady running along an arm or loop is steady in linear position."""
    nodes, edges, start, runs, fewest_gaps = MAZES[maze]
    state = TrackBuilderState()
    for x, y in nodes:
        state.add_node(float(x), float(y))
    for edge in edges:
        assert state.add_edge(*edge)
    state.set_start_node(start)
    result = build_track_graph_result(state, None)

    assert len(result.edge_order) == len(edges)
    assert {frozenset(e) for e in result.edge_order} == {frozenset(e) for e in edges}
    assert result.edge_order == state.compute_edge_order()
    assert np.count_nonzero(result.edge_spacing) == fewest_gaps
    assert result.edge_order[0][0] == start

    env = result.to_environment(bin_size=5.0)
    pace = 1.0
    for run in runs:
        # Positions each `pace` along the run, starting half a step in so that no
        # sample sits on a node, where two edges meet.
        corners = np.array([nodes[i] for i in run], float)
        lengths = np.linalg.norm(np.diff(corners, axis=0), axis=1)
        along = np.arange(pace / 2, lengths.sum(), pace)
        at_corner = np.concatenate([[0.0], np.cumsum(lengths)])
        positions = np.column_stack(
            [np.interp(along, at_corner, corners[:, k]) for k in range(2)]
        )
        steps = np.diff(env.to_linear(positions))
        # One direction the whole way, at the pace of the run.
        np.testing.assert_allclose(steps * np.sign(steps[0]), pace, atol=1e-6)


def test_automatic_order_from_every_start_covers_every_edge_once():
    """Loops, dead ends and separate pieces, from any start node."""
    state = TrackBuilderState()
    for i in range(12):
        state.add_node(float(i % 4) * 10, float(i // 4) * 10)
    edges = [(0, 1), (1, 2), (2, 6), (6, 5), (5, 1), (2, 3), (5, 9), (8, 9), (7, 11)]
    for edge in edges:
        assert state.add_edge(*edge)
    for start in range(12):
        state.set_start_node(start)
        order = state.compute_edge_order()
        assert len(order) == len(edges)
        assert {frozenset(e) for e in order} == {frozenset(e) for e in edges}
        gaps = state.compute_edge_spacing()
        joined = [left[1] == right[0] for left, right in pairwise(order)]
        np.testing.assert_array_equal(gaps == 0, joined)
        if start not in (4, 10):  # nodes without an edge
            assert order[0][0] == start
