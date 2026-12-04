"""Declared tracks: fitting their graphs to tracked samples, and where samples lie."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import networkx as nx

__all__ = [
    "NearestSegment",
    "fit_graph_nodes",
    "nearest_segment",
    "placement_tolerance",
    "track_graph",
]


class NearestSegment(NamedTuple):
    """Each point's nearest segment and where the point lies against it.

    Attributes
    ----------
    distance : ndarray, shape (n_points,)
        Distance to the nearest segment, in the points' unit.
    segment : ndarray of int, shape (n_points,)
        Index of that segment; the first of equally near ones.
    along : ndarray, shape (n_points,)
        Where the point projects along that segment, as a share of its length
        from its start, clipped to [0, 1].
    lateral : ndarray, shape (n_points,)
        Signed distance across that segment's line, positive to the left of
        the direction from its start to its end.
    """

    distance: NDArray[np.float64]
    segment: NDArray[np.intp]
    along: NDArray[np.float64]
    lateral: NDArray[np.float64]


def nearest_segment(
    points: NDArray[np.float64],
    starts: NDArray[np.float64],
    ends: NDArray[np.float64],
) -> NearestSegment:
    """Find each point's nearest segment, and its offsets from that segment.

    Parameters
    ----------
    points : ndarray, shape (n_points, 2)
        Finite points.
    starts, ends : ndarray, shape (n_segments, 2)
        Each segment's two ends, of nonzero length.

    Returns
    -------
    NearestSegment
    """
    distance = np.full(len(points), np.inf)
    segment = np.zeros(len(points), dtype=np.intp)
    along = np.zeros(len(points))
    # A loop over segments, vectorized over points: tracks have few segments.
    for k, (start, end) in enumerate(zip(starts, ends, strict=True)):
        step = end - start
        relative = points - start
        t = np.clip(relative @ step / (step @ step), 0.0, 1.0)
        here = np.linalg.norm(relative - t[:, None] * step, axis=1)
        closer = here < distance
        distance[closer] = here[closer]
        segment[closer] = k
        along[closer] = t[closer]
    steps = ends - starts
    lengths = np.array([np.linalg.norm(step) for step in steps])
    relative = points - starts[segment]
    cross = steps[segment, 0] * relative[:, 1] - steps[segment, 1] * relative[:, 0]
    return NearestSegment(distance, segment, along, cross / lengths[segment])


def placement_tolerance(
    distance: NDArray[np.float64],
    quantile: float,
    *,
    floor: float,
    measured: str,
    reason: str,
) -> tuple[float, float | None, str]:
    """A track's ``track_width`` from its tracked samples' distance to it, and why.

    Twice ``quantile`` of ``distance``, and at least ``floor``, so that about
    ``1 - quantile`` of the samples fall in no bin by construction.

    Parameters
    ----------
    distance : ndarray, shape (n_tracked,)
        Each tracked sample's distance from the track, cm.
    quantile : float
        The quantile of ``distance`` that half the width is.
    floor : float
        The narrowest width, cm: one bin, or a stated physical width.
    measured : str
        What ``distance`` is, the evidence's opening words, for example
        ``"the tracked point's distance from the track"``.
    reason : str
        Why that quantile, one or more sentences.

    Returns
    -------
    width : float
        ``track_width``, cm.
    width_quantile : float or None
        ``quantile`` when it set the width; None when ``floor`` did.
    evidence : str
        The inferred ``Conversion``'s evidence.
    """
    reach = float(np.quantile(distance, quantile))
    width = max(2 * reach, floor)
    evidence = (
        f"{measured}: median {np.median(distance):.2f} cm, "
        f"{quantile:.0%} quantile {reach:.3g} cm; "
        f"{np.mean(distance > width / 2):.1%} of tracked samples lie beyond the "
        f"tolerance, by construction, and fall in no bin. {reason} track_width "
        "decides only which samples are placed, not the bins, their lengths or "
        "connectivity"
    )
    return width, quantile if width == 2 * reach else None, evidence


#: How far a fitted node may be pulled by one sample, cm; samples per fit; points
#: along each edge; and the seed of the sample subset.
_FIT_CAP = 10.0
_FIT_SAMPLES = 6000
_EDGE_POINTS = 25
_FIT_SEED = 0


def track_graph(
    nodes: Mapping[str, NDArray[np.float64]], edges: Sequence[tuple[str, str]]
) -> nx.Graph:
    """A track graph with the node positions, and the edges at their lengths.

    Parameters
    ----------
    nodes : mapping of str to ndarray, shape (2,)
        Each node's position, in insertion order.
    edges : sequence of (str, str)
        The track's edges.

    Returns
    -------
    networkx.Graph
        Nodes with ``pos``, edges with ``distance`` and ``edge_id=None``.
    """
    import networkx as nx

    graph = nx.Graph()
    for name, position in nodes.items():
        graph.add_node(name, pos=tuple(float(value) for value in position))
    for a, b in edges:
        graph.add_edge(
            a, b, distance=float(np.linalg.norm(nodes[a] - nodes[b])), edge_id=None
        )
    return graph


def fit_graph_nodes(
    samples: NDArray[np.float64],
    names: Sequence[str],
    edges: Sequence[tuple[str, str]],
    starts: Callable[[NDArray[np.float64]], list[NDArray[np.float64]]],
) -> dict[str, NDArray[np.float64]]:
    """A track graph's node positions fitted to tracked samples.

    Two truncated squared terms: the samples' distance to the track (the track
    must pass where the samples are), and the distance from points along each
    edge to the nearest sample (the track must not run where none is). At most
    6,000 samples, a seeded subset, enter the fit; each starting layout is
    fitted and the lowest loss is kept.

    Parameters
    ----------
    samples : ndarray, shape (n_samples, 2)
        Tracked positions, cm.
    names : sequence of str
        The nodes, in the order of the starting layouts' rows.
    edges : sequence of (str, str)
        The track's edges.
    starts : callable
        Given the samples that enter the fit, shape (n_fit, 2), the starting
        layouts, each of shape (n_nodes, 2) in ``names`` order.

    Returns
    -------
    dict of str to ndarray, shape (2,)
        Each node's fitted position, in ``names`` order.
    """
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(_FIT_SEED)
    if len(samples) > _FIT_SAMPLES:
        samples = samples[rng.choice(len(samples), _FIT_SAMPLES, replace=False)]
    tree = cKDTree(samples)
    index = {name: k for k, name in enumerate(names)}
    a = np.array([index[first] for first, _ in edges])
    b = np.array([index[second] for _, second in edges])
    steps = np.linspace(0.0, 1.0, _EDGE_POINTS)[None, :, None]

    def loss(flat: NDArray[np.float64]) -> float:
        nodes = flat.reshape(-1, 2)
        to_track = nearest_segment(samples, nodes[a], nodes[b]).distance
        along = nodes[a][:, None] + steps * (nodes[b] - nodes[a])[:, None]
        to_samples = tree.query(along.reshape(-1, 2))[0]
        lengths = np.linalg.norm(nodes[b] - nodes[a], axis=1)
        weight = np.repeat(lengths / max(lengths.sum(), 1e-12), _EDGE_POINTS)
        return float(
            np.mean(np.minimum(to_track, _FIT_CAP) ** 2)
            + np.sum(weight * np.minimum(to_samples, _FIT_CAP) ** 2) / _EDGE_POINTS
        )

    fits = [
        minimize(loss, start.ravel(), method="L-BFGS-B") for start in starts(samples)
    ]
    best = min(fits, key=lambda fit: fit.fun).x.reshape(-1, 2)
    return dict(zip(names, best, strict=True))

