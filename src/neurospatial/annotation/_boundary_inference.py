"""Boundary inference algorithms for seeding annotation.

This module provides tools for inferring environment boundaries from
position data, allowing users to adjust pre-drawn boundaries in napari
rather than drawing from scratch.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from neurospatial._pynapple import reads_pynapple_samples
from neurospatial._stacklevel import _external_stacklevel
from neurospatial._validation import validate_choice

# Module logger for debug output
logger = logging.getLogger(__name__)

# Default alpha-shape radius: this fraction of the bounding-box diagonal, or
# this many mean sample spacings when the positions are sparser than that.
_RADIUS_FRACTION = 0.03
_RADIUS_SPACINGS = 2.0

# Threshold for showing progress message (number of position samples)
LARGE_DATASET_THRESHOLD = 10_000

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from shapely.geometry import Polygon
    from shapely.geometry.base import BaseGeometry


@dataclass(frozen=True)
class BoundaryConfig:
    """Configuration for boundary inference from positions.

    Parameters
    ----------
    method : {"alpha_shape", "convex_hull"}
        Boundary inference algorithm. Default is "alpha_shape".

        - "alpha_shape": Captures concave boundaries (L-shapes, mazes).
          Provides tighter fit to actual trajectory. Everything the outline
          encloses is filled, so a ring track becomes a disk: cut its center
          out as a hole.
        - "convex_hull": Fast, robust, always produces single polygon.
          Best when you want guaranteed simple results.
    buffer_fraction : float
        Buffer size as fraction of bounding box diagonal. For example,
        if your trajectory spans 100 cm, buffer_fraction=0.02 adds
        ~2 cm padding around the boundary. Default 0.02 (2%).
    simplify_fraction : float
        Simplification tolerance as fraction of bounding box diagonal.
        Default 0.01 (1%) removes jagged edges. Set to 0 to disable.
    alpha : float, optional
        How tightly the alpha shape follows the positions, in 1/length of
        their units: triangles between neighboring positions whose
        circumscribed circle has a radius of ``1 / alpha`` or more are left
        out. A larger value gives a tighter outline, a smaller one a looser
        outline that bridges wider gaps. Only used when
        method="alpha_shape".

        The default, None, takes the radius ``1 / alpha`` from the positions,
        so one trajectory gives the same shape in pixels, millimeters or
        centimeters: 3% of the bounding box diagonal, or twice the mean
        spacing of the distinct samples (the square root of their convex
        hull's area over their number) when that is larger, as for a short or
        slowly sampled recording. Gaps between maze arms wider than twice the
        radius stay open; ``buffer_fraction`` still widens every arm.

    Examples
    --------
    >>> config = BoundaryConfig(method="convex_hull", buffer_fraction=0.05)
    >>> config.method
    'convex_hull'
    >>> config.buffer_fraction
    0.05

    >>> # Default config uses alpha_shape with 2% buffer
    >>> default_config = BoundaryConfig()
    >>> default_config.method
    'alpha_shape'

    """

    method: Literal["alpha_shape", "convex_hull"] = "alpha_shape"
    buffer_fraction: float = 0.02
    simplify_fraction: float = 0.01
    alpha: float | None = None


@reads_pynapple_samples
def boundary_from_positions(
    positions: NDArray[np.float64],
    *,
    method: Literal["alpha_shape", "convex_hull"] | None = None,
    config: BoundaryConfig | None = None,
    buffer_fraction: float | None = None,
    simplify_fraction: float | None = None,
    **method_kwargs: Any,
) -> Polygon:
    """Infer environment boundary from position data.

    Parameters
    ----------
    positions : NDArray[np.float64], shape (n_samples, 2)
        Animal positions in (x, y) format. NaN/Inf values (lost tracking
        frames) are dropped before the boundary is inferred.
    method : {"alpha_shape", "convex_hull"}, optional
        Boundary inference algorithm. Overrides config.method if provided.
    config : BoundaryConfig, optional
        Full configuration object. If None, uses BoundaryConfig defaults.
    buffer_fraction : float, optional
        Override config.buffer_fraction.
    simplify_fraction : float, optional
        Override config.simplify_fraction.
    **method_kwargs
        Method-specific overrides: ``alpha`` for alpha_shape, in 1/length of
        the units of `positions` (larger = tighter).

    Returns
    -------
    Polygon
        Shapely Polygon representing inferred boundary, in the units of
        `positions` and without interior rings: areas the trajectory
        encloses but never enters are part of it.

    Raises
    ------
    ValueError
        If positions has wrong shape or insufficient points, or ``method`` is
        not ``"alpha_shape"`` or ``"convex_hull"``.

    Examples
    --------
    >>> rng = np.random.default_rng(42)
    >>> positions = rng.uniform(0, 100, (100, 2))
    >>> boundary = boundary_from_positions(positions)  # Uses defaults
    >>> boundary.is_valid
    True

    >>> # With custom config
    >>> config = BoundaryConfig(method="convex_hull", buffer_fraction=0.05)
    >>> boundary = boundary_from_positions(positions, config=config)

    Notes
    -----
    The default alpha is neurospatial's own rule; :class:`BoundaryConfig`
    describes it.

    """
    # Validate and cast input
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 2:
        msg = f"positions must have shape (n, 2), got {positions.shape}"
        raise ValueError(msg)

    # Filter out NaN/Inf values (common in tracking data for lost frames)
    valid_mask = np.all(np.isfinite(positions), axis=1)
    n_invalid = (~valid_mask).sum()
    positions = positions[valid_mask]

    if len(positions) < 3:
        msg = (
            f"positions must have at least 3 valid points, got {len(positions)} "
            f"(after filtering {n_invalid} NaN/Inf values)"
        )
        raise ValueError(
            msg,
        )

    # Check for degenerate cases (all points identical or collinear)
    unique_points = np.unique(positions, axis=0)
    if len(unique_points) < 3:
        msg = f"positions must have at least 3 unique points, got {len(unique_points)}"
        raise ValueError(
            msg,
        )

    # Build effective config
    cfg = config or BoundaryConfig()
    effective_method = validate_choice(
        method or cfg.method,
        ("alpha_shape", "convex_hull"),
        name="method",
        owner="boundary_from_positions()",
    )
    effective_buffer = (
        buffer_fraction if buffer_fraction is not None else cfg.buffer_fraction
    )
    effective_simplify = (
        simplify_fraction if simplify_fraction is not None else cfg.simplify_fraction
    )

    # Compute bounding box diagonal for fraction-based parameters
    bbox_min = positions.min(axis=0)
    bbox_max = positions.max(axis=0)
    bbox_diagonal = np.linalg.norm(bbox_max - bbox_min)

    # Dispatch to method
    n_pieces = 1
    if effective_method == "convex_hull":
        boundary = _convex_hull_boundary(positions)
    else:  # "alpha_shape"
        given_alpha = method_kwargs.get("alpha", cfg.alpha)
        alpha = (
            _default_alpha(unique_points, float(bbox_diagonal))
            if given_alpha is None
            else float(given_alpha)
        )
        boundary, n_pieces = _alpha_shape_boundary(positions, alpha)

    # Apply buffer (fraction of bbox diagonal)
    if effective_buffer > 0:
        buffer_distance = effective_buffer * bbox_diagonal
        boundary = boundary.buffer(buffer_distance, join_style="round")

    # Apply simplification (fraction of bbox diagonal)
    if effective_simplify > 0:
        simplify_tolerance = effective_simplify * bbox_diagonal
        boundary = boundary.simplify(simplify_tolerance, preserve_topology=True)

    if n_pieces > 1:
        _warn_about_pieces(positions, boundary, n_pieces, alpha)
    return boundary


def _warn_about_pieces(
    positions: NDArray[np.float64], boundary: Polygon, n_pieces: int, alpha: float
) -> None:
    """Say how much of the recording the one returned piece leaves out."""
    import warnings

    import shapely

    shapely.prepare(boundary)
    outside = ~shapely.intersects_xy(boundary, positions[:, 0], positions[:, 1])
    warnings.warn(
        f"The alpha shape of your positions has {n_pieces} disconnected regions, "
        f"and only the largest is returned: {outside.mean():.1%} of the position "
        f"samples ({outside.sum():,} of {len(positions):,}) lie outside the "
        f"boundary. The alpha-shape radius was {1 / alpha:.3g} (1/alpha, in the "
        "units of the positions); parts of the trajectory farther apart than "
        "about twice that stay separate.\n\n"
        "To fix:\n"
        f"  1. Decrease alpha from {alpha:.3g} to ~{alpha / 2:.3g} for a looser "
        "boundary\n"
        "  2. Use method='convex_hull' for guaranteed single polygon\n"
        "  3. If the parts are separate environments, pass the positions of one "
        "at a time",
        UserWarning,
        stacklevel=_external_stacklevel(),
    )


def _convex_hull_boundary(positions: NDArray[np.float64]) -> Polygon:
    """Compute convex hull boundary.

    Parameters
    ----------
    positions : NDArray[np.float64], shape (n_samples, 2)
        Animal positions in (x, y) format.

    Returns
    -------
    Polygon
        Shapely Polygon representing convex hull.

    Raises
    ------
    ValueError
        If points are collinear or degenerate.

    """
    from scipy.spatial import ConvexHull, QhullError
    from shapely.geometry import Polygon

    try:
        hull = ConvexHull(positions)
    except QhullError as e:
        msg = (
            "Cannot compute convex hull: points may be collinear or degenerate. "
            f"Original error: {e}"
        )
        raise ValueError(
            msg,
        ) from e

    vertices = positions[hull.vertices]
    return Polygon(vertices)


def _default_alpha(unique_points: NDArray[np.float64], bbox_diagonal: float) -> float:
    """The alpha whose radius follows the positions' extent and sampling.

    Parameters
    ----------
    unique_points : NDArray[np.float64], shape (n_unique, 2)
        The distinct positions; a resting animal repeats one many times.
    bbox_diagonal : float
        Diagonal of the positions' bounding box, in their units.

    Returns
    -------
    float
        Alpha, in 1/length of the units of the positions.
    """
    import shapely

    hull_area = shapely.convex_hull(shapely.multipoints(unique_points)).area
    spacing = np.sqrt(hull_area / len(unique_points))
    return float(
        1.0 / max(_RADIUS_FRACTION * bbox_diagonal, _RADIUS_SPACINGS * spacing)
    )


def _alpha_shape(points: NDArray[np.float64], alpha: float) -> BaseGeometry:
    """The alpha shape of 2-D points: the union of Delaunay triangles whose
    circumradius is below ``1 / alpha``, with every region their outline
    encloses filled.

    Fewer than four points, or ``alpha <= 0``, give the convex hull. The same
    construction as the ``alphashape`` package, vectorized.
    """
    import shapely
    from scipy.spatial import Delaunay
    from shapely.geometry import MultiPoint

    if len(points) < 4 or alpha <= 0:
        return MultiPoint(points).convex_hull
    simplices = Delaunay(points).simplices
    corners = points[simplices]  # (n_triangles, 3, 2)
    a = np.linalg.norm(corners[:, 1] - corners[:, 2], axis=1)
    b = np.linalg.norm(corners[:, 0] - corners[:, 2], axis=1)
    c = np.linalg.norm(corners[:, 0] - corners[:, 1], axis=1)
    d1 = corners[:, 1] - corners[:, 0]
    d2 = corners[:, 2] - corners[:, 0]
    area = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        radius = np.where(area > 0, a * b * c / (4 * area), np.inf)
    kept = simplices[radius < 1.0 / alpha]
    # The edges of exactly one kept triangle bound the shape; every region they
    # enclose is part of it, holes included.
    edges = np.sort(kept[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = shapely.linestrings(points[edges[counts == 1]])
    return shapely.union_all(shapely.get_parts(shapely.polygonize(boundary)))


def _alpha_shape_boundary(
    positions: NDArray[np.float64],
    alpha: float,
) -> tuple[Polygon, int]:
    """Compute alpha shape (concave hull) boundary.

    Parameters
    ----------
    positions : NDArray[np.float64], shape (n_samples, 2)
        Animal positions in (x, y) format.
    alpha : float
        Tightness, in 1/length: triangles with a circumradius of
        ``1 / alpha`` or more are dropped (larger = tighter fit).

    Returns
    -------
    boundary : Polygon
        The largest polygon of the alpha shape.
    n_pieces : int
        How many disconnected polygons the alpha shape has.

    Raises
    ------
    ValueError
        If the alpha shape collapses to a degenerate (non-``Polygon`` or
        empty) geometry, e.g. when the positions are nearly collinear,
        too sparse, or alpha is too large.

    """
    from shapely.geometry import MultiPolygon, Polygon

    # Progress feedback for large datasets
    n_points = len(positions)
    if n_points >= LARGE_DATASET_THRESHOLD:
        logger.info(
            "Computing alpha shape for %d points (this may take a moment)...",
            n_points,
        )
        # Also print to stdout for users who don't have logging configured
        print(  # noqa: T201  # notice for users who have not configured logging
            f"Computing alpha shape boundary for {n_points:,} positions...",
            file=sys.stderr,
            flush=True,
        )

    result = _alpha_shape(positions, alpha)

    if n_points >= LARGE_DATASET_THRESHOLD:
        logger.info("Alpha shape computation complete")

    if isinstance(result, MultiPolygon):
        return max(result.geoms, key=lambda piece: piece.area), len(result.geoms)

    # Validate the single-geometry result before returning. The alpha shape can
    # return a Point / LineString / empty Polygon / GeometryCollection when the
    # input points are collinear, near-duplicate, or too sparse for the chosen
    # alpha; downstream code assumes a non-empty Polygon.
    if not isinstance(result, Polygon) or result.is_empty:
        msg = (
            f"Alpha shape produced a degenerate boundary "
            f"({type(result).__name__}"
            f"{', empty' if getattr(result, 'is_empty', False) else ''}) "
            f"from {n_points} position(s) at alpha={alpha:.3g}. "
            f"This usually means the positions are nearly collinear, "
            f"contain too few distinct points, or alpha is too large.\n\n"
            f"To fix:\n"
            f"  1. Decrease alpha from {alpha:.3g} to ~{alpha / 2:.3g} for a "
            f"looser boundary\n"
            f"  2. Use method='convex_hull' for a guaranteed single polygon\n"
            f"  3. Add more position samples or remove duplicate points"
        )
        raise ValueError(
            msg,
        )

    return result, 1
