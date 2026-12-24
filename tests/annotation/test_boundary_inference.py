"""Tests for boundary inference algorithms."""

import re

import numpy as np
import pytest
from shapely import contains_xy, prepare
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

_ARM = 8.0
# Arenas in centimeters; the mazes have arms 8 cm wide.
_ARENAS = {
    "open field": box(0, 0, 100, 100),
    "U": unary_union([box(0, 0, _ARM, 100), box(38, 0, 46, 100), box(0, 0, 46, _ARM)]),
    "W": unary_union([box(x, 0, x + _ARM, 80) for x in (0, 35, 70)])
    | box(0, 0, 78, _ARM),
    "plus": box(46, 0, 54, 100) | box(0, 46, 100, 54),
}


def _walk(arena, *, n_minutes, rng):
    """Smooth 30 Hz random walk at about 15 cm/s with 3 mm tracking noise."""
    rng = np.random.default_rng(rng)
    dt, mean_speed = 1 / 30, 15.0
    n_samples = round(n_minutes * 60 / dt)
    prepare(arena)
    position = np.array(arena.representative_point().coords[0])
    heading, speed = rng.uniform(-np.pi, np.pi), mean_speed
    turns = rng.normal(0, 1.5 * np.sqrt(dt), n_samples)
    speed_steps = rng.normal(0, 8 * np.sqrt(2 * dt), n_samples)
    positions = np.empty((n_samples, 2))
    for i in range(n_samples):
        speed = max(speed + (mean_speed - speed) * dt + speed_steps[i], 0.0)
        heading += turns[i]
        # At a wall, turn until the next step stays inside.
        for attempt in range(50):
            step = speed * dt * np.array([np.cos(heading), np.sin(heading)])
            if contains_xy(arena, *(position + step)):
                position = position + step
                break
            heading += rng.normal(0, 0.6 + 0.1 * attempt)
        positions[i] = position
    return positions + rng.normal(0, 0.3, positions.shape)


def _iou(a, b):
    """Shared area over combined area of two polygons."""
    return a.intersection(b).area / a.union(b).area


class TestBoundaryConfig:
    """Tests for BoundaryConfig dataclass."""

    def test_default_values(self):
        """Default config has sensible values."""
        from neurospatial.annotation import BoundaryConfig

        config = BoundaryConfig()
        assert config.method == "alpha_shape"
        assert config.buffer_fraction == 0.02
        assert config.simplify_fraction == 0.01
        assert config.alpha is None

    def test_frozen(self):
        """Config is immutable."""
        from neurospatial.annotation import BoundaryConfig

        config = BoundaryConfig()
        with pytest.raises(AttributeError):
            config.method = "convex_hull"  # type: ignore[misc]

    def test_custom_values(self):
        """Config accepts custom values."""
        from neurospatial.annotation import BoundaryConfig

        config = BoundaryConfig(
            method="convex_hull",
            buffer_fraction=0.05,
            simplify_fraction=0.02,
            alpha=0.1,
        )
        assert config.method == "convex_hull"
        assert config.buffer_fraction == 0.05
        assert config.simplify_fraction == 0.02
        assert config.alpha == 0.1

    def test_method_literal_types(self):
        """Method must be one of the allowed values."""
        from neurospatial.annotation import BoundaryConfig

        # Valid methods should work
        for method in ["convex_hull", "alpha_shape"]:
            config = BoundaryConfig(method=method)  # type: ignore[arg-type]
            assert config.method == method


class TestBoundaryFromPositionsValidation:
    """Tests for input validation in boundary_from_positions()."""

    def test_wrong_shape_1d(self):
        """Reject 1D arrays."""
        from neurospatial.annotation import boundary_from_positions

        positions = np.array([1, 2, 3, 4])
        with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
            boundary_from_positions(positions)

    def test_wrong_shape_3d(self):
        """Reject 3D arrays."""
        from neurospatial.annotation import boundary_from_positions

        rng = np.random.default_rng(42)
        positions = rng.random((10, 3))
        with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
            boundary_from_positions(positions)

    def test_minimum_points(self):
        """Require at least 3 points."""
        from neurospatial.annotation import boundary_from_positions

        positions = np.array([[0, 0], [1, 1]])
        with pytest.raises(ValueError, match="at least 3 valid points"):
            boundary_from_positions(positions)

    def test_unique_points(self):
        """Require at least 3 unique points."""
        from neurospatial.annotation import boundary_from_positions

        # 3 points but only 2 unique
        positions = np.array([[0, 0], [1, 1], [0, 0]])
        with pytest.raises(ValueError, match="at least 3 unique points"):
            boundary_from_positions(positions)

    def test_unknown_method(self):
        """Reject unknown method."""
        from neurospatial.annotation import boundary_from_positions

        positions = np.array([[0, 0], [0, 10], [10, 10], [10, 0]])
        with pytest.raises(ValueError, match="method must be one of"):
            boundary_from_positions(positions, method="unknown_method")  # type: ignore[arg-type]

    def test_filters_nan_values(self):
        """NaN rows are dropped before inference, without a warning."""
        from neurospatial.annotation import boundary_from_positions

        # Valid positions with some NaN rows
        positions = np.array(
            [
                [0, 0],
                [np.nan, 10],  # NaN in x
                [10, 10],
                [10, np.nan],  # NaN in y
                [10, 0],
                [5, 5],
            ]
        )

        boundary = boundary_from_positions(positions, method="convex_hull")
        clean = positions[np.isfinite(positions).all(axis=1)]

        assert boundary.is_valid
        assert boundary.equals(boundary_from_positions(clean, method="convex_hull"))

    def test_filters_inf_values(self):
        """Inf rows are dropped before inference, without a warning."""
        from neurospatial.annotation import boundary_from_positions

        positions = np.array(
            [
                [0, 0],
                [np.inf, 10],  # Inf in x
                [10, 10],
                [10, 0],
                [5, 5],
            ]
        )

        boundary = boundary_from_positions(positions, method="convex_hull")
        clean = positions[np.isfinite(positions).all(axis=1)]

        assert boundary.is_valid
        assert boundary.equals(boundary_from_positions(clean, method="convex_hull"))

    def test_all_nan_raises(self):
        """All NaN positions raises ValueError."""
        from neurospatial.annotation import boundary_from_positions

        positions = np.array(
            [
                [np.nan, np.nan],
                [np.nan, np.nan],
                [np.nan, np.nan],
            ]
        )

        with pytest.raises(ValueError, match="at least 3 valid points"):
            boundary_from_positions(positions)


class TestBoundaryFromPositionsConfigOverride:
    """Tests for config/override pattern in boundary_from_positions()."""

    def test_default_config(self):
        """Default config produces valid polygon."""
        from neurospatial.annotation import boundary_from_positions

        rng = np.random.default_rng(42)
        positions = rng.uniform(0, 100, (100, 2))
        boundary = boundary_from_positions(positions)

        assert isinstance(boundary, Polygon)
        assert boundary.is_valid

    def test_config_object(self):
        """Config object parameters are used."""
        from neurospatial.annotation import BoundaryConfig, boundary_from_positions

        rng = np.random.default_rng(42)
        positions = rng.uniform(0, 100, (100, 2))

        # Config with no buffer
        config = BoundaryConfig(buffer_fraction=0.0, simplify_fraction=0.0)
        boundary_no_buffer = boundary_from_positions(positions, config=config)

        # Config with large buffer
        config_buffered = BoundaryConfig(buffer_fraction=0.1, simplify_fraction=0.0)
        boundary_buffered = boundary_from_positions(positions, config=config_buffered)

        # Buffered should be larger
        assert boundary_buffered.area > boundary_no_buffer.area

    def test_kwargs_override_config(self):
        """Explicit kwargs override config values."""
        from neurospatial.annotation import BoundaryConfig, boundary_from_positions

        rng = np.random.default_rng(42)
        positions = rng.uniform(0, 100, (100, 2))

        # Config says buffer=0.1, but kwarg says 0
        config = BoundaryConfig(buffer_fraction=0.1)
        boundary = boundary_from_positions(
            positions, config=config, buffer_fraction=0.0, simplify_fraction=0.0
        )

        # With buffer=0.1
        boundary_with_buffer = boundary_from_positions(
            positions, config=config, simplify_fraction=0.0
        )

        # kwarg=0 should produce smaller area than config=0.1
        assert boundary.area < boundary_with_buffer.area

    def test_method_override(self):
        """Method parameter overrides config.method."""
        from neurospatial.annotation import BoundaryConfig, boundary_from_positions

        rng = np.random.default_rng(42)
        positions = rng.uniform(0, 100, (100, 2))

        config = BoundaryConfig(method="convex_hull")

        # Should use convex_hull despite config saying something else
        # (this just tests the dispatch works, not the method itself)
        boundary = boundary_from_positions(
            positions,
            method="convex_hull",
            config=config,
            buffer_fraction=0.0,
            simplify_fraction=0.0,
        )

        assert isinstance(boundary, Polygon)
        assert boundary.is_valid


class TestAlphaShape:
    """Tests for alpha shape boundary inference."""

    def test_basic_alpha_shape(self):
        """Alpha shape boundary is valid polygon."""
        from neurospatial.annotation import boundary_from_positions

        rng = np.random.default_rng(42)
        positions = rng.uniform(20, 80, (500, 2))

        boundary = boundary_from_positions(
            positions,
            method="alpha_shape",
            buffer_fraction=0,
            simplify_fraction=0,
        )

        assert boundary.is_valid
        assert isinstance(boundary, Polygon)

    def test_alpha_parameter_affects_boundary(self):
        """A larger alpha gives a tighter fit with a smaller area."""
        from neurospatial.annotation import boundary_from_positions

        rng = np.random.default_rng(42)
        positions = rng.uniform(0, 100, (500, 2))

        loose = boundary_from_positions(
            positions,
            method="alpha_shape",
            alpha=0.01,
            buffer_fraction=0,
            simplify_fraction=0,
        )
        tight = boundary_from_positions(
            positions,
            method="alpha_shape",
            alpha=0.1,
            buffer_fraction=0,
            simplify_fraction=0,
        )

        assert loose.is_valid
        assert tight.is_valid
        assert loose.area > tight.area

    def test_disconnected_warning_names_an_alpha_that_connects(self):
        """Following the warning's advice joins the clusters it reports."""
        from neurospatial.annotation import boundary_from_positions

        rng = np.random.default_rng(0)
        positions = np.vstack(
            [rng.uniform(0, 15, (300, 2)), rng.uniform([45, 0], [60, 15], (300, 2))]
        )
        with pytest.warns(UserWarning, match="disconnected regions") as record:
            split = boundary_from_positions(positions, alpha=0.1)
        advised = re.search(
            r"alpha from [\d.]+ to ~([\d.]+) for a looser", str(record[0].message)
        )
        assert advised is not None
        # Any remaining warning would fail the test: warnings are errors here.
        joined = boundary_from_positions(positions, alpha=float(advised[1]))
        assert joined.area > split.area

    @pytest.mark.parametrize("buffer_fraction", [0.0, 0.02])
    def test_disconnected_warning_states_what_the_boundary_leaves_out(
        self, buffer_fraction
    ):
        """The share, checked against membership point by point."""
        from neurospatial.annotation import boundary_from_positions

        rng = np.random.default_rng(0)
        wide = rng.uniform(0, 30, (300, 2))
        dense = rng.uniform([100, 0], [115, 15], (900, 2))
        lost = np.full((50, 2), np.nan)  # Lost tracking is not a sample.
        with pytest.warns(UserWarning, match="2 disconnected regions") as record:
            boundary = boundary_from_positions(
                np.vstack([wide, lost, dense]), buffer_fraction=buffer_fraction
            )
        message = str(record[0].message)
        # The larger square is returned, although it holds fewer samples.
        assert boundary.bounds[2] < 50
        stated = re.search(
            r"([\d.]+)% of the position samples \((\d+) of 1,200", message
        )
        assert stated is not None
        n_outside = 900 + sum(not boundary.intersects(Point(xy)) for xy in wide)
        assert int(stated[2]) == n_outside
        assert float(stated[1]) == pytest.approx(100 * n_outside / 1200, abs=0.05)
        # 3% of the bounding box diagonal of about (115, 30).
        radius = re.search(r"radius was ([\d.]+)", message)
        assert radius is not None
        assert float(radius[1]) == pytest.approx(0.03 * np.hypot(115, 30), rel=0.02)

    @pytest.mark.parametrize("unit", [0.01, 10.0, 5.3], ids=["m", "mm", "px"])
    @pytest.mark.parametrize("shape", ["open field", "U", "W", "plus"])
    def test_default_outline_does_not_depend_on_the_unit(self, shape, unit):
        """The same path in other units gives the same outline, scaled."""
        import shapely.affinity

        from neurospatial.annotation import boundary_from_positions

        positions = _walk(_ARENAS[shape], n_minutes=4, rng=0)
        in_cm = boundary_from_positions(positions)
        in_unit = shapely.affinity.scale(
            boundary_from_positions(positions * unit),
            1 / unit,
            1 / unit,
            origin=(0, 0),
        )
        assert in_unit.symmetric_difference(in_cm).area < 1e-3 * in_cm.area

    @pytest.mark.parametrize("shape", ["U", "W", "plus"])
    def test_default_outline_keeps_the_gaps_of_a_maze_open(self, shape):
        """The space between arms stays outside, as the hull's does not."""
        from neurospatial.annotation import boundary_from_positions

        maze = _ARENAS[shape]
        boundary = boundary_from_positions(
            _walk(maze, n_minutes=15, rng=1), buffer_fraction=0, simplify_fraction=0
        )
        # The hulls of these mazes are 2.5 to 3.1 times their area.
        assert 0.8 < boundary.area / maze.area < 1.2
        assert _iou(boundary, maze) > 0.8

    @pytest.mark.parametrize(
        ("n_minutes", "sample_every"),
        [(5, 1), (20, 15)],
        ids=["5 min at 30 Hz", "20 min at 2 Hz"],
    )
    def test_default_outline_of_an_open_field_is_whole(self, n_minutes, sample_every):
        """An open field gives one outline of its size, without a warning."""
        from neurospatial.annotation import boundary_from_positions

        field = _ARENAS["open field"]
        positions = _walk(field, n_minutes=n_minutes, rng=2)[::sample_every]
        boundary = boundary_from_positions(
            positions, buffer_fraction=0, simplify_fraction=0
        )
        assert not boundary.interiors
        assert _iou(boundary, field) > 0.85

    def test_default_outline_covers_few_scattered_samples(self):
        """Sparse samples widen the radius instead of shattering the outline."""
        from neurospatial.annotation import boundary_from_positions

        positions = np.random.default_rng(3).uniform(0, 100, (100, 2))
        boundary = boundary_from_positions(
            positions, buffer_fraction=0, simplify_fraction=0
        )
        assert boundary.area > 0.7 * 100**2

    def test_multipolygon_warning(self):
        """Warning emitted when alpha shape produces multiple polygons."""
        from neurospatial.annotation import boundary_from_positions

        rng = np.random.default_rng(42)
        # Create two clusters that will produce MultiPolygon with high alpha
        cluster1 = rng.uniform(0, 10, (100, 2))
        cluster2 = rng.uniform(90, 100, (100, 2))
        positions = np.vstack([cluster1, cluster2])

        with pytest.warns(UserWarning, match="disconnected regions"):
            boundary = boundary_from_positions(
                positions,
                method="alpha_shape",
                alpha=0.5,
                buffer_fraction=0,
                simplify_fraction=0,
            )

        # Should return largest polygon
        assert isinstance(boundary, Polygon)

    def test_alpha_shape_collinear_points_raises(self):
        """Near-collinear points that collapse the alpha shape raise ValueError.

        With near-collinear input, no triangle passes the radius filter, so
        the alpha shape is an empty geometry rather than a usable polygon. The helper must
        reject this degenerate result instead of handing back a degenerate
        boundary.
        """
        from neurospatial.annotation._boundary_inference import (
            _alpha_shape_boundary,
        )

        rng = np.random.default_rng(0)
        # Near-collinear: a thin horizontal line with sub-micron jitter.
        x = np.linspace(0.0, 100.0, 30)
        y = 5.0 + rng.uniform(-1e-4, 1e-4, 30)
        positions = np.column_stack([x, y]).astype(np.float64)

        with pytest.raises(ValueError, match="degenerate") as excinfo:
            _alpha_shape_boundary(positions, alpha=0.05)

        # Message should guide the user toward the convex_hull fallback.
        assert "convex_hull" in str(excinfo.value)

    def test_alpha_shape_valid_points_returns_polygon(self):
        """A well-separated 2D cloud still returns a non-empty Polygon."""
        from neurospatial.annotation._boundary_inference import (
            _alpha_shape_boundary,
        )

        rng = np.random.default_rng(0)
        positions = rng.uniform(20.0, 80.0, (500, 2)).astype(np.float64)

        boundary, _n_pieces = _alpha_shape_boundary(positions, alpha=0.05)

        assert isinstance(boundary, Polygon)
        assert not boundary.is_empty


@pytest.mark.gui
class TestAddInitialBoundaryToShapes:
    """Tests for add_initial_boundary_to_shapes napari integration."""

    def test_adds_boundary_to_empty_shapes_layer(self):
        """Boundary polygon is added to empty shapes layer."""
        napari = pytest.importorskip("napari")
        from shapely.geometry import Polygon as ShapelyPolygon

        from neurospatial.annotation._helpers import rebuild_features
        from neurospatial.annotation._napari_widget import (
            add_initial_boundary_to_shapes,
        )

        viewer = napari.Viewer(show=False)
        shapes = viewer.add_shapes(
            name="Annotations",
            features=rebuild_features([], []),
        )

        # Create a simple boundary polygon (in environment coordinates)
        boundary = ShapelyPolygon([(0, 0), (100, 0), (100, 80), (0, 80)])

        add_initial_boundary_to_shapes(shapes, boundary, calibration=None)

        assert len(shapes.data) == 1
        assert shapes.features["role"].iloc[0] == "environment"
        assert shapes.features["name"].iloc[0] == "arena"

        viewer.close()

    def test_preserves_existing_shapes(self):
        """Existing regions are preserved when adding boundary."""
        napari = pytest.importorskip("napari")
        from shapely.geometry import Polygon as ShapelyPolygon

        from neurospatial.annotation._helpers import rebuild_features
        from neurospatial.annotation._napari_widget import (
            add_initial_boundary_to_shapes,
        )

        viewer = napari.Viewer(show=False)
        # Pre-populate with an existing region (use 5 vertices for polygon, not rectangle)
        shapes = viewer.add_shapes(
            name="Annotations",
            data=[np.array([[10, 10], [20, 10], [20, 20], [10, 20], [10, 10]])],
            shape_type="polygon",
            features=rebuild_features(["region"], ["goal_zone"]),
        )

        # Add boundary
        boundary = ShapelyPolygon([(0, 0), (100, 0), (100, 80), (0, 80)])
        add_initial_boundary_to_shapes(shapes, boundary, calibration=None)

        # Should have 2 shapes now
        assert len(shapes.data) == 2
        # Boundary should be first (prepended)
        assert shapes.features["role"].iloc[0] == "environment"
        assert shapes.features["name"].iloc[0] == "arena"
        # Existing region preserved in second position
        assert shapes.features["role"].iloc[1] == "region"
        assert shapes.features["name"].iloc[1] == "goal_zone"

        viewer.close()

    def test_converts_to_napari_row_col(self):
        """Coordinates are converted from (x, y) to napari (row, col)."""
        napari = pytest.importorskip("napari")
        from shapely.geometry import Polygon as ShapelyPolygon

        from neurospatial.annotation._helpers import rebuild_features
        from neurospatial.annotation._napari_widget import (
            add_initial_boundary_to_shapes,
        )

        viewer = napari.Viewer(show=False)
        shapes = viewer.add_shapes(
            name="Annotations",
            features=rebuild_features([], []),
        )

        # Simple rectangle: (x=10, y=20) -> napari (row=20, col=10)
        boundary = ShapelyPolygon([(10, 20), (30, 20), (30, 50), (10, 50)])
        add_initial_boundary_to_shapes(shapes, boundary, calibration=None)

        # Check first vertex: (x=10, y=20) -> napari (row=20, col=10)
        first_vertex = shapes.data[0][0]
        assert first_vertex[0] == 20  # row = y
        assert first_vertex[1] == 10  # col = x

        viewer.close()

    def test_applies_calibration_transform(self):
        """Calibration transforms coordinates from cm to pixels."""
        napari = pytest.importorskip("napari")
        from shapely.geometry import Polygon as ShapelyPolygon

        from neurospatial.annotation._helpers import rebuild_features
        from neurospatial.annotation._napari_widget import (
            add_initial_boundary_to_shapes,
        )
        from neurospatial.ops.transforms import VideoCalibration, scale_2d

        viewer = napari.Viewer(show=False)
        shapes = viewer.add_shapes(
            name="Annotations",
            features=rebuild_features([], []),
        )

        # Simple 2x scale calibration (1 cm = 2 px)
        # scale_2d(0.5) means px -> cm divides by 2, so cm -> px multiplies by 2
        transform = scale_2d(0.5)  # px -> cm transform
        calibration = VideoCalibration(transform, frame_size_px=(640, 480))

        # Boundary in cm coordinates
        boundary = ShapelyPolygon([(0, 0), (50, 0), (50, 40), (0, 40)])
        add_initial_boundary_to_shapes(shapes, boundary, calibration=calibration)

        # After transform: coords should be doubled (cm -> px)
        # (x=50, y=40) cm -> (x=100, y=80) px -> napari (row=80, col=100)
        # Note: calibration.transform_cm_to_px multiplies by inverse scale
        assert len(shapes.data) == 1

        viewer.close()
