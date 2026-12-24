"""What the napari view puts on its canvas: directions, line widths, missing bins.

``CanvasViewer`` holds real napari layers and a real camera behind a Qt window
that is never shown, and maps environment points to the canvas with napari's
own vispy camera, so these tests need no OpenGL context. The capture tests read
rendered pixels.
"""

from __future__ import annotations

from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
import shapely.affinity
from matplotlib.colors import to_rgba
from scipy.spatial.distance import cdist

from neurospatial import Environment, Regions
from neurospatial.animation import (
    Animation,
    AnimationField,
    BodypartOverlay,
    HeadDirectionOverlay,
    ObjectVectorOverlay,
    PositionOverlay,
    Skeleton,
    VideoOverlay,
)
from neurospatial.animation.backends._napari_compat import scene_camera
from neurospatial.animation.backends._napari_scene import NapariScene
from neurospatial.ops import VideoCalibration, calibrate_from_scale_bar

pytestmark = [pytest.mark.napari, pytest.mark.xdist_group(name="napari_gui")]

TIMES = np.array([0.0, 0.1, 0.2])


def box_environment(sizes, *, units="cm"):
    """A box of 10-unit bins from 0 to each of ``sizes``."""
    edges = tuple(np.arange(0.0, size + 1, 10.0) for size in sizes)
    shape = tuple(len(edge) - 1 for edge in edges)
    return Environment.from_grid_mask(np.ones(shape, dtype=bool), edges, units=units)


@pytest.fixture
def canvas_viewer():
    pytest.importorskip("napari")
    from napari._vispy.camera import VispyCamera
    from napari.components import ViewerModel
    from qtpy.QtWidgets import QApplication, QWidget
    from vispy.scene import Node, ViewBox

    app = QApplication.instance() or QApplication([])

    class CanvasViewer(ViewerModel):
        @property
        def window(self):
            return window

        def canvas_points(self, points):
            """Environment points as (right, up) canvas positions, in pixels."""
            box = ViewBox(size=(400, 600))
            node = Node(parent=box.scene)
            camera = VispyCamera(box, scene_camera(self), self.dims)
            camera._on_ndisplay_change()
            points = np.atleast_2d(np.asarray(points, dtype=float))
            xyz = np.zeros((len(points), 3))
            xyz[:, : points.shape[1]] = points
            mapped = node.node_transform(box).map(xyz)
            # Canvas rows run down.
            return mapped[:, :2] / mapped[:, 3:] * [1, -1]

    native = QWidget()
    window = SimpleNamespace(
        _qt_window=native,
        add_dock_widget=lambda widget, **_: widget,
        remove_dock_widget=lambda _: None,
    )
    yield CanvasViewer
    native.deleteLater()
    app.processEvents()


@pytest.mark.parametrize("sizes", [(40.0, 60.0), (40.0, 60.0, 30.0)])
def test_canvas_draws_x_to_the_right_and_y_up(canvas_viewer, sizes):
    env = box_environment(sizes)
    viewer = canvas_viewer(ndisplay=len(sizes))
    with Animation(env, np.ones((3, env.n_bins)), frame_times=TIMES) as scene:
        handle = NapariScene(scene, viewer=viewer)
        origin = np.full(len(sizes), 5.0)
        east, north = np.eye(len(sizes))[:2] * 20.0
        start, right, up = viewer.canvas_points([origin, origin + east, origin + north])
        assert (right - start)[0] > 0
        assert (right - start)[1] == pytest.approx(0, abs=1e-6)
        assert (up - start)[1] > 0
        assert (up - start)[0] == pytest.approx(0, abs=1e-6)
        handle.close()


def test_three_dimensional_view_is_not_a_mirror_image(canvas_viewer):
    """Seen from above with z up, y lies counterclockwise from x."""
    env = box_environment((40.0, 40.0, 40.0))
    viewer = canvas_viewer(ndisplay=3)
    with Animation(env, np.ones((3, env.n_bins)), frame_times=TIMES) as scene:
        handle = NapariScene(scene, viewer=viewer)
        # napari names directions in (z, y, x) order.
        scene_camera(viewer).set_view_direction(
            view_direction=(-1, 1, -1), up_direction=(1, 0, 0)
        )
        origin = np.full(3, 20.0)
        start, *axes = viewer.canvas_points([origin, *(origin + 10 * np.eye(3))])
        x, y, z = np.array(axes) - start
        assert z[0] == pytest.approx(0, abs=1e-6)
        assert z[1] > 0
        assert x[0] * y[1] - x[1] * y[0] > 0
        handle.close()


def test_closing_restores_the_orientation_of_a_supplied_viewer(canvas_viewer):
    env = box_environment((40.0, 60.0))
    viewer = canvas_viewer()
    viewer.add_image(np.zeros((60, 40)), name="Histology")
    before = scene_camera(viewer).orientation
    with Animation(env, np.ones((3, env.n_bins)), frame_times=TIMES) as scene:
        handle = NapariScene(scene, viewer=viewer)
        assert scene_camera(viewer).orientation != before
        handle.close()
    assert scene_camera(viewer).orientation == before
    assert [layer.name for layer in viewer.layers] == ["Histology"]


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_two_scenes_share_a_viewer_until_the_last_one_closes(canvas_viewer, order):
    env = box_environment((40.0, 60.0))
    viewer = canvas_viewer()
    before = scene_camera(viewer).orientation
    with (
        Animation(env, np.ones((3, env.n_bins)), frame_times=TIMES) as first,
        Animation(env, np.zeros((3, env.n_bins)), frame_times=TIMES) as second,
    ):
        handles = [NapariScene(scene, viewer=viewer) for scene in (first, second)]
        upward = scene_camera(viewer).orientation
        assert upward != before
        handles[order[0]].close()
        assert scene_camera(viewer).orientation == upward
        handles[order[1]].close()
        assert scene_camera(viewer).orientation == before
        # A later scene starts over.
        handle = NapariScene(first, viewer=viewer)
        assert scene_camera(viewer).orientation == upward
        handle.close()
        assert scene_camera(viewer).orientation == before


@pytest.mark.parametrize("sizes", [(40.0, 60.0), (40.0, 60.0, 30.0)])
def test_captured_frame_shows_a_high_y_position_near_its_top(sizes):
    env = box_environment(sizes)

    def marker(x, y, color):
        point = np.array([x, y, 15.0][: len(sizes)])
        return PositionOverlay(np.tile(point, (3, 1)), TIMES, color=color, size=20)

    scene = Animation(
        env,
        np.zeros((3, env.n_bins)),
        frame_times=TIMES,
        overlays=[
            marker(5, 55, "red"),
            marker(35, 55, "lime"),
            marker(5, 5, "blue"),
        ],
    )
    handle = NapariScene(scene, show=True)
    try:
        for layer in handle.field_layers.values():
            layer.visible = False
        handle.viewer.reset_view()
        frame = handle.capture_frame(0.1).astype(int)
    finally:
        handle.close()
        scene.close()

    def center(channel):
        others = np.delete(frame, channel, axis=-1).max(axis=-1)
        rows, columns = np.nonzero((frame[..., channel] > 150) & (others < 90))
        assert len(rows)
        return rows.mean(), columns.mean()

    (red_row, red_column), (green_row, green_column), (blue_row, blue_column) = map(
        center, range(3)
    )
    assert red_row < blue_row - 50
    assert red_row == pytest.approx(green_row, abs=2)
    assert red_column < green_column - 50
    assert red_column == pytest.approx(blue_column, abs=2)


def line_scene(units, scale):
    """The same 40 x 60 cm arena and overlays in ``units``."""
    ring = shapely.Polygon(
        [(5, 5), (35, 5), (35, 25), (5, 25)],
        holes=[[(10, 10), (30, 10), (30, 20), (10, 20)]],
    )
    regions = Regions()
    regions.add("box", polygon=shapely.box(*np.array([5, 30, 15, 50]) * scale))
    regions.add(
        "ring", polygon=shapely.affinity.scale(ring, scale, scale, origin=(0, 0))
    )
    env = Environment.from_grid_mask(
        np.ones((4, 6), dtype=bool),
        (np.linspace(0, 40, 5) * scale, np.linspace(0, 60, 7) * scale),
        units=units,
    ).with_regions(regions)
    track = np.array([[10.0, 20.0], [15.0, 25.0], [20.0, 35.0]]) * scale
    return Animation(
        env,
        np.zeros((3, env.n_bins)),
        frame_times=TIMES,
        overlays=[
            PositionOverlay(track, TIMES, trail_length=3),
            BodypartOverlay(
                {"nose": track, "tail": track - 5 * scale},
                TIMES,
                skeleton=Skeleton(
                    name="mouse",
                    nodes=("nose", "tail"),
                    edges=(("nose", "tail"),),
                    edge_width=4,
                ),
            ),
            HeadDirectionOverlay(np.zeros(3), TIMES, length=10 * scale, width=5),
            ObjectVectorOverlay(track[:1], track + 5 * scale, TIMES, linewidth=6),
        ],
        show_regions=True,
    )


#: Requested widths in screen pixels; a holed region's fill has no edges.
LINE_WIDTHS = {
    "Position trail 1": {2},
    "Skeleton 1": {4},
    "Head direction 1": {5},
    "Object vectors 1": {6},
    "Region: box": {1},
    "Region: ring": {0, 1},
}


@pytest.mark.parametrize(("units", "scale"), [("cm", 1.0), ("m", 0.01)])
def test_lines_keep_their_width_in_pixels_in_every_unit_and_zoom(
    canvas_viewer, units, scale
):
    viewer = canvas_viewer()

    def canvas_widths():
        camera = scene_camera(viewer)
        return {
            name: set(
                np.round(np.unique(viewer.layers[name].edge_width) * camera.zoom, 6)
            )
            for name in LINE_WIDTHS
        }

    with line_scene(units, scale) as scene:
        handle = NapariScene(scene, viewer=viewer)
        handle.seek(0.1)
        assert canvas_widths() == LINE_WIDTHS
        # Marker sizes in pixels must not widen the view fitted to the layers.
        low, high = viewer.layers.extent.world
        assert np.all(high - low < np.array([80, 60]) * scale)
        # New shapes at a later time, then a closer view of the same shapes.
        handle.seek(0.2)
        assert canvas_widths() == LINE_WIDTHS
        scene_camera(viewer).zoom *= 3
        assert canvas_widths() == LINE_WIDTHS
        handle.close()


class DrawnMesh:
    """The mesh of a shapes layer as napari last sent it to the canvas."""

    def __init__(self, layer):
        self.layer = layer
        layer.events.set_data.connect(self.record)
        self.record()

    def record(self, _event=None):
        mesh = self.layer._data_view._mesh
        self.vertices = mesh.vertices[np.unique(mesh.displayed_triangles)].copy()

    def extent(self, direction):
        """Extent of the drawn shapes along ``direction``, in napari's (y, x)."""
        return np.ptp(self.vertices @ np.asarray(direction))


@pytest.mark.parametrize(("units", "scale"), [("cm", 1.0), ("m", 0.01)])
def test_drawn_lines_keep_their_width_when_the_camera_zooms(
    canvas_viewer, units, scale
):
    viewer = canvas_viewer()
    with line_scene(units, scale) as scene:
        handle = NapariScene(scene, viewer=viewer)
        handle.seek(0.1)
        skeleton, box = (
            DrawnMesh(viewer.layers[name]) for name in ("Skeleton 1", "Region: box")
        )

        def canvas_widths():
            zoom = scene_camera(viewer).zoom
            # The skeleton runs along (1, 1); the box is 10 cm wide in x.
            across = skeleton.extent([np.sqrt(0.5), -np.sqrt(0.5)])
            return [across * zoom, (box.extent([0, 1]) - 10 * scale) * zoom]

        np.testing.assert_allclose(canvas_widths(), [4, 1], atol=0.01)
        for factor in (4.0, 0.1):
            scene_camera(viewer).zoom *= factor
            np.testing.assert_allclose(canvas_widths(), [4, 1], atol=0.01)
        handle.seek(0.2)
        np.testing.assert_allclose(canvas_widths(), [4, 1], atol=0.01)
        handle.close()


def test_region_outline_follows_the_zoom_after_shapes_are_added_or_deleted(
    canvas_viewer,
):
    viewer = canvas_viewer()
    camera = scene_camera(viewer)
    with line_scene("cm", 1.0) as scene:
        handle = NapariScene(scene, viewer=viewer)
        layer = viewer.layers["Region: ring"]
        paths = np.array(layer.shape_type) == "path"
        layer.add_paths(
            [np.array([[0.0, 0.0], [9.0, 9.0]])], edge_width=7 / camera.zoom
        )
        camera.zoom *= 3
        widths = np.array(layer.edge_width) * camera.zoom
        np.testing.assert_allclose(widths, [*paths.astype(float), 7])
        layer.selected_data = {0}
        layer.remove_selected()
        camera.zoom *= 2
        widths = np.array(layer.edge_width) * camera.zoom
        np.testing.assert_allclose(widths, [*paths[1:].astype(float), 7])
        handle.close()


@pytest.mark.parametrize("added", ["before", "after"])
def test_lines_keep_their_width_beside_a_layer_in_other_units(canvas_viewer, added):
    """An image in micrometers makes napari's world, and its zoom, micrometers."""
    viewer = canvas_viewer()
    if not hasattr(viewer.layers.extent, "units"):
        pytest.skip("this napari draws every layer in its own units")

    def add_histology():
        viewer.add_image(np.zeros((60, 40)), name="Histology", units="um")

    if added == "before":
        add_histology()
    with line_scene("cm", 1.0) as scene:
        handle = NapariScene(scene, viewer=viewer)
        if added == "after":
            add_histology()
        assert str(viewer.layers.extent.units[-1]) == "micrometer"

        def assert_widths(world_units_per_cm):
            pixels_per_cm = scene_camera(viewer).zoom * world_units_per_cm
            for name, widths in LINE_WIDTHS.items():
                drawn = np.unique(viewer.layers[name].edge_width) * pixels_per_cm
                np.testing.assert_allclose(drawn, sorted(widths), atol=1e-9)

        handle.seek(0.1)
        assert_widths(1e4)
        scene_camera(viewer).zoom *= 3
        assert_widths(1e4)
        viewer.layers.remove("Histology")
        assert_widths(1)
        handle.close()


@pytest.mark.parametrize("bin_size", [2.0, 10.0, 0.02])
def test_bin_center_markers_nearly_fill_their_bins(canvas_viewer, bin_size):
    """A field without grid cells is drawn as one marker per bin."""
    positions = np.random.default_rng(0).uniform(0, 12 * bin_size, (4000, 2))
    env = Environment.from_samples(positions, bin_size=bin_size, layout="hexagonal")
    viewer = canvas_viewer()
    with Animation(env, np.ones((3, env.n_bins)), frame_times=TIMES) as scene:
        handle = NapariScene(scene, viewer=viewer)
        (layer,) = handle.field_layers.values()
        distances = cdist(env.bin_centers, env.bin_centers)
        nearest = distances[distances > 0].min()
        assert np.all(layer.size > 0.8 * nearest)
        assert np.all(layer.size <= nearest)
        handle.close()


def test_one_bin_environment_is_drawn_with_a_finite_marker(canvas_viewer):
    """A single bin has no neighbor, so its spacing is infinite."""
    positions = np.random.default_rng(0).uniform(-0.5, 0.5, (100, 2))
    with pytest.warns(UserWarning, match="very few bins"):
        env = Environment.from_samples(positions, bin_size=10.0, layout="Hexagonal")
    assert env.n_bins == 1
    assert np.isinf(env.bin_spacing)
    viewer = canvas_viewer()
    overlay = PositionOverlay(np.tile(env.bin_centers, (3, 1)), TIMES)
    field = AnimationField(np.ones((3, 1)), TIMES, vmin=0, vmax=1)
    with Animation(env, field, overlays=[overlay]) as scene:
        handle = NapariScene(scene, viewer=viewer)
        for layer in (*handle.field_layers.values(), viewer.layers["Position 1"]):
            np.testing.assert_allclose(layer.size, 0.9)
        assert np.isfinite(scene_camera(viewer).zoom)
        handle.close()


GRAY, CLEAR = to_rgba("lightgray"), (0, 0, 0, 0)


def missing_bin_scene(*, z_order="above"):
    """Bins at 1, 0 and NaN and one inactive cell, along x.

    A black video covers the first two of the three rows.
    """
    env = Environment.from_grid_mask(
        np.array([[True], [True], [True], [False]]),
        (np.arange(5.0) * 10, np.array([0.0, 10.0])),
        units="cm",
    )
    video = VideoOverlay(
        np.zeros((2, 4, 8, 3), dtype=np.uint8),
        times=TIMES[:2],
        z_order=z_order,
        calibration=VideoCalibration(
            calibrate_from_scale_bar((0, 0), (8, 0), 40.0, (8, 4)), frame_size_px=(8, 4)
        ),
    )
    field = AnimationField(
        np.tile([1.0, 0.0, np.nan], (3, 1)), TIMES, vmin=0, vmax=1, cmap="magma"
    )
    return Animation(env, field, overlays=[video])


def field_colors(viewer):
    """RGBA of the field's cells along x, over the layers below it."""
    colors = np.zeros((4, 4))
    for layer in viewer.layers:
        if layer.name.startswith("field") and layer.visible:
            top = layer.colormap.map(layer.data[0])
            alpha = top[:, 3:] * layer.opacity
            colors = np.concatenate(
                [
                    top[:, :3] * alpha + colors[:, :3] * (1 - alpha),
                    alpha + colors[:, 3:] * (1 - alpha),
                ],
                axis=1,
            )
    return colors


def test_missing_bin_differs_from_zero_and_from_an_inactive_cell(canvas_viewer):
    viewer = canvas_viewer()
    with missing_bin_scene() as scene:
        handle = NapariScene(scene, viewer=viewer)
        _, zero, missing, inactive = field_colors(viewer)
        np.testing.assert_allclose(missing, GRAY, atol=1e-6)
        np.testing.assert_allclose(inactive, CLEAR, atol=1e-6)
        # magma's lowest color is nearly the canvas's black.
        np.testing.assert_allclose(zero, [0, 0, 0, 1], atol=0.02)
        # Hiding the field hides its missing bins with it.
        handle.field_layers["field"].visible = False
        np.testing.assert_allclose(field_colors(viewer), 0)
        handle.close()


def test_missing_bin_is_clear_only_while_a_video_is_below_it(canvas_viewer):
    viewer = canvas_viewer()
    with missing_bin_scene(z_order="below") as scene:
        handle = NapariScene(scene, viewer=viewer)
        assert viewer.layers[0].name == "Video 1"
        np.testing.assert_allclose(field_colors(viewer)[2], CLEAR, atol=1e-6)
        handle.seek(0.2)  # after the video's last frame
        np.testing.assert_allclose(field_colors(viewer)[2], GRAY, atol=1e-6)
        handle.seek(0.1)
        np.testing.assert_allclose(field_colors(viewer)[2], CLEAR, atol=1e-6)
        handle.close()


def marker_colors(layer):
    """RGBA napari draws for each bin's marker; clear for one it leaves out."""
    # Renamed in napari 0.7 or later.
    drawn = getattr(layer, "_view_indices", None)
    if drawn is None:
        drawn = layer._indices_view
    colors = np.zeros((len(layer.data), 4))
    colors[drawn] = layer._view_face_color
    return colors


def test_missing_marker_is_clear_only_while_a_video_is_below_it(canvas_viewer):
    positions = np.random.default_rng(0).uniform(0, 40, (4000, 2))
    env = Environment.from_samples(positions, bin_size=10.0, layout="Hexagonal")
    missing = env.bin_centers[:, 0] < 20
    values = np.tile(np.where(missing, np.nan, 1.0), (3, 1))
    video = VideoOverlay(
        np.zeros((2, 4, 4, 3), dtype=np.uint8),
        times=TIMES[:2],
        z_order="below",
        calibration=VideoCalibration(
            calibrate_from_scale_bar((0, 0), (4, 0), 40.0, (4, 4)), frame_size_px=(4, 4)
        ),
    )
    viewer = canvas_viewer()
    field = AnimationField(values, TIMES, vmin=0, vmax=1, cmap="magma")
    with Animation(env, field, overlays=[video]) as scene:
        handle = NapariScene(scene, viewer=viewer)
        (layer,) = handle.field_layers.values()
        for time, color in ((0.0, CLEAR), (0.2, GRAY), (0.1, CLEAR)):
            handle.seek(time)
            colors = marker_colors(layer)
            np.testing.assert_allclose(colors[missing], [color] * missing.sum())
            assert np.all(colors[~missing, 3] == 1)
        handle.close()


def test_missing_marker_of_a_3d_field_is_clear(canvas_viewer):
    # A track that climbs from (10, 0, 0): its bins are not cells of a 3-D grid.
    graph = nx.Graph()
    for node, position in enumerate([(0, 0, 0), (10, 0, 0), (10, 10, 5)]):
        graph.add_node(node, pos=position)
    graph.add_edge(0, 1, distance=10.0, edge_id=0)
    graph.add_edge(1, 2, distance=np.sqrt(125.0), edge_id=1)
    env = Environment.from_graph(
        graph, edge_order=[(0, 1), (1, 2)], edge_spacing=0, bin_size=2.0
    )
    values = np.ones((3, env.n_bins))
    values[:, :3] = np.nan
    viewer = canvas_viewer(ndisplay=3)
    with Animation(env, AnimationField(values, TIMES, vmin=0, vmax=1)) as scene:
        handle = NapariScene(scene, viewer=viewer)
        (layer,) = handle.field_layers.values()
        np.testing.assert_allclose(
            marker_colors(layer)[:, 3], np.isfinite(values[0]).astype(float)
        )
        handle.close()


@pytest.mark.parametrize("side", [0, 180])
def test_captured_3d_field_shows_a_bin_behind_a_missing_one(side):
    """Seen along a vertical track, one of its two bins is behind the other."""
    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0, 0.0))
    graph.add_node(1, pos=(0.0, 0.0, 10.0))
    graph.add_edge(0, 1, distance=10.0, edge_id=0)
    env = Environment.from_graph(
        graph, edge_order=[(0, 1)], edge_spacing=0, bin_size=5.0
    )
    values = np.array([[1, 1], [np.nan, 1], [1, np.nan]])
    field = AnimationField(values, TIMES, vmin=0, vmax=1, cmap="viridis")
    with Animation(env, field) as scene:
        handle = NapariScene(scene, show=True)
        try:
            handle.viewer.dims.ndisplay = 3
            scene_camera(handle.viewer).angles = (0, side, 0)
            yellow = [
                np.count_nonzero(np.all(frame[..., :2] > 200, axis=-1))
                for frame in map(handle.capture_frame, TIMES)
            ]
        finally:
            handle.close()
    assert yellow[0] > 1000
    np.testing.assert_allclose(yellow[1:], yellow[0], rtol=0.5)


@pytest.mark.parametrize("layout", ["RegularGrid", "Hexagonal"])
def test_captured_frame_shows_a_recording_gap_in_gray(layout):
    """All bins are missing in the gap and zero, nearly black, before it."""
    positions = np.random.default_rng(0).uniform(0, 40, (4000, 2))
    env = Environment.from_samples(positions, bin_size=10.0, layout=layout)
    values = np.zeros((3, env.n_bins))
    values[2] = np.nan
    scene = Animation(env, AnimationField(values, TIMES, vmin=0, vmax=1, cmap="magma"))
    handle = NapariScene(scene, show=True)
    try:
        observed, gap = handle.capture_frame(0.1), handle.capture_frame(0.2)
    finally:
        handle.close()
        scene.close()

    def gray_share(frame):
        gray = np.round(255 * np.array(GRAY[:3]))
        return np.mean(np.abs(frame - gray).max(axis=-1) < 3)

    assert gray_share(observed) < 0.01
    assert gray_share(gap) > 0.2
