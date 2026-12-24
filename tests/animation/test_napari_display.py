"""What the napari view puts on its canvas: directions, line widths, missing bins.

``CanvasViewer`` holds real napari layers and a real camera behind a Qt window
that is never shown, and maps environment points to the canvas with napari's
own vispy camera, so these tests need no OpenGL context. The capture tests read
rendered pixels.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from neurospatial import Environment
from neurospatial.animation import Animation, PositionOverlay
from neurospatial.animation.backends._napari_compat import scene_camera
from neurospatial.animation.backends._napari_scene import NapariScene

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
