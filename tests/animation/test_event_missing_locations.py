"""Events survive missing tracking while every renderer hides unknown locations.

Scene frames are checked in test_scene_frame_pixels.py.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neurospatial import Environment
from neurospatial.animation.overlays import EventOverlay


@pytest.fixture
def located_events():
    env = Environment.from_grid_mask(
        np.ones((2, 2), dtype=bool),
        (np.array([0.0, 5.0, 10.0]), np.array([0.0, 5.0, 10.0])),
    )
    times = np.array([0.0, 0.2, 0.6, 1.0])
    positions = np.array([[1.0, 2.0], [2.0, 3.0], [4.0, 5.0]])
    overlay = EventOverlay.from_trajectory(
        times,
        positions,
        np.array([0.0, 0.2, 1.0]),
        max_gap=0.5,  # shorter than the 0.8 s tracking gap
    )
    data = overlay.convert_to_data(times, len(times), env)
    assert np.isnan(data.event_positions["event"][2]).all()
    return env, times, data


@pytest.mark.parametrize("decay", [None, 0, 2])
@pytest.mark.parametrize("all_missing", [False, True])
def test_native_events_submit_only_located_points(located_events, decay, all_missing):
    from neurospatial.animation import Animation
    from neurospatial.animation._prepared import PreparedScene
    from neurospatial.animation.backends.fastplotlib_backend import _Events

    env, times, _ = located_events
    positions = np.array([[1.0, 2.0], [2.0, 3.0], [4.0, 5.0]])
    if all_missing:
        positions[:] = np.nan
    overlay = EventOverlay.from_trajectory(
        times, positions, np.array([0.0, 0.2, 1.0]), decay_frames=decay, max_gap=0.5
    )
    graphics = []

    class Plot:
        def add_scatter(self, positions, **kwargs):
            assert np.isfinite(positions).all()
            graphic = SimpleNamespace(data=positions, **kwargs)
            graphics.append(graphic)
            return graphic

    # With every location missing there is no interval to interpolate across.
    expected = (
        pytest.warns(UserWarning, match="Interval filtering excluded ALL")
        if all_missing
        else nullcontext()
    )
    with expected:
        scene = Animation(
            env,
            np.ones((len(times), env.n_bins)),
            frame_times=times,
            overlays=[overlay],
        )
    with scene:
        data = scene._overlay_data.events[0]
        source_positions = data.event_positions["event"].copy()
        drawn = _Events([Plot()], PreparedScene(scene), data)
        for time in times:
            drawn.apply(time, drawn.prepare(time))
        if all_missing:
            assert graphics == []
        else:
            assert len(graphics) == 1
            assert_array_equal(graphics[0].data[:, :2], source_positions[[0, 1, 3]])
            (fill, _, _) = drawn.kinds["event"]
            assert len(fill) == 3
        assert_array_equal(data.event_positions["event"], source_positions)
        assert_array_equal(data.event_times["event"], times)


@pytest.mark.parametrize("decay", [None, 0, 2])
def test_napari_scene_events_show_only_located_points(located_events, decay):
    pytest.importorskip("napari")
    from neurospatial.animation import Animation
    from neurospatial.animation._prepared import PreparedScene
    from neurospatial.animation.backends._napari_scene import NapariScene

    env, times, _ = located_events
    overlay = EventOverlay.from_trajectory(
        times,
        np.array([[1.0, 2.0], [2.0, 3.0], [4.0, 5.0]]),
        np.array([0.0, 0.2, 1.0]),
        decay_frames=decay,
        max_gap=0.5,  # shorter than the 0.8 s tracking gap
    )
    with Animation(
        env, np.zeros((len(times), env.n_bins)), frame_times=times, overlays=[overlay]
    ) as scene:
        # The native layer model, without a Qt viewer.
        handle = NapariScene.__new__(NapariScene)
        handle.scene, handle._helper, handle._updates = scene, PreparedScene(scene), []
        handle._panel_stacks = {None: []}
        handle._bin_size = 1.0
        layers = []

        def add(kind, values, **options):
            layers.append(SimpleNamespace(data=values, **options))
            return layers[-1]

        handle._add = add
        handle._build_overlays()
        (layer,) = layers
        for update in handle._updates:
            update.apply(update.prepare(times[-1]))
        # Napari draws (y, x); the event at 0.6 s has no tracked location.
        shown = layer.data[:, ::-1]
        assert np.isfinite(shown).all()
        expected = {None: [[1.0, 2.0], [2.0, 3.0], [4.0, 5.0]], 0: [[4.0, 5.0]]}
        assert_array_equal(shown, expected.get(decay, [[2.0, 3.0], [4.0, 5.0]]))
