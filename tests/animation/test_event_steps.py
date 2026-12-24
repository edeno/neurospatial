"""Every event appears in some frame, however the frames are spaced.

A spike falls between two frames almost always, and an exported file or a
playing view often steps over many scene frames at once. Each located event
must still be drawn at least once.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from neurospatial import Environment
from neurospatial.animation import Animation, EventOverlay
from neurospatial.animation._export import prepare_export
from neurospatial.animation._prepared import PreparedScene
from neurospatial.animation._scene_rendering import SceneRenderer

SECONDS = 4.0


@pytest.fixture(scope="module")
def env() -> Environment:
    return Environment.from_grid_mask(
        np.ones((2, 2), dtype=bool), (np.arange(3.0), np.arange(3.0))
    )


def spikes(frame_times: np.ndarray) -> np.ndarray:
    """Random times, some exactly on a frame, up to both ends of the clock."""
    drawn = np.random.default_rng(0).uniform(frame_times[0], frame_times[-1], 200)
    return np.r_[drawn, frame_times[[0, 1, len(frame_times) // 2, -1]]]


def scene_with_spikes(env, frame_times, decay_frames, **options) -> Animation:
    times = spikes(frame_times)
    # The x coordinate numbers each event, so a view can name what it drew.
    numbers = np.arange(len(times)) / len(times) * 2
    overlay = EventOverlay.from_fixed_positions(
        times,
        np.column_stack([numbers, np.ones(len(times))]),
        decay_frames=decay_frames,
        **options,
    )
    return Animation(
        env,
        np.ones((len(frame_times), env.n_bins)),
        frame_times=frame_times,
        overlays=[overlay],
    )


def numbers(positions, n_events) -> set[int]:
    return set(np.rint(np.asarray(positions)[:, 0] * n_events / 2).astype(int))


def clock(rate: float, *, start: float = 100.0) -> np.ndarray:
    return start + np.arange(round(SECONDS * rate) + 1) / rate


CLOCKS = {
    "10 Hz": clock(10),
    "25 Hz": clock(25),
    "30 Hz": clock(30),
    "500 Hz": clock(500),
    "irregular": 100
    + np.cumsum(0.002 + np.random.default_rng(1).exponential(0.05, 80)),
}


@pytest.mark.parametrize("decay", [0, 1, 3])
@pytest.mark.parametrize("name", CLOCKS)
@pytest.mark.parametrize(
    ("fps", "speed"), [(30, 1), (10, 1), (24, 0.3), (30, 5), (25, 20)]
)
def test_every_event_is_in_an_exported_frame(env, tmp_path, name, fps, speed, decay):
    with scene_with_spikes(env, CLOCKS[name], decay) as scene:
        prepared = PreparedScene(scene)
        (overlay,) = scene._overlay_data.events
        plan = prepare_export(
            tmp_path / "a.gif", scene.frame_times, fps=fps, speed=speed
        )
        n_events, seen = len(spikes(CLOCKS[name])), set()
        for time, prepared.event_window in plan.steps():
            (shown,) = prepared.events(overlay, time).values()
            seen |= numbers(shown.positions, n_events)
            assert (shown.opacity > 0).all()
            assert (shown.opacity <= overlay.opacity).all()
    assert seen == set(range(n_events))


@pytest.mark.parametrize("name", CLOCKS)
def test_every_event_is_shown_stepping_through_the_scene_frames(env, name):
    """No step length is needed there: each event belongs to one frame."""
    times = CLOCKS[name]
    with scene_with_spikes(env, times, 0) as scene:
        prepared = PreparedScene(scene)
        (overlay,) = scene._overlay_data.events
        shown = [
            numbers(events.positions, len(spikes(times)))
            for time in times
            for events in prepared.events(overlay, time).values()
        ]
    assert sum(map(len, shown)) == len(spikes(times))  # each on one frame only
    assert set.union(*shown) == set(range(len(spikes(times))))


def test_a_seek_shows_the_same_events_whatever_was_shown_before(env):
    with scene_with_spikes(env, CLOCKS["500 Hz"], 2) as scene:
        prepared = PreparedScene(scene)
        (overlay,) = scene._overlay_data.events
        first = [prepared.events(overlay, t)["event"].key for t in (101.0, 103.3)]
        again = [prepared.events(overlay, t)["event"].key for t in (103.3, 101.0)]
    assert first == again[::-1]


@pytest.mark.parametrize("start", [0.3, 100.1, 1.7e9])
def test_a_time_that_roundoff_puts_before_a_frame_shows_its_events(env, start):
    """Adding steps up can land a little before the frame it steps to."""
    frame_times = start + np.arange(5) * 0.1
    overlay = EventOverlay.from_fixed_positions(
        frame_times[2:3], np.ones((1, 2)), decay_frames=0
    )
    with Animation(
        env, np.ones((5, env.n_bins)), frame_times=frame_times, overlays=[overlay]
    ) as scene:
        prepared = PreparedScene(scene)
        (events,) = scene._overlay_data.events

        def count(time):
            return len(prepared.events(events, time)["event"].positions)

        before = np.nextafter(np.nextafter(frame_times[2], 0), 0)
        assert before < frame_times[2]
        assert count(before) == count(frame_times[2]) == 1
        assert count(frame_times[2] - 0.001) == 0


def test_a_clip_shows_the_events_up_to_its_end_and_no_later(env, tmp_path):
    """The last frame stands for the rest of ``[start, stop)``."""
    times = CLOCKS["500 Hz"]
    events = spikes(times)
    with scene_with_spikes(env, times, 0) as scene:
        prepared = PreparedScene(scene)
        (overlay,) = scene._overlay_data.events
        plan = prepare_export(
            tmp_path / "a.gif", times, time_range=(101.0, 101.1), fps=30
        )
        seen = set()
        for time, prepared.event_window in plan.steps():
            seen |= numbers(prepared.events(overlay, time)["event"].positions, 204)
    inside = np.flatnonzero((events > 101.0) & (events < 101.1))
    assert set(inside) <= seen
    assert events[list(seen)].max() < 101.1


@pytest.mark.parametrize("n_workers", [1, 2])
def test_an_exported_file_draws_every_event(env, tmp_path, monkeypatch, n_workers):
    """End to end at 5x speed: each spike changes the pixels of some frame."""
    imageio = pytest.importorskip("imageio.v2")
    times = clock(50)
    events = np.array([100.21, 101.3337, 102.02, 103.999])
    x = np.array([0.25, 0.75, 1.25, 1.75])
    overlay = EventOverlay.from_fixed_positions(
        events,
        np.column_stack([x, np.ones(4)]),
        decay_frames=0,
        size=12,
        colors="red",
        opacity=1.0,
    )
    with Animation(
        env, np.zeros((len(times), 4)), frame_times=times, overlays=[overlay]
    ) as scene:
        path = scene.export(
            tmp_path / "spikes.gif", fps=10, speed=5, dpi=40, n_workers=n_workers
        )
    frames = np.stack(imageio.mimread(path))[..., :3].astype(int)
    red = (frames[..., 0] > 200) & (frames[..., 1] < 80) & (frames[..., 2] < 80)
    # Steps of 0.5 s: the spikes fall in the frames at 100.5, 101.5, 102.5
    # and, for the last one, at 104.
    assert np.flatnonzero(red.any(axis=(1, 2))).tolist() == [1, 3, 5, 8]
    columns = [np.flatnonzero(red[k].any(axis=0)).mean() for k in (1, 3, 5, 8)]
    np.testing.assert_allclose(np.diff(columns), np.diff(columns).mean(), atol=1.0)


def test_the_notebook_player_shows_every_event(env, monkeypatch):
    pytest.importorskip("ipywidgets")
    drawn = []
    render = SceneRenderer.render

    def record(renderer, time, event_window=None):
        renderer.prepared.event_window = event_window
        (overlay,) = renderer.scene._overlay_data.events
        drawn.append(renderer.prepared.events(overlay, time)["event"].positions)
        return np.zeros((2, 2, 3), dtype=np.uint8)

    monkeypatch.setattr(SceneRenderer, "render", record)
    times = CLOCKS["500 Hz"]
    with (
        scene_with_spikes(env, times, 0) as scene,
        scene.show(max_playback_fps=30) as view,
    ):
        play, slider = view.native.children[1].children
        for tick in range(play.max + 1):
            play.value = tick
        assert view.time == times[-1]
        seen = set.union(*(numbers(shown, 204) for shown in drawn))
        # A seek by hand starts anew: it holds one frame's events only.
        slider.value = 101.0
        slider.value = 103.0
    assert seen == set(range(204))
    assert len(drawn[-1]) < 5
    assert render is not record


def test_napari_playback_shows_the_events_since_the_frame_on_screen(env, monkeypatch):
    """Its frames follow the wall clock, so their spacing is not known ahead."""
    pytest.importorskip("napari")
    from concurrent.futures import Future

    from .test_napari_scene import model_handle

    class Immediate:
        """An executor whose jobs are done when they are submitted."""

        def submit(self, job, *args):
            future = Future()
            future.set_result(job(*args))
            return future

    times = CLOCKS["500 Hz"]
    with scene_with_spikes(env, times, 0) as scene:
        handle = model_handle(scene)
        handle._inflight, handle._capturing = None, False
        handle._executor = Immediate()
        ready = []
        handle._bridge = SimpleNamespace(ready=SimpleNamespace(emit=ready.append))
        handle.timer = SimpleNamespace(isActive=lambda: True)
        layer = handle._layers[-1]

        def show(time, *, playback):
            handle._request_seek(time, playback=playback)
            while ready:
                handle._prepared_ready(ready.pop(0))
            assert handle.time == time
            return numbers(layer.data[np.asarray(layer.shown)][:, ::-1], 204)

        handle.seek(times[0])
        seen = numbers(layer.data[np.asarray(layer.shown)][:, ::-1], 204)
        # Uneven frames, as a busy event loop gives them.
        steps = np.random.default_rng(2).uniform(0.02, 0.4, 40).cumsum() + times[0]
        for time in [*steps[steps < times[-1]], times[-1]]:
            seen |= show(time, playback=True)
        # Scrubbing across the recording does not flash the events between.
        show(101.0, playback=False)
        assert len(show(103.0, playback=False)) < 5
    assert seen == set(range(204))
