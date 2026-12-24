"""Exported animations composite a calibrated video on the recording clock."""

from __future__ import annotations

import base64
import io
import json
import re
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

from neurospatial import Environment
from neurospatial.animation import Animation
from neurospatial.animation._prepared import PreparedScene
from neurospatial.animation._scene_rendering import SceneRenderer
from neurospatial.animation.overlays import VideoOverlay

from ._video_helpers import read_video

if TYPE_CHECKING:
    from neurospatial.ops.transforms import VideoCalibration

N_ROWS = 10
FRAME_TIMES = np.arange(N_ROWS) / 10


@pytest.fixture
def video_test_env() -> Environment:
    """A 16 x 16 cm environment matching the 16 x 16 pixel test video."""
    edges = np.linspace(0.0, 16.0, 5)
    return Environment.from_grid_mask(np.ones((4, 4), dtype=bool), (edges, edges))


def _embedded(path: Path) -> list[np.ndarray]:
    text = path.read_text(encoding="utf-8")
    frames = json.loads(re.search(r"const frames = (\[.*?\]);", text).group(1))
    return [
        np.asarray(Image.open(io.BytesIO(base64.b64decode(item))), dtype=int)
        for item in frames
    ]


def test_video_is_composited_into_every_frame_and_follows_the_clock(
    tmp_path: Path,
    video_test_env: Environment,
    sample_video_array: np.ndarray,
    sample_calibration: VideoCalibration,
):
    """Video frame i has brightness 25 * i, so later frames are brighter."""
    pytest.importorskip("imageio_ffmpeg")
    overlay = VideoOverlay(
        source=sample_video_array,
        calibration=sample_calibration,
        alpha=0.5,
        z_order="above",
    )
    path = video_test_env.animate_fields(
        np.zeros((N_ROWS, video_test_env.n_bins)),
        overlays=[overlay],
        save_path=tmp_path / "with_video.mp4",
        frame_times=FRAME_TIMES,
        vmin=0.0,
        vmax=1.0,
        dpi=50,
    )
    _, raw_frames = read_video(path)
    frames = [
        np.frombuffer(frame, dtype=np.uint8).astype(float) for frame in raw_frames
    ]
    # One output frame per row, through the last.
    assert len(frames) == N_ROWS
    brightness = [frame.mean() for frame in frames]
    assert np.all(np.diff(brightness) > 0)
    assert [item.name for item in tmp_path.iterdir()] == ["with_video.mp4"]


def test_video_z_order_puts_the_video_above_or_below_the_field(
    tmp_path: Path,
    video_test_env: Environment,
    sample_video_array: np.ndarray,
    sample_calibration: VideoCalibration,
):
    fields = np.random.default_rng(42).random((N_ROWS, video_test_env.n_bins))

    def first_frame(z_order: str) -> np.ndarray:
        overlay = VideoOverlay(
            source=sample_video_array,
            calibration=sample_calibration,
            alpha=1.0,
            z_order=z_order,
        )
        path = video_test_env.animate_fields(
            fields,
            overlays=[overlay],
            save_path=tmp_path / f"{z_order}.html",
            frame_times=FRAME_TIMES,
            vmin=0.0,
            vmax=1.0,
            dpi=40,
        )
        return _embedded(path)[5]

    above, below = first_frame("above"), first_frame("below")
    # An opaque video above the field hides the field: its pixels are the gray
    # of video frame 5 (brightness 125).
    gray = (np.abs(above - 125) <= 2).all(axis=-1)
    assert gray.sum() > 100
    # Below the field, the field's colors show where the video lay above it.
    still_gray = (np.abs(below[gray] - 125) <= 2).all(axis=-1).mean()
    assert still_gray < 0.5


class TestCameraGaps:
    """Frames at 0-1.9 s and 8-9.9 s: the camera stopped in between."""

    TIMES = np.r_[np.arange(20) * 0.1, 8.0 + np.arange(20) * 0.1]

    @staticmethod
    def scene(env, times, *, clock=None, **options) -> Animation:
        """A clip whose frame k has brightness k + 1."""
        shades = np.arange(1, len(times) + 1, dtype=np.uint8)
        source = np.broadcast_to(shades[:, None, None, None], (len(times), 16, 16, 3))
        clock = np.linspace(times[0], times[-1], 12) if clock is None else clock
        return Animation(
            env,
            np.zeros((len(clock), env.n_bins)),
            frame_times=clock,
            overlays=[VideoOverlay(source, times=times, **options)],
        )

    @staticmethod
    def shown(scene, times) -> list[int | None]:
        """The clip frame every view shows at each time."""
        prepared = PreparedScene(scene)
        images = [
            prepared.video_frame(scene._overlay_data.videos[0], time) for time in times
        ]
        return [None if image is None else int(image[0, 0, 0]) - 1 for image in images]

    def test_nothing_is_shown_while_the_camera_was_off(self, video_test_env):
        query = [1.84, 1.9, 1.95, 4.0, 6.0, 7.99, 8.0, 8.06]
        expected = [18, 19, None, None, None, None, 20, 21]
        with self.scene(video_test_env, self.TIMES) as scene:
            assert self.shown(scene, query) == expected
            moved = scene._overlay_data.videos[0].on_clock(np.array(query))
        # The resampled video agrees, and keeps the gap closed between its samples.
        np.testing.assert_array_equal(
            moved.frame_indices, [-1 if k is None else k for k in expected]
        )
        assert moved.interval_valid.tolist() == [True] + [False] * 5 + [True]

    def test_max_gap_none_shows_the_nearest_frame_at_any_distance(self, video_test_env):
        with self.scene(video_test_env, self.TIMES, max_gap=None) as scene:
            assert self.shown(scene, [4.0, 6.0]) == [19, 20]

    @pytest.mark.parametrize("interval", [0.5, 5.0])
    def test_a_camera_slower_than_the_scene_has_no_gaps(self, video_test_env, interval):
        """Its ordinary frame interval, even beyond 1 s, is not a gap."""
        times = np.arange(6) * interval
        clock = np.linspace(0, times[-1], 200)
        with self.scene(video_test_env, times, clock=clock) as scene:
            shown = self.shown(scene, clock)
        assert None not in shown
        assert sorted(set(shown)) == list(range(6))

    def test_max_gap_and_break_before_are_followed(self, video_test_env):
        times = np.array([0.0, 0.2, 0.4, 0.6, 1.2])
        breaks = np.array([False, False, True, False, False])
        with self.scene(
            video_test_env, times, max_gap=0.5, break_before=breaks
        ) as scene:
            assert self.shown(scene, [0.05, 0.25, 0.45, 0.7]) == [0, None, 2, None]

    def test_a_video_below_leaves_the_field_opaque_in_a_gap(self, video_test_env):
        with (
            self.scene(video_test_env, self.TIMES, z_order="below") as scene,
            closing(SceneRenderer(scene)) as renderer,
        ):
            assert [renderer._below_video(t) for t in (1.0, 4.0, 9.0)] == [
                True,
                False,
                True,
            ]
