"""Scene exports: containers, encoder options, HTML players and worker rendering."""

import base64
import io
import json
import pickle
import re
import sys
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote

import numpy as np
import pytest
from PIL import Image

from neurospatial import Environment
from neurospatial.animation import Animation, AnimationField
from neurospatial.animation._export import prepare_export
from neurospatial.animation.overlays import PositionOverlay, VideoOverlay

from ._video_helpers import read_video

TIMES = np.arange(4) / 10
# Exporting the whole recording samples [0, 0.3] at 10 fps, last row included.
N_FRAMES = 4


@pytest.fixture
def scene():
    rng = np.random.default_rng(3)
    env = Environment.from_samples(rng.uniform(0, 10, (100, 2)), bin_size=2)
    with Animation(
        env,
        {"rate": AnimationField(rng.random((4, env.n_bins)), TIMES, vmin=0, vmax=1)},
        overlays=[PositionOverlay(rng.uniform(0, 10, (4, 2)), TIMES, trail_length=2)],
        title="Session 3",
    ) as animation:
        yield animation


def _embedded(path: Path) -> list[np.ndarray]:
    text = path.read_text(encoding="utf-8")
    frames = json.loads(re.search(r"const frames = (\[.*?\]);", text).group(1))
    return [np.asarray(Image.open(io.BytesIO(base64.b64decode(f)))) for f in frames]


def _labels(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return json.loads(re.search(r"const labels = (\[.*?\]);", text).group(1))


@pytest.mark.parametrize(
    ("suffix", "codec"),
    [(".mp4", "h264"), (".webm", "vp9"), (".mov", "h264"), (".avi", "h264")],
)
def test_video_containers_hold_every_frame_at_rendered_size(
    scene, tmp_path, suffix, codec
):
    pytest.importorskip("imageio_ffmpeg")
    path = scene.export(tmp_path / f"movie{suffix}", fps=10, dpi=30)
    meta, frames = read_video(path)
    expected = scene.render_frame(0.0, dpi=30)
    assert meta["codec"] == codec
    assert meta["pix_fmt"].startswith("yuv420p")
    assert meta["size"] == (expected.shape[1], expected.shape[0])
    assert len(frames) == N_FRAMES
    assert [item.name for item in tmp_path.iterdir()] == [path.name]


def test_gif_holds_every_frame(scene, tmp_path):
    import imageio.v3 as iio

    path = scene.export(tmp_path / "movie.gif", fps=10, dpi=30)
    frames = iio.imread(path, index=None)
    assert frames.shape[:3] == (N_FRAMES, *scene.render_frame(0.0, dpi=30).shape[:2])


def _gif_starts_ms(path: Path) -> np.ndarray:
    """When each frame of a GIF starts, and when the last one ends."""
    with Image.open(path) as image:
        delays = []
        for index in range(image.n_frames):
            image.seek(index)
            delays.append(image.info["duration"])
    return np.concatenate([[0], np.cumsum(delays)])


@pytest.mark.parametrize("fps", [7, 15, 24, 30, 50])
def test_gif_plays_at_the_requested_rate(scene, tmp_path, fps):
    path = scene.export(tmp_path / "movie.gif", fps=fps, speed=0.25, dpi=15)
    starts = _gif_starts_ms(path)
    # GIF holds hundredths of a second: every frame is within half of one.
    np.testing.assert_allclose(
        starts, 1000 * np.arange(len(starts)) / fps, atol=5 + 1e-9
    )
    assert starts[-1] > 1000


def test_gif_faster_than_the_format_holds_warns(scene, tmp_path):
    with pytest.warns(UserWarning, match="50 fps") as record:
        path = scene.export(tmp_path / "movie.gif", fps=60, speed=0.25, dpi=15)
    assert record[0].filename == __file__
    starts = _gif_starts_ms(path)
    assert starts[-1] == pytest.approx(1000 * (len(starts) - 1) / 60, abs=5)


@pytest.mark.parametrize(
    ("suffix", "options", "expected"),
    [
        (".mp4", {}, ("-preset", "medium", "-crf", "18", "-movflags", "+faststart")),
        (
            ".mp4",
            {"codec": "h265", "crf": 23, "preset": "slow"},
            ("-preset", "slow", "-crf", "23", "-x265-params", "log-level=error"),
        ),
        (".mov", {"bitrate": 2500}, ("-preset", "medium", "-b:v", "2500k")),
        (".webm", {"crf": 31}, ("-crf", "31", "-b:v", "0")),
        (".avi", {"codec": "mpeg4", "bitrate": 800}, ("-b:v", "800k")),
    ],
)
def test_encoder_options_reach_ffmpeg(tmp_path, suffix, options, expected):
    plan = prepare_export(tmp_path / f"a{suffix}", TIMES, **options)
    assert plan.output_params[: len(expected)] == expected
    assert plan.codec == {
        "h265": "libx265",
        "mpeg4": "mpeg4",
    }.get(options.get("codec"), "libvpx-vp9" if suffix == ".webm" else "libx264")


def test_lower_crf_keeps_more_detail(scene, tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    fine = scene.export(tmp_path / "fine.mp4", fps=10, dpi=30, crf=0)
    coarse = scene.export(tmp_path / "coarse.mp4", fps=10, dpi=30, crf=45)
    assert fine.stat().st_size > 2 * coarse.stat().st_size


def test_bitrate_takes_precedence_over_crf(tmp_path):
    plan = prepare_export(tmp_path / "a.mp4", TIMES, crf=18, bitrate=1000)
    assert "-crf" not in plan.output_params
    assert "1000k" in plan.output_params


@pytest.mark.parametrize(
    ("name", "options", "message"),
    [
        ("a.gif", {"crf": 20}, r"crf does not apply to \.gif"),
        ("a.gif", {"codec": "h264"}, r"codec does not apply to \.gif"),
        ("a.html", {"bitrate": 900}, r"bitrate does not apply to \.html"),
        ("a.mp4", {"embed": False}, r"embed does not apply to \.mp4"),
        ("a.webm", {"image_format": "jpeg"}, r"image_format does not apply to \.webm"),
        ("a.gif", {"frames_dir": "frames"}, r"frames_dir does not apply to \.gif"),
        ("a.mov", {"max_html_frames": 9}, r"max_html_frames does not apply to \.mov"),
        ("a.html", {"frames_dir": "frames"}, "embed=False"),
        ("a.html", {"embed": False, "max_html_frames": 9}, "embedded players"),
        ("a.avi", {"codec": "mpeg4", "crf": 20}, "mpeg4"),
        ("a.webm", {"preset": "fast"}, "h264 and h265"),
    ],
)
def test_options_that_do_not_apply_are_refused(scene, tmp_path, name, options, message):
    with pytest.raises(TypeError, match=message):
        scene.export(tmp_path / name, **options)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("name", "options", "message"),
    [
        ("a.webm", {"codec": "h264"}, "WebM"),
        ("a.mp4", {"crf": 52}, "crf must be"),
        ("a.mp4", {"preset": "quick"}, "preset must be"),
        ("a.mp4", {"bitrate": 0}, "bitrate must be"),
        ("a.mkv", {}, r"writes \.mp4, \.mov"),
        ("a.html", {"image_format": "tiff"}, "image_format"),
        ("a.html", {"max_html_frames": 0}, "max_html_frames"),
        ("a.gif", {"n_workers": 0}, "n_workers"),
        ("a.gif", {"n_workers": True}, "n_workers"),
    ],
)
def test_invalid_option_values_are_actionable(tmp_path, name, options, message):
    with pytest.raises(ValueError, match=message):
        prepare_export(tmp_path / name, TIMES, **options)


@pytest.mark.parametrize("image_format", ["png", "jpeg"])
def test_html_player_embeds_rendered_frames_with_physical_times(
    scene, tmp_path, image_format
):
    path = scene.export(
        tmp_path / "player.html",
        time_range=(0.1, 0.3),
        fps=10,
        dpi=30,
        image_format=image_format,
    )
    text = path.read_text(encoding="utf-8")
    assert f"data:image/{image_format};base64," in text
    assert "<title>Session 3</title>" in text
    assert _labels(path) == ["t = 0.100 s", "t = 0.200 s"]
    frames = _embedded(path)
    assert len(frames) == 2
    expected = scene.render_frame(0.2, dpi=30)
    if image_format == "png":
        np.testing.assert_array_equal(frames[1], expected)
    else:
        assert frames[1].shape == expected.shape
        assert np.abs(frames[1].astype(int) - expected).mean() < 5
    assert [item.name for item in tmp_path.iterdir()] == ["player.html"]


@pytest.mark.parametrize("frames_dir", [None, "nested/frame images"])
def test_html_player_with_external_frames(scene, tmp_path, frames_dir):
    path = tmp_path / "player.html"
    scene.export(
        path,
        fps=10,
        dpi=30,
        embed=False,
        frames_dir=None if frames_dir is None else tmp_path / frames_dir,
    )
    directory = tmp_path / (frames_dir or "player")
    text = path.read_text(encoding="utf-8")
    url = json.loads(re.search(r"const framesDir = (.*);", text).group(1))
    assert (path.parent / unquote(url)).resolve() == directory.resolve()
    names = sorted(item.name for item in directory.iterdir())
    assert names == [f"frame_{index:05d}.png" for index in range(N_FRAMES)]
    np.testing.assert_array_equal(
        np.asarray(Image.open(directory / names[2])), scene.render_frame(0.2, dpi=30)
    )
    assert _labels(path) == [f"t = {time:.3f} s" for time in TIMES]


def test_html_frame_limit_is_checked_before_rendering(scene, tmp_path):
    from neurospatial.animation import _scene_rendering

    with (
        patch.object(_scene_rendering, "SceneRenderer") as renderer,
        pytest.raises(ValueError, match=r"time_range=.*fps=.*embed=False"),
    ):
        scene.export(tmp_path / "long.html", fps=100, max_html_frames=10)
    renderer.assert_not_called()
    assert not list(tmp_path.iterdir())
    # External frames load on demand, so the page itself stays small.
    scene.export(tmp_path / "long.html", fps=100, dpi=20, embed=False)
    assert len(list((tmp_path / "long").iterdir())) == 31  # [0, 0.3] at 100 fps


def test_html_overwrite_replaces_page_and_frames_only(scene, tmp_path):
    path = tmp_path / "player.html"
    frames = tmp_path / "frames"
    path.write_text("keep")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        scene.export(path)
    assert path.read_text() == "keep"
    path.unlink()

    frames.mkdir()
    (frames / "notes.txt").write_text("keep")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        scene.export(path, embed=False, frames_dir=frames)
    assert not path.exists()
    assert sorted(item.name for item in frames.iterdir()) == ["notes.txt"]

    scene.export(path, fps=20, dpi=20, embed=False, frames_dir=frames, overwrite=True)
    assert len(list(frames.glob("frame_*.png"))) == 7  # [0, 0.3] at 20 fps
    scene.export(path, fps=10, dpi=20, embed=False, frames_dir=frames, overwrite=True)
    # Frames of the earlier, longer export do not linger beside the new page.
    assert sorted(item.name for item in frames.iterdir()) == [
        *(f"frame_{index:05d}.png" for index in range(N_FRAMES)),
        "notes.txt",
    ]
    assert len(_labels(path)) == N_FRAMES
    assert not list(tmp_path.glob(".animation-*"))


def test_empty_frames_directory_is_writable(scene, tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    scene.export(tmp_path / "a.html", fps=10, dpi=20, embed=False, frames_dir=frames)
    assert len(list(frames.iterdir())) == N_FRAMES


def test_workers_render_identical_frames_and_reopen_sources(
    tmp_path, sample_video, sample_calibration
):
    rng = np.random.default_rng(4)
    env = Environment.from_samples(rng.uniform(0, 10, (100, 2)), bin_size=2)
    times = np.arange(12) / 10
    values = np.memmap(
        tmp_path / "rates.dat", mode="w+", dtype=float, shape=(24, env.n_bins)
    )
    values[:] = rng.random(values.shape)
    values.flush()
    scene = Animation(
        env,
        # A strided view of the recording, as from subsampling a long session.
        {"rate": AnimationField(values[::2], times)},
        overlays=[
            PositionOverlay(rng.uniform(0, 10, (12, 2)), times, trail_length=3),
            # Each worker opens its own reader on the video file.
            VideoOverlay(sample_video, sample_calibration, times=np.arange(10) / 10),
        ],
        window_seconds=0.5,
    )
    import matplotlib as mpl

    # Workers draw with the caller's Matplotlib style, not the defaults.
    with scene, mpl.rc_context({"figure.facecolor": "black"}):
        serial = scene.export(tmp_path / "serial.html", fps=10, dpi=30)
        parallel = scene.export(tmp_path / "parallel.html", fps=10, dpi=30, n_workers=3)
    expected, frames = _embedded(serial), _embedded(parallel)
    assert len(frames) == len(expected) == 12
    for frame, reference in zip(frames, expected, strict=True):
        np.testing.assert_array_equal(frame, reference)


def test_memmap_is_sent_to_workers_by_reference(tmp_path):
    from neurospatial.animation._export_workers import _dumps

    values = np.memmap(tmp_path / "big.dat", mode="w+", dtype=float, shape=(500, 64))
    values[:] = np.arange(values.size).reshape(values.shape)
    view = values[100:400:3, 5:40]
    data = _dumps(view)
    assert len(data) < 1000
    np.testing.assert_array_equal(pickle.loads(data), view)
    # Copy-on-write maps may differ from their file, so they are sent by value.
    private = np.memmap(tmp_path / "big.dat", mode="c", dtype=float, shape=(500, 64))
    private[0] = -1
    np.testing.assert_array_equal(pickle.loads(_dumps(private))[0], -1)


def test_unpicklable_field_names_itself_before_rendering(scene, tmp_path):
    class Rows:
        shape = (4, scene.env.n_bins)

        def __len__(self):
            return 4

        def __getitem__(self, index):
            return np.ones(scene.env.n_bins)

    with (
        Animation(scene.env, {"lazy": AnimationField(Rows(), TIMES)}) as lazy,
        pytest.raises(ValueError, match=r"field 'lazy' cannot be pickled.*n_workers=1"),
    ):
        lazy.export(tmp_path / "a.gif", n_workers=2)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
@pytest.mark.parametrize("name", ["movie.gif", "player.html"])
def test_published_files_get_the_usual_permissions(scene, tmp_path, name):
    import os

    umask = os.umask(0o022)
    try:
        path = scene.export(tmp_path / name, fps=10, dpi=20)
    finally:
        os.umask(umask)
    # Readable by others, e.g. a web server, like any file the user writes.
    assert path.stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize("changed", ["caller array", "adapter source"])
def test_workers_render_the_observations_the_scene_prepared(tmp_path, changed):
    # Changing the caller's arrays, or what an adapter would read, after the
    # scene is built changes neither serial nor parallel rendering.
    from neurospatial.animation.overlays import PositionData

    rng = np.random.default_rng(5)
    env = Environment.from_samples(rng.uniform(0, 10, (100, 2)), bin_size=2)
    times = np.arange(6) / 10
    path = rng.uniform(1, 9, (6, 2))

    class Adapter:
        """Reads a source the caller may change later; not picklable."""

        times = None

        def convert_to_data(self, frame_times, n_frames, env):
            return PositionData(
                data=path.copy(),
                times=frame_times.copy(),
                color="cyan",
                size=6.0,
                trail_length=None,
            )

    overlay = (
        PositionOverlay(path, times, color="red")
        if changed == "caller array"
        else Adapter()
    )
    scene = Animation(
        env,
        {"rate": AnimationField(rng.random((6, env.n_bins)), times)},
        overlays=[overlay],
    )
    with scene:
        serial = _embedded(scene.export(tmp_path / "serial.html", fps=10, dpi=30))
        path[:] = 5.0
        parallel = _embedded(
            scene.export(tmp_path / "parallel.html", fps=10, dpi=30, n_workers=2)
        )
    assert len(parallel) == len(serial) == 6
    for frame, reference in zip(parallel, serial, strict=True):
        np.testing.assert_array_equal(frame, reference)


@pytest.mark.parametrize(
    ("name", "missing"), [("a.mp4", "imageio_ffmpeg"), ("a.gif", "imageio")]
)
def test_missing_encoder_is_named_before_rendering(
    scene, tmp_path, monkeypatch, name, missing
):
    # Without imageio-ffmpeg, imageio would choose an image writer for a video
    # path and fail on the first frame with an unrelated TypeError.
    import importlib.util

    from neurospatial.animation import _scene_rendering

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda module, *args: None if module == missing else find_spec(module, *args),
    )
    with (
        patch.object(_scene_rendering, "SceneRenderer") as renderer,
        pytest.raises(ImportError, match=r"neurospatial\[video\].*\.html player"),
    ):
        scene.export(tmp_path / name)
    renderer.assert_not_called()
    assert not list(tmp_path.iterdir())


# A 30 frame/s clock built for the window [10.0, 10.5): it starts at the first
# sample after 10.0 and ends a frame before 10.5, as a scene's clock does.
CLOCK = 10.002 + np.arange(15) / 30


def test_time_range_within_one_frame_of_the_clock_is_clipped_to_it(tmp_path):
    plan = prepare_export(tmp_path / "a.gif", CLOCK, time_range=(10.0, 10.5), fps=30)
    assert plan.times[0] == CLOCK[0]
    # A stop clipped to the clock keeps its last time.
    assert plan.times[-1] == pytest.approx(CLOCK[-1])
    np.testing.assert_allclose(plan.times, CLOCK)


@pytest.mark.parametrize(
    "time_range",
    [(10.0 - 1.5 / 30, 10.3), (10.1, CLOCK[-1] + 1.5 / 30)],
    ids=["start", "stop"],
)
def test_time_range_beyond_one_frame_of_the_clock_still_refuses(tmp_path, time_range):
    # Negative control: more than one frame interval outside is outside.
    with pytest.raises(ValueError, match="inside the scene's physical clock"):
        prepare_export(tmp_path / "a.gif", CLOCK, time_range=time_range, fps=30)


def test_a_stop_one_roundoff_short_frame_after_the_clock_is_clipped(tmp_path):
    # np.arange(10, 14, 1 / 30) ends at 13.966666666666653, a hair over one
    # step before 14.
    clock = np.arange(10.0, 14.0, 1 / 30)
    assert 14.0 - clock[-1] > np.median(np.diff(clock))
    plan = prepare_export(tmp_path / "a.gif", clock, time_range=(10.0, 14.0), fps=30)
    assert plan.times[-1] == pytest.approx(clock[-1])


def test_time_range_inside_the_clock_is_unchanged(tmp_path):
    plan = prepare_export(tmp_path / "a.gif", CLOCK, time_range=(10.1, 10.3), fps=30)
    assert plan.times[0] == pytest.approx(10.1)
    assert plan.times[-1] < 10.3
