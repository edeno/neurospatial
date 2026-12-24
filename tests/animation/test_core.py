"""animate_fields builds an Animation and opens or exports it on its clock.

The dispatcher validates the fields and frame times, chooses a backend, names
the field streams and derives the playback rate from the sampling rate of
``frame_times``; the scene, view and export tests cover drawing itself.
"""

import base64
import io
import json
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from neurospatial import Environment, Regions
from neurospatial.animation import AnimationView
from neurospatial.animation._export import prepare_export
from neurospatial.animation.core import (
    MAX_PLAYBACK_FPS,
    _auto_reason,
    _select_backend,
    animate_fields,
)
from neurospatial.animation.overlays import PositionOverlay
from neurospatial.animation.scene import Animation, AnimationField

from ._video_helpers import read_video


@pytest.fixture
def env():
    points = np.random.default_rng(42).uniform(0, 10, (100, 2))
    return Environment.from_samples(points, bin_size=2).with_metadata(units="cm")


def _fields(env, n_frames):
    return np.random.default_rng(7).random((n_frames, env.n_bins))


def _player(path: Path) -> tuple[float, list[str], list[np.ndarray]]:
    """The playback rate, time labels and frames of an embedded HTML player."""
    text = path.read_text(encoding="utf-8")
    fps = float(re.search(r"const baseFPS = ([^;]+);", text).group(1))
    labels = json.loads(re.search(r"const labels = (\[.*?\]);", text).group(1))
    frames = json.loads(re.search(r"const frames = (\[.*?\]);", text).group(1))
    images = [np.asarray(Image.open(io.BytesIO(base64.b64decode(f)))) for f in frames]
    return fps, labels, images


def _napari_installed(installed):
    """Patch napari's availability as the auto backend checks it."""
    import importlib.util

    real = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == "napari":
            return object() if installed else None
        return real(name, *args, **kwargs)

    return patch("importlib.util.find_spec", find_spec)


class TestBackendSelection:
    """backend="auto" exports to files and otherwise picks a viewer."""

    @pytest.mark.parametrize(
        ("save_path", "backend"),
        [
            ("out.mp4", "video"),
            ("out.webm", "video"),
            ("out.gif", "video"),
            ("out.html", "html"),
        ],
    )
    def test_file_suffix_selects_the_export(self, save_path, backend):
        assert _select_backend(n_frames=100, save_path=save_path) == backend

    def test_jupyter_selects_the_widget(self):
        with patch("IPython.get_ipython", return_value=MagicMock()):
            assert _select_backend(n_frames=100, save_path=None) == "widget"

    def test_large_sessions_in_jupyter_use_napari(self):
        with (
            patch("IPython.get_ipython", return_value=MagicMock()),
            _napari_installed(True),
        ):
            assert _select_backend(n_frames=15_000, save_path=None) == "napari"
        assert "15,000 frames, more than 10,000" in _auto_reason("napari", 15_000, None)

    def test_outside_jupyter_napari_is_the_viewer(self):
        with patch("IPython.get_ipython", return_value=None), _napari_installed(True):
            assert _select_backend(n_frames=100, save_path=None) == "napari"
        assert "not a Jupyter session" in _auto_reason("napari", 100, None)

    def test_missing_napari_names_the_alternatives(self, env):
        with (
            patch("IPython.get_ipython", return_value=None),
            _napari_installed(False),
            pytest.raises(RuntimeError, match="napari is not installed") as error,
        ):
            animate_fields(env, _fields(env, 3), frame_times=np.arange(3) / 10)
        fix = str(error.value).splitlines()[-1]
        assert "pip install 'napari[all]'" in fix
        assert "backend='widget'" in fix
        assert "save_path='out.mp4'" in fix


class TestAnimateFieldsValidation:
    """Invalid fields fail with an actionable message and write nothing."""

    def test_empty_fields(self, env, tmp_path):
        for fields in ([], np.empty((0, env.n_bins))):
            with pytest.raises(ValueError, match="fields cannot be empty"):
                animate_fields(
                    env, fields, frame_times=np.empty(0), save_path=tmp_path / "a.mp4"
                )
        assert list(tmp_path.iterdir()) == []

    def test_one_dimensional_array_is_not_read_as_frames(self, env, tmp_path):
        """A single (n_bins,) row needs a frame axis, not n_bins frames."""
        with pytest.raises(ValueError, match=r"shape \(n_frames, n_bins\)") as error:
            animate_fields(
                env,
                _fields(env, 1)[0],
                frame_times=np.array([0.0]),
                save_path=tmp_path / "a.mp4",
            )
        assert "field[None, :]" in str(error.value)
        assert list(tmp_path.iterdir()) == []

    def test_field_bins_must_match_the_environment(self, env, tmp_path):
        fields = np.zeros((2, env.n_bins + 10))
        with pytest.raises(ValueError, match=f"has {env.n_bins + 10} bins"):
            animate_fields(
                env,
                fields,
                frame_times=np.array([0.0, 0.1]),
                save_path=tmp_path / "a.mp4",
            )
        assert list(tmp_path.iterdir()) == []

    def test_frame_times_must_match_the_frames(self, env):
        with pytest.raises(ValueError, match=r"frame_times length \(2\).*\(3\)"):
            animate_fields(
                env, _fields(env, 3), frame_times=np.array([0.0, 0.1]), backend="widget"
            )

    def test_each_field_needs_a_row_per_frame_time(self, env):
        """The field whose length differs is named, not only the first."""
        short, long = _fields(env, 3), _fields(env, 5)
        with pytest.raises(ValueError, match="Field 'late' has 5 frames") as error:
            animate_fields(
                env,
                [list(short), list(long)],
                layer_names=["early", "late"],
                frame_times=np.arange(3) / 10,
                backend="widget",
            )
        assert "frame_times has 3 times" in str(error.value)

    def test_frame_times_is_required(self, env):
        with pytest.raises(TypeError, match="frame_times"):
            animate_fields(env, _fields(env, 3), backend="widget")

    def test_unknown_backend(self, env):
        with pytest.raises(ValueError, match="Unknown backend: invalid") as error:
            animate_fields(
                env, _fields(env, 3), frame_times=np.arange(3) / 10, backend="invalid"
            )
        for backend in ("napari", "video", "html", "widget", "fastplotlib"):
            assert repr(backend) in str(error.value)

    @pytest.mark.parametrize("speed", [0, -1, np.inf, np.nan])
    def test_speed_must_be_positive_and_finite(self, env, speed):
        with pytest.raises(ValueError, match="speed must be a positive"):
            animate_fields(
                env, _fields(env, 3), frame_times=np.arange(3) / 10, speed=speed
            )

    @pytest.mark.parametrize("cap", [0, 2.5, True])
    def test_max_playback_fps_must_be_a_positive_integer(self, env, cap):
        with pytest.raises(ValueError, match="max_playback_fps must be"):
            animate_fields(
                env,
                _fields(env, 3),
                frame_times=np.arange(3) / 10,
                max_playback_fps=cap,
            )

    @pytest.mark.parametrize("backend", ["video", "html"])
    def test_exports_need_a_matching_save_path(self, env, backend):
        with pytest.raises(ValueError, match="save_path=") as error:
            animate_fields(
                env, _fields(env, 3), frame_times=np.arange(3) / 10, backend=backend
            )
        assert "Fix: pass save_path=" in str(error.value)

    def test_fps_option_is_refused_with_the_speed_fix(self, env, tmp_path):
        """The playback rate comes from frame_times and speed, so fps= raises."""
        with pytest.raises(TypeError, match="unknown option 'fps'") as error:
            animate_fields(
                env,
                _fields(env, 3),
                frame_times=np.arange(3) / 10,
                save_path=tmp_path / "a.html",
                fps=100,
            )
        assert "speed=2.0" in str(error.value)
        assert list(tmp_path.iterdir()) == []


class TestExports:
    """Exports are the scene the arguments describe, on the recording clock."""

    def test_html_frames_are_the_scene_the_arguments_describe(self, env, tmp_path):
        times = np.array([0.0, 0.1, 0.2])
        fields = _fields(env, 3)
        regions = Regions()
        regions.add("goal", point=(5.0, 5.0))
        env = env.with_regions(regions)
        path_xy = np.array([[2.0, 2.0], [5.0, 5.0], [8.0, 3.0]])
        options = {
            "cmap": "hot",
            "vmin": 0.0,
            "vmax": 2.0,
            "title": "Session 1",
            "show_regions": True,
            "region_alpha": 0.6,
            "scale_bar": True,
        }
        result = animate_fields(
            env,
            fields,
            frame_times=times,
            save_path=tmp_path / "player.html",
            overlays=[PositionOverlay(path_xy, times, color="red", size=12)],
            dpi=30,
            **options,
        )
        assert result == tmp_path / "player.html"
        fps, labels, frames = _player(result)
        assert fps == pytest.approx(10.0)
        # The whole recording is exported, through its last row.
        assert labels == ["t = 0.000 s", "t = 0.100 s", "t = 0.200 s"]

        def scene(**changes):
            settings = {**options, **changes}
            field = AnimationField(
                fields,
                times,
                cmap=settings.pop("cmap"),
                vmin=settings.pop("vmin"),
                vmax=settings.pop("vmax"),
            )
            overlays = [PositionOverlay(path_xy, times, color="red", size=12)]
            return Animation(
                env, {"field": field}, overlays=overlays, frame_times=times, **settings
            )

        with scene() as expected:
            np.testing.assert_array_equal(frames[1], expected.render_frame(0.1, dpi=30))
        # Each option shows in the frame, so the comparison above checks it.
        for changes in (
            {"cmap": "viridis"},
            {"vmax": 1.0},
            {"show_regions": False},
            {"scale_bar": None},
        ):
            with scene(**changes) as other:
                assert not np.array_equal(frames[1], other.render_frame(0.1, dpi=30))

    def test_video_holds_one_frame_per_row_at_the_sampling_rate(self, env, tmp_path):
        pytest.importorskip("imageio_ffmpeg")
        times = np.arange(5) / 20.0
        path = animate_fields(
            env,
            _fields(env, 5),
            frame_times=times,
            save_path=tmp_path / "a.mp4",
            dpi=30,
        )
        assert path == tmp_path / "a.mp4"
        meta, frames = read_video(path)
        assert meta["fps"] == pytest.approx(20.0)
        assert len(frames) == 5
        assert [item.name for item in tmp_path.iterdir()] == ["a.mp4"]

    @pytest.mark.parametrize(("speed", "fps"), [(1.0, 30.0), (0.5, 15.0), (2.0, 60.0)])
    def test_speed_sets_the_rate_and_keeps_every_row(self, env, tmp_path, speed, fps):
        times = np.linspace(0, 0.2, 7)  # 30 Hz
        path = animate_fields(
            env,
            _fields(env, 7),
            frame_times=times,
            save_path=tmp_path / "a.html",
            speed=speed,
            dpi=20,
        )
        played, labels, _ = _player(path)
        assert played == pytest.approx(fps)
        assert labels == [f"t = {t:.3f} s" for t in times]

    def test_capped_rate_keeps_speed_and_warns_at_the_call_site(self, env, tmp_path):
        times = np.linspace(0, 0.2, 101)  # 500 Hz
        with pytest.warns(UserWarning, match="max_playback_fps=60") as record:
            path = animate_fields(
                env,
                _fields(env, 101),
                frame_times=times,
                save_path=tmp_path / "a.html",
                dpi=20,
            )
        (warning,) = [w for w in record if "max_playback_fps" in str(w.message)]
        assert warning.filename == __file__
        assert "skips rows" in str(warning.message)
        played, labels, _ = _player(path)
        assert played == MAX_PLAYBACK_FPS
        # Real time: frames are 1/60 s of recording apart.
        assert labels == [f"t = {k / 60:.3f} s" for k in range(13)]

    def test_uncapped_rate_does_not_warn(self, env, tmp_path):
        import warnings

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            animate_fields(
                env,
                _fields(env, 5),
                frame_times=np.arange(5) / 20.0,
                save_path=tmp_path / "a.html",
                dpi=20,
            )
        assert not [w for w in record if "max_playback_fps" in str(w.message)]

    @staticmethod
    def exported(env, times, tmp_path, **options):
        """The rate of a file and the rows its frames show, and the warnings.

        Each row holds its own number, so a frame tells which row it shows.
        """
        import warnings

        calls = []

        def export(scene, path, **kwargs):
            calls.append((scene, kwargs))
            plan = prepare_export(path, scene.frame_times, **kwargs)
            shown = [scene.fields["field"].sample(time)[0] for time in plan.times]
            calls.append((plan, np.array(shown)))
            return Path(path)

        rows = np.repeat(np.arange(len(times), dtype=float)[:, None], env.n_bins, 1)
        with (
            warnings.catch_warnings(record=True) as record,
            patch.object(Animation, "export", export),
        ):
            warnings.simplefilter("always")
            animate_fields(
                env,
                {"field": rows},
                frame_times=times,
                **{"save_path": tmp_path / "a.mp4", **options},
            )
        plan, shown = calls[1]
        return plan, shown, record

    @pytest.mark.parametrize("speed", [1.0, 0.1])
    def test_pauses_do_not_slow_the_file_down(self, env, tmp_path, speed):
        """Two runs at 10 Hz with a 5 min pause between them."""
        run = np.arange(600) / 10
        times = np.r_[run, 360 + run]
        plan, shown, record = self.exported(env, times, tmp_path, speed=speed)
        assert plan.fps == pytest.approx(10 * speed)
        # The last row before the pause holds at its own time only.
        assert set(range(1200)) - set(shown[np.isfinite(shown)]) <= {599}
        (warning,) = [w for w in record if "gap" in str(w.message)]
        assert warning.filename.endswith("test_core.py")
        blank = int(np.isnan(shown).sum())
        assert blank == pytest.approx(3000, abs=2)
        assert "About 71% of the file, 3,000 frames" in str(warning.message)
        assert "1 gap(s)" in str(warning.message)
        assert "time_range=(start, stop)" in str(warning.message)

    def test_rows_in_short_events_are_shown(self, env, tmp_path):
        """20 ripples of six 20 ms bins, 10 s apart at varying phase."""
        starts = 10.0 * np.arange(20) + np.random.default_rng(0).uniform(0, 1, 20)
        times = (starts[:, None] + 0.02 * np.arange(6)).ravel()
        plan, shown, record = self.exported(env, times, tmp_path, speed=0.1)
        assert plan.fps == pytest.approx(5.0)
        rows = set(shown[np.isfinite(shown)])
        # Every row but the last of an event, which has no row to hold until.
        assert rows >= {row for row in range(120) if row % 6 != 5}
        assert any("falls in 19 gap(s)" in str(w.message) for w in record)
        (skipped,) = [w for w in record if "are shown in no frame" in str(w.message)]
        assert f"{120 - len(rows)} of 120 field rows" in str(skipped.message)
        assert "from_decoding" in str(skipped.message)

    def test_the_gap_warning_precedes_the_html_size_refusal(self, env, tmp_path):
        times = np.r_[np.arange(10) / 10, 1000 + np.arange(10) / 10]
        with (
            pytest.warns(UserWarning, match=r"falls in 1 gap\(s\)"),
            pytest.raises(ValueError, match="max_html_frames"),
        ):
            animate_fields(
                env, _fields(env, 20), frame_times=times, save_path=tmp_path / "a.html"
            )
        assert not list(tmp_path.iterdir())

    def test_rows_closer_than_the_frames_are_reported(self, env, tmp_path):
        """Bins of two widths: the file cannot show each of the short ones."""
        times = np.r_[0, np.cumsum(np.tile([0.1, 0.1, 0.1, 0.03, 0.03], 20))]
        _, shown, record = self.exported(env, times, tmp_path)
        (warning,) = record
        skipped = len(times) - len(set(shown[np.isfinite(shown)]))
        assert skipped > 0
        assert f"{skipped} of 101 field rows are shown in no frame" in str(
            warning.message
        )

    @pytest.mark.parametrize(
        ("rate", "decimals", "jitter"),
        [(30, 3, 0), (60, 3, 0), (120, 3, 0), (30, 6, 0), (30, 9, 2e-6), (30, 9, 1e-3)],
    )
    def test_rounded_and_jittered_clocks_show_every_row(
        self, env, tmp_path, rate, decimals, jitter
    ):
        """Four runs, so the frames meet the rows of each at another phase."""
        rng = np.random.default_rng(0)
        times = np.arange(6000) / rate + np.repeat([0, 0.31, 0.94, 1.27], 1500)
        times = np.round(times + rng.normal(0, jitter, 6000), decimals)
        plan, shown, record = self.exported(
            env, times, tmp_path, max_playback_fps=rate + 1
        )
        assert set(shown) == set(range(6000))
        assert not record
        # A frame shows a row at most a quarter of a frame before its turn.
        moved = plan.times[:-1] - times[0] - np.arange(len(plan.times) - 1) / plan.fps
        assert moved.min() > -1e-9
        assert moved.max() <= 0.25 / plan.fps + 1e-9
        assert plan.times[-1] == times[-1]

    @pytest.mark.parametrize("origin", [100.1, 1.7e9])
    def test_a_clock_at_the_frame_rate_limit_is_not_capped(self, env, tmp_path, origin):
        plan, shown, record = self.exported(env, origin + np.arange(200) / 60, tmp_path)
        assert plan.fps == pytest.approx(60)
        np.testing.assert_array_equal(shown, np.arange(200))
        assert not record

    def test_a_fast_gif_warns_once(self, env, tmp_path):
        with pytest.warns(UserWarning, match="GIF") as record:
            animate_fields(
                env,
                _fields(env, 6),
                frame_times=np.arange(6) / 55,
                save_path=tmp_path / "a.gif",
                dpi=20,
            )
        assert ["GIF" in str(w.message) for w in record] == [True]

    @pytest.mark.parametrize("origin", [0.0, 1.7e9])
    def test_even_sampling_shows_every_row_at_any_origin(self, env, tmp_path, origin):
        """Roundoff in session timestamps does not add up to a skipped row."""
        times = origin + np.arange(30_000) * 0.0217
        _, shown, record = self.exported(env, times, tmp_path)
        np.testing.assert_array_equal(shown, np.arange(30_000))
        assert not record

    def test_auto_exports_a_gif_suffix_as_video(self, env, tmp_path):
        import imageio.v3 as iio

        path = animate_fields(
            env,
            _fields(env, 4),
            frame_times=np.arange(4) / 10,
            save_path=tmp_path / "a.gif",
            dpi=20,
        )
        assert iio.imread(path, index=None).shape[0] == 4


class TestViews:
    """Interactive backends return an AnimationView of the scene."""

    @pytest.fixture(autouse=True)
    def _ipywidgets(self):
        pytest.importorskip("ipywidgets")

    def test_widget_view_shows_the_scene_and_closing_releases_it(self, env):
        times = np.arange(3) / 10
        view = animate_fields(
            env, _fields(env, 3), frame_times=times, backend="widget", dpi=20
        )
        try:
            assert isinstance(view, AnimationView)
            image = view.native.children[0]
            shown = np.asarray(Image.open(io.BytesIO(image.value)))
            np.testing.assert_array_equal(
                shown, view.animation.render_frame(0.0, dpi=20)
            )
            view.seek(0.2)
            assert view.time == pytest.approx(0.2)
            np.testing.assert_array_equal(
                np.asarray(Image.open(io.BytesIO(image.value))),
                view.animation.render_frame(0.2, dpi=20),
            )
        finally:
            view.close()
        with pytest.raises(RuntimeError, match="Animation is closed"):
            view.animation.render_frame(0.0)

    def test_frame_times_and_memmap_reach_the_scene_unchanged(self, env, tmp_path):
        source = np.memmap(
            tmp_path / "fields.dat", mode="w+", shape=(4, env.n_bins), dtype=float
        )
        source[:] = _fields(env, 4)
        times = np.array([10.0, 10.1, 10.25, 10.3])
        view = animate_fields(env, source, frame_times=times, backend="widget", dpi=20)
        try:
            np.testing.assert_array_equal(view.animation.frame_times, times)
            # Rows stay on disk and are read lazily, not copied.
            assert view.animation.fields["field"].values is source
        finally:
            view.close()
        assert not source._mmap.closed
        source._mmap.close()

    @pytest.mark.parametrize(("max_gap", "held"), [(0.5, False), (None, True)])
    def test_rows_are_held_up_to_max_gap(self, env, max_gap, held):
        fields = _fields(env, 4)
        view = animate_fields(
            env,
            fields,
            frame_times=np.array([0.0, 0.1, 0.2, 2.0]),
            backend="widget",
            max_gap=max_gap,
            dpi=20,
        )
        try:
            sample = view.animation.sample_fields(1.0)["field"]
            if held:
                np.testing.assert_array_equal(sample, fields[2])
            else:
                assert np.isnan(sample).all()
        finally:
            view.close()

    @pytest.mark.parametrize("form", ["mapping", "list"])
    def test_several_fields_are_named_and_drawn_side_by_side(self, env, form):
        times = np.arange(3) / 10
        early, late = _fields(env, 3), _fields(env, 3)[::-1]
        if form == "mapping":
            fields, options = {"early": early, "late": late}, {}
        else:
            fields = [list(early), list(late)]
            options = {"layer_names": ["early", "late"]}
        view = animate_fields(
            env, fields, frame_times=times, backend="widget", dpi=20, **options
        )
        single = animate_fields(env, early, frame_times=times, backend="widget", dpi=20)
        try:
            assert list(view.animation.fields) == ["early", "late"]
            np.testing.assert_array_equal(
                view.animation.sample_fields(0.1)["late"], late[1]
            )
            wide = view.animation.render_frame(0.0, dpi=20)
            narrow = single.animation.render_frame(0.0, dpi=20)
            assert wide.shape[1] > narrow.shape[1]
        finally:
            view.close()
            single.close()

    def test_unnamed_fields_get_numbered_names(self, env):
        fields = [list(_fields(env, 2)), list(_fields(env, 2))]
        view = animate_fields(
            env, fields, frame_times=np.array([0.0, 0.1]), backend="widget", dpi=20
        )
        try:
            assert list(view.animation.fields) == ["field 1", "field 2"]
        finally:
            view.close()

    def test_layer_names_must_name_every_field(self, env):
        fields = [list(_fields(env, 2)), list(_fields(env, 2))]
        with pytest.raises(ValueError, match="layer_names has 1 names for 2 fields"):
            animate_fields(
                env,
                fields,
                frame_times=np.array([0.0, 0.1]),
                backend="widget",
                layer_names=["early"],
            )


@pytest.mark.napari
def test_napari_view_wraps_the_viewer_and_closing_releases_the_scene(env):
    napari = pytest.importorskip("napari")
    view = animate_fields(
        env,
        _fields(env, 3),
        frame_times=np.arange(3) / 10,
        backend="napari",
        show=False,
    )
    try:
        assert isinstance(view.native, napari.Viewer)
        view.seek(0.1)
        assert view.time == pytest.approx(0.1)
    finally:
        view.close()
    with pytest.raises(RuntimeError, match="Animation is closed"):
        view.animation.render_frame(0.0)


class TestSubsampleFrames:
    """Test subsample_frames() utility function."""

    def test_subsample_ndarray(self):
        """Test subsampling with ndarray input."""
        from neurospatial.animation.core import subsample_frames

        rng = np.random.default_rng(42)
        # Create test data: 100 frames at 100 Hz
        fields = rng.random((100, 50))  # 100 frames, 50 bins

        # Subsample to 25 Hz (every 4th frame)
        result = subsample_frames(fields, target_fps=25, source_fps=100)

        # Check output type
        assert isinstance(result, np.ndarray)

        # Check output shape (should be ~25 frames)
        assert result.shape[0] == 25
        assert result.shape[1] == 50

        # Check first frame matches
        np.testing.assert_array_equal(result[0], fields[0])

    def test_subsample_list(self):
        """Test subsampling with list input."""
        from neurospatial.animation.core import subsample_frames

        rng = np.random.default_rng(42)
        # Create test data as list
        fields = [rng.random(50) for _ in range(100)]

        # Subsample to 25 Hz
        result = subsample_frames(fields, target_fps=25, source_fps=100)

        # Check output type preserved
        assert isinstance(result, list)

        # Check output length
        assert len(result) == 25

        # Check first frame matches
        np.testing.assert_array_equal(result[0], fields[0])

    def test_subsample_invalid_fps(self):
        """Test that target_fps > source_fps raises error."""
        from neurospatial.animation.core import subsample_frames

        rng = np.random.default_rng(42)
        fields = rng.random((100, 50))

        with pytest.raises(ValueError, match=r"target_fps.*cannot exceed.*source_fps"):
            subsample_frames(fields, target_fps=200, source_fps=100)

    def test_subsample_memmap(self, tmp_path):
        """Test subsampling works with memory-mapped arrays."""
        from neurospatial.animation.core import subsample_frames

        rng = np.random.default_rng(42)
        # Use tmp_path so pytest handles cleanup. On Windows the previous
        # `tmpfile_path.unlink()` raised PermissionError because the memmap
        # was still mapped against the file at unlink time.
        mmap_path = tmp_path / "test_subsample.dat"
        fields_mmap = np.memmap(
            str(mmap_path), dtype="float32", mode="w+", shape=(1000, 50)
        )
        fields_mmap[:] = rng.random((1000, 50))
        fields_mmap.flush()

        # Subsample
        result = subsample_frames(fields_mmap, target_fps=30, source_fps=250)

        # Check it worked without loading all data
        assert len(result) > 0
        assert result.shape[1] == 50

        # Release the mapping before pytest cleans up tmp_path on Windows.
        del fields_mmap

    def test_subsample_calculation(self):
        """Test subsampling rate calculation is correct."""
        from neurospatial.animation.core import subsample_frames

        # 250 Hz → 30 fps should take every ~8.3 frames
        fields = np.arange(250 * 50).reshape(250, 50)  # Sequential data

        result = subsample_frames(fields, target_fps=30, source_fps=250)

        # Calculate expected number of frames
        # np.arange(0, 250, 8.333...) produces 30 indices: [0, 8, 16, 24, ...]
        subsample_rate = 250 / 30
        expected_n_frames = len(np.arange(0, 250, subsample_rate))
        assert len(result) == expected_n_frames


class TestEstimateColormapRangeFromSubset:
    """Test estimate_colormap_range_from_subset() helper function."""

    def test_returns_tuple_of_floats(self):
        """Test that function returns tuple of two floats."""
        from neurospatial.animation.core import estimate_colormap_range_from_subset

        rng = np.random.default_rng(42)
        fields = rng.random((100, 50))

        result = estimate_colormap_range_from_subset(fields)

        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], float)
        assert isinstance(result[1], float)

    def test_reasonable_range_for_uniform_random(self):
        """Test that range is reasonable for uniform random [0, 1] data."""
        from neurospatial.animation.core import estimate_colormap_range_from_subset

        rng = np.random.default_rng(42)
        fields = rng.random((10_000, 50))

        vmin, vmax = estimate_colormap_range_from_subset(fields)

        # For uniform random [0, 1], 1st and 99th percentiles should be ~0.01 and ~0.99
        assert 0.0 <= vmin <= 0.05
        assert 0.95 <= vmax <= 1.0

    def test_works_with_list_input(self):
        """Test that function works with list of arrays."""
        from neurospatial.animation.core import estimate_colormap_range_from_subset

        rng = np.random.default_rng(42)
        fields = [rng.random(50) for _ in range(100)]

        vmin, vmax = estimate_colormap_range_from_subset(fields)

        assert isinstance(vmin, float)
        assert isinstance(vmax, float)
        assert vmin < vmax

    def test_reproducible_with_seed(self):
        """Test that results are reproducible with same seed."""
        from neurospatial.animation.core import estimate_colormap_range_from_subset

        rng = np.random.default_rng(42)
        fields = rng.random((1000, 50))

        result1 = estimate_colormap_range_from_subset(fields, rng=123)
        result2 = estimate_colormap_range_from_subset(fields, rng=123)

        assert result1 == result2

    def test_matches_the_animation_default_for_a_sharp_posterior(self):
        """The top is a percentile of the frames' peaks, not of all values."""
        from neurospatial.animation._field_stats import frame_extremes, robust_limits
        from neurospatial.animation.core import estimate_colormap_range_from_subset

        rng = np.random.default_rng(42)
        fields = np.zeros((1000, 500))
        peaks = rng.uniform(0.2, 0.3, 1000)
        fields[np.arange(1000), rng.integers(0, 500, 1000)] = peaks

        vmin, vmax = estimate_colormap_range_from_subset(fields)

        # Nearly every frame's peak is below the top color, not above it.
        assert vmin == 0.0
        assert vmax > np.percentile(peaks, 95)
        assert (vmin, vmax) == robust_limits(*frame_extremes(fields))

    def test_custom_percentiles(self):
        """A lower top percentile lets more frames' peaks pass the top."""
        from neurospatial.animation.core import estimate_colormap_range_from_subset

        rng = np.random.default_rng(42)
        fields = rng.random((10_000, 50))

        _, top_99 = estimate_colormap_range_from_subset(fields)
        _, top_50 = estimate_colormap_range_from_subset(fields, percentile=(1.0, 50.0))

        frame_peaks = fields.max(axis=1)
        assert top_50 == pytest.approx(np.median(frame_peaks))
        assert top_50 < top_99

    def test_n_samples_parameter(self):
        """Test that n_samples controls sampling."""
        from neurospatial.animation.core import estimate_colormap_range_from_subset

        rng = np.random.default_rng(42)
        fields = rng.random((100_000, 50))

        # Small sample should still work
        vmin, vmax = estimate_colormap_range_from_subset(fields, n_samples=100)

        assert vmin < vmax

    def test_works_with_memmap(self, tmp_path):
        """Test that function works with memory-mapped arrays."""
        from neurospatial.animation.core import estimate_colormap_range_from_subset

        # Create memmap
        mmap_path = tmp_path / "test.dat"
        fields = np.memmap(
            str(mmap_path), dtype=np.float64, mode="w+", shape=(1000, 50)
        )
        rng = np.random.default_rng(42)
        fields[:] = rng.random((1000, 50))
        fields.flush()

        vmin, vmax = estimate_colormap_range_from_subset(fields)

        assert isinstance(vmin, float)
        assert isinstance(vmax, float)
        assert vmin < vmax

    @pytest.mark.wallclock
    def test_fast_for_large_dataset(self):
        """Test that function completes quickly for large datasets."""
        import time

        from neurospatial.animation.core import estimate_colormap_range_from_subset

        rng = np.random.default_rng(42)
        fields = rng.random((1_000_000, 50))

        start = time.perf_counter()
        vmin, vmax = estimate_colormap_range_from_subset(fields)
        elapsed = time.perf_counter() - start

        # Should complete in under 0.5s
        assert elapsed < 0.5
        assert vmin < vmax


def test_show_regions_string_is_one_region_name():
    """``show_regions="goal"`` shows the goal, not regions named 'g', 'o', ..."""
    from neurospatial.animation._region_names import shown_region_names

    env = Environment.from_samples(
        np.random.default_rng(0).random((50, 2)) * 10, bin_size=2.0
    )
    regions = Regions()
    regions.add("goal", point=(5.0, 5.0))
    env = env.with_regions(regions)
    assert shown_region_names(env, "goal") == ["goal"]
    assert shown_region_names(env, True) == ["goal"]
    assert shown_region_names(env, False) == []


def test_lazy_reader_that_is_not_an_array_is_read_by_row(env):
    # An h5py dataset is indexable but not an ndarray. Building the scene must
    # not read the whole recording into memory.
    class Dataset:
        def __init__(self, n_rows):
            self.shape = (n_rows, env.n_bins)
            self.reads = []

        def __len__(self):
            return self.shape[0]

        def __getitem__(self, index):
            self.reads.append(index)
            return np.full(env.n_bins, float(index))

        def __iter__(self):
            msg = "the whole dataset was read"
            raise AssertionError(msg)

    data = Dataset(1_000)
    times = np.arange(1_000) / 10
    pytest.importorskip("ipywidgets")
    view = animate_fields(
        env, data, frame_times=times, backend="widget", vmin=0, vmax=1_000, dpi=20
    )
    view.seek(50.0)
    view.close()
    # The first shown row, the row at 50 s and at most 100 rows for the
    # colorbar, which marks sampled values beyond the given limits.
    assert {0, 500} <= set(data.reads)
    assert len(set(data.reads) - {0, 500}) <= 100


def test_iterator_fields_are_refused_with_a_fix(env):
    rows = (np.ones(env.n_bins) for _ in range(3))
    with pytest.raises(TypeError, match="indexable sequence of rows"):
        animate_fields(env, rows, frame_times=np.arange(3) / 10, backend="widget")


def test_napari_view_without_napari_says_how_to_install(env, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def without_napari(name, *args, **kwargs):
        if name == "napari" or name.startswith("napari."):
            msg = "No module named 'napari'"
            raise ModuleNotFoundError(msg)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_napari)
    with pytest.raises(ImportError, match=r"neurospatial\[animation\]"):
        animate_fields(
            env, _fields(env, 3), frame_times=np.arange(3) / 10, backend="napari"
        )
