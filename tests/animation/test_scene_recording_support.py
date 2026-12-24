"""Known field recording support survives scene construction and export sampling."""

import copy
import pickle
from dataclasses import FrozenInstanceError, dataclass, replace

import numpy as np
import pytest

from neurospatial import Environment
from neurospatial.animation import Animation, AnimationField
from neurospatial.animation._prepared import PreparedScene
from neurospatial.animation.overlays import PositionData
from neurospatial.decoding import DecodingResult


@pytest.fixture
def env():
    return Environment.from_grid_mask(
        np.ones((2, 2), dtype=bool), (np.arange(3.0), np.arange(3.0))
    )


@pytest.mark.parametrize(
    "options", [{}, {"max_gap": None}, {"max_gap": None, "epochs": (-1, 1)}]
)
def test_decoding_known_recording_gaps_survive_animation_options(env, options):
    result = DecodingResult(
        np.full((2, env.n_bins), 1 / env.n_bins),
        env,
        np.array([0.05, 0.25]),
        spike_window=np.array([[0.0, 0.1], [0.2, 0.3]]),
    )
    with pytest.warns(UserWarning, match="exact samples only"):
        scene = Animation.from_decoding(result, **options)
    with scene:
        field = scene.fields["posterior"]
        assert field.values is result.posterior
        np.testing.assert_array_equal(field.epochs, result.spike_window)
        np.testing.assert_array_equal(field.sample_valid, [True, True])
        np.testing.assert_array_equal(field.interval_valid, [False])
        np.testing.assert_array_equal(
            scene.sample_fields(0.05)["posterior"], result.posterior[0]
        )
        np.testing.assert_array_equal(
            scene.sample_fields(0.25)["posterior"], result.posterior[1]
        )
        assert np.isnan(scene.sample_fields(0.15)["posterior"]).all()
        # Holding is conservative: the whole source interval spans a pause.
        assert np.isnan(scene.sample_fields(0.075)["posterior"]).all()


def test_decoding_user_epochs_can_only_narrow_known_recording_support(env):
    result = DecodingResult(
        np.full((4, env.n_bins), 1 / env.n_bins),
        env,
        np.array([0, 0.1, 0.2, 0.3]),
        spike_window=np.array([[0, 0.15], [0.2, 0.4]]),
    )
    with Animation.from_decoding(result, max_gap=None, epochs=(0.05, 0.3)) as scene:
        np.testing.assert_array_equal(
            scene.fields["posterior"].epochs, [[0.05, 0.15], [0.2, 0.3]]
        )
        # The last row's own time is outside, but not all of its bin.
        np.testing.assert_array_equal(
            scene.fields["posterior"].sample_valid, [False, True, True, True]
        )
        assert np.isnan(scene.sample_fields(0)["posterior"]).all()
        assert np.isnan(scene.sample_fields(0.3)["posterior"]).all()
    with pytest.raises(
        ValueError, match=r"does not overlap.*known decoded time \(spike_window\)"
    ):
        Animation.from_decoding(result, epochs=(1, 2))


def test_decoding_gaps_between_decoded_windows_are_not_drawn(continuous_recording):
    from neurospatial.decoding import decode_session

    r = continuous_recording
    result = decode_session(
        r.env,
        [r.spike_times],
        r.times,
        r.positions,
        method="binned",
        dt=0.25,
        epochs=[[0.0, 50.0], [70.0, 120.0]],
    )
    # No spike_window was given: only the decoded time support knows the gap.
    assert result.spike_window is None
    with Animation.from_decoding(result) as scene:
        field = scene.fields["posterior"]
        np.testing.assert_array_equal(field.epochs, [[0.0, 50.0], [70.0, 120.0]])
        # The last bin before the gap and the first after it stay exact...
        last, first = np.searchsorted(result.times, [50.0, 70.0])
        np.testing.assert_array_equal(
            scene.sample_fields(result.times[last - 1])["posterior"],
            result.posterior[last - 1],
        )
        np.testing.assert_array_equal(
            scene.sample_fields(result.times[first])["posterior"],
            result.posterior[first],
        )
        # ...but nothing is held or drawn across the 20 s that were not decoded.
        for t in (50.0, 55.0, 60.0, 69.9):
            assert np.isnan(scene.sample_fields(t)["posterior"]).all(), t


def test_decoding_time_support_narrows_spike_window(env):
    result = DecodingResult(
        np.full((2, env.n_bins), 1 / env.n_bins),
        env,
        np.array([0.05, 0.25]),
        spike_window=np.array([[0.0, 0.4]]),
        time_support=np.array([[0.0, 0.1], [0.2, 0.3]]),
    )
    with Animation.from_decoding(result, max_gap=None) as scene:
        np.testing.assert_array_equal(
            scene.fields["posterior"].epochs, result.time_support
        )
        assert np.isnan(scene.sample_fields(0.15)["posterior"]).all()
        # Each window holds one bin, which fills it.
        assert np.isfinite(scene.sample_fields(0.075)["posterior"]).all()
        assert np.isfinite(scene.sample_fields(0.2)["posterior"]).all()


class TestDecodedRowsCoverTheirTimeBins:
    """The row shown at t is the one decoded from the spikes around t."""

    @staticmethod
    def shown(scene, times):
        """The row every view shows at each time; -1 for none."""
        field = scene.fields["posterior"]
        prepared = PreparedScene(scene)
        rows = []
        for time in times:
            index = field._sample_index(time)
            rows.append(-1 if index is None else index)
            expected = np.full(field.n_bins, np.nan) if index is None else field[index]
            np.testing.assert_array_equal(prepared.field_sample(field, time), expected)
        return np.array(rows)

    @staticmethod
    def decoded(recording, **options):
        from neurospatial.decoding import decode_session

        return decode_session(
            recording.env,
            [recording.spike_times],
            recording.times,
            recording.positions,
            method="binned",
            **options,
        )

    @pytest.mark.parametrize("dt", [0.25, 0.1])
    def test_contiguous_bins(self, continuous_recording, dt):
        result = self.decoded(continuous_recording, dt=dt, epochs=(10.0, 40.0))
        query = np.random.default_rng(0).uniform(result.times[0], result.times[-1], 500)
        with Animation.from_decoding(result) as scene:
            np.testing.assert_array_equal(
                self.shown(scene, query), np.floor((query - 10.0) / dt)
            )

    def test_bins_split_by_epochs(self, continuous_recording):
        """No bin is held into the pause, and none starts late after it."""
        epochs = np.array([[10.0, 20.0], [30.0, 40.1], [50.0, 50.2]])
        result = self.decoded(continuous_recording, dt=0.2, epochs=epochs)
        query = np.random.default_rng(1).uniform(result.times[0], result.times[-1], 900)
        expected = np.full(len(query), -1)
        first = 0
        for start, stop in epochs:
            count = int(np.floor((stop - start) / 0.2 + 1e-9))
            row = np.floor((query - start) / 0.2).astype(int)
            inside = (row >= 0) & (row < count)
            expected[inside] = first + row[inside]
            first += count
        assert first == len(result.times)
        with Animation.from_decoding(result) as scene:
            np.testing.assert_array_equal(self.shown(scene, query), expected)

    def test_overlapping_bins_show_the_nearest_center(self, continuous_recording):
        from neurospatial.decoding import bin_spikes_in_time, decode_position

        env = continuous_recording.env
        counts, centers = bin_spikes_in_time(
            [continuous_recording.spike_times], dt=0.2, step=0.05, epochs=(10.0, 12.0)
        )
        result = decode_position(
            env, counts, np.ones((1, env.n_bins)), dt=0.2, times=centers
        )
        query = np.linspace(result.times[0], result.times[-1], 333)
        nearest = np.abs(query[:, None] - result.times).argmin(axis=1)
        with Animation.from_decoding(result) as scene:
            np.testing.assert_array_equal(self.shown(scene, query), nearest)

    def test_a_missing_bin_stays_empty(self, env):
        """Bins of a known width, one of them dropped, without a time support."""
        result = DecodingResult(
            np.full((3, env.n_bins), 1 / env.n_bins),
            env,
            np.array([0.05, 0.15, 0.35]),
            dt=0.1,
        )
        with Animation.from_decoding(result) as scene:
            assert self.shown(
                scene, [0.05, 0.09, 0.11, 0.19, 0.21, 0.29, 0.31]
            ).tolist() == [0, 0, 1, 1, -1, -1, 2]

    def test_a_result_with_times_only_uses_their_spacing(self, env):
        """Rows 0.1 s apart, a 2 s pause and a lone row, longer than max_gap."""
        times = np.array([0.05, 0.15, 0.25, 2.25, 2.35, 9.0])
        result = DecodingResult(np.full((6, env.n_bins), 1 / env.n_bins), env, times)
        query = [0.09, 0.11, 0.29, 0.31, 2.19, 2.21, 2.31, 2.39, 2.41, 8.99, 9.0]
        with Animation.from_decoding(result) as scene:
            assert self.shown(scene, query).tolist() == [
                0,
                1,
                2,
                -1,
                -1,
                3,
                4,
                4,
                -1,
                -1,
                5,
            ]
        breaks = np.array([False, True, False, False, False, False])
        with Animation.from_decoding(result, break_before=breaks) as scene:
            # Row 0 has no neighbor to give its width.
            assert self.shown(scene, [0.05, 0.09, 0.11]).tolist() == [0, -1, 1]

    def test_windows_without_a_width_are_not_filled_across_a_pause(self, env):
        """Two runs of rows in one decoded window, and lone rows in others."""
        times = np.array([0.05, 0.15, 0.25, 60.05, 60.15, 61.1, 70.5])
        support = [[0.0, 60.2], [61.0, 61.2], [70.0, 75.0]]
        result = DecodingResult(
            np.full((7, env.n_bins), 1 / env.n_bins), env, times, time_support=support
        )
        query = [0.06, 0.29, 0.31, 30.0, 59.99, 60.01, 60.19, 61.05, 61.19]
        query += [70.4, 70.5]
        with Animation.from_decoding(result) as scene:
            assert self.shown(scene, query).tolist() == [
                0,
                2,
                -1,
                -1,
                -1,
                3,
                4,
                5,
                5,
                -1,
                6,
            ]
        # Every row until the next, and a lone one over its whole window.
        with Animation.from_decoding(result, max_gap=None) as scene:
            assert self.shown(scene, query).tolist() == [
                0,
                2,
                2,
                2,
                3,
                3,
                4,
                5,
                5,
                6,
                6,
            ]
        breaks = np.arange(7) == 1
        with Animation.from_decoding(result, break_before=breaks) as scene:
            assert self.shown(scene, [0.05, 0.09, 0.11]).tolist() == [0, -1, 1]

    def test_the_track_panel_draws_the_same_bins(self, continuous_recording):
        times = np.r_[10.1 + 0.2 * np.arange(5), 12.1]
        result = DecodingResult(
            np.full((6, 2), 0.5),
            Environment.from_grid_mask(np.ones(2, dtype=bool), (np.arange(3.0),)),
            times,
            dt=0.2,
            time_support=[[10.0, 11.0], [12.0, 12.2]],
        )
        with Animation.from_decoding(result, window_seconds=6.0) as scene:
            field = scene.fields["posterior"]
            window = PreparedScene(scene).track_window(field, 11.0)
        edges = np.column_stack([window.time_edges[:-1], window.time_edges[1:]])
        starts = np.r_[10.0 + 0.2 * np.arange(5), 12.0]
        np.testing.assert_allclose(
            edges[window.observed], np.column_stack([starts, starts + 0.2])
        )
        # The pause between the two windows is one empty column.
        np.testing.assert_allclose(edges[~window.observed], [[11.0, 12.0]])


class TestFieldTimeBins:
    VALUES = np.arange(3.0)[:, None]
    TIMES = np.array([1.0, 2.0, 4.0])

    def test_each_row_is_shown_over_its_bin_inside_the_epochs(self):
        field = AnimationField(
            self.VALUES,
            self.TIMES,
            time_bins=[[0.5, 1.5], [1.5, 3.0], [4.0, 4.0]],
            epochs=[[1.0, 2.0], [2.5, 5.0]],
        )
        for time, row in [
            (0.9, np.nan),  # in the bin, outside the epochs
            (1.0, 0),
            (1.49, 0),
            (1.5, 1),
            (2.0, np.nan),
            (2.5, 1),
            (3.0, np.nan),
            (3.99, np.nan),
            (4.0, 2),
            (4.01, np.nan),
        ]:
            np.testing.assert_array_equal(field.sample(time), [row], err_msg=str(time))
        assert field.sample_valid.all()

    @pytest.mark.parametrize("origin", [0.0, 1.7e9])
    def test_edges_off_by_roundoff_meet(self, origin):
        times = origin + 0.05 + 0.1 * np.arange(200)
        bins = np.column_stack([times - 0.05, times + 0.05])
        assert (bins[1:, 0] != bins[:-1, 1]).any()
        field = AnimationField(np.zeros((200, 1)), times, time_bins=bins)
        assert field.interval_valid.all()

    @pytest.mark.parametrize("wide_bins", [False, True])
    def test_single_precision_times_give_bins_that_meet(self, wide_bins):
        times = np.float32(3000 + 0.0125) + np.arange(200, dtype=np.float32) * 0.025
        times = times.astype(np.float32)
        centers = times.astype(np.float64) if wide_bins else times
        bins = np.column_stack([centers - 0.0125, centers + 0.0125])
        assert bins.dtype == (np.float64 if wide_bins else np.float32)
        field = AnimationField(np.zeros((200, 1)), times, time_bins=bins)
        assert field.interval_valid.all()

    def test_overlapping_bins_are_refused_with_the_overlap(self):
        """Bins 0.2 s wide every 0.05 s, as a decode with a short step has."""
        times = 1.7e9 + 0.05 * np.arange(20)
        bins = np.column_stack([times - 0.1, times + 0.1])
        with pytest.raises(ValueError, match=r"starts 0\.15 s before") as error:
            AnimationField(np.zeros((20, 1)), times, time_bins=bins)
        assert "19 bin(s)" in str(error.value)
        assert "meet halfway" in str(error.value)

    def test_the_bins_can_be_read_and_kept_in_a_changed_field(self):
        bins = np.array([[0.5, 1.5], [1.5, 3.0], [4.0, 4.0]])
        field = AnimationField(self.VALUES, self.TIMES, time_bins=bins)
        np.testing.assert_array_equal(field.time_bins, bins)
        assert not field.time_bins.flags.writeable
        changed = replace(field, vmax=5.0)
        np.testing.assert_array_equal(changed.time_bins, bins)
        for time in (0.6, 1.49, 2.9, 3.5, 4.0):
            np.testing.assert_array_equal(changed.sample(time), field.sample(time))
        assert AnimationField(self.VALUES, self.TIMES, max_gap=None).time_bins is None

    def test_epochs_that_exclude_every_bin_show_nothing(self):
        field = AnimationField(
            self.VALUES,
            self.TIMES,
            time_bins=[[1, 1.5], [2, 2.5], [4, 5]],
            epochs=(1.6, 1.9),
        )
        assert np.isnan(field.sample(1.0)).all()
        assert not field.sample_valid.any()

    @pytest.mark.parametrize(
        ("bins", "match"),
        [
            ([[0, 1], [1, 2]], r"shape \(2, 2\), expected \(3, 2\)"),
            ([[0, 1], [1, 2], [3, np.inf]], "not finite"),
            ([[0, 1], [3, 2], [3, 5]], "bin 1.*stops 1 s before it starts"),
            (
                [[0, 2], [1, 3], [3, 5]],
                "bin 1.*starts 1 s before the bin before it stops",
            ),
            ([[0, 1], [1, 2], [2, 3]], "bin 2.*misses its own time by 1 s"),
        ],
    )
    def test_bins_that_do_not_fit_the_rows_are_refused(self, bins, match):
        with pytest.raises(ValueError, match=match):
            AnimationField(self.VALUES, self.TIMES, time_bins=bins)

    @pytest.mark.parametrize(
        "operation", [copy.copy, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))]
    )
    def test_copies_keep_the_bins(self, operation):
        field = AnimationField(
            self.VALUES, self.TIMES, time_bins=[[0, 1.5], [1.5, 3], [3, 5]]
        )
        assert operation(field).sample(1.6) == [1.0]


def test_field_half_open_epochs_gate_exact_samples_and_held_intervals():
    times = np.array([-0.1, 0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3])
    values = np.arange(len(times), dtype=float)[:, None]
    field = AnimationField(values, times, max_gap=None, epochs=[[0, 0.1], [0.2, 0.3]])
    np.testing.assert_array_equal(
        field.sample_valid, [False, True, True, False, False, True, True, False]
    )
    for query in [-0.1, -0.05, 0.1, 0.15, 0.175, 0.3]:
        assert np.isnan(field.sample(query)).all()
    for query, value in [
        (0, 1),
        (0.025, 1),
        (0.05, 2),
        (0.075, 2),
        (0.2, 5),
        (0.225, 5),
        (0.275, 6),
    ]:
        np.testing.assert_array_equal(field.sample(query), [value])


@pytest.mark.parametrize(
    "operation", [copy.copy, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))]
)
def test_epochs_owned_immutable_after_copy_and_pickle(operation):
    windows = np.array([[0.0, 0.1], [0.2, 0.3]])
    with pytest.warns(UserWarning, match="exact samples only"):
        field = AnimationField(np.array([[1.0], [2.0]]), [0.05, 0.25], epochs=windows)
    restored = operation(field)
    windows[0, 1] = 99
    np.testing.assert_array_equal(restored.epochs, [[0, 0.1], [0.2, 0.3]])
    with pytest.raises(FrozenInstanceError):
        restored.epochs = np.array([[0, 99]])
    with pytest.raises(ValueError, match="read-only"):
        restored.epochs[0, 1] = 99
    assert np.isnan(restored.sample(0.15)).all()


@pytest.mark.parametrize("windows", [[], [(0, 0)], [(1, 0)], [(0, np.inf)]])
def test_invalid_field_epochs_use_canonical_validation(windows):
    with pytest.raises(ValueError, match="epochs"):
        AnimationField(np.array([[1.0], [2.0]]), [0, 0.1], epochs=windows)


def test_field_scales_ignore_samples_outside_known_support():
    field = AnimationField(
        np.array([[-1e9], [1.0], [3.0], [1e9]]), [-0.1, 0, 0.1, 0.2], epochs=(0, 0.2)
    )
    assert field.color_limits()[0] >= 1
    assert field.color_limits()[1] <= 3
    from neurospatial.animation._prepared import field_scale

    assert field_scale(field, "rate", see_through=True).opaque_from == 2


@dataclass(frozen=True)
class FrozenPosition:
    times: np.ndarray
    data: PositionData
    calls: list
    interp: str = "linear"

    def convert_to_data(self, frame_times, n_frames, env):
        self.calls.append(np.array(frame_times, copy=True))
        return self.data


class ReadonlyPosition:
    def __init__(self, times, data):
        self._times = times
        self._data = data
        self.calls = []

    @property
    def times(self):
        return self._times

    @property
    def interp(self):
        return "linear"

    def convert_to_data(self, frame_times, n_frames, env):
        self.calls.append(np.array(frame_times, copy=True))
        return self._data


@pytest.mark.parametrize("adapter_type", [FrozenPosition, ReadonlyPosition])
def test_scene_accepts_readonly_adapters_and_owns_prepared_metadata(env, adapter_type):
    times = np.array([10.0, 10.1, 10.2])
    data = PositionData(
        np.array([[0.2, 0.2], [0.5, 0.5], [0.8, 0.8]]), "red", 5, None, times=times
    )
    if adapter_type is FrozenPosition:
        adapter = FrozenPosition(times, data, [])
    else:
        adapter = ReadonlyPosition(times, data)
    with Animation(
        env, np.ones((2, env.n_bins)), frame_times=[10, 10.2], overlays=[adapter]
    ) as scene:
        # The adapter is called once, on the scene clock.
        assert len(adapter.calls) == 1
        np.testing.assert_array_equal(adapter.calls[0], [10, 10.2])
        # Mutation of the adapter or the data it returned cannot alter the scene.
        times[:] = -1
        data.data[:] = 99
        data.color = "blue"
        owned = scene._overlay_data.positions[0]
        np.testing.assert_array_equal(owned.times, [10, 10.1, 10.2])
        np.testing.assert_allclose(owned.data, [[0.2, 0.2], [0.5, 0.5], [0.8, 0.8]])
        assert owned.color == "red"
        scene.overlay_data([10.05, 10.15])
        assert len(adapter.calls) == 1


@pytest.mark.parametrize("order", [None, [1, 0]])
def test_builtin_raster_snapshot_preserves_mixed_public_ids_and_rate_identity(
    env, order
):
    from neurospatial.animation import SpikeRasterOverlay
    from neurospatial.encoding.spatial import SpatialRatesResult

    labels = np.empty(3, dtype=object)
    labels[:] = [1, "1", "b"]
    rates = SpatialRatesResult(
        np.vstack([np.full(env.n_bins, value) for value in [10.0, 99.0, 20.0]]),
        np.ones(env.n_bins),
        env,
        "binned",
        2.0,
        unit_ids=labels,
    )
    raster = SpikeRasterOverlay(
        [np.array([0.0]), np.array([0.1])],
        unit_ids=[1, "b"],
        rates=rates,
        order=order,
    )
    with Animation(
        env, np.ones((2, env.n_bins)), frame_times=[0.0, 0.1], overlays=[raster]
    ) as scene:
        public = scene.overlays[0].unit_ids
        assert public.tolist() == [1, "b"]
        assert isinstance(public[0], int)
        assert isinstance(public[1], str)
        assert not public.flags.writeable
        prepared = scene.overlay_data().spike_rasters[0]
        expected_ids, expected_rates = (
            ([1, "b"], [10, 20]) if order is None else (["b", 1], [20, 10])
        )
        assert prepared.unit_ids.tolist() == expected_ids
        np.testing.assert_array_equal(prepared.rates[:, 0], expected_rates)


@pytest.mark.parametrize(
    ("labels", "expected_kind"), [([1, 2], "i"), (["a", "b"], "U")]
)
def test_builtin_raster_snapshot_keeps_homogeneous_public_id_dtype(
    env, labels, expected_kind
):
    from neurospatial.animation import SpikeRasterOverlay

    raster = SpikeRasterOverlay([np.array([0.0]), np.array([0.1])], unit_ids=labels)
    with Animation(
        env, np.ones((2, env.n_bins)), frame_times=[0.0, 0.1], overlays=[raster]
    ) as scene:
        assert scene.overlays[0].unit_ids.dtype.kind == expected_kind
        assert scene.overlays[0].unit_ids.tolist() == labels
