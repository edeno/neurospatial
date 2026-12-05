"""Joint-decode shares, seeds and environments of the events a method tests."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from neurospatial import Environment
from neurospatial.decoding import decode_jointly, decode_position, map_bin
from neurospatial.replay import (
    ReplayMethod,
    compare_replay_methods,
    detect_replay,
    detect_trajectory_radon,
    event_properties,
    fit_linear_trajectory,
    replay_segments,
    replay_significance,
    trajectory_metrics,
    weighted_correlation,
)
from neurospatial.replay import methods as replay_methods
from neurospatial.replay import segments as replay_segments_module
from neurospatial.replay.criteria import _trajectory_metrics
from neurospatial.replay.methods import (
    IGATA_2021,
    OLAFSDOTTIR_2017,
    PFEIFFER_FOSTER_2013,
    TIROLE_2022,
    WU_2017,
    ReplayCriterion,
)

DT = 0.02
N_CELLS = 20


@pytest.fixture(scope="module")
def track():
    env = Environment.linear_track(
        endpoints=[[0.0, 0.0], [100.0, 0.0]], bin_size=5.0, units="cm"
    )
    x = env.bin_centers[:, 0]
    centers = np.linspace(2.5, 97.5, N_CELLS)[:, None]
    rates = 0.5 + 20.0 * np.exp(-0.5 * ((x - centers) / 6.0) ** 2)
    return env, rates


def _sweep_counts(n_time=10):
    counts = np.zeros((n_time, N_CELLS), dtype=np.int64)
    for t in range(n_time):
        cell = int(t * N_CELLS / n_time)
        counts[t, cell] = 2
        counts[t, min(cell + 1, N_CELLS - 1)] = 1
    return counts


@pytest.fixture(scope="module")
def joint_sweep(track):
    """A sweep decoded jointly on two directions with the same maps."""
    env, rates = track
    counts = _sweep_counts()
    times = DT * (np.arange(len(counts)) + 0.5)
    maps = {"out": rates, "in": rates}
    joint = decode_jointly(env, counts, maps, dt=DT, times=times)
    return env, maps, counts, times, joint


class TestTemplateShares:
    """Scores that need rows summing to 1 see the posterior given the template."""

    def test_share_rows_do_not_sum_to_one(self, joint_sweep):
        *_, joint = joint_sweep
        np.testing.assert_allclose(joint.joint("out").sum(axis=1), 0.5)

    def test_a_regression_scores_the_conditional_posterior(self, joint_sweep):
        env, _maps, counts, times, joint = joint_sweep
        method = dataclasses.replace(WU_2017, n_shuffles=50)
        share = detect_replay(
            env,
            joint,
            times,
            replay_method=method,
            spike_counts=counts,
            template="out",
            rng=0,
        )
        alone = detect_replay(
            env,
            joint.conditional["out"].posterior,
            times,
            replay_method=method,
            spike_counts=counts,
            rng=0,
        )
        assert share.score == pytest.approx(alone.score)
        assert share.is_replay

    def test_a_null_that_decodes_again_conditions_its_shuffles(self, joint_sweep):
        """Every shuffled posterior is given the template: its rows sum to 1.

        The share's rows sum to 0.5 here, so a shuffle decoded as a share
        would be caught.
        """
        env, maps, counts, times, joint = joint_sweep
        row_sums = []

        def recording_radon(env, posterior, times):
            row_sums.append(np.sum(posterior, axis=1))
            return detect_trajectory_radon(
                env, posterior, times, **OLAFSDOTTIR_2017.score_options
            )

        method = dataclasses.replace(
            OLAFSDOTTIR_2017, n_shuffles=30, score=recording_radon, score_options={}
        )
        result = detect_replay(
            env,
            joint,
            times,
            replay_method=method,
            spike_counts=counts,
            encoding_models=maps,
            dt=DT,
            template="out",
            rng=0,
        )
        assert np.isfinite(result.p_value)
        assert len(row_sums) == 1 + 30  # the event and its shuffles
        np.testing.assert_allclose(np.array(row_sums), 1.0)


@pytest.fixture(scope="module")
def joint_with_a_vanishing_template(track):
    """A sweep whose "in" template is impossible in one time bin.

    Cell 0 is silent in the "in" maps and fires 40 spikes in bin 4, so the
    "in" template's probability there underflows to exactly 0: its share has
    no mass, while its conditional posterior is still a probability mass.
    """
    env, rates = track
    counts = _sweep_counts()
    counts[4, 0] = 40
    times = DT * (np.arange(len(counts)) + 0.5)
    silent = rates.copy()
    silent[0] = 0.0
    maps = {"out": rates, "in": silent}
    joint = decode_jointly(env, counts, maps, dt=DT, times=times)
    return env, maps, counts, times, joint


class TestVanishingTemplate:
    """A share that underflows to 0 is scored on the exact conditional posterior."""

    def test_the_share_row_is_empty_and_the_conditional_is_not(
        self, joint_with_a_vanishing_template
    ):
        *_, joint = joint_with_a_vanishing_template
        assert joint.joint("in")[4].sum() == 0.0
        np.testing.assert_allclose(joint.conditional["in"].posterior.sum(axis=1), 1.0)

    def test_posterior_nulls_score_the_conditional(
        self, joint_with_a_vanishing_template
    ):
        env, _maps, counts, times, joint = joint_with_a_vanishing_template
        method = dataclasses.replace(WU_2017, n_shuffles=50)
        share = detect_replay(
            env,
            joint,
            times,
            replay_method=method,
            spike_counts=counts,
            template="in",
            rng=0,
        )
        alone = detect_replay(
            env,
            joint.conditional["in"].posterior,
            times,
            replay_method=method,
            spike_counts=counts,
            rng=0,
        )
        assert share.score == pytest.approx(alone.score)
        assert share.p_value == alone.p_value

    def test_a_null_that_decodes_again_scores_the_conditional(
        self, joint_with_a_vanishing_template
    ):
        env, maps, counts, times, joint = joint_with_a_vanishing_template
        result = detect_replay(
            env,
            joint,
            times,
            replay_method=dataclasses.replace(OLAFSDOTTIR_2017, n_shuffles=30),
            spike_counts=counts,
            encoding_models=maps,
            dt=DT,
            template="in",
            rng=0,
        )
        expected = detect_trajectory_radon(
            env,
            joint.conditional["in"].posterior,
            times,
            **OLAFSDOTTIR_2017.score_options,
        )
        assert result.score == pytest.approx(expected.score)
        assert np.isfinite(result.p_value)

    def test_a_score_without_shuffles_scores_the_conditional(
        self, joint_with_a_vanishing_template
    ):
        env, _maps, _counts, times, joint = joint_with_a_vanishing_template
        method = ReplayMethod(
            name="fit_only",
            reference="test",
            score=fit_linear_trajectory,
            score_options={"method": "map"},
            criteria=(ReplayCriterion("score", ">", 0.5),),
        )
        share = detect_replay(env, joint, times, replay_method=method, template="in")
        alone = detect_replay(
            env, joint.conditional["in"].posterior, times, replay_method=method
        )
        assert share.score == pytest.approx(alone.score)

    def test_trajectory_quantities_read_positions_given_the_template(
        self, joint_with_a_vanishing_template
    ):
        env, maps, counts, times, joint = joint_with_a_vanishing_template
        method = dataclasses.replace(
            TIROLE_2022,
            n_shuffles=30,
            criteria=(ReplayCriterion("map_path_length", ">", 0.0),),
        )
        result = detect_replay(
            env,
            joint,
            times,
            replay_method=method,
            spike_counts=counts,
            encoding_models=maps,
            dt=DT,
            template="in",
            rng=0,
        )
        expected = trajectory_metrics(env, joint.conditional["in"].posterior, times)
        assert result.values["map_path_length > 0"] == pytest.approx(
            expected.map_path_length
        )


class TestTemplateWithoutMass:
    """A share that underflows to 0 in every time bin is weighed exactly.

    The weighted correlation with ``row_normalization="none"`` weighs each
    time bin by the template's probability. It does not change when every
    weight is multiplied by one number, so the share is weighed relative to
    its most probable time bin, which keeps mass where the share has none.
    """

    @pytest.fixture(scope="class")
    def underflowed(self, track):
        env, rates = track
        counts = _sweep_counts()
        counts[:, 0] = 40  # every bin: impossible on the "in" maps
        times = DT * (np.arange(len(counts)) + 0.5)
        silent = rates.copy()
        silent[0] = 0.0
        maps = {"out": rates, "in": silent}
        joint = decode_jointly(env, counts, maps, dt=DT, times=times)
        return env, maps, counts, times, joint

    def test_the_event_and_every_shuffle_are_scored(self, underflowed):
        env, maps, counts, times, joint = underflowed
        assert not joint.joint("in").any()
        result = detect_replay(
            env,
            joint,
            times,
            replay_method=dataclasses.replace(TIROLE_2022, n_shuffles=30),
            spike_counts=counts,
            encoding_models=maps,
            dt=DT,
            template="in",
            rng=0,
        )
        log_p = joint.log_template_probability[:, 1]
        weights = (
            np.asarray(joint.conditional["in"].posterior)
            * np.exp(log_p - log_p.max())[:, None]
        )
        expected = weighted_correlation(env, weights, times, row_normalization="none")
        assert result.score == pytest.approx(expected.score)
        assert result.n_shuffles_used == 30

    def test_zeroed_time_bins_do_not_set_the_weights_scale(self):
        """A zeroed time bin's probability cannot leave the others without mass.

        Template probability exp(-800) in the spiking bins and 0.5 in the
        bin without spikes: scaled by the zeroed bin, the others would
        underflow to 0.
        """
        from neurospatial.replay._inputs import _Share

        share = _Share(np.eye(4)[:3], np.array([-800.0, -801.0, np.log(0.5)]))
        weights = share.zeroed(np.array([False, False, True])).weights
        np.testing.assert_allclose(weights.sum(axis=1), [1.0, np.exp(-1.0), 0.0])

    def test_a_share_with_mass_scores_as_the_share(self, joint_sweep):
        """Weighing relative to the most probable time bin changes no score."""
        env, _maps, _counts, times, joint = joint_sweep
        result = replay_significance(
            env,
            joint,
            times,
            score=weighted_correlation,
            score_options={"row_normalization": "none"},
            nulls=("column_cycle",),
            template="out",
            n_shuffles=10,
            rng=0,
        )
        expected = weighted_correlation(
            env, joint.joint("out"), times, row_normalization="none"
        )
        assert result.observed.score == pytest.approx(expected.score, abs=1e-12)


def test_a_sampled_score_without_shuffles_follows_the_seed(track, monkeypatch):
    env, rates = track
    counts = _sweep_counts()
    times = DT * (np.arange(len(counts)) + 0.5)
    event = decode_position(env, counts, rates, dt=DT, times=times)
    method = ReplayMethod(
        name="sampled_fit",
        reference="test",
        score=fit_linear_trajectory,
        score_options={"method": "sample", "n_samples_per_time_bin": 20},
        criteria=(ReplayCriterion("score", ">", 0.5),),
    )
    scores = [
        detect_replay(env, event.posterior, times, replay_method=method, rng=seed).score
        for seed in (123, 123, 7)
    ]
    assert scores[0] == scores[1]
    assert scores[0] != scores[2]
    from neurospatial import _random

    first = compare_replay_methods(env, [event], replay_methods=[method], rng=None)
    # The recorded entropy, fed to the step every stream derives from.
    monkeypatch.setattr(_random, "_entropy", lambda rng: first.attrs["rng_entropy"])
    again = compare_replay_methods(env, [event], replay_methods=[method], rng=None)
    assert first["score"].iloc[0] == again["score"].iloc[0]


def test_compare_refuses_an_event_decoded_on_another_environment(track):
    env, rates = track
    small = Environment.linear_track(
        endpoints=[[0.0, 0.0], [10.0, 0.0]], bin_size=0.5, units="cm"
    )
    assert small.n_bins == env.n_bins
    counts = _sweep_counts()
    times = DT * (np.arange(len(counts)) + 0.5)
    event = decode_position(env, counts, rates, dt=DT, times=times)
    with pytest.raises(ValueError, match="decoded on an environment that differs"):
        compare_replay_methods(
            small, [event], replay_methods=[PFEIFFER_FOSTER_2013], rng=0
        )


# Presets that cut the event into segments before testing it.
SEGMENTING_PRESETS = (
    "CAREY_2019",
    "IGATA_2021",
    "MALLORY_2025",
    "PFEIFFER_FOSTER_2013",
    "PFEIFFER_FOSTER_2015",
    "WIDLOSKI_FOSTER_2022",
    "WIDLOSKI_FOSTER_2025",
)
# The time bins in which cell 0, silent on template "A", fires.
UNDERFLOWED_ROWS = [2, 4, 6]


@pytest.fixture(scope="module")
def share_with_underflowed_rows(track):
    """A sweep whose template "A" share has no mass in 3 of 8 time bins.

    Cell 0's rate is 0 everywhere on "A" and it fires 2 to 4 spikes in time
    bins 2, 4 and 6, so "A"'s probability there underflows to exactly 0.
    "B" has the same fields given to other cells.
    """
    env, rates = track
    a = rates.copy()
    a[0] = 0.0
    b = rates[np.random.default_rng(1).permutation(N_CELLS)].copy()
    counts = np.zeros((8, N_CELLS), dtype=np.int64)
    for t in range(8):
        counts[t, 3 + 2 * t] = 3
        counts[t, 4 + 2 * t] = 2
    for t, n_spikes in zip(UNDERFLOWED_ROWS, (2, 3, 4), strict=True):
        counts[t, 0] = n_spikes
    times = DT * (np.arange(8) + 0.5)
    maps = {"A": a, "B": b}
    joint = decode_jointly(env, counts, maps, dt=DT, times=times)
    return env, maps, counts, times, joint


class TestSegmentingAnUnderflowedShare:
    """A time bin where the template's share underflows to 0 is not on a trajectory.

    It has no position on the template, so it breaks segments as an invalid
    time bin does; elsewhere positions are read given the template.
    """

    def test_the_share_has_no_mass_in_three_time_bins(
        self, share_with_underflowed_rows
    ):
        *_, joint = share_with_underflowed_rows
        massless = np.flatnonzero(joint.joint("A").sum(axis=1) == 0)
        assert massless.tolist() == UNDERFLOWED_ROWS

    @pytest.mark.parametrize("name", SEGMENTING_PRESETS)
    def test_a_segmenting_preset_gives_a_verdict(
        self, share_with_underflowed_rows, name
    ):
        env, maps, counts, times, joint = share_with_underflowed_rows
        method = getattr(replay_methods, name)
        if method.nulls:
            method = dataclasses.replace(method, n_shuffles=19)
        result = detect_replay(
            env,
            joint,
            times,
            replay_method=method,
            spike_counts=counts,
            encoding_models=maps,
            dt=DT,
            template="A",
            rng=0,
        )
        assert result.error == ""
        assert result.segments is not None
        options = method.segmentation.resolved_options(
            env, n_decoded_bins=2 * env.n_bins
        )
        valid = replay_methods._valid_rows(method, counts, None)
        expected = replay_segments(
            env, joint, times, template="A", valid_time_bins=valid, **options
        )
        np.testing.assert_array_equal(result.segments.segments, expected.segments)
        assert not result.segments.trajectory_time_bins[UNDERFLOWED_ROWS].any()
        if options.get("min_peak_probability") is None:
            with_mass = (
                np.ones(len(times), dtype=bool) if valid is None else valid.copy()
            )
            with_mass[UNDERFLOWED_ROWS] = False
            alone = replay_segments(
                env,
                joint.conditional["A"].posterior,
                times,
                valid_time_bins=with_mass,
                **options,
            )
            np.testing.assert_array_equal(result.segments.segments, alone.segments)

    def test_segment_detection_reads_shares_in_the_event_and_shuffles(
        self, share_with_underflowed_rows, monkeypatch
    ):
        """Igata et al.'s segment test sees the share in the event and shuffles.

        Its peak threshold is relative to chance over both templates, so
        each shuffle decoded again is a share too, with the template's
        probability decoded again.
        """
        from neurospatial.replay._inputs import _Share

        env, maps, counts, times, joint = share_with_underflowed_rows
        seen = []
        segment = replay_segments_module.replay_segments

        def recording_segments(env, posterior, times, **options):
            seen.append(posterior)
            return segment(env, posterior, times, **options)

        monkeypatch.setattr(
            replay_segments_module, "replay_segments", recording_segments
        )
        result = detect_replay(
            env,
            joint,
            times,
            replay_method=dataclasses.replace(IGATA_2021, n_shuffles=19),
            spike_counts=counts,
            encoding_models=maps,
            dt=DT,
            template="A",
            rng=0,
        )
        assert result.n_shuffles_used == 19
        # The event (before the test, in the test, and when segmented) and
        # each of its 19 place-field shuffles.
        assert len(seen) == 3 + 19
        assert all(isinstance(posterior, _Share) for posterior in seen)
        share = _Share.of(joint, "A")
        for posterior in (seen[0], seen[1], seen[-1]):
            np.testing.assert_array_equal(posterior.conditional, share.conditional)
            np.testing.assert_array_equal(
                posterior.log_probability, share.log_probability
            )
        for posterior in seen[2:-1]:
            np.testing.assert_allclose(posterior.conditional.sum(axis=1), 1.0)
            assert not np.array_equal(posterior.log_probability, share.log_probability)
        assert not result.segments.trajectory_time_bins[UNDERFLOWED_ROWS].any()

    @pytest.mark.parametrize(
        "null", ["column_cycle", "time_bin_permutation", "time_bin_circular"]
    )
    def test_nulls_that_move_rows_shuffle_the_share(
        self, share_with_underflowed_rows, monkeypatch, null
    ):
        """Rows move with their template probability; a column cycle keeps it."""
        from neurospatial.replay._inputs import _Share

        env, _maps, counts, times, joint = share_with_underflowed_rows
        seen = []
        segment = replay_segments_module.replay_segments

        def recording_segments(env, posterior, times, **options):
            seen.append(posterior)
            return segment(env, posterior, times, **options)

        monkeypatch.setattr(
            replay_segments_module, "replay_segments", recording_segments
        )
        method = dataclasses.replace(IGATA_2021, nulls=(null,), n_shuffles=5)
        detect_replay(
            env, joint, times, replay_method=method, spike_counts=counts, template="A"
        )
        share = _Share.of(joint, "A")
        shuffles = seen[2:-1]
        assert len(shuffles) == 5
        for shuffled in shuffles:
            assert isinstance(shuffled, _Share)
            if null == "column_cycle":
                np.testing.assert_array_equal(
                    shuffled.log_probability, share.log_probability
                )
                assert not np.array_equal(shuffled.conditional, share.conditional)
            else:
                order = np.argsort(shuffled.log_probability, kind="stable")
                np.testing.assert_array_equal(
                    shuffled.log_probability[order],
                    np.sort(share.log_probability, kind="stable"),
                )
                rows = [
                    int(np.flatnonzero(share.log_probability == value)[0])
                    for value in shuffled.log_probability
                ]
                np.testing.assert_array_equal(
                    shuffled.conditional, share.conditional[rows]
                )

    def test_event_properties_read_positions_given_the_template(
        self, share_with_underflowed_rows
    ):
        env, _maps, counts, times, joint = share_with_underflowed_rows
        row = event_properties(
            env, [joint], spike_counts=[counts], template="A", dt=DT
        ).iloc[0]
        given = np.asarray(joint.conditional["A"].posterior)
        expected = trajectory_metrics(env, given, times)
        assert row["map_path_length"] == pytest.approx(expected.map_path_length)
        peaks = np.asarray(joint.joint("A"))[np.arange(8), map_bin(env, given)]
        assert row["mean_peak_probability"] == pytest.approx(peaks.mean())


def test_tested_quantities_read_positions_given_the_template(
    joint_with_a_vanishing_template,
):
    """Without a null that decodes again, a quantity reads the conditional."""
    env, _maps, _counts, times, joint = joint_with_a_vanishing_template
    method = ReplayMethod(
        name="spread_test",
        reference="test",
        score=None,
        nulls=("time_bin_permutation",),
        n_shuffles=20,
        tested_quantities={"mean_spread": "less"},
    )
    result = detect_replay(env, joint, times, replay_method=method, template="in")
    given = joint.conditional["in"].posterior
    expected = trajectory_metrics(env, given, times).mean_spread
    assert result.tested_values["mean_spread"] == pytest.approx(expected)


class TestBadConditionalRows:
    @pytest.mark.parametrize(
        ("bad", "match"),
        [
            (1.2, "1 do not sum to 1"),
            (np.nan, "1 contain NaN or Inf"),
            (-0.1, "1 have negative entries"),
        ],
    )
    def test_a_bad_row_given_the_template_is_refused(self, track, bad, match):
        from neurospatial.replay._inputs import _Share

        env, _rates = track
        given = np.eye(env.n_bins)[:4]
        given[1, 1] = bad
        with pytest.raises(ValueError, match=match):
            _trajectory_metrics(
                env,
                _Share(given, np.log(np.full(4, 0.5))),
                DT * np.arange(4),
                spike_counts=None,
                metric=None,
                operation="trajectory_metrics()",
            )


@pytest.fixture(scope="module")
def vanishing_template_with_a_silent_bin(track):
    """As joint_with_a_vanishing_template, with no spikes in time bin 7."""
    env, rates = track
    counts = _sweep_counts()
    counts[4, 0] = 40
    counts[7] = 0
    times = DT * (np.arange(len(counts)) + 0.5)
    silent = rates.copy()
    silent[0] = 0.0
    maps = {"out": rates, "in": silent}
    joint = decode_jointly(env, counts, maps, dt=DT, times=times)
    return env, maps, counts, times, joint


DECODING_NULLS = (
    "unit_identity",
    "spike_train_circular",
    "place_field_circular",
    "spike_time_uniform",
)


class TestJointDecodesInReplaySignificance:
    """replay_significance given a joint decode and template=."""

    @pytest.mark.parametrize("empty_time_bins", ["keep", "zero"])
    def test_shuffles_that_decode_again_are_given_the_template(
        self, joint_sweep, empty_time_bins
    ):
        """Each shuffle's rows sum to 1, or to 0 where zeroed for no spikes.

        The share's rows sum to 0.5, so a shuffle decoded as a share would
        be caught.
        """
        env, maps, counts, times, joint = joint_sweep
        counts = counts.copy()
        counts[7] = 0
        joint = decode_jointly(env, counts, maps, dt=DT, times=times)
        row_sums = []

        def recording(env, posterior, times):
            row_sums.append(np.sum(posterior, axis=1))
            return SimpleNamespace(score=float(posterior[:, : env.n_bins // 2].sum()))

        replay_significance(
            env,
            joint,
            times,
            score=recording,
            nulls=DECODING_NULLS,
            spike_counts=counts,
            encoding_models=maps,
            dt=DT,
            template="out",
            empty_time_bins=empty_time_bins,
            n_shuffles=10,
            rng=0,
        )
        assert len(row_sums) == 1 + 10 * len(DECODING_NULLS)
        sums = np.array(row_sums)
        if empty_time_bins == "keep":
            np.testing.assert_allclose(sums, 1.0)
        else:
            assert np.all(np.isclose(sums, 1.0) | (sums == 0.0))
            assert sums[0, 7] == 0.0  # the event's time bin without spikes

    def test_the_event_is_scored_given_the_template_with_empty_bins_zeroed(
        self, vanishing_template_with_a_silent_bin
    ):
        env, maps, counts, times, joint = vanishing_template_with_a_silent_bin
        assert joint.joint("in")[4].sum() == 0.0
        options = {"row_normalization": "per_time_bin"}
        result = replay_significance(
            env,
            joint,
            times,
            score=weighted_correlation,
            score_options=options,
            nulls=("spike_train_circular",),
            spike_counts=counts,
            encoding_models=maps,
            dt=DT,
            template="in",
            empty_time_bins="zero",
            n_shuffles=20,
            rng=0,
        )
        given = np.array(joint.conditional["in"].posterior)
        given[7] = 0.0
        expected = weighted_correlation(env, given, times, **options)
        assert result.observed.score == pytest.approx(expected.score)

    @pytest.mark.parametrize(
        "options",
        [{"row_normalization": "per_time_bin"}, {"row_normalization": "none"}],
    )
    def test_the_observed_score_does_not_depend_on_the_nulls(
        self, vanishing_template_with_a_silent_bin, options
    ):
        env, maps, counts, times, joint = vanishing_template_with_a_silent_bin
        common = {
            "score": weighted_correlation,
            "score_options": options,
            "spike_counts": counts,
            "template": "in",
            "empty_time_bins": "zero",
            "n_shuffles": 10,
            "rng": 0,
        }
        on_rows = replay_significance(env, joint, times, nulls="column_cycle", **common)
        decoding = replay_significance(
            env,
            joint,
            times,
            nulls="spike_train_circular",
            encoding_models=maps,
            dt=DT,
            **common,
        )
        assert on_rows.observed.score == decoding.observed.score

    def test_a_bare_share_or_template_without_a_joint_decode_is_refused(
        self, joint_with_a_vanishing_template
    ):
        env, _maps, _counts, times, joint = joint_with_a_vanishing_template
        with pytest.raises(ValueError, match="pass result itself with template=name"):
            replay_significance(env, joint.joint("out"), times, n_shuffles=10)
        with pytest.raises(ValueError, match="not a JointDecodingResult"):
            replay_significance(
                env, joint.conditional["out"].posterior, times, template="out"
            )
        with pytest.raises(ValueError, match="needs template= one of"):
            replay_significance(env, joint, times, n_shuffles=10)

    def test_a_mapping_of_environments_names_what_is_missing(self, track):
        """Each wrong input with one environment per template gets its own fix."""
        env, rates = track
        short = Environment.linear_track(
            endpoints=[[0.0, 50.0], [60.0, 50.0]], bin_size=5.0, units="cm"
        )
        envs = {"out": env, "in": short}
        maps = {"out": rates, "in": rates[:, : short.n_bins]}
        counts = _sweep_counts()
        times = DT * (np.arange(len(counts)) + 0.5)
        joint = decode_jointly(envs, counts, maps, dt=DT, times=times)
        decoding = {"encoding_models": maps, "spike_counts": counts, "dt": DT}
        for inputs in ({}, decoding):
            with pytest.raises(ValueError, match=r"one of \['out', 'in'\], got 'up'"):
                replay_significance(
                    envs, joint, times, template="up", n_shuffles=5, **inputs
                )
        with pytest.raises(ValueError, match=r"one of \['out', 'in'\], got None"):
            replay_significance(envs, joint, times, n_shuffles=5)
        with pytest.raises(ValueError, match="mapping of environments needs a joint"):
            replay_significance(
                envs, joint.conditional["out"].posterior, times, n_shuffles=5
            )
        with pytest.raises(ValueError, match="no environment for template 'in'"):
            replay_significance({"out": env}, joint, times, template="in", n_shuffles=5)
        result = replay_significance(
            envs, joint, times, template="in", nulls=("column_cycle",), n_shuffles=5
        )
        assert np.isfinite(result.p_value)
