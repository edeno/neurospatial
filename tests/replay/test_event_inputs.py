"""Joint-decode shares, seeds and environments of the events a method tests."""

from __future__ import annotations

import dataclasses
import warnings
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
    """A share that underflows to 0 in every time bin has no weighted correlation."""

    def test_the_event_gets_no_verdict(self, track):
        env, rates = track
        counts = _sweep_counts()
        counts[:, 0] = 40  # every bin: impossible on the "in" maps
        times = DT * (np.arange(len(counts)) + 0.5)
        silent = rates.copy()
        silent[0] = 0.0
        maps = {"out": rates, "in": silent}
        joint = decode_jointly(env, counts, maps, dt=DT, times=times)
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
        assert np.isnan(result.score)
        assert not result.is_replay

    def test_a_shuffle_without_mass_scores_nan(self, joint_sweep):
        from neurospatial.replay.significance import _WeightedCorrelationScorer

        env, _maps, _counts, times, joint = joint_sweep
        share = joint.joint("out")
        scorer = _WeightedCorrelationScorer(env, share, times, row_normalization="none")
        scores = scorer.scores([share, np.zeros_like(share), share], 3)
        assert np.isnan(scores[1])
        assert scores[0] == scores[2] == pytest.approx(scorer.observe().score)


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


class TestSegmentingAShareWithoutMass:
    """A time bin where the template's share has no mass is an invalid bin."""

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
        assert not result.segments.trajectory_time_bins[UNDERFLOWED_ROWS].any()

    def test_segment_detection_shuffles_shares_alike(
        self, share_with_underflowed_rows, monkeypatch
    ):
        """Igata et al.'s segment test sees the share in the event and shuffles.

        Its peak threshold is relative to chance over both templates, so the
        shuffles are shares too, and their underflowed rows stay empty.
        """
        env, maps, counts, times, joint = share_with_underflowed_rows
        seen = []
        segment = replay_segments_module.replay_segments

        def recording_segments(env, posterior, times, **options):
            seen.append(np.array(posterior))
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
        assert result.segments.segments.tolist() == [[0, 8]]
        assert result.n_shuffles_used == 19
        # The event (before the test, in the test, and when segmented) and
        # each of its 19 place-field shuffles.
        assert len(seen) == 3 + 19
        share = np.asarray(joint.joint("A"))
        for posterior in (seen[0], seen[1], seen[-1]):
            np.testing.assert_array_equal(posterior, share)
        for posterior in seen:
            assert np.all(posterior[UNDERFLOWED_ROWS] == 0.0)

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


class TestShareRowsBesideTheConditional:
    @pytest.mark.parametrize(
        ("bad", "match"),
        [
            (1.2, "1 sum to more than 1"),
            (np.nan, "1 contain NaN or Inf"),
            (-0.1, "1 have negative entries"),
        ],
    )
    def test_a_bad_share_row_is_refused(self, track, bad, match):
        env, _rates = track
        given = np.eye(env.n_bins)[:4]
        share = 0.5 * given
        share[1, 1] = bad
        with pytest.raises(ValueError, match=match):
            _trajectory_metrics(
                env,
                share,
                DT * np.arange(4),
                spike_counts=None,
                metric=None,
                operation="trajectory_metrics()",
                given=given,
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


class TestSharesInReplaySignificance:
    """replay_significance given one template's share and template=."""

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
            np.asarray(joint.joint("out")),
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
            np.asarray(joint.joint("in")),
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

    def test_dividing_a_share_without_mass_in_a_spiking_bin_warns(
        self, joint_with_a_vanishing_template
    ):
        env, maps, counts, times, joint = joint_with_a_vanishing_template
        share = np.asarray(joint.joint("in"))
        common = {
            "score": weighted_correlation,
            "score_options": {"row_normalization": "per_time_bin"},
            "nulls": ("column_cycle",),
            "encoding_models": maps,
            "template": "in",
            "n_shuffles": 10,
            "rng": 0,
        }
        with pytest.warns(
            UserWarning, match="2 of 10 time bins with spikes have no mass"
        ):
            replay_significance(env, share, times, spike_counts=counts, **common)
        with pytest.warns(UserWarning, match=r"\(spike_counts not given\)"):
            replay_significance(env, share, times, **common)

    def test_a_share_without_mass_only_where_there_are_no_spikes_does_not_warn(
        self, joint_sweep
    ):
        env, maps, counts, times, joint = joint_sweep
        counts = counts.copy()
        counts[7] = 0
        share = np.array(joint.joint("out"))
        share[7] = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            replay_significance(
                env,
                share,
                times,
                score=weighted_correlation,
                score_options={"row_normalization": "per_time_bin"},
                nulls=("column_cycle",),
                spike_counts=counts,
                encoding_models=maps,
                template="out",
                n_shuffles=10,
                rng=0,
            )

    def test_decoding_the_conditional_again_does_not_warn(
        self, joint_with_a_vanishing_template
    ):
        env, maps, counts, times, joint = joint_with_a_vanishing_template
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            replay_significance(
                env,
                np.asarray(joint.joint("in")),
                times,
                score=weighted_correlation,
                score_options={"row_normalization": "per_time_bin"},
                nulls=("spike_train_circular",),
                spike_counts=counts,
                encoding_models=maps,
                dt=DT,
                template="in",
                n_shuffles=10,
                rng=0,
            )
