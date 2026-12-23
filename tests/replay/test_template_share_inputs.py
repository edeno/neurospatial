"""One template's share of a joint decode, passed as rows, is not silently misread.

Where another template explains a time bin far better, the share underflows to
0, the value a time bin without spikes is given. The event here sweeps along
the track; in time bins 3 and 6 the other template's cells fire too.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from neurospatial import Environment
from neurospatial.decoding import decode_jointly
from neurospatial.replay import (
    ReplayMethod,
    detect_replay,
    replay_significance,
    weighted_correlation,
)

DT = 0.02
CONTESTED = [3, 6]


@pytest.fixture(scope="module")
def joint_event():
    """The environment, joint decode, spike counts and times of the event."""
    env = Environment.linear_track(
        endpoints=[[0.0, 0.0], [200.0, 0.0]], bin_size=10.0, units="cm"
    )
    centers = np.linspace(5.0, 195.0, 20)
    fields = 20.0 * np.exp(
        -0.5 * ((env.bin_centers[:, 0] - centers[:, None]) / 12.0) ** 2
    )
    silent = np.zeros_like(fields)
    models = {"A": np.vstack([fields, silent]), "B": np.vstack([silent, fields])}
    counts = np.zeros((10, 40), dtype=np.int64)
    # Fields are 10 cm apart, so the event covers 20 cm per time bin except in
    # the contested bins, whose one "A" spike is near the start of the track.
    counts[np.arange(10), 2 * np.arange(10)] = 2
    counts[CONTESTED] = 0
    counts[CONTESTED, CONTESTED] = 1
    counts[CONTESTED, 30] = 3
    times = np.arange(10) * DT
    return env, decode_jointly(env, counts, models, dt=DT, times=times), counts, times


def _method(**changes):
    fields = {
        "name": "share",
        "reference": "test",
        "score": weighted_correlation,
        "nulls": ("column_cycle",),
        "n_shuffles": 19,
    }
    return ReplayMethod(**{**fields, **changes})


def test_the_share_is_exactly_zero_in_time_bins_with_spikes(joint_event):
    """The premise: the bare share's rows sum to 0 or 1, so they look valid."""
    _, joint, counts, _ = joint_event
    sums = joint.joint("A").sum(axis=1)
    np.testing.assert_array_equal(np.flatnonzero(sums == 0), CONTESTED)
    np.testing.assert_allclose(np.delete(sums, CONTESTED), 1.0)
    assert np.all(counts.sum(axis=1) > 0)


def test_a_joint_decode_scores_every_time_bin(joint_event):
    """The score is Pearson's r over all ten rows, weighted by their mass."""
    env, joint, counts, times = joint_event
    rows = joint.conditional["A"].posterior
    t, x = np.meshgrid(times, env.bin_centers[:, 0], indexing="ij")
    covariance = np.cov(t.ravel(), x.ravel(), aweights=rows.ravel(), ddof=0)
    expected = covariance[0, 1] / np.sqrt(covariance[0, 0] * covariance[1, 1])
    result = detect_replay(
        env,
        joint,
        times,
        replay_method=_method(),
        spike_counts=counts,
        template="A",
        rng=0,
    )
    assert result.score == pytest.approx(expected)
    # Leaving the contested time bins out would give another score.
    kept = np.delete(np.arange(10), CONTESTED)
    assert (
        abs(result.score - weighted_correlation(env, rows[kept], times[kept]).score)
        > 0.05
    )


@pytest.mark.parametrize("summed", [False, True], ids=["per_cell", "summed"])
def test_a_bare_share_is_refused_when_the_counts_show_spikes(joint_event, summed):
    env, joint, counts, times = joint_event
    share = joint.joint("A")
    counts = counts.sum(axis=1) if summed else counts
    match = r"no mass in time bins with spikes \(rows \[3, 6\]\)[\s\S]*template=name"
    with pytest.raises(ValueError, match=match):
        detect_replay(
            env, share, times, replay_method=_method(), spike_counts=counts, rng=0
        )
    with pytest.raises(ValueError, match=match):
        replay_significance(
            env,
            share,
            times,
            score=weighted_correlation,
            nulls="column_cycle",
            spike_counts=counts,
            n_shuffles=19,
            rng=0,
        )


@pytest.mark.parametrize("nulls", [("column_cycle",), ()], ids=["tested", "screened"])
def test_rows_without_mass_or_counts_warn_once(joint_event, nulls):
    from neurospatial.replay import ReplayCriterion

    env, joint, _, times = joint_event
    method = _method(nulls=nulls, criteria=(ReplayCriterion("score", ">", 0.5),))
    with pytest.warns(UserWarning, match="2 of 10 posterior rows have no mass") as seen:
        detect_replay(env, joint.joint("A"), times, replay_method=method, rng=0)
    assert len(seen) == 1
    assert seen[0].filename == __file__


@pytest.mark.parametrize("empty_time_bins", ["keep", "drop", "zero"])
def test_a_silent_time_bin_without_mass_is_accepted(joint_event, empty_time_bins):
    """With counts that say so, a row of zeros is a time bin without spikes."""
    env, joint, counts, times = joint_event
    counts = counts.copy()
    counts[CONTESTED] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = detect_replay(
            env,
            joint.joint("A"),
            times,
            replay_method=_method(empty_time_bins=empty_time_bins),
            spike_counts=counts,
            rng=0,
        )
    assert result.score > 0.95


class TestPseudoEventsOfAShare:
    """Pseudo-event rows come from other events, without a template's probability."""

    @staticmethod
    def _test(joint_event, row_normalization):
        env, joint, _, times = joint_event
        return replay_significance(
            env,
            joint,
            times,
            score=weighted_correlation,
            score_options={"row_normalization": row_normalization},
            nulls="pseudo_event",
            pseudo_event_pool=joint.conditional["A"].posterior,
            template="A",
            n_shuffles=19,
            rng=0,
        )

    def test_refused_for_a_score_that_reads_the_probability(self, joint_event):
        with pytest.raises(ValueError, match="pseudo_event null cannot test"):
            self._test(joint_event, "none")

    def test_kept_for_a_score_of_the_posterior_given_the_template(self, joint_event):
        assert 0 < self._test(joint_event, "per_time_bin").p_value <= 1
