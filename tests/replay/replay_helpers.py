"""Posteriors shared by the replay tests."""

from __future__ import annotations

import dataclasses

import numpy as np
from calibration_helpers import (
    assert_rejections_at_rate,
    monte_carlo_rejection_rate,
)

# Replay tests import the shared interval from here.
from calibration_helpers import null_rejection_interval as null_rejection_interval


def wrapped_bump(env, centers, sigma):
    """Posterior rows of a Gaussian bump wrapped around the track's ends."""
    position = env.bin_centers[:, 0]
    length = float(env.dimension_ranges[0][1] - env.dimension_ranges[0][0])
    distance = (position[None, :] - np.asarray(centers)[:, None] + length / 2) % length
    rows = np.exp(-0.5 * ((distance - length / 2) / sigma) ** 2)
    return rows / rows.sum(axis=1, keepdims=True)


def sweeps_and_jumps(track, dt=0.02):
    """Twelve simulated events, sweeps and random jumps, decoded in ``dt`` bins.

    Returns the rate maps (20 cells), the spike trains, the event intervals,
    and the decoded events and their spike counts.
    """
    from neurospatial.replay import decode_intervals
    from neurospatial.simulation import simulate_replay_event

    x = track.bin_centers[:, 0]
    rates = 0.5 + 25.0 * np.exp(
        -0.5 * ((x - np.linspace(0.0, 100.0, 20)[:, None]) / 8.0) ** 2
    )
    trains = [[] for _ in range(20)]
    intervals = []
    for index in range(12):
        kind = "sweep" if index % 2 else "random"
        extra = {"speed": 400.0} if kind == "sweep" else {}
        event = simulate_replay_event(
            track, rates, kind=kind, rate_gain=3.0, rng=index, **extra
        )
        start = 2.0 * index
        for cell, train in enumerate(event.spike_times):
            trains[cell].append(np.asarray(train) + start)
        intervals.append((start, start + event.duration))
    trains = [np.concatenate(parts) for parts in trains]
    intervals = np.asarray(intervals)
    events, counts = decode_intervals(track, trains, intervals, rates, dt=dt)
    return rates, trains, intervals, events, counts


def template_stream(seed, name):
    """The random stream one template draws from: the seed and its name.

    A call's streams derive from ``np.random.SeedSequence(entropy)``, where
    ``entropy`` is the first draw of ``np.random.default_rng(seed)``.
    """
    import zlib

    entropy = int(np.random.default_rng(seed).integers(2**63))
    return np.random.default_rng(
        np.random.SeedSequence(entropy, spawn_key=(zlib.crc32(name.encode()),))
    )


NULL_LEVELS = (0.1, 0.2, 0.5)
"""Levels at which an exact shuffle test's null p-values are counted.

A count at a nominal 4% (alpha = 0.05 with 99 shuffles) has little power:
150 events detect a true rate of 11.2% with 80% power, 2.8 times the
nominal, and 1000 events one of 6.4%, 1.6 times. An inflated null gives too
many small p-values at every level, and the same events see a smaller ratio
at a larger level: 2.0 times at 0.1, 1.6 at 0.2 and 1.3 at 0.5 with 150
events; 1.4, 1.2 and 1.1 with 1000.
"""


@dataclasses.dataclass(frozen=True)
class NullVerdicts:
    """A recipe's verdicts and p-values on events without replay.

    ``replay`` and ``p_values`` hold the verdict and the p-value of each
    event that passes every criterion. ``below(level)`` marks the p-values
    under ``level``; an exact shuffle test puts a share
    ``exact_rate(level)`` of them there, and calls a share
    ``replay_rate(alpha)`` replay, counting shuffles (``p_count``) and
    comparing with alpha (``p_comparison``) as the recipe does.
    """

    replay: np.ndarray
    p_values: np.ndarray
    n_shuffles: int
    p_count: str = "(k+1)/(n+1)"
    p_comparison: str = "<"

    def below(self, level):
        return self.p_values < level

    def exact_rate(self, level):
        return monte_carlo_rejection_rate(self.n_shuffles, level, p_count=self.p_count)

    def replay_rate(self, alpha):
        return monte_carlo_rejection_rate(
            self.n_shuffles,
            alpha,
            strict=self.p_comparison == "<",
            p_count=self.p_count,
        )


def null_verdicts(
    p_values,
    is_replay,
    eligible,
    *,
    n_shuffles,
    min_eligible,
    p_count="(k+1)/(n+1)",
    p_comparison="<",
):
    """Collect a recipe's p-values and verdicts on null events.

    ``eligible`` marks the events that pass every criterion. At least
    ``min_eligible`` of them must, and each of those must have a finite
    p-value: a recipe that scores no event has no verdict to count, and no
    rejection among no events lies inside every interval.

    A broken result raises ``ValueError``: too few eligible events, an
    eligible event without a p-value, or a replay verdict for an event that
    fails a criterion. It is not an ``AssertionError``, so it does not count
    as the failed rate assertion of a test marked
    ``xfail(raises=AssertionError)``.
    """
    p_values = np.asarray(p_values, dtype=float)
    is_replay = np.asarray(is_replay, dtype=bool)
    eligible = np.asarray(eligible, dtype=bool)
    n_eligible = int(eligible.sum())
    n_undefined = int(np.sum(~np.isfinite(p_values[eligible])))
    if np.any(is_replay & ~eligible):
        msg = "replay verdict for an event that fails a criterion"
    elif n_eligible < min_eligible:
        msg = (
            f"{n_eligible} of {eligible.size} null events pass every criterion; "
            f"at least {min_eligible} expected"
        )
    elif n_undefined:
        msg = f"{n_undefined} of {n_eligible} eligible null events have no p-value"
    else:
        return NullVerdicts(
            replay=is_replay[eligible],
            p_values=p_values[eligible],
            n_shuffles=n_shuffles,
            p_count=p_count,
            p_comparison=p_comparison,
        )
    raise ValueError(msg)


def assert_null_verdicts_at_alpha(
    p_values,
    is_replay,
    eligible,
    *,
    alpha,
    n_shuffles,
    min_eligible,
    conservative=False,
    levels=NULL_LEVELS,
    p_count="(k+1)/(n+1)",
    p_comparison="<",
):
    """Check a recipe's verdicts on null events against its alpha.

    ``eligible`` marks the events that pass every criterion; only those can
    be replay, and each is replay with probability
    ``monte_carlo_rejection_rate(n_shuffles, alpha)`` if the shuffle test is
    exact. The count of replay verdicts must fall inside the central 99%
    binomial interval. So must the count of eligible events with
    ``p < level`` for each of ``levels``: a null that never rejects fails
    even when a small alpha puts the interval's low end at 0, and the larger
    levels see a smaller inflation than alpha does with the same events
    (``NULL_LEVELS``).
    A ``conservative`` test, such as the largest of several p-values, is
    checked against the high end at alpha only.

    At least ``min_eligible`` events must be eligible, each with a finite
    p-value (see ``null_verdicts``). ``p_count`` and ``p_comparison`` are the
    recipe's.
    """
    verdicts = null_verdicts(
        p_values,
        is_replay,
        eligible,
        n_shuffles=n_shuffles,
        min_eligible=min_eligible,
        p_count=p_count,
        p_comparison=p_comparison,
    )
    assert_rejections_at_rate(
        verdicts.replay, verdicts.replay_rate(alpha), conservative=conservative
    )
    if not conservative:
        for level in levels:
            assert_rejections_at_rate(verdicts.below(level), verdicts.exact_rate(level))
