"""The line search of Ólafsdóttir et al. (2016)'s Supplementary Software.

``lineTraj_decode.m`` pads the posterior with zeros beyond the track
(``off_track="zero"``), drops lines whose centre is on the track for fewer
than a third of the time bins (``min_on_track_fraction=1/3``), and works on a
posterior whose time bins without spikes are 0 (``zero_rows="zero"``).
``OLAFSDOTTIR_2016`` puts them together.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neurospatial import Environment
from neurospatial.replay import detect_trajectory_radon
from neurospatial.replay.methods import OLAFSDOTTIR_2016

DT = 0.01
OPTIONS = {"off_track": "zero", "min_on_track_fraction": 1 / 3, "zero_rows": "zero"}


@pytest.fixture(scope="module")
def track():
    """A 40 cm track in 2 cm bins, from 0 to 40 cm."""
    return Environment.linear_track(
        endpoints=[[0.0, 0.0], [40.0, 0.0]], bin_size=2.0, units="cm"
    )


@pytest.fixture(scope="module")
def event(track):
    """Seven time bins of random posterior; the third and fifth without spikes."""
    posterior = np.random.default_rng(4).random((7, track.n_bins)) ** 4
    posterior /= posterior.sum(axis=1, keepdims=True)
    posterior[[2, 4]] = 0.0
    return posterior, np.arange(7) * DT


def _by_hand(track, posterior, times, speed, start, band, min_on_track_fraction):
    """The code's score of one line, written out: zero beyond the track.

    Mass within ``band`` of the line at each time bin, posterior mass spread
    evenly within each 2 cm bin; nothing where the line is off the track; the
    mean over every time bin; NaN for a line on the track for too few.
    """
    edges = np.linspace(0.0, 40.0, track.n_bins + 1)
    order = np.argsort(track.bin_centers[:, 0])
    total = 0.0
    on_track = 0
    for row, t in zip(posterior[:, order], times - times[0], strict=True):
        centre = start + speed * t
        if not 0.0 <= centre <= 40.0:
            continue
        on_track += 1
        low, high = centre - band, centre + band
        overlap = np.clip(
            np.minimum(edges[1:], high) - np.maximum(edges[:-1], low), 0, None
        )
        total += np.sum(row * overlap / 2.0)
    if on_track < min_on_track_fraction * len(times) - 1e-9:
        return np.nan
    return total / len(times)


def test_every_line_scores_as_written_out(track, event):
    posterior, times = event
    result = detect_trajectory_radon(
        track, posterior, times, band=6.0, max_speed=2000.0, **OPTIONS
    )
    expected = np.array(
        [
            [
                _by_hand(track, posterior, times, speed, start, 6.0, 1 / 3)
                for start in result.sinogram_start_positions
            ]
            for speed in result.sinogram_speeds
        ]
    )
    # Lines on the track in fewer than 7 / 3 time bins are not searched.
    assert np.isnan(expected).any()
    assert_allclose(result.sinogram, expected, atol=1e-9, equal_nan=True)


def test_a_line_on_the_track_for_under_a_third_of_the_time_bins_is_not_searched(
    track,
):
    # 2000 cm/s from 30 cm: on the track at 30, then 50 cm and beyond, so in
    # 1 of 7 time bins. The posterior sits there, so with every line searched
    # this short line would hold the event's only mass.
    posterior = np.zeros((7, track.n_bins))
    posterior[:, np.argmin(np.abs(track.bin_centers[:, 0] - 31.0))] = 1.0
    times = np.arange(7) * DT
    every = detect_trajectory_radon(
        track, posterior, times, band=4.0, max_speed=2000.0, off_track="zero"
    )
    third = detect_trajectory_radon(
        track, posterior, times, band=4.0, max_speed=2000.0, **OPTIONS
    )
    speed = np.argmin(np.abs(every.sinogram_speeds - 2000.0))
    start = np.argmin(np.abs(every.sinogram_start_positions - 30.0))
    assert every.sinogram[speed, start] > 0
    assert np.isnan(third.sinogram[speed, start])


def test_off_the_track_holds_nothing_where_davidson_gives_the_median(track, event):
    posterior, times = event
    options = {"band": 6.0, "max_speed": 2000.0, "zero_rows": "zero"}
    zero = detect_trajectory_radon(track, posterior, times, off_track="zero", **options)
    median = detect_trajectory_radon(track, posterior, times, **options)
    # Lines on the track at every time bin score alike; the others score
    # less with nothing off the track.
    searched = np.isfinite(median.sinogram)
    assert np.all(zero.sinogram[searched] <= median.sinogram[searched] + 1e-12)
    assert np.any(zero.sinogram[searched] < median.sinogram[searched] - 1e-6)


def test_rows_without_spikes_rank_lines_as_dropping_them(track, event):
    """With zero_rows="zero" the score is the dropped rows' times 5 / 7."""
    posterior, times = event
    kept = posterior.sum(axis=1) > 0
    options = {"band": 6.0, "max_speed": 2000.0, "off_track": "zero"}
    zero = detect_trajectory_radon(track, posterior, times, zero_rows="zero", **options)
    dropped = detect_trajectory_radon(track, posterior[kept], times[kept], **options)
    assert_allclose(zero.sinogram, dropped.sinogram * kept.mean(), atol=1e-9)
    assert (zero.speed, zero.start_position) == (dropped.speed, dropped.start_position)


@pytest.mark.parametrize("value", [-0.1, 1.5, np.nan])
def test_min_on_track_fraction_outside_0_to_1_is_refused(track, event, value):
    posterior, times = event
    with pytest.raises(ValueError, match="min_on_track_fraction between 0 and 1"):
        detect_trajectory_radon(
            track, posterior, times, zero_rows="zero", min_on_track_fraction=value
        )


class TestNoLineIsSlowEnough:
    """Every line at min_speed crosses the 40 cm track before min_on_track_fraction.

    The event lasts 60 ms, so a line at 2000 cm/s travels 120 cm and is on the
    track for at most 3 of the 7 time bins, 20 cm apart (0, 20 and 40 cm).
    """

    OPTIONS = {"band": 6.0, "zero_rows": "zero", "off_track": "zero"}  # noqa: RUF012

    def test_refused_with_the_speed_that_is_too_fast(self, track, event):
        with pytest.raises(
            ValueError,
            match=r"no line to score[\s\S]*min_on_track_fraction 0.5"
            r"[\s\S]*travels 12\d",
        ):
            detect_trajectory_radon(
                track,
                *event,
                min_speed=2000.0,
                max_speed=3000.0,
                min_on_track_fraction=0.5,
                **self.OPTIONS,
            )

    def test_a_share_some_line_reaches_is_searched(self, track, event):
        result = detect_trajectory_radon(
            track,
            *event,
            min_speed=1000.0,
            max_speed=3000.0,
            min_on_track_fraction=0.5,
            **self.OPTIONS,
        )
        # On the track for at least 3.5 time bins: 3 steps of 10 ms in 40 cm.
        assert 1000.0 - 1e-6 <= abs(result.speed) <= 40.0 / 0.03 + 1e-6

    def test_random_lines_name_min_on_track_fraction(self, track, event):
        with pytest.raises(
            ValueError,
            match=r"min_on_track_fraction 0.5[\s\S]*lower min_on_track_fraction",
        ):
            detect_trajectory_radon(
                track,
                *event,
                min_speed=2000.0,
                max_speed=3000.0,
                min_on_track_fraction=0.5,
                n_lines=500,
                rng=0,
                **self.OPTIONS,
            )


@pytest.mark.parametrize(
    "option", [{"off_track": "zero"}, {"min_on_track_fraction": 0.5}]
)
def test_options_for_lines_leaving_the_track_need_lines_that_can(track, event, option):
    posterior, times = event
    with pytest.raises(ValueError, match="would change nothing"):
        detect_trajectory_radon(
            track,
            posterior,
            times,
            zero_rows="zero",
            line_ends="on_track",
            **option,
        )


def test_the_preset_runs_the_codes_line_search():
    assert OLAFSDOTTIR_2016.empty_time_bins == "zero"
    assert OLAFSDOTTIR_2016.score_options == {
        "band": 30.0,
        "max_speed": 5000.0,
        "min_speed": 100.0,
        **OPTIONS,
    }
