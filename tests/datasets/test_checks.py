"""The automatic checks: clock and units refuse, the rest describe."""

from __future__ import annotations

import dataclasses
import pickle

import numpy as np
import pytest

from neurospatial import InputError
from neurospatial.datasets import DatasetCheckError, _checks
from neurospatial.datasets._checks import Stated, run_checks, speed_split
from neurospatial.datasets._summary import summary_text


def _shift_spikes(rec, stated):
    return {"spike_times": tuple(train + 1000.0 for train in rec.spike_times)}, stated


def _spikes_in_ms(rec, stated):
    return {"spike_times": tuple(train * 1000.0 for train in rec.spike_times)}, stated


def _event_off_clock(rec, stated):
    return {"events": {"reward": np.array([10.0, 20.0, 20_000.0])}}, stated


def _overlapping_epochs(rec, stated):
    return {"epochs": {"run": np.array([[0.0, 40.0], [30.0, 60.0]])}}, stated


def _epochs_off_clock(rec, stated):
    # A second clock, with another zero.
    return {"epochs": {"run": np.array([[0.0, 60.0]]) + 100_000.0}}, stated


def _positions_in_mm(rec, stated):
    return {"positions": rec.positions * 10.0}, stated


def _wrong_rate(rec, stated):
    return {}, dataclasses.replace(stated, sampling_rate=50.0)


REFUSALS = {
    "spikes shifted": ("clock", _shift_spikes, "spikes (100.00%) lie outside"),
    "spikes in ms": (
        "clock",
        _spikes_in_ms,
        "lie outside the tracked span 0 to 59.99 s",
    ),
    "event off the clock": (
        "clock",
        _event_off_clock,
        "events['reward'] has 1 event of 3 outside",
    ),
    "epochs overlap": (
        "clock",
        _overlapping_epochs,
        "epochs['run'] has 1 row starting before",
    ),
    "epochs off the clock": ("clock", _epochs_off_clock, "no epoch holds a tracking"),
    "positions in mm": ("units", _positions_in_mm, "largest position span is 994.7 cm"),
    "sampling rate": ("units", _wrong_rate, "not the stated 50 Hz"),
}


def _origin_zeros(rec, stated):
    positions = np.array(rec.positions)
    positions[::100] = 0.0  # 1% of samples, never two in a row
    return (
        {"positions": positions},
        stated,
        "60 position samples (1.00%) are exactly at (0, 0)",
    )


def _held_run(rec, stated):
    positions = np.array(rec.positions)
    positions[1000:1030] = positions[1000]
    return {"positions": positions}, stated, "1 run of 11 or more identical"


def _fast_step(rec, stated):
    positions = np.array(rec.positions)
    positions[2000] += 50.0
    limited = dataclasses.replace(
        stated, speed_limit=100.0, speed_limit_source="a stated 1 m/s limit"
    )
    return {"positions": positions}, limited, "1 sample farther"


def _silent_unit(rec, stated):
    trains = list(rec.spike_times)
    trains[2] = np.empty(0)
    return {"spike_times": tuple(trains)}, stated, "1 of 6 units has no spikes"


WARNINGS = {
    "origin zeros": _origin_zeros,
    "held run": _held_run,
    "fast step": _fast_step,
    "silent unit": _silent_unit,
}


@pytest.mark.parametrize(
    "name", ["square_recording", "track_recording", "heading_recording"]
)
def test_synthetic_sessions_pass(name, request):
    rec = request.getfixturevalue(name)
    stated = request.getfixturevalue(name.replace("recording", "stated"))
    checked = run_checks(rec, stated=stated)
    assert checked.failed_checks == ()
    if name == "track_recording":
        # The simulated animal holds still for 0.5 s at each of three arm ends.
        (held,) = checked.watch_outs
        assert held.startswith("3 runs of 11 or more identical position samples")
    else:
        assert checked.watch_outs == ()


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_each_refusing_check_fails_alone(square_recording, square_stated, case):
    check, make, numbers = REFUSALS[case]
    fields, stated = make(square_recording, square_stated)
    rec = dataclasses.replace(square_recording, **fields)
    with pytest.raises(DatasetCheckError) as caught:
        run_checks(rec, stated=stated)
    error = caught.value
    assert error.checks == (check,)
    message = str(error)
    assert f"failed the '{check}' check" in message
    assert f"- {check}: " in message
    assert numbers in message
    assert f"accept_failed_checks=('{check}',)" in message


@pytest.mark.parametrize("case", sorted(WARNINGS))
def test_each_warning_check_fails_alone(square_recording, square_stated, case):
    fields, stated, numbers = WARNINGS[case](square_recording, square_stated)
    rec = dataclasses.replace(square_recording, **fields)
    checked = run_checks(rec, stated=stated)
    (finding,) = checked.watch_outs
    assert numbers in finding
    assert checked.failed_checks == ()
    assert np.array_equal(checked.times, rec.times)
    assert np.array_equal(checked.positions, rec.positions, equal_nan=True)
    assert all(
        np.array_equal(a, b)
        for a, b in zip(checked.spike_times, rec.spike_times, strict=True)
    )


def test_both_refusing_checks_reported_together(square_recording, square_stated):
    rec = dataclasses.replace(
        square_recording,
        positions=square_recording.positions * 10.0,
        spike_times=tuple(t + 1000.0 for t in square_recording.spike_times),
    )
    with pytest.raises(DatasetCheckError) as caught:
        run_checks(rec, stated=square_stated)
    assert caught.value.checks == ("clock", "units")
    assert "accept_failed_checks=('clock', 'units')" in str(caught.value)
    # Accepting one still refuses the other, and names only it.
    with pytest.raises(DatasetCheckError) as caught:
        run_checks(rec, stated=square_stated, accept_failed_checks=("clock",))
    assert caught.value.checks == ("units",)


def test_accepted_failure_travels(square_recording, square_stated):
    loader_note = "the dataset's own pitfall"
    rec = dataclasses.replace(
        square_recording,
        spike_times=tuple(t + 1000.0 for t in square_recording.spike_times),
        watch_outs=(loader_note,),
    )
    checked = run_checks(rec, stated=square_stated, accept_failed_checks=("clock",))
    assert checked.failed_checks == ("clock",)
    assert checked.watch_outs[0].startswith("failed the clock check, loaded with")
    assert checked.watch_outs[1] == loader_note
    watch_out = summary_text(checked).split("\nWatch out", 1)[1].splitlines()
    assert watch_out[1].startswith("  ! failed the clock check")
    # Accepting a check that did not fail changes nothing.
    plain = run_checks(square_recording, stated=square_stated)
    accepted = run_checks(
        square_recording, stated=square_stated, accept_failed_checks=("clock", "units")
    )
    assert accepted.failed_checks == plain.failed_checks == ()
    assert accepted.watch_outs == plain.watch_outs


def test_untracked_sleep_passes(square_recording, square_stated):
    """Spikes in a sleep epoch with no tracking samples are on the clock."""
    sleep = np.array([[60.0, 600.0]])
    rng = np.random.default_rng(1)
    trains = tuple(
        np.sort(np.concatenate([train, rng.uniform(60.0, 600.0, 50)]))
        for train in square_recording.spike_times
    )
    rec = dataclasses.replace(
        square_recording,
        spike_times=trains,
        epochs={"run": np.array([[0.0, 60.0]]), "sleep": sleep},
    )
    assert run_checks(rec, stated=square_stated).failed_checks == ()
    # A sleep that starts at the last tracking sample is untracked too.
    last = float(square_recording.times[-1])
    touching = dataclasses.replace(
        rec,
        epochs={"run": np.array([[0.0, last]]), "sleep": np.array([[last, 600.0]])},
    )
    assert run_checks(touching, stated=square_stated).failed_checks == ()
    # The same spikes without the sleep epoch are off the tracked span.
    no_sleep = dataclasses.replace(rec, epochs={"run": np.array([[0.0, 60.0]])})
    with pytest.raises(DatasetCheckError, match="clock"):
        run_checks(no_sleep, stated=square_stated)


@pytest.mark.parametrize(("past", "passes"), [(5.0, True), (6.0, False)])
def test_spikes_just_past_an_untracked_epoch(
    square_recording, square_stated, past, passes
):
    """An untracked epoch's edges get the slack the tracked span gets.

    The sleep epoch [60, 600) s is 540 s long, so its slack is 5.4 s: a
    spike 5 s past its end is on the clock, one 6 s past is not.
    """
    trains = list(square_recording.spike_times)
    trains[0] = np.append(trains[0], 600.0 + past)
    rec = dataclasses.replace(
        square_recording,
        spike_times=tuple(trains),
        epochs={"run": np.array([[0.0, 60.0]]), "sleep": np.array([[60.0, 600.0]])},
    )
    if passes:
        assert run_checks(rec, stated=square_stated).failed_checks == ()
    else:
        with pytest.raises(DatasetCheckError, match=r"1 of \d+ spikes"):
            run_checks(rec, stated=square_stated)


@pytest.mark.parametrize(("gap", "passes"), [(1.0, True), (8.0, False)])
def test_untracked_rows_a_scoring_gap_apart_are_one_stretch(
    square_recording, square_stated, gap, passes
):
    """Sleep-state rows a second apart, as a scoring leaves them, join up.

    A long row [60, 400) s, then two short ones, 40 s and 10 s long, ``gap``
    apart, with a spike in the middle of the gap. Alone, the short rows'
    slack (0.4 s and 0.1 s) would not reach it. The rows form a stretch of
    about 400 s, whose slack is about 4 s: a 1 s gap joins them and the
    spike is on the clock; an 8 s gap does not, and the spike is not.
    """
    second = 441.0 + gap
    trains = list(square_recording.spike_times)
    trains[0] = np.append(trains[0], 441.0 + gap / 2)
    trains[1] = np.append(trains[1], [200.0, second + 9.0])  # in the rows
    rec = dataclasses.replace(
        square_recording,
        spike_times=tuple(np.sort(train) for train in trains),
        epochs={
            "run": np.array([[0.0, 60.0]]),
            "non_rem": np.array([[60.0, 400.0], [second, second + 10.0]]),
            "rem": np.array([[401.0, 441.0]]),
        },
    )
    if passes:
        assert run_checks(rec, stated=square_stated).failed_checks == ()
    else:
        with pytest.raises(DatasetCheckError, match=r"1 of \d+ spikes"):
            run_checks(rec, stated=square_stated)


def _with_marks(rec, times):
    """``rec`` with one electrode's detected spikes at ``times``, unsorted."""
    from neurospatial.datasets import Conversion
    from neurospatial.datasets._marks import UNSORTED, SpikeMarks

    marks = SpikeMarks(
        electrodes=("T1",),
        times=(times,),
        amplitudes=(np.ones((times.size, 4), np.float32),),
        clusters=(np.full(times.size, UNSORTED),),
        unit="uV",
        basis=Conversion("marks: peaks (synthetic)", "stated", "the test"),
        reader=lambda folder, electrode: np.empty((0, 4, 50), np.float32),
        folder=".",
    )
    return dataclasses.replace(rec, marks=marks)


def test_unsorted_spikes_place_an_epoch_on_the_clock(square_recording, square_stated):
    """An untracked trial whose electrodes were not sorted is on the clock by its marks.

    Its epoch lies past every unit's spikes and every tracking sample, so
    only the detected spikes in rec.marks show the recording reached it;
    marks off the clock refuse as unit spikes do.
    """
    trial = np.array([[1000.0, 1100.0]])
    rec = dataclasses.replace(
        square_recording, epochs={"run": np.array([[0.0, 60.0]]), "open_field": trial}
    )
    with pytest.raises(DatasetCheckError, match=r"epochs\['open_field'\] has 1 row"):
        run_checks(rec, stated=square_stated)
    in_trial = np.linspace(1000.5, 1099.5, 200)
    marked = _with_marks(rec, in_trial)
    assert run_checks(marked, stated=square_stated).failed_checks == ()
    off_clock = _with_marks(rec, np.concatenate([in_trial, [50_000.0]]))
    n_spikes = sum(train.size for train in rec.spike_times) + in_trial.size + 1
    with pytest.raises(DatasetCheckError, match=rf"1 of {n_spikes} spikes \("):
        run_checks(off_clock, stated=square_stated)


def test_spikes_just_past_tracking_pass(square_recording, square_stated):
    """Ephys running a little past the camera is within the clock's slack."""
    trains = list(square_recording.spike_times)
    trains[0] = np.append(trains[0], 60.4)  # 0.41 s past the last sample
    rec = dataclasses.replace(square_recording, spike_times=tuple(trains))
    assert run_checks(rec, stated=square_stated).failed_checks == ()


@pytest.mark.parametrize(("every", "warns"), [(100, True), (2000, False)])
def test_origin_zeros_warn(square_recording, square_stated, every, warns):
    """1% of samples at (0, 0) is reported; 0.05% is not. Nothing is changed."""
    positions = np.array(square_recording.positions)
    positions[::every] = 0.0
    rec = dataclasses.replace(square_recording, positions=positions)
    checked = run_checks(rec, stated=square_stated)
    assert np.array_equal(checked.positions, positions)
    zeros = [w for w in checked.watch_outs if "exactly at (0, 0)" in w]
    if warns:
        (finding,) = zeros
        assert finding.startswith("60 position samples (1.00%)")
    else:
        assert zeros == []


@pytest.mark.parametrize(("identical", "runs"), [(10, 0), (11, 1)])
def test_held_run_is_ten_repeats(square_recording, square_stated, identical, runs):
    """A held run is 10 repeats of the sample before: 11 identical samples."""
    positions = np.array(square_recording.positions)
    positions[1000 : 1000 + identical] = positions[1000]
    rec = dataclasses.replace(square_recording, positions=positions)
    found = run_checks(rec, stated=square_stated).watch_outs
    held = [w for w in found if "identical position samples" in w]
    if runs:
        (finding,) = held
        assert finding.startswith("1 run of 11 or more identical position samples")
        assert "10 repeats, " in finding
    else:
        assert held == []


def test_fast_steps_need_a_stated_limit(square_recording, square_stated):
    positions = np.array(square_recording.positions)
    positions[2000] += 50.0  # one glitched frame, then back on the path
    rec = dataclasses.replace(square_recording, positions=positions)
    # No stated limit: a glitch alone gives no finding.
    assert run_checks(rec, stated=square_stated).watch_outs == ()
    # With one, the glitch counts once, not its return to the path too.
    limited = dataclasses.replace(
        square_stated, speed_limit=100.0, speed_limit_source="a stated 1 m/s limit"
    )
    (finding,) = run_checks(rec, stated=limited).watch_outs
    assert finding.startswith("1 sample farther")
    assert "identical position samples" not in finding
    assert "(a stated 1 m/s limit)" in finding


def test_tracking_jumps_warn_as_a_heuristic(jumpy_box_recording, square_stated):
    rec = jumpy_box_recording
    checked = run_checks(rec, stated=square_stated)
    (finding,) = [w for w in checked.watch_outs if "likely tracking jumps" in w]
    speed = checked._speed[np.isfinite(checked._speed)]
    p999 = np.percentile(speed, 99.9)
    n_jumps = int(np.sum(speed > 2 * p999))
    # Each jump and its return, spread over the speed's 0.1 s smoothing.
    assert 2 * 3 <= n_jumps < 0.001 * len(speed)
    assert finding.startswith(
        f"{n_jumps} speed samples are faster than {2 * p999:.3g} cm/s, 2 times "
        f"the 99.9th percentile of speed ({p999:.3g} cm/s)"
    )
    assert f"the fastest is {speed.max():.3g} cm/s" in finding
    assert "heuristic" in finding
    assert "not a speed limit any source states" in finding
    assert "kept as stored" in finding
    np.testing.assert_array_equal(checked.positions, rec.positions)
    # The summary's tracking line gives the same fastest step.
    assert f"fastest step {speed.max():.3g} cm/s" in " ".join(repr(checked).split())


def test_clean_path_gives_no_jump_watch_out(long_box_recording, square_stated):
    # Negative control: the smooth path's fastest step is near the rest.
    _median, _p95, p999, fastest = long_box_recording._speed_quantiles
    assert fastest < 2 * p999
    checked = run_checks(long_box_recording, stated=square_stated)
    assert not any("tracking jumps" in w for w in checked.watch_outs)


def test_a_stated_limit_replaces_the_jump_heuristic(jumpy_box_recording, square_stated):
    limited = dataclasses.replace(
        square_stated, speed_limit=100.0, speed_limit_source="a stated 1 m/s limit"
    )
    found = run_checks(jumpy_box_recording, stated=limited).watch_outs
    # The stated limit counts the excursions' samples...
    assert any("samples farther from the last believable sample" in w for w in found)
    # ...and the relative heuristic, a fallback, is not run.
    assert not any("likely tracking jumps" in w for w in found)


def test_jumps_in_one_percent_of_steps_need_the_stated_limit(
    long_box_recording, square_stated
):
    # One-sample 20 cm glitches in 1% of steps: too many for the 99.9th
    # percentile to stay below them.
    positions = np.array(long_box_recording.positions)
    glitched = np.arange(50, len(positions) - 1, 100)
    positions[glitched, 0] += 20.0
    rec = dataclasses.replace(long_box_recording, positions=positions)
    assert len(glitched) / len(positions) == pytest.approx(0.01, rel=0.01)
    # The relative rule alone would not fire: the glitches set the 99.9th
    # percentile, so the fastest step is within twice it.
    _median, _p95, p999, fastest = rec._speed_quantiles
    assert fastest <= 2 * p999
    assert not any(
        "likely tracking jumps" in w
        for w in run_checks(rec, stated=square_stated).watch_outs
    )
    # A stated limit (the smooth path never exceeds 20 cm/s) catches each.
    limited = dataclasses.replace(
        square_stated, speed_limit=100.0, speed_limit_source="a stated 1 m/s limit"
    )
    (finding,) = [
        w
        for w in run_checks(rec, stated=limited).watch_outs
        if "farther from the last believable sample" in w
    ]
    assert finding.startswith(f"{len(glitched)} samples farther")


def test_held_run_says_no_speed_limit(track_recording, track_stated):
    (finding,) = run_checks(track_recording, stated=track_stated).watch_outs
    assert "No speed limit is stated for this dataset" in finding


def test_accept_failed_checks_names_known_checks(square_recording, square_stated):
    for bad in [("clok",), "clock", ("missing_is_zero",)]:
        with pytest.raises(InputError, match="accept_failed_checks"):
            run_checks(square_recording, stated=square_stated, accept_failed_checks=bad)


def test_positions_need_a_stated_span(square_recording):
    with pytest.raises(InputError, match="position_span"):
        run_checks(square_recording, stated=Stated(sampling_rate=100.0))


def test_stated_speed_limit_needs_a_source():
    with pytest.raises(InputError, match="speed_limit_source"):
        Stated(sampling_rate=100.0, speed_limit=100.0)


def test_check_error_pickles():
    error = DatasetCheckError("demo_2026", "s1", {"clock": "3 spikes outside"})
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is DatasetCheckError
    assert str(restored) == str(error)
    assert restored.checks == ("clock",)
    assert isinstance(restored, ValueError)


@pytest.mark.parametrize("events", [np.array([]), np.empty((0, 2))])
def test_empty_events_pass(square_recording, square_stated, events):
    rec = dataclasses.replace(square_recording, events={"reward": events})
    assert run_checks(rec, stated=square_stated).failed_checks == ()


@pytest.mark.parametrize(("overrun", "refuses"), [(11.0, True), (6.0, False)])
def test_clock_slack_is_capped(square_recording, square_stated, overrun, refuses):
    """On a 20 min session 1% is 12 s; the 10 s cap still refuses 11 s."""
    times = square_recording.times * 20.0
    trains = [train * 20.0 for train in square_recording.spike_times]
    trains[0] = np.append(trains[0], times[-1] + overrun)
    rec = dataclasses.replace(
        square_recording,
        times=times,
        spike_times=tuple(trains),
        epochs={"run": np.array([[0.0, 1200.0]])},
    )
    stated = dataclasses.replace(square_stated, sampling_rate=5.0)
    if refuses:
        with pytest.raises(DatasetCheckError, match="give or take 10 s"):
            run_checks(rec, stated=stated)
    else:
        assert run_checks(rec, stated=stated).failed_checks == ()


def test_overlaps_count_every_row_inside_a_long_one(square_recording, square_stated):
    rec = dataclasses.replace(
        square_recording,
        epochs={"run": np.array([[0.0, 50.0], [1.0, 2.0], [3.0, 4.0]])},
    )
    with pytest.raises(DatasetCheckError, match="has 2 rows starting before") as error:
        run_checks(rec, stated=square_stated)
    # The advice is about overlapping rows, not about units or clock zeros.
    assert "merge the overlapping rows" in str(error.value)
    assert "milliseconds" not in str(error.value)


def test_origin_zeros_skip_one_dimensional_tracks(square_recording, square_stated):
    """On a 1-D track, 0 is a place on the track, not lost tracking."""
    from neurospatial import Environment

    positions = np.array(square_recording.positions[:, :1])
    positions[::50] = 0.0  # 2% of samples at the track's start
    env = Environment.from_samples(positions, bin_size=2.0, units="cm")
    rec = dataclasses.replace(
        square_recording, positions=positions, env=env, headings=None
    )
    assert not any(
        "exactly at" in w for w in run_checks(rec, stated=square_stated).watch_outs
    )


def test_checking_twice_refuses(
    square_recording, square_stated, track_recording, track_stated
):
    shifted = dataclasses.replace(
        square_recording,
        spike_times=tuple(t + 1000.0 for t in square_recording.spike_times),
    )
    accepted = run_checks(
        shifted, stated=square_stated, accept_failed_checks=("clock",)
    )
    with pytest.raises(InputError, match="checked already"):
        run_checks(accepted, stated=square_stated, accept_failed_checks=("clock",))
    held = run_checks(track_recording, stated=track_stated)
    with pytest.raises(InputError, match="checked already"):
        run_checks(held, stated=track_stated)


@pytest.mark.parametrize("strays", [1, 5, 100])
@pytest.mark.parametrize("basis", ["stated", "inferred"])
def test_stray_samples_warn_instead_of_refusing(
    long_box_recording, square_stated, strays, basis
):
    """At most 0.1% of samples far away do not make a 1 m session's scale wrong."""
    positions = np.array(long_box_recording.positions)
    assert strays <= 0.001 * len(positions)
    at = np.linspace(0, len(positions) - 1, strays + 2).astype(int)[1:-1]
    positions[at, 0] = 400.0
    rec = dataclasses.replace(long_box_recording, positions=positions)
    stated = dataclasses.replace(
        square_stated, position_span_basis=basis, position_span_source="the box"
    )
    checked = run_checks(rec, stated=stated)
    assert checked.failed_checks == ()
    (finding,) = [w for w in checked.watch_outs if "span" in w]
    raw = np.ptp(rec.positions[:, 0])
    assert raw > 390
    assert f"largest position span is {raw:.4g} cm (axis 0), outside" in finding
    assert "kept as stored" in finding
    assert "80 to 120 cm" in finding
    np.testing.assert_array_equal(checked.positions, rec.positions)


def test_a_span_within_the_stated_range_gives_no_watch_out(
    long_box_recording, square_stated
):
    checked = run_checks(long_box_recording, stated=square_stated)
    assert not [w for w in checked.watch_outs if "span" in w]


@pytest.mark.parametrize(
    ("scale", "stray"), [(0.01, 95.0), (0.1, 110.0)], ids=["m as cm", "dm as cm"]
)
def test_stray_samples_do_not_hide_a_scale_error(
    long_box_recording, square_stated, scale, stray
):
    """A stray sample that stretches a too-small span into range still refuses."""
    positions = np.array(long_box_recording.positions) * scale
    positions[1000, 0] = stray
    assert 80 < np.ptp(positions[:, 0]) < 120
    rec = dataclasses.replace(long_box_recording, positions=positions)
    with pytest.raises(DatasetCheckError) as caught:
        run_checks(rec, stated=square_stated)
    assert caught.value.checks == ("units",)
    message = caught.value.failures["units"]
    assert f"({np.ptp(positions[:, 0]):.4g} cm, axis 0, with them)" in message


INFERRED = "the files' timestamps (12 sessions)"


@pytest.mark.parametrize(
    ("change", "numbers"),
    [
        (
            lambda rec, stated: (
                rec,
                dataclasses.replace(
                    stated,
                    sampling_rate=50.0,
                    sampling_rate_basis="inferred",
                    sampling_rate_source=INFERRED,
                ),
            ),
            f"not the 50 Hz inferred from {INFERRED}",
        ),
        (
            lambda rec, stated: (
                dataclasses.replace(rec, positions=rec.positions * 10.0),
                dataclasses.replace(
                    stated,
                    position_span_basis="inferred",
                    position_span_source="the samples of 12 sessions",
                ),
            ),
            "outside the 80 to 120 cm inferred from the samples of 12 sessions",
        ),
    ],
    ids=["sampling rate", "position span"],
)
def test_inferred_values_warn_instead_of_refusing(
    square_recording, square_stated, change, numbers
):
    """A check against a value no source states warns; against a stated one, refuses."""
    rec, inferred = change(square_recording, square_stated)
    checked = run_checks(rec, stated=inferred)
    assert checked.failed_checks == ()
    (finding,) = [w for w in checked.watch_outs if numbers in w]
    assert "That value is inferred, not stated for this session, so the" in finding
    np.testing.assert_array_equal(checked.positions, rec.positions)
    stated = dataclasses.replace(
        inferred, sampling_rate_basis="stated", position_span_basis="stated"
    )
    with pytest.raises(DatasetCheckError) as caught:
        run_checks(rec, stated=stated)
    assert caught.value.checks == ("units",)
    assert "inferred" not in caught.value.failures["units"]


def test_inferred_value_needs_its_evidence():
    with pytest.raises(InputError, match="sampling_rate is inferred"):
        Stated(sampling_rate=50.0, sampling_rate_basis="inferred")
    with pytest.raises(InputError, match="position_span_basis 'guessed'"):
        Stated(sampling_rate=50.0, position_span_basis="guessed")


def test_samples_outside_the_environment_warn(square_recording, square_stated):
    """1% of samples 5 cm past the environment: counted, kept as stored."""
    positions = np.array(square_recording.positions)
    positions[::100, 0] = square_recording.env.dimension_ranges[0][1] + 5.0
    rec = dataclasses.replace(square_recording, positions=positions)
    checked = run_checks(rec, stated=square_stated)
    (finding,) = checked.watch_outs
    assert finding.startswith(
        "60 tracked position samples of 6000 (1.00%) lie outside the declared "
        "environment (env.bin_at gives -1)"
    )
    assert "stopped" not in finding  # no params['min_speed'], no split
    np.testing.assert_array_equal(checked.positions, positions)
    assert checked.failed_checks == ()


def _straight_track_recording(square_recording, positions, times, params):
    """A 100 cm straight track, 10 cm wide, with the given head samples."""
    import networkx as nx

    from neurospatial import Environment

    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0))
    graph.add_node(1, pos=(100.0, 0.0))
    graph.add_edge(0, 1, distance=100.0)
    env = Environment.from_graph(
        graph, [(0, 1)], bin_size=2.0, units="cm", track_width=10.0
    )
    return dataclasses.replace(
        square_recording,
        times=times,
        positions=positions,
        headings=None,
        heading_source="",
        epochs={},
        env=env,
        env_source="100 cm straight track (simulation)",
        params=params,
    )


@pytest.fixture
def track_head_samples():
    """60 s at 100 Hz: 30 s running back and forth at 20 cm/s, then 30 s stopped.

    The head leaves the 10 cm wide track in two blocks, 12 cm to one side: a
    tenth of the running samples and half of the stopped ones.
    """
    times = np.arange(6000) / 100.0
    lap = np.abs(np.mod(times * 20.0 / 90.0, 2.0) - 1.0)  # 5 to 95 cm and back
    x = np.where(times < 30.0, 5.0 + 90.0 * lap, 50.0)
    y = np.zeros_like(x)
    y[1000:1300] = 12.0  # running, 300 of 3000 samples
    y[4000:5500] = 12.0  # stopped, 1500 of 3000 samples
    return times, np.column_stack([x, y])


def test_outside_a_track_is_tracking_spread_by_speed(
    square_recording, square_stated, track_head_samples
):
    """On a track the outside share is head spread, split at params['min_speed']."""
    from neurospatial.behavior import compute_speed

    times, positions = track_head_samples
    rec = _straight_track_recording(
        square_recording, positions, times, {"min_speed": 4.0}
    )
    stated = dataclasses.replace(square_stated, position_span=(80.0, 120.0))
    checked = run_checks(rec, stated=stated)
    (finding,) = [text for text in checked.watch_outs if "outside the" in text]
    # Counted independently of bin_at: farther than half the width from y = 0.
    outside = np.abs(positions[:, 1]) > 5.0
    speed = compute_speed(times, positions)
    stopped = speed < 4.0
    assert finding.startswith(
        f"{outside.sum()} tracked position samples of 6000 ({outside.mean():.2%}) "
        "lie outside the declared environment (env.bin_at gives -1): tracking "
        "spread beyond the track's footprint"
    )
    assert (
        f"{outside[stopped].mean():.1%} of stopped (below 4 cm/s) samples and "
        f"{outside[~stopped].mean():.1%} of moving samples are outside"
    ) in finding
    assert "placed or sized wrong" not in finding
    np.testing.assert_array_equal(checked.positions, positions)


def test_outside_a_track_without_min_speed_says_so(
    square_recording, square_stated, track_head_samples
):
    times, positions = track_head_samples
    rec = _straight_track_recording(square_recording, positions, times, {})
    stated = dataclasses.replace(square_stated, position_span=(80.0, 120.0))
    checked = run_checks(rec, stated=stated)
    (finding,) = [text for text in checked.watch_outs if "outside the" in text]
    assert "params gives no min_speed, so the share is not split by speed" in finding


def test_outside_a_track_sized_from_its_samples_holds_by_construction(
    square_recording, square_stated
):
    """A width set from the samples' 99th percentile leaves about 1 % outside."""
    import networkx as nx

    from neurospatial import Environment

    rng = np.random.default_rng(0)
    times = np.arange(6000) / 100.0
    along = 50.0 + 45.0 * np.sin(times / 3.0)
    positions = np.column_stack([along, rng.normal(0.0, 3.0, times.size)])
    reach = float(np.quantile(np.abs(positions[:, 1]), 0.99))
    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0))
    graph.add_node(1, pos=(100.0, 0.0))
    graph.add_edge(0, 1, distance=100.0)
    env = Environment.from_graph(
        graph, [(0, 1)], bin_size=2.0, units="cm", track_width=2 * reach
    )
    rec = dataclasses.replace(
        square_recording,
        times=times,
        positions=positions,
        headings=None,
        heading_source="",
        epochs={},
        env=env,
        env_source="100 cm straight track (simulation)",
        track_width_quantile=0.99,
        params={"min_speed": 4.0},
    )
    stated = dataclasses.replace(square_stated, position_span=(80.0, 120.0))
    checked = run_checks(rec, stated=stated)
    (finding,) = [text for text in checked.watch_outs if "outside the" in text]
    assert "(1.00%) lie outside the declared environment" in finding
    assert (
        "about 1% by construction, since the track's width was set from these "
        "samples' 99% quantile distance from the track"
    ) in finding
    assert "tracking spread" not in finding
    assert "stopped (below 4 cm/s)" in finding


@pytest.mark.parametrize(
    ("quantile", "left_out"), [(0.99, -0.1), (0.99, 1.0), (None, 0.04)]
)
def test_track_width_left_out_is_a_share_beside_a_quantile(
    quantile, left_out, track_recording
):
    with pytest.raises(InputError, match="track_width_left_out"):
        dataclasses.replace(
            track_recording,
            track_width_quantile=quantile,
            track_width_left_out=left_out,
        )


@pytest.mark.parametrize("quantile", [0.0, 1.0, 1.5])
def test_track_width_quantile_must_be_a_quantile(quantile, track_recording):
    with pytest.raises(InputError, match="track_width_quantile"):
        dataclasses.replace(track_recording, track_width_quantile=quantile)


def test_track_width_quantile_needs_a_track(square_recording):
    with pytest.raises(InputError, match="only with a track environment"):
        dataclasses.replace(square_recording, track_width_quantile=0.99)


def test_speed_split_without_units_states_the_bare_threshold():
    speed = np.full(10, 1.0)
    flag = np.ones(10, dtype=bool)
    assert "stopped (below 4)" in speed_split(speed, flag, 4.0, "")
    assert "stopped (below 4 cm/s)" in speed_split(speed, flag, 4.0, "cm")


def test_speed_is_computed_once_and_read_only(square_recording, monkeypatch):
    """The summary, the outside split and the overview share one speed array."""
    import neurospatial.behavior

    calls = []
    compute_speed = neurospatial.behavior.compute_speed

    def counted(*args, **kwargs):
        calls.append(1)
        return compute_speed(*args, **kwargs)

    monkeypatch.setattr(neurospatial.behavior, "compute_speed", counted)
    rec = dataclasses.replace(
        square_recording, params={**square_recording.params, "min_speed": 5.0}
    )
    rec.summary()
    outside = np.zeros(int(rec._tracked.sum()), dtype=bool)
    assert "0.0% of moving samples are outside" in _checks._by_speed(rec, outside)
    assert len(calls) == 1
    assert not rec._speed.flags.writeable
