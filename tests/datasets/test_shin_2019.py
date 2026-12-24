"""Shin et al. (2019), DANDI 000978: synthetic NWB files and the real sessions."""

from __future__ import annotations

import datetime
import io
import itertools
import urllib.error
import warnings

import numpy as np
import pytest

from neurospatial._intervals import run_sample_bounds, times_in_intervals
from neurospatial.datasets._checks import run_checks

#: The synthetic W-maze's nodes, cm: arms at x = 30, 70 and 110, wells at y = 100.
NODES = {
    "well_1": (70.0, 100.0),
    "well_2": (30.0, 100.0),
    "well_3": (110.0, 100.0),
    "base_1": (70.0, 10.0),
    "base_2": (30.0, 10.0),
    "base_3": (110.0, 10.0),
}
#: Rest, run, rest, s.
EPOCHS = ((0.0, 100.0), (110.0, 410.0), (420.0, 520.0))
#: The run's well sequence: centre, side, centre, other side, ...
WELLS = (1, 2, 1, 3, 1, 2, 1, 3, 1)
DWELL = 6.0
SPEED = 40.0
RATE = 30.0
#: Tetrodes (number, location); units sit on tetrodes 1, 3 and 4.
TETRODES = ((1, "CA1"), (2, "CA1"), (3, "PFC"), (4, "PFC"))
UNIT_TETRODES = (1, 1, 3, 4)
LFP_RATE = 1500.0


def _route(a: int, b: int) -> np.ndarray:
    """Corner points from well ``a`` to well ``b`` along the W."""
    return np.array(
        [NODES[f"well_{a}"], NODES[f"base_{a}"], NODES[f"base_{b}"], NODES[f"well_{b}"]]
    )


def _run_path(start: float):
    """Times, positions and trial rows of the run: dwell at a well, then go."""
    times, xy, rows = [], [], []
    now = start
    leave_times = []
    for a, b in itertools.pairwise(WELLS):
        dwell = np.arange(now, now + DWELL, 1 / RATE)
        times.append(dwell)
        xy.append(np.tile(NODES[f"well_{a}"], (dwell.size, 1)))
        now += DWELL
        leave_times.append(now)
        corners = _route(a, b)
        lengths = np.linalg.norm(np.diff(corners, axis=0), axis=1)
        travel = np.arange(0.0, lengths.sum() / SPEED, 1 / RATE)
        along = travel * SPEED
        cumulative = np.r_[0, np.cumsum(lengths)]
        segment = np.clip(np.searchsorted(cumulative, along, side="right") - 1, 0, 2)
        share = (along - cumulative[segment]) / lengths[segment]
        points = corners[segment] + share[:, None] * (
            corners[segment + 1] - corners[segment]
        )
        times.append(now + travel)
        xy.append(points)
        now += travel[-1] + 1 / RATE
    last = np.arange(now, now + DWELL, 1 / RATE)
    times.append(last)
    xy.append(np.tile(NODES[f"well_{WELLS[-1]}"], (last.size, 1)))
    leave_times.append(now + DWELL)
    # A trial runs from leaving one well to leaving the next, 0.5 s late.
    stops = np.array(leave_times) + 0.5
    rows = [(start, stops[1])] + [
        (stops[k], stops[k + 1]) for k in range(1, len(stops) - 1)
    ]
    return np.concatenate(times), np.concatenate(xy), rows


def _write_session(path, *, comments=None, group_objects=None):
    """An NWB file laid out as DANDI 000978's.

    ``group_objects`` maps a tetrode number to the name of the electrode group
    object holding its rows (default ``TetrodeN``), as the real files number
    some of those objects differently from ``group_name``.
    """
    pynwb = pytest.importorskip("pynwb")
    from pynwb.behavior import Position, SpatialSeries
    from pynwb.ecephys import LFP, ElectricalSeries
    from pynwb.epoch import TimeIntervals
    from pynwb.file import Subject

    nwb = pynwb.NWBFile(
        "Single Day WTrack Learning Experiment",
        "SYN_01",
        datetime.datetime(2024, 5, 1, tzinfo=datetime.timezone.utc),
        subject=Subject(subject_id="JDS-SingleDay-JS14", species="Rattus norvegicus"),
    )
    run_times, run_xy, trial_rows = _run_path(EPOCHS[1][0])
    rest = [np.arange(a, b, 1 / RATE) for a, b in (EPOCHS[0], EPOCHS[2])]
    times = np.concatenate([rest[0], run_times, rest[1]])
    box = [
        np.column_stack([60 + 5 * np.sin(r / 7.0), 30 + 5 * np.cos(r / 5.0)])
        for r in rest
    ]
    xy = np.concatenate([box[0], run_xy, box[1]])
    speed = np.r_[0.0, np.linalg.norm(np.diff(xy, axis=0), axis=1) * RATE]
    behavior = nwb.create_processing_module("behavior", "contains behavioral data")
    position = Position(name="Position")
    position.add_spatial_series(
        SpatialSeries(
            name="SpatialSeries",
            data=np.column_stack([xy, speed]),
            timestamps=times,
            reference_frame="center well",
            unit="centimeters; centimeters/second",
            comments=comments
            or "Video frames taken at 30fps - row1:xpos row2:ypos row3:velocity",
        )
    )
    behavior.add(position)
    device = nwb.create_device("array")
    nwb.add_electrode_column("label", "whether the channel is referenced")
    for number, location in TETRODES:
        group = nwb.create_electrode_group(
            (group_objects or {}).get(number, f"Tetrode{number}"),
            "tetrode",
            location=location,
            device=device,
        )
        for label in ("Ref OFF", "Ref ON"):
            nwb.add_electrode(
                group=group,
                group_name=f"tetrode{number}",
                label=label,
                location=location,
            )
    region = nwb.create_electrode_table_region(list(range(2 * len(TETRODES))), "all")
    lfp_times = np.concatenate([np.arange(a, b, 1 / LFP_RATE) for a, b in EPOCHS])
    columns = np.arange(2 * len(TETRODES))
    voltage = (np.sin(lfp_times)[:, None] * 10 + columns[None, :]).astype(np.float64)
    nwb.add_acquisition(
        ElectricalSeries(
            name="ElectricalSeries",
            data=voltage,
            electrodes=region,
            timestamps=lfp_times,
        )
    )
    ecephys = nwb.create_processing_module("ecephys", "ecephys")
    lfp = LFP()
    ecephys.add(lfp)
    lfp.add_electrical_series(
        ElectricalSeries(
            name="ElectricalSeries",
            data=voltage,
            electrodes=nwb.create_electrode_table_region(
                list(range(2 * len(TETRODES))), "lfp"
            ),
            timestamps=lfp_times,
        )
    )
    epochs = TimeIntervals(
        name="epoch intervals", description="Start and end times of all epochs"
    )
    for start, stop in EPOCHS:
        epochs.add_interval(start_time=start, stop_time=stop)
    nwb.add_time_intervals(epochs)
    for column, text in (
        ("correct", "correct"),
        ("trajectory_type", "type"),
        ("start_well", "start"),
        ("end_well", "end"),
    ):
        nwb.add_trial_column(column, text)
    for (start, stop), a, b in zip(trial_rows, WELLS[:-1], WELLS[1:], strict=True):
        nwb.add_trial(
            start_time=start,
            stop_time=stop,
            correct=1.0,
            trajectory_type=0.0 if a == 1 else 1.0,
            start_well=float(a),
            end_well=float(b),
        )
    rng = np.random.default_rng(1)
    with warnings.catch_warnings():
        # pynwb warns while the units table is not yet in the file.
        warnings.filterwarnings("ignore", message="The linked table for")
        for tetrode in UNIT_TETRODES:
            # The file's 'electrodes' value is the tetrode number, not a table row.
            nwb.add_unit(
                spike_times=np.sort(rng.uniform(1.0, 515.0, 400)), electrodes=[tetrode]
            )
        with pynwb.NWBHDF5IO(str(path), "w") as nwb_io:
            nwb_io.write(nwb)
    import h5py

    # The files store one value per unit, not the ragged list NWB defines.
    with h5py.File(path, "r+") as h5:
        del h5["units/electrodes_index"]
    return times, xy, np.array(trial_rows), lfp_times, voltage


@pytest.fixture
def entry(session_entry):
    return session_entry("shin_2019")


@pytest.fixture
def synthetic(tmp_path):
    path = tmp_path / "session.nwb"
    return path, *_write_session(path)


def test_loads_positions_epochs_trials_and_units(synthetic, entry):
    from neurospatial.datasets import shin_2019

    path, times, xy, trial_rows, _, _ = synthetic
    rec = run_checks(shin_2019.load_session(entry, path), stated=entry.info.stated)
    assert rec.failed_checks == ()
    np.testing.assert_array_equal(rec.times, times)
    np.testing.assert_array_equal(rec.positions, xy)
    np.testing.assert_array_equal(rec.epochs["run"], [EPOCHS[1]])
    np.testing.assert_array_equal(rec.epochs["rest"], [EPOCHS[0], EPOCHS[2]])
    np.testing.assert_array_equal(rec.epochs["trials"], trial_rows)
    np.testing.assert_array_equal(rec.params["analysis_epochs"], [EPOCHS[1]])
    assert len(rec.trials) == len(WELLS) - 1
    # Brain areas by tetrode number: 1 is CA1, 3 and 4 are PFC.
    assert list(rec.units["brain_region"]) == ["CA1", "CA1", "PFC", "PFC"]
    assert list(rec.units["tetrode"]) == list(UNIT_TETRODES)
    assert rec.units["label"].isna().all()
    assert rec.animal == "rat JS14"


def test_trials_alternate_train_and_test_within_each_path(synthetic, entry):
    from neurospatial.datasets import shin_2019

    path, *_ = synthetic
    rec = shin_2019.load_session(entry, path)
    # Paths in order: 1-2, 2-1, 1-3, 3-1, 1-2, 2-1, 1-3, 3-1; the first of each
    # path trains, the second tests.
    train, test = rec.params["train_epochs"], rec.params["test_epochs"]
    trials = rec.epochs["trials"]
    np.testing.assert_array_equal(train, trials[:4])
    np.testing.assert_array_equal(test, trials[4:])


def test_w_maze_is_fitted_with_the_wells_at_the_arms_ends(synthetic, entry):
    from neurospatial.datasets import shin_2019

    path, *_ = synthetic
    rec = shin_2019.load_session(entry, path)
    for k in (1, 2, 3):
        well = rec.env.regions[f"well_{k}"].data
        assert np.linalg.norm(well - NODES[f"well_{k}"]) < 3.0, k
    on_track = rec.env.bin_at(np.array([NODES["base_1"], (50.0, 10.0), (110.0, 55.0)]))
    assert np.all(on_track >= 0)
    assert rec.env.bin_at(np.array([[50.0, 60.0]]))[0] == -1  # between two arms


def test_watch_outs_count_units_pynwb_would_place_in_the_wrong_area(synthetic, entry):
    from neurospatial.datasets import shin_2019

    path, *_ = synthetic
    rec = shin_2019.load_session(entry, path)
    # As rows, tetrode numbers 1, 1, 3, 4 name rows 1 (CA1), 1, 3 (CA1) and 4
    # (PFC): unit 3 lands in the wrong area.
    text = next(t for t in rec.watch_outs if "tetrode number" in t)
    assert "for 1 of the 4 units here the wrong brain area" in text
    region = next(c for c in rec.conversions if c.text.startswith("units:"))
    assert "(CA1 2, PFC 2)" in region.text
    assert "Read as rows here: CA1 3, PFC 1" in region.evidence
    assert any("not one of the paper's six rats" in t for t in rec.watch_outs) is False
    # Group objects named as group_name: no lookup through them goes wrong.
    assert "group objects" not in text


def test_watch_outs_count_units_misplaced_by_the_group_objects(tmp_path, entry):
    """Group objects numbered unlike group_name are counted as the real files'."""
    from neurospatial.datasets import shin_2019

    path = tmp_path / "session.nwb"
    # Tetrode 2's rows (CA1) in object 'Tetrode3', tetrode 3's (PFC) in 'Tetrode2'.
    _write_session(path, group_objects={2: "Tetrode3", 3: "Tetrode2"})
    rec = shin_2019.load_session(entry, path)
    text = next(t for t in rec.watch_outs if "tetrode number" in t)
    # Units on tetrodes 1, 1, 3, 4: the one on 3 looks up 'Tetrode3', tetrode 2.
    assert "from group_name from tetrode 2 on" in text
    assert "object 'Tetrode3' holds the rows group_name calls 'tetrode2'" in text
    assert "another tetrode for 1 of the 4 units here and no group for 0" in text
    assert "1 of them get another brain area or none" in text


def test_trial_stops_are_reported_as_departures(synthetic, entry):
    from neurospatial.datasets import shin_2019

    path, *_ = synthetic
    rec = shin_2019.load_session(entry, path)
    trials = next(c for c in rec.conversions if c.text.startswith("trials:"))
    # 0.5 s after leaving at 40 cm/s the rat is 20 cm down the arm.
    assert "the rat is a median 20.0 cm from the end of its end well's arm" in (
        trials.evidence
    )
    # The table's column descriptions are quoted.
    assert "start_well 'start'; end_well 'end'" in trials.evidence


def test_template_windows_run_from_start_well_to_end_well(synthetic, entry):
    """A template window leaves the start well and stops on reaching the end well.

    The trial rows run from leaving one well to leaving the next; a window must
    hold neither the stay at the end well nor the run away from it.
    """
    from neurospatial.behavior import compute_speed
    from neurospatial.datasets import shin_2019

    path, *_, trial_rows, _, _ = synthetic
    rec = shin_2019.load_session(entry, path)
    speed = np.asarray(compute_speed(rec.times, rec.positions, smooth_window=0.5))
    windows = _trajectory_windows(rec, speed)
    # Every trial is correct; the first starts at the run epoch's start.
    assert list(windows["path"]) == [f"{a}-{b}" for a, b in itertools.pairwise(WELLS)]
    # Well to base 90 cm, base to base 40 cm, base to well 90 cm at 40 cm/s,
    # widened at each end by the speed's 0.5 s Gaussian (4 cm/s is reached
    # 0.64 s from a step to 40 cm/s).
    duration = (windows["stop"] - windows["start"]).to_numpy()
    assert np.all((duration > 220 / SPEED) & (duration < 220 / SPEED + 1.5))
    # The rows after the first start 0.5 s after leaving; the windows before.
    assert np.all(windows["start"].to_numpy()[1:] < trial_rows[1:, 0])
    for (_, row), (a, b) in zip(
        windows.iterrows(), itertools.pairwise(WELLS), strict=True
    ):
        at = np.searchsorted(rec.times, [row["start"], row["stop"]])
        assert np.linalg.norm(rec.positions[at[0]] - NODES[f"well_{a}"]) < WELL_RADIUS
        assert np.linalg.norm(rec.positions[at[1]] - NODES[f"well_{b}"]) < WELL_RADIUS
    # A row runs on through the 6 s stay at the end well and 0.5 s past leaving
    # it; a window ends in the stay's first second.
    assert np.all(windows["stop"].to_numpy() < trial_rows[:, 1] - (DWELL - 0.5))


def test_lfp_source_reads_columns_and_windows(synthetic, entry):
    from neurospatial.datasets import shin_2019

    path, _, _, _, lfp_times, voltage = synthetic
    rec = shin_2019.load_session(entry, path)
    assert list(rec.lfp.channels)[:2] == ["tetrode1 Ref OFF", "tetrode1 Ref ON"]
    assert rec.lfp.channels["tetrode3 Ref ON"].startswith("PFC, tetrode 3, referenced")
    samples, times = rec.lfp.reader((path,), ("tetrode2 Ref ON", "tetrode1 Ref OFF"))
    np.testing.assert_array_equal(times, lfp_times)
    np.testing.assert_array_equal(samples, voltage[:, [3, 0]])
    ((window, at),) = shin_2019._read_lfp_windows(
        path, ("tetrode4 Ref ON",), np.array([EPOCHS[1]])
    )
    inside = (lfp_times >= EPOCHS[1][0]) & (lfp_times < EPOCHS[1][1])
    np.testing.assert_array_equal(at, lfp_times[inside])
    np.testing.assert_array_equal(window[:, 0], voltage[inside, 7])


def test_lfp_file_carries_the_sessions_stream_only_reason(synthetic, entry):
    """The LFP is in the session's whole NWB file, so it is marked stream-only.

    LFPSource.fetch then streams it unless it is cached (tested in test_lfp).
    """
    from neurospatial.datasets import shin_2019

    path, *_ = synthetic
    rec = shin_2019.load_session(entry, path)
    (file,) = rec.lfp.files
    assert file.stream_only == entry.info.stream_only != ""


def test_byte_ranges_are_retried_and_reassembled(monkeypatch):
    """Rows read by ranged requests: a reset is retried, columns are picked."""
    from neurospatial.datasets import shin_2019

    array = np.arange(40 * 3, dtype="<f8").reshape(40, 3)
    blob = b"x" * 16 + array.tobytes()
    failures = {"left": 1}

    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def urlopen(request, timeout):
        if failures["left"]:
            failures["left"] -= 1
            raise urllib.error.URLError(ConnectionResetError(54, "reset"))
        low, high = request.headers["Range"].removeprefix("bytes=").split("-")
        return _Response(blob[int(low) : int(high) + 1])

    monkeypatch.setattr(shin_2019, "_LFP_BLOCK_BYTES", 8 * 3 * 7)
    monkeypatch.setattr(shin_2019.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(shin_2019.urllib.request, "urlopen", urlopen)
    rows = shin_2019._ranged_rows("https://x", 16, 3, 5, 33, np.array([2, 0]))
    np.testing.assert_array_equal(rows, array[5:33][:, [2, 0]])


def test_refuses_a_position_series_without_its_column_names(tmp_path, entry):
    from neurospatial.datasets import shin_2019

    path = tmp_path / "session.nwb"
    _write_session(path, comments="x and y")
    with pytest.raises(ValueError, match="not the x, y and velocity columns"):
        shin_2019.load_session(entry, path)


def test_load_streams_a_stream_only_session_that_is_not_cached(
    monkeypatch, tmp_path, entry
):
    """load() reads such a session by byte range, never downloading it."""
    pytest.importorskip("pynwb")
    from neurospatial.datasets import _load, shin_2019

    assert entry.info.stream_only
    seen = {}
    monkeypatch.setattr(_load, "_stream_url", lambda e: "https://streamed")
    monkeypatch.setattr(
        _load,
        "fetch_session",
        lambda *a, **k: pytest.fail("a stream-only session was downloaded"),
    )

    def read(e, source):
        seen["source"] = source
        msg = "stop"
        raise RuntimeError(msg)

    monkeypatch.setattr(shin_2019, "load_session", read)
    with pytest.raises(RuntimeError, match="stop"):
        _load.load("shin_2019", cache=tmp_path)
    assert seen["source"] == "https://streamed"


# --------------------------------------------------------------------------
# Real sessions (DANDI 000978, read by byte range)
# --------------------------------------------------------------------------

#: "positions within 15 cm of reward wells" (STAR Methods): the template cut,
#: and here also the radius of a well visit's arrival and departure.
WELL_RADIUS = 15.0
#: Stretches within 15 cm of a well joined into one stay when the tracked point
#: stays within this distance of the well between them, cm. In the six rats'
#: trial windows the head LED leaves the 15 cm circle and comes back reaching at
#: most 33 cm from the well, or goes 76 to 108 cm down an arm and back; none
#: reaches between. 50 cm lies in that gap, about half an arm (87-99 cm on JS14).
STAY_RADIUS = 50.0
#: The paper's immobility (<= 4 cm/s) and movement (> 5 cm/s) speeds, cm/s.
IMMOBILE = 4.0
MOVING = 5.0
#: Unit inclusion and place cells: >= 100 spikes in each session, peak >= 3 Hz.
MIN_SPIKES = 100
PLACE_PEAK = 3.0
#: Linearized maps: Gaussian 4 cm SD, occupancy > 20 ms (2 cm bins: params).
MAP_BANDWIDTH = 4.0
MIN_OCCUPANCY = 0.02
#: Replay: 10 ms bins; the four W-maze trajectories by start and end well.
REPLAY_BIN = 0.01
PATHS = {"1-2": (1, 2), "2-1": (2, 1), "1-3": (1, 3), "3-1": (3, 1)}
SEED = 2019
#: The lab code's sampling: 10,000 samples, R-squared averaged over 500
#: draws, 1,500 shuffles.
LAB_SAMPLES = 10_000
LAB_RESAMPLES = 500
LAB_SHUFFLES = 1500


def _stays(distance):
    """Each stay at a well, as positions in ``distance`` of its samples within 15 cm.

    A stay is a stretch of samples within 50 cm of the well (``STAY_RADIUS``)
    that comes within 15 cm of it (``WELL_RADIUS``): the head LED swings out of
    the 15 cm circle and back during a stay, while a rat that goes down the arm
    passes 50 cm. Its first and last sample within 15 cm are its arrival and
    departure.
    """
    near = np.flatnonzero(distance <= WELL_RADIUS)
    stays = [
        near[(near >= lo) & (near < stop)]
        for lo, stop in run_sample_bounds(distance <= STAY_RADIUS)
    ]
    return [stay for stay in stays if stay.size]


def _entry_exit(speed, arrival, departure):
    """Samples of well entry and exit for a stay from ``arrival`` to ``departure``.

    Entry is the first sample from arrival with speed <= 4 cm/s ("the first
    time point when the speed fell below 4 cm/s before the arrival trigger"),
    exit the first sample of the last stretch above 4 cm/s that reaches
    departure, or the first above 4 cm/s after it ("the first time point when
    the speed rose above 4 cm/s after the departure trigger"). A stay with no
    sample at or below 4 cm/s has entry and exit at its arrival.
    """
    still = np.flatnonzero(speed[arrival : departure + 1] <= IMMOBILE)
    if not still.size:
        return arrival, arrival
    begin = arrival + still[0]
    if speed[departure] <= IMMOBILE:
        after = np.flatnonzero(speed[departure:] > IMMOBILE)
        end = departure + after[0] if after.size else speed.size - 1
    else:
        end = begin + run_sample_bounds(speed[begin : departure + 1] > IMMOBILE)[-1, 0]
    return begin, end


def _search_starts(rec, table):
    """Each trial's run epoch, and where the search for its start-well stay begins.

    The previous trial's start, or the run epoch's start for an epoch's first
    trial.
    """
    run = np.asarray(rec.epochs["run"])
    starts = table["start_time"].to_numpy()
    epoch_of = np.searchsorted(run[:, 0], starts, side="right") - 1
    same = np.r_[False, epoch_of[1:] == epoch_of[:-1]]
    return epoch_of, np.where(same, np.r_[starts[0], starts[:-1]], run[epoch_of, 0])


def _well_visits(rec, speed):
    """The immobility period at the start well of each trial (our reading).

    The infrared beam times are not in the file. The rat's stay at the well is
    its last stay (``_stays``) before the trial starts, searched from the
    previous trial's start (or the run epoch's); entry and exit are
    ``_entry_exit``'s. An epoch's first trial starts at the epoch's start, so
    nothing is searched and it has no visit: no time on the maze comes before
    it.

    Returns
    -------
    pandas.DataFrame
        One row per trial: ``epoch``, ``well``, ``correct``, ``entry``, ``exit``
        (s, NaN where the rat is never within 15 cm of the well) and
        ``duration``.
    """
    import pandas as pd

    t, pos = rec.times, rec.positions
    table = rec.trials.intervals_table().sort_values("start_time")
    table = table.reset_index(drop=True)
    epoch_of, firsts = _search_starts(rec, table)
    rows = []
    for j, trial in table.iterrows():
        well = int(trial["start_well"])
        k = np.flatnonzero((t >= firsts[j]) & (t < trial["start_time"]))
        entry = leave = np.nan
        centre = rec.env.regions[f"well_{well}"].data
        if stays := _stays(np.linalg.norm(pos[k] - centre, axis=1)):
            begin, end = _entry_exit(speed, k[stays[-1][0]], k[stays[-1][-1]])
            entry, leave = t[begin], t[end]
        rows.append(
            {
                "epoch": int(epoch_of[j]),
                "well": well,
                "correct": bool(trial["correct"] == 1),
                "entry": entry,
                "exit": leave,
            }
        )
    visits = pd.DataFrame(rows)
    visits["duration"] = visits["exit"] - visits["entry"]
    return visits


def _trajectory_windows(rec, speed):
    """Each correct trial's run from its start well to its end well (our reading).

    "Completed trials ..., i.e., linearized trajectories starting from and
    ending at reward wells, were used for replay and reactivation analyses",
    and "Only behaviorally correct trials were included for replay and
    reactivation analyses" (STAR Methods). The file's trial rows run from
    leaving one well to leaving the next, so they are not used as windows. A
    window runs from the well exit at the start well to the well entry at the
    end well, the paper's exit and entry with the beam replaced as for the
    visits (``_stays``, ``_entry_exit``): the end well's stay is the first one
    that begins after the rat first comes within 15 cm of the start well, and
    the start well's stay the last one that ends before it. The search runs
    from the previous trial's start (or the run epoch's) to the trial's stop,
    so an epoch's first trial, which starts at the epoch's start, is included.
    A correct trial outside the four trajectories (five of the six rats have
    one from the centre well back to it, an epoch's first trial) has none.

    Returns
    -------
    pandas.DataFrame
        One row per correct trial of the four paths with both stays: ``epoch``, ``path``
        (``PATHS`` key), ``start`` and ``stop`` (s).
    """
    import pandas as pd

    t, pos = rec.times, rec.positions
    table = rec.trials.intervals_table().sort_values("start_time")
    table = table.reset_index(drop=True)
    epoch_of, firsts = _search_starts(rec, table)
    names = {wells: name for name, wells in PATHS.items()}
    rows = []
    for j, trial in table.iterrows():
        a, b = int(trial["start_well"]), int(trial["end_well"])
        if trial["correct"] != 1 or (a, b) not in names:
            continue
        k = np.flatnonzero((t >= firsts[j]) & (t <= trial["stop_time"]))
        at_start, at_end = (
            _stays(np.linalg.norm(pos[k] - rec.env.regions[f"well_{w}"].data, axis=1))
            for w in (a, b)
        )
        if not at_start:
            continue
        ends = [stay for stay in at_end if stay[0] > at_start[0][0]]
        if not ends:
            continue
        before = [stay for stay in at_start if stay[-1] < ends[0][0]]
        if not before:
            continue
        _, leave = _entry_exit(speed, k[before[-1][0]], k[before[-1][-1]])
        arrive, _ = _entry_exit(speed, k[ends[0][0]], k[ends[0][-1]])
        rows.append(
            {
                "epoch": int(epoch_of[j]),
                "path": names[(a, b)],
                "start": t[leave],
                "stop": t[arrive],
            }
        )
    return pd.DataFrame(rows, columns=["epoch", "path", "start", "stop"])


def _trajectory_envs(rec, cut):
    """Each trajectory from well to well on the loader's W-maze, ``cut`` cm off each end."""
    import networkx as nx

    from neurospatial import Environment
    from neurospatial.datasets import shin_2019
    from neurospatial.datasets._recording import tracked_mask
    from neurospatial.datasets._tracks import nearest_segment

    run = np.asarray(rec.epochs["run"])
    samples = rec.positions[
        times_in_intervals(run, rec.times) & tracked_mask(rec.positions)
    ]
    nodes = shin_2019._fit_w_maze(samples)  # the loader's fit, deterministic
    distance = nearest_segment(
        samples,
        np.array([nodes[a] for a, _ in shin_2019._EDGES]),
        np.array([nodes[b] for _, b in shin_2019._EDGES]),
    ).distance
    width = max(2 * float(np.quantile(distance, 0.99)), shin_2019.TRACK_WIDTH)
    envs = {}
    for name, (start, end) in PATHS.items():
        a, b = nodes[f"well_{start}"], nodes[f"base_{start}"]
        c, d = nodes[f"base_{end}"], nodes[f"well_{end}"]
        corners = [
            a + (b - a) * cut / np.linalg.norm(b - a),
            b,
            c,
            d + (c - d) * cut / np.linalg.norm(c - d),
        ]
        graph = nx.Graph()
        for k, xy in enumerate(corners):
            graph.add_node(k, pos=tuple(float(v) for v in xy))
        edges = [(0, 1), (1, 2), (2, 3)]
        for u, v in edges:
            graph.add_edge(
                u, v, distance=float(np.linalg.norm(corners[u] - corners[v]))
            )
        envs[name] = Environment.from_graph(
            graph, edges, bin_size=rec.params["bin_size"], units="cm", track_width=width
        )
    return envs


def _stable_ca1(rec):
    """Positions of CA1 units with >= 100 spikes in every run epoch."""
    run = np.asarray(rec.epochs["run"])
    kept = [
        k
        for k, (train, area) in enumerate(
            zip(rec.spike_times, rec.units["brain_region"], strict=True)
        )
        if area == "CA1"
        and np.all(
            np.searchsorted(train, run[:, 1]) - np.searchsorted(train, run[:, 0])
            >= MIN_SPIKES
        )
    ]
    return np.array(kept, dtype=int)


def _templates(rec, envs, speed, cells, epoch, swrs, windows):
    """Each trajectory's linearized rate maps in one run epoch, where it was run.

    The trajectory's windows in the epoch (``windows``, from
    ``_trajectory_windows``), without the epoch's SWRs (``swrs``, sorted
    ``(start, stop)`` rows, s): "all SWR times excluded" (STAR Methods).
    """
    from neurospatial import compute_spatial_rates
    from neurospatial._intervals import intersect_intervals

    start, stop = np.asarray(rec.epochs["run"])[epoch]
    between = np.column_stack([np.r_[start, swrs[:, 1]], np.r_[swrs[:, 0], stop]])
    between = between[between[:, 1] > between[:, 0]]
    rates = {}
    for name in PATHS:
        rows = windows[(windows["epoch"] == epoch) & (windows["path"] == name)][
            ["start", "stop"]
        ].to_numpy(dtype=float)
        if not len(rows):  # not run correctly in this session: no template
            continue
        rates[name] = compute_spatial_rates(
            envs[name],
            [rec.spike_times[k] for k in cells],
            rec.times,
            rec.positions,
            epochs=intersect_intervals(rows, between),
            method="binned",
            bandwidth=MAP_BANDWIDTH,
            min_occupancy=MIN_OCCUPANCY,
            speed=speed,
            min_speed=MOVING,
        )
    return rates


def _lab_code_p(posterior, positions, counts, rng):
    """The line-fit p-value of the Jadhav lab's code, for one trajectory.

    ``ProcessData/jds_replay_decoding_CA1_M.m`` of JadhavLab/PrefrontalRipples
    at 72f0f3e841117c5979d0f68624ed8f4a1a17b550 (written for Shin & Jadhav
    2024; no code of the 2019 paper is public) is a sleep-replay script (15 ms
    bins, no well cut, sleep SWRs). Only its line-fit sampling and p-value are
    reproduced here, to measure how they change verdicts: the
    posterior of the bins with spikes, normalized within the trajectory;
    10,000 samples in all, each time bin drawn in proportion to its spike
    count and a position from its posterior; R-squared of position on bin
    number averaged over 500 such draws; 1,500 shuffles of the order of the
    bins with spikes, each drawn once; p the share of shuffles with a larger
    R-squared, with no +1. Drawing the samples is drawing how many fall in
    each time bin, then in each position bin; R-squared needs only their sums.

    Parameters
    ----------
    posterior : ndarray, shape (n_time, n_bins)
        The trajectory's conditional posterior.
    positions : ndarray, shape (n_bins,)
        Each bin's position along the trajectory, cm.
    counts : ndarray, shape (n_time,)
        Spikes per time bin.
    rng : numpy.random.Generator

    Returns
    -------
    float
    """
    keep = (counts > 0) & (posterior.sum(axis=1) > 0)
    if keep.sum() < 2:
        return 1.0
    rows = posterior[keep] / posterior[keep].sum(axis=1, keepdims=True)
    weights = counts[keep] / counts[keep].sum()
    times = np.flatnonzero(keep).astype(float)

    def r2(n_draws, order):
        samples = rng.multinomial(LAB_SAMPLES, weights, size=n_draws)
        placed = rng.multinomial(samples, rows)
        sy, syy = placed @ positions, placed @ positions**2
        sx, sxx = (samples * order).sum(axis=1), (samples * order**2).sum(axis=1)
        sxy = (sy * order).sum(axis=1)
        sy, syy = sy.sum(axis=1), syy.sum(axis=1)
        cov = sxy - sx * sy / LAB_SAMPLES
        spread = (sxx - sx**2 / LAB_SAMPLES) * (syy - sy**2 / LAB_SAMPLES)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.nan_to_num(cov**2 / spread)

    observed = float(np.mean(r2(LAB_RESAMPLES, times[None, :])))
    orders = np.array([rng.permutation(times) for _ in range(LAB_SHUFFLES)])
    return float(np.mean(r2(LAB_SHUFFLES, orders) > observed))


def _judge(job):
    """SHIN_2019 on one candidate's joint decode, and the lab code's verdict."""
    from neurospatial.decoding import decode_jointly
    from neurospatial.replay import detect_replay
    from neurospatial.replay.methods import SHIN_2019

    envs, rates, counts, centers, seed = job
    joint = decode_jointly(envs, counts, rates, dt=REPLAY_BIN, times=centers)
    result = detect_replay(
        envs,
        joint,
        centers,
        replay_method=SHIN_2019,
        spike_counts=counts,
        rng=np.random.default_rng(seed),
    )
    rng = np.random.default_rng([*seed, 72])
    lab = [
        _lab_code_p(
            np.asarray(joint.conditional[name].posterior),
            env.to_linear(env.bin_centers),
            counts.sum(axis=1),
            rng,
        )
        for name, env in envs.items()
        if name in rates
    ]
    return bool(result.is_replay), min(lab) < SHIN_2019.alpha


def _per_visit(session, *, workers=3):
    """Shin et al. 2019's per-visit counts on one rat, as the worked result defines them.

    Returns
    -------
    dict
        ``visits`` (the correct trials' visits, with ``swrs``, ``candidates``
        and ``replay`` counted by event start), ``n_place_cells`` per run
        epoch, the session's ``n_swrs``, ``n_candidates`` and ``n_judged``,
        ``n_windows`` (the template windows, ``_trajectory_windows``) and
        ``untraveled`` (the (epoch, path) pairs with no template).
    """
    import dataclasses
    import multiprocessing
    import warnings
    from concurrent.futures import ProcessPoolExecutor

    import ripple_detection as rd
    from ripple_detection.literature_methods import Recording as Signals
    from ripple_detection.literature_methods import bounds, shin_2019

    from neurospatial.behavior import compute_speed
    from neurospatial.datasets import load
    from neurospatial.datasets import shin_2019 as loader
    from neurospatial.datasets._load import _session_entry, _stream_url
    from neurospatial.datasets._ripple import event_rows, spike_counts

    rec = load("shin_2019", session)
    speed = np.asarray(
        compute_speed(
            rec.times, rec.positions, smooth_window=rec.params["speed_smooth_window"]
        )
    )
    visits = _well_visits(rec, speed)
    visits = visits[visits["correct"] & visits["entry"].notna()].reset_index(drop=True)
    trajectories = _trajectory_windows(rec, speed)
    envs = _trajectory_envs(rec, WELL_RADIUS)
    # The 3 Hz peak is read from the whole linearized maps, before the 15 cm cut
    # (the lab code tests max(linfield_hp) >= 3 before zeroing the well bins).
    whole = _trajectory_envs(rec, 0.0)
    stable = _stable_ca1(rec)
    ca1 = rec.units[rec.units["brain_region"] == "CA1"]
    channels = tuple(f"tetrode{k} Ref ON" for k in sorted(set(ca1["tetrode"])))
    run = np.asarray(rec.epochs["run"])
    windows = loader._read_lfp_windows(
        _stream_url(_session_entry("shin_2019", session)), channels, run
    )
    swrs, candidates, unbounded, jobs, n_place, missing = [], [], [], [], [], []
    for epoch, (samples, times) in enumerate(windows):
        counts = spike_counts(
            [rec.spike_times[k] for k in stable], times, sampling_rate=loader.LFP_RATE
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            signals = Signals.from_arrays(
                times,
                loader.LFP_RATE,
                lfps=samples,
                multiunit=counts,
                speed=np.interp(times, rec.times, speed),
            )
            found = bounds(shin_2019(signals))
            rates = _templates(rec, whole, speed, stable, epoch, found, trajectories)
            peak = np.nanmax(
                [np.nanmax(r.firing_rates, axis=1) for r in rates.values()], axis=0
            )
            place = np.flatnonzero(peak >= PLACE_PEAK)
            n_place.append(int(place.size))
            missing.extend((epoch, name) for name in PATHS if name not in rates)
            chosen = bounds(
                shin_2019(
                    dataclasses.replace(signals, place_cells=peak >= PLACE_PEAK),
                    stage="decoding_candidates",
                )
            )
            # The paper states no minimum time above 3 SD; the detector's 15 ms
            # is Karlsson & Frank 2009's.
            unbounded.append(
                bounds(
                    rd.Karlsson_ripple_detector(
                        signals.time,
                        signals.filtered((150.0, 250.0)),
                        signals.speed,
                        signals.fs,
                        speed_threshold=IMMOBILE,
                        minimum_duration=0.0,
                    )
                )
            )
        del signals, counts
        swrs.append(found)
        candidates.append(chosen)
        inside = np.zeros(len(chosen), dtype=bool)
        mine = visits[visits["epoch"] == epoch]
        for entry, leave in zip(mine["entry"], mine["exit"], strict=True):
            inside |= (chosen[:, 0] >= entry) & (chosen[:, 0] < leave)
        place_rates = _templates(
            rec, envs, speed, stable[place], epoch, found, trajectories
        )
        trains = [rec.spike_times[stable[k]] for k in place]
        for index, (start, stop) in enumerate(chosen[inside]):
            spikes, centers = event_rows(
                trains, start, stop, time_bin=REPLAY_BIN, step=REPLAY_BIN
            )
            jobs.append(
                (
                    {name: envs[name] for name in place_rates},
                    place_rates,
                    spikes,
                    centers,
                    [SEED, epoch, index],
                    start,
                )
            )
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        verdicts = list(pool.map(_judge, [job[:5] for job in jobs]))
    starts = np.array([job[5] for job in jobs])
    ours = np.array([verdict[0] for verdict in verdicts], dtype=bool)
    lab = np.array([verdict[1] for verdict in verdicts], dtype=bool)

    def count(starts):
        return [
            int(np.sum((starts >= a) & (starts < b)))
            for a, b in zip(visits["entry"], visits["exit"], strict=True)
        ]

    visits["swrs"] = count(np.concatenate(swrs)[:, 0])
    visits["candidates"] = count(np.concatenate(candidates)[:, 0])
    visits["replay"] = count(starts[ours])
    visits["replay_lab_code"] = count(starts[lab])
    visits["swrs_no_minimum"] = count(np.concatenate(unbounded)[:, 0])
    return {
        "visits": visits,
        "ours_only": int(np.sum(ours & ~lab)),
        "lab_code_only": int(np.sum(lab & ~ours)),
        "n_place_cells": n_place,
        "n_swrs": int(sum(len(e) for e in swrs)),
        "n_candidates": int(sum(len(e) for e in candidates)),
        "n_judged": len(jobs),
        "n_windows": len(trajectories),
        "untraveled": missing,
        "swr_rows": np.concatenate(swrs),
        "rec": rec,
    }


def _swr_modulation(rec, swrs):
    """Each unit's rate inside the SWRs over its rate in the run epochs."""
    run = np.asarray(rec.epochs["run"])
    inside = float(np.sum(swrs[:, 1] - swrs[:, 0]))
    total = float(np.sum(run[:, 1] - run[:, 0]))

    def spikes_in(train, rows):
        return int(
            np.sum(
                np.searchsorted(train, rows[:, 1]) - np.searchsorted(train, rows[:, 0])
            )
        )

    return np.array(
        [
            (spikes_in(train, swrs) / inside)
            / max(spikes_in(train, run) / total, 1e-12)
            for train in rec.spike_times
        ]
    )


# The files' devices carry the empty 'manufacturer' field pynwb now deprecates.
NWB_DEVICE_DEPRECATION = pytest.mark.filterwarnings(
    "ignore:The 'manufacturer' field is deprecated:DeprecationWarning"
)


@pytest.mark.realdata
@NWB_DEVICE_DEPRECATION
def test_loads_default_session(session_entry, assert_default_session):
    """JS14 by byte range: 72 units by tetrode, 298 trials, 8 run epochs, the W-maze."""
    from neurospatial.datasets import load

    rec = load("shin_2019")
    assert_default_session(rec, session_entry("shin_2019"))
    assert rec.provenance.url.startswith("https://api.dandiarchive.org/")
    assert rec.units["brain_region"].value_counts().to_dict() == {"CA1": 52, "PFC": 20}
    assert rec.times.size == 501_461
    assert rec.sampling_rate == pytest.approx(32.5733, rel=1e-5)
    assert len(rec.trials) == 298
    assert int(rec.trials.intervals_table()["correct"].sum()) == 258
    assert rec.epochs["run"].shape == (8, 2)
    assert rec.epochs["rest"].shape == (9, 2)
    assert len(rec.lfp.channels) == 62
    text = {c.text.split(":")[0]: c for c in rec.conversions}
    assert "a median 1.005 times that speed" in text["speed"].evidence
    assert "96.3% of samples at the paper's 4 cm/s" in text["speed"].evidence
    assert "Read as rows here: CA1 31, PFC 41" in text["units"].evidence
    assert "a median 16.0 cm/s" in text["trials"].evidence
    assert "a median 18.2 cm from the end of its end well's arm" in (
        text["trials"].evidence
    )
    assert (
        "start_well 'well ID at trajectory start (Well-1 Center; Well-2 Left; "
        "Well-3 Right)'" in text["trials"].evidence
    )
    assert "track_width 34.7 cm" in text["environment"].text
    assert any("for 35 of the 72 units here" in t for t in rec.watch_outs)
    assert any("75% of the tracked samples of the rest" in t for t in rec.watch_outs)


@pytest.mark.realdata
@NWB_DEVICE_DEPRECATION
def test_units_read_as_rows_would_sit_on_the_reference_tetrode():
    """Read as electrode rows, 6 of JS14's units would sit on its CA1 reference.

    The value 26 names row 26, tetrode 14's Ref OFF channel. Tetrode 14's two
    LFP channels are equal, as a reference tetrode's are, while another CA1
    tetrode's differ; read as tetrode numbers no unit is on tetrode 14. Rows
    would also put the units of values 5, 9 and 17 on Ref ON channels and the
    others on Ref OFF channels. Reads the tables and 1 s of LFP by byte range.
    """
    from neurospatial.datasets._fetch import open_nwb
    from neurospatial.datasets._load import _session_entry, _stream_url
    from neurospatial.datasets.shin_2019 import _channel_names, _direct

    entry = _session_entry("shin_2019", "sub-JDS-SingleDay-JS14")
    with open_nwb(_direct(_stream_url(entry))) as nwb:
        electrodes = nwb.electrodes.to_dataframe().reset_index(drop=True)
        values = np.asarray(nwb.units.electrodes.data[:], dtype=int)
        series = nwb.processing["ecephys"]["LFP"]["ElectricalSeries"]
        columns = {
            name: k
            for k, name in enumerate(
                np.array(_channel_names(electrodes))[series.electrodes.data[:]]
            )
        }
        second = np.asarray(series.data[1_000_000:1_001_500], dtype=np.float64)
    rows = electrodes.iloc[values]
    assert int(np.sum(values == 26)) == 6
    assert set(rows["group_name"][values == 26]) == {"tetrode14"}
    assert 14 not in values
    reference = second[:, columns["tetrode14 Ref ON"]]
    np.testing.assert_array_equal(reference, second[:, columns["tetrode14 Ref OFF"]])
    other = (
        second[:, columns["tetrode5 Ref ON"]] - second[:, columns["tetrode5 Ref OFF"]]
    )
    assert np.std(other) > 1.0
    on = sorted(set(values[(rows["label"] == "Ref ON").to_numpy()].tolist()))
    assert on == [5, 9, 17]


def _summary(visits):
    """The per-visit means and SDs and the shares with two or more events."""
    return {
        "n_visits": len(visits),
        **{
            name: (
                round(float(visits[column].mean()), 3),
                round(float(visits[column].std()), 3),
            )
            for name, column in (
                ("immobility_s", "duration"),
                ("swrs", "swrs"),
                ("candidates", "candidates"),
                ("replay", "replay"),
                ("replay_lab_code", "replay_lab_code"),
                ("swrs_no_minimum", "swrs_no_minimum"),
            )
        },
        "share_two_swrs": round(float(np.mean(visits["swrs"] >= 2)), 3),
        "share_two_candidates": round(float(np.mean(visits["candidates"] >= 2)), 3),
    }


def _criterion(summary):
    """Which of the six fixed conditions hold, by name."""
    from neurospatial.datasets import shin_2019

    paper = shin_2019.PAPER_PER_VISIT
    held = {
        name: abs(summary[name][0] - paper[name][0]) <= paper[name][1] / 2
        for name in ("immobility_s", "swrs", "candidates", "replay")
    }
    for name in ("share_two_swrs", "share_two_candidates"):
        held[name] = abs(summary[name] - paper[name]) <= 0.10
    return held


@pytest.fixture(scope="module")
def js14():
    pytest.importorskip("ripple_detection.literature_methods")
    return _per_visit("sub-JDS-SingleDay-JS14")


@pytest.mark.realdata
@NWB_DEVICE_DEPRECATION
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_per_visit_counts_on_js14(js14):
    """JS14's per-visit numbers, as recorded; reads 5.5 GB of LFP by byte range."""
    from neurospatial.datasets import shin_2019

    recorded = shin_2019.PER_VISIT["JS14"]
    summary = _summary(js14["visits"])
    assert summary == recorded["summary"]
    assert js14["n_place_cells"] == recorded["n_place_cells"]
    assert js14["n_swrs"] == recorded["n_swrs"]
    assert js14["n_candidates"] == recorded["n_candidates"]
    assert js14["n_judged"] == recorded["n_judged"]
    assert js14["n_windows"] == recorded["n_windows"]
    assert _criterion(summary) == recorded["criterion"]


@pytest.mark.realdata
@NWB_DEVICE_DEPRECATION
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_lab_code_changes_verdicts_both_ways_on_js14(js14):
    """The Jadhav lab's line-fit p-value against SHIN_2019 on the same candidates."""
    from neurospatial.datasets import shin_2019

    recorded = shin_2019.PER_VISIT["JS14"]
    assert js14["ours_only"] == recorded["ours_only"]
    assert js14["lab_code_only"] == recorded["lab_code_only"]


@pytest.mark.realdata
@NWB_DEVICE_DEPRECATION
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ca1_units_fire_in_swrs_and_pfc_units_do_not(js14):
    """With the units' areas read by tetrode, CA1 units fire more in SWRs, PFC units not.

    Pins the median ratio by area under the tetrode reading only; it does not
    compare with the row reading (see
    ``test_units_read_as_rows_would_sit_on_the_reference_tetrode``).
    """
    from neurospatial.datasets import shin_2019

    rec = js14["rec"]
    ratio = _swr_modulation(rec, js14["swr_rows"])
    area = rec.units["brain_region"].to_numpy()
    recorded = shin_2019.PER_VISIT["JS14"]["swr_modulation"]
    assert np.median(ratio[area == "CA1"]) == pytest.approx(recorded["CA1"], abs=1e-3)
    assert np.median(ratio[area == "PFC"]) == pytest.approx(recorded["PFC"], abs=1e-3)
    assert np.max(ratio[area == "PFC"]) < 2.0


@pytest.mark.realdata
@pytest.mark.slow
@NWB_DEVICE_DEPRECATION
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_per_visit_counts_of_the_six_rats():
    """The worked result: the paper's six rats pooled; reads about 40 GB by byte range."""
    import pandas as pd

    from neurospatial.datasets import shin_2019

    pytest.importorskip("pynwb")
    pytest.importorskip("ripple_detection.literature_methods")
    frames = []
    for rat in shin_2019.PAPER_RATS:
        result = _per_visit(f"sub-JDS-SingleDay-{rat}")
        recorded = shin_2019.PER_VISIT[rat]
        summary = _summary(result["visits"])
        assert summary == recorded["summary"], rat
        assert _criterion(summary) == recorded["criterion"], rat
        for key in (
            "n_place_cells",
            "n_swrs",
            "n_candidates",
            "n_judged",
            "n_windows",
            "ours_only",
            "lab_code_only",
        ):
            assert result[key] == recorded[key], (rat, key)
        ratio = _swr_modulation(result["rec"], result["swr_rows"])
        area = result["rec"].units["brain_region"].to_numpy()
        for region in ("CA1", "PFC"):
            assert np.median(ratio[area == region]) == pytest.approx(
                recorded["swr_modulation"][region], abs=1e-3
            ), (rat, region)
        frames.append(result["visits"])
    summary = _summary(pd.concat(frames))
    recorded = shin_2019.PER_VISIT["pooled"]
    assert summary == recorded["summary"]
    assert _criterion(summary) == recorded["criterion"]
    assert shin_2019.WORKED_RESULT["attempted"]["value"] == summary["replay"][0]
