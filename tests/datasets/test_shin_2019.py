"""Shin et al. (2019), DANDI 000978: synthetic NWB files and the real sessions."""

from __future__ import annotations

import datetime
import io
import itertools
import urllib.error
import warnings

import numpy as np
import pytest

from neurospatial._intervals import run_sample_bounds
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
PATHS = {"1-2": (1, 2), "2-1": (2, 1), "1-3": (1, 3), "3-1": (3, 1)}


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
