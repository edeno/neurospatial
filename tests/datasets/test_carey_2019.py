"""Carey et al. (2019), DataLad MotivationalT: synthetic files, and the real session.

The real-data tests hold the validation against the paper's own candidate
events. The paper's candidate files are in its code
repository (github.com/vandermeerlab/papers, Git LFS), whose license speaks of
software and not of data, so they are downloaded here, pinned by SHA-256, and
not redistributed. Each stores the paper's joint score sample by sample
(``evt.data``), which lets the score be compared before any event logic.
"""

from __future__ import annotations

import dataclasses
import struct

import numpy as np
import pytest
from scipy.io import savemat

from neurospatial._intervals import times_in_intervals
from neurospatial.datasets import carey_2019, load
from neurospatial.datasets._catalog import sessions
from neurospatial.datasets._neuralynx import (
    HEADER_BYTES,
    SAMPLES_PER_RECORD,
)

SESSION = "R050-2014-03-29"
CONV = (2.5, 2.0)
VIDEO_HZ = 30.0
#: The paper's candidate file for the default session, at its code's last commit.
PAPERS_COMMIT = "3aebc8e454c3b863b68c20c57421e6c16a6e809b"
#: SHA-256 of each paper session's candidate zip, from its Git LFS pointer.
CANDIDATES_SHA256 = {
    "R042-2013-08-17": "c48aa5667ad786603c9112b7fe8f069a56d4ecbbbad5752d0f63c2d394b46b36",
    "R042-2013-08-18": "b55c56f3ca2e5e94bd3d0fee1c7fa56127dcf2930c3ae0398cf0fdbd188f29fe",
    "R042-2013-08-19": "0c36308706a886276090377be6495361e01353bc23ad42b98b7fe99043c53489",
    "R042-2013-08-20": "f81327c025c1d30ddd146d81ea14ffa57a05e835e39c84a5b9535d2f0ec72b88",
    "R042-2013-08-21": "9e0beed6b0614b19adf7886419383e06d0f59aeba3cbbbc54ec939c45d23519e",
    "R044-2013-12-21": "889cf35b52f4294a2965cff88862d11768d394ba865fe898c9730cb7c3037d4f",
    "R044-2013-12-22": "c3b8cd641992704470354a7550f2bf92ed80bf5f751cd02454d017c6f1998d89",
    "R050-2014-03-29": "567fd61bbb37c012e9ab4d31ccddd1cf4d19f5182190ec9617797fc16fb4776f",
    "R050-2014-03-30": "c55d9f52149df7031843173f5b42a82923f66785da012653f5823eb5c7b4ce4c",
    "R050-2014-03-31": "c60d0b2bbe5c8d72a803e82d40cdb0206e0bec91df69ed830ae39363bf9777f0",
    "R050-2014-04-01": "e8129a1f017a2a5420d6dbfc0e7327bf53fae4d8ad6ea3f31e632b1311605113",
    "R050-2014-04-02": "795e521953f07c30e248835e353ab34e375065cfc0286f6c18a81a13e60ba3a4",
    "R050-2014-04-03": "db1cb57a2834c7a5f9cadb000dcd58ddec3155de1f22232765c37eceaccd685d",
    "R064-2015-04-18": "a009ac912b3ad581165cf4a7170861e456cc6b85436c861fd931cd3fd0d85e2a",
    "R064-2015-04-19": "c0fbc26c8e51d511129fa7901775a9f860631ba7ed9afacd6bb1e9717f203418",
    "R064-2015-04-20": "72fa949566b51040bc9816236b7b9741dd3bc3329b926fcd56edf21d651520bb",
    "R064-2015-04-21": "06e5338780557ce33d310d314557219d78f15681a0ff808646054521cb211d36",
    "R064-2015-04-22": "f02c5f03c9c2551ab7c1fc38602b050542f02ed85f74810135ac79ef78e69856",
    "R064-2015-04-23": "38de21b30968002e733eab2043c11bdc5dd93a63d13d9cb9772ecb5bf4f872e7",
}

KEYS = """
ExpKeys.RestrictionType = 'food'; % note, 'what' was *withheld*
ExpKeys.Session = 'standard'; % 'pit', 'reversal\xe9
ExpKeys.Layout = 'foodLeft'; % 'foodRight'
ExpKeys.Pedestal = 'R'; % 'L'
ExpKeys.waterVolume = [];
ExpKeys.badTrials = [2]; % interfered with
ExpKeys.pathlength = 334; % in cm; distance from start to finish
ExpKeys.patharms = 254; % in cm
ExpKeys.realTrackDims = [139 185]; % x width and y width
ExpKeys.convFact = [2.5 2]; % x and y
ExpKeys.prerecord = [0 10]; % timestamps for prerecord
ExpKeys.task = [12.5 60]; % timestamps for task
ExpKeys.postrecord = [62 70]; % timestamps for postrecord
ExpKeys.goodSWR = {'R050-2014-03-29-CSC03a.ncs' 'R050-2014-03-29-CSC04a.ncs'}; % best first
ExpKeys.goodTheta = ExpKeys.goodSWR; % same channels
"""


def _iv(rows) -> dict:
    rows = np.asarray(rows, dtype=float)
    return {"tstart": rows[:, 0], "tend": rows[:, 1]}


def _paths():
    """The drawn trajectories, cm: a 100 cm stem and two bent 60 cm arms."""
    stem = np.column_stack([np.linspace(0, 100, 200), np.full(200, 50.0)])
    out = np.column_stack([np.full(100, 100.0), np.linspace(0, 40, 100)])
    across = np.column_stack([np.linspace(100, 80, 60), np.full(60, 40.0)])
    arm = np.vstack([out[1:], across])
    return (
        np.vstack([stem, arm * [1, -1] + np.array([0, 50])]),
        np.vstack([stem, arm + np.array([0, 50])]),
    )


def _write_video(path, xy, times) -> None:
    body = b"".join(
        struct.pack("<HHHQ", 0x800, 0x1000, 1800, round(t * 1e6))
        + bytes(400 * 4)
        + struct.pack("<hiii", 0, int(x), int(y), 0)
        + bytes(50 * 4)
        for (x, y), t in zip(xy, times, strict=True)
    )
    path.write_bytes(b"-SamplingFrequency 29.97\n".ljust(HEADER_BYTES, b"\0") + body)


def _write_events(path, rows) -> None:
    records = b"".join(
        struct.pack("<hhhQhhhhh", 0, 0, 0, round(time * 1e6), 11, 0, 0, 0, 0)
        + bytes(8 * 4)
        + text.encode().ljust(128, b"\0")
        for time, text in rows
    )
    path.write_bytes(bytes(HEADER_BYTES) + records)


def _write_t(path, seconds) -> None:
    ticks = np.round(np.asarray(seconds) / 1e-4).astype(">u4")
    path.write_bytes(b"%%BEGINHEADER\n% T-file\n%%ENDHEADER\n" + ticks.tobytes())


@pytest.fixture
def session(tmp_path):
    """A session's folder and its registry entry."""
    folder = tmp_path / "carey_2019" / SESSION
    folder.mkdir(parents=True)
    (folder / "R050_2014_03_29_keys.m").write_bytes(KEYS.encode("latin-1"))
    left, right = _paths()
    trials = [[15.0, 20.0], [30.0, 35.0], [45.0, 50.0]]
    rests = [[22.0, 28.0], [37.0, 43.0], [52.0, 58.0]]
    centres = np.linspace(1.0, 9.0, 50)
    metadata = {
        "taskvars": {
            "trial_iv": _iv(trials),
            "trial_iv_L": _iv([trials[0], trials[2]]),
            "trial_iv_R": _iv(trials[1:2]),
            "rest_iv": _iv(rests),
            "rest_iv_pedL": _iv([rests[0], rests[2]]),
            "rest_iv_pedR": _iv(rests[1:2]),
            "sequence": np.array(["L", "R", "L"], dtype=object),
        },
        "coord": {
            "coordL_cm": left.T,
            "coordR_cm": right.T,
            "coordL": (left * CONV).T,
            "coordR": (right * CONV).T,
            "chp_cm": left[199],
            "chp": left[199] * CONV,
        },
        "SWRtimes": _iv(np.column_stack([centres - 0.04, centres + 0.04])),
        "SWRfreqs": {"freqs1": np.zeros(60)},
    }
    savemat(folder / f"{SESSION}-metadata.mat", {"metadata": metadata})
    times = np.arange(0.0, 70.0, 1 / VIDEO_HZ)
    frame = np.linspace(0, 1, times.size)[:, None]
    cm = left[0] + frame * (left[-1] - left[0])
    xy = np.round(cm * CONV).astype(int) + 1
    xy[5] = 0  # a frame the tracker missed
    _write_video(folder / "VT1.nvt", xy, times)
    _write_events(
        folder / f"{SESSION}-Events.nev",
        [
            (0.0, "Starting Recording"),
            (15.5, carey_2019.EVENT_TEXTS["center_photobeam"]),
            (19.0, carey_2019.EVENT_TEXTS["food_dispensed"]),
        ],
    )
    _write_t(folder / f"{SESSION}-TT05_2.t", np.arange(1.0, 69.0, 0.5))
    _write_t(folder / f"{SESSION}-TT05_10._t", np.arange(1.25, 69.0, 0.5))
    _write_t(folder / f"{SESSION}-TT04_1.t", np.arange(1.1, 69.0, 0.5))
    default = next(e for e in sessions("carey_2019") if e.default)
    entry = dataclasses.replace(default, session=SESSION, verified=False)
    return folder, entry


def test_keys_are_read_as_text_and_never_run():
    keys = carey_2019.parse_keys(KEYS)
    assert keys["RestrictionType"] == "food"
    assert keys["Session"] == "standard"
    assert keys["pathlength"] == 334.0
    assert keys["convFact"].tolist() == [2.5, 2.0]
    assert keys["waterVolume"].size == 0
    assert keys["goodSWR"][0] == "R050-2014-03-29-CSC03a.ncs"
    assert keys["goodTheta"] == keys["goodSWR"]  # an alias, taken not evaluated
    assert carey_2019.parse_keys("system('rm -rf /')\n") == {}
    assert carey_2019.parse_keys("ExpKeys.day = now();\n") == {"day": None}


def test_positions_divide_by_the_keys_factors_and_lost_frames_are_nan():
    x, y = np.array([250, 0, 100]), np.array([100, 40, 0])
    positions = carey_2019._positions_cm(x, y, np.array(CONV))
    assert positions[0].tolist() == [100.0, 50.0]
    assert np.isnan(positions[1:]).all()


def test_track_graph_is_a_t_of_the_drawn_paths():
    left, right = _paths()
    graph = carey_2019.track_graph(left, right, left[199])
    assert graph.degree("choice") == 3
    total = sum(distance for *_, distance in graph.edges(data="distance"))
    drawn = sum(
        np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        for path in (left[:200], left[199:], right[199:])
    )
    assert total == pytest.approx(drawn, abs=2.0)


def test_trajectory_environment_runs_from_the_stem_to_the_arms_end():
    left, _ = _paths()
    env = carey_2019.trajectory_environment(left, track_width=10.0, name="left")
    assert env.is_linearized_track
    assert env.units == "cm"
    assert env.n_bins == carey_2019.TRAJECTORY_BINS
    length = np.linalg.norm(np.diff(left, axis=0), axis=1).sum()
    assert env.bin_sizes.sum() == pytest.approx(length, abs=2.0)
    linear = np.asarray(env.to_linear(left[[10, 300, -1]]))
    assert np.all(np.diff(linear) > 0)
    assert linear[-1] - linear[0] == pytest.approx(
        np.linalg.norm(np.diff(left[10:], axis=0), axis=1).sum(), abs=4.0
    )


@pytest.mark.parametrize(
    ("arms", "bad", "left", "right"),
    [
        ("LRLR", [], [0, 2], [1, 3]),
        ("LRRRRL", [2], [0, 5], [2, 4]),  # bad trial 2 is row 1
        ("RRLLLL", [], [2, 3], [0, 1]),  # the nearest left trials to rows 0 and 1
        ("LLLR", [], [2], [3]),
        ("LRL", [], [2], [1]),  # rows 0 and 2 are as near row 1: the later one
        ("RLRLR", [], [1, 3], [2, 4]),  # each tie takes the later trial
    ],
)
def test_matched_trials_take_the_nearest_of_the_commoner_side(arms, bad, left, right):
    matched = carey_2019.matched_trials(
        np.array(list(arms), dtype=object), np.array(bad, dtype=int)
    )
    assert matched[0].tolist() == left
    assert matched[1].tolist() == right


@pytest.mark.parametrize(
    ("arms", "bad", "left", "right"),
    [
        ("LRLRL", [5], [0, 2, 4], [1, 3]),  # bad row 4 is kept: 3 left, 2 right
        ("LRRRL", [2], [0, 4], [1, 2, 3]),
        ("RLRL", [1, 4], [1, 3], [0, 2]),
    ],
)
def test_equal_good_counts_keep_every_trial_as_the_code(arms, bad, left, right):
    """GetMatchedTrials.m returns trial_iv_L and trial_iv_R whole on equal good counts."""
    matched = carey_2019.matched_trials(
        np.array(list(arms), dtype=object), np.array(bad, dtype=int)
    )
    assert matched[0].tolist() == left
    assert matched[1].tolist() == right


def test_a_left_arm_on_the_right_of_travel_is_named_mirrored(session):
    left, right = _paths()
    # The stem runs along +x and the left arm to -y: a right turn with y up.
    mirrored = carey_2019.track_graph(left, right, left[199])
    assert carey_2019._left_is_right_of_travel(mirrored)
    assert not carey_2019._left_is_right_of_travel(
        carey_2019.track_graph(right, left, left[199])
    )
    folder, entry = session
    rec = carey_2019.load_session(entry, folder)
    assert any("mirrored" in text for text in rec.watch_outs)


def test_units_are_every_cluster_with_the_files_quality(session):
    folder, entry = session
    rec = carey_2019.load_session(entry, folder)
    assert rec.units.index.tolist() == ["TT04_1", "TT05_2", "TT05_10"]
    assert rec.units["quality"].tolist() == ["good", "good", "questionable"]
    assert rec.spike_times[2][:2] == pytest.approx([1.25, 1.75])


def test_a_session_keeps_its_epochs_events_and_trials(session):
    folder, entry = session
    rec = carey_2019.load_session(entry, folder)
    assert rec.epochs["task"].tolist() == [[12.5, 60.0]]
    assert rec.epochs["rest_left_pedestal"].shape == (2, 2)
    assert rec.trials.arm.tolist() == ["L", "R", "L"]
    assert rec.trials.bad.tolist() == [False, True, False]
    assert rec.epochs["matched_left"].size == 0  # one right trial, and it is bad
    assert rec.events["center_photobeam"].tolist() == [15.5]
    assert rec.events["food_dispensed"].tolist() == [19.0]
    assert rec.events["hand_labelled_swr"].shape == (50, 2)
    assert rec.params["restriction"] == "food"
    assert rec.params["layout"] == "foodLeft"
    assert rec.params["in_paper"]
    assert np.isnan(rec.positions[5]).all()


def test_nothing_of_the_lfp_is_fetched_and_the_ripple_channel_is_the_first_good_one(
    session,
):
    folder, entry = session
    rec = carey_2019.load_session(entry, folder)
    assert rec.lfp.ripple_channels == ("CSC03a", "CSC04a")
    assert rec.lfp.sampling_rate == 2000.0
    assert "the paper's ripple channel" in rec.lfp.channels["CSC03a"]
    assert rec.lfp.channels["HS1R1"].startswith("reference channel")
    assert not list(folder.glob("*.ncs"))


def test_headstage_rows_are_cut_to_the_recording():
    rows = np.array([[0.0, 5.0], [8.0, np.inf], [200.0, np.inf]])
    kept = carey_2019._within(rows, np.array([3.0, 100.0]))
    assert kept.tolist() == [[3.0, 5.0], [8.0, 100.0]]


def test_lfp_reader_gives_each_channels_input_voltage(tmp_path):
    """One voltage, stored inverted on a tetrode channel and as it is on a reference.

    The tetrode files say InputInverted True and the reference files False, as
    in the default session, so 1 uV at both inputs is stored as -10 and +5.
    """

    def write(name, volts_per_bit, inverted, value):
        record = struct.pack("<QIII", 1_000_000, 0, 2000, SAMPLES_PER_RECORD)
        record += np.full(SAMPLES_PER_RECORD, value, dtype="<i2").tobytes()
        header = f"-ADBitVolts {volts_per_bit}\n-InputInverted {inverted}\n".encode()
        path = tmp_path / name
        path.write_bytes(header.ljust(HEADER_BYTES, b"\0") + record)
        return path

    first = write("R050-2014-03-29-CSC03a.ncs", 1e-7, True, -10)
    second = write("R050-2014-03-29-HS1R1.ncs", 2e-7, False, 5)
    samples, times = carey_2019.read_session_lfp((first, second), ("HS1R1", "CSC03a"))
    assert samples[0] == pytest.approx([1.0, 1.0])
    assert times[0] == pytest.approx(1.0)


@pytest.fixture(scope="module")
def rec():
    return load("carey_2019")


def _paper_candidates(session):
    """The paper's candidates for a session: its ``evt`` struct."""
    import zipfile

    from scipy.io import loadmat

    from neurospatial.datasets._fetch import cache_root, fetch

    name = f"{session}-candidates.zip"
    archive = fetch(
        "https://media.githubusercontent.com/media/vandermeerlab/papers/"
        f"{PAPERS_COMMIT}/Carey_etal_submitted/SWRcandidates/{name}",
        name,
        sha256=CANDIDATES_SHA256[session],
        subdir="carey_2019/paper_candidates",
    )
    folder = cache_root() / "carey_2019" / "paper_candidates"
    member = f"{session}-candidates.mat"
    if not (folder / member).exists():
        with zipfile.ZipFile(archive) as opened:
            opened.extract(member, folder)
    return loadmat(
        folder / member, squeeze_me=True, struct_as_record=False, variable_names=["evt"]
    )["evt"]


@pytest.fixture(scope="module")
def paper():
    return _paper_candidates(SESSION)


@pytest.fixture(scope="module")
def lfp(rec):
    samples, times = rec.lfp.fetch(("CSC03a",))
    return samples, times


@pytest.mark.realdata
def test_default_session(rec, assert_default_session):
    entry = next(e for e in sessions("carey_2019") if e.default)
    assert_default_session(rec, entry)
    assert rec.n_units == 72
    assert int(np.sum(rec.units["quality"] == "good")) == 30
    assert rec.params["restriction"] == "food"
    assert rec.params["layout"] == "foodLeft"
    assert rec.params["in_paper"]
    assert rec.lfp.ripple_channels[0] == "CSC03a"
    assert rec.lfp.sampling_rate == 2000.0


@pytest.mark.realdata
def test_events_land_at_the_behavior_they_name(rec):
    """Food falls in left trials and water in right ones: one clock for events."""
    for name, epochs in (
        ("food_dispensed", "trials_left"),
        ("water_dispensed", "trials_right"),
    ):
        times, rows = rec.events[name], rec.epochs[epochs]
        assert times.size == len(rows)
        assert np.all(times_in_intervals(rows[np.argsort(rows[:, 0])], times))


@pytest.mark.realdata
def test_lfp_times_are_those_of_the_papers_candidates(rec, paper, lfp):
    assert np.array_equal(np.round(lfp[1], 6), np.round(paper.tvec, 6))


@pytest.mark.realdata
def test_spikes_share_the_lfps_clock(rec, paper):
    """Population firing peaks inside the paper's events, which come from the LFP."""
    spikes = np.sort(np.concatenate(rec.spike_times))
    centres = (paper.tstart + paper.tend) / 2
    lags = np.searchsorted(spikes, centres[:, None] + np.arange(-0.3, 0.31, 0.02))
    per_bin = np.diff(lags, axis=1).sum(axis=0)
    assert np.argmax(per_bin) in (14, 15)  # the two bins around the centre
    assert per_bin.max() > 3 * np.median(per_bin)


@pytest.mark.realdata
def test_sharp_waves_have_one_polarity_on_tetrodes_and_reference(rec):
    """Tetrode and reference channels agree in sign at the hand-labelled ripples.

    Their files' InputInverted differ. The lab's own reading of them, without
    the field, puts the sharp wave negative on one and positive on the other.
    """
    from scipy.signal import butter, sosfiltfilt

    samples, times = rec.lfp.fetch(("CSC05b", "CSC11a", "HS1R2"))
    slow = sosfiltfilt(
        butter(2, [2, 30], "bandpass", fs=rec.lfp.sampling_rate, output="sos"),
        samples,
        axis=0,
    )
    centres = np.mean(rec.events["hand_labelled_swr"], axis=1)
    at_ripples = slow[np.searchsorted(times, centres)].mean(axis=0)
    assert np.all(at_ripples > 50.0), at_ripples


def _drawn_point_offset(path) -> float:
    """Largest gap, in bins, between the code's and arc length's position of a drawn point.

    ``LinearizePos.m`` places a sample at its nearest drawn point ``k`` (from
    1) of ``n`` and the code scales that to ``k / n * pathlength``;
    ``trajectory_environment`` places it by arc length along the drawn path.
    The two agree only when the drawn points are evenly spaced.
    """
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(steps)] / steps.sum()
    index = np.arange(1, len(path) + 1) / len(path)
    return float(np.max(np.abs(index - arc)) * carey_2019.TRAJECTORY_BINS)


@pytest.mark.realdata
def test_r042s_drawn_points_are_unevenly_spaced():
    """R042's bins are up to 4 bins from the code's; every other rat's within half a bin."""
    offsets: dict[str, list[float]] = {}
    for session in sorted(carey_2019.PAPER_SESSIONS):
        rec = load("carey_2019", session)
        for side in ("left", "right"):
            path = np.asarray(rec.params[f"{side}_trajectory"], dtype=float)
            offset = _drawn_point_offset(path)
            offsets.setdefault(session[:4], []).append(offset)
    assert (round(min(offsets["R042"]), 2), round(max(offsets["R042"]), 2)) == (
        3.73,
        4.03,
    )
    assert max(max(v) for rat, v in offsets.items() if rat != "R042") < 0.5
