"""Carey et al. (2019): the authors' sequence pipeline, ported, against the authors' own run.

The reference is the authors' MATLAB code run in Octave on the paper's 19
sessions with the paper's own candidate events
(``scripts/reproductions/carey_2019``), committed as
``tests/data/carey_2019/authors_octave_sequences.csv``. The Python port
(``carey_authors_route.py``) reproduces it exactly: same units, time grid,
MAP and sequences, to the last bit of every sequence's start and end.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from carey_authors_route import session_sequences
from test_carey_2019 import _intervals_of, _paper_candidates

from neurospatial.datasets import carey_2019, load
from neurospatial.datasets._fetch import cache_root

REFERENCE = Path(__file__).parents[1] / "data" / "carey_2019"
#: The authors' code in Octave, shuffles off (the identity-shuffle filter
#: removes nothing: see scripts/reproductions/carey_2019/README.md).
AUTHORS_PER_RAT = {"R042": 1210, "R044": 91, "R050": 393, "R064": 1963}
#: R050-2014-03-29 on the code's route: eligible sequences (left, right) of the
#: tie-free code and of neurospatial's decoder and segmenter, and how many of
#: each are identical to the tie-free code's
#: (scripts/reproductions/carey_2019/against_authors.py has all 19 sessions).
DEFAULT_ROUTES = {
    "authors_no_tie": ((15, 32), 47),
    "neurospatial": ((12, 31), 37),
}
#: Where neurospatial's MAP and the tie-free code's differ on R050-2014-03-29,
#: per side: decoded rows, share agreeing, rows differing, and the median
#: smoothed count of an active cell with a zero rate at neurospatial's MAP bin,
#: and the share of the tuning curves' cell-bin rates below 1e-10 Hz.
DEFAULT_ROWS = {
    "left": (31439, 0.9755, 769, 1.27e-87, 0.391),
    "right": (45495, 0.9803, 897, 2.9e-67, 0.35),
}
#: R050-2014-03-29: decoded rows whose MAP bin the old 1e-10 Hz rate floor
#: moves, per side and as a share of both sides' 76,934 rows.
OLD_FLOOR_MOVES = {"left": 1736, "right": 2314}
OLD_FLOOR_SHARE = 0.0526
#: R050-2014-03-29, on neurospatial's MAP: raw sequences of DecSeqDetectZ.m
#: and of replay_segments; then those of 50 ms or more by
#: getEligibleSequences.m's comparison, and all of 50 ms or more, each as
#: (DecSeqDetectZ.m's, replay_segments', identical).
SEGMENTS = {
    "left": ((109, 171), (93, 93, 93), (100, 100, 100)),
    "right": ((194, 295), (169, 169, 169), (182, 182, 182)),
}


def _reference() -> dict[tuple[str, str], np.ndarray]:
    rows: dict[tuple[str, str], list[tuple[float, float]]] = {}
    with (REFERENCE / "authors_octave_sequences.csv").open() as f:
        for r in csv.DictReader(f):
            rows.setdefault((r["session"], r["side"]), []).append(
                (float(r["start_s"]), float(r["end_s"]))
            )
    return {k: np.array(v) for k, v in rows.items()}


def _sessions() -> list[str]:
    return sorted(json.loads((REFERENCE / "authors_octave_sessions.json").read_text()))


def test_reference_counts_are_the_octave_run():
    """The committed table holds the Octave run's 3,657 sequences, per rat as recorded."""
    ref = _reference()
    per_rat = Counter()
    for (session, _), rows in ref.items():
        per_rat[session[:4]] += len(rows)
    assert dict(per_rat) == AUTHORS_PER_RAT
    assert sum(per_rat.values()) == 3657
    info = json.loads((REFERENCE / "authors_octave_sessions.json").read_text())
    assert len(info) == 19
    assert all(
        info[s][side]["eligible_sequences"] == len(ref.get((s, side), ()))
        for s in info
        for side in ("left", "right")
    )


def _check_session(
    session: str, ref: dict[tuple[str, str], np.ndarray]
) -> dict[str, int]:
    rec = load("carey_2019", session=session)
    events = _intervals_of(_paper_candidates(session))
    eligible, sides = session_sequences(
        rec, cache_root() / "carey_2019" / session, events
    )
    info = json.loads((REFERENCE / "authors_octave_sessions.json").read_text())[session]
    folder = cache_root() / "carey_2019" / session
    names = sorted(p.name for p in list(folder.glob("*.t")) + list(folder.glob("*._t")))
    for side in ("left", "right"):
        assert len(sides[side].units) == len(info[side]["units"])
        assert len(sides[side].raw_sequences) == info[side]["raw_sequences"]
        theirs = ref.get((session, side), np.empty((0, 2)))
        ours = (
            eligible[side][np.argsort(eligible[side][:, 0])]
            if len(eligible[side])
            else eligible[side]
        )
        np.testing.assert_array_equal(ours, theirs)
    assert names  # the session's spike files are cached
    return {side: len(eligible[side]) for side in ("left", "right")}


@pytest.mark.realdata
def test_the_port_reproduces_the_authors_run_on_the_default_session():
    """R050-2014-03-29: every eligible sequence identical to the authors' code's (11 left, 30 right)."""
    counts = _check_session("R050-2014-03-29", _reference())
    assert counts == {"left": 11, "right": 30}


@pytest.mark.realdata
@pytest.mark.slow
def test_the_port_reproduces_the_authors_run_on_all_paper_sessions():
    """All 19 sessions, about 25 minutes: 3,657 sequences, each identical to the authors' code's.

    The paper reports 3,780 (Fig. 4 legend) and per rat 1,257 / 95 / 429 / 1,999
    (Supplementary Fig. 6). The authors' code gives 3% fewer on the public
    data; the cause is not found (scripts/reproductions/carey_2019/README.md).
    """
    ref = _reference()
    per_rat: Counter[str] = Counter()
    for session in _sessions():
        counts = _check_session(session, ref)
        per_rat[session[:4]] += counts["left"] + counts["right"]
    assert dict(per_rat) == AUTHORS_PER_RAT
    paper = carey_2019.ACROSS_SESSIONS["paper_per_rat"]  # Supplementary Fig. 6
    for rat, n in per_rat.items():
        assert 0.90 * paper[rat] <= n <= paper[rat]


def _against_authors():
    import importlib.util

    path = (
        Path(__file__).parents[2]
        / "scripts"
        / "reproductions"
        / "carey_2019"
        / "against_authors.py"
    )
    spec = importlib.util.spec_from_file_location("carey_2019_against_authors", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.realdata
@pytest.mark.parametrize("decoder", ["authors_no_tie", "neurospatial"])
def test_the_tie_free_code_and_neurospatial_on_the_default_session(decoder):
    """R050-2014-03-29: each route's sequences, and those identical to the tie-free code's."""
    against = _against_authors()
    session = "R050-2014-03-29"
    mine = against.route_sequences(session, decoder)
    tie_free = (
        mine
        if decoder == "authors_no_tie"
        else against.route_sequences(session, "authors_no_tie")
    )
    counts = tuple(len(mine[side]) for side in ("left", "right"))
    identical = sum(
        against.compare(mine[side], tie_free[side])[0] for side in ("left", "right")
    )
    assert (counts, identical) == DEFAULT_ROUTES[decoder]


@pytest.fixture(scope="module")
def default_rows():
    """``against_authors.py rows`` on R050-2014-03-29, about 4 minutes."""
    return _against_authors().map_rows("R050-2014-03-29")


@pytest.mark.realdata
def test_where_neurospatial_and_the_tie_free_code_differ(default_rows):
    """R050-2014-03-29: every differing MAP is the code's veto of a zero rate.

    In each row where the two decoders' MAP bins differ, an active cell has an
    exactly zero rate at neurospatial's MAP bin, with only the 2 ms spike
    density's tail as its count there. ``DecodeZ.m`` raises the rate to that
    count, and 0 to any power is 0, so the code rules the bin out.
    """
    seen = default_rows
    for side, (rows, agrees, differ, median, below) in DEFAULT_ROWS.items():
        assert seen[side]["decoded_rows"] == rows
        assert seen[side]["map_agrees"] == agrees
        assert seen[side]["differ"] == differ
        assert seen[side]["differ_with_a_zero_rate_active_cell"] == differ
        assert seen[side]["median_count_of_those_cells"] == pytest.approx(
            median, rel=0.01
        )
        assert seen[side]["cell_bin_rates_below_1e-10"] == below


@pytest.mark.realdata
def test_the_old_rate_floor_moves_the_map_in_some_rows(default_rows):
    """R050-2014-03-29: decoded rows whose MAP bin the old 1e-10 Hz floor moves.

    The CHANGELOG's record of the floor: ``decode_position`` on the port's
    tuning curves as given, against the same with every rate below 1e-10 Hz
    raised to it.
    """
    seen = {side: default_rows[side]["old_floor_moves_map"] for side in DEFAULT_ROWS}
    assert seen == OLD_FLOOR_MOVES
    assert default_rows["old_floor_moves_map"] == OLD_FLOOR_SHARE


@pytest.mark.realdata
def test_replay_segments_finds_the_codes_sequences_of_50_ms(default_rows):
    """R050-2014-03-29: on neurospatial's MAP, ``replay_segments`` and ``DecSeqDetectZ.m``.

    Their raw sequences differ in number, all below 50 ms; those of 50 ms or
    more are the same, by ``getEligibleSequences.m``'s comparison and counting
    every sequence of exactly 50 ms.
    """
    for side, (raw, long, all_long) in SEGMENTS.items():
        seen = default_rows[side]
        assert seen["raw_sequences_detect_and_segments"] == raw
        assert seen["of_50_ms_detect_segments_identical"] == long
        assert seen["all_of_50_ms_detect_segments_identical"] == all_long
        assert len(set(long)) == len(set(all_long)) == 1  # the same sequences


@pytest.mark.realdata
def test_the_units_the_worked_route_and_the_code_keep():
    """R050-2014-03-29: three units differ, each by one named step.

    The 25-spike rule counts a unit's spikes in the matched trials, on the
    track between its excluded ends, while running. TT04_8 and TT11_3 pass on
    the route and not in the code because of the speed (the session's against
    ``dxdt.m``'s); TT15_1 passes in the code because it places samples off
    the track at the nearest drawn point, where the route leaves out samples
    outside the track's width. Swapping that one step swaps the count.
    """
    import test_carey_2019 as route
    from carey_authors_route import dxdt, inside, linearize, tsd_to_iv

    session = "R050-2014-03-29"
    rec = load("carey_2019", session=session)
    names = list(rec.units.index)
    info = json.loads((REFERENCE / "authors_octave_sessions.json").read_text())[session]
    tracked = np.isfinite(rec.positions).all(axis=1)
    times, xy = rec.times[tracked], rec.positions[tracked]
    pathlength = float(rec.params["pathlength"])
    speed = np.hypot(dxdt(times, xy[:, 0]), dxdt(times, xy[:, 1]))
    code_running = tsd_to_iv(times, speed > rec.params["min_speed"])
    moving = np.nan_to_num(rec._speed) > rec.params["min_speed"]
    differ, counts = {}, {}
    for side in ("left", "right"):
        _, units, _, _ = route._rates_on_side(rec, side, rec.spike_times)
        ours = {names[u] for u in units}
        theirs = {n.split(f"{session}-")[1].split(".")[0] for n in info[side]["units"]}
        differ[side] = sorted(ours ^ theirs)
        env = carey_2019.trajectory_environment(
            rec.params[f"{side}_trajectory"],
            track_width=rec.params["track_width"],
            name=side,
        )
        on_track = np.isfinite(route._kept_positions(rec, env)).all(axis=1)
        linear = linearize(xy, rec.params[f"{side}_trajectory"], pathlength)
        code_track = [
            tsd_to_iv(times, linear > route.TRACK_ENDS[0]),
            tsd_to_iv(times, linear < pathlength - route.TRACK_ENDS[1]),
        ]
        epochs = route._trial_epochs(rec, side)
        for name in differ[side]:
            train = rec.spike_times[names.index(name)]
            train = train[inside(train, epochs)]
            sample = np.clip(np.searchsorted(rec.times, train), 0, rec.times.size - 1)
            track = (
                on_track[sample],
                inside(train, code_track[0]) & inside(train, code_track[1]),
            )
            running = (moving[sample], inside(train, code_running))
            counts[name] = [
                [int(np.sum(t & r)) for r in running] for t in track
            ]  # [route track, code track] x [route speed, code speed]
    assert differ == {"left": ["TT04_8"], "right": ["TT11_3", "TT15_1"]}
    assert counts == {
        "TT04_8": [[26, 23], [26, 23]],
        "TT11_3": [[37, 16], [37, 16]],
        "TT15_1": [[16, 16], [26, 26]],
    }
