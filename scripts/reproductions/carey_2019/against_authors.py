"""neurospatial's decoder and segmenter against the authors' code, on the authors' route.

Fills the section "Against the authors' code" of ``docs/datasets/carey_2019.md``.
Every number comes from ``tests/datasets/carey_authors_route.py``, the port of
the authors' MATLAB, so the units, tuning curves (``TuningCurves.m``), smoothed
counts and decoded rows are the code's; only the decoder and segmenter differ:

- ``authors``: ``DecodeZ.m`` and ``DecSeqDetectZ.m``. Read from the Octave
  run's committed table (``tests/data/carey_2019``), which the port reproduces
  sequence by sequence (``test_carey_2019_authors.py``);
- ``authors_no_tie``: the same with unoccupied bins given no likelihood, so
  the bin-1 tie is gone;
- ``neurospatial``: ``decode_position`` and ``replay_segments``;
- ``neurospatial_floor``: the same with the decoder's old 1e-10 Hz rate floor,
  for the record of that change: the rates passed to ``decode_position`` are
  raised to ``OLD_RATE_FLOOR``, as that floor raised them.

``sequences OUT``: the eligible sequences of each route in the paper's 19
sessions on the paper's candidates, one JSON per session and route in ``OUT``
(a stopped run resumes), then the counts, the sequences identical to the
tie-free code's (start and end equal to 6 decimals), and how many of the
tie-free code's sequences each route overlaps. About 25 minutes per route on
one process; ``--jobs 3`` runs the three decoded routes in about 30 minutes, 4
GB each.

``rows [SESSION]``: on one session (default R050-2014-03-29), the share of
decoded rows whose MAP agrees between ``authors_no_tie`` and ``neurospatial``;
for the rows that differ, whether an active cell has an exactly zero rate at
neurospatial's MAP bin and the median smoothed count of those cells there; and
the share of the tuning curves' cell-bin rates (occupied bins) below 1e-10 Hz,
per side and over both. Also, per side and over both, the decoded rows whose
MAP bin ``neurospatial_floor`` moves (the CHANGELOG's record of the old
floor); and on neurospatial's MAP, the raw sequences of ``DecSeqDetectZ.m``
(the port's ``detect_sequences``) and of ``replay_segments``, those of 50 ms
or more by ``getEligibleSequences.m``'s comparison and all of them (within
1e-9 s, as the worked route counts them), and how many of those are identical
(start and end equal to 6 decimals).
About 4 minutes.

Run::

    PYTHONPATH=src MPLBACKEND=Agg python scripts/reproductions/carey_2019/against_authors.py sequences OUT --jobs 3
    PYTHONPATH=src MPLBACKEND=Agg python scripts/reproductions/carey_2019/against_authors.py rows

``tests/datasets/test_carey_2019_authors.py`` checks the default session's
counts of each route and the ``rows`` numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests" / "datasets"))
import carey_authors_route as port
import test_carey_2019 as route

ROUTES = ("authors", "authors_no_tie", "neurospatial", "neurospatial_floor")


def route_sequences(session: str, name: str) -> dict[str, list]:
    """The eligible sequences of one route in one session, per side."""
    from neurospatial.datasets import load
    from neurospatial.datasets._fetch import cache_root

    rec = load("carey_2019", session=session)
    events = route._intervals_of(route._paper_candidates(session))
    eligible, _ = port.session_sequences(
        rec, cache_root() / "carey_2019" / session, events, decoder=name
    )
    return {side: eligible[side].tolist() for side in ("left", "right")}


def octave_sequences(session: str) -> dict[str, list]:
    """The authors' code's eligible sequences of one session, from the Octave run."""
    import csv

    table = Path(route.__file__).parents[1] / "data" / "carey_2019"
    out: dict[str, list] = {"left": [], "right": []}
    with (table / "authors_octave_sequences.csv").open() as f:
        for row in csv.DictReader(f):
            if row["session"] == session:
                out[row["side"]].append([float(row["start_s"]), float(row["end_s"])])
    return out


def _run(job: tuple[str, str], out: Path) -> None:
    session, name = job
    path = out / f"{session}_{name}.json"
    if not path.exists():
        found = (
            octave_sequences(session)
            if name == "authors"
            else route_sequences(session, name)
        )
        path.write_text(json.dumps(found))


def _rounded(rows) -> set[tuple[float, float]]:
    return {(round(a, 6), round(b, 6)) for a, b in rows}


def compare(first, second) -> tuple[int, int]:
    """Sequences of ``second`` identical to one of ``first``, and overlapped by one.

    Overlap is strict: a shared end alone does not count.
    """
    identical = len(_rounded(first) & _rounded(second))
    overlapped = sum(any(s < e2 and s2 < e for s2, e2 in first) for s, e in second)
    return identical, overlapped


def summarize(out: Path, sessions: list[str]) -> dict[str, Any]:
    """Counts, and each route against the tie-free code, summed over sessions and sides."""
    load = {
        (s, name): json.loads((out / f"{s}_{name}.json").read_text())
        for s in sessions
        for name in ROUTES
    }
    result: dict[str, Any] = {}
    for name in ROUTES:
        n = identical = overlapped = 0
        for s in sessions:
            for side in ("left", "right"):
                mine, reference = load[s, name][side], load[s, "authors_no_tie"][side]
                n += len(mine)
                i, o = compare(mine, reference)
                identical += i
                overlapped += o
        total = sum(
            len(load[s, "authors_no_tie"][side])
            for s in sessions
            for side in ("left", "right")
        )
        result[name] = {
            "sequences": n,
            "identical_to_tie_free": identical,
            "tie_free_overlapped": overlapped,
            "of": total,
            "share_overlapped": round(overlapped / total, 3),
        }
    return result


def map_rows(session: str) -> dict[str, Any]:
    """MAP agreement of ``authors_no_tie`` and ``neurospatial`` per side, and its cause."""
    from neurospatial.datasets import load
    from neurospatial.datasets._fetch import cache_root

    rec = load("carey_2019", session=session)
    spikes = port.authors_spike_trains(rec, cache_root() / "carey_2019" / session)
    tracked = np.isfinite(rec.positions).all(axis=1)
    result: dict[str, Any] = {}
    below, occupied = 0, 0
    moved, rows = 0, 0
    max_jump = round(
        port.MAX_JUMP_CM / (float(rec.params["pathlength"]) / port.N_EDGES)
    )
    for side in ("left", "right"):
        args = (
            spikes,
            rec.times[tracked],
            rec.positions[tracked],
            rec.params[f"{side}_trajectory"],
            float(rec.params["pathlength"]),
            np.asarray(rec.epochs[f"matched_{side}"]),
            np.asarray(rec.events["center_photobeam"]),
            np.asarray(rec.epochs["spikes_kept"])
            if session.startswith("R042")
            else None,
        )
        code = port.decode_side(*args, decoder="authors_no_tie")
        ours = port.decode_side(*args, decoder="neurospatial")
        floored = port.decode_side(*args, decoder="neurospatial_floor")
        decoded = np.flatnonzero(~np.isnan(code.map_z))
        assert np.array_equal(decoded, np.flatnonzero(~np.isnan(ours.map_z)))
        assert np.array_equal(decoded, np.flatnonzero(~np.isnan(floored.map_z)))
        floor_moves = int(np.sum(floored.map_z[decoded] != ours.map_z[decoded]))
        moved += floor_moves
        rows += decoded.size
        detected = port.detect_sequences(
            ours.times, ours.map_z, max_jump=max_jump, min_length=port.MIN_SEQ_LENGTH
        )
        # getEligibleSequences.m's comparison, and every sequence of 50 ms or
        # more (the worked route's, which keeps all of exactly 50 ms).
        long, all_long = (
            [
                _rounded(x[(x[:, 1] - x[:, 0]) >= port.MIN_LEN - tolerance])
                for x in (detected, ours.raw_sequences)
            ]
            for tolerance in (0.0, 1e-9)
        )
        edges = np.r_[code.times - port.Q_DT / 2, code.times[-1] + port.Q_DT / 2]
        q = port.make_q([spikes[u] for u in code.units], edges, smooth=True)[:, decoded]
        ours_bin = ours.map_z[decoded].astype(int) - 1
        differ = ours_bin != code.map_z[decoded].astype(int) - 1
        zero_rate = np.nan_to_num(code.tc, nan=np.inf) == 0  # (cells, bins)
        active = q > 0  # (cells, rows)
        vetoed = active[:, differ] & zero_rate[:, ours_bin[differ]]
        supported = np.isfinite(code.tc).all(axis=0)
        below += int(np.sum(code.tc[:, supported] < port.OLD_RATE_FLOOR))
        occupied += int(code.tc[:, supported].size)
        result[side] = {
            "decoded_rows": int(decoded.size),
            "map_agrees": round(float(np.mean(~differ)), 4),
            "differ": int(differ.sum()),
            "differ_with_a_zero_rate_active_cell": int(vetoed.any(axis=0).sum()),
            "median_count_of_those_cells": float(np.median(q[:, differ][vetoed])),
            "cell_bin_rates_below_1e-10": round(
                float(np.mean(code.tc[:, supported] < port.OLD_RATE_FLOOR)), 3
            ),
            "old_floor_moves_map": floor_moves,
            "raw_sequences_detect_and_segments": (
                len(detected),
                len(ours.raw_sequences),
            ),
            "of_50_ms_detect_segments_identical": (
                len(long[0]),
                len(long[1]),
                len(long[0] & long[1]),
            ),
            "all_of_50_ms_detect_segments_identical": (
                len(all_long[0]),
                len(all_long[1]),
                len(all_long[0] & all_long[1]),
            ),
        }
    result["cell_bin_rates_below_1e-10"] = round(below / occupied, 3)
    result["old_floor_moves_map"] = round(moved / rows, 4)
    return result


def main() -> None:
    from neurospatial.datasets import carey_2019

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    seqs = sub.add_parser("sequences")
    seqs.add_argument("out", type=Path)
    seqs.add_argument("--jobs", type=int, default=1)
    rows = sub.add_parser("rows")
    rows.add_argument("session", nargs="?", default=route.SESSION)
    args = parser.parse_args()
    if args.command == "rows":
        print(json.dumps(map_rows(args.session), indent=1))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    sessions = sorted(carey_2019.PAPER_SESSIONS)
    jobs = [(s, name) for name in ROUTES for s in sessions]
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(_run, jobs, [args.out] * len(jobs)))
    print(json.dumps(summarize(args.out, sessions), indent=1))


if __name__ == "__main__":
    main()
