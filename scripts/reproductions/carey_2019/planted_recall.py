"""Planted recall of the carey_2019 worked result: how often known replay is judged replay.

Fills ``carey_2019.WORKED_RESULT["planted_recall"]`` and the table under "What
the number can say" in ``docs/datasets/carey_2019.md``.

Replay is planted into each of the default session's 1,328 candidates
(``literature_methods.carey_2019`` as the worked result detects them), once on
each trajectory. Every spike in the candidate keeps its time; inside a planted
stretch, the cell of each kept unit's spike is drawn from that side's rate maps
at the bin of a real running path played 15 times faster. A stretch must visit
at least 10 distinct bins (200 tries, the best kept). Each candidate is then
judged by the worked result's route (``tests/datasets/test_carey_2019.py``,
imported, so the two cannot drift): its sequences of each side near the
candidate, on the session's own 5 ms grid, with the code's order of overlap,
50 ms and removal against the other side.

Arms: ``sweep`` follows the path, ``stationary`` stays at its first bin,
``identity`` draws cells from their mean rate (no position content), ``real``
leaves the spikes alone. Seeds: ``SeedSequence((20261105, 7, arm, side,
candidate))``.

Run (about 3 minutes, one process, 3 GB)::

    PYTHONPATH=src MPLBACKEND=Agg python scripts/reproductions/carey_2019/planted_recall.py

It prints one line per arm: judged, planted, judged before the two sides are
compared (``either``), and recall by candidate length (under 60 ms, 60 to 90,
90 ms or more). ``tests/datasets/test_carey_2019.py::test_planted_recall`` runs
it and checks the record.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests" / "datasets"))
import test_carey_2019 as route

SEED, KEY = 20261105, 7
#: Spikes up to one LFP sample past the candidate's end are planted too.
SAMPLE = 1 / 2000
#: The path is played this many times faster than it was run.
COMPRESSION = 15.0
#: Decoding rows reach this far, s, around the candidate.
MARGIN = 1.0
#: A planted stretch visits at least this many bins; redraw up to MAX_DRAWS times.
MIN_PATH_BINS, MAX_DRAWS = 10, 200
#: Running bouts: samples above min_speed on the kept track, joined over pauses.
MAX_PAUSE, MIN_BOUT_SAMPLES = 0.25, 5
ARMS = ("real", "sweep", "identity", "stationary")
SIDES = ("left", "right")
#: Candidate lengths, s, for recall by length.
LENGTHS = ((0.0, 0.06), (0.06, 0.09), (0.09, np.inf))


def seeded(*key: int) -> np.random.Generator:
    """The generator of one arm, side and candidate."""
    return np.random.default_rng(np.random.SeedSequence((SEED, *key)))


def running_bouts(times, bins, speed, min_speed, epochs) -> list:
    """Runs of samples above ``min_speed`` on known bins inside ``epochs``.

    Runs are joined over pauses up to ``MAX_PAUSE`` s; a bout needs
    ``MIN_BOUT_SAMPLES`` samples. Returns ``[(times, bins)]`` in time order.
    """
    moving = (np.nan_to_num(speed, nan=-1.0) > min_speed) & (bins >= 0)
    inside = np.zeros(times.size, dtype=bool)
    for start, stop in np.asarray(epochs):
        inside[
            np.searchsorted(times, start) : np.searchsorted(times, stop, "right")
        ] = True
    idx = np.flatnonzero(moving & inside)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(times[idx]) > MAX_PAUSE) + 1
    return [
        (times[k], bins[k]) for k in np.split(idx, breaks) if k.size >= MIN_BOUT_SAMPLES
    ]


def window_spikes(trains, start, stop):
    """Spikes in [start, stop): times and train index, in time order."""
    times, units = [], []
    for unit, train in enumerate(trains):
        a, b = np.searchsorted(train, (start, stop))
        times.append(train[a:b])
        units.append(np.full(b - a, unit))
    times, units = np.concatenate(times), np.concatenate(units)
    order = np.argsort(times, kind="stable")
    return times[order], units[order]


def draw_path(block, duration, rng):
    """A real running path, compressed to fit ``duration`` s.

    A bout is drawn with probability proportional to its length (bouts under a
    quarter of the span needed only when none is longer); the path lasts
    ``min(duration, bout / COMPRESSION)``. Half are played backwards. Returns
    the offsets of its samples, their bins, its duration and the direction.
    """
    lengths = np.array([t[-1] - t[0] for t, _ in block.bouts])
    need = duration * COMPRESSION
    usable = lengths >= 0.25 * need
    if not usable.any():
        usable = lengths >= np.max(lengths)
    weights = lengths * usable
    best = None
    for _ in range(MAX_DRAWS):
        k = int(rng.choice(lengths.size, p=weights / weights.sum()))
        t, b = block.bouts[k]
        span = min(need, lengths[k])
        t0 = t[0] + rng.uniform(0.0, lengths[k] - span)
        i, j = np.searchsorted(t, (t0, t0 + span))
        j = max(j, i + 2)
        n_bins = np.unique(b[i:j]).size
        if best is None or n_bins > best[0]:
            best = (n_bins, t[i:j], b[i:j])
        if n_bins >= MIN_PATH_BINS:
            break
    _, t, b = best
    offsets = (t - t[0]) / COMPRESSION
    backward = bool(rng.integers(2))
    if backward:
        b = b[::-1]
    return offsets, b, float(offsets[-1]), backward


def side_block(rec, side):
    """One side's route model, its rate maps for planting, and its running bouts."""
    model = route._rates_on_side(rec, side, rec.spike_times)
    env, units, rates, _ = model
    placed = np.zeros(rec.times.size, dtype=bool)
    tracked = np.flatnonzero(np.isfinite(rec.positions).all(axis=1))
    placed[tracked] = np.asarray(env.bin_at(rec.positions[tracked])) >= 0
    linear = np.full(rec.times.size, np.nan)
    linear[placed] = np.asarray(env.to_linear(rec.positions[placed]))
    pathlength = rec.params["pathlength"]
    linear *= pathlength / float(env.bin_sizes.sum())
    kept = (linear >= route.TRACK_ENDS[0]) & (
        linear <= pathlength - route.TRACK_ENDS[1]
    )
    bins = np.full(rec.times.size, -1)
    bins[kept] = np.asarray(env.bin_at(rec.positions[kept]))
    bouts = running_bouts(
        rec.times,
        bins,
        rec._speed,
        rec.params["min_speed"],
        route._trial_epochs(rec, side),
    )
    chosen = [rec.spike_times[u] for u in units]
    return SimpleNamespace(
        model=model,
        units=units,
        maps=np.nan_to_num(np.asarray(rates.firing_rates)),
        bouts=bouts,
        origin=min(t[0] for t in chosen if t.size),
    )


def plant(rec, block, start, stop, rng, kind):
    """The session's spikes with one candidate's cells redrawn along a path."""
    trains = [rec.spike_times[u] for u in block.units]
    times, local = window_spikes(trains, start, stop + SAMPLE)
    duration = stop - start
    offsets, bins, planted, _ = draw_path(block, duration, rng)
    t0 = start + rng.uniform(0.0, max(duration - planted, 0.0))
    chosen = np.flatnonzero((times >= t0) & (times < t0 + planted))
    where = np.clip(
        np.searchsorted(offsets, times[chosen] - t0, side="right") - 1,
        0,
        bins.size - 1,
    )
    at = bins[where] if kind == "sweep" else np.full(where.size, bins[0])
    new = local.copy()
    if kind == "identity":
        p = block.maps.mean(axis=1)
        new[chosen] = rng.choice(len(trains), size=chosen.size, p=p / p.sum())
    else:
        p = block.maps[:, at].T
        total = p.sum(axis=1, keepdims=True)
        assert np.all(total > 0), "a path bin with no rate"
        new[chosen] = (
            (p / total).cumsum(axis=1) > rng.random((chosen.size, 1))
        ).argmax(1)
    out = list(rec.spike_times)
    for i, unit in enumerate(block.units):
        t = trains[i]
        a, b = np.searchsorted(t, (start, stop + SAMPLE))
        out[unit] = np.sort(np.r_[t[:a], times[new == i], t[b:]])
    return out


def sequences(block, trains, start, stop):
    """One side's sequences near a candidate, on the session's own 5 ms grid."""
    chosen = [trains[u] for u in block.units]
    a = block.origin + route.STEP * np.floor(
        (start - MARGIN - block.origin) / route.STEP
    )
    b = block.origin + route.STEP * np.ceil((stop + MARGIN - block.origin) / route.STEP)
    return route._sequences_in(block.model, *route._summed_counts(chosen, a, b))


def judge(blocks, trains, events, w) -> dict[str, bool]:
    """Whether candidate ``w`` holds an eligible sequence on each side, and after removal."""
    left, right = (
        route._eligible(sequences(blocks[side], trains, *events[w]), events)
        for side in SIDES
    )
    event = events[[w]]
    final = np.vstack(
        [
            left[~route._meets(left, right, closed=True)],
            right[~route._meets(right, left, closed=True)],
        ]
    )
    return {
        "hit_left": bool(route._meets(event, left)[0]),
        "hit_right": bool(route._meets(event, right)[0]),
        "judged": bool(route._meets(event, final)[0]),
    }


def planted_rows(rec, events) -> list[dict[str, Any]]:
    """One row per arm, side and candidate (the real arm once per candidate)."""
    blocks = {side: side_block(rec, side) for side in SIDES}
    rows = []
    for a, arm in enumerate(ARMS):
        for s, side in enumerate(SIDES):
            if arm == "real" and s:
                continue
            for w in range(len(events)):
                start, stop = events[w]
                trains = rec.spike_times
                if arm != "real":
                    trains = plant(
                        rec, blocks[side], start, stop, seeded(KEY, a, s, w), arm
                    )
                rows.append(
                    {
                        "arm": arm,
                        "side": side,
                        "duration": float(stop - start),
                        **judge(blocks, trains, events, w),
                    }
                )
    return rows


def summary(rows) -> dict[str, dict[str, Any]]:
    """Judged, planted, judged before removal, and judged by candidate length, per arm."""
    out = {}
    for arm in ARMS:
        these = [r for r in rows if r["arm"] == arm]
        duration = np.array([r["duration"] for r in these])
        judged = np.array([r["judged"] for r in these])
        out[arm] = {
            "judged": int(judged.sum()),
            "planted": len(these),
            "either": sum(r["hit_left"] or r["hit_right"] for r in these),
            "by_length": [
                (int(judged[k].sum()), int(k.sum()))
                for k in ((duration >= lo) & (duration < hi) for lo, hi in LENGTHS)
            ],
        }
    return out


def detected_candidates(rec) -> np.ndarray:
    """The worked result's candidates: ``literature_methods.carey_2019`` on CSC03a."""
    from ripple_detection.literature_methods import run_method

    from neurospatial.datasets._ripple import ripple_recording

    samples, times = rec.lfp.fetch(("CSC03a",))
    recording = ripple_recording(
        rec, samples, times, example_ripples=rec.events["hand_labelled_swr"]
    )
    table = run_method("carey_2019", recording)
    return table[["start_time", "end_time"]].to_numpy()


def main() -> None:
    from neurospatial.datasets import load

    rec = load("carey_2019", route.SESSION)
    events = detected_candidates(rec)
    for arm, row in summary(planted_rows(rec, events)).items():
        print(json.dumps({"arm": arm, **row}))


if __name__ == "__main__":
    main()
