"""How the shin_2019 worked result's replay calls depend on shuffles that tie.

``SHIN_2019`` counts shuffles as the Jadhav lab's replay script does (replay.m
line 285, ``sum(Res < srvalues) / length(srvalues)``): k / n with ties not
counted, so an event whose score no shuffle exceeds has p = 0 however many
shuffles equal it. This script reruns the worked result's route on the
paper's six rats (``_per_visit`` of ``tests/datasets/test_shin_2019.py``,
imported, so the two cannot drift) and records, for each judged event and
each template tested, the shuffles tied with the event's score (within the
p-value code's round-off, 1e-9 + 1e-9 * |score|) and the p-value with ties
not counted and counted. The verdicts are the test's own; only the p-value
code is wrapped, to read each shuffle test as it is counted.

Prints, per rat and in total: the judged events; those whose tested template
(the smallest p) has every shuffle tied, half or more tied, and any tied; the
replay calls with ties counted and not counted; the calls that differ, and
how many of them have no shuffle above the event's score. Fills the
"shuffles that tie" numbers of ``shin_2019.WORKED_RESULT`` (the replay calls
with ties counted) and of ``docs/datasets/shin_2019.md``.

Run::

    PYTHONPATH=src MPLBACKEND=Agg python scripts/reproductions/shin_2019/shuffle_ties.py OUT [RAT ...]

It streams each rat's LFP (5.5 to 8 GB) by byte range, one rat at a time,
and judges on 3 processes: 10 to 15 minutes a rat here, much longer when the
archive is slow (88 minutes for JS21 once). Each rat's records are written
to ``OUT`` (``ties_<rat>_<pid>.pkl``) and the rat is skipped when its summary
(``summary_<rat>.pkl``) is there, so a stopped run resumes.
"""

from __future__ import annotations

import os
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests" / "datasets"))
import test_shin_2019 as harness

from neurospatial.replay.methods import SHIN_2019

RATS = ("ER1", "KL8", "JS14", "JS15", "JS17", "JS21")
_JUDGE = harness._judge
_STATE: dict[str, str] = {}


def _recording_judge(job):
    """The harness's ``_judge``, recording each shuffle test it counts."""
    import neurospatial.replay.methods as methods
    from neurospatial._constants import ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE

    calls = []
    counted = methods._method_p_value

    def recorded(method, result):
        for test in result.shuffles.values():
            null = np.asarray(test.null_scores, dtype=float)
            null = null[~np.isnan(null)]
            score = float(test.observed_score)
            tie = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * abs(score)
            calls.append(
                {
                    "n": int(null.size),
                    "tied": int(np.sum(np.abs(null - score) <= tie)),
                    "p_exclude": methods._counted_p_value(test, "k/n", "exclude"),
                    "p_count": methods._counted_p_value(test, "k/n", "count"),
                }
            )
        return counted(method, result)

    methods._method_p_value = recorded
    try:
        verdict = _JUDGE(job)
    finally:
        methods._method_p_value = counted
    path = Path(_STATE["out"]) / f"ties_{_STATE['rat']}_{os.getpid()}.pkl"
    with path.open("ab") as file:
        pickle.dump({"seed": list(job[4]), "ours": verdict[0], "calls": calls}, file)
    return verdict


def _records(out: str, rat: str) -> list[dict]:
    """The rat's judged events, one record each."""
    found = {}
    for path in Path(out).glob(f"ties_{rat}_*.pkl"):
        with path.open("rb") as file:
            while True:
                try:
                    record = pickle.load(file)
                except EOFError:
                    break
                found[tuple(record["seed"])] = record
    return list(found.values())


def _counts(records: list[dict]) -> dict[str, int]:
    """Tie counts and replay calls under both tie rules."""
    counts = dict.fromkeys(
        ("judged", "all_tied", "half_tied", "any_tied", "replay_ties_counted",
         "replay", "differ", "differ_none_above"),
        0,
    )  # fmt: skip
    for record in records:
        counts["judged"] += 1
        calls = record["calls"]
        if not calls:
            continue
        p_exclude = np.array([call["p_exclude"] for call in calls])
        p_count = np.array([call["p_count"] for call in calls])
        tested = calls[int(np.argmin(np.where(np.isnan(p_exclude), np.inf, p_exclude)))]
        share = tested["tied"] / max(tested["n"], 1)
        counts["all_tied"] += share == 1
        counts["half_tied"] += share >= 0.5
        counts["any_tied"] += tested["tied"] > 0
        if record["ours"]:
            # The criteria hold; with ties counted p can only grow.
            counts["replay"] += 1
            if np.nanmin(p_count) < SHIN_2019.alpha:
                counts["replay_ties_counted"] += 1
            else:
                counts["differ"] += 1
                counts["differ_none_above"] += tested["p_exclude"] == 0
    return {key: int(value) for key, value in counts.items()}


def main(out: str, rats: tuple[str, ...]) -> None:
    """Run each rat, then print the counts."""
    warnings.simplefilter("ignore")
    Path(out).mkdir(parents=True, exist_ok=True)
    harness._judge = _recording_judge
    _STATE["out"] = out
    total: dict[str, int] = {}
    for rat in rats:
        summary = Path(out) / f"summary_{rat}.pkl"
        if not summary.exists():
            for stale in Path(out).glob(f"ties_{rat}_*.pkl"):
                stale.unlink()
            _STATE["rat"] = rat
            result = harness._per_visit(f"sub-JDS-SingleDay-{rat}", workers=3)
            with summary.open("wb") as file:
                pickle.dump({"n_judged": result["n_judged"]}, file)
        counts = _counts(_records(out, rat))
        print(rat, counts, flush=True)
        total = {key: total.get(key, 0) + value for key, value in counts.items()}
    print("total", total)


if __name__ == "__main__":
    main(sys.argv[1], tuple(sys.argv[2:]) or RATS)
