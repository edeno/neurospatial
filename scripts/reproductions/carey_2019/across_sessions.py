"""The carey_2019 route on the paper's own candidates in its 19 sessions, and its null.

Fills ``carey_2019.ACROSS_SESSIONS`` and the section "Across the paper's 19
sessions" of ``docs/datasets/carey_2019.md``. The route is the worked result's
(``tests/datasets/test_carey_2019.py``, imported, so the two cannot drift):
``_judged`` on each session's paper candidates.

Observed, per session: sequences left and right, candidates with a sequence on
one side only (``one_side_events_per_rat``), what was restricted, the share of
left trials and the share of kept units on the left. From these: sequences per
rat, the mean left share on food- and water-restricted days, a label
permutation of that difference (10,000 permutations of the restriction labels,
``default_rng(2026)``; z against the permutations' mean and SD, two-sided
p = (k + 1) / (n + 1) with k permutations at least as far from 0), and the
correlations of the left share with the share of left trials and of kept units.

Null (``--null``): the same analysis with each session's rate maps fitted on
spikes shifted by ``_own_offsets(rec, draw)``, 20 draws (seed 2026). From it,
``null_own_offsets``: the food minus water difference of each draw, its median
and range, the draws at or below the observed difference, the total over the
sessions of each draw (its range and median, and the draws at or above the
observed total), and the sessions whose count is above the 95th percentile of
their own 20 draws.

Run::

    PYTHONPATH=src MPLBACKEND=Agg python scripts/reproductions/carey_2019/across_sessions.py OUT [--null] [--jobs 3]

Observed: about 4 minutes on one process. With ``--null``, 380 more decodes,
one job per session that loads it once and loops over its 20 draws: about 25
minutes on 3 processes, about 4 GB each. Each session and draw is written to
``OUT`` as JSON and is not run again, so a stopped run resumes. The
observed numbers are also checked by
``tests/datasets/test_carey_2019.py::test_the_left_share_over_the_papers_sessions``.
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
import test_carey_2019 as route

N_PERMUTATIONS, PERMUTATION_SEED = 10_000, 2026


def observed(session: str) -> dict[str, Any]:
    """The route's counts on one session's paper candidates, and its covariates."""
    from neurospatial.datasets import load

    rec = load("carey_2019", session)
    seen = route._judged(rec, route._intervals_of(route._paper_candidates(session)))
    kept = [
        len(route._rates_on_side(rec, side, rec.spike_times)[1])
        for side in ("left", "right")
    ]
    return {
        "session": session,
        **seen,
        "restriction": rec.params["restriction"],
        "left_trials": float(np.mean(rec.trials.arm == "L")),
        "kept_left_share": kept[0] / sum(kept),
    }


def null(session: str, out: Path) -> None:
    """Every draw of the own-offset null on one session, maps fitted on shifted spikes.

    The session is loaded once; each draw not yet in ``out`` is written there.
    """
    from neurospatial.datasets import load

    paths = {draw: out / f"null_{session}_{draw}.json" for draw in range(route.N_NULL)}
    if all(path.exists() for path in paths.values()):
        return
    rec = load("carey_2019", session)
    events = route._intervals_of(route._paper_candidates(session))
    for draw, path in paths.items():
        if path.exists():
            continue
        seen = route._judged(rec, events, fit_on=route._own_offsets(rec, draw))
        row = {
            "session": session,
            "draw": draw,
            "left": seen["left"],
            "right": seen["right"],
        }
        path.write_text(json.dumps(row))


def _run(job: tuple[str, str], out: Path) -> None:
    kind, session = job
    if kind == "null":
        null(session, out)
        return
    path = out / f"observed_{session}_0.json"
    if not path.exists():
        path.write_text(json.dumps(observed(session)))


def label_permutation(shares, food) -> dict[str, float]:
    """z and two-sided p of the food minus water left share, labels permuted."""
    observed_difference = shares[food].mean() - shares[~food].mean()
    rng = np.random.default_rng(PERMUTATION_SEED)
    permuted = np.array(
        [
            shares[labels].mean() - shares[~labels].mean()
            for labels in (rng.permutation(food) for _ in range(N_PERMUTATIONS))
        ]
    )
    z = (observed_difference - permuted.mean()) / permuted.std()
    k = int(np.sum(np.abs(permuted) >= abs(observed_difference)))
    return {"z": round(float(z), 2), "p": round((k + 1) / (N_PERMUTATIONS + 1), 4)}


def observed_summary(obs: list[dict[str, Any]]) -> dict[str, Any]:
    """The observed ``ACROSS_SESSIONS`` fields from ``observed`` rows, in session order."""
    sessions = [o["session"] for o in obs]
    total = np.array([o["left"] + o["right"] for o in obs], dtype=float)
    shares = np.array([o["left"] for o in obs]) / total
    food = np.array([o["restriction"] == "food" for o in obs])
    rats = sorted({s[:4] for s in sessions})
    kept = np.array([o["kept_left_share"] for o in obs])
    return {
        "sequences_per_rat": {
            r: int(total[[s[:4] == r for s in sessions]].sum()) for r in rats
        },
        "one_side_events_per_rat": {
            r: sum(
                o["events_left"] + o["events_right"]
                for o in obs
                if o["session"][:4] == r
            )
            for r in rats
        },
        "left_share_food": round(float(shares[food].mean()), 3),
        "left_share_water": round(float(shares[~food].mean()), 3),
        "label_permutation": label_permutation(shares, food),
        "r_with_left_trials": round(
            float(np.corrcoef(shares, [o["left_trials"] for o in obs])[0, 1]), 2
        ),
        "left_share_follows_kept_units_r": round(
            float(np.corrcoef(shares, kept)[0, 1]), 2
        ),
        "kept_left_share_food_water": (
            round(float(kept[food].mean()), 2),
            round(float(kept[~food].mean()), 2),
        ),
    }


def null_summary(obs: list[dict[str, Any]], draws: np.ndarray) -> dict[str, Any]:
    """``null_own_offsets`` from ``observed`` rows and (draw, session, side) null counts."""
    total = np.array([o["left"] + o["right"] for o in obs], dtype=float)
    shares = np.array([o["left"] for o in obs]) / total
    food = np.array([o["restriction"] == "food" for o in obs])
    difference = shares[food].mean() - shares[~food].mean()
    draw_totals = draws.sum(axis=2)
    draw_shares = draws[:, :, 0] / np.maximum(1.0, draw_totals)
    differences = draw_shares[:, food].mean(axis=1) - draw_shares[:, ~food].mean(axis=1)
    sums = draw_totals.sum(axis=1)
    return {
        "draws": len(draws),
        "seed": route.NULL_SEED,
        "difference_observed": round(float(difference), 3),
        "difference_median": round(float(np.median(differences)), 3),
        "difference_range": (
            round(float(differences.min()), 3),
            round(float(differences.max()), 3),
        ),
        "draws_at_or_beyond_observed": int(np.sum(differences <= difference)),
        "sequences_total_observed": int(total.sum()),
        "sequences_total_range": (int(sums.min()), int(sums.max())),
        "sequences_total_median": float(np.median(sums)),
        "draws_reaching_observed_total": int(np.sum(sums >= total.sum())),
        "sessions_above_95th_percentile": int(
            np.sum(total > np.percentile(draw_totals, 95, axis=0))
        ),
    }


def summarize(out: Path, sessions: list[str], with_null: bool) -> dict[str, Any]:
    """The ``ACROSS_SESSIONS`` fields from the files in ``out``."""
    obs = [json.loads((out / f"observed_{s}_0.json").read_text()) for s in sessions]
    result = observed_summary(obs)
    if with_null:
        draws = np.array(
            [
                [
                    [
                        json.loads((out / f"null_{s}_{d}.json").read_text())[side]
                        for side in ("left", "right")
                    ]
                    for s in sessions
                ]
                for d in range(route.N_NULL)
            ],
            dtype=float,
        )
        result["null_own_offsets"] = null_summary(obs, draws)
    return result


def main() -> None:
    from neurospatial.datasets import carey_2019

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="folder for one JSON per job")
    parser.add_argument("--null", action="store_true", help="also run the 20-draw null")
    parser.add_argument("--jobs", type=int, default=1, help="processes, default 1")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sessions = sorted(carey_2019.PAPER_SESSIONS)
    jobs = [("observed", s) for s in sessions]
    if args.null:
        jobs += [("null", s) for s in sessions]
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(_run, jobs, [args.out] * len(jobs)))
    print(json.dumps(summarize(args.out, sessions, args.null), indent=1))


if __name__ == "__main__":
    main()
