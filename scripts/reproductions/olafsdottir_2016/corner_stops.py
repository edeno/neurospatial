"""Speed and direction at the corner stops of olafsdottir_2016 days.

Prints, for each day named on the command line (default: R2336-2015-11-01 and
R2192-2014-09-17), with the session speed (``compute_speed``'s defaults on the
big LED, as ``rec`` and the 2017 analysis use it):

- of the track trial's samples (``rec.times``) below 3 cm/s within 40 cm of a corner along the track,
  the share within 20 cm of it (the corner-stop bounds, ``CORNER_ZONE`` and
  ``CORNER_LEAVE``);
- of the corner stops' samples, the share with no speed (the big LED not found
  at or next to them) and, of those with one, the share below 3 cm/s;
- the corner stops the rat leaves on the side it came from, judged by the
  first tracked sample more than 40 cm from the corner after the stop, and
  those after which it never gets that far (the trial ends).

These fill the wording of docs/datasets/olafsdottir_2016.md ("Awake replay at
the corners") and ``AWAKE_RESULT["unmatched"]``. Each day takes a few seconds
once the dataset cache holds it.

Run: ``python scripts/reproductions/olafsdottir_2016/corner_stops.py [day ...]``
"""

from __future__ import annotations

import sys
import warnings

import numpy as np

from neurospatial.datasets import load, olafsdottir_2016
from neurospatial.datasets._recording import session_speed


def measure(day: str) -> None:
    """Print the corner-stop measures of one deposit day."""
    with warnings.catch_warnings():
        # R2192-2014-10-01 warns of its zero-filled rest tetrode file.
        warnings.simplefilter("ignore", UserWarning)
        rec = load("olafsdottir_2016", day)
    nodes = rec.params["track_nodes"]
    linear = olafsdottir_2016._linear(rec.positions, nodes)[0]
    corners = np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))[:-1]
    to_corner = np.min(np.abs(linear[:, None] - corners[None, :]), axis=1)
    speed = session_speed(rec.times, rec.positions)
    slow = speed < olafsdottir_2016.IMMOBILE_SPEED
    near = slow & (to_corner <= olafsdottir_2016.CORNER_LEAVE)
    within = near & (to_corner <= olafsdottir_2016.CORNER_ZONE)
    print(
        f"{day}: of {near.sum()} samples below 3 cm/s within 40 cm of a corner, "
        f"{within.sum()} ({within.sum() / near.sum():.1%}) are within 20 cm"
    )

    stops = rec.epochs["corner_stops"]
    inside = np.zeros(rec.times.size, dtype=bool)
    for start, stop in stops:
        inside |= (rec.times >= start) & (rec.times <= stop)
    known = np.isfinite(speed[inside])
    slow_known = np.mean(speed[inside][known] < olafsdottir_2016.IMMOBILE_SPEED)
    print(
        f"  corner-stop samples: {inside.sum()}, no speed {1 - known.mean():.1%}, "
        f"below 3 cm/s {slow_known:.1%} of those with a speed"
    )

    arrived = rec.params["corner_stop_direction"]
    corner = rec.params["corner_stop_corner"]
    back = unleft = 0
    for (_, departure), came, number in zip(stops, arrived, corner, strict=True):
        after = np.flatnonzero((rec.times > departure) & np.isfinite(linear))
        offset = linear[after] - corners[number - 1]
        away = np.flatnonzero(np.abs(offset) > olafsdottir_2016.CORNER_LEAVE)
        if away.size == 0:
            unleft += 1
            continue
        went = "outbound" if offset[away[0]] > 0 else "inbound"
        back += went != came
    print(
        f"  {back} of {len(stops)} stops leave on the side the rat came from; "
        f"after {unleft} the rat is never again 40 cm from the corner"
    )


if __name__ == "__main__":
    for day in sys.argv[1:] or ("R2336-2015-11-01", "R2192-2014-09-17"):
        measure(day)
