"""Checks of the inputs replay functions share.

Event windows, a decoded event's posterior rows and the times of those rows.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from neurospatial._exceptions import _format_error

# Why callers need the time of every posterior row.
_FIT_WHY = "a fit along time needs the time of every posterior row"
_CORRELATION_WHY = "the weighted correlation pairs each row's time with its positions"
_STEP_WHY = (
    "jumps and the duration compare consecutive time bins, so the rows must "
    "be in time order"
)


def _recorded_decode(event: Any) -> Any:
    """The ``DecodingResult`` holding an event's record of its time.

    Separately decoded templates and the templates of a joint decode share one
    time grid, so the first one answers.
    """
    if isinstance(event, Mapping):
        return next(iter(event.values()))
    if hasattr(event, "conditional"):
        return next(iter(event.conditional.values()))
    return event


def _window_width(event: Any, dt: float | None) -> float | None:
    """Width of an event's decoding windows, or ``None`` if nothing says.

    The width the decoder recorded wins: ``dt`` can be the step between
    windows by mistake, and a posterior given as an array records nothing.

    Parameters
    ----------
    event : DecodingResult, JointDecodingResult, Mapping or array
        The decoded event.
    dt : float or None
        The width the caller gave, if any.

    Returns
    -------
    float or None
    """
    recorded = getattr(_recorded_decode(event), "dt", None)
    return dt if recorded is None else float(recorded)


def _event_identity(
    event: Any, times: NDArray[np.float64], dt: float | None
) -> dict[str, float | int]:
    """When a decoded event happened and which interval it came from.

    Parameters
    ----------
    event : DecodingResult, JointDecodingResult or Mapping
        The decoded event.
    times : NDArray[np.float64], shape (n_time_bins,)
        The event's time-bin centers, in seconds.
    dt : float or None
        Width of each decoding window, in seconds, for an event that does not
        record the time it covers.

    Returns
    -------
    dict
        ``start_time`` and ``stop_time``, the start of the first decoded window
        and the end of the last, in seconds, NaN when neither the event nor
        ``dt`` says how wide the windows were; and ``interval_id``, NaN for an
        event not decoded from an interval.
    """
    recorded = _recorded_decode(event)
    if recorded.time_support is not None:
        start, stop = recorded.time_support[0, 0], recorded.time_support[-1, 1]
    elif dt is not None:
        start, stop = times[0] - dt / 2, times[-1] + dt / 2
    else:
        start, stop = np.nan, np.nan
    interval_id = recorded.interval_id
    return {
        "start_time": float(start),
        "stop_time": float(stop),
        "interval_id": np.nan if interval_id is None else interval_id,
    }


def _event_rows(intervals: Any) -> NDArray[np.float64]:
    """Every event's ``(start, stop)``, one row per event, unvalidated.

    An :class:`~neurospatial.Intervals` gives all its rows in its own (time)
    order, so row ``i`` is ``intervals[i]``; its ``windows`` would drop
    zero-duration rows and lose that correspondence. A pynapple
    ``IntervalSet``'s inclusive ``end`` becomes the next float above it.
    Anything else is read as an array.
    """
    from neurospatial._interval_table import Intervals
    from neurospatial._pynapple import interval_rows, is_pynapple_type

    if isinstance(intervals, Intervals):
        return np.column_stack([intervals.start, intervals.stop]).reshape(-1, 2)
    if is_pynapple_type(intervals, "IntervalSet"):
        return interval_rows(intervals)
    return np.asarray(intervals, dtype=np.float64)


def _checked_intervals(
    intervals: Any,
    operation: str,
    *,
    name: str = "intervals",
    allow_empty: bool = False,
    example: str | None = None,
) -> NDArray[np.float64]:
    """Event windows as finite ``(start, stop)`` rows with ``start < stop``.

    Parameters
    ----------
    intervals : array_like of shape (n_events, 2), Intervals or IntervalSet
        The windows, in seconds, read by :func:`_event_rows`.
    operation, name : str
        The calling function and argument, named in the error.
    allow_empty : bool, default=False
        Return no rows, shape (0, 2), for an empty input instead of refusing it.
    example : str, optional
        Where such an array comes from, offered in the error's fix.

    Returns
    -------
    NDArray[np.float64], shape (n_events, 2)
        The windows, in input order (an ``Intervals``' row order).
    """
    windows = _event_rows(intervals)
    if allow_empty and windows.size == 0:
        return windows.reshape(0, 2)
    ids = getattr(intervals, "interval_ids", None)
    if ids is not None and windows.ndim == 2 and np.any(windows[:, 1] <= windows[:, 0]):
        empty = np.asarray(ids)[windows[:, 1] <= windows[:, 0]]
        raise ValueError(
            _format_error(
                f"{operation}: {name} has events with no duration (interval_id "
                f"{empty[:5].tolist()}).",
                why="each event's spikes are those at start <= t < stop, so an "
                "event with stop == start holds none.",
                fix=f"select the events with duration: {name}[{name}.durations > 0].",
            )
        )
    if (
        windows.ndim != 2
        or windows.shape[1] != 2
        or len(windows) == 0
        or not np.all(np.isfinite(windows))
        or np.any(windows[:, 1] <= windows[:, 0])
    ):
        raise ValueError(
            _format_error(
                f"{operation}: {name} must be finite (start, stop) rows in seconds "
                f"with start < stop, got shape {windows.shape}.",
                why="each row is one event, and spikes at start <= t < stop "
                "belong to it",
                fix="pass an Intervals of the events or an array of shape "
                "(n_events, 2)"
                + (f", such as {example}" if example else " in seconds"),
            )
        )
    return windows


def _posterior_times(
    times: Any,
    n_time_bins: int,
    operation: str,
    *,
    why: str,
    distinct: bool = False,
    increasing: bool = False,
) -> NDArray[np.float64]:
    """One finite time per posterior row, optionally ordered.

    Parameters
    ----------
    times : array_like, shape (n_time_bins,)
        Time of each posterior row, in seconds.
    n_time_bins : int
        Number of posterior rows.
    operation : str
        The calling function, for the refusal message.
    why : str
        Why the caller needs the time of every row in order, for the
        refusal of non-finite or unordered times.
    distinct : bool, default=False
        Require at least two distinct times, for a fit along time.
    increasing : bool, default=False
        Require strictly increasing times.

    Returns
    -------
    NDArray[np.float64], shape (n_time_bins,)
        ``times`` as float64.

    Raises
    ------
    ValueError
        If ``times`` does not hold one entry per row, holds NaN or Inf, or
        breaks the ``distinct`` or ``increasing`` rule.
    """
    values: NDArray[np.float64] = np.asarray(times, dtype=np.float64)
    if values.shape != (n_time_bins,):
        raise ValueError(
            _format_error(
                f"{operation}: times has {values.size} entries in shape "
                f"{values.shape}, but posterior has {n_time_bins} rows.",
                why="each posterior row is the decode at one time",
                fix="pass one finite time per posterior row, in seconds, with "
                "shape (n_time_bins,); drop the times of any rows you dropped",
            )
        )
    finite = np.isfinite(values)
    if not finite.all():
        raise ValueError(
            _format_error(
                f"{operation}: times contains NaN or Inf at "
                f"{int(np.sum(~finite))} of {n_time_bins} rows.",
                why=why,
                fix="drop those rows from both posterior and times",
            )
        )
    if distinct and np.ptp(values) == 0:
        raise ValueError(
            _format_error(
                f"{operation} needs at least two distinct times, but every "
                "time bin has the same time.",
                why="a line through identical times has no slope",
                fix="pass the center time of each posterior row, in seconds",
            )
        )
    if increasing and np.any(np.diff(values) <= 0):
        raise ValueError(
            _format_error(
                f"{operation}: times must be strictly increasing from one "
                "posterior row to the next.",
                why=why,
                fix="sort the posterior rows and their times together, order "
                "= np.argsort(times); posterior, times = posterior[order], "
                "times[order], and drop rows with duplicate times",
            )
        )
    return values


def _probability_rows(
    posterior: Any,
    operation: str,
    *,
    upper: Literal["one", "at_most_one"],
    allow_empty: bool,
) -> NDArray[np.float64]:
    """Refuse rows that are not a probability mass over the bins.

    Parameters
    ----------
    posterior : array_like, shape (n_time_bins, n_bins)
        Posterior mass per bin.
    operation : str
        The calling function, for the refusal message.
    upper : {"one", "at_most_one"}
        What a row with mass sums to: 1, or at most 1, for a template's
        share of a joint decode. Sums are compared with 1 within the
        tolerance a ``DecodingResult`` accepts (``1e-6``, which covers
        float32 rounding).
    allow_empty : bool
        Whether a row may have no mass (sum exactly 0): a time bin without
        spikes that ``empty_time_bins="zero"`` zeroes, or a time bin in
        which a template's probability underflowed to 0 in its share.

    Returns
    -------
    NDArray[np.float64], shape (n_time_bins, n_bins)
        The posterior as float64.

    Raises
    ------
    ValueError
        If a row holds NaN or Inf or a negative entry, or breaks ``upper``
        or ``allow_empty``.
    """
    from neurospatial.decoding import _ROW_SUM_TOLERANCE

    values = np.asarray(posterior, dtype=np.float64)
    finite = np.isfinite(values).all(axis=1)
    negative = finite & (values < 0).any(axis=1)
    checked = finite & ~negative
    row_sums = values.sum(axis=1)
    has_mass = row_sums != 0
    empty = checked & ~has_mass & (not allow_empty)
    if upper == "one":
        unnormalized = (
            checked & has_mass & (np.abs(row_sums - 1.0) > _ROW_SUM_TOLERANCE)
        )
    else:
        unnormalized = checked & (row_sums > 1.0 + _ROW_SUM_TOLERANCE)
    bad = ~finite | negative | empty | unnormalized
    if not np.any(bad):
        return values
    worst = (
        row_sums[unnormalized][np.argmax(np.abs(row_sums[unnormalized] - 1.0))]
        if np.any(unnormalized)
        else np.nan
    )
    share = upper == "at_most_one"
    # Each kind of bad row: which rows, what is wrong with them, and why it matters.
    kinds = [
        (
            ~finite,
            "contain NaN or Inf",
            "a row with NaN has no decoded position"
            + ("" if share else " but would be read as the track start (bin 0)"),
        ),
        (negative, "have negative entries", "a negative entry is not a probability"),
        (empty, "have no mass", "a row without mass has no decoded position"),
        (
            unnormalized,
            ("sum to more than 1" if share else "do not sum to 1")
            + f" (worst row sums to {worst:.6g}, |row sum - 1| = "
            f"{abs(worst - 1.0):.2g})",
            "a row summing to more than 1 is not a probability"
            if share
            else "a row that does not sum to 1 weighs its time bin more or "
            "less than the others (a sampled fit draws the missing mass at the "
            "track start)",
        ),
    ]
    found = [(rows, problem, why) for rows, problem, why in kinds if np.any(rows)]
    fix = (
        "drop undecodable time bins together with their times, keep = "
        "np.isfinite(posterior).all(axis=1)"
        + ("" if allow_empty else " & (posterior.sum(axis=1) > 0)")
        + "; posterior, times = posterior[keep], times[keep]"
        + (
            "; renormalize rows that only lack mass with posterior / "
            "posterior.sum(axis=1, keepdims=True)"
            if upper == "one"
            else ""
        )
    )
    raise ValueError(
        _format_error(
            f"{operation} needs each posterior row to be a probability mass "
            "over the bins"
            + (", or one template's share of one," if share else ",")
            + f" but {int(np.sum(bad))} of {len(values)} rows are not: "
            + "; ".join(f"{int(np.sum(rows))} {problem}" for rows, problem, _ in found)
            + ".",
            why="; ".join(why for _, _, why in found),
            fix=fix,
        )
    )


def _selected_units(
    unit_ids: Any,
    n_units: int,
    operation: str,
    labels: Any = None,
) -> NDArray[np.bool_]:
    """The units named by ``unit_ids`` as a boolean mask, ``(n_units,)``.

    ``None`` selects every unit. Otherwise ``unit_ids`` is a 1-D array of
    distinct unit ids, in any order. They are read against ``labels``, the
    labels the spike input carries (a dict's keys, a ``TsGroup``'s index),
    and otherwise against the default labels ``np.arange(n_units)``.
    """
    mask = np.ones(n_units, dtype=bool)
    if unit_ids is None:
        return mask
    ids = np.asarray(unit_ids)
    if ids.dtype == np.bool_:
        raise ValueError(
            _format_error(
                f"{operation}: unit_ids is a boolean array, not unit ids.",
                why="unit_ids names units by id, as everywhere else; "
                "a mask has one entry per unit instead",
                fix="pass the selected ids, e.g. unit_ids=np.flatnonzero(mask)",
            )
        )
    carried = labels is not None
    if ids.ndim != 1 or (not carried and ids.size and ids.dtype.kind not in "iu"):
        raise ValueError(
            _format_error(
                f"{operation}: unit_ids must be a 1-D array of integer unit ids, "
                f"got dtype {ids.dtype} and shape {ids.shape}."
                if not carried
                else f"{operation}: unit_ids must be a 1-D array of unit ids, "
                f"got shape {ids.shape}.",
                why="units are selected by their ids",
                fix="pass e.g. unit_ids=np.array([0, 2, 5])",
            )
        )
    available = np.asarray(labels).tolist() if carried else list(range(n_units))
    position = {label: index for index, label in enumerate(available)}
    wanted = ids.tolist()
    unknown = [unit for unit in wanted if unit not in position]
    if unknown:
        shown = available if len(available) <= 20 else [*available[:20], "..."]
        raise ValueError(
            _format_error(
                f"{operation}: unit_ids {unknown} are not among the units "
                f"(available ids: {shown}).",
                why="an id is a unit's label: the one its spike group carries, "
                "or its position in a plain list of spike trains",
                fix="pass ids from the available ids",
            )
        )
    if len(set(wanted)) != len(wanted):
        raise ValueError(
            _format_error(
                f"{operation}: unit_ids repeats a unit.",
                why="each unit takes part once",
                fix="pass np.unique(unit_ids)",
            )
        )
    mask[:] = False
    mask[[position[unit] for unit in wanted]] = True
    return mask
