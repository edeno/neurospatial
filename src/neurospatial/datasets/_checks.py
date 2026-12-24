"""The automatic checks every dataset session passes before it is returned.

Two checks refuse, because a failure means the arrays would be wrong:

- **clock**: spikes (the units' and every detected spike in ``rec.marks``),
  events and epochs are on the tracking clock, and within the file's own
  table of recording epochs where the loader gives its span
  (``rec.recorded_span``);
- **units**: the position span and sampling rate match what the dataset
  states. The span leaves out the farthest 0.1% of samples at either end of
  each axis, so a few stray samples neither refuse a session nor hide a
  wrong scale; where only they reach past the stated range, a watch-out
  says so. A value no source states, inferred from the dataset's files, is
  compared too, but a mismatch with it warns instead of refusing: only a
  stated fact shows the arrays are wrong.

A refusal raises :class:`~neurospatial.datasets.DatasetCheckError` unless the
caller accepts it with ``accept_failed_checks``; an accepted failure is kept
in ``rec.failed_checks`` and heads ``rec.watch_outs``. The other checks only
describe: samples at exactly the origin, held and fast tracking samples,
speed samples far faster than the rest (likely tracking jumps), tracked
samples outside the environment, and units silent in the analysed
epochs go into ``rec.watch_outs`` with their numbers. No check changes an
array.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from neurospatial._exceptions import InputError, _format_error
from neurospatial._intervals import _merge
from neurospatial.datasets._errors import REFUSING_CHECKS, DatasetCheckError
from neurospatial.datasets._recording import (
    Recording,
    all_epoch_rows,
    tracked_epoch_rows,
    tracked_mask,
    untracked_epoch_rows,
)

__all__ = ["Stated", "run_checks"]

#: How far a time may lie outside a span and still count as within it: a
#: share of the span's length, ``CLOCK_SLACK``, at most ``CLOCK_SLACK_CAP``
#: seconds. The tracked span and each stretch of untracked epochs get it at
#: their edges, and untracked epochs that close together form one stretch.
#: The errors the clock check guards against (milliseconds read as seconds,
#: a second clock with another zero) put times off by about the session's
#: length or more; acquisition edges differ by much less. Strict
#: containment refused real sessions that are on one clock: hc-11
#: Achilles' maze epoch ends 0.026 s after the last tracking sample, the
#: Yartsev bat's spikes run 6.6 s past its tracking, and DANDI 000044
#: Gatsby 08022013's spikes run 5.4 s past its last sleep-state row, whose
#: rows leave 1 s between them. The cap keeps a long session's slack from
#: hiding an offset such as 22.6 s.
CLOCK_SLACK = 0.01
#: The largest slack in seconds, whatever the span's length.
CLOCK_SLACK_CAP = 10.0
#: Largest relative difference between the measured and stated sampling rate.
RATE_TOLERANCE = 0.01
#: The share of samples left out at either end of each axis when the position
#: span is measured. A unit or scale error moves every sample; a tracking
#: glitch moves a few, which would set the span from end to end. Of 438 real
#: sessions of 20 datasets, three reach past the stated range from end to
#: end; without these samples all 438 lie within it, and each still falls
#: outside when its positions are scaled by 10, 100 or 1000 either way.
SPAN_TAIL = 0.001
#: Share of samples exactly at the origin above which a watch-out is given.
ZERO_SHARE = 0.001
#: Repeats of the sample before from which a run of samples counts as held:
#: 10 repeats, so 11 identical samples.
MIN_HELD_REPEATS = 10
#: Where no source states a speed limit, speed samples faster than
#: ``JUMP_FACTOR`` times the 99.9th percentile of speed are reported as
#: likely tracking jumps. A heuristic, and a fallback only: it misses jumps
#: in more than 0.1% of samples, whose speeds then set the 99.9th
#: percentile, which a stated limit does not. On the six default sessions
#: the fastest step was at most 1.2 times the 99.9th percentile, except the
#: forli_2025 bat's (17.8 m/s against 4.4 m/s).
JUMP_FACTOR = 2.0


@dataclass(frozen=True)
class Stated:
    """What a dataset states about its sessions, to check the arrays against.

    Each value has a basis. ``"stated"``: a source (the paper, the archive's
    description, the file's own metadata) states it, and a session that
    disagrees is refused. ``"inferred"``: no source read states it, and it
    was worked out from the dataset's files; a session that disagrees loads
    with a watch-out, since the inference, not the session, may be wrong.

    Parameters
    ----------
    sampling_rate : float
        The position sampling rate in Hz.
    position_span : tuple of float or None, default None
        ``(low, high)``: the range, in ``position_units``, that the largest
        per-axis span of the tracked positions must lie in, from the
        apparatus. The span compared runs from the 0.1st to the 99.9th
        percentile of each axis. Required for a recording with positions.
    speed_limit : float or None, default None
        The fastest believable speed, in ``position_units`` per second,
        where a source states one; None counts no fast steps.
    speed_limit_source : str, default ""
        Where ``speed_limit`` is stated. Required with ``speed_limit``.
    sampling_rate_basis, position_span_basis : {"stated", "inferred"}, default "stated"
        Whether a source states the value or it was inferred from the files.
    sampling_rate_source, position_span_source : str, default ""
        Where the value is stated, or the evidence it was inferred from.
        Required for an inferred value.

    Raises
    ------
    InputError
        If a number is not finite and positive, ``position_span`` is not a
        ``(low, high)`` pair with ``low <= high``, a basis is not
        ``"stated"`` or ``"inferred"``, an inferred value has no evidence,
        or ``speed_limit`` has no source.
    """

    sampling_rate: float
    position_span: tuple[float, float] | None = None
    speed_limit: float | None = None
    speed_limit_source: str = ""
    sampling_rate_basis: Literal["stated", "inferred"] = "stated"
    sampling_rate_source: str = ""
    position_span_basis: Literal["stated", "inferred"] = "stated"
    position_span_source: str = ""

    def __post_init__(self) -> None:
        problems = []
        if not _positive(self.sampling_rate):
            problems.append(f"sampling_rate {self.sampling_rate!r} is not positive")
        for name in ("sampling_rate", "position_span"):
            basis = getattr(self, f"{name}_basis")
            if basis not in ("stated", "inferred"):
                problems.append(f"{name}_basis {basis!r} is not 'stated' or 'inferred'")
            elif basis == "inferred" and not getattr(self, f"{name}_source").strip():
                problems.append(f"{name} is inferred but {name}_source is empty")
        if self.position_span is not None:
            span = tuple(self.position_span)
            if not (
                len(span) == 2
                and all(_positive(value, zero=True) for value in span)
                and span[0] <= span[1]
            ):
                problems.append(
                    f"position_span {self.position_span!r} is not (low, high) "
                    "with 0 <= low <= high"
                )
            else:
                object.__setattr__(
                    self, "position_span", (float(span[0]), float(span[1]))
                )
        if self.speed_limit is not None:
            if not _positive(self.speed_limit):
                problems.append(f"speed_limit {self.speed_limit!r} is not positive")
            if not self.speed_limit_source.strip():
                problems.append("speed_limit has no speed_limit_source")
        if problems:
            raise InputError(
                _format_error(
                    f"Stated facts are invalid: {'; '.join(problems)}.",
                    why="the clock and units checks compare each session with "
                    "these numbers, and a speed limit is used only where a "
                    "source states it.",
                    fix="give the sampling rate in Hz, the expected span as "
                    "(low, high) in the positions' unit, the evidence for any "
                    "value inferred from the files, and a speed limit only with "
                    "the source that states it.",
                )
            )


def _positive(value: Any, *, zero: bool = False) -> bool:
    """Whether ``value`` is a finite real number above 0 (or at least 0)."""
    if isinstance(value, bool) or not isinstance(value, int | float | np.number):
        return False
    return bool(np.isfinite(value) and (value >= 0 if zero else value > 0))


def run_checks(
    rec: Recording,
    *,
    stated: Stated,
    accept_failed_checks: tuple[str, ...] = (),
) -> Recording:
    """Check a session as its loader built it; refuse or describe what fails.

    Parameters
    ----------
    rec : Recording
        The session as its loader built it, with the dataset's own
        ``watch_outs`` and no ``failed_checks``.
    stated : Stated
        What the dataset states about the session.
    accept_failed_checks : tuple of str, default ()
        Refusing checks (``"clock"``, ``"units"``) to load through. A named
        check that passes changes nothing.

    Returns
    -------
    Recording
        ``rec`` with ``failed_checks`` set to the accepted failures and
        ``watch_outs`` extended: accepted failures first, then the dataset's
        own entries, then the warning checks' findings, a disagreement with
        an inferred value and a span only stray samples stretch among them.
        The arrays are unchanged.

    Raises
    ------
    DatasetCheckError
        If a refusing check fails and is not in ``accept_failed_checks``.
    InputError
        If ``accept_failed_checks`` names an unknown check, ``stated`` has
        no ``position_span`` for a recording with positions, or ``rec`` has
        been checked already (``failed_checks`` set, or ``watch_outs``
        holding a finding these checks make).
    """
    accepted = _accepted(accept_failed_checks)
    if rec.failed_checks:
        raise _already_checked(rec, f"failed_checks is {rec.failed_checks!r}")
    if rec.positions is not None and stated.position_span is None:
        raise InputError(
            _format_error(
                f"{rec.dataset}/{rec.session} has positions, but the stated facts "
                "give no position_span.",
                why="the units check compares the tracked span with the stated "
                "apparatus to catch a unit or scale error.",
                fix="state the range the largest per-axis span must lie in, "
                "for example Stated(..., position_span=(80.0, 120.0)) for a "
                "1 m box in cm.",
            )
        )
    units_refusal, units_warning = _units_findings(rec, stated)
    failures = {
        name: finding
        for name, finding in (
            ("clock", _clock_finding(rec)),
            ("units", units_refusal),
        )
        if finding is not None
    }
    if refused := {
        name: text for name, text in failures.items() if name not in accepted
    }:
        raise DatasetCheckError(rec.dataset, rec.session, refused)
    flagged = [
        f"failed the {name} check, loaded with accept_failed_checks: {text}"
        for name, text in failures.items()
    ]
    warnings = [
        finding
        for finding in (
            units_warning,
            _origin_finding(rec),
            _held_and_fast_finding(rec, stated),
            _speed_jump_finding(rec) if stated.speed_limit is None else None,
            _outside_finding(rec),
            _silent_units_finding(rec),
        )
        if finding is not None
    ]
    if repeated := [finding for finding in warnings if finding in rec.watch_outs]:
        raise _already_checked(rec, f"watch_outs already holds {repeated[0][:60]!r}...")
    return dataclasses.replace(
        rec,
        watch_outs=(*flagged, *rec.watch_outs, *warnings),
        failed_checks=tuple(failures),
    )


def _already_checked(rec: Recording, sign: str) -> InputError:
    """The error for checking a recording the checks already returned."""
    return InputError(
        _format_error(
            f"{rec.dataset}/{rec.session} has been checked already: {sign}.",
            why="checking it again would repeat every finding in watch_outs.",
            fix="call run_checks once, on the recording as the loader built it.",
        )
    )


def _accepted(accept_failed_checks: Any) -> set[str]:
    """The accepted check names, refusing a lone string or an unknown name."""
    names = (
        [accept_failed_checks]
        if isinstance(accept_failed_checks, str)
        else list(accept_failed_checks)
    )
    unknown = [name for name in names if name not in REFUSING_CHECKS]
    if isinstance(accept_failed_checks, str) or unknown:
        raise InputError(
            _format_error(
                f"accept_failed_checks={accept_failed_checks!r} names "
                f"{unknown or names}, not a tuple of refusing checks.",
                why=f"only the {' and '.join(map(repr, REFUSING_CHECKS))} checks "
                "refuse a load; the others only add watch-outs.",
                fix="pass a tuple of check names, for example "
                "accept_failed_checks=('clock',).",
            )
        )
    return set(names)


def _clock_finding(rec: Recording) -> str | None:
    """What disagrees with the tracking clock, with numbers; None if nothing."""
    times = rec.times
    first, last = float(times[0]), float(times[-1])
    problems = []
    overlapping = []
    rows = all_epoch_rows(rec.epochs)
    untracked = untracked_epoch_rows(times, rec.epochs)
    if len(rows) and not len(tracked_epoch_rows(times, rec.epochs)):
        problems.append(
            f"no epoch holds a tracking sample: epochs run from {rows.min():.6g} to "
            f"{rows.max():.6g} s, tracking from {first:.6g} to {last:.6g} s"
        )
    # A trial whose electrodes were not sorted holds detected spikes in
    # rec.marks only; they are recorded data on the same clock all the same.
    marks = rec.marks.times if rec.marks is not None else ()
    trains = [train for train in (*rec.spike_times, *marks) if train.size]
    spikes = np.concatenate(trains) if trains else np.empty(0)
    if (past := _past_recorded_span(rec, spikes)) is not None:
        problems.append(past)
    slack = _slack(last - first)
    near = (spikes >= first - slack) & (spikes <= last + slack)
    outside = ~(near | _within_any(spikes, _widened(untracked)))
    if n_outside := int(outside.sum()):
        problems.append(
            f"{n_outside} of {spikes.size} spikes ({n_outside / spikes.size:.2%}) lie "
            f"outside the tracked span {first:.6g} to {last:.6g} s (give or take "
            f"{slack:.3g} s) and outside every untracked epoch (give or take the "
            f"same share of its length); spikes run from {spikes.min():.6g} to "
            f"{spikes.max():.6g} s"
        )
    start = min(first, float(spikes.min())) if spikes.size else first
    stop = max(last, float(spikes.max())) if spikes.size else last
    margin = _slack(stop - start)
    span = f"the recording ({start:.6g} to {stop:.6g} s, give or take {margin:.3g} s)"
    for name, table in rec.epochs.items():
        beyond = (table[:, 0] < start - margin) | (table[:, 1] > stop + margin)
        if n_beyond := int(beyond.sum()):
            row = table[np.argmax(beyond)]
            problems.append(
                f"epochs[{name!r}] has {_count(n_beyond, 'row')} of {len(table)} "
                f"outside {span}, the first [{row[0]:.6g}, {row[1]:.6g}] s"
            )
        ordered = table[np.argsort(table[:, 0], kind="stable")]
        reach = np.maximum.accumulate(ordered[:-1, 1])
        overlaps = ordered[1:, 0] < reach
        if n_overlaps := int(overlaps.sum()):
            at = int(np.argmax(overlaps))
            overlapping.append(
                f"epochs[{name!r}] has {_count(n_overlaps, 'row')} starting "
                f"before an earlier row ends, the first [{ordered[at + 1, 0]:.6g}, "
                f"{ordered[at + 1, 1]:.6g}] s before {reach[at]:.6g} s"
            )
    for name, values in rec.events.items():
        outer = (values < start - margin) | (values > stop + margin)
        beyond = np.asarray(outer if outer.ndim == 1 else outer.any(axis=1))
        if n_beyond := int(beyond.sum()):
            problems.append(
                f"events[{name!r}] has {_count(n_beyond, 'event')} of {len(values)} "
                f"outside {span}; its times run from {values.min():.6g} to "
                f"{values.max():.6g} s"
            )
    found = []
    if problems:
        found.append(
            "; ".join(problems)
            + ". Spike, event and epoch times must be seconds on the clock of "
            "times: check each one's unit (milliseconds or samples read as "
            "seconds) and its zero (a second clock)."
        )
    if overlapping:
        found.append(
            "; ".join(overlapping)
            + ". The rows of one epoch name must not overlap, or a sample would "
            "be counted twice: check that the file's start and stop columns are "
            "read as such, then merge the overlapping rows, or give rows of "
            "different conditions their own names."
        )
    return " ".join(found) or None


def _past_recorded_span(rec: Recording, spikes: NDArray[np.float64]) -> str | None:
    """Spikes, epochs and events outside the file's own epochs table, in numbers.

    An untracked epoch vouches for the spikes in it, but sleep states scored
    from the recording the spikes come from are on their clock whatever that
    is, so they cannot show it is the tracking's; the file's table can.
    """
    if rec.recorded_span is None:
        return None
    start, stop = rec.recorded_span
    slack = _slack(stop - start)
    found = []
    reached = []
    for name, values in (
        ("spikes", spikes),
        *((f"epochs[{key!r}]", rows) for key, rows in rec.epochs.items()),
        *((f"events[{key!r}]", rows) for key, rows in rec.events.items()),
    ):
        if not values.size:
            continue
        rows = values.reshape(len(values), -1)
        outside = np.any((rows < start - slack) | (rows > stop + slack), axis=1)
        if n_outside := int(outside.sum()):
            found.append(f"{n_outside} of {len(rows)} {name} ({outside.mean():.1%})")
            reached += [float(rows.min()), float(rows.max())]
    if not found:
        return None
    before, after = start - min(reached), max(reached) - stop
    past = " and ".join(
        f"up to {by:.1f} s {side} it"
        for by, side in ((before, "before"), (after, "after"))
        if by > slack
    )
    same = [
        f"epochs[{name!r}]"
        for name, rows in rec.epochs.items()
        for row in rows
        if abs(row[1] - row[0] - max(before, after)) < 1.0
    ]
    return (
        f"{', '.join(found)} lie outside the recording as the file's own epochs "
        f"table gives it ({start:.6g} to {stop:.6g} s), {past}"
        + (f", the length of {same[0]} to within 1 s" if same else "")
        + ", so they cannot be on that table's clock"
    )


def _slack(length: float) -> float:
    """``CLOCK_SLACK`` of a span's ``length``, at most ``CLOCK_SLACK_CAP`` seconds."""
    return min(CLOCK_SLACK * length, CLOCK_SLACK_CAP)


def _widened(rows: NDArray[np.float64]) -> NDArray[np.float64]:
    """Untracked epochs as stretches widened by their ``_slack``, shape (n, 2).

    The edges of an untracked epoch are acquisition edges too: a sleep
    scoring that stops a few seconds before the electrophysiology does, or
    whose rows leave a second between them, is on the same clock. Rows a gap
    apart no wider than the slack of the stretch they would form are joined,
    and each stretch is widened by its own slack.
    """
    starts, stops = _merge(rows).T
    joined: list[list[float]] = []
    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        if joined and start - joined[-1][1] <= _slack(stop - joined[-1][0]):
            joined[-1][1] = max(joined[-1][1], stop)
        else:
            joined.append([start, stop])
    stretches = np.array(joined, dtype=np.float64).reshape(-1, 2)
    margin = np.minimum(
        CLOCK_SLACK * (stretches[:, 1] - stretches[:, 0]), CLOCK_SLACK_CAP
    )
    return np.column_stack([stretches[:, 0] - margin, stretches[:, 1] + margin])


def _within_any(
    values: NDArray[np.float64], rows: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Whether each value lies in any closed ``[start, stop]`` row, shape (n,)."""
    if len(rows) == 0 or values.size == 0:
        return np.zeros(values.size, dtype=bool)
    starts, stops = _merge(rows).T
    index = np.searchsorted(starts, values, side="right") - 1
    inside: NDArray[np.bool_] = (index >= 0) & (values <= stops[np.maximum(index, 0)])
    return inside


def _units_findings(rec: Recording, stated: Stated) -> tuple[str | None, str | None]:
    """How the span or sampling rate disagrees with the dataset's values.

    The span is measured without the farthest ``SPAN_TAIL`` of samples at
    either end of each axis: whether the unit and scale are right does not
    depend on a few stray samples.

    Returns
    -------
    refusal, warning : str or None
        The disagreements with stated values, which refuse, and with
        inferred values, which warn, as does a span outside the range only
        because of its farthest samples; None where there are none.
    """
    found: dict[str, list[str]] = {"stated": [], "inferred": []}
    stray = None
    rate = rec.sampling_rate
    if abs(rate / stated.sampling_rate - 1) > RATE_TOLERANCE:
        found[stated.sampling_rate_basis].append(
            f"the sampling rate is {rate:.6g} Hz (one over the median interval), "
            f"not the {_against(stated, 'sampling_rate', f'{stated.sampling_rate:g} Hz')} "
            f"within {RATE_TOLERANCE:.0%}"
        )
    if rec.positions is not None and stated.position_span is not None:
        low, high = stated.position_span
        units = rec.position_units
        tracked = rec.positions[tracked_mask(rec.positions)]
        if len(tracked) == 0:
            found["stated"].append(
                "no position sample is tracked, so the span is unknown"
            )
        else:
            tails = np.quantile(tracked, [SPAN_TAIL, 1 - SPAN_TAIL], axis=0)
            spans = tails[1] - tails[0]
            ends = np.ptp(tracked, axis=0)
            axis, reach = int(np.argmax(spans)), int(np.argmax(ends))
            expected = _against(stated, "position_span", f"{low:g} to {high:g} {units}")
            if not low <= spans[axis] <= high:
                found[stated.position_span_basis].append(
                    f"the largest position span is {spans[axis]:.4g} {units} (axis "
                    f"{axis}) without the farthest {SPAN_TAIL:.1%} of samples at "
                    f"either end ({ends[reach]:.4g} {units}, axis {reach}, with "
                    f"them), outside the {expected}"
                )
            elif not low <= ends[reach] <= high:
                stray = (
                    f"the largest position span is {ends[reach]:.4g} {units} (axis "
                    f"{reach}), outside the {expected}; without the farthest "
                    f"{SPAN_TAIL:.1%} of samples at either end it is "
                    f"{spans[axis]:.4g} {units} (axis {axis}), within it. So the "
                    "unit and scale agree with that range, and a few samples lie "
                    "far from the rest: stray tracking, or the animal beyond the "
                    "apparatus. They are kept as stored."
                )
    advice = (
        "Check the position unit and scale (cm, m or pixels, and any "
        "calibration) and the sampling rate against the file and the paper."
    )
    refusal = None
    if found["stated"]:
        refusal = "; ".join(found["stated"]) + ". " + advice
    warning = None
    if found["inferred"]:
        warning = (
            "; ".join(found["inferred"])
            + ". That value is inferred, not stated for this session, so the "
            "session is loaded: the inference may not hold for it. " + advice
        )
    if stray is not None:
        warning = stray if warning is None else f"{warning} Also, {stray}"
    return refusal, warning


def _against(stated: Stated, name: str, value: str) -> str:
    """``"stated 50 Hz (source)"`` or ``"50 Hz inferred from <evidence>"``."""
    basis = getattr(stated, f"{name}_basis")
    source = getattr(stated, f"{name}_source").strip()
    if basis == "inferred":
        return f"{value} inferred from {source}"
    return f"stated {value} ({source})" if source else f"stated {value}"


def _origin_finding(rec: Recording) -> str | None:
    """Samples exactly at the origin, when more than ``ZERO_SHARE`` of all.

    Only for 2-D and 3-D positions: on a 1-D track, 0 can be the track's end.
    """
    if rec.positions is None or rec.n_dims < 2:
        return None
    at_origin = np.all(rec.positions == 0, axis=1)
    share = float(at_origin.mean())
    if share <= ZERO_SHARE:
        return None
    origin = "(" + ", ".join(["0"] * rec.n_dims) + ")"
    return (
        f"{int(at_origin.sum())} position samples ({share:.2%}) are exactly at "
        f"{origin}: likely lost tracking stored as zeros. They are kept as "
        "stored; set them to NaN before analysis if the animal cannot be at "
        "the origin."
    )


def _held_and_fast_finding(rec: Recording, stated: Stated) -> str | None:
    """Held runs and, with a stated speed limit, fast steps; None if neither."""
    if rec.positions is None:
        return None
    held, runs, seconds, longest = _held_samples(rec.times, rec.positions)
    fast = (
        None
        if stated.speed_limit is None
        else _fast_samples(rec.times, rec.positions, held, stated.speed_limit)
    )
    n_fast = 0 if fast is None else int(fast.sum())
    if runs == 0 and n_fast == 0:
        return None
    units = rec.position_units
    found = []
    if runs:
        found.append(
            f"{_count(runs, 'run')} of {MIN_HELD_REPEATS + 1} or more identical "
            f"position samples ({MIN_HELD_REPEATS} or more repeats of the sample "
            f"before; {_count(int(held.sum()), 'repeat')}, {held.mean():.2%} of "
            f"samples, {seconds:.1f} s in all, the longest {longest:.1f} s)"
        )
    if n_fast:
        found.append(
            f"{_count(n_fast, 'sample')} farther from the last believable sample "
            f"before them than {stated.speed_limit:g} {units}/s allows "
            f"({stated.speed_limit_source})"
        )
    text = "; ".join(found) + ". Positions are kept as stored."
    if runs:
        text += (
            " A held run is lost tracking if the tracker repeated its last fix, or "
            "the animal holding still; check before analysing stops (wells, "
            "ripples)."
        )
    if n_fast:
        text += (
            " A fast sample is a tracking glitch or a jump the tracker bridged "
            "after losing the animal."
        )
    if stated.speed_limit is None:
        text += (
            " No speed limit is stated for this dataset, so no samples are counted "
            "against one."
        )
    return text


def _speed_jump_finding(rec: Recording) -> str | None:
    """Speed samples faster than ``JUMP_FACTOR`` times the 99.9th percentile.

    Run only where no speed limit is stated. None unless the fastest is. The speed is the summary's
    (:func:`~neurospatial.datasets._recording.session_speed`).
    """
    _median, _p95, p999, fastest = rec._speed_quantiles
    if not np.isfinite(fastest) or fastest <= JUMP_FACTOR * p999:
        return None
    assert rec._speed is not None
    bar = JUMP_FACTOR * p999
    n_jumps = int(np.sum(rec._speed > bar))
    unit = f" {rec.position_units}/s" if rec.position_units != "arbitrary" else ""
    return (
        f"{_count(n_jumps, 'speed sample')} {'is' if n_jumps == 1 else 'are'} "
        f"faster than {bar:.3g}{unit}, {JUMP_FACTOR:g} times the 99.9th "
        f"percentile of speed ({p999:.3g}{unit}); the fastest is "
        f"{fastest:.3g}{unit}. They are likely tracking jumps. The rule is a "
        f"heuristic (a step more than {JUMP_FACTOR:g} times as fast as all but "
        "the fastest 0.1% of samples), not a speed limit any source states. "
        "Positions are kept as stored."
    )


def _held_samples(
    times: NDArray[np.float64], positions: NDArray[np.float64]
) -> tuple[NDArray[np.bool_], int, float, float]:
    """Samples repeating the one before, in runs of ``MIN_HELD_REPEATS`` or more.

    Returns
    -------
    held : ndarray of bool, shape (n_time,)
        True at each repeat in a long run; the run's first sample, the last
        fix before it, is not held.
    runs : int
        The number of long runs.
    seconds, longest : float
        Their total and longest duration, from the run's first sample to its
        last repeat.
    """
    repeat = np.r_[False, np.all(np.diff(positions, axis=0) == 0, axis=1)]
    edges = np.diff(np.r_[0, repeat.astype(np.int8), 0])
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    long = stops - starts >= MIN_HELD_REPEATS
    starts, stops = starts[long], stops[long]
    counts = np.zeros(len(positions) + 1, dtype=np.int64)
    np.add.at(counts, starts, 1)
    np.add.at(counts, stops, -1)
    held = np.cumsum(counts[:-1]) > 0
    durations = times[stops - 1] - times[starts - 1]
    longest = float(durations.max()) if durations.size else 0.0
    return held, int(long.sum()), float(durations.sum()), longest


def _fast_samples(
    times: NDArray[np.float64],
    positions: NDArray[np.float64],
    held: NDArray[np.bool_],
    speed_limit: float,
) -> NDArray[np.bool_]:
    """Samples farther from the last believable sample than ``speed_limit`` allows.

    One sequential pass over the finite samples that are not held. Two
    samples agree when their distance over the time between them is at most
    ``speed_limit``. The pass starts at the first sample that agrees with
    each of the next two, which agree with each other: a bad first sample
    would otherwise anchor the pass and count every later sample until the
    animal came back near it, and three samples because a glitch held for
    two frames agrees with itself. Samples before the start are fast when
    they do not agree with it; with no three agreeing, the pass starts at the
    first finite sample. Each later sample that agrees with the anchor
    becomes the anchor; one that does not is fast. NaN and held samples do
    not move the anchor, so a one-frame glitch counts once (not its return
    too) and every sample of an excursion counts. The pass is sequential
    because each test depends on the last sample kept.

    Returns
    -------
    ndarray of bool, shape (n_time,)
    """
    fast = np.zeros(len(positions), dtype=bool)
    order = np.flatnonzero(tracked_mask(positions) & ~held).tolist()
    if not order:
        return fast
    points, clock = positions.tolist(), times.tolist()

    def agree(a: int, b: int) -> bool:
        reach = speed_limit * abs(clock[b] - clock[a])
        return bool(math.dist(points[a], points[b]) <= reach)

    first = next(
        (
            i
            for i in range(len(order) - 2)
            if agree(order[i], order[i + 1])
            and agree(order[i], order[i + 2])
            and agree(order[i + 1], order[i + 2])
        ),
        0,
    )
    anchor = order[first]
    for k in order[:first]:
        fast[k] = not agree(k, anchor)
    for k in order[first + 1 :]:
        if agree(anchor, k):
            anchor = k
        else:
            fast[k] = True
    return fast


def _count(n: int, noun: str) -> str:
    """``"1 run"``, ``"2 runs"``: a count and its noun."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def gap_stats(
    times: NDArray[np.float64], threshold: float
) -> tuple[int, float, float] | None:
    """The intervals between samples longer than ``threshold``, in numbers.

    Parameters
    ----------
    times : ndarray, shape (n_time,)
        Sample times in seconds, increasing.
    threshold : float
        Seconds; a longer interval between consecutive samples is a gap.

    Returns
    -------
    (n, total, longest) or None
        The number of gaps, their total and the longest, in seconds; None
        with no gap.
    """
    steps = np.diff(times)
    long = steps > threshold
    if not long.any():
        return None
    return int(long.sum()), float(steps[long].sum()), float(steps.max())


def _outside_finding(rec: Recording) -> str | None:
    """Tracked samples in no bin of the environment; None if each is in one.

    In an arena or room the environment is judged on misfit: samples outside
    it are tracking beyond the apparatus (a head over a wall, a glitch) or an
    environment placed or sized wrong. On a track, a tracked head is
    expected beyond the track's footprint (head-mounted LEDs swing past the
    edge, a raised head projects outward), so there the share is tracking
    spread, unless the track's width was sized from these samples
    (``rec.track_width_quantile``): then the share holds by construction and
    measures nothing, and the finding says so, and gives the share of samples
    left out of that sizing with the animal off the track
    (``rec.track_width_left_out``). Either way the share is split into stopped
    and moving samples at ``params["min_speed"]`` where it is set, and the
    samples are kept; analyses count them in no bin.
    """
    if rec.env is None or rec.positions is None:
        return None
    tracked = tracked_mask(rec.positions)
    n_tracked = int(tracked.sum())
    if n_tracked == 0:
        return None
    outside = np.asarray(rec.env.bin_at(rec.positions[tracked])) < 0
    n_outside = int(outside.sum())
    if n_outside == 0:
        return None
    counted = (
        f"{_count(n_outside, 'tracked position sample')} of {n_tracked} "
        f"({n_outside / n_tracked:.2%}) {'lies' if n_outside == 1 else 'lie'} "
        f"outside the {rec.env_kind} environment (env.bin_at gives -1)"
    )
    kept = "They are kept as stored and fall in no bin."
    if not rec.env.is_linearized_track:
        split = (
            ""
            if rec.params.get("min_speed") is None
            else f"; {_by_speed(rec, outside)}"
        )
        return (
            f"{counted}: tracking beyond the apparatus, or an environment placed "
            f"or sized wrong{split}. {kept}"
        )
    if (quantile := rec.track_width_quantile) is not None:
        left_out = rec.track_width_left_out
        sized = (
            f"about {1 - quantile:.0%} of the samples taken on the track by "
            "construction, since the track's width was set from their "
            f"{quantile:.0%} quantile distance from the track; the other "
            f"{left_out:.1%} of all the samples were taken with the animal off "
            "the track and did not set the width. So the share"
            if left_out
            else f"about {1 - quantile:.0%} by construction, since the "
            "track's width was set from these samples' "
            f"{quantile:.0%} quantile distance from the track, so the share"
        )
        return (
            f"{counted}: {sized} "
            f"measures neither the tracking nor the fit; {_by_speed(rec, outside)}. "
            f"{kept}"
        )
    return (
        f"{counted}: tracking spread beyond the track's footprint, expected of a "
        "tracked head (head-mounted LEDs swing past the edge and a raised head "
        f"projects outward), not by itself misfit; {_by_speed(rec, outside)}. "
        f"{kept}"
    )


def _by_speed(rec: Recording, outside: NDArray[np.bool_]) -> str:
    """The share of stopped and of moving tracked samples that are ``outside``."""
    threshold = rec.params.get("min_speed")
    if threshold is None:
        return "params gives no min_speed, so the share is not split by speed"
    split = (
        None
        if rec._speed is None
        else speed_split(
            rec._speed[rec._tracked], outside, threshold, rec.position_units or ""
        )
    )
    if split is None:
        return "no speed could be computed, so the share is not split by speed"
    return f"{split} are outside"


def speed_split(
    speed: NDArray[np.float64],
    flag: NDArray[np.bool_],
    threshold: float,
    units: str,
) -> str | None:
    """The share of stopped and of moving tracked samples with ``flag`` set.

    A band with no sample is left out.

    Parameters
    ----------
    speed : ndarray, shape (n_tracked,)
        The speed of each tracked (finite) sample, in order: the speed the
        summary prints (:func:`~neurospatial.datasets._recording.session_speed`).
    flag : ndarray of bool, shape (n_tracked,)
        One entry per tracked sample, in order.
    threshold : float
        Below this speed, in ``units`` per second, a sample is stopped.
    units : str
        The positions' length unit, for the text; when empty, the threshold is
        stated without a unit.

    Returns
    -------
    str or None
        ``"X% of stopped (below 10 cm/s) samples and Y% of moving samples"``;
        None when neither band has a sample.
    """
    limit = f"{threshold:g} {units}/s" if units else f"{threshold:g}"
    parts = []
    for name, band in (
        (f"stopped (below {limit})", speed < threshold),
        ("moving", speed >= threshold),
    ):
        if band.any():
            parts.append(f"{flag[band].mean():.1%} of {name} samples")
    return " and ".join(parts) if parts else None


def _silent_units_finding(rec: Recording) -> str | None:
    """Units with no spikes in the analysed epochs; None if every unit fires."""
    fires = rec.units["fires_in_epochs"].to_numpy()
    n_silent = int((~fires).sum())
    if n_silent == 0:
        return None
    where = (
        "params['analysis_epochs']"
        if "analysis_epochs" in rec.params
        else "the tracked span"
    )
    return (
        f"{n_silent} of {rec.n_units} units {'has' if n_silent == 1 else 'have'} no "
        "spikes in the analysed epochs "
        f"({where}); they are kept, as the file lists them, and are "
        "units['fires_in_epochs'] False."
    )
