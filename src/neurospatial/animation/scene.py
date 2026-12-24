"""A physical-clock animation scene shared by inspection and export."""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from threading import RLock
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from neurospatial._exceptions import _format_error
from neurospatial._intervals import (
    DEFAULT_MAX_GAP,
    as_intervals,
    intersect_intervals,
    interval_valid_mask,
    recorded_windows,
    times_in_intervals,
    validate_max_gap,
)
from neurospatial._observation import (
    _validated_signal_times,
    resolve_sample_support,
    validate_break_before,
)
from neurospatial._pynapple import reads_pynapple_samples
from neurospatial._results import read_only_copy
from neurospatial._stacklevel import _external_stacklevel

if TYPE_CHECKING:
    from neurospatial.animation._view import AnimationView
    from neurospatial.decoding import DecodingResult


@dataclass(frozen=True, init=False, eq=False)
class AnimationField:
    """One spatial field stream on its own clock, in seconds.

    ``values`` is a two-dimensional array or a lazy, indexable sequence of
    spatial rows. The source is retained without copying or materializing it.
    Partial NaNs preserve missing spatial observations.

    A row estimated from a window of time, such as a decoded posterior, is
    shown over that window: give each row's window as ``time_bins``. Without
    them each row is held from its time until the next one, only across
    supported intervals; recording gaps, declared breaks and times outside the
    stream show NaN. A held interval must lie wholly inside one epoch; a pair
    of samples on opposite sides of an epoch boundary is shown only at its
    supported exact sample times.

    Parameters
    ----------
    values : array or indexable sequence, shape (n_samples, n_bins)
        Spatial values. Caller-owned sources are never closed by the scene.
    times : array-like, shape (n_samples,)
        Finite, strictly increasing timestamps in seconds.
    time_bins : array-like, shape (n_samples, 2), optional
        The half-open ``[start, stop)`` time each row covers, in seconds, in
        order and without overlap; a row's time lies in its bin. A row with
        ``start == stop`` is shown at that time only. Time in no bin shows
        NaN, so ``max_gap`` and ``break_before`` have no effect. The times of
        a decoding result are bin centers;
        :meth:`Animation.from_decoding` sets their bins.
    cmap : str, default="viridis"
        Matplotlib colormap.
    vmin, vmax : float or None
        Fixed display limits; omitted limits use a bounded sample of rows.
    max_gap : float or None, default=1.0
        Longest interval, in seconds, over which a field row is held until
        the next one; across longer gaps the field shows as missing. ``None``
        holds every row until the next. The default is shared with the
        trajectory analyses.
    break_before : array-like of bool or None
        True at a sample starts a new recording segment.
    epochs : interval-like or None
        Half-open ``[start, stop)`` recording windows in seconds. Exact samples
        at an excluded stop or outside the windows show NaN, and so does the
        part of a time bin outside them. Disabling
        ``max_gap`` does not disable these known recording boundaries.
    label : str or None
        Colorbar label.
    max_opacity : float, default=1.0
        The most opaque the field is drawn, from 0 (invisible) to 1. Below 1,
        what is drawn under the field, such as a video, shows through every
        bin, also where values are high; the along-track panel stays opaque.
    """

    values: Any
    times: np.ndarray
    time_bins: np.ndarray | None
    n_bins: int = dataclass_field(init=False)
    cmap: str
    vmin: float | None
    vmax: float | None
    label: str | None
    max_opacity: float
    max_gap: float | None
    break_before: np.ndarray | None
    epochs: np.ndarray | None
    sample_valid: np.ndarray = dataclass_field(init=False)
    interval_valid: np.ndarray = dataclass_field(init=False)
    # When each row is shown, in time order: row _shown_rows[j] over
    # [_starts[j], _stops[j]), or at _starts[j] alone where the two are equal.
    _starts: np.ndarray = dataclass_field(init=False, repr=False)
    _stops: np.ndarray = dataclass_field(init=False, repr=False)
    _shown_rows: np.ndarray = dataclass_field(init=False, repr=False)
    # Scale statistics read once: native rows (key None) and projections.
    _extremes: dict[bytes | None, tuple[np.ndarray, np.ndarray]] = dataclass_field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __init__(
        self,
        values: Any,
        times: Any,
        *,
        time_bins: Any = None,
        cmap: str = "viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        max_gap: float | None = DEFAULT_MAX_GAP,
        break_before: Any = None,
        epochs: Any = None,
        label: str | None = None,
        max_opacity: float = 1.0,
    ) -> None:
        if not np.isfinite(max_opacity) or not 0.0 <= max_opacity <= 1.0:
            msg = f"max_opacity must be between 0 and 1; got {max_opacity!r}."
            raise ValueError(msg)
        object.__setattr__(self, "max_opacity", float(max_opacity))
        object.__setattr__(
            self,
            "times",
            read_only_copy(_validated_signal_times(times, call="AnimationField")),
        )
        if not hasattr(values, "__getitem__") or not hasattr(values, "__len__"):
            msg = "values must be an indexable sequence of spatial rows."
            raise TypeError(msg)
        if len(values) != len(self.times):
            msg = "values and times must have the same number of samples."
            raise ValueError(msg)
        shape = getattr(values, "shape", None)
        if shape is not None:
            if len(shape) != 2 or shape[1] == 0:
                msg = "values must have shape (n_samples, n_bins)."
                raise ValueError(msg)
            object.__setattr__(self, "n_bins", int(shape[1]))
        else:
            first = np.asarray(values[0])
            if first.ndim != 1 or first.size == 0:
                msg = (
                    "Each values row must be a nonempty one-dimensional spatial field."
                )
                raise ValueError(msg)
            object.__setattr__(self, "n_bins", first.size)
        for name, limit in (("vmin", vmin), ("vmax", vmax)):
            if limit is not None and not np.isfinite(limit):
                msg = f"{name} must be finite or None."
                raise ValueError(msg)
        if vmin is not None and vmax is not None and vmin > vmax:
            msg = "vmin must be less than or equal to vmax."
            raise ValueError(msg)
        object.__setattr__(self, "values", values)
        for name, value in (
            ("cmap", cmap),
            ("vmin", vmin),
            ("vmax", vmax),
            ("label", label),
        ):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "max_gap", validate_max_gap(max_gap))
        flags = validate_break_before(
            break_before, len(self.times), call="AnimationField"
        )
        object.__setattr__(
            self, "break_before", None if flags is None else read_only_copy(flags)
        )
        windows = as_intervals(epochs, name="epochs")
        object.__setattr__(
            self, "epochs", None if windows is None else read_only_copy(windows)
        )
        if time_bins is None:
            object.__setattr__(self, "time_bins", None)
            self._hold_rows()
        else:
            roundoff = _spacing(times, self.times)
            bins = read_only_copy(_checked_time_bins(time_bins, self.times, roundoff))
            object.__setattr__(self, "time_bins", bins)
            self._show_time_bins(bins)
        object.__setattr__(self, "_extremes", {})

    def _set_shown(
        self,
        rows: np.ndarray,
        starts: np.ndarray,
        stops: np.ndarray,
        interval_valid: np.ndarray,
    ) -> None:
        """Record when each row is shown (``_starts``), and the masks that follow."""
        sample_valid = np.zeros(len(self.times), dtype=bool)
        sample_valid[rows] = True
        for name, value in (
            ("_shown_rows", rows),
            ("_starts", starts),
            ("_stops", stops),
            ("sample_valid", sample_valid),
            ("interval_valid", interval_valid),
        ):
            object.__setattr__(self, name, read_only_copy(value))

    def _show_time_bins(self, bins: np.ndarray) -> None:
        """Show each row over its time bin, inside the epochs."""
        wide = np.flatnonzero(bins[:, 1] > bins[:, 0])
        exact = np.flatnonzero(bins[:, 1] == bins[:, 0])
        spans = bins[wide]
        if self.epochs is not None:
            spans = intersect_intervals(spans, self.epochs)
            exact = exact[times_in_intervals(self.epochs, bins[exact, 0])]
        # A span starts in the bin it was cut from.
        rows = wide[np.searchsorted(bins[wide, 0], spans[:, 0], side="right") - 1]
        rows = np.r_[rows, exact]
        starts = np.r_[spans[:, 0], bins[exact, 0]]
        order = np.lexsort((rows, starts))
        rows, starts = rows[order], starts[order]
        stops = np.r_[spans[:, 1], bins[exact, 1]][order]
        # Nothing is missing between two rows whose spans follow on.
        joined = np.zeros(max(len(self.times) - 1, 0), dtype=bool)
        follows = (rows[1:] == rows[:-1] + 1) & (starts[1:] == stops[:-1])
        joined[rows[:-1][follows]] = True
        self._set_shown(rows, starts, stops, joined)

    def _hold_rows(self) -> None:
        """Hold each row from its time until the next, across supported intervals."""
        sample_valid = (
            np.ones(len(self.times), dtype=bool)
            if self.epochs is None
            else times_in_intervals(self.epochs, self.times)
        )
        # A field row is never missing; epochs only decide which exact samples
        # are shown, so the interval gates are those of every row.
        support = resolve_sample_support(
            self.times,
            np.ones(len(self.times), dtype=bool),
            max_gap=self.max_gap,
            epochs=self.epochs,
            break_before=self.break_before,
            result="the animation shows exact samples only",
            # The animation still shows every exact sample; only interpolation
            # between samples is lost, so an empty mask is not an error.
            raise_if_empty=False,
        )
        # A held [start, stop) row needs no observation at its excluded stop.
        # Keep canonical interval gates separate from exact-sample membership.
        held = support.interval_gates
        stops = self.times.copy()
        stops[:-1][held] = self.times[1:][held]
        rows = np.flatnonzero(sample_valid)
        self._set_shown(rows, self.times[rows], stops[rows], held)

    def __copy__(self) -> AnimationField:
        result = object.__new__(type(self))
        result.__setstate__(self.__dict__)
        return result

    def __deepcopy__(self, memo: dict[int, Any]) -> AnimationField:
        result = self.__copy__()
        memo[id(self)] = result
        return result

    def __setstate__(self, state: dict[str, Any]) -> None:
        for name, value in state.items():
            if name != "values" and isinstance(value, np.ndarray):
                value = read_only_copy(value)
            object.__setattr__(self, name, value)

    def __len__(self) -> int:
        return len(self.times)

    def __getitem__(self, index: Any) -> Any:
        """Read spatial rows; a single-row result owns its sampled values."""
        if isinstance(index, slice):
            return self.values[index]
        # Lazy readers may reuse their scratch storage on the next access.
        # A sampled observation must remain stable across independent streams
        # and the worker-to-GUI handoff without materializing the whole source.
        row = np.array(self.values[index], dtype=float, copy=True)
        if row.shape != (self.n_bins,):
            msg = f"Field row {index} has shape {row.shape}; expected ({self.n_bins},)."
            raise ValueError(msg)
        return row

    def sample(self, time: float) -> np.ndarray:
        """Return the row shown at ``time``, or an all-NaN row for none."""
        time = float(time)
        if not np.isfinite(time):
            msg = "time must be finite seconds."
            raise ValueError(msg)
        index = self._sample_index(time)
        if index is not None:
            return cast("np.ndarray", self[index])
        return np.full(self.n_bins, np.nan)

    def _sample_index(self, time: float) -> int | None:
        """The source row shown at ``time``, or None where none is."""
        at = int(np.searchsorted(self._starts, time, side="right")) - 1
        if at >= 0 and (time < self._stops[at] or time == self._starts[at]):
            return int(self._shown_rows[at])
        return None

    def _rows_shown(self, times: np.ndarray) -> np.ndarray:
        """The distinct source rows shown at any of ``times``."""
        at = np.searchsorted(self._starts, times, side="right") - 1
        times, at = times[at >= 0], at[at >= 0]
        shown = (times < self._stops[at]) | (times == self._starts[at])
        return np.unique(self._shown_rows[at[shown]])

    def color_limits(self) -> tuple[float, float]:
        """Return stable display limits, reading at most 100 source rows."""
        if self.vmin is not None and self.vmax is not None:
            return self.vmin, self.vmax
        from neurospatial.animation._field_stats import robust_limits

        low, high = robust_limits(*self._scale_extremes())
        return (
            low if self.vmin is None else self.vmin,
            high if self.vmax is None else self.vmax,
        )

    def _scale_rows(self) -> list[np.ndarray]:
        indices = np.flatnonzero(self.sample_valid)
        if len(indices) > 100:
            indices = indices[np.linspace(0, len(indices) - 1, 100, dtype=int)]
        return [self[int(index)] for index in indices]

    def _scale_extremes(self, projection: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Each sampled row's smallest and largest finite value, read once.

        With ``projection`` (``_tracks._projection``), the values of each row
        summed into track bins. Copies of a field share these statistics.
        """
        from neurospatial.animation._tracks import projection_key

        key = None if projection is None else projection_key(projection)
        if key not in self._extremes:
            from neurospatial.animation._field_stats import frame_extremes
            from neurospatial.animation._tracks import _project

            # One read of the rows serves the native and projected values.
            rows = np.asarray(self._scale_rows(), float).reshape(-1, self.n_bins)
            self._extremes.setdefault(None, frame_extremes(rows))
            if projection is not None:
                self._extremes[key] = frame_extremes(_project(rows, projection))
        return self._extremes[key]


def _spacing(given: Any, values: np.ndarray) -> np.ndarray:
    """The step between numbers at ``values`` in the float type ``given`` has."""
    dtype = getattr(given, "dtype", None)
    if dtype is None or not np.issubdtype(dtype, np.floating):
        dtype = np.dtype(np.float64)
    return np.asarray(np.spacing(np.abs(values).astype(dtype)), dtype=np.float64)


def _checked_time_bins(
    time_bins: Any, times: np.ndarray, times_roundoff: np.ndarray
) -> np.ndarray:
    """``time_bins`` as ``(n_samples, 2)`` rows in order, each holding its time.

    Neighbors computed as center ± width / 2 miss each other by roundoff, so
    edges within four float steps of the type they or ``times`` were given in,
    and within half a bin, are made to meet.
    """
    bins = np.array(time_bins, dtype=np.float64)
    problems = []
    if bins.shape != (len(times), 2):
        problems.append(f"shape {bins.shape}, expected ({len(times)}, 2)")
    elif not np.isfinite(bins).all():
        problems.append("a start or stop is not finite")
    else:
        steps = np.maximum(_spacing(time_bins, bins[:, 0]), times_roundoff)[1:]
        roundoff = np.minimum(4 * steps, np.diff(bins[1:], axis=1)[:, 0] / 2)
        meet = np.abs(bins[1:, 0] - bins[:-1, 1]) <= roundoff
        bins[1:, 0] = np.where(meet, bins[:-1, 1], bins[1:, 0])
        overlap = np.r_[0.0, bins[:-1, 1] - bins[1:, 0]]
        outside = np.maximum(bins[:, 0] - times, times - bins[:, 1])
        for by, what in (
            (bins[:, 0] - bins[:, 1], "stops {} s before it starts"),
            (overlap, "starts {} s before the bin before it stops"),
            (outside, "misses its own time by {} s"),
        ):
            bad = by > 0
            if bad.any():
                row = int(np.flatnonzero(bad)[0])
                problems.append(
                    f"{int(bad.sum())} bin(s) with a start or stop out of place; "
                    f"bin {row}, [{bins[row, 0]:.10g}, {bins[row, 1]:.10g}) at time "
                    f"{times[row]:.10g}, {what.format(f'{by[row]:.3g}')}"
                )
    if problems:
        msg = _format_error(
            "AnimationField time_bins must give each row its time bin:\n- "
            + "\n- ".join(problems),
            why="each row is shown over its own bin, and one time shows one row.",
            fix="pass one half-open [start, stop) row per sample, in seconds and "
            "in order. For overlapping bins, such as decoding bins with a step "
            "shorter than dt, let neighbors meet halfway between their times, as "
            "Animation.from_decoding(result) does.",
        )
        raise ValueError(msg)
    return bins


def _decoded_time_bins(
    result: DecodingResult,
    *,
    max_gap: float | None,
    break_before: np.ndarray | None,
) -> np.ndarray:
    """The ``[start, stop)`` time each row of a decoding result covers.

    A row's time is its bin's center, so bins that follow on meet halfway
    between their centers, whether they tile the time or overlap. With a known
    bin width, ``result.dt``, a bin that starts or ends a run reaches half a
    width from its center.

    Without one, rows of a decoded window (``result.time_support``, or else a
    spike window) follow on unless a gap longer than ``max_gap`` or a break
    lies between them. A row that starts or ends a run reaches as far out as
    it does inward. A row alone in a ``time_support`` window no longer than
    ``max_gap`` fills it; any other row alone is known at its own time only.
    No bin leaves its window.

    Returns
    -------
    ndarray of float64, shape (n_time_bins, 2)
    """
    times, support, dt = result.times, result.time_support, result.dt
    assert times is not None
    steps = np.diff(times)
    if support is not None:
        window = np.searchsorted(support[:, 0], times, side="right") - 1
        linked = window[1:] == window[:-1]
        first, last = support[window].T
    else:
        linked = np.ones(len(steps), dtype=bool)
        first, last = np.full((2, len(times)), [[-np.inf], [np.inf]])
    if dt is not None:
        # As the decoders do, count bins up to half a width apart as touching.
        linked &= steps <= 1.5 * dt * (1 + 1e-9)
        before = after = np.full(len(times), dt / 2)
    else:
        spikes = result.spike_window if support is None else None
        linked &= interval_valid_mask(
            times,
            max_gap=max_gap,
            epochs=recorded_windows(spikes, name="spike_window"),
            break_before=break_before,
        )
        inward = np.where(linked, steps / 2, 0.0)
        before, after = np.r_[inward, 0.0], np.r_[0.0, inward]
        if support is not None:
            alone = np.bincount(window, minlength=len(support))[window] == 1
            if max_gap is not None:
                alone &= last - first <= max_gap
            before[alone] = after[alone] = np.inf
    middles = times[:-1] + steps / 2
    starts, stops = np.maximum(first, times - before), np.minimum(last, times + after)
    starts[1:] = np.where(linked, middles, np.maximum(starts[1:], middles))
    stops[:-1] = np.where(linked, middles, np.minimum(stops[:-1], middles))
    return np.column_stack([starts, stops])


class Animation:
    """Named spatial fields and overlays synchronized in physical time.

    Plain arrays require ``frame_times``. A mapping may contain
    :class:`AnimationField` streams with independent clocks. When no output
    clock is supplied, their sorted union becomes ``frame_times``. Metadata
    is copied; large spatial sources stay lazy and caller-owned.
    """

    def __init__(
        self,
        env: Any,
        fields: Any,
        *,
        frame_times: Any = None,
        overlays: Any = None,
        title: str | None = None,
        window_seconds: float = 2.0,
        show_regions: bool | list[str] = False,
        region_alpha: float = 0.3,
        scale_bar: Any = None,
        track: Any = None,
    ) -> None:
        self._closed = False
        self._closing = False
        self._view_lock = RLock()
        # Native viewers prepare frames on workers. All views and exports of
        # this scene share readers, which need not support concurrent seeks.
        self._source_lock = RLock()
        self._views: set[AnimationView] = set()
        if track is not None:
            from neurospatial.animation._tracks import (
                _checked_track,
            )

            track = _checked_track(env, track)
        if env.n_dims not in (1, 2, 3):
            msg = "Animation supports one-, two- or three-dimensional environments."
            raise ValueError(msg)
        from neurospatial.animation._region_names import shown_region_names

        # The shown regions, resolved once: an unknown name raises here.
        region_names = tuple(shown_region_names(env, show_regions))
        if env.n_dims == 1 and region_names:
            msg = (
                "Animation cannot draw regions in a 1D environment. "
                "Use a 2D environment for region display, or omit show_regions."
            )
            raise ValueError(msg)
        if not np.isfinite(window_seconds) or window_seconds <= 0:
            msg = "window_seconds must be positive finite seconds."
            raise ValueError(msg)
        if not np.isfinite(region_alpha) or not 0 <= region_alpha <= 1:
            msg = "region_alpha must be between zero and one."
            raise ValueError(msg)
        clock = (
            None
            if frame_times is None
            else read_only_copy(_validated_signal_times(frame_times, call="Animation"))
        )
        streams = dict(fields) if isinstance(fields, Mapping) else {"field": fields}
        if not streams or any(
            not isinstance(name, str) or not name for name in streams
        ):
            msg = "fields must contain at least one stream with a nonempty string name."
            raise ValueError(msg)
        for name, field in streams.items():
            if not isinstance(field, AnimationField):
                if clock is None:
                    msg = "Plain field arrays require frame_times in seconds; use AnimationField for independent clocks."
                    raise ValueError(msg)
                field = AnimationField(field, clock)
                streams[name] = field
            streams[name] = copy.copy(field)
            if field.n_bins != env.n_bins:
                msg = f"Field {name!r} has {field.n_bins} bins; the environment has {env.n_bins}."
                raise ValueError(msg)
        self.env = env
        self.fields = MappingProxyType(streams)
        self.frame_times = (
            clock
            if clock is not None
            else read_only_copy(
                np.unique(np.concatenate([field.times for field in streams.values()]))
            )
        )
        self.title, self.window_seconds = title, float(window_seconds)
        self.show_regions = copy.deepcopy(show_regions)
        self.region_alpha, self.scale_bar, self.track = (
            region_alpha,
            copy.deepcopy(scale_bar),
            track,
        )
        self._region_names = region_names
        if env.n_dims == 3:
            planar_regions = any(
                env.regions[name].kind != "point"
                or np.asarray(env.regions[name].data).shape != (3,)
                for name in region_names
            )
            if planar_regions or scale_bar:
                msg = (
                    "3D Animation cannot place planar regions or a 2D scale bar "
                    "unambiguously. Use 3D point regions and omit scale_bar; the 3D axes "
                    "show physical coordinates and units."
                )
                raise ValueError(msg)
        from neurospatial.animation.overlays import (
            _convert_overlays_to_data,
            _freeze_overlay_arrays,
            _Overlay,
        )

        # Built-in overlays are snapshotted. An adapter may be frozen, expose
        # read-only properties, or own native resources that cannot be
        # copied; only its converted data is owned, and renderers never
        # consult the adapter afterward.
        self.overlays: tuple[Any, ...] = tuple(
            overlay._snapshot() if isinstance(overlay, _Overlay) else overlay
            for overlay in (() if overlays is None else overlays)
        )
        self._renderer: Any = None
        # Validate overlays once on the scene clock. Keep converted video readers
        # for repeated frame inspection rather than reopening the source.
        self._overlay_data, self._owned_readers = _convert_overlays_to_data(
            list(self.overlays), self.frame_times, len(self.frame_times), self.env
        )
        _freeze_overlay_arrays(self._overlay_data)

    @reads_pynapple_samples
    def overlay_data(self, frame_times: Any = None) -> Any:
        """The overlays sampled on a physical clock, by default the scene's.

        Sampled overlays (positions, pose, headings, object vectors and
        video) get one row per requested time, with ``times`` set to it and
        the support each overlay was prepared with. Arrays shared with the
        scene are read-only; copy one to modify it.
        """
        from neurospatial.animation.overlays import _realign_prepared_overlays

        self._ensure_open()
        clock = (
            self.frame_times
            if frame_times is None
            else read_only_copy(
                _validated_signal_times(frame_times, call="Animation.overlay_data")
            )
        )
        if clock[0] < self.frame_times[0] or clock[-1] > self.frame_times[-1]:
            msg = (
                "overlay_data frame_times must stay within the scene recording "
                f"[{self.frame_times[0]:g}, {self.frame_times[-1]:g}] seconds. "
                "Create a scene with a wider frame_times range to include those times."
            )
            raise ValueError(msg)
        return _realign_prepared_overlays(self._overlay_data, clock)

    @classmethod
    def from_decoding(cls, result: DecodingResult, **kwargs: Any) -> Animation:
        """Build a probability animation on its decoding clock and decoded time.

        ``result.times`` are the centers of the time bins, and each row is
        shown over its whole bin: at any time the posterior on screen was
        decoded from the spikes around that time. Overlapping bins, from a
        ``step`` shorter than ``dt``, change halfway between their centers.

        The decoded time is ``result.time_support``, the windows the decode's
        time bins cover; for a result built without it, the spike-recording
        windows ``result.spike_window`` bound it instead. It always
        intersects ``epochs`` supplied here, so neither wider epochs nor
        ``max_gap=None`` can fill time that was not decoded. ``max_gap`` and
        ``break_before`` matter only for a result without ``dt``, whose bins
        are inferred from the spacing of its times: a bin with no neighbor
        within ``max_gap`` is then shown at its center only, unless it alone
        fills a decoded window.
        """
        if result.times is None:
            msg = "Decoding result has no times. Decode with times to preserve its physical clock."
            raise ValueError(msg)
        field_options = {
            name: kwargs.pop(name)
            for name in (
                "cmap",
                "vmin",
                "vmax",
                "label",
                "max_gap",
                "break_before",
                "epochs",
            )
            if name in kwargs
        }
        name = "time_support" if result.time_support is not None else "spike_window"
        known = recorded_windows(getattr(result, name), name=name)
        selected = as_intervals(field_options.get("epochs"), name="epochs")
        if known is not None:
            selected = (
                known if selected is None else intersect_intervals(known, selected)
            )
            if not len(selected):
                msg = (
                    "epochs does not overlap the decoding result's known decoded "
                    f"time ({name}). Select epochs inside that support."
                )
                raise ValueError(msg)
        field_options["epochs"] = selected
        field_options.setdefault("label", "Probability")
        bins = _decoded_time_bins(
            result,
            max_gap=validate_max_gap(field_options.get("max_gap", DEFAULT_MAX_GAP)),
            break_before=validate_break_before(
                field_options.get("break_before"),
                len(result.times),
                call="Animation.from_decoding",
            ),
        )
        if (bins[:, 0] == bins[:, 1]).all():
            warnings.warn(
                "The decoding result has no dt and no two of its times follow on "
                "within max_gap, so the width of its time bins is unknown and the "
                "animation shows exact samples only. Decode with decode_session, "
                "or pass dt= to the DecodingResult.",
                UserWarning,
                stacklevel=_external_stacklevel(),
            )
        field = AnimationField(
            result.posterior, result.times, time_bins=bins, **field_options
        )
        return cls(result.env, {"posterior": field}, **kwargs)

    def sample_fields(self, time: float) -> dict[str, np.ndarray]:
        """Sample every named stream at the same physical time."""
        with self._source_lock:
            self._ensure_open()
            return {name: field.sample(time) for name, field in self.fields.items()}

    def render_frame(
        self, time: float, *, dpi: int = 100, figsize: tuple[float, float] | None = None
    ) -> np.ndarray:
        """Render a complete scene as an RGB array, without a display."""
        return self._render(time, dpi=dpi, figsize=figsize)

    def _render(
        self,
        time: float,
        event_window: tuple[float, float] | None = None,
        *,
        dpi: int,
        figsize: tuple[float, float] | None,
    ) -> np.ndarray:
        """Render one frame, alone or as a step of a sequence (``event_window``)."""
        from neurospatial.animation._scene_rendering import SceneRenderer

        with self._source_lock:
            self._ensure_open()
            settings = (dpi, figsize)
            if self._renderer is None or self._renderer.settings != settings:
                if self._renderer is not None:
                    self._renderer.close()
                self._renderer = SceneRenderer(self, dpi=dpi, figsize=figsize)
            return cast("np.ndarray", self._renderer.render(float(time), event_window))

    def export(
        self,
        path: str | Path,
        *,
        time_range: Any = None,
        fps: float = 30,
        speed: float = 1,
        overwrite: bool = False,
        dpi: int = 100,
        figsize: tuple[float, float] | None = None,
        codec: str | None = None,
        crf: int | None = None,
        preset: str | None = None,
        bitrate: float | None = None,
        n_workers: int | None = 1,
        image_format: str = "png",
        max_html_frames: int = 500,
        embed: bool = True,
        frames_dir: str | Path | None = None,
    ) -> Path:
        """Write a video, GIF or HTML player at uniform physical-clock intervals.

        Adjacent output frames advance by ``speed / fps`` seconds. A frame may
        be up to a quarter of that later, to show a row of ``frame_times`` that
        would otherwise fall between two frames, and a whole recording ends
        with a frame at its last time. A selected half-open range
        ``[start, stop)`` changes only the output clock; scales and overlay
        clocks remain those of the complete scene. The file appears only when
        complete, and an existing file is replaced only with
        ``overwrite=True``. Options that do not apply to the container raise
        ``TypeError``.

        Parameters
        ----------
        path : str or Path
            Destination. The extension selects the container: ``.mp4``,
            ``.webm``, ``.mov``, ``.avi``, ``.gif`` or ``.html``.
        time_range : (float, float), optional
            Half-open ``[start, stop)`` recording interval in seconds. By
            default the whole scene, through its last time. An end up to one
            frame interval outside the scene's clock is clipped to it, so the
            range a scene was built for is accepted; a stop clipped to the
            clock's last time includes it.
        fps : float, default=30
            Output frames per second. GIF stores frame delays in hundredths of
            a second: a GIF keeps this rate on average, and warns above 50.
        speed : float, default=1
            Recording seconds per playback second.
        overwrite : bool, default=False
            Replace an existing file, and the frames in a nonempty
            ``frames_dir``.
        dpi : int, default=100
            Resolution of the rendered frames.
        figsize : (float, float), optional
            Figure size in inches; sized to the panels by default.
        codec : str, optional
            Video encoder: ``"h264"``, ``"h265"``, ``"vp9"``, ``"mpeg4"`` or
            another ffmpeg encoder name. Defaults to H.264, or VP9 for
            ``.webm``. Video containers only.
        crf : int, optional
            Constant quality from 0 (best) to 51 (63 for VP9); lower values
            give larger files. H.264, H.265 and VP9 use 18, visually
            lossless, unless ``bitrate`` is given. Video containers only.
        preset : str, optional
            H.264/H.265 encoding speed, ``"ultrafast"`` to ``"veryslow"``;
            slower presets compress better. Defaults to ``"medium"``.
        bitrate : float, optional
            Constant bitrate in kilobits per second; overrides ``crf``.
            Video containers only.
        n_workers : int or None, default=1
            Processes that render frames; None uses every CPU. Workers rebuild
            this scene from its environment, fields and prepared overlay
            observations, so those must be picklable; the overlay objects are
            not sent. Memory-mapped fields are reopened from their files
            rather than copied. Frames are identical to ``n_workers=1``.
            Scripts that use workers need an ``if __name__ == "__main__":``
            guard on macOS and Windows.
        image_format : {"png", "jpeg"}, default="png"
            HTML frame encoding. PNG is lossless; JPEG is smaller. ``.html``
            only.
        max_html_frames : int, default=500
            Most frames embedded in one page, which a browser holds in
            memory. ``.html`` with ``embed=True`` only.
        embed : bool, default=True
            Embed frames in one self-contained page. False writes image files
            to ``frames_dir``, loaded by relative URL. ``.html`` only.
        frames_dir : str or Path, optional
            Directory for ``embed=False`` frames. Defaults to a directory
            beside the page named after it (``player.html`` -> ``player/``).

        Returns
        -------
        Path
            The destination path.
        """
        from neurospatial.animation._scene_rendering import export_scene

        # Views' workers share these sources, and close() waits for a running
        # export to finish before releasing readers.
        with self._source_lock:
            self._ensure_open()
            return export_scene(
                self,
                Path(path),
                dpi=dpi,
                figsize=figsize,
                time_range=time_range,
                fps=fps,
                speed=speed,
                overwrite=overwrite,
                codec=codec,
                crf=crf,
                preset=preset,
                bitrate=bitrate,
                n_workers=n_workers,
                image_format=image_format,
                max_html_frames=max_html_frames,
                embed=embed,
                frames_dir=frames_dir,
            )

    def _construction_arguments(self) -> dict[str, Any]:
        """Arguments of :meth:`_from_prepared` that rebuild this scene elsewhere.

        Overlays travel as the data this scene prepared from them, so a rebuilt
        scene renders the same observations even if the caller's arrays or an
        adapter's source changed since.
        """
        return {
            "env": self.env,
            "fields": dict(self.fields),
            "frame_times": self.frame_times,
            "overlay_data": self._overlay_data,
            "title": self.title,
            "window_seconds": self.window_seconds,
            "show_regions": self.show_regions,
            "region_alpha": self.region_alpha,
            "scale_bar": self.scale_bar,
            "track": self.track,
        }

    @classmethod
    def _from_prepared(cls, *, overlay_data: Any, **arguments: Any) -> Animation:
        """A scene around overlay data another scene prepared, as in an export worker.

        The data was validated when it was prepared; readers in it are this
        scene's to close.
        """
        from neurospatial.animation._resources import _OwnedReaders
        from neurospatial.animation.overlays import _freeze_overlay_arrays

        scene = cls(**arguments)
        _freeze_overlay_arrays(overlay_data)
        scene._overlay_data = overlay_data
        scene._owned_readers = _OwnedReaders(
            video.reader for video in overlay_data.videos
        )
        return scene

    def show(self, *, backend: str = "widget", **kwargs: Any) -> AnimationView:
        """Open an interactive view of this scene."""
        from neurospatial.animation._view import show_animation

        self._ensure_view_allowed()
        return show_animation(self, backend=backend, **kwargs)

    def inspect_events(self, events: Any, **kwargs: Any) -> Any:
        """Inspect event-centered windows on this scene's physical clock."""
        from neurospatial.animation.events import EventInspector

        self._ensure_open()
        return EventInspector(self, events, **kwargs)

    def _register_view(self, view: AnimationView) -> None:
        with self._view_lock:
            self._ensure_view_allowed()
            self._views.add(view)

    def _unregister_view(self, view: AnimationView) -> None:
        with self._view_lock:
            self._views.discard(view)

    def _ensure_view_allowed(self) -> None:
        with self._view_lock:
            self._ensure_open()
            if self._closing:
                msg = "Animation is closing. Create a new scene to open a view."
                raise RuntimeError(msg)

    def close(self) -> None:
        """Stop and drain all views, then release owned figures and readers."""
        with self._view_lock:
            if self._closed or self._closing:
                return
            self._closing = True
            views = tuple(self._views)
        from neurospatial.animation._resources import _run_all

        try:
            _run_all(self._release(views), "Animation cleanup failed.")
        finally:
            with self._view_lock:
                self._closed = True
                self._closing = False

    def _release(
        self, views: tuple[AnimationView, ...]
    ) -> Iterator[Callable[[], None]]:
        """Close actions in order: the views, then the renderer and readers.

        The renderer and readers close while this generator holds the source
        lock, so no public read or export runs against a closing source.
        """
        # Keep sources open while native controls stop and pending reads drain.
        for view in views:
            yield view.close
        with self._view_lock:
            self._views.clear()
        # Native workers have drained. Also let any already-running public
        # read/export finish before closing shared sources, and publish the
        # closed state before a waiting reader can acquire this lock.
        with self._source_lock:
            try:
                renderer, self._renderer = self._renderer, None
                if renderer is not None:
                    yield renderer.close
                yield self._owned_readers.close
            finally:
                self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            msg = "Animation is closed. Create a new scene to inspect or export it."
            raise RuntimeError(msg)

    def __enter__(self) -> Animation:
        self._ensure_open()
        return self

    def __exit__(self, kind: Any, error: BaseException | None, traceback: Any) -> None:
        from neurospatial.animation._resources import _close_keeping_error

        _close_keeping_error(self.close, error, what="Animation")
