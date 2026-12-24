"""Published replay detection methods as explicit, comparable recipes.

Each :class:`ReplayMethod` records one paper's replay test: the score, the
shuffles and significance level, how time bins without spikes are handled,
how the event is cut into trajectory segments (:class:`ReplaySegmentation`),
and the thresholds an event must meet. :func:`detect_replay` applies a method
to one decoded event and :func:`compare_replay_methods` applies several
methods to several events, so the same data can be scored the way each lab
scored it. :class:`RankOrderMethod` records a rank-order test, which scores
the event's spikes rather than a decoded posterior
(:func:`detect_rank_order_replay`),
:class:`~neurospatial.replay.PairwiseOrderMethod` the pairwise firing-order
test of Gupta et al. (2010) on the event's spikes
(:func:`~neurospatial.replay.detect_pairwise_order_replay`),
:class:`~neurospatial.replay.BiasSequenceMethod` the pairwise-bias sequence
test of Liu et al. (2023)
(:func:`~neurospatial.replay.detect_bias_sequence_replay`), and
:class:`~neurospatial.replay.ArmReplayMethod` a test for replay of single
arms and pairs of arms on a maze.

A recipe records the paper's decoding settings (time-bin and position-bin
sizes) for reference but does not decode: methods are compared on the same
decoded posterior, so differences come from the replay test alone. Choices a
paper does not specify, and bugs in the authors' code that are not
reproduced, are listed in each recipe's ``notes``.

This module is public for the recipe constants (``DAVIDSON_2009``,
``PUBLISHED_METHODS`` and the rest). The classes and functions defined here
are public at ``neurospatial.replay``.
"""

from __future__ import annotations

import dataclasses
import inspect
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from neurospatial._exceptions import _format_error
from neurospatial._keyword_hint import keyword_hint
from neurospatial._pynapple import reads_pynapple_samples
from neurospatial._random import (
    _concrete_seed,
    _name_key,
    _recorded_seed,
    _rng_seed,
    _root,
    _stream,
)
from neurospatial._results import ResultMixin, reduce_through_constructor
from neurospatial._stacklevel import _warnings_with_context
from neurospatial._validation import (
    is_integer_at_least,
    is_real_number,
    validate_alpha,
    validate_callable,
    validate_choice,
    validate_finite_scalar,
    validate_integer_at_least,
)
from neurospatial.replay._compare import (
    _check_criterion_settings,
    _compare,
    _criterion_label,
)
from neurospatial.replay._inputs import (
    _event_identity,
    _event_probability_rows,
    _posterior_rows,
    _Share,
    _window_width,
)
from neurospatial.replay.arms import ArmReplayMethod
from neurospatial.replay.circular import fit_circular_sequence
from neurospatial.replay.correlation import weighted_correlation
from neurospatial.replay.criteria import _TRAJECTORY_SCALARS
from neurospatial.replay.pairwise_order import (
    PairwiseOrderMethod,
)
from neurospatial.replay.recurring_sequences import NADASDY_1999
from neurospatial.replay.sequence_bias import (
    BiasSequenceMethod,
)
from neurospatial.replay.significance import (
    _COUNT_CHANGING_NULLS,
    _DECODING_NULLS,
    _NULLS,
    _POOL_NULLS,
    _ROW_MOVING_NULLS,
    _checked_null_options,
    _refuse_shuffling_overlapping_windows,
)
from neurospatial.replay.template_match import (
    JI_WILSON_2007,
    LEE_WILSON_2002,
    TemplateMatchMethod,
)
from neurospatial.replay.trajectory import (
    detect_trajectory_radon,
    fit_isotonic_trajectory,
    fit_linear_trajectory,
    regression_line_score,
)
from neurospatial.stats import _ALTERNATIVES
from neurospatial.stats.shuffle import _shuffle_p_values, _tail_p_values

if TYPE_CHECKING:
    import pandas as pd

    from neurospatial.decoding import DecodingResult, JointDecodingResult
    from neurospatial.environment import Environment
    from neurospatial.replay.segments import ReplaySegmentsResult
    from neurospatial.replay.significance import ReplaySignificanceResult
    from neurospatial.stats.shuffle import ShuffleTestResult

__all__ = [
    "AMBROSE_2016",
    "BERNERS_LEE_2021",
    "BERNERS_LEE_2022",
    "BHATTARAI_2020",
    "BUSH_2022",
    "CAREY_2019",
    "CHANG_2025",
    "CHENANI_2019",
    "DAVIDSON_2009",
    "DIBA_BUZSAKI_2007",
    "FAROOQ_2019",
    "FOSTER_WILSON_2006",
    "GROSMARK_2016",
    "GUPTA_2010",
    "HARVEY_2023",
    "HARVEY_2023_LINE",
    "IGATA_2021",
    "JADHAV_2016",
    "JI_WILSON_2007",
    "KARLSSON_FRANK_2009",
    "LEE_WILSON_2002",
    "LIU_2023",
    "LIU_2023_BIAS",
    "MABOUDI_2018",
    "MALLORY_2025",
    "MICHON_2019",
    "MUESSIG_2019",
    "NADASDY_1999",
    "OLAFSDOTTIR_2015",
    "OLAFSDOTTIR_2016",
    "OLAFSDOTTIR_2017",
    "PFEIFFER_FOSTER_2013",
    "PFEIFFER_FOSTER_2015",
    "PUBLISHED_METHODS",
    "SHIN_2019",
    "SILVA_2015",
    "SOULA_2023",
    "TANG_2017",
    "TIROLE_2022",
    "WIDLOSKI_FOSTER_2022",
    "WIDLOSKI_FOSTER_2025",
    "WIKENHEISER_REDISH_2013",
    "WU_2017",
    "WU_FOSTER_2014",
    "YAMAMOTO_TONEGAWA_2017",
]

_OPERATION = "detect_replay()"
# Criterion quantities read from the event's spike counts.
_SPIKE_QUANTITIES = ("n_active_cells", "active_fraction", "n_spikes")
# Criterion quantities read from the tested segment of ReplaySegmentsResult.
_SEGMENT_QUANTITIES = {
    "segment_duration": "durations",
    "segment_time_bin_count": "time_bin_counts",
    "segment_dispersion": "dispersions",
    "segment_start_to_end_distance": "start_to_end_distances",
    "segment_path_length": "path_lengths",
}
# The scale each ReplaySegmentation option may be given relative to.
_SEGMENT_OPTION_SCALES = {
    "max_jump": "track_length",
    "max_spread": "track_length",
    "merge_max_distance": "track_length",
    "min_dispersion": "track_length",
    "min_peak_probability": "chance",
}
# Criterion quantities that compare the templates of a joint decode.
_TEMPLATE_QUANTITIES = ("template_fraction", "segment_template_fraction")
_TEMPLATE_CHOICES = (None, "most_posterior", "sum", "smallest_p", "max_score")
# Every quantity a criterion of a ReplayMethod can test.
_CRITERION_QUANTITIES = (
    "score",
    *_SPIKE_QUANTITIES,
    *_SEGMENT_QUANTITIES,
    *_TEMPLATE_QUANTITIES,
    *_TRAJECTORY_SCALARS,
)
# TrajectoryMetrics scalars a shuffle does not change, or that need spike
# counts; tested_quantities can test the others.
_UNTESTED_QUANTITIES = ("n_time_bins", "duration", "track_length", "empty_fraction")
_TESTABLE_QUANTITIES = tuple(
    name for name in _TRAJECTORY_SCALARS if name not in _UNTESTED_QUANTITIES
)


@dataclass(frozen=True)
class ReplayCriterion:
    """One threshold an event must meet to count as replay.

    Attributes
    ----------
    quantity : str
        ``"score"`` (the method's score), ``"n_active_cells"`` (cells with a
        spike anywhere in the event, also for a method with a
        segmentation), ``"active_fraction"`` (``n_active_cells`` over the
        columns of ``spike_counts``), ``"n_spikes"`` (the spikes of all
        cells in the event, before any time bins are dropped; Wikenheiser &
        Redish 2013 required at least 5), a scalar attribute (not a method)
        of :class:`~neurospatial.replay.TrajectoryMetrics`, such as
        ``"max_map_jump"``, or, for a method with a
        :class:`ReplaySegmentation`, a value of the tested segment:
        ``"segment_duration"``, ``"segment_time_bin_count"``,
        ``"segment_dispersion"``, ``"segment_start_to_end_distance"`` or
        ``"segment_path_length"`` (see
        :class:`~neurospatial.replay.ReplaySegmentsResult`). For an event
        given as a joint decode, ``"template_fraction"`` is the tested
        template's share of the event's posterior, leaving out the method's
        ``exclude_end_distance`` at each track end (see
        :func:`~neurospatial.replay.template_fractions`), and
        ``"segment_template_fraction"`` its share over the tested segment's
        trajectory time bins, with no ends left out.
    comparison : {"<", "<=", ">", ">="}
        How the value is compared with the threshold, as the paper states it.
    threshold : float
        The threshold, in environment units for distances unless
        ``relative_to`` is set.
    relative_to : {"track_length"} or None
        Scale the threshold by the event's track length, for thresholds the
        paper gives as a fraction of the track.
    absolute : bool
        Compare the absolute value, for signed quantities such as the
        weighted correlation.
    """

    quantity: str
    comparison: Literal["<", "<=", ">", ">="]
    threshold: float
    relative_to: Literal["track_length"] | None = None
    absolute: bool = False

    def __post_init__(self) -> None:
        """Refuse unknown comparisons and scales, and non-numeric thresholds."""
        threshold = self.threshold
        if not is_real_number(threshold) or not np.isfinite(threshold):
            raise ValueError(
                _format_error(
                    f"ReplayCriterion {self.quantity!r}: threshold must be a "
                    f"finite number, got {threshold!r}.",
                    why="an event is compared with the threshold, and a NaN "
                    "threshold fails every event",
                    fix="give the paper's threshold as a number, such as 0.5",
                )
            )
        _check_criterion_settings(
            f"ReplayCriterion {self.quantity!r}",
            self.comparison,
            self.relative_to,
            self.absolute,
        )

    @property
    def label(self) -> str:
        """A readable form, such as ``"|score| > 0.6"``."""
        return _criterion_label(
            self.quantity,
            self.comparison,
            absolute=self.absolute,
            relative_to=self.relative_to,
            threshold=self.threshold,
        )

    def evaluate(self, value: float, track_length: float) -> bool:
        """Whether ``value`` meets this criterion; False when either is NaN.

        A value within :math:`10^{-9}` (absolute plus relative) of the
        threshold counts as equal to it, as in
        :func:`~neurospatial.replay.replay_segments`, so that rounding in
        times such as ``t0 + 0.005 * k`` does not flip a strict test.
        """
        return bool(self._passes(value, track_length))

    def _passes(self, values: Any, track_length: float) -> NDArray[np.bool_]:
        """:meth:`evaluate` elementwise over ``values``."""
        threshold = self.threshold * (track_length if self.relative_to else 1.0)
        return _compare(
            np.abs(values) if self.absolute else values, self.comparison, threshold
        )


def _shuffle_p_floor(
    n_shuffles: int, alternative: str, p_count: str = "(k+1)/(n+1)"
) -> float:
    """The smallest p-value ``n_shuffles`` shuffles can give.

    ``1 / (n + 1)`` for a one-sided test and twice that for a two-sided
    test, which doubles the smaller tail (``shuffle_pvalue``); 0 when the
    p-value is ``k / n``.
    """
    plus_one = p_count == "(k+1)/(n+1)"
    return float(_tail_p_values(0, 0, n_shuffles, alternative, plus_one=plus_one))


# A recipe note for p_ties="exclude".
_TIES_EXCLUDED_NOTE = (
    "With ties excluded, an event that every shuffle ties, one the shuffle "
    "cannot change, has k = 0 and is always called replay."
)

# How a method's p-value counts its shuffles, and compares with alpha.
_P_COUNTS = ("(k+1)/(n+1)", "k/n")
_P_TIES = ("count", "exclude")
_P_COMPARISONS = ("<", "<=")


def _check_p_rule(p_count: Any, p_ties: Any, p_comparison: Any, prefix: str) -> None:
    """Refuse an unknown ``p_count``, ``p_ties`` or ``p_comparison``."""
    validate_choice(p_count, _P_COUNTS, name="p_count", owner=prefix)
    validate_choice(p_ties, _P_TIES, name="p_ties", owner=prefix)
    validate_choice(p_comparison, _P_COMPARISONS, name="p_comparison", owner=prefix)


def _counted_p_value(test: ShuffleTestResult, p_count: str, p_ties: str) -> float:
    """One null's p-value with its shuffles counted as ``p_count`` and ``p_ties`` say.

    With the defaults it is the test's own p-value, ``(k + 1) / (n + 1)``
    with ``k`` the shuffles at least as extreme as the event. ``"k/n"`` is
    the share of the defined shuffles instead, and ``p_ties="exclude"``
    leaves shuffles that tie the event out of ``k``; both are in the test's
    direction (twice the smaller tail, capped at 1, for a two-sided test).
    """
    return float(
        _shuffle_p_values(
            test.observed_score,
            test.null_scores,
            test.alternative,
            plus_one=p_count == "(k+1)/(n+1)",
            count_ties=p_ties == "count",
        )
    )


def _method_p_value(method: ReplayMethod, result: ReplaySignificanceResult) -> float:
    """The largest p-value over ``result``'s nulls, counted as ``method`` counts."""
    return max(
        _counted_p_value(test, method.p_count, method.p_ties)
        for test in result.shuffles.values()
    )


def _active_cell_criteria(
    min_active_cells: int, min_active_fraction: float | None = None
) -> tuple[ReplayCriterion, ...]:
    """A spike-based method's active-cell thresholds, as criteria."""
    criteria = [ReplayCriterion("n_active_cells", ">=", min_active_cells)]
    if min_active_fraction is not None:
        criteria.append(ReplayCriterion("active_fraction", ">=", min_active_fraction))
    return tuple(criteria)


@dataclass(frozen=True)
class ReplaySegmentation:
    """How a method cuts an event into trajectory segments before testing it.

    Criteria-based methods keep only the part of a candidate event in which
    the decoded position moves in small steps. The segment a method tests
    is found with :func:`~neurospatial.replay.replay_segments`; its score,
    shuffles and criteria then apply to that segment's rows.

    Attributes
    ----------
    options : Mapping[str, Any]
        Keyword arguments of :func:`~neurospatial.replay.replay_segments`,
        such as ``{"max_jump": 20.0, "min_time_bins": 11}``. ``max_jump`` is
        required, and ``valid_time_bins`` is passed to
        :func:`detect_replay` instead. Distances are in the method's
        ``units``.
    relative_to : Mapping[str, {"track_length", "chance"}]
        Options given as a multiple of a property of the environment.
        ``"track_length"`` multiplies a distance option (``max_jump``,
        ``max_spread``, ``merge_max_distance``, ``min_dispersion``) by the
        track's length; ``"chance"`` multiplies ``min_peak_probability`` by
        ``1 / n``, the mass per bin of a uniform posterior on ``n`` equal
        bins decoded together (Igata et al. 2021: a MAP above 5 times
        chance). ``n`` is ``env.n_bins`` for a decode on one set of rate
        maps, and every template's bins together for one template's share
        of a joint decode.
    choose : {"longest", "any"}
        Which segment is tested. ``"longest"`` tests the longest segment,
        as papers that truncate the event to its longest sequence and then
        test it (Pfeiffer & Foster 2013, 2015; Igata et al. 2021).
        ``"any"`` tests the longest of the segments that meet the method's
        ``segment_*`` criteria, so the event is replay when any segment
        meets them (Carey et al. 2019; Widloski & Foster 2022). Without a
        segment that meets them, the longest is reported.
    min_active_cells_per_time_bin : int or None
        Time bins in which fewer cells spike cannot be on a trajectory
        (Carey et al. 2019: 4). They are passed to ``replay_segments`` as
        invalid time bins, so :func:`detect_replay` needs ``spike_counts``.
    rows : {"segment", "trajectory"}
        Rows of the tested segment that the score, shuffles and
        trajectory-metric criteria use. ``"segment"`` uses every row the
        segment spans, including rows skipped or merged across;
        ``"trajectory"`` uses only its trajectory time bins
        (``ReplaySegmentsResult.trajectory_time_bins``), as the Mallory et
        al. (2025) code does. Times keep their values either way.
    """

    options: Mapping[str, Any]
    relative_to: Mapping[str, Literal["track_length", "chance"]] = field(
        default_factory=dict
    )
    choose: Literal["longest", "any"] = "longest"
    min_active_cells_per_time_bin: int | None = None
    rows: Literal["segment", "trajectory"] = "segment"

    def __post_init__(self) -> None:
        """Freeze the mappings and refuse options replay_segments would refuse."""
        from neurospatial.replay.segments import (
            _checked_options,
            _threshold,
            replay_segments,
        )

        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))
        object.__setattr__(
            self, "relative_to", MappingProxyType(dict(self.relative_to))
        )
        parameters = inspect.signature(replay_segments).parameters
        accepted = [
            name
            for name, parameter in parameters.items()
            if parameter.kind is inspect.Parameter.KEYWORD_ONLY
            and name not in ("valid_time_bins", "template")
        ]
        unknown = sorted(set(self.options) - set(accepted))
        if unknown:
            msg = (
                f"ReplaySegmentation: options has {unknown}, which "
                f"replay_segments() does not take here; it takes {accepted}. "
                "Pass valid_time_bins and template to detect_replay()."
            )
            raise ValueError(msg)
        if "max_jump" not in self.options:
            msg = (
                "ReplaySegmentation: options needs max_jump, the largest step "
                "of a trajectory (replay_segments() has no default)."
            )
            raise ValueError(msg)
        unscaled = sorted(set(self.relative_to) - set(self.options))
        if unscaled:
            msg = (
                f"ReplaySegmentation: relative_to names {unscaled}, which are "
                "not in options; add their values to options or remove them "
                "from relative_to."
            )
            raise ValueError(msg)
        mismatched = {
            name: scale
            for name, scale in self.relative_to.items()
            if _SEGMENT_OPTION_SCALES.get(name) != scale
        }
        if mismatched:
            raise ValueError(
                _format_error(
                    f"ReplaySegmentation: relative_to={mismatched} scales "
                    "options by a property they are not measured in.",
                    why="'track_length' multiplies a distance (max_jump, "
                    "max_spread, merge_max_distance, min_dispersion) and "
                    "'chance' multiplies min_peak_probability, a posterior "
                    "mass; times and counts have no scale",
                    fix="pair each option with its scale, or give it in its own "
                    "units and leave it out of relative_to",
                )
            )
        # Check every option as replay_segments would; an option relative to
        # chance is checked against 1 only once n_bins is known.
        chance = [name for name, scale in self.relative_to.items() if scale == "chance"]
        defaults = {
            name: parameters[name].default
            for name in accepted
            if parameters[name].default is not inspect.Parameter.empty
        }
        given = {
            name: value for name, value in self.options.items() if name not in chance
        }
        _checked_options("ReplaySegmentation", **{**defaults, **given})
        for name in chance:
            _threshold(
                name, self.options[name], minimum="zero", operation="ReplaySegmentation"
            )
        validate_choice(
            self.choose, ("longest", "any"), name="choose", owner="ReplaySegmentation"
        )
        validate_choice(
            self.rows,
            ("segment", "trajectory"),
            name="rows",
            owner="ReplaySegmentation",
        )
        cells = self.min_active_cells_per_time_bin
        if cells is not None and not is_integer_at_least(cells, 1):
            msg = (
                "ReplaySegmentation: min_active_cells_per_time_bin must be a "
                f"positive integer or None, got {cells!r}."
            )
            raise ValueError(msg)

    def __hash__(self) -> int:
        """Hash by value; the read-only mappings are not hashable."""
        return hash(
            (
                tuple(sorted(self.options.items())),
                tuple(sorted(self.relative_to.items())),
                self.choose,
                self.min_active_cells_per_time_bin,
                self.rows,
            )
        )

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        """Rebuild through the constructor; the read-only mappings cannot pickle."""
        return reduce_through_constructor(self)

    def resolved_options(
        self, env: Environment, *, n_decoded_bins: int | None = None
    ) -> dict[str, Any]:
        """The options for ``replay_segments`` on ``env``, with scales applied.

        Parameters
        ----------
        env : Environment
            The environment the event was decoded on.
        n_decoded_bins : int or None, default=None
            Bins decoded together, for options relative to chance. For one
            template's share of a joint decode, the bins of every template
            (:func:`detect_replay` counts them); None uses ``env.n_bins``.

        Returns
        -------
        dict[str, Any]
            Keyword arguments for :func:`~neurospatial.replay.replay_segments`.

        Raises
        ------
        ValueError
            If an option is relative to the track length and ``env`` is not
            a track.
        """
        options = dict(self.options)
        for name, scale in self.relative_to.items():
            if scale == "chance":
                options[name] = options[name] / (
                    env.n_bins if n_decoded_bins is None else n_decoded_bins
                )
            else:
                options[name] = options[name] * _track_length(
                    env, f"ReplaySegmentation with {name} relative to track_length"
                )
        return options


@dataclass(frozen=True)
class ReplayMethod:
    """A published replay test: score, shuffles, and thresholds.

    Attributes
    ----------
    name : str
        Short name, for example ``"davidson_2009"``.
    reference : str
        The paper the method follows.
    score : callable or None
        The replay score, a function ``score(env, posterior, times,
        **score_options)`` returning a result with ``score``, such as
        :func:`~neurospatial.replay.weighted_correlation`. None for a method
        that uses criteria only. A method with a ``segmentation`` and no
        score may still have ``nulls``: the tested statistic is then whether
        the event has a segment that meets the ``segment_*`` criteria, so
        the p-value is the share of shuffles that also have one (Igata et
        al. 2021).
    score_options : Mapping[str, Any]
        Options for ``score``, checked against its signature when the
        method is made.
    nulls : tuple of str
        Shuffles the score is tested against (see
        :func:`~neurospatial.replay.replay_significance`), each named once;
        a single name is one null. Empty for a method without a per-event
        shuffle test. A method needs nulls, criteria or a segmentation:
        without any, it would call every event replay.
    null_options : Mapping[str, Mapping[str, Any]]
        Options of the method's nulls, by null name, passed to
        :func:`~neurospatial.replay.replay_significance`, such as
        ``{"column_cycle_weighted": {"edge_exclusion": 10.0}}`` (Farooq et
        al. 2019; a distance in the method's ``units``). Checked when the
        method is made: each name must be one of ``nulls`` and each option
        one the null takes.
    n_shuffles : int
        Shuffles per null.
    alpha : float
        Significance level: the event's p-value, the largest over its nulls,
        must be below it (or at most it, by ``p_comparison``).
    p_count : {"(k+1)/(n+1)", "k/n"}
        How each null's p-value counts its ``n`` shuffles, ``k`` of them at
        least as extreme as the event: ``(k + 1) / (n + 1)``, which counts
        the event as one draw from the null so the p-value is never 0, or
        ``k / n``, the share of shuffles, as many papers and their code
        computed it. Shuffles with an undefined score are left out of ``n``.
        A preset uses its paper's count where the paper or its code states
        it, and says in its notes; ``"(k+1)/(n+1)"`` otherwise. Unused
        without nulls.
    p_ties : {"count", "exclude"}
        Whether a shuffle that ties the event counts in ``k``: ``"count"``
        (``k`` is the shuffles at least as extreme, so a tie counts against
        the event) or ``"exclude"`` (only shuffles strictly more extreme, as
        papers that count the shuffles 'greater than' the event do; a
        score within round-off of the event's is a tie). ``n`` counts the
        ties either way. Ties happen when shuffles can repeat the event,
        such as a time-bin permutation of a short event scored by its most
        likely positions. With ``"exclude"``, an event that every shuffle
        ties, one the shuffle cannot change (a two-bin line under time-bin
        permutation, or a shuffle that leaves the posterior as it is), has
        ``k = 0`` and is always called replay, whatever it holds, as it is
        under those papers' rule. ``"exclude"`` is refused when the shuffles
        only test whether a segment is found (``segmentation`` without a
        ``score`` or ``tested_quantities``): such a shuffle can only tie the
        event. Unused without nulls.
    p_comparison : {"<", "<="}
        How the p-value is compared with ``alpha``: ``p < alpha``, or ``p <=
        alpha`` for a paper that keeps an event at the threshold. Equality
        is judged within round-off; a NaN p-value fails.
    alternative : {"greater", "less", "two-sided"}
        Tail of the shuffle test.
    use_absolute : bool or None
        Test the absolute score; None uses the default of
        :func:`~neurospatial.replay.replay_significance`.
    tested_quantities : Mapping[str, {"less", "greater", "two-sided"}]
        Scalar :class:`~neurospatial.replay.TrajectoryMetrics` of the tested
        rows, each tested against every null in the given tail, such as
        ``{"mean_spread": "less", "mean_mean_jump": "less"}`` (Widloski &
        Foster 2025: the event's posterior is sharper and steps less than
        its shuffles'). Each quantity's p-value counts the ``n`` shuffles of
        a null, ``k`` of them at least as extreme as the event, as
        ``p_count`` and ``p_ties`` say, and is the largest over the nulls;
        the event's ``p_value`` is the largest over the quantities and the score's
        test, so every test must reject. Every test draws the same shuffles
        from one seed. The quantities are computed on the rows the score
        would use: the tested segment's rows (``segmentation.rows``), less
        the time bins ``empty_time_bins="drop"`` drops. Shuffles are those
        rows shuffled or decoded again; the segmentation is not run on
        them. With a segmentation and no score, this test replaces the
        segment-detection test, and with ``choose="any"`` the segments that
        meet the ``segment_*`` criteria are tested from the longest down,
        and the first whose quantities are significant is reported (the
        longest when none is). Needs nulls. Quantities a shuffle does not
        change (``n_time_bins``, ``duration``, ``track_length``) and
        ``empty_fraction``, which needs the spike counts, cannot be tested;
        ``empty_time_bins="zero"`` (a zeroed time bin has no position),
        ``template_choice="max_score"`` and, with a score, a segmentation
        with ``choose="any"`` are refused. Empty for a method that tests
        no quantity.
    empty_time_bins : {"keep", "drop", "zero"}
        Time bins without spikes: keep them, drop them with their times
        (Karlsson & Frank 2009; Wu et al. 2017), or set their posterior to
        zero (the Bendor-lab code). With a ``segmentation``, "drop" and
        "zero" also make them invalid time bins, so no jump is measured
        across them, and "drop" removes them from the tested segment.
        "drop" cannot be used with the nulls that move spikes to other time
        bins (``"spike_train_circular"`` and ``"spike_time_uniform"``): they
        would spread the spikes over the kept time bins only, not over the
        event, and their shuffles would have time bins without spikes that
        cannot be dropped. Use "zero", which zeroes each shuffle's own
        empty time bins.
    criteria : tuple of ReplayCriterion
        Thresholds the event must meet as well.
    segmentation : ReplaySegmentation or None
        How the event is cut into trajectory segments. When given, the
        score, the shuffles and the criteria apply to the tested segment's
        rows, and the event is not replay without a segment. A method with
        a score and a segmentation cannot use ``"spike_train_circular"`` or
        ``"spike_time_uniform"``: they would move spikes over the segment's
        rows only, not over the event.
    units : str or None
        Units of the method's distance thresholds, such as ``"cm"``;
        :func:`detect_replay` refuses an environment in other units. None
        for a method whose thresholds have no units or scale with the track.
    template_choice : {"most_posterior", "sum", "smallest_p", "max_score"} or None
        For an event given as several templates without ``template=``,
        which template is tested. ``"most_posterior"`` tests the template
        of a joint decode that holds the most posterior over the event,
        leaving out ``exclude_end_distance`` at each track end (Mallory et
        al. 2025); the last template wins a tie, as in the Mallory et al.
        code, which tests the second map unless the first holds more.
        ``"sum"`` tests the posterior of a joint decode summed over the
        templates, which must share one environment, such as the two
        running directions of a joint position x direction decode
        (Berners-Lee et al. 2022); the result has no ``template``, and
        nulls that decode again cannot be used. ``"smallest_p"`` tests
        every template, each as ``template=`` would (a joint decode's share,
        or a posterior of templates decoded separately), with the method's
        score, nulls and criteria, and reports the template with the
        smallest p-value and its verdict (Karlsson & Frank 2009 lineage:
        Jadhav et al. 2016; Tang et al. 2017; Shin et al. 2019; Ólafsdóttir
        et al. 2016 for two running directions). As in those papers, the
        p-value is not corrected for the number of templates, so with ``k``
        templates an event without replay is called replay more often than
        ``alpha``, up to ``1 - (1 - alpha)**k``. A tie goes to the first
        template in the decode's order, as MATLAB's ``min`` in the
        Jadhav-lab code; a template without a p-value is chosen only when
        no template has one. Needs nulls. ``"max_score"`` takes templates
        decoded separately, not jointly (a mapping of posteriors): the
        event's statistic is the largest score over the templates, and
        each shuffle's statistic is the largest over the templates'
        independently drawn shuffles (Muessig et al. 2019, after Silva et
        al. 2015; see :func:`~neurospatial.replay.replay_significance`),
        so its p-value needs no correction; the result's ``template`` is
        the one with the largest score, and criteria are evaluated on it.
        Needs a score and nulls, with ``alternative="greater"``, no
        segmentation, no template criteria and no pseudo-event or weighted
        column-cycle null, which draw from one pool. With either choice, each template draws from its own random stream,
        derived from ``rng`` and the template's name, so results do not
        depend on the templates' order. An explicit ``template=`` tests
        that template of a joint decode instead, and a posterior given as
        an array is scored as it is, so pass the joint decode or the
        mapping. None needs ``template=``.
    exclude_end_distance : float
        Distance, in the method's ``units``, left out at each end of each
        template's track when the templates are compared: by
        ``template_choice`` and the ``"template_fraction"`` criterion.
    decoding : Mapping[str, Any]
        The paper's decoding settings, for reference (not enforced).
        ``time_bin`` and ``time_step`` are the ``dt`` and ``step`` of
        :func:`~neurospatial.replay.decode_intervals`.
    notes : tuple of str
        Choices the paper does not specify, and reference-code bugs not
        reproduced.
    """

    name: str
    reference: str
    score: Callable[..., Any] | None
    score_options: Mapping[str, Any] = field(default_factory=dict)
    nulls: tuple[str, ...] = ()
    null_options: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    n_shuffles: int = 1000
    alpha: float = 0.05
    p_count: Literal["(k+1)/(n+1)", "k/n"] = "(k+1)/(n+1)"
    p_ties: Literal["count", "exclude"] = "count"
    p_comparison: Literal["<", "<="] = "<"
    alternative: Literal["greater", "less", "two-sided"] = "greater"
    use_absolute: bool | None = None
    tested_quantities: Mapping[str, Literal["less", "greater", "two-sided"]] = field(
        default_factory=dict
    )
    empty_time_bins: Literal["keep", "drop", "zero"] = "keep"
    criteria: tuple[ReplayCriterion, ...] = ()
    segmentation: ReplaySegmentation | None = None
    units: str | None = None
    template_choice: (
        Literal["most_posterior", "sum", "smallest_p", "max_score"] | None
    ) = None
    exclude_end_distance: float = 0.0
    decoding: Mapping[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Freeze the mappings and refuse settings that cannot run."""
        object.__setattr__(
            self, "score_options", MappingProxyType(dict(self.score_options))
        )
        object.__setattr__(self, "decoding", MappingProxyType(dict(self.decoding)))
        object.__setattr__(
            self, "tested_quantities", MappingProxyType(dict(self.tested_quantities))
        )
        given: Any = self.nulls  # one name is one null, as in replay_significance
        object.__setattr__(
            self, "nulls", (given,) if isinstance(given, str) else tuple(given)
        )
        # Refused where they are written, as replay_significance would refuse them.
        _checked_null_options(
            self.null_options, self.nulls, owner=f"ReplayMethod {self.name!r}"
        )
        object.__setattr__(
            self,
            "null_options",
            MappingProxyType(
                {
                    name: MappingProxyType(dict(value))
                    for name, value in self.null_options.items()
                }
            ),
        )
        object.__setattr__(self, "criteria", tuple(self.criteria))
        object.__setattr__(self, "notes", tuple(self.notes))
        self._check_score()
        self._check_criteria()
        self._check_segment_detection()
        validate_choice(
            self.empty_time_bins,
            ("keep", "drop", "zero"),
            name="empty_time_bins",
            owner=f"ReplayMethod {self.name!r}",
        )
        self._check_template_choice()
        self._check_tested_quantities()
        self._check_template_settings()
        self._check_nulls()
        validate_choice(
            self.alternative,
            _ALTERNATIVES,
            name="alternative",
            owner=f"ReplayMethod {self.name!r}",
        )
        validate_alpha(self.alpha, owner=f"ReplayMethod {self.name!r}")
        validate_integer_at_least(
            self.n_shuffles, 1, name="n_shuffles", owner=f"ReplayMethod {self.name!r}"
        )
        _check_p_rule(
            self.p_count, self.p_ties, self.p_comparison, f"ReplayMethod {self.name!r}"
        )
        if (
            self.p_ties == "exclude"
            and self.nulls
            and self.score is None
            and not self.tested_quantities
        ):
            raise ValueError(
                _format_error(
                    f"ReplayMethod {self.name!r}: p_ties='exclude' cannot be used "
                    "when the shuffles test whether a trajectory segment is found.",
                    why="an event either has a segment or not, so a shuffle with "
                    "one can only tie the event: with ties left out no shuffle "
                    "would count, and every event with a segment would have "
                    "the smallest p-value",
                    fix="use p_ties='count', or give a score or "
                    "tested_quantities to test",
                )
            )
        if not (self.nulls or self.criteria or self.segmentation is not None):
            raise ValueError(
                _format_error(
                    f"ReplayMethod {self.name!r}: the method has no nulls, "
                    "criteria or segmentation, so it tests nothing.",
                    why="without a shuffle test, a threshold or a trajectory "
                    "segment to find, every event would be called replay",
                    fix="give nulls such as ('column_cycle',), criteria such as "
                    "(ReplayCriterion('score', '>', 0.5, absolute=True),), or a "
                    "ReplaySegmentation",
                )
            )

    def _check_criteria(self) -> None:
        """Refuse criteria the method cannot evaluate."""
        unknown = sorted(
            {c.quantity for c in self.criteria} - set(_CRITERION_QUANTITIES)
        )
        if unknown:
            raise ValueError(
                _format_error(
                    f"ReplayMethod {self.name!r}: criteria test {unknown}, which "
                    "are not quantities of an event.",
                    why="a criterion compares one number per event with its threshold",
                    fix=f"use one of {list(_CRITERION_QUANTITIES)}",
                )
            )
        labels = [c.label for c in self.criteria]
        repeated = sorted({label for label in labels if labels.count(label) > 1})
        if repeated:
            raise ValueError(
                _format_error(
                    f"ReplayMethod {self.name!r}: criteria {repeated} appear "
                    "more than once.",
                    why="each criterion's verdict and value are reported under "
                    "its label, so criteria with one label would overwrite "
                    "each other",
                    fix="keep one criterion per label; two thresholds on one "
                    "quantity in one direction reduce to the stricter one",
                )
            )
        if self.score is None and any(c.quantity == "score" for c in self.criteria):
            msg = (
                f"ReplayMethod {self.name!r}: a method without a score cannot "
                "threshold one."
            )
            raise ValueError(msg)
        if (
            self.score is None
            and self.nulls
            and self.segmentation is None
            and not self.tested_quantities
        ):
            raise ValueError(
                _format_error(
                    f"ReplayMethod {self.name!r}: a method without a score or a "
                    "segmentation has nothing to test against shuffles.",
                    fix="give a score, tested_quantities, or a segmentation "
                    "whose detection is tested (Igata et al. 2021)",
                )
            )
        segment_criteria = [
            c.label for c in self.criteria if c.quantity in _SEGMENT_QUANTITIES
        ]
        if segment_criteria and self.segmentation is None:
            msg = (
                f"ReplayMethod {self.name!r}: criteria {segment_criteria} "
                "describe a segment, but the method has no segmentation; give "
                "it a ReplaySegmentation or use event-level quantities."
            )
            raise ValueError(msg)

    def _check_segment_detection(self) -> None:
        """Refuse settings a segment-detection test cannot use."""
        if not (
            self.score is None
            and self.segmentation is not None
            and self.nulls
            and not self.tested_quantities
        ):
            return
        # The detection test scores 0 or 1 against shuffles at least as
        # extreme, with the event's time-bin rules applied to each shuffle.
        if self.alternative != "greater" or self.use_absolute is not None:
            msg = (
                f"ReplayMethod {self.name!r}: a segment-detection test is "
                "one-sided on a 0/1 score; leave alternative='greater' and "
                "use_absolute=None."
            )
            raise ValueError(msg)
        moving = [name for name in self.nulls if name in _ROW_MOVING_NULLS]
        row_rules = (
            self.segmentation.min_active_cells_per_time_bin is not None
            or self.empty_time_bins != "keep"
        )
        if moving and row_rules:
            msg = (
                f"ReplayMethod {self.name!r}: nulls {moving} move or change "
                "the spikes in each time bin, so the event's active-cell "
                "and empty-time-bin rules do not apply to its shuffles; "
                "use nulls that keep the time bins in place."
            )
            raise ValueError(msg)

    def _check_template_choice(self) -> None:
        """Refuse template choices the method cannot make."""
        validate_choice(
            self.template_choice,
            _TEMPLATE_CHOICES,
            name="template_choice",
            owner=f"ReplayMethod {self.name!r}",
        )
        if self.template_choice == "smallest_p" and not self.nulls:
            raise ValueError(
                _format_error(
                    f"ReplayMethod {self.name!r}: template_choice='smallest_p' "
                    "needs nulls.",
                    why="it keeps the template whose shuffle test gives the "
                    "smallest p-value",
                    fix="give nulls, or choose the template with template=",
                )
            )
        if self.template_choice == "max_score":
            self._check_max_score()

    def _check_template_settings(self) -> None:
        """Refuse template settings that contradict the method."""
        if self.template_choice == "sum":
            refused = [
                c.label for c in self.criteria if c.quantity in _TEMPLATE_QUANTITIES
            ]
            decoding = [name for name in self.nulls if name in _DECODING_NULLS]
            if refused or decoding:
                msg = (
                    f"ReplayMethod {self.name!r}: template_choice='sum' tests "
                    "the templates' summed posterior, which has no template to "
                    f"compare or decode again; remove {refused + decoding}."
                )
                raise ValueError(msg)
        validate_finite_scalar(
            self.exclude_end_distance,
            name=f"ReplayMethod {self.name!r}: exclude_end_distance",
            positive=False,
        )
        if self.segmentation is None and any(
            c.quantity == "segment_template_fraction" for c in self.criteria
        ):
            msg = (
                f"ReplayMethod {self.name!r}: segment_template_fraction needs a "
                "segmentation; give the method a ReplaySegmentation."
            )
            raise ValueError(msg)

    def _check_nulls(self) -> None:
        """Refuse nulls the method cannot run."""
        unknown = [name for name in self.nulls if name not in _NULLS]
        if unknown:
            msg = (
                f"ReplayMethod {self.name!r}: unknown nulls {unknown}; choose "
                f"from {list(_NULLS)}."
            )
            raise ValueError(msg)
        repeated = sorted({name for name in self.nulls if self.nulls.count(name) > 1})
        if repeated:
            msg = (
                f"ReplayMethod {self.name!r}: nulls {repeated} are named more "
                "than once; name each null once and set the number of shuffles "
                "per null with n_shuffles."
            )
            raise ValueError(msg)
        spreading = [name for name in self.nulls if name in _COUNT_CHANGING_NULLS]
        if spreading and self.empty_time_bins == "drop":
            raise ValueError(
                _format_error(
                    f"ReplayMethod {self.name!r}: empty_time_bins='drop' cannot "
                    f"be used with the {spreading} null"
                    f"{'s' if len(spreading) > 1 else ''}.",
                    why="they move each cell's spikes to other time bins of the "
                    "event: after dropping the time bins without spikes they "
                    "would spread the spikes over the kept time bins only, and "
                    "their shuffles have new time bins without spikes, which "
                    "cannot be dropped",
                    fix="use empty_time_bins='zero', which zeroes each "
                    "shuffle's own time bins without spikes, or 'keep'",
                )
            )
        if spreading and self.score is not None and self.segmentation is not None:
            raise ValueError(
                _format_error(
                    f"ReplayMethod {self.name!r}: a segmentation cannot be used "
                    f"with the {spreading} null"
                    f"{'s' if len(spreading) > 1 else ''} when the method has a "
                    "score.",
                    why="the score is tested on the segment's rows, so these "
                    "nulls would move each cell's spikes over the segment only "
                    "(with rows='trajectory', over rows that are not even "
                    "adjacent), not over the event",
                    fix="leave out the segmentation and test the whole event, "
                    "use nulls that do not spread spikes across time bins "
                    "(such as 'place_field_circular' or 'column_cycle'), or "
                    "test the segment's detection with score=None",
                )
            )

    def _check_max_score(self) -> None:
        """Refuse settings the largest score over templates cannot test."""
        refused = [
            reason
            for reason, applies in (
                ("a score", self.score is None),
                ("nulls", not self.nulls),
                ("alternative='greater'", self.alternative != "greater"),
            )
            if applies
        ]
        if refused:
            raise ValueError(
                _format_error(
                    f"ReplayMethod {self.name!r}: template_choice='max_score' "
                    f"needs {' and '.join(refused)}.",
                    why="the event's largest score over the templates is tested "
                    "against the largest of each shuffle's scores, and the "
                    "largest is the best fit only when larger scores are better",
                    fix="give a score and nulls with alternative='greater' "
                    "(use_absolute=True for a signed score), or use "
                    "template_choice='smallest_p'",
                )
            )
        unused = [c.label for c in self.criteria if c.quantity in _TEMPLATE_QUANTITIES]
        unused += [name for name in self.nulls if name in _POOL_NULLS]
        if self.segmentation is not None:
            unused.append("segmentation")
        if unused:
            raise ValueError(
                _format_error(
                    f"ReplayMethod {self.name!r}: template_choice='max_score' "
                    f"cannot be used with {unused}.",
                    why="the templates are decoded separately, so no template "
                    "holds a share of a joint posterior to compare, the one "
                    "pool of the pseudo-event and weighted column-cycle nulls "
                    "cannot serve every template's environment, and segments "
                    "would be cut in each template differently",
                    fix=f"remove {unused}, or decode the templates jointly and "
                    "use template_choice='smallest_p'",
                )
            )

    def _check_tested_quantities(self) -> None:
        """Refuse quantities a shuffle test cannot compare, and unsupported settings."""
        tested = self.tested_quantities
        if not tested:
            return
        unknown = sorted(set(tested) - set(_TESTABLE_QUANTITIES))
        if unknown:
            raise ValueError(
                _format_error(
                    f"ReplayMethod {self.name!r}: tested_quantities names "
                    f"{unknown}, which a shuffle test cannot compare.",
                    why="each tested quantity is a scalar of TrajectoryMetrics "
                    "computed again on every shuffled posterior; the "
                    "segmentation is not run on shuffles, n_time_bins, duration "
                    "and track_length are the same in every shuffle, and "
                    "empty_fraction needs spike counts",
                    fix=f"use one of {list(_TESTABLE_QUANTITIES)}",
                )
            )
        tails = {
            name: tail for name, tail in tested.items() if tail not in _ALTERNATIVES
        }
        if tails:
            msg = (
                f"ReplayMethod {self.name!r}: tested_quantities tails must be "
                f"one of {list(_ALTERNATIVES)}, got {tails}."
            )
            raise ValueError(msg)
        refusals = (
            (
                not self.nulls,
                "tested_quantities need nulls",
                "each quantity is compared with its value in shuffled events",
                "give nulls, such as ('unit_identity',)",
            ),
            (
                self.empty_time_bins == "zero",
                "tested_quantities cannot be used with empty_time_bins='zero'",
                "a zeroed time bin has no decoded position, so its spread and "
                "jumps are undefined",
                "use empty_time_bins='drop' or 'keep'",
            ),
            (
                self.template_choice == "max_score",
                "tested_quantities cannot be used with template_choice='max_score'",
                "it tests the largest score over separately decoded templates, "
                "not the quantities of one template",
                "use template_choice='smallest_p'",
            ),
            (
                self.score is not None
                and self.segmentation is not None
                and self.segmentation.choose == "any",
                "tested_quantities with a score cannot be used with "
                "segmentation choose='any'",
                "the segment would be chosen by the quantities' test alone, "
                "leaving out the score's",
                "use choose='longest', or leave out the score",
            ),
        )
        for applies, message, why, fix in refusals:
            if applies:
                raise ValueError(
                    _format_error(
                        f"ReplayMethod {self.name!r}: {message}.", why=why, fix=fix
                    )
                )

    def _check_score(self) -> None:
        """Refuse a score that is not callable or does not take score_options."""
        if self.score is None:
            if self.score_options:
                msg = (
                    f"ReplayMethod {self.name!r}: score_options "
                    f"{sorted(self.score_options)} need a score; give one or "
                    "remove them."
                )
                raise ValueError(msg)
            return
        validate_callable(
            self.score,
            name="score",
            owner=f"ReplayMethod {self.name!r}",
            hint="give a function score(env, posterior, times, **score_options), "
            "such as weighted_correlation, or None",
        )
        options = dict(self.score_options)
        try:
            signature = inspect.signature(self.score)
        except (TypeError, ValueError) as error:
            raise TypeError(
                _format_error(
                    f"ReplayMethod {self.name!r}: cannot read the signature of "
                    f"score {self.score!r} ({error}).",
                    why="the signature tells which options the score takes and "
                    "whether it takes the seeded rng of the shuffle test",
                    fix="wrap the score in a Python function, def score(env, "
                    "posterior, times, **options), with an rng keyword if it "
                    "draws random numbers",
                )
            ) from error
        try:
            signature.bind_partial(None, None, None, **options)
        except TypeError as error:
            name = getattr(self.score, "__name__", repr(self.score))
            raise ValueError(
                _format_error(
                    f"ReplayMethod {self.name!r}: score_options "
                    f"{sorted(self.score_options)} do not fit {name}"
                    "(env, posterior, times, ...).",
                    why=str(error),
                    fix=f"use options {name} takes: {list(signature.parameters)[3:]}",
                )
            ) from None

    def __hash__(self) -> int:
        """Hash by name and reference; the option mappings are not hashable."""
        return hash((self.name, self.reference))

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        """Rebuild through the constructor; the read-only mappings cannot pickle."""
        return reduce_through_constructor(self)

    @property
    def _compare_needs(self) -> _CompareNeeds | None:
        """The events' pool for pool nulls; detect_replay checks the other inputs."""
        return _POOL_NEEDS if any(name in _POOL_NULLS for name in self.nulls) else None

    def _passes_alpha(self, p_value: Any, alpha: float) -> Any:
        """Whether ``p_value`` (scalar or array) passes ``alpha`` by ``p_comparison``."""
        return _compare(p_value, self.p_comparison, alpha)

    @property
    def _smallest_p_value(self) -> float:
        """The smallest p-value the method's ``n_shuffles`` can give."""
        return _shuffle_p_floor(self.n_shuffles, self.alternative, self.p_count)

    @property
    def _alpha_refusal(self) -> Literal["segment_choice", "no_test"] | None:
        """Why a table's verdicts cannot be redone at another alpha, or None.

        A method without nulls tests no p-value; one with tested quantities
        and ``choose="any"`` reports the first segment that is replay at its
        alpha, so its row changes with alpha.
        """
        segmentation = self.segmentation
        if (
            self.tested_quantities
            and segmentation is not None
            and segmentation.choose == "any"
        ):
            return "segment_choice"
        return None if self.nulls else "no_test"

    @property
    def _publishes_overlapping_windows(self) -> bool:
        """Whether the paper's windows, in ``decoding``, overlap."""
        width, step = self.decoding.get("time_bin"), self.decoding.get("time_step")
        return width is not None and step is not None and step < width

    @property
    def _needs_spike_counts(self) -> bool:
        """Whether :func:`detect_replay` needs the event's spike counts.

        For time bins without spikes, spike-count criteria, or the active
        cells of each time bin of a segmentation.
        """
        segmentation = self.segmentation
        return (
            self.empty_time_bins != "keep"
            or any(c.quantity in _SPIKE_QUANTITIES for c in self.criteria)
            or (
                segmentation is not None
                and segmentation.min_active_cells_per_time_bin is not None
            )
        )

    def _compare(
        self, event: _CompareEvent, rng: np.random.Generator
    ) -> ReplayDetectionResult:
        """This method's verdict on one event of :func:`compare_replay_methods`."""
        from neurospatial.decoding import JointDecodingResult

        counts = event.spike_counts
        if not _scorable_times(self, event.times, counts):
            return _no_verdict(
                self.name,
                self.criteria,
                "fewer than two time bins to score"
                if self.empty_time_bins == "keep"
                else "fewer than two time bins with spikes to score",
            )
        decoded = event.event
        return detect_replay(
            event.env,
            decoded
            if isinstance(decoded, JointDecodingResult)
            else {name: result.posterior for name, result in decoded.items()}
            if isinstance(decoded, Mapping)
            else decoded.posterior,
            event.times,
            replay_method=self,
            spike_counts=counts,
            encoding_models=event.encoding_models,
            dt=event.dt,
            prior=event.prior,
            template=event.template_for(
                self.template_choice,
                several=isinstance(decoded, (JointDecodingResult, Mapping)),
            ),
            pseudo_event_pool=event.pool,
            valid_time_bins=event.valid_time_bins,
            rng=rng,
        )


@dataclass(frozen=True)
class RankOrderMethod:
    """A published rank-order replay test.

    The event's score is the Spearman correlation between when each active
    template cell fired and where its field lies on the track
    (:func:`~neurospatial.replay.rank_order_correlation`), tested with the
    t-distribution of Spearman's rho or against cell-order permutations
    (:func:`~neurospatial.replay.rank_order_significance`).

    Attributes
    ----------
    name : str
        Short name, for example ``"diba_buzsaki_2007"``.
    reference : str
        The paper the method follows.
    spike_statistic : {"first", "median", "mean", "all_spikes"}
        When each cell fired in the event (see
        :func:`~neurospatial.replay.rank_order_correlation`).
    field_order : {"peak", "center"}
        Each cell's field position: its peak or rate-weighted center.
    min_peak_rate : float or None
        Template cells: cells whose rate map peaks at this rate or more, in
        Hz (Foster & Wilson 2006; Diba & Buzsáki 2007: 5 Hz). Other cells'
        spikes are ignored and they do not count toward
        ``min_active_fraction``. None makes every cell with a field a
        template cell.
    min_active_cells : int
        Fewest active template cells; with fewer the event is not replay.
    min_active_fraction : float or None
        Fewest active template cells as a fraction of all template cells
        (Foster & Wilson 2006: one third; Diba & Buzsáki 2007: 30%).
    test : {"t_distribution", "cell_order", "pooled_ssi"}
        The two-sided p-value of rho from the t-distribution with
        ``n - 2`` degrees of freedom over the ``n`` (time, field) pairs, as
        Numerical Recipes' ``spear`` computes it (Foster & Wilson 2006);
        ``n_shuffles`` cell-order permutations (Diba & Buzsáki 2007); or the
        spatial similarity index of Chenani et al. (2019), compared with the
        cell-order shuffles of every event in the epoch. ``"pooled_ssi"``
        runs only in :func:`compare_replay_methods`, on one epoch's events:
        each event's SSI per template is ``rho * sqrt(n - 1)`` over its
        ``n`` active cells with a field in that template (rho over the
        standard deviation of rho under random orders), the event scores
        its largest SSI over the templates, and it is replay when that
        exceeds the ``1 - alpha`` quantile of the largest SSIs of
        ``n_shuffles`` cell-order shuffles of every event, taken on a 0.01
        grid as in the authors' code; its ``p_value``, the share of pooled
        shuffles at least as large, is reported but not used for the verdict.
    alternative : {"greater", "less", "two-sided"}
        Tail of the permutation test; the t-distribution test is two-sided
        and the pooled SSI test is one-sided (``"greater"``).
    n_shuffles : int
        Cell-order permutations.
    alpha : float
        Significance level: the p-value must be below it (or at most it, by
        ``p_comparison``).
    p_count : {"(k+1)/(n+1)", "k/n"}
        How the ``"cell_order"`` test's p-value counts its ``n`` shuffles,
        ``k`` of them at least as extreme as the event (twice the smaller
        tail for a two-sided test), as for :class:`ReplayMethod`. Used only
        by the ``"cell_order"`` test.
    p_ties : {"count", "exclude"}
        Whether a permutation whose correlation ties the event's counts in
        ``k``, as for :class:`ReplayMethod`. Used only by the
        ``"cell_order"`` test.
    p_comparison : {"<", "<="}
        How the p-value is compared with ``alpha``, as for
        :class:`ReplayMethod`. Not used by ``"pooled_ssi"``, which compares
        the score with a quantile.
    min_epoch_events : int or None
        For ``"pooled_ssi"``, fewest events with enough active cells in the
        epoch; with fewer, no event is replay (Chenani et al. 2019: 20).
    template_choice : {"most_active"} or None
        With several templates (one rate-map set per running direction) and
        no ``template=``, which template is reported. ``"most_active"``
        takes, among the templates on which the event is a candidate (its
        active template cells meet ``min_active_cells`` and
        ``min_active_fraction``, and its rank correlation is defined), the
        one with the most active cells and then the larger ``|rho|``,
        whether or not it is significant there
        (Diba & Buzsáki 2007: "If an event was detected twice ..., it was
        assigned to the trajectory with the greater number of participating
        cells, or else, the template with the stronger correlation");
        without a candidate template, the same rule over all templates.
        Each template draws its shuffles from its own random
        stream, derived from ``rng`` and the template's name, so results do
        not depend on the templates' order. None needs ``template=``.
    notes : tuple of str
        Choices the paper does not specify, and event-selection rules not
        applied.
    """

    name: str
    reference: str
    spike_statistic: Literal["first", "median", "mean", "all_spikes"] = "median"
    field_order: Literal["peak", "center"] = "peak"
    min_peak_rate: float | None = None
    min_active_cells: int = 5
    min_active_fraction: float | None = None
    test: Literal["t_distribution", "cell_order", "pooled_ssi"] = "cell_order"
    alternative: Literal["greater", "less", "two-sided"] = "two-sided"
    n_shuffles: int = 1000
    alpha: float = 0.05
    p_count: Literal["(k+1)/(n+1)", "k/n"] = "(k+1)/(n+1)"
    p_ties: Literal["count", "exclude"] = "count"
    p_comparison: Literal["<", "<="] = "<"
    min_epoch_events: int | None = None
    template_choice: Literal["most_active"] | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Refuse settings that cannot run."""
        from neurospatial.replay.rank_order import _FIELD_ORDERS, _SPIKE_STATISTICS

        object.__setattr__(self, "notes", tuple(self.notes))
        prefix = f"RankOrderMethod {self.name!r}"
        choices = {
            "spike_statistic": _SPIKE_STATISTICS,
            "field_order": _FIELD_ORDERS,
            "test": ("t_distribution", "cell_order", "pooled_ssi"),
            "alternative": _ALTERNATIVES,
            "template_choice": (None, "most_active"),
        }
        for field_name, allowed in choices.items():
            validate_choice(
                getattr(self, field_name), allowed, name=field_name, owner=prefix
            )
        self._check_test(prefix)
        validate_alpha(self.alpha, owner=prefix)
        _check_p_rule(self.p_count, self.p_ties, self.p_comparison, prefix)
        self._check_counts(prefix)

    def _check_test(self, prefix: str) -> None:
        """Refuse settings the method's test cannot use."""
        if self.test == "t_distribution" and self.alternative != "two-sided":
            msg = (
                f"{prefix}: the t-distribution test of rho is two-sided; use "
                "test='cell_order' for a one-sided test."
            )
            raise ValueError(msg)
        if self.test == "pooled_ssi":
            if self.alternative != "greater" or self.spike_statistic == "all_spikes":
                msg = (
                    f"{prefix}: the pooled SSI test is one-sided on one time "
                    "per cell; use alternative='greater' and a spike_statistic "
                    "other than 'all_spikes'."
                )
                raise ValueError(msg)
            if self.template_choice is not None:
                msg = (
                    f"{prefix}: the pooled SSI test scores every template and "
                    "keeps the largest SSI; leave template_choice=None."
                )
                raise ValueError(msg)
            if self.min_active_fraction is not None:
                msg = (
                    f"{prefix}: the pooled SSI test counts active cells only; "
                    "leave min_active_fraction=None."
                )
                raise ValueError(msg)
        elif self.min_epoch_events is not None:
            msg = f"{prefix}: min_epoch_events applies only to test='pooled_ssi'."
            raise ValueError(msg)

    def _check_counts(self, prefix: str) -> None:
        """Refuse counts, fractions and rates out of their range."""
        for field_name, minimum in (
            ("min_active_cells", 3),
            ("n_shuffles", 1),
            ("min_epoch_events", 1),
        ):
            value = getattr(self, field_name)
            if value is None and field_name == "min_epoch_events":
                continue
            validate_integer_at_least(value, minimum, name=field_name, owner=prefix)
        for field_name, upper in (
            ("min_active_fraction", 1.0),
            ("min_peak_rate", None),
        ):
            value = getattr(self, field_name)
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or value <= 0
                or (upper is not None and value > upper)
            ):
                bounds = "in (0, 1]" if upper is not None else "a positive rate in Hz"
                msg = f"{prefix}: {field_name} must be {bounds} or None, got {value!r}."
                raise ValueError(msg)

    @property
    def criteria(self) -> tuple[ReplayCriterion, ...]:
        """The active-cell thresholds, as criteria."""
        return _active_cell_criteria(self.min_active_cells, self.min_active_fraction)

    @property
    def _compare_needs(self) -> _CompareNeeds:
        """The spikes, rate maps and decoding window it scores each event on."""
        return _SPIKE_ORDER_NEEDS

    def _passes_alpha(self, p_value: Any, alpha: float) -> Any:
        """Whether ``p_value`` (scalar or array) passes ``alpha`` by ``p_comparison``."""
        return _compare(p_value, self.p_comparison, alpha)

    @property
    def _smallest_p_value(self) -> float:
        """The smallest p-value of its test; the t-distribution has no floor."""
        if self.test == "t_distribution":
            return 0.0
        return _shuffle_p_floor(self.n_shuffles, self.alternative, self.p_count)

    @property
    def _alpha_refusal(self) -> Literal["no_test"] | None:
        """``"no_test"`` for the pooled SSI test, which thresholds the score."""
        return "no_test" if self.test == "pooled_ssi" else None

    def _compare(
        self, event: _CompareEvent, rng: np.random.Generator
    ) -> ReplayDetectionResult:
        """This method's verdict on one event of :func:`compare_replay_methods`."""
        if self.test == "pooled_ssi":
            # Scored with the epoch's other events before any row.
            return event.pooled[self.name]
        assert event.window is not None
        return detect_rank_order_replay(
            event.env,
            event.spike_times,
            event.window,
            event.encoding_models,
            rank_order_method=self,
            template=event.template_for(
                self.template_choice,
                several=isinstance(event.encoding_models, Mapping),
            ),
            rng=rng,
        )


# Every kind of replay method compare_replay_methods applies.
_AnyReplayMethod: TypeAlias = (
    ReplayMethod
    | RankOrderMethod
    | PairwiseOrderMethod
    | ArmReplayMethod
    | TemplateMatchMethod
    | BiasSequenceMethod
)


@dataclass(frozen=True, repr=False, eq=False)
class ReplayDetectionResult(ResultMixin):
    """One method's verdict on one event.

    Attributes
    ----------
    method : str
        The method's name.
    is_replay : bool
        For a :class:`ReplayMethod`, a rank-order method with a p-value
        test, a pairwise-order method and a template-matching method: True
        when the event meets every criterion and, for a method with a
        test, its largest p-value is below ``alpha`` (at or below it for a
        template-matching method with ``p_comparison="<="``). For the
        pooled-SSI test (``test="pooled_ssi"``): True when the score
        exceeds the ``1 - alpha`` quantile of the epoch's pooled shuffles;
        ``p_value`` is reported but not used. For an arm method: True when
        an arm, arms or a pair is reported in ``template``; ``criteria``
        holds every arm's and pair's checks, which need not all pass, and
        with ``arm_fallback`` a replay can have ``criteria["sequence"]``
        False.
    score : float
        The method's score (NaN for a criteria-only method).
    p_value : float
        The largest p-value over the method's nulls (NaN without shuffles),
        and over its tested quantities (NaN when one is undefined), each
        counted as the method's ``p_count`` and ``p_ties`` say.
    criteria : Mapping[str, bool]
        Whether each criterion holds, keyed by its label.
    values : Mapping[str, float]
        The value each criterion was compared on, keyed by its label.
    segments : ReplaySegmentsResult or None
        The event's segments, for a method with a segmentation.
    segment : int or None
        Index in ``segments`` of the tested segment; None without a
        segmentation or without segments. ``segments.rows(segment)`` selects
        its rows.
    template : str or None
        The tested template of a joint decode or of separately decoded
        templates, chosen or given as ``template=``: for
        ``template_choice="smallest_p"`` the template with the smallest
        p-value, for ``"max_score"`` the one with the largest score. None
        for an event decoded on one set of rate maps, for a joint decode's
        summed posterior (``template_choice="sum"``) and for a
        ``"max_score"`` event without a verdict.
        For a pairwise-order method given a mapping of rate maps, the
        template of the test with the smallest p-value.
        For an arm method (:func:`~neurospatial.replay.detect_arm_replay`),
        the replayed arm, arms (``"center,left"``) or pair
        (``"center+left"``); None without a replay.
    n_shuffles_used : int or None
        Shuffles the p-value counts: the method's ``n_shuffles`` less those
        whose score is undefined (NaN), the smallest over its nulls; for a
        pooled SSI method, the epoch's pooled shuffles. None when no
        shuffle was scored. With tested quantities, the smallest over them
        and the score's test.
    tested_values : Mapping[str, float]
        For a method with ``tested_quantities``, the event's value of each
        tested quantity (NaN when it was not tested, such as without a
        segment); empty for other methods.
    tested_p_values : Mapping[str, float]
        Each tested quantity's p-value, the largest over the nulls; the
        same keys as ``tested_values``.
    z_scores : Mapping[str, float]
        The score's z-score against each null's shuffles, keyed by null
        name: ``(statistic - mean) / std`` over the shuffles with a defined
        score, on the tested statistic (the absolute score with
        ``use_absolute``), as
        :attr:`~neurospatial.stats.shuffle.ShuffleTestResult.z_score`. With
        ``use_absolute=True`` this is the sequence score rZ of Grosmark &
        Buzsáki (2016), the replay score-z of Xu et al. (2019) and the
        sequence score of Farooq et al. (2019). Empty for a method without a
        score's shuffle test. The standard deviation has ``ddof = 0``;
        MATLAB's ``std`` uses ``ddof = 1``, a factor ``sqrt(n / (n - 1))``.
    error : str
        Why the event has no verdict, empty when it has one: for example an
        undefined score, a null whose every shuffle has an undefined score,
        or too few active cells to score (see the ``error`` column of
        :func:`compare_replay_methods`). Without a verdict, ``is_replay``
        and every criterion are False. A method with a segmentation that
        finds no segment has a verdict.
    """

    _repr_units = MappingProxyType(
        {
            "segment_start_time": "s",
            "segment_end_time": "s",
        }
    )

    method: str
    is_replay: bool
    score: float
    p_value: float
    criteria: Mapping[str, bool]
    values: Mapping[str, float]
    segments: ReplaySegmentsResult | None = None
    segment: int | None = None
    template: str | None = None
    n_shuffles_used: int | None = None
    tested_values: Mapping[str, float] = field(default_factory=dict)
    tested_p_values: Mapping[str, float] = field(default_factory=dict)
    z_scores: Mapping[str, float] = field(default_factory=dict)
    error: str = ""

    def __post_init__(self) -> None:
        """Freeze the mappings."""
        for name in (
            "criteria",
            "values",
            "tested_values",
            "tested_p_values",
            "z_scores",
        ):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        """Rebuild through the constructor; the read-only mappings cannot pickle."""
        return reduce_through_constructor(self)

    def summary(self) -> dict[str, Any]:
        """Flat dict of scalar headline metrics for this result.

        ``n_shuffles_used`` is None when no shuffle was scored (NaN in the
        tables built from these rows). A joint
        decode adds the tested ``template``. A method with a segmentation
        adds ``n_segments`` and the tested segment's ``segment_start_time``
        and ``segment_end_time`` (NaN without one). A method with tested
        quantities adds each quantity's value, ``tested_values[mean_spread]``,
        and its p-value, ``tested_p_values[mean_spread]``. Each
        criterion adds the value it was compared on, ``values[label]`` (the
        raw value, before ``absolute`` and the ``relative_to`` scale), and
        each null of the score's test its z-score, ``z_scores[null]``.
        ``error``, last, says why the event has no verdict (empty when it
        has one).
        """
        values: dict[str, Any] = {
            "method": self.method,
            "is_replay": self.is_replay,
            "score": self.score,
            "p_value": self.p_value,
            "n_shuffles_used": self.n_shuffles_used,
            **{f"criteria[{label}]": ok for label, ok in self.criteria.items()},
            **{f"values[{label}]": value for label, value in self.values.items()},
            **{f"z_scores[{name}]": z for name, z in self.z_scores.items()},
            **{f"tested_values[{name}]": v for name, v in self.tested_values.items()},
            **{
                f"tested_p_values[{name}]": p
                for name, p in self.tested_p_values.items()
            },
        }
        if self.template is not None:
            values["template"] = self.template
        if self.segments is not None:
            tested = self.segment is not None
            values["n_segments"] = self.segments.n_segments
            values["segment_start_time"] = (
                float(self.segments.start_times[self.segment]) if tested else np.nan
            )
            values["segment_end_time"] = (
                float(self.segments.end_times[self.segment]) if tested else np.nan
            )
        values["error"] = self.error
        return values


def _no_verdict(
    method: str,
    criteria: Sequence[ReplayCriterion],
    error: str,
    *,
    score: float = np.nan,
    p_value: float = np.nan,
    **fields: Any,
) -> ReplayDetectionResult:
    """A result that is not replay and passes no criterion.

    ``error`` says why the event has no verdict; it is empty for a verdict
    that found nothing to test, such as a segmentation without a segment.
    ``fields`` are other fields of :class:`ReplayDetectionResult`.
    """
    return ReplayDetectionResult(
        method=method,
        is_replay=False,
        score=score,
        p_value=p_value,
        criteria={c.label: False for c in criteria},
        values={c.label: np.nan for c in criteria},
        error=error,
        **fields,
    )


# Why detect_replay gives an event no verdict.
_UNDEFINED_SCORE = "score undefined (e.g. the decoded position does not change)"
_UNDEFINED_QUANTITY = (
    "a tested quantity is undefined (e.g. the mean jump of one time bin), or "
    "every shuffle of a null has an undefined value"
)
_UNDEFINED_NULL = "every shuffle of a null has an undefined score"


def _scorable_times(
    method: ReplayMethod,
    times: NDArray[np.float64],
    counts: NDArray[np.int64] | None,
) -> bool:
    """Whether the event has two distinct times for the method to score.

    A method that drops or zeroes time bins without spikes scores only the
    time bins with spikes; ``counts`` may be summed over cells.
    """
    usable = times
    if method.empty_time_bins != "keep" and counts is not None:
        usable = times[(counts.sum(axis=1) if counts.ndim == 2 else counts) > 0]
    return bool(np.unique(usable).size >= 2)


def _environment_mismatch(first: Environment, second: Environment) -> str | None:
    """How two environments' bins or connectivity differ, or None if they agree."""
    from neurospatial.environment import _environment_differences

    bins, topology = _environment_differences(first, second)
    return bins or topology


def _check_decoded_environment(
    env: Environment, decoded_env: Environment, index: int, operation: str
) -> None:
    """Refuse event ``index`` if it was decoded on an environment other than ``env``."""
    mismatch = _environment_mismatch(env, decoded_env)
    if mismatch is not None:
        raise ValueError(
            _format_error(
                f"{operation}: event {index} was decoded on an environment that "
                f"differs from env in {mismatch}.",
                why="distances, jumps and positions would be read on bins the "
                "event was not decoded on",
                fix="pass the environment the events were decoded on",
            )
        )


@keyword_hint()
@reads_pynapple_samples
def detect_replay(
    env: Environment | Mapping[str, Environment],
    posterior: NDArray[np.float64]
    | JointDecodingResult
    | Mapping[str, NDArray[np.float64]],
    times: NDArray[np.float64],
    *,
    replay_method: ReplayMethod,
    spike_counts: NDArray[np.int64] | None = None,
    encoding_models: Any = None,
    dt: float | None = None,
    prior: Any = None,
    template: str | None = None,
    pseudo_event_pool: NDArray[np.float64] | None = None,
    valid_time_bins: NDArray[np.bool_] | None = None,
    rng: np.random.Generator | int | None = None,
) -> ReplayDetectionResult:
    """Apply one published replay method to one decoded event.

    Parameters
    ----------
    env : Environment or Mapping[str, Environment]
        The environment the posterior was decoded on; for a joint decode
        over separate tracks, the mapping of environments passed to
        :func:`~neurospatial.decoding.decode_jointly`. For templates decoded
        separately on different environments, a mapping keyed like
        ``posterior``.
    posterior : NDArray[np.float64], JointDecodingResult or Mapping
        The event's posterior, as decoded, shape (n_time_bins, n_bins), each
        row summing to 1; the event's joint decode over several templates,
        from :func:`~neurospatial.decoding.decode_jointly`, whose tested
        template is ``template=`` or the method's ``template_choice``
        (positions are read from the posterior given the template, as
        :func:`~neurospatial.replay.replay_significance` and
        :func:`~neurospatial.replay.trajectory_metrics` read a joint
        decode); or,
        for a method with ``template_choice="smallest_p"`` or
        ``"max_score"``, the posteriors of templates decoded separately,
        such as the two running directions each decoded with
        :func:`~neurospatial.decoding.decode_position` on its own rate
        maps, as a mapping of template name to posterior. ``encoding_models``
        and ``prior`` are then mappings keyed like it (``prior`` may also be
        one prior for every template).
    times : NDArray[np.float64], shape (n_time_bins,)
        Center time of each posterior row, in seconds.
    replay_method : ReplayMethod
        The method, for example ``neurospatial.replay.methods.DAVIDSON_2009``.
    spike_counts : NDArray[np.int64] or None, shape (n_time_bins, n_neurons)
        The event's spike counts. Needed by methods that drop or zero time
        bins without spikes, count active cells, or decode shuffled counts.
        Counts summed over cells, shape (n_time_bins,), are accepted only by
        methods that do not count cells.
    encoding_models, dt, prior, template
        The decoding inputs, for the nulls that decode again (see
        :func:`~neurospatial.replay.replay_significance`); for a joint
        decode, every template's rate maps. With a joint decode as
        ``posterior``, ``template`` names the tested template; it is refused
        with any other ``posterior``. A prior with one row per time bin is
        cut with the time bins the method tests (its segment, or the time
        bins with spikes).
    pseudo_event_pool : NDArray[np.float64] or None
        Posterior rows of the session's candidate events, for the
        pseudo-event and weighted column-cycle nulls.
    valid_time_bins : NDArray[np.bool_] or None, shape (n_time_bins,)
        For a method with a segmentation, False for time bins that cannot
        be on a trajectory, such as bins while the animal runs (Widloski &
        Foster 2022: 5 cm/s or faster); see
        :func:`~neurospatial.replay.replay_segments`. Methods without a
        segmentation ignore it, but it must still have one entry per time
        bin.
    rng : np.random.Generator, int, or None
        Random number generator or seed. With ``template_choice``
        ``"smallest_p"`` or ``"max_score"``, each template draws from its
        own stream, derived from ``rng`` and the template's name. With
        ``tested_quantities``, one seed drawn from ``rng`` starts the
        score's test and each quantity's, so all draw the same shuffles.

    Returns
    -------
    ReplayDetectionResult
        The verdict, score, p-value and each criterion; for a method with
        a segmentation, the segments and the tested segment; for several
        templates, the tested template; and for a method with
        ``tested_quantities``, each quantity's value and p-value. An event
        whose score is undefined (NaN, such as the R² of a decoded position
        that does not change) gets no verdict: ``is_replay`` and every
        criterion are False, and the score and p-value are NaN. A tested
        quantity that is undefined (such as the mean jump of one time bin)
        makes the p-value NaN and also gives no verdict. ``error`` says why
        an event has no verdict.

    Raises
    ------
    ValueError
        If the method needs an input that is not given (spike counts,
        decoding inputs or a pseudo-event pool); if one of its nulls cannot
        test overlapping windows and the event's are, from the width a decode
        recorded or else ``dt`` (see
        :func:`~neurospatial.replay.replay_significance`), unless the method's
        ``decoding`` publishes overlapping windows, which warns; if the method counts
        active cells and ``spike_counts`` is summed over cells; if
        ``valid_time_bins`` is not one boolean per time bin; if the method's
        ``units`` are not the environment's; if a joint decode is given
        without ``template=`` to a method without a ``template_choice``, or
        a template criterion is used without a joint decode; if separately
        decoded templates are given to a method whose ``template_choice`` is
        not ``"smallest_p"`` or ``"max_score"``, with ``template=``, or with
        inputs not keyed like them; if ``template=`` is given with a
        posterior that is not a joint decode, or a posterior row has mass
        that does not sum to 1, or no mass in a time bin with spikes (one
        template's share, ``result.joint(name)``, is passed as ``result``
        with ``template=name``); if a joint decode is
        given without ``template=`` to a ``"max_score"`` method; if a summed
        joint decode's templates are on different environments; if
        ``valid_time_bins`` is
        given with a segment-detection test whose nulls move time bins; or
        for inputs the score, the shuffles,
        :func:`~neurospatial.replay.replay_segments` or
        :func:`~neurospatial.replay.trajectory_metrics` refuse.

    See Also
    --------
    compare_replay_methods : Several methods on several events.
    neurospatial.replay.replay_significance : The shuffle test.
    neurospatial.replay.trajectory_metrics : The quantities criteria use.

    Examples
    --------
    >>> import numpy as np
    >>> from neurospatial import Environment
    >>> from neurospatial.replay import detect_replay
    >>> from neurospatial.replay.methods import SILVA_2015
    >>> env = Environment.linear_track(
    ...     endpoints=[[0.0, 0.0], [100.0, 0.0]], bin_size=4.0, units="cm"
    ... )
    >>> posterior = np.zeros((20, env.n_bins))
    >>> posterior[np.arange(20), np.arange(20)] = 1.0  # 4 cm per time bin
    >>> result = detect_replay(
    ...     env, posterior, np.arange(20) * 0.02, replay_method=SILVA_2015
    ... )
    >>> result.is_replay, round(result.score, 2)
    (True, 1.0)

    A criteria-based method tests the event's trajectory segment: here a
    sweep of 4 cm per 5 ms step that starts after two time bins at the far
    end of the track.

    >>> from neurospatial.replay.methods import PFEIFFER_FOSTER_2013
    >>> posterior = np.eye(env.n_bins)[[24, 24, *range(0, 14)]]
    >>> result = detect_replay(
    ...     env, posterior, np.arange(16) * 0.005, replay_method=PFEIFFER_FOSTER_2013
    ... )
    >>> result.is_replay, result.segments.rows(result.segment)
    (True, slice(2, 16, None))
    >>> round(result.values["segment_start_to_end_distance >= 40"], 6)
    52.0
    """
    from neurospatial.decoding import JointDecodingResult

    if (
        isinstance(posterior, (JointDecodingResult, Mapping))
        and template is None
        and replay_method.template_choice == "smallest_p"
    ):
        return _smallest_p_template(
            env,
            posterior,
            times,
            replay_method=replay_method,
            spike_counts=spike_counts,
            encoding_models=encoding_models,
            dt=dt,
            prior=prior,
            pseudo_event_pool=pseudo_event_pool,
            valid_time_bins=valid_time_bins,
            rng=rng,
        )
    event = _detection_event(
        env,
        posterior,
        times,
        replay_method,
        spike_counts=spike_counts,
        encoding_models=encoding_models,
        dt=dt,
        prior=prior,
        template=template,
        pseudo_event_pool=pseudo_event_pool,
        valid_time_bins=valid_time_bins,
    )
    # Nulls on the posterior are not given dt, so check it here.
    _refuse_shuffling_overlapping_windows(
        replay_method.nulls,
        times,
        _window_width(posterior, dt),
        operation="detect_replay()",
        published=replay_method._publishes_overlapping_windows,
    )
    measured = _measure_event(replay_method, event, rng, test=True)
    if isinstance(measured, ReplayDetectionResult):
        return measured
    return _verdict(replay_method, measured)


@dataclass(frozen=True, eq=False)
class _Event:
    """One event's checked inputs, on the template :func:`detect_replay` tests.

    ``posterior`` is the tested template's posterior, read on ``track_env``:
    a joint decode's :class:`_Share` (``joint`` and ``template`` set) or
    summed posterior, or the first of separately decoded templates
    (``separate``, on ``template_envs``). ``counts`` has one column per
    cell, or one of counts summed over cells. ``values`` holds the event's
    template fraction and spike-count quantities. ``env``,
    ``encoding_models``, ``dt``, ``prior``, ``template`` and
    ``pseudo_event_pool`` are what the nulls draw on.
    """

    env: Environment | Mapping[str, Environment]
    track_env: Environment
    posterior: NDArray[np.float64] | _Share
    times: NDArray[np.float64]
    counts: NDArray[np.int64] | None
    values: dict[str, float]
    template: str | None
    joint: JointDecodingResult | None
    summed: bool
    separate: dict[str, NDArray[np.float64]] | None
    template_envs: Mapping[str, Environment] | None
    valid_time_bins: NDArray[np.bool_] | None
    encoding_models: Any
    dt: float | None
    prior: Any
    pseudo_event_pool: NDArray[np.float64] | None


def _detection_event(
    env: Environment | Mapping[str, Environment],
    posterior: NDArray[np.float64]
    | JointDecodingResult
    | Mapping[str, NDArray[np.float64]],
    times: NDArray[np.float64],
    replay_method: ReplayMethod,
    *,
    spike_counts: NDArray[np.int64] | None,
    encoding_models: Any,
    dt: float | None,
    prior: Any,
    template: str | None,
    pseudo_event_pool: NDArray[np.float64] | None,
    valid_time_bins: NDArray[np.bool_] | None,
) -> _Event:
    """Resolve the tested template and check the event's inputs for the method."""
    from neurospatial.replay.segments import _valid_time_bins

    tested = _tested_posterior(
        env, posterior, replay_method, template, encoding_models, prior
    )
    _check_units(
        replay_method,
        (tested.track_env,)
        if tested.template_envs is None
        else tuple(tested.template_envs.values()),
    )
    rows = (
        tested.posterior
        if isinstance(tested.posterior, _Share)
        else _event_probability_rows(
            tested.posterior,
            spike_counts,
            _OPERATION,
            # With nulls, replay_significance checks the rows and warns.
            warn=not replay_method.nulls,
        )
    )
    counts, values = _event_spike_counts(replay_method, spike_counts, len(rows))
    if valid_time_bins is not None:
        valid_time_bins = _valid_time_bins(
            valid_time_bins, len(rows), operation=_OPERATION
        )
    if counts is None and replay_method._needs_spike_counts:
        raise ValueError(
            _format_error(
                f"{_OPERATION}: method {replay_method.name!r} needs spike_counts.",
                why="it drops or zeroes time bins without spikes, counts the "
                "event's spikes, or counts the cells active in the event or in "
                "each time bin",
                fix="pass the event's spike_counts, one row per posterior row",
            )
        )
    return _Event(
        env=env,
        track_env=tested.track_env,
        posterior=rows,
        times=np.asarray(times, dtype=np.float64),
        counts=counts,
        values={
            **tested.values,  # noqa: PD011  # a dataclass field holding a mapping, not a DataFrame
            **values,
        },  # a dataclass field holding a mapping, not a DataFrame
        template=tested.template,
        joint=tested.joint,
        summed=tested.summed,
        separate=tested.separate,
        template_envs=tested.template_envs,
        valid_time_bins=valid_time_bins,
        encoding_models=encoding_models,
        dt=dt,
        prior=prior,
        pseudo_event_pool=pseudo_event_pool,
    )


@dataclass(frozen=True, eq=False)
class _Tested:
    """The tested template's posterior and environment (see :class:`_Event`)."""

    posterior: Any
    track_env: Environment
    template: str | None
    joint: JointDecodingResult | None = None
    summed: bool = False
    separate: dict[str, NDArray[np.float64]] | None = None
    template_envs: Mapping[str, Environment] | None = None
    values: dict[str, float] = field(default_factory=dict)


def _tested_posterior(
    env: Environment | Mapping[str, Environment],
    posterior: NDArray[np.float64]
    | JointDecodingResult
    | Mapping[str, NDArray[np.float64]],
    replay_method: ReplayMethod,
    template: str | None,
    encoding_models: Any,
    prior: Any,
) -> _Tested:
    """The posterior the method tests, and the environment it is read on."""
    from neurospatial.decoding import JointDecodingResult
    from neurospatial.replay.significance import _separate_inputs

    if isinstance(posterior, Mapping):
        # Templates decoded separately, tested by the largest score over them.
        if replay_method.template_choice != "max_score" or template is not None:
            raise ValueError(
                _format_error(
                    f"{_OPERATION}: method {replay_method.name!r} got templates "
                    "decoded separately"
                    + ("" if template is None else f" and template={template!r}")
                    + ".",
                    why="separately decoded templates are tested together, by "
                    "template_choice='smallest_p' or 'max_score'",
                    fix="pass one template's posterior with its own rate maps, "
                    "or use a method with one of those template choices, e.g. "
                    "dataclasses.replace(method, template_choice='smallest_p')",
                )
            )
        names, template_envs, *_ = _separate_inputs(
            env, posterior, encoding_models, prior, _OPERATION
        )
        separate = {
            name: np.asarray(posterior[name], dtype=np.float64) for name in names
        }
        # Every template has the event's rows; checks read the first.
        return _Tested(
            separate[names[0]],
            template_envs[names[0]],
            None,
            separate=separate,
            template_envs=template_envs,
        )
    if isinstance(posterior, JointDecodingResult):
        return _joint_share(env, posterior, replay_method, template)
    template_criteria = [
        c.label for c in replay_method.criteria if c.quantity in _TEMPLATE_QUANTITIES
    ]
    if template_criteria:
        raise ValueError(
            _format_error(
                f"{_OPERATION}: criteria {template_criteria} of method "
                f"{replay_method.name!r} compare templates.",
                why="they need every template's posterior, not one share",
                fix="pass the event's JointDecodingResult from decode_jointly "
                "as posterior",
            )
        )
    return _Tested(
        _posterior_rows(posterior, template, _OPERATION),
        _template_environment(env, template),
        template,
    )


def _joint_share(
    env: Environment | Mapping[str, Environment],
    joint: JointDecodingResult,
    replay_method: ReplayMethod,
    template: str | None,
) -> _Tested:
    """A joint decode's tested share, or its posterior summed over templates."""
    from neurospatial.replay.criteria import template_fractions

    choice = replay_method.template_choice
    if template is None and choice == "max_score":
        raise ValueError(
            _format_error(
                f"{_OPERATION}: method {replay_method.name!r} takes the largest "
                "score over templates decoded separately, not a joint decode.",
                why="each template's posterior and shuffles are decoded on "
                "that template's rate maps alone (Muessig et al. 2019)",
                fix="decode each template with decode_position and pass "
                "{name: result.posterior, ...} with encoding_models keyed alike, "
                "or pass template= to test one share",
            )
        )
    fractions = (
        template_fractions(
            joint, exclude_end_distance=replay_method.exclude_end_distance
        )
        if choice == "most_posterior"
        or any(c.quantity == "template_fraction" for c in replay_method.criteria)
        else {}
    )
    values: dict[str, float] = {}
    if template is None and choice == "sum":
        first = joint.template_names[0]
        joint_env = joint.conditional[first].env
        for name in joint.template_names[1:]:
            mismatch = _environment_mismatch(joint.conditional[name].env, joint_env)
            if mismatch is not None:
                raise ValueError(
                    _format_error(
                        f"{_OPERATION}: method {replay_method.name!r} sums "
                        "the templates' posteriors, but their environments "
                        f"differ in {mismatch}.",
                        why="a summed posterior needs the same bins in every template",
                        fix="decode the templates on one environment, or "
                        "pass template= to test one of them",
                    )
                )
        posterior = np.sum([joint.joint(name) for name in joint.template_names], axis=0)
        # The summed templates share one environment.
        track_env = env[first] if isinstance(env, Mapping) else env
    else:
        if template is None:
            if choice is None:
                raise ValueError(
                    _format_error(
                        f"{_OPERATION}: method {replay_method.name!r} needs "
                        "template= for a joint decode.",
                        why="it tests one template's share and has no rule to "
                        "choose one",
                        fix=f"pass template= one of {list(joint.template_names)}",
                    )
                )
            template = max(reversed(list(fractions)), key=fractions.__getitem__)
        elif template not in joint.template_names:
            msg = (
                f"{_OPERATION}: template {template!r} is not a template of "
                f"the joint decode; choose one of {list(joint.template_names)}."
            )
            raise ValueError(msg)
        joint_env = joint.conditional[template].env
        if fractions:
            values["template_fraction"] = fractions[template]
        posterior = _Share.of(joint, template)
        track_env = _template_environment(env, template)
    mismatch = _environment_mismatch(track_env, joint_env)
    if mismatch is not None:
        raise ValueError(
            _format_error(
                f"{_OPERATION}: env differs from the environment the joint "
                f"decode used in {mismatch}.",
                why="positions and distances would be read on other bins",
                fix="pass the environment (or mapping of environments) "
                "given to decode_jointly",
            )
        )
    return _Tested(
        posterior,
        track_env,
        template,
        joint=joint,
        summed=template is None,
        values=values,
    )


def _template_environment(
    env: Environment | Mapping[str, Environment], template: str | None
) -> Environment:
    """The environment of the tested template: ``env``, or its ``template``."""
    if not isinstance(env, Mapping):
        return env
    if template is None:
        raise ValueError(
            _format_error(
                f"{_OPERATION}: a mapping of environments needs template=.",
                why="one environment per template describes a joint decode "
                "over separate tracks, scored on the tested template's "
                "environment",
                fix="pass the JointDecodingResult as posterior with "
                "template=name, the template's key in env",
            )
        )
    return env[template]


def _check_units(replay_method: ReplayMethod, envs: Sequence[Environment]) -> None:
    """Refuse environments whose units are not the method's ``units``."""
    for unit_env in envs:
        if replay_method.units is None or unit_env.units == replay_method.units:
            continue
        stated = (
            "has no units" if unit_env.units is None else f"is in {unit_env.units!r}"
        )
        raise ValueError(
            _format_error(
                f"{_OPERATION}: method {replay_method.name!r} has thresholds in "
                f"{replay_method.units!r}, but the environment {stated}.",
                why="its distance thresholds would be compared with distances "
                "in other units",
                fix=f"build the environment with units={replay_method.units!r}, "
                "converting its coordinates first if they are in other units",
            )
        )


def _event_spike_counts(
    replay_method: ReplayMethod,
    spike_counts: NDArray[np.int64] | None,
    n_time_bins: int,
) -> tuple[NDArray[np.int64] | None, dict[str, float]]:
    """The counts as (n_time_bins, n_columns), and the event's spike-count quantities."""
    segmentation = replay_method.segmentation
    counts_cells = any(
        c.quantity in ("n_active_cells", "active_fraction")
        for c in replay_method.criteria
    ) or (
        segmentation is not None
        and segmentation.min_active_cells_per_time_bin is not None
    )
    if spike_counts is None:
        return None, {}
    counts = np.asarray(spike_counts)
    if counts.ndim == 1:
        if counts_cells:
            raise ValueError(
                _format_error(
                    f"{_OPERATION}: method {replay_method.name!r} counts active "
                    f"cells, but spike_counts has shape {counts.shape}.",
                    why="spike counts summed over cells cannot count active "
                    "cells: every spike would count as one cell",
                    fix="pass (n_time_bins, n_cells) counts, one column per cell",
                )
            )
        # Summed counts say only which time bins have spikes.
        counts = counts[:, np.newaxis]
    if len(counts) != n_time_bins:
        msg = (
            f"{_OPERATION}: spike_counts has {len(counts)} rows but posterior "
            f"has {n_time_bins}; pass one row of counts per posterior row."
        )
        raise ValueError(msg)
    values: dict[str, float] = {}
    if counts_cells:
        values["n_active_cells"] = float(np.sum(counts.sum(axis=0) > 0))
        values["active_fraction"] = values["n_active_cells"] / max(counts.shape[1], 1)
    if any(c.quantity == "n_spikes" for c in replay_method.criteria):
        values["n_spikes"] = float(counts.sum())
    return counts, values


@dataclass(frozen=True, eq=False)
class _Measured:
    """An event's score, shuffle tests and tested rows, before its criteria.

    ``posterior``, ``times`` and ``counts`` are the tested rows, on
    ``track_env``; ``values`` the event's quantities that are not computed
    from them (see :func:`_event_quantities`).
    """

    score: float
    p_value: float
    n_shuffles_used: int | None
    z_scores: dict[str, float]
    segments: ReplaySegmentsResult | None
    segment: int | None
    template: str | None
    track_env: Environment
    track_length: float
    posterior: NDArray[np.float64] | _Share
    times: NDArray[np.float64]
    counts: NDArray[np.int64] | None
    values: dict[str, float]
    quantity_test: _QuantityTest | None


def _measure_event(
    replay_method: ReplayMethod,
    event: _Event,
    rng: np.random.Generator | int | None,
    *,
    test: bool,
) -> _Measured | ReplayDetectionResult:
    """Segment the event, test it against the nulls and score its tested rows.

    With ``test=False``, the method's nulls and tested quantities are not
    run, as :func:`~neurospatial.replay.dataset_values` measures events.
    Returns a result without a verdict for an event without a segment, an
    undefined score, or a null without a defined shuffle.
    """
    nulls = replay_method.nulls if test else ()
    quantities = replay_method.tested_quantities if test else {}
    untested = dict.fromkeys(quantities, np.nan)
    track_env, template = event.track_env, event.template
    track_length = _criteria_track_length(replay_method, track_env)
    score = p_value = np.nan
    n_shuffles_used: int | None = None
    z_scores: dict[str, float] = {}
    segments: ReplaySegmentsResult | None = None
    segment: int | None = None
    quantity_test: _QuantityTest | None = None
    values = dict(event.values)
    rng, shuffle_seed, score_seed = _test_seeds(rng, bool(quantities))
    # Rows of the event still tested, to cut it and a per-time-bin prior.
    rows = np.arange(len(event.posterior))
    if replay_method.segmentation is not None:
        segmented = _segment_event(
            replay_method, event, track_length, test=test, seed=shuffle_seed, rng=rng
        )
        segments, segment = segmented.segments, segmented.segment
        p_value, n_shuffles_used = segmented.p_value, segmented.n_shuffles_used
        if segment is None:
            # Without a segment the event is not replay: a verdict, not an error.
            return _no_verdict(
                replay_method.name,
                replay_method.criteria,
                "",
                p_value=p_value,
                segments=segments,
                template=template,
                n_shuffles_used=n_shuffles_used,
                tested_values=untested,
                tested_p_values=untested,
            )
        rows, quantity_test = segmented.rows, segmented.quantity_test
        values.update(segmented.values)
    rows = _kept_rows(replay_method, event, rows)
    posterior, times = event.posterior[rows], event.times[rows]
    counts = None if event.counts is None else event.counts[rows]

    options = _score_options(replay_method, score_seed)
    if replay_method.score is not None and nulls:
        tested = _tested_score(
            replay_method,
            event,
            rows,
            posterior,
            times,
            counts,
            options,
            rng,
        )
        if tested.undefined_null_score is not None:
            # The score is defined but a null left no shuffle to compare with.
            return _no_verdict(
                replay_method.name,
                replay_method.criteria,
                _UNDEFINED_QUANTITY if quantities else _UNDEFINED_NULL,
                score=tested.undefined_null_score,
                segments=segments,
                segment=segment,
                template=template,
                tested_values=untested,
                tested_p_values=untested,
            )
        score, p_value = tested.score, tested.p_value
        n_shuffles_used, z_scores = tested.n_shuffles_used, dict(tested.z_scores)
        if tested.posterior is not None:
            # Criteria are evaluated on the template with the largest score.
            assert tested.template is not None
            assert event.template_envs is not None
            template, posterior = tested.template, tested.posterior
            track_env = event.template_envs[template]
            track_length = _criteria_track_length(replay_method, track_env)
    elif replay_method.score is not None:
        score = _untested_score(
            replay_method,
            track_env,
            posterior,
            times,
            counts,
            options,
            rng,
        )

    # Whether the verdict reads the score: through the nulls or a criterion.
    uses_score = replay_method.score is not None and (
        bool(nulls) or any(c.quantity == "score" for c in replay_method.criteria)
    )
    if uses_score and not np.isfinite(score):
        # An undefined score (such as R² of a decoded position that does not
        # change) gives no verdict rather than a failed or passed criterion.
        return _no_verdict(
            replay_method.name,
            replay_method.criteria,
            _UNDEFINED_SCORE,
            segments=segments,
            segment=segment,
            template=template,
            tested_values=untested,
            tested_p_values=untested,
        )
    if quantities:
        quantity_test, p_value, n_shuffles_used = _with_quantity_test(
            replay_method,
            event,
            rows,
            quantity_test,
            shuffle_seed,
            p_value,
            n_shuffles_used,
        )
    return _Measured(
        score=score,
        p_value=p_value,
        n_shuffles_used=n_shuffles_used,
        z_scores=z_scores,
        segments=segments,
        segment=segment,
        template=template,
        track_env=track_env,
        track_length=track_length,
        posterior=posterior,
        times=times,
        counts=counts,
        values=values,
        quantity_test=quantity_test,
    )


class _TestedScore(NamedTuple):
    """The score's shuffle test on an event's tested rows.

    ``score`` is NaN when the event's score is undefined. With templates
    decoded separately, ``template`` and ``posterior`` are those of the
    template with the largest score, else None. ``undefined_null_score``
    is the score when it is defined but a null left no shuffle to compare
    with, else None.
    """

    score: float = np.nan
    p_value: float = np.nan
    n_shuffles_used: int | None = None
    z_scores: Mapping[str, float] = MappingProxyType({})
    template: str | None = None
    posterior: NDArray[np.float64] | None = None
    undefined_null_score: float | None = None


def _tested_score(
    replay_method: ReplayMethod,
    event: _Event,
    rows: NDArray[np.intp],
    posterior: NDArray[np.float64] | _Share,
    times: NDArray[np.float64],
    counts: NDArray[np.int64] | None,
    options: dict[str, Any],
    rng: np.random.Generator | int | None,
) -> _TestedScore:
    """Test the event's score against the method's nulls."""
    from neurospatial.replay.significance import (
        _UndefinedNullError,
        _UndefinedScoreError,
    )

    separate = (
        None
        if event.separate is None
        else {name: share[rows] for name, share in event.separate.items()}
    )
    try:
        result = _score_test(
            replay_method,
            event,
            separate if separate is not None else posterior,
            times,
            counts=counts,
            rows=rows,
            options=options,
            rng=rng,
        )
    except _UndefinedScoreError:
        return _TestedScore()  # The event's score is NaN: no verdict.
    except _UndefinedNullError as undefined:
        return _TestedScore(undefined_null_score=undefined.score)
    return _TestedScore(
        score=float(result.observed.score),
        p_value=_method_p_value(replay_method, result),
        n_shuffles_used=min(result.n_shuffles_used.values()),
        z_scores={name: float(test.z_score) for name, test in result.shuffles.items()},
        template=None if separate is None else result.template,
        posterior=None if separate is None else separate[result.template],
    )


def _test_seeds(
    rng: np.random.Generator | int | None, shared: bool
) -> tuple[np.random.Generator | int | None, int | None, int | None]:
    """The stream of the event's tests, and the shuffle and score seeds.

    With tested quantities (``shared``), the score's test and every
    quantity's test start from one seed, so they draw the same shuffles,
    and a sampled score gets its own seed; otherwise ``rng`` is used as it
    is and there are no seeds.
    """
    if not shared:
        return rng, None, None
    generator = np.random.default_rng(rng)
    shuffle_seed = int(generator.integers(2**63 - 1))
    score_seed = int(generator.integers(2**63 - 1))
    return shuffle_seed, shuffle_seed, score_seed


def _with_quantity_test(
    replay_method: ReplayMethod,
    event: _Event,
    rows: NDArray[np.intp],
    quantity_test: _QuantityTest | None,
    shuffle_seed: int | None,
    p_value: float,
    n_shuffles_used: int | None,
) -> tuple[_QuantityTest, float, int | None]:
    """The quantity test and the event's p-value and shuffle count with it.

    A segmentation that tests the quantities has already run their test;
    otherwise they are tested on ``rows``. Every test must reject: the
    p-value is the largest of the quantities' and the score's, NaN when
    one is NaN.
    """
    if quantity_test is None:
        assert shuffle_seed is not None
        quantity_test = _quantity_test(replay_method, event, rows, shuffle_seed)
    tests = [quantity_test.p_value] + ([] if replay_method.score is None else [p_value])
    used = [
        n for n in (quantity_test.n_shuffles_used, n_shuffles_used) if n is not None
    ]
    return quantity_test, float(np.max(tests)), min(used) if used else None


def _event_quantities(names: Sequence[str], measured: _Measured) -> dict[str, float]:
    """The value of each quantity in ``names`` on the measured event.

    The score, the event's template fraction and spike-count quantities,
    the tested segment's values, and :class:`TrajectoryMetrics` scalars of
    the tested rows, computed only when one is named.
    """
    from neurospatial.replay.criteria import _trajectory_metrics

    metrics = None
    values: dict[str, float] = {}
    for name in names:
        if name == "score":
            value = measured.score
        elif (
            name in measured.values  # noqa: PD011  # a dataclass field holding a mapping, not a DataFrame
        ):  # a dataclass field holding a mapping, not a DataFrame
            value = measured.values[  # noqa: PD011  # a dataclass field holding a mapping, not a DataFrame
                name
            ]  # a dataclass field holding a mapping, not a DataFrame
        elif name in _SEGMENT_QUANTITIES:
            assert measured.segments is not None
            assert measured.segment is not None
            value = float(
                getattr(measured.segments, _SEGMENT_QUANTITIES[name])[measured.segment]
            )
        else:
            if metrics is None:
                metrics, _ = _trajectory_metrics(
                    measured.track_env,
                    measured.posterior,
                    measured.times,
                    spike_counts=measured.counts,
                )
            value = float(getattr(metrics, name))
        values[name] = value
    return values


def _verdict(replay_method: ReplayMethod, measured: _Measured) -> ReplayDetectionResult:
    """The method's verdict on a measured event: its test and every criterion."""
    criteria = replay_method.criteria
    quantities = _event_quantities([c.quantity for c in criteria], measured)
    values = {c.label: quantities[c.quantity] for c in criteria}
    passes = {
        c.label: c.evaluate(values[c.label], measured.track_length) for c in criteria
    }
    p_value = measured.p_value
    significant = (
        bool(replay_method._passes_alpha(p_value, replay_method.alpha))
        if replay_method.nulls
        else True
    )
    # An undefined tested quantity leaves the event without a verdict.
    error = (
        _UNDEFINED_QUANTITY
        if replay_method.tested_quantities and np.isnan(p_value)
        else ""
    )
    quantity_test = measured.quantity_test
    return ReplayDetectionResult(
        method=replay_method.name,
        is_replay=significant and all(passes.values()),
        score=measured.score,
        p_value=p_value,
        criteria=dict.fromkeys(passes, False) if error else passes,
        values=values,
        segments=measured.segments,
        segment=measured.segment,
        template=measured.template,
        n_shuffles_used=measured.n_shuffles_used,
        tested_values={} if quantity_test is None else quantity_test.values,  # noqa: PD011  # a dataclass field holding a mapping, not a DataFrame
        tested_p_values={} if quantity_test is None else quantity_test.p_values,
        z_scores=measured.z_scores,
        error=error,
    )


def _criteria_track_length(replay_method: ReplayMethod, env: Environment) -> float:
    """The track length criteria are scaled by; NaN when none is relative to it."""
    if any(c.relative_to for c in replay_method.criteria):
        return _track_length(env, f"method {replay_method.name!r}")
    return np.nan


def _kept_rows(
    replay_method: ReplayMethod, event: _Event, rows: NDArray[np.intp]
) -> NDArray[np.intp]:
    """``rows`` without the time bins without spikes, for a method that drops them."""
    if replay_method.empty_time_bins != "drop":
        return rows
    assert event.counts is not None
    kept: NDArray[np.intp] = rows[event.counts[rows].sum(axis=1) > 0]
    return kept


def _score_options(replay_method: ReplayMethod, seed: int | None) -> dict[str, Any]:
    """The score's options, with ``seed`` given to a sampled score.

    A sampled score is given ``seed``, when there is one, so its test does
    not draw the seed from the shuffles' stream and draws the same shuffles
    as the tested quantities'.
    """
    from neurospatial.replay.significance import _takes_rng, _unwrap_partial

    options = dict(replay_method.score_options)
    if seed is not None and replay_method.score is not None:
        score, given = _unwrap_partial(replay_method.score, options)
        if _takes_rng(score) and "rng" not in given:
            options["rng"] = seed
    return options


def _decodes_again(replay_method: ReplayMethod) -> bool:
    """Whether a null of the method decodes the event's spike counts again."""
    return any(name in _DECODING_NULLS for name in replay_method.nulls)


def _null_inputs(
    replay_method: ReplayMethod,
    event: _Event,
    env: Environment | Mapping[str, Environment],
    spike_counts: NDArray[np.int64] | None,
) -> tuple[Environment | Mapping[str, Environment], dict[str, Any]]:
    """:func:`replay_significance`'s environment, nulls and the inputs they use.

    Only the nulls that decode again get the event's environments, rate
    maps, dt and template; the other nulls are tested on ``env``, the
    environment of the tested posterior. The spike counts also say which
    time bins have no spikes.
    """
    decodes = _decodes_again(replay_method)
    return event.env if decodes else env, {
        "nulls": replay_method.nulls,
        "null_options": replay_method.null_options,
        "spike_counts": spike_counts,
        "encoding_models": event.encoding_models if decodes else None,
        "dt": event.dt if decodes else None,
        "template": event.template if decodes else None,
        "pseudo_event_pool": event.pseudo_event_pool,
        "n_shuffles": replay_method.n_shuffles,
    }


def _score_test(
    replay_method: ReplayMethod,
    event: _Event,
    posterior: NDArray[np.float64] | _Share | dict[str, NDArray[np.float64]],
    times: NDArray[np.float64],
    *,
    counts: NDArray[np.int64] | None,
    rows: NDArray[np.intp],
    options: dict[str, Any],
    rng: np.random.Generator | int | None,
) -> Any:
    """The score of the tested rows against the method's nulls.

    ``posterior`` is a mapping for templates decoded separately, which are
    tested on their own environments.
    """
    from neurospatial.replay.significance import replay_significance

    assert replay_method.score is not None
    zeroes = replay_method.empty_time_bins == "zero"
    separate = isinstance(posterior, dict)
    env, inputs = _null_inputs(
        replay_method,
        event,
        event.env if separate else event.track_env,
        counts,
    )
    return replay_significance(
        env,
        cast("Any", posterior),  # a _Share, read as replay_significance reads it
        times,
        score=replay_method.score,
        score_options=options,
        prior=_prior_rows(event.prior, rows, len(event.posterior)),
        alternative=replay_method.alternative,
        use_absolute=replay_method.use_absolute,
        empty_time_bins="zero" if zeroes else "keep",
        rng=rng,
        **inputs,
    )


def _untested_score(
    replay_method: ReplayMethod,
    track_env: Environment,
    posterior: NDArray[np.float64] | _Share,
    times: NDArray[np.float64],
    counts: NDArray[np.int64] | None,
    options: dict[str, Any],
    rng: np.random.Generator | int | None,
) -> float:
    """The score of the tested rows, for a method without a shuffle test.

    A template's share is read as :func:`replay_significance` reads it.
    """
    from neurospatial.replay.significance import _read_share, _score_inputs

    assert replay_method.score is not None
    score, options, scored, reads = _score_inputs(
        replay_method.score,
        options,
        posterior,
        counts,
        replay_method.empty_time_bins,
        rng,
    )
    return float(score(track_env, _read_share(scored, reads), times, **options).score)


class _Segmented(NamedTuple):
    """The event's segments, the tested one and its rows (see :func:`_segment_event`)."""

    segments: ReplaySegmentsResult
    segment: int | None
    rows: NDArray[np.intp]
    p_value: float
    n_shuffles_used: int | None
    quantity_test: _QuantityTest | None
    values: dict[str, float]


def _segment_event(
    replay_method: ReplayMethod,
    event: _Event,
    track_length: float,
    *,
    test: bool,
    seed: int | None,
    rng: np.random.Generator | int | None,
) -> _Segmented:
    """Cut the event into segments and choose the segment the method tests.

    With ``test``, a method without a score or tested quantities tests the
    segment's detection against its nulls, and one with tested quantities
    and ``choose="any"`` tests the segments that meet the ``segment_*``
    criteria from the longest down, choosing the first significant one,
    else the longest. Its rows are those ``segmentation.rows`` tests.
    """
    from neurospatial.replay.segments import replay_segments

    segmentation = replay_method.segmentation
    assert segmentation is not None
    # A method that segments keeps time bins without spikes as invalid rows,
    # so no jump is measured across them; it drops them from the segment.
    valid = _valid_rows(replay_method, event.counts, event.valid_time_bins)
    segment_options = segmentation.resolved_options(
        event.track_env,
        n_decoded_bins=_decoded_bins(
            event.track_env, None if event.template is None else event.joint
        )
        if "chance" in segmentation.relative_to.values()
        else None,
    )
    p_value, n_shuffles_used = np.nan, None
    quantities = test and bool(replay_method.tested_quantities)
    if test and replay_method.score is None and replay_method.nulls and not quantities:
        # The segment-detection test (Igata et al. 2021).
        if event.valid_time_bins is not None and any(
            name in _ROW_MOVING_NULLS for name in replay_method.nulls
        ):
            raise ValueError(
                _format_error(
                    f"{_OPERATION}: valid_time_bins cannot be used with the "
                    f"nulls of method {replay_method.name!r}.",
                    why="those nulls move or change the time bins, so the "
                    "event's valid time bins do not apply to its shuffles",
                    fix="leave out valid_time_bins, or use nulls that keep "
                    "the time bins in place",
                )
            )
        p_value, n_shuffles_used = _segment_detection_p_value(
            replay_method,
            event,
            segment_options=segment_options,
            valid=valid,
            track_length=track_length,
            rng=rng,
        )
    segments = replay_segments(
        event.track_env,
        cast("Any", event.posterior),  # rows, or a _Share
        event.times,
        valid_time_bins=valid,
        **segment_options,
    )
    segment = _tested_segment(replay_method, segments, track_length)
    quantity_test = None
    if segment is not None and quantities and segmentation.choose == "any":
        assert seed is not None
        segment, quantity_test = _first_significant_segment(
            replay_method, event, segments, segment, track_length, seed
        )
    values: dict[str, float] = {}
    if segment is None:
        rows = np.empty(0, dtype=np.intp)
    else:
        rows = _segment_rows(segmentation, segments, segment)
        if event.joint is not None and not event.summed:
            span = segments.rows(segment)
            on_trajectory = segments.trajectory_time_bins[span]
            masses = {
                name: float(np.sum(event.joint.joint(name)[span][on_trajectory]))
                for name in event.joint.template_names
            }
            assert event.template is not None
            values["segment_template_fraction"] = masses[event.template] / sum(
                masses.values()
            )
    return _Segmented(
        segments, segment, rows, p_value, n_shuffles_used, quantity_test, values
    )


def _first_significant_segment(
    replay_method: ReplayMethod,
    event: _Event,
    segments: ReplaySegmentsResult,
    segment: int,
    track_length: float,
    seed: int,
) -> tuple[int, _QuantityTest | None]:
    """The first segment, longest first, whose tested quantities are significant.

    Only segments that meet the ``segment_*`` criteria are tested; without
    a significant one, the longest of them, and ``segment`` without any.
    """
    segmentation = replay_method.segmentation
    assert segmentation is not None
    passing = np.flatnonzero(_segment_passes(replay_method, segments, track_length))
    order = passing[np.argsort(-segments.time_bin_counts[passing], kind="stable")]
    quantity_test = None
    for candidate in order:
        candidate_rows = _kept_rows(
            replay_method, event, _segment_rows(segmentation, segments, int(candidate))
        )
        found = _quantity_test(replay_method, event, candidate_rows, seed)
        significant = replay_method._passes_alpha(found.p_value, replay_method.alpha)
        if quantity_test is None or significant:
            segment, quantity_test = int(candidate), found
        if significant:
            break
    return segment, quantity_test


def _smallest_p_template(
    env: Environment | Mapping[str, Environment],
    posterior: JointDecodingResult | Mapping[str, NDArray[np.float64]],
    times: NDArray[np.float64],
    *,
    replay_method: ReplayMethod,
    spike_counts: NDArray[np.int64] | None,
    encoding_models: Any,
    dt: float | None,
    prior: Any,
    pseudo_event_pool: NDArray[np.float64] | None,
    valid_time_bins: NDArray[np.bool_] | None,
    rng: np.random.Generator | int | None,
) -> ReplayDetectionResult:
    """Test every template and report the one with the smallest p-value.

    Each template is tested as :func:`detect_replay` with ``template=``
    would (a joint decode's share), or on its own posterior and rate maps
    (templates decoded separately), with its own random stream. The first
    template in the decode's order wins a tie; templates without a p-value
    come last.
    """
    from neurospatial.decoding import JointDecodingResult
    from neurospatial.replay.significance import _separate_inputs, _template_streams

    # Per template: environment, posterior, rate maps, prior and template=.
    tests: dict[str, tuple[Any, Any, Any, Any, str | None]]
    if isinstance(posterior, JointDecodingResult):
        tests = {
            name: (env, posterior, encoding_models, prior, name)
            for name in posterior.template_names
        }
    else:
        names, envs, models, priors = _separate_inputs(
            env, posterior, encoding_models, prior, _OPERATION
        )
        tests = {
            name: (
                envs[name],
                np.asarray(posterior[name], dtype=np.float64),
                models[name],
                priors[name],
                None,
            )
            for name in names
        }
    streams = _template_streams(rng, list(tests))
    results = []
    for name, (template_env, tested, models_, prior_, share) in tests.items():
        result = detect_replay(
            template_env,
            tested,
            times,
            replay_method=replay_method,
            spike_counts=spike_counts,
            encoding_models=models_,
            dt=dt,
            prior=prior_,
            template=share,
            pseudo_event_pool=pseudo_event_pool,
            valid_time_bins=valid_time_bins,
            rng=streams[name],
        )
        results.append(dataclasses.replace(result, template=name))
    return min(
        results,
        key=lambda result: (
            bool(np.isnan(result.p_value)),
            0.0 if np.isnan(result.p_value) else result.p_value,
        ),
    )


def _prior_rows(prior: Any, rows: NDArray[np.intp], n_time_bins: int) -> Any:
    """A per-time-bin prior cut to the event's tested ``rows``.

    A prior with one row per time bin, ``(n_time_bins, n_bins)`` or a
    mapping of them for a joint decode, is cut like the posterior and the
    counts; a stationary prior is returned as it is.
    """
    if prior is None:
        return None
    if isinstance(prior, Mapping):
        return {
            name: _prior_rows(weights, rows, n_time_bins)
            for name, weights in prior.items()
        }
    values = np.asarray(prior)
    if values.ndim == 2 and len(values) == n_time_bins:
        return values[rows]
    return prior


def _track_length(env: Environment, operation: str) -> float:
    """Summed length of the track's bins, as TrajectoryMetrics.track_length."""
    from neurospatial.environment import _require_track_extents

    starts, stops = _require_track_extents(
        env, operation, alternative="or give thresholds in environment units"
    )
    return float(np.sum(stops - starts))


def _decoded_bins(track_env: Environment, joint: JointDecodingResult | None) -> int:
    """Bins of every template decoded together, for thresholds over chance."""
    if joint is not None:
        return sum(result.env.n_bins for result in joint.conditional.values())
    return track_env.n_bins


def _valid_rows(
    replay_method: ReplayMethod,
    counts: NDArray[np.int64] | None,
    valid_time_bins: NDArray[np.bool_] | None,
) -> NDArray[np.bool_] | None:
    """The caller's checked valid time bins, the active-cell rule and empty bins."""
    assert replay_method.segmentation is not None
    valid = valid_time_bins
    cells = replay_method.segmentation.min_active_cells_per_time_bin
    if cells is not None:
        assert counts is not None
        active = np.sum(counts > 0, axis=1) >= cells
        valid = active if valid is None else valid & active
    if replay_method.empty_time_bins != "keep":
        assert counts is not None
        spiking = counts.sum(axis=1) > 0
        valid = spiking if valid is None else valid & spiking
    return valid


def _segment_passes(
    replay_method: ReplayMethod,
    segments: ReplaySegmentsResult,
    track_length: float,
) -> NDArray[np.bool_]:
    """Whether each segment meets every ``segment_*`` criterion."""
    ok = np.ones(segments.n_segments, dtype=bool)
    for criterion in replay_method.criteria:
        if criterion.quantity in _SEGMENT_QUANTITIES:
            values = getattr(segments, _SEGMENT_QUANTITIES[criterion.quantity])
            ok &= criterion._passes(values, track_length)
    return ok


def _tested_segment(
    replay_method: ReplayMethod,
    segments: ReplaySegmentsResult,
    track_length: float,
) -> int | None:
    """Index of the segment the method tests; None without segments."""
    assert replay_method.segmentation is not None
    if segments.longest is None or replay_method.segmentation.choose == "longest":
        return segments.longest
    passing = np.flatnonzero(_segment_passes(replay_method, segments, track_length))
    if passing.size == 0:
        return segments.longest
    return int(passing[np.argmax(segments.time_bin_counts[passing])])


def _segment_detected(
    env: Environment,
    posterior: NDArray[np.float64] | _Share,
    times: NDArray[np.float64],
    *,
    replay_method: ReplayMethod,
    segment_options: dict[str, Any],
    valid: NDArray[np.bool_] | None,
    track_length: float,
) -> SimpleNamespace:
    """Score 1.0 when the event has a segment meeting the segment criteria."""
    from neurospatial.replay.segments import replay_segments

    segments = replay_segments(
        env, cast("Any", posterior), times, valid_time_bins=valid, **segment_options
    )
    segment = _tested_segment(replay_method, segments, track_length)
    detected = (
        segment is not None
        and _segment_passes(replay_method, segments, track_length)[segment]
    )
    return SimpleNamespace(score=float(detected))


def _segment_detection_p_value(
    replay_method: ReplayMethod,
    event: _Event,
    *,
    segment_options: dict[str, Any],
    valid: NDArray[np.bool_] | None,
    track_length: float,
    rng: np.random.Generator | int | None,
) -> tuple[float, int | None]:
    """Share of shuffles that also have a segment meeting the criteria.

    Without such a segment in the event, every shuffle is at least as
    extreme and the p-value is 1, so no shuffle is drawn. Also returns the
    shuffles the p-value counts, the smallest over the nulls (None when no
    shuffle is drawn).
    """
    from neurospatial.replay.significance import _nulls_to_run, replay_significance

    env, inputs = _null_inputs(replay_method, event, event.track_env, event.counts)
    # Refuse missing null inputs whether or not the event has a segment.
    _nulls_to_run(
        inputs["nulls"],
        inputs["spike_counts"],
        inputs["encoding_models"],
        inputs["dt"],
        inputs["pseudo_event_pool"],
    )
    options: dict[str, Any] = {
        "replay_method": replay_method,
        "segment_options": segment_options,
        "valid": valid,
        "track_length": track_length,
    }
    if not _segment_detected(
        event.track_env, event.posterior, event.times, **options
    ).score:
        return 1.0, None
    result = replay_significance(
        env,
        cast("Any", event.posterior),  # rows, or a _Share
        event.times,
        score=_segment_detected,
        score_options=options,
        prior=event.prior,
        alternative="greater",
        rng=rng,
        **inputs,
    )
    return _method_p_value(replay_method, result), min(result.n_shuffles_used.values())


def _segment_rows(
    segmentation: ReplaySegmentation, segments: ReplaySegmentsResult, segment: int
) -> NDArray[np.intp]:
    """The event rows of a segment that its test uses (``segmentation.rows``)."""
    rows = segments.rows(segment)
    tested_rows = np.arange(rows.start, rows.stop)
    if segmentation.rows == "trajectory":
        tested_rows = tested_rows[segments.trajectory_time_bins[rows]]
    return tested_rows


def _trajectory_quantity(
    env: Environment,
    posterior: NDArray[np.float64] | _Share,
    times: NDArray[np.float64],
    *,
    quantity: str,
) -> SimpleNamespace:
    """One scalar of :func:`trajectory_metrics`, as a score to test.

    A template's share of a joint decode is read as the criteria and
    :func:`trajectory_metrics` read it: positions given the template, peak
    probabilities from the share.
    """
    from neurospatial.replay.criteria import _trajectory_metrics

    metrics, _ = _trajectory_metrics(env, posterior, times)
    return SimpleNamespace(score=float(getattr(metrics, quantity)))


@dataclass(frozen=True)
class _QuantityTest:
    """A method's tested quantities on one event's rows, against its nulls."""

    values: dict[str, float]
    p_values: dict[str, float]
    n_shuffles_used: int | None

    @property
    def p_value(self) -> float:
        """The largest p-value over the quantities; NaN when one is NaN."""
        return float(np.max(list(self.p_values.values())))


def _quantity_test(
    replay_method: ReplayMethod,
    event: _Event,
    rows: NDArray[np.intp],
    seed: int,
) -> _QuantityTest:
    """Test each of the method's ``tested_quantities`` on the event's ``rows``.

    Each quantity is tested with :func:`replay_significance` from ``seed``,
    so every quantity, and the score's test from the same seed, sees the
    same shuffles. A quantity undefined on the event (such as the mean jump
    of one time bin), or on every shuffle of a null, has a NaN p-value.
    """
    from neurospatial.replay.significance import (
        _UndefinedNullError,
        _UndefinedScoreError,
        replay_significance,
    )

    env, inputs = _null_inputs(
        replay_method,
        event,
        event.track_env,
        None if event.counts is None else event.counts[rows],
    )
    prior = _prior_rows(event.prior, rows, len(event.posterior))
    posterior, times = event.posterior[rows], event.times[rows]
    values: dict[str, float] = {}
    p_values: dict[str, float] = {}
    used = []
    for quantity, tail in replay_method.tested_quantities.items():
        try:
            result = replay_significance(
                env,
                cast("Any", posterior),  # rows, or a _Share
                times,
                score=_trajectory_quantity,
                score_options={"quantity": quantity},
                prior=prior,
                alternative=tail,
                use_absolute=False,
                rng=seed,
                **inputs,
            )
        except _UndefinedScoreError:  # noqa: PERF203  # an undefined quantity test becomes NaN
            values[quantity], p_values[quantity] = np.nan, np.nan
        except _UndefinedNullError as error:
            values[quantity], p_values[quantity] = error.score, np.nan
        else:
            values[quantity] = float(result.observed.score)
            p_values[quantity] = _method_p_value(replay_method, result)
            used.append(min(result.n_shuffles_used.values()))
    return _QuantityTest(values, p_values, min(used) if used else None)


@keyword_hint()
@reads_pynapple_samples
def detect_rank_order_replay(
    env: Environment | Mapping[str, Environment],
    spike_times: Any,
    interval: tuple[float, float] | NDArray[np.float64],
    encoding_models: Any,
    *,
    rank_order_method: RankOrderMethod,
    template: str | None = None,
    rng: np.random.Generator | int | None = None,
) -> ReplayDetectionResult:
    """Apply one published rank-order method to one candidate event.

    Parameters
    ----------
    env : Environment or Mapping[str, Environment]
        The environment of the rate maps: a 1-D environment or a linearized
        track; or one environment per template.
    spike_times : array, sequence of arrays, or spike group
        Spike times in seconds, one train per cell, in the order of the rows
        of ``encoding_models``.
    interval : (start, stop) or one-row IntervalSet
        The candidate event, in seconds.
    encoding_models : array of shape (n_cells, n_bins), SpatialRatesResult, or Mapping
        Each cell's rate map on ``env``, in Hz; or a mapping of such rate
        maps, one per template (such as each running direction), with the
        cells in the same order.
    rank_order_method : RankOrderMethod
        The method, for example
        ``neurospatial.replay.methods.DIBA_BUZSAKI_2007``.
    template : str or None
        With a mapping of rate maps, the template to test; None lets the
        method's ``template_choice`` choose.
    rng : np.random.Generator, int, or None
        Random number generator or seed for the cell-order permutations.

    Returns
    -------
    ReplayDetectionResult
        The verdict, the rank-order correlation as ``score``, its p-value,
        the active-cell criteria and, with several templates, the tested
        ``template``. An event with too few active template cells, or with
        all field positions or firing times equal, has a NaN score and no
        verdict: it is not replay, its criteria are False and ``error``
        says why.

    Raises
    ------
    ValueError
        If a mapping of rate maps is given without ``template=`` to a method
        without a ``template_choice``, or ``template`` is not one of its
        keys; or for inputs
        :func:`~neurospatial.replay.rank_order_correlation` refuses.

    See Also
    --------
    neurospatial.replay.rank_order_correlation : The correlation.
    neurospatial.replay.rank_order_significance : The permutation test.
    compare_replay_methods : Several methods, rank-order and decoded, on
        several events.

    Examples
    --------
    Eight cells fire in reverse field order within 80 ms:

    >>> import numpy as np
    >>> from neurospatial import Environment
    >>> from neurospatial.replay import detect_rank_order_replay
    >>> from neurospatial.replay.methods import DIBA_BUZSAKI_2007
    >>> env = Environment.linear_track(
    ...     endpoints=[[0.0, 0.0], [120.0, 0.0]], bin_size=10.0, units="cm"
    ... )
    >>> x = env.bin_centers[:, 0]
    >>> rates = 20.0 * np.exp(
    ...     -0.5 * ((x - np.linspace(10.0, 110.0, 8)[:, None]) / 8.0) ** 2
    ... )
    >>> spikes = [np.array([1.07 - 0.01 * i]) for i in range(8)]
    >>> result = detect_rank_order_replay(
    ...     env, spikes, (1.0, 1.1), rates, rank_order_method=DIBA_BUZSAKI_2007, rng=0
    ... )
    >>> result.is_replay, result.score
    (True, -1.0)
    """
    method = rank_order_method
    if method.test == "pooled_ssi":
        raise ValueError(
            _format_error(
                f"detect_rank_order_replay(): method {method.name!r} compares "
                "each event with the shuffles of every event in its epoch.",
                why="its threshold is a quantile of shuffles pooled over the "
                "epoch's events, which one event cannot give",
                fix="pass the epoch's events to compare_replay_methods",
            )
        )
    from neurospatial.replay.rank_order import _template_items, _template_rngs

    items = _template_items(
        env,
        encoding_models,
        template,
        "detect_rank_order_replay()",
        single_template_method=method.name if method.template_choice is None else None,
    )
    streams = _template_rngs(rng, [name for name, _, _ in items])
    measured = [
        _rank_order_measured(
            template_env, spike_times, interval, models, method, template=name
        )
        for name, template_env, models in items
    ]
    # The template is chosen without p-values (criteria, active cells, |rho|),
    # so only the chosen one is tested, from its own stream.
    candidates = [event for event in measured if all(event.passes.values())]

    def strength(event: _RankOrderMeasured) -> tuple[float, float]:
        cells = event.values[method.criteria[0].label]  # noqa: PD011  # a dict, not a DataFrame
        return cells, abs(event.score) if np.isfinite(event.score) else -1.0

    chosen = max(candidates or measured, key=strength)
    return _rank_order_verdict(chosen, method, streams[measured.index(chosen)])


@dataclass(frozen=True, eq=False)
class _RankOrderMeasured:
    """One template's rank-order correlation and criteria, before its test."""

    template: str | None
    pairs: Any
    score: float
    passes: dict[str, bool]
    values: dict[str, float]
    error: str


def _rank_order_measured(
    env: Environment,
    spike_times: Any,
    interval: Any,
    encoding_models: Any,
    method: RankOrderMethod,
    *,
    template: str | None,
) -> _RankOrderMeasured:
    """One template's rank-order correlation and criteria."""
    from neurospatial.replay.rank_order import _event_pairs, _result, _template_fields

    operation = "detect_rank_order_replay()"
    rates, positions = _template_fields(
        env, encoding_models, method.field_order, method.min_peak_rate, operation
    )
    pairs = _event_pairs(
        env,
        spike_times,
        interval,
        rates,
        spike_statistic=method.spike_statistic,
        field_order=method.field_order,
        min_active_cells=method.min_active_cells,
        operation=operation,
    )
    observed = _result(
        pairs, method.spike_statistic, method.field_order, analytic_p_value=False
    )
    score = float(observed.score)
    n_templates = int(np.isfinite(positions).sum())
    event_values = {
        "n_active_cells": float(observed.n_active_cells),
        "active_fraction": observed.n_active_cells / max(n_templates, 1),
    }
    error = (
        ""
        if np.isfinite(score)
        else "rank-order correlation undefined: too few active template cells, "
        "or no variation in their order"
    )
    passes: dict[str, bool] = {}
    values: dict[str, float] = {}
    for criterion in method.criteria:
        values[criterion.label] = event_values[criterion.quantity]
        passes[criterion.label] = not error and criterion.evaluate(
            event_values[criterion.quantity], np.nan
        )
    return _RankOrderMeasured(template, pairs, score, passes, values, error)


def _rank_order_verdict(
    event: _RankOrderMeasured, method: RankOrderMethod, rng: np.random.Generator
) -> ReplayDetectionResult:
    """One template's rank-order verdict: its measures and their test."""
    from scipy import stats

    from neurospatial.replay.rank_order import _cell_order_test

    score = event.score
    p_value = np.nan
    n_shuffles_used = None
    z_scores: dict[str, float] = {}
    if np.isfinite(score):
        if method.test == "t_distribution":
            n = event.pairs.times.size
            if abs(score) >= 1.0:
                p_value = 0.0
            else:
                t = score * np.sqrt((n - 2) / (1.0 - score**2))
                p_value = float(2.0 * stats.t.sf(abs(t), n - 2))
        else:
            test = _cell_order_test(
                event.pairs, score, method.n_shuffles, method.alternative, rng
            )
            n_shuffles_used = test.n_shuffles_used
            p_value = _counted_p_value(test, method.p_count, method.p_ties)
            z_scores["cell_order"] = test.z_score
    return ReplayDetectionResult(
        method=method.name,
        is_replay=bool(method._passes_alpha(p_value, method.alpha))
        and all(event.passes.values()),
        score=score,
        p_value=p_value,
        criteria=event.passes,
        values=event.values,
        template=event.template,
        n_shuffles_used=n_shuffles_used,
        z_scores=z_scores,
        error=event.error,
    )


def _pooled_ssi_verdicts(
    method: RankOrderMethod,
    env: Environment | Mapping[str, Environment],
    spike_times: Any,
    intervals: list[tuple[float, float]],
    encoding_models: Any,
    template: str | None,
    streams: list[np.random.Generator],
) -> list[ReplayDetectionResult]:
    """Each event's verdict under the epoch-pooled SSI test (Chenani 2019)."""
    from neurospatial._spikes import as_spike_trains
    from neurospatial.replay.rank_order import (
        _pooled_spikes,
        _require_same_cells,
        _spearman_rows,
        _spikes_by_window,
        _template_fields,
        _template_items,
    )

    operation = "compare_replay_methods()"
    items = _template_items(env, encoding_models, template, operation)
    names = [name for name, _, _ in items]
    fields = np.vstack(
        [
            _template_fields(
                template_env,
                models,
                method.field_order,
                method.min_peak_rate,
                operation,
            )[1]
            for _, template_env, models in items
        ]
    )  # (n_templates, n_cells)
    trains = as_spike_trains(spike_times)
    _require_same_cells(len(trains), fields.shape[1], operation)
    template_cell = np.isfinite(fields).any(axis=0)

    def ssi(field: NDArray[np.float64], times: NDArray[np.float64]) -> Any:
        """SSI of each row of ``times`` against the cells with a field."""
        known = np.isfinite(field)
        n = int(known.sum())
        if n < 2:
            return np.full(times.shape[0], np.nan)
        rho = _spearman_rows(times[:, known], field[known])
        # testsession.m rounds rho to 1e-5 before scaling it.
        return np.round(rho, 5) * np.sqrt(n - 1)

    observed: list[tuple[int, NDArray[np.float64]] | None] = []
    surrogates: list[NDArray[np.float64]] = []
    for in_event, stream in zip(
        _spikes_by_window(trains, intervals), streams, strict=True
    ):
        active = np.flatnonzero(
            np.array([spikes.size > 0 for spikes in in_event]) & template_cell
        )
        if active.size < method.min_active_cells:
            observed.append(None)
            continue
        times = _pooled_spikes(in_event, active, method.spike_statistic)[0]
        order = np.argsort(stream.random((method.n_shuffles, active.size)), axis=1)
        event_scores = np.vstack(
            [ssi(field[active], times[None, :]) for field in fields]
        )
        shuffled = np.vstack([ssi(field[active], times[order]) for field in fields])
        observed.append((active.size, event_scores[:, 0]))
        # fmax skips a template without two shared cells, without warnings.
        surrogates.append(np.fmax.reduce(shuffled, axis=0))
    pooled = np.concatenate(surrogates) if surrogates else np.empty(0)
    pooled = pooled[np.isfinite(pooled)]
    threshold, no_threshold = _pooled_ssi_threshold(pooled, method.alpha)
    n_events = len(surrogates)
    if method.min_epoch_events is not None and n_events < method.min_epoch_events:
        threshold_error = (
            f"the epoch has {n_events} events with at least "
            f"{method.min_active_cells} active cells, fewer than "
            f"{method.min_epoch_events}"
        )
    else:
        threshold_error = "" if np.isfinite(threshold) else no_threshold
    return [
        _no_verdict(
            method.name,
            method.criteria,
            f"fewer than {method.min_active_cells} active template cells",
        )
        if entry is None
        else _pooled_ssi_verdict(
            method, *entry, names, pooled, threshold, threshold_error
        )
        for entry in observed
    ]


def _pooled_ssi_threshold(
    pooled: NDArray[np.float64], alpha: float
) -> tuple[float, str]:
    """The SSI threshold of the epoch's pooled shuffles, or NaN and why not.

    The threshold is the first point of testsession.m's grid
    ``b0 = -4:.01:4`` where the shuffles' CDF exceeds ``1 - alpha``.
    """
    if not pooled.size:
        return np.nan, "the epoch has no shuffle with an SSI to set the threshold"
    grid = np.arange(-400, 401) / 100.0  # testsession.m: b0 = -4:.01:4
    cdf = np.searchsorted(np.sort(pooled), grid, side="right") / pooled.size
    above = np.flatnonzero(cdf > 1.0 - alpha)
    if not above.size:
        return np.nan, (
            f"the 1 - alpha quantile of the epoch's {pooled.size} shuffled "
            "SSIs is above 4, the end of the threshold grid (testsession.m "
            "b0 = -4:.01:4); use a larger alpha"
        )
    return float(grid[above[0]]), ""


def _pooled_ssi_verdict(
    method: RankOrderMethod,
    n_active: int,
    scores: NDArray[np.float64],
    names: list[str | None],
    pooled: NDArray[np.float64],
    threshold: float,
    threshold_error: str,
) -> ReplayDetectionResult:
    """One event's verdict: its largest SSI over templates against the threshold.

    ``threshold_error`` says why the epoch has no usable threshold (too few
    events, or no threshold on the grid), or is empty.
    """
    label = method.criteria[0].label
    finite = np.isfinite(scores)
    if not finite.any():
        return ReplayDetectionResult(
            method=method.name,
            is_replay=False,
            score=np.nan,
            p_value=np.nan,
            criteria={label: False},
            values={label: float(n_active)},
            template=None,
            n_shuffles_used=None,
            error="rank-order correlation undefined: no variation in the active "
            "cells' order",
        )
    best = int(np.nanargmax(scores))
    score = float(scores[best])
    # An empty pool gives 1, as (0 + 1) / (0 + 1).
    p_value = float(_tail_p_values(np.sum(pooled >= score), 0, pooled.size, "greater"))
    return ReplayDetectionResult(
        method=method.name,
        is_replay=bool(not threshold_error and score > threshold),
        score=score,
        p_value=p_value,
        criteria={label: not threshold_error},
        values={label: float(n_active)},
        template=names[best],
        n_shuffles_used=int(pooled.size),
        error=threshold_error,
    )


class _CompareNeeds(NamedTuple):
    """Inputs :func:`compare_replay_methods` needs for a kind of method."""

    kind: str
    inputs: tuple[str, ...]
    why: str
    fix: str
    # Whether each event must be one decode on one environment.
    one_environment: bool = False
    # Whether the methods draw from the pool of every event's posterior rows.
    pool: bool = False


# Methods with a pseudo-event or weighted column-cycle null; the pool is
# built from the events themselves.
_POOL_NEEDS = _CompareNeeds("pseudo-event", (), why="", fix="", pool=True)
_SPIKE_ORDER_NEEDS = _CompareNeeds(
    "spike-order",
    ("spike_times", "encoding_models", "dt"),
    why="they score each cell's spikes in the event against its field, over "
    "the event's decoding windows of width dt",
    fix="pass the session's spike_times, the rate maps as encoding_models and "
    "the decoding window dt",
)


@dataclass(frozen=True, eq=False)
class _CompareEvent:
    """One event and the session's inputs, as each method's ``_compare`` reads them.

    ``window`` is the event's spike window (None without ``dt``) and
    ``pooled`` its pooled-SSI verdicts by method name, scored on the whole
    epoch.
    """

    env: Environment | Mapping[str, Environment]
    event: DecodingResult | JointDecodingResult | Mapping[str, DecodingResult]
    times: NDArray[np.float64]
    window: tuple[float, float] | None
    spike_counts: NDArray[np.int64] | None
    valid_time_bins: NDArray[np.bool_] | None
    spike_times: Any
    encoding_models: Any
    dt: float | None
    prior: Any
    template: str | None
    arms: Mapping[str, NDArray[np.intp]] | None
    template_bias: NDArray[np.float64] | None
    pool: NDArray[np.float64] | None
    pooled: Mapping[str, ReplayDetectionResult]

    def template_for(self, template_choice: str | None, *, several: bool) -> str | None:
        """``template``, or None for a method that chooses among ``several``."""
        return None if several and template_choice is not None else self.template


def _spike_window(times: NDArray[np.float64], dt: float) -> tuple[float, float]:
    """The spikes of an event decoded at ``times`` with windows of width ``dt``."""
    return float(times[0]) - dt / 2, float(times[-1]) + dt / 2


@keyword_hint()
@reads_pynapple_samples
def compare_replay_methods(
    env: Environment | Mapping[str, Environment],
    events: Sequence[
        DecodingResult | JointDecodingResult | Mapping[str, DecodingResult]
    ],
    *,
    replay_methods: Sequence[_AnyReplayMethod],
    spike_counts: Sequence[NDArray[np.int64]] | None = None,
    encoding_models: Any = None,
    dt: float | None = None,
    prior: Any = None,
    template: str | None = None,
    valid_time_bins: Sequence[NDArray[np.bool_]] | None = None,
    spike_times: Any = None,
    arms: Mapping[str, NDArray[np.intp]] | None = None,
    template_bias: NDArray[np.float64] | None = None,
    rng: np.random.Generator | int | None = None,
) -> pd.DataFrame:
    """Apply several published replay methods to several decoded events.

    Parameters
    ----------
    env : Environment or Mapping[str, Environment]
        The environment the events were decoded on, or the mapping of
        environments of a joint decode (see :func:`detect_replay`).
    events : sequence of DecodingResult, JointDecodingResult or Mapping
        The decoded candidate events, each with ``times``: a decode on one
        set of rate maps, a joint decode over several templates, or, for
        methods with ``template_choice="smallest_p"`` or ``"max_score"``,
        the templates decoded separately, as a mapping of template name to
        :class:`~neurospatial.decoding.DecodingResult` with the same times
        (see :func:`detect_replay`).
    replay_methods : sequence of ReplayMethod, RankOrderMethod, PairwiseOrderMethod, ArmReplayMethod, TemplateMatchMethod or BiasSequenceMethod
        The methods to compare. An arm method classifies each event's
        posterior as a single-arm or joint-arm replay on ``arms`` (see
        :func:`~neurospatial.replay.detect_arm_replay`). A rank-order method scores each event's
        spikes over the event's decoding windows, from the first window's
        start to the last window's end (``times[0] - dt / 2`` to
        ``times[-1] + dt / 2``), against ``encoding_models``: with a mapping
        of rate maps, the one named by ``template``, or the one its
        ``template_choice`` picks. A method with ``test="pooled_ssi"``
        treats the events as one epoch (pass one epoch per call) and scores
        every template unless ``template`` names one. A pairwise-order
        method (:class:`~neurospatial.replay.PairwiseOrderMethod`) scores
        the spikes over the same window, on every template of a mapping of
        rate maps in each of its directions, and reports the test with the
        smallest p-value; it ignores ``template``.
        A :class:`~neurospatial.replay.TemplateMatchMethod` scores the same
        window's spikes as a rank-order method does (see
        :func:`~neurospatial.replay.detect_template_match_replay`). A
        :class:`~neurospatial.replay.BiasSequenceMethod` compares the same
        window's skew-bias matrix with ``template_bias`` (see
        :func:`~neurospatial.replay.detect_bias_sequence_replay`).
    spike_counts : sequence of arrays or None
        Each event's spike counts, shape (n_time_bins, n_cells), for methods
        that need them (see :func:`detect_replay`).
    encoding_models, dt, prior, template
        The decoding inputs, for the nulls that decode again (see
        :func:`detect_replay`). For joint decodes, ``template`` is the
        template tested by methods without a ``template_choice``; methods
        with one choose the template of each event themselves. For
        separately decoded templates, ``encoding_models`` is a mapping keyed
        like each event.
    valid_time_bins : sequence of arrays or None
        Each event's valid time bins, one boolean per time bin, used by
        methods with a segmentation and ignored by the others (see
        :func:`detect_replay`).
    spike_times : array, sequence of arrays, or spike group, optional
        The session's spike times, one train per row of
        ``encoding_models``, for rank-order, pairwise-order,
        template-matching and bias-sequence methods.
    arms : Mapping[str, NDArray[np.intp]] or None
        Each arm's bins from the junction outward, for arm methods.
    template_bias : NDArray[np.float64] or None
        The template's skew-bias matrix, shape (n_cells, n_cells), for
        bias-sequence methods, such as
        :func:`~neurospatial.replay.mean_pairwise_bias` of the task's theta
        cycles, with the cells in the order of ``spike_times``.
    rng : numpy.random.Generator, int, or None
        Random number generator or seed for the shuffles, read as
        ``np.random.default_rng(rng)``: ``rng=0`` and
        ``rng=np.random.default_rng(0)`` give the same table, and a
        generator gives new draws on each call. Each (event, method)
        pair draws from its own stream, derived from ``rng``, the event's
        position and the method's name, so adding, removing or reordering
        methods does not change the other pairs' results.

    Returns
    -------
    pandas.DataFrame
        One row per (event, method): ``event`` (the event's position in
        ``events``, so it changes if the list is filtered), ``start_time`` and
        ``stop_time`` (the start of the event's first decoded window and the
        end of its last, in seconds; NaN when neither the event's
        ``time_support`` nor ``dt`` gives the window width), ``interval_id``
        (the interval :func:`~neurospatial.replay.decode_intervals` decoded,
        NaN for other decodes, such as a joint decode), ``method``,
        ``is_replay``, ``score``, ``p_value``, ``n_shuffles_used`` (the
        shuffles the
        p-value counts, smallest over the method's nulls; NaN for methods
        without shuffles), one ``criteria[...]`` column per criterion and a
        ``values[...]`` column with the value it was compared on (such as
        ``values[max_map_jump < 0.4 x track_length]``, the raw jump in
        environment units), a ``z_scores[...]`` column per null of the
        score's shuffle test (``z_scores[place_field_circular]`` is rZ of
        Grosmark & Buzsáki 2016 with ``use_absolute=True``; ``z_scores[
        cell_order]`` for a rank-order permutation test), each
        tested quantity's value and ``tested_p_values[...]`` for methods with
        ``tested_quantities`` (NaN for the others),
        ``n_segments``, ``segment_start_time`` and ``segment_end_time`` for
        methods with a segmentation (NaN for the others), ``template`` for
        joint and separately decoded templates (the template tested or
        chosen), for rank-order methods given a mapping of rate maps and
        for the arm or pair an arm method found, and ``error``.
        ``error`` says why an event has no verdict, and ``is_replay`` and
        every ``criteria[...]`` of the method are then False: fewer than two
        time bins left to score (``"fewer than two time bins with spikes to
        score"`` for a method that drops or zeroes time bins without
        spikes), a null whose every shuffle has an undefined score (the
        score is kept, the p-value is NaN), a tested quantity undefined on
        the event or on every shuffle of a null (the p-value is NaN), an
        undefined score of a method
        whose verdict uses it, through nulls or a score criterion (for
        example the R² of a decoded position that does not change; score
        and p-value are
        NaN), an undefined rank-order correlation (too few active template
        cells, or no variation in their order), for a pairwise-order method,
        an event or shuffle whose multi-field cells have more field
        combinations than are searched (``"too many combinations of
        multi-field cells' fields to search"``), for a bias-sequence
        method, a similarity undefined because no pair of cells fired in
        both the event and the template, or, for a pooled SSI
        method, an epoch with too few events or without a threshold (score
        and p-value are still reported). A method with a segmentation that
        finds no segment has a verdict, not an error: score NaN,
        ``n_segments`` 0, ``is_replay`` False and an empty ``error``. An
        arm method's checks are named by the event's arms and pairs, so an
        arm event too short to score has none (its ``criteria[...]`` are
        NaN).
        ``table.attrs["rng_entropy"]`` holds the int every random stream
        derives from, the first draw of ``np.random.default_rng(rng)``: the
        stream of event ``i`` and method ``m`` is
        ``np.random.default_rng(np.random.SeedSequence(rng_entropy,
        spawn_key=(i, zlib.crc32(m.name.encode()))))``. The same int seed,
        or a generator in the same state, gives the same entropy and table.
        ``table.attrs["rng_seed"]`` is the int that repeats the table when
        passed as ``rng`` (drawn from the operating system for ``rng=None``),
        and None for a generator; passing ``rng_entropy`` itself as ``rng``
        draws a new entropy from it.

        ``is_replay`` follows each method's rule (see
        :class:`ReplayDetectionResult`). For the pooled-SSI test it compares
        the score with the epoch's shuffles, not ``p_value`` with
        ``alpha``. For an arm method it means an arm or pair was reported,
        and the ``criteria[...]`` columns hold every arm's and pair's checks,
        which need not all pass. An arm method with ``arm_fallback``
        (``BERNERS_LEE_2021``) also calls an event replay on a sustained
        run that met none of the sequence rules: its row has
        ``criteria[sequence]`` False and a ``score`` that can be below the
        threshold or NaN. Count only sequence replays with
        ``table["is_replay"] & table["criteria[sequence]"].eq(True)``.

    Raises
    ------
    ValueError
        If an event has no ``times``, or separately decoded templates of an
        event have different times; if ``spike_counts`` or
        ``valid_time_bins`` does not have one entry per event, or an entry
        does not have one row per time bin of its event; if a method
        draws pseudo-events or weighted column cycles from joint decodes; or
        if a rank-order, pairwise-order or template-matching method is given without
        ``spike_times``, ``encoding_models`` or ``dt``, a bias-sequence
        method without ``spike_times``, ``template_bias`` or ``dt``, or an
        arm method without ``arms`` or with joint decodes, separately
        decoded templates or a mapping of environments.

    Warns
    -----
    UserWarning
        For a shuffle test that leaves out shuffles with an undefined score;
        the warning names the event, the method and the null.

    See Also
    --------
    detect_replay : One method on one event.

    Notes
    -----
    The pseudo-event null draws from the posterior rows of every event, as
    Davidson et al. (2009) and Michon et al. (2019) drew from the complete
    set of candidate events.
    """
    import pandas as pd

    from neurospatial.replay.significance import _checking_pool_once

    for name, per_event in (
        ("spike_counts", spike_counts),
        ("valid_time_bins", valid_time_bins),
    ):
        if per_event is not None and len(per_event) != len(events):
            msg = (
                f"compare_replay_methods(): {name} has {len(per_event)} "
                f"entries but there are {len(events)} events."
            )
            raise ValueError(msg)
    event_times = _event_times(events)
    valid = _checked_event_inputs(
        env, events, event_times, template, spike_counts, valid_time_bins
    )
    needs_pool = _check_compare_methods(
        replay_methods,
        env,
        events,
        {
            "spike_times": spike_times,
            "encoding_models": encoding_models,
            "dt": dt,
            "arms": arms,
            "template_bias": template_bias,
        },
    )
    # Nulls on the posterior need no dt, so the width comes from the event.
    for method in replay_methods:
        for event, times in zip(events, event_times, strict=True):
            if _refuse_shuffling_overlapping_windows(
                getattr(method, "nulls", ()),
                times,
                _window_width(event, dt),
                operation="compare_replay_methods()",
                published=getattr(method, "_publishes_overlapping_windows", False),
            ):
                break  # One warning per method, not one per event.
    pool = _pseudo_event_pool(events) if needs_pool else None
    rng = _concrete_seed(rng)
    root = _root(rng)

    def stream_for(index: int, method: _AnyReplayMethod) -> Any:
        return _stream(root, index, _name_key(method.name))

    windows = (
        None if dt is None else [_spike_window(times, dt) for times in event_times]
    )
    pooled = _pooled_ssi_by_event(
        replay_methods,
        env,
        spike_times,
        windows,
        encoding_models,
        template,
        lambda method: [stream_for(index, method) for index in range(len(events))],
        len(events),
    )
    rows = []
    # Every event and method tests against the same pool: check it once.
    with _checking_pool_once(pool):
        for index, event in enumerate(events):
            compared = _CompareEvent(
                env=env,
                event=event,
                times=event_times[index],
                window=None if windows is None else windows[index],
                spike_counts=None
                if spike_counts is None
                else np.asarray(spike_counts[index]),
                valid_time_bins=None if valid is None else valid[index],
                spike_times=spike_times,
                encoding_models=encoding_models,
                dt=dt,
                prior=prior,
                template=template,
                arms=arms,
                template_bias=template_bias,
                pool=pool,
                pooled=pooled[index],
            )
            for method in replay_methods:
                stream = stream_for(index, method)
                # A shuffle test's warning names the event and method it is about.
                with (
                    _warnings_with_context(
                        f"compare_replay_methods(): event {index}, "
                        f"method {method.name!r}"
                    ),
                    warnings.catch_warnings(),
                ):
                    # Said once for the method above.
                    warnings.filterwarnings(
                        "ignore", message=r"detect_replay\(\): p-values from"
                    )
                    result = method._compare(compared, stream)
                rows.append(
                    {
                        "event": index,
                        **_event_identity(event, event_times[index], dt),
                        **result.summary(),
                    }
                )
    table = pd.DataFrame(rows)
    table.attrs["rng_entropy"] = _recorded_seed(root)
    table.attrs["rng_seed"] = _rng_seed(rng)
    return table


def _event_times(
    events: Sequence[
        DecodingResult | JointDecodingResult | Mapping[str, DecodingResult]
    ],
) -> list[NDArray[np.float64]]:
    """Each event's time-bin times; every event must have them."""
    from neurospatial.decoding import JointDecodingResult

    event_times = [
        event.conditional[event.template_names[0]].times
        if isinstance(event, JointDecodingResult)
        else _separate_times(event, index)
        if isinstance(event, Mapping)
        else event.times
        for index, event in enumerate(events)
    ]
    for index, times in enumerate(event_times):
        if times is None:
            raise ValueError(
                _format_error(
                    f"compare_replay_methods(): event {index} has no times.",
                    why="replay scores and segments need each time bin's time",
                    fix="decode each event with times=, e.g. "
                    "decode_position(env, counts, rates, dt=dt, times=grid)",
                )
            )
    return [np.asarray(times) for times in event_times]


def _checked_event_inputs(
    env: Environment | Mapping[str, Environment],
    events: Sequence[
        DecodingResult | JointDecodingResult | Mapping[str, DecodingResult]
    ],
    event_times: list[NDArray[np.float64]],
    template: str | None,
    spike_counts: Sequence[NDArray[np.int64]] | None,
    valid_time_bins: Sequence[NDArray[np.bool_]] | None,
) -> list[NDArray[np.bool_]] | None:
    """Check each event's environment and per-event inputs, event by event.

    Returns each event's checked ``valid_time_bins``, or None without them.
    """
    from neurospatial.replay.segments import _valid_time_bins

    valid: list[NDArray[np.bool_]] = []
    for index, (event, times) in enumerate(zip(events, event_times, strict=True)):
        for expected_env, event_env in _decoded_environments(env, event, template):
            if event_env is not None:
                _check_decoded_environment(
                    expected_env, event_env, index, "compare_replay_methods()"
                )
        n_time_bins = len(times)
        if spike_counts is not None:
            shape = np.shape(spike_counts[index])
            if len(shape) not in (1, 2) or shape[0] != n_time_bins:
                raise ValueError(
                    _format_error(
                        f"compare_replay_methods(): spike_counts[{index}] has "
                        f"shape {shape}, but event {index} has {n_time_bins} "
                        "time bins.",
                        why="each row of counts holds one time bin's spikes",
                        fix=f"pass shape ({n_time_bins}, n_cells); transpose "
                        "counts given as (n_cells, n_time_bins)",
                    )
                )
        if valid_time_bins is not None:
            valid.append(
                _valid_time_bins(
                    valid_time_bins[index],
                    n_time_bins,
                    operation=f"compare_replay_methods(): event {index}",
                )
            )
    return None if valid_time_bins is None else valid


def _decoded_environments(
    env: Environment | Mapping[str, Environment],
    event: DecodingResult | JointDecodingResult | Mapping[str, DecodingResult],
    template: str | None,
) -> list[tuple[Any, Any]]:
    """(environment given, environment decoded on) for each of an event's decodes."""
    from neurospatial.decoding import JointDecodingResult

    expected = env[template] if isinstance(env, Mapping) and template else env
    if isinstance(event, Mapping):
        # Templates missing from a mapping of env are refused when tested.
        return [
            (env[name] if isinstance(env, Mapping) else env, result.env)
            for name, result in event.items()
            if not isinstance(env, Mapping) or name in env
        ]
    if isinstance(event, JointDecodingResult) or isinstance(expected, Mapping):
        return []
    return [(expected, getattr(event, "env", None))]


def _check_compare_methods(
    replay_methods: Sequence[_AnyReplayMethod],
    env: Environment | Mapping[str, Environment],
    events: Sequence[
        DecodingResult | JointDecodingResult | Mapping[str, DecodingResult]
    ],
    given: Mapping[str, Any],
) -> bool:
    """Check that the methods can run on these inputs; whether any needs the pool.

    Method names must be unique, and each kind of method must have the
    inputs it reads (``given``, by argument name) and, for arm methods,
    events decoded on one environment.
    """
    from neurospatial.decoding import JointDecodingResult

    method_names = [method.name for method in replay_methods]
    if len(set(method_names)) != len(method_names):
        raise ValueError(
            _format_error(
                f"compare_replay_methods(): method names must be unique, got "
                f"{method_names}.",
                why="each row and each random stream is labeled by the method's name",
                fix="give variants their own name, e.g. "
                "dataclasses.replace(method, name='diba_alpha_0.05', alpha=0.05)",
            )
        )
    by_needs: dict[_CompareNeeds, list[str]] = {}
    for method in replay_methods:
        if method._compare_needs is not None:
            by_needs.setdefault(method._compare_needs, []).append(method.name)
    several = isinstance(env, Mapping) or any(
        isinstance(event, (JointDecodingResult, Mapping)) for event in events
    )
    for needs, names in by_needs.items():
        missing = [f"{name}=" for name in needs.inputs if given[name] is None]
        if missing:
            raise ValueError(
                _format_error(
                    f"compare_replay_methods(): {needs.kind} methods {names} "
                    f"need {', '.join(missing)}.",
                    why=needs.why,
                    fix=needs.fix,
                )
            )
        if needs.one_environment and several:
            msg = (
                f"compare_replay_methods(): {needs.kind} methods {names} take "
                "events decoded on one environment, not joint decodes, "
                "separately decoded templates or a mapping of environments."
            )
            raise ValueError(msg)
    return any(needs.pool for needs in by_needs)


def _pseudo_event_pool(
    events: Sequence[
        DecodingResult | JointDecodingResult | Mapping[str, DecodingResult]
    ],
) -> NDArray[np.float64]:
    """Every event's posterior rows stacked: the pool of the pool-drawing nulls."""
    from neurospatial.decoding import JointDecodingResult

    if any(isinstance(event, (JointDecodingResult, Mapping)) for event in events):
        raise ValueError(
            _format_error(
                "compare_replay_methods(): the pseudo-event and weighted "
                "column-cycle nulls cannot draw from joint decodes or "
                "separately decoded templates.",
                why="a joint decode's rows hold several templates, and these "
                "nulls draw rows, or the mean row, of one posterior",
                fix="pass each event's posterior given the tested template, "
                "result.conditional[name], with that template's rate maps, or "
                "leave out methods with these nulls",
            )
        )
    return np.vstack(
        [
            event.posterior
            for event in events
            if not isinstance(event, (JointDecodingResult, Mapping))
        ]
    )


def _pooled_ssi_by_event(
    replay_methods: Sequence[_AnyReplayMethod],
    env: Environment | Mapping[str, Environment],
    spike_times: Any,
    windows: list[tuple[float, float]] | None,
    encoding_models: Any,
    template: str | None,
    streams_for: Callable[[_AnyReplayMethod], list[np.random.Generator]],
    n_events: int,
) -> list[dict[str, ReplayDetectionResult]]:
    """Each event's verdicts from the pooled-SSI methods, by method name.

    A pooled-SSI test scores each event against the shuffles of every event
    in the epoch, so its verdicts are made for all events at once.
    """
    pooled: list[dict[str, ReplayDetectionResult]] = [{} for _ in range(n_events)]
    for method in replay_methods:
        if isinstance(method, RankOrderMethod) and method.test == "pooled_ssi":
            assert windows is not None
            verdicts = _pooled_ssi_verdicts(
                method,
                env,
                spike_times,
                windows,
                encoding_models,
                template,
                streams_for(method),
            )
            for event_verdicts, verdict in zip(pooled, verdicts, strict=True):
                event_verdicts[method.name] = verdict
    return pooled


def _separate_times(
    event: Mapping[str, DecodingResult], index: int
) -> NDArray[np.float64] | None:
    """The times of an event's separately decoded templates, which must agree."""
    times = [decoded.times for decoded in event.values()]
    if not times:
        msg = (
            f"compare_replay_methods(): event {index} is an empty mapping of "
            "templates; give each template's DecodingResult."
        )
        raise ValueError(msg)
    if any(t is None for t in times):
        return None
    arrays = [np.asarray(t) for t in times]
    if any(not np.array_equal(arrays[0], other) for other in arrays[1:]):
        raise ValueError(
            _format_error(
                f"compare_replay_methods(): event {index}'s templates were "
                "decoded at different times.",
                why="separately decoded templates are the same event's time "
                "bins decoded on each template's rate maps",
                fix="decode every template from the event's counts with the "
                "same times=",
            )
        )
    return arrays[0]


# --------------------------------------------------------------------------
# Published methods
# --------------------------------------------------------------------------

DAVIDSON_2009 = ReplayMethod(
    name="davidson_2009",
    reference=(
        "Davidson, T. J., Kloosterman, F., & Wilson, M. A. (2009). Hippocampal "
        "replay of extended experience. Neuron, 63(4), 497-507."
    ),
    score=detect_trajectory_radon,
    nulls=("column_cycle", "unit_identity", "pseudo_event"),
    n_shuffles=1500,
    alpha=0.01,
    decoding={"time_bin": 0.02},
    notes=(
        "Band of 15 cm and speeds up to 30 m/s, as in detect_trajectory_radon.",
        "Significant when the p-value of every null is below 0.01: 'a "
        "Monte Carlo p value <0.01 under all three shuffles'. The paper "
        "defines that p-value by citing Davison & Hinkley (1997), not checked "
        "here, and no code is public, so the count is the default (k + 1) / "
        "(n + 1); with 1,500 shuffles k / n gives the same verdict at 0.01.",
        "The paper decoded position x direction jointly in 20 ms windows and "
        "summed over direction. The unit-identity null decodes the shuffled "
        "counts again, which reproduces only a posterior decoded on one set "
        "of rate maps, so the summed posterior is refused with it (and "
        "template_choice='sum' is not used). Either decode on one set of "
        "rate maps and pass that posterior, or drop the null with "
        "dataclasses.replace(DAVIDSON_2009, nulls=('column_cycle', "
        "'pseudo_event')) and pass the summed posterior.",
        "Candidate events of at least 100 ms; event selection is not applied here.",
        "Pseudo-events draw from the complete set of candidate events.",
    ),
)

KARLSSON_FRANK_2009 = ReplayMethod(
    name="karlsson_frank_2009",
    reference=(
        "Karlsson, M. P., & Frank, L. M. (2009). Awake replay of remote "
        "experiences in the hippocampus. Nature Neuroscience, 12(7), 913-918."
    ),
    score=fit_linear_trajectory,
    score_options={"method": "sample", "n_samples_per_time_bin": 10_000},
    nulls=("time_bin_permutation",),
    n_shuffles=10_000,
    alpha=0.05,
    p_count="k/n",
    p_ties="exclude",
    empty_time_bins="drop",
    criteria=(ReplayCriterion("n_active_cells", ">=", 5),),
    decoding={"time_bin": 0.015, "position_bin": 2.0, "prior": "uniform"},
    notes=(
        "10,000 posterior samples per decoded time bin, one pooled regression "
        "of position on time; R² against 10,000 shuffles of time-bin order.",
        "Time bins without spikes cannot be decoded and are dropped.",
        "At least 5 active place cells; place-cell selection is not applied here.",
        "The paper regresses on bin number; whether the remaining bins are "
        "renumbered after dropping is not stated. Here they keep their times.",
        "p = k / n < 0.05, as the paper counts: 'The P value for the event "
        "was the proportion of the shuffled R2 values that was greater than "
        "the R2 value of the actual event, and an event with P < 0.05 was "
        "considered to be unlikely to occur by chance' (Online Methods). "
        "Ties do not count (p_ties='exclude'): only shuffles with a "
        "'greater' R² are in k.",
        _TIES_EXCLUDED_NOTE,
        "Carr et al. (2012; Carr, M. F., Karlsson, M. P., & Frank, L. M., "
        "Transient slow gamma synchrony underlies hippocampal memory replay, "
        "Neuron, 75(4), 700-713) used this method unchanged (15 ms bins, "
        "10,000 shuffles, p < 0.05, at least 5 place cells), decoding with "
        "the templates of the current and the previously run W-track 'to "
        "minimize false negatives'. How the two were combined is not stated; "
        "replay on either template is the natural reading: test each with "
        "template= and keep the smaller p-value.",
    ),
)

WU_2017 = ReplayMethod(
    name="wu_2017",
    reference=(
        "Wu, C.-T., Haggerty, D., Kemere, C., & Ji, D. (2017). Hippocampal "
        "awake replay in fear memory retrieval. Nature Neuroscience, 20(4), "
        "571-580."
    ),
    score=fit_linear_trajectory,
    score_options={"method": "map"},
    nulls=("time_bin_permutation",),
    n_shuffles=1000,
    alpha=0.05,
    p_count="k/n",
    p_ties="exclude",
    empty_time_bins="drop",
    criteria=(ReplayCriterion("n_active_cells", ">=", 4),),
    decoding={"time_bin": 0.02, "time_step": 0.01},
    notes=(
        "Linear regression of the MAP position on time over time bins with "
        "at least one spike; R² against 1,000 shuffles of decoded positions "
        "in time.",
        "At least 4 active template cells (single-field place cells); the "
        "template-cell selection is not applied here.",
        "Dropped time bins keep their times; the paper regresses on time-bin "
        "number and does not say whether bins are renumbered.",
        "p = k / n < 0.05, as the paper counts: 'The P-value was the "
        "proportion of shuffles with R2 values greater than the actual R2 "
        "value. A candidate event was considered a replay if P < 0.05' "
        "(Methods). Ties do not count (p_ties='exclude'), as 'greater "
        "than' says.",
        _TIES_EXCLUDED_NOTE,
        "The test does not hold its alpha on events of 2 to 4 time bins with "
        "spikes. An order of the bins and its reverse have the same R², so 3 "
        "bins have 3 different R² values and 4 bins 12, and an event already "
        "in its best order has p = 0: by chance 1 event in 3 and 1 in 12. Of "
        "600 simulated events with positions drawn at random, 30% with 3 "
        "bins and 8% with 4 were called replay, and 4 to 8% with 5 to 12. "
        "Every event with 2 bins is. The paper states no smallest number of "
        "time bins; to require one, add ReplayCriterion('n_time_bins', '>=', "
        "5) to criteria.",
        "The paper's 20 ms windows stepped by 10 ms run, with a warning: this "
        "null loses the correlation of overlapping rows, and a 5% test "
        "rejected 11.5% of simulated events with no sequence, against 5.2% on "
        "tiled 20 ms bins.",
        "Mou et al. (2022; Mou, X., Pokhrel, A., Suresh, P., & Ji, D., "
        "Observational learning promotes hippocampal remote awake replay "
        "toward future reward locations, Neuron, 110(5), 891-902) used this "
        "method (20 ms bins stepped by 10 ms, at least 4 active template "
        "cells, 1,000 shuffles, p < 0.05), testing each template on its own "
        "candidate events. They compared the correlation R rather than R² "
        "with shuffled values 'greater than the actual R value', yet "
        "defined reverse replays by R < 0, which a one-sided test on signed "
        "R could never find; read as |R|, which gives the same p-value as "
        "R².",
    ),
)

SILVA_2015 = ReplayMethod(
    name="silva_2015",
    reference=(
        "Silva, D., Feng, T., & Foster, D. J. (2015). Trajectory events "
        "across hippocampal place cells require previous experience. Nature "
        "Neuroscience, 18(12), 1772-1779."
    ),
    score=weighted_correlation,
    criteria=(
        ReplayCriterion("score", ">", 0.6, absolute=True),
        ReplayCriterion("max_map_jump", "<", 0.4, relative_to="track_length"),
    ),
    decoding={"time_bin": 0.02},
    notes=(
        "Thresholds on |weighted correlation| and the maximum jump between "
        "peak decoded positions (fraction of the track). The paper also used "
        "(0.7, 0.4) and (0.7, 0.3).",
        "Significance was tested on the number of events passing, against "
        "5,000 column-cycle shuffled datasets, not per event.",
    ),
)

MICHON_2019 = ReplayMethod(
    name="michon_2019",
    reference=(
        "Michon, F., Sun, J.-J., Kim, C. Y., Ciliberti, D., & Kloosterman, F. "
        "(2019). Post-learning hippocampal replay selectively reinforces "
        "spatial memory for highly rewarded locations. Current Biology. "
        "https://doi.org/10.1016/j.cub.2019.03.048"
    ),
    score=fit_isotonic_trajectory,
    score_options={"method": "map"},
    nulls=("pseudo_event",),
    n_shuffles=500,
    alpha=0.01,
    decoding={"time_bin": 0.01},
    notes=(
        "Weighted isotonic regression of the MAP position, score = mean MAP "
        "probability x R², against 500 pseudo-events drawn from the complete "
        "set of candidate events.",
        "The paper fits each arm of the maze separately; restrict the "
        "posterior to one arm to match it.",
        "Clusterless decoding in the paper; any decode can be scored here.",
        "'Only candidate replay events with a Monte-Carlo p value < 0.01 "
        "were considered to contain significant trajectory replay' (STAR "
        "Methods). The count is not stated and the code is on request, so "
        "it is the default (k + 1) / (n + 1); with 500 pseudo-events k / n "
        "gives the same verdict at 0.01.",
    ),
)

TIROLE_2022 = ReplayMethod(
    name="tirole_2022",
    reference=(
        "Tirole, M., Huelin Gorriz, M., Takigawa, M., Kukovska, L., & Bendor, "
        "D. (2022). Experience-driven rate modulation is reinstated during "
        "hippocampal replay. eLife, 11, e79031."
    ),
    score=weighted_correlation,
    score_options={"row_normalization": "none"},
    nulls=("spike_train_circular", "place_field_circular", "column_cycle"),
    n_shuffles=1000,
    alpha=0.05,
    p_count="k/n",
    use_absolute=True,
    empty_time_bins="zero",
    criteria=(ReplayCriterion("n_time_bins", ">=", 5),),
    decoding={"time_bin": 0.02, "position_bin": 10.0},
    notes=(
        "Weighted correlation of the posterior with time bins without spikes "
        "set to zero, against three shuffles; significant when above the 95th "
        "percentile of all three. The paper does not say |r|; the Bendor-lab "
        "code (weighted_correlation.m) returns abs(r).",
        "The paper normalizes the posterior across both tracks: pass the "
        "joint decode, decode_jointly(...), with every track's rate maps as "
        "encoding_models and template=name, so shuffles are decoded jointly "
        "too. Each time bin is weighted by the track's probability, as the "
        "track's share of the posterior weighs it; the weights are scaled so "
        "the most probable time bin has probability 1, which does not change "
        "the correlation and keeps them from underflowing to 0.",
        "At least 5 time bins, as the Bendor-lab code scores an event or a "
        "segment (replay_scoring.m). The paper's other candidate rules (100 "
        "to 750 ms, at least 5 active place cells, speed, ripple power) "
        "select events (extract_replay_events.m) and are not applied here.",
        "The code also tests each event's two halves, split at the time bin "
        "nearest the multi-unit minimum of the event's middle third and "
        "sharing that bin, at half the alpha (number_of_significant_replays.m); "
        "an event is replay on a track when the whole event or either half "
        "passes. Run this method on each half with alpha=0.025 to follow it. "
        "Each half keeps only the spikes on its side of the midpoint "
        "(replay_decoding_split_events.m lines 46 and 60), so the shared bin "
        "is zeroed for a half with no spike of its own there: decode that "
        "half and pass its spike_counts with the shared row emptied.",
        "p = k / n < 0.05, as the Bendor-lab code counts: "
        "replay_significance.m line 35, length(find(shuffles_scores >= "
        "event_score)) / length(shuffles_scores), ties counted "
        "(p_ties='count'), and "
        "number_of_significant_replays.m line 88, max over the three "
        "shuffles < p_value_threshold (Elife_Tirole_Huelin_Gorriz_2022 @ "
        "44ecf427). The paper's 'greater than the 95th percentile' is this "
        "rule; the code computes no percentile. With 1,000 shuffles k / n and "
        "(k + 1) / (n + 1) give the same verdict at 0.05 and 0.025; only the "
        "reported p-values change. The code's p-value is NaN when any shuffle "
        "is; here undefined shuffles are left out of n.",
        "The Bendor-lab code zeroes the original event's empty time bins in "
        "shuffles that move time bins; here each shuffle zeroes its own.",
        "The Bendor-lab code's decoding differs from neurospatial's in three "
        "ways that change scores: it raises every rate below "
        "10^(log2(N) - log2(400)) Hz to that floor, and each rate raised to "
        "its spike count too (bayesian_decoding.m); it sets bins the rat "
        "never crossed to 0 rather than leaving them out; and it zeroes a "
        "time bin when no spike falls in it inside the event's bounds, while "
        "its last 20 ms bin can reach past the event's end. The floors make "
        "an unlikely bin less unlikely, so the code calls a few more events "
        "replay. The method's agreement with that code, run in Octave on the "
        "paper's data, is in the neurospatial-reproductions repository "
        "(docs/tirole_2022.md).",
        "Measured on simulated events with no sequence (1,000 events of ten "
        "20 ms bins, spikes from a random position in each bin, 30 place "
        "cells on a 200 cm track, weighted correlation, 39 shuffles): each "
        "null alone gave p <= 0.1 for 149 (spike-train shift), 197 "
        "(place-field shift) and 132 (column cycle) events, where a "
        "calibrated test gives 76 to 125 (99% interval around 100). All "
        "three together gave 98. Require all three, as the paper does; one "
        "null alone calls too many events replay. The recipe keeps the "
        "paper's nulls so results compare with the paper. Pinned by "
        "test_each_tirole_null_alone_is_calibrated_without_replay and "
        "test_tirole_nulls_together_stay_within_alpha_without_replay "
        "(tests/replay/test_significance.py).",
    ),
)

GROSMARK_2016 = ReplayMethod(
    name="grosmark_2016",
    reference=(
        "Grosmark, A. D., & Buzsáki, G. (2016). Diversity in neural firing "
        "dynamics supports both rigid and learned hippocampal sequences. "
        "Science, 351(6280), 1440-1443."
    ),
    score=weighted_correlation,
    nulls=("place_field_circular",),
    n_shuffles=1000,
    alpha=0.05,
    use_absolute=True,
    criteria=(
        ReplayCriterion("n_active_cells", ">=", 5),
        ReplayCriterion("active_fraction", ">=", 0.1),
    ),
    decoding={"time_bin": 0.02, "position_bin": 2.0, "prior": "uniform"},
    notes=(
        "Weighted correlation of the posterior, its sign giving forward or "
        "reverse; significance of |r| against 1,000 circular place-field "
        "shuffles, decoded again. The paper reports rZ, |r| z-scored "
        "against the shuffles, and the share of events with p < 0.05 (Fig. "
        "S5C); it states neither the p-value formula nor a per-event "
        "threshold, so alpha = 0.05, the test on |r| and the default count "
        "(k + 1) / (n + 1) are readings.",
        "The paper shifted each cell's unsmoothed rate map and smoothed it "
        "again; here the given rate maps are shifted.",
        "Each running direction had its own decoder; an event's direction "
        "was the larger Pr(direction | spikes) from each direction's mean "
        "rates over the event (Eq. 6). Decode with that direction's maps.",
        "Events lasted at least 100 ms with at least max(10% of place "
        "cells, 5) firing; the cell rule is applied (pass the place cells' "
        "spike counts, so the fraction counts place cells), the duration is "
        "event selection.",
        "Secondary nulls: 1,000 time-bin permutations; cell identity (Fig. S7).",
    ),
)

AMBROSE_2016 = ReplayMethod(
    name="ambrose_2016",
    reference=(
        "Ambrose, R. E., Pfeiffer, B. E., & Foster, D. J. (2016). Reverse "
        "replay of hippocampal place cells is uniquely modulated by changing "
        "reward. Neuron, 91(5), 1124-1136."
    ),
    score=weighted_correlation,
    criteria=(ReplayCriterion("score", ">", 0.6, absolute=True),),
    decoding={
        "time_bin": 0.02,
        "time_step": 0.01,
        "position_bin": 1.8,
        "prior": "uniform",
    },
    notes=(
        "Candidate events whose posterior's weighted correlation exceeded "
        "0.6 were replay events; the absolute value is used, since replays "
        "moving up and down the track both count. Decode with rate maps "
        "from both running directions together; units with CSI > 5.",
        "Two checks, not the definition, gave similar results (Tables S2 "
        "and S3, not available here): a higher threshold, and a Monte Carlo "
        "test on 1,500 shuffles of the posterior, p = (k + 1) / 1501 < "
        "0.05, where k most naturally counts shuffles that pass the 0.6 "
        "threshold; the shuffle is not named.",
        "Direction is a separate classification on a joint decode with "
        "directional rate maps: downward when more than 66.5% of the "
        "posterior is in the downward template, upward below 33.5%, and "
        "omitted otherwise (template_fractions on that decode).",
    ),
)

PFEIFFER_FOSTER_2013 = ReplayMethod(
    name="pfeiffer_foster_2013",
    reference=(
        "Pfeiffer, B. E., & Foster, D. J. (2013). Hippocampal place-cell "
        "sequences depict future paths to remembered goals. Nature, 497(7447), "
        "74-79."
    ),
    score=None,
    segmentation=ReplaySegmentation(
        {"max_jump": 20.0, "method": "map", "min_time_bins": 11}
    ),
    criteria=(ReplayCriterion("segment_start_to_end_distance", ">=", 40.0),),
    units="cm",
    decoding={"time_bin": 0.02, "time_step": 0.005},
    notes=(
        "The event is truncated to the longest sequence of time bins whose MAP "
        "lies less than 20 cm from the previous one; events with fewer than "
        "10 steps (11 time bins) or a start-to-end distance below 40 cm are "
        "eliminated.",
        "Decoded in a 2-D open field; distances are Euclidean there. The 20 and "
        "40 cm are for rats in a 2 x 2 m arena, where path lengths ran 40.0 to "
        "199.1 cm, and they are not scaled here.",
        "Each trajectory event was also tested against 5,000 cell-identity "
        "shuffles and 5,000 shuffles of 'each cell's place field in both the "
        "x and y dimensions' (Methods), p = (n + 1) / (r + 1) over the "
        "shuffles classified as trajectory events. Every trajectory event had "
        "p < 0.02 for both, so the test did not change which events counted "
        "and is not applied. To add the cell-identity test, use "
        "dataclasses.replace(..., nulls=('unit_identity',), n_shuffles=5000, "
        "alpha=0.02).",
        "The place-field shuffle is not provided. The paper and its "
        "Supplementary Information do not say how a field was moved (a "
        "random offset or a reordering of rows and columns), what happened "
        "at the arena walls, or what a moved field held in bins the rat "
        "never visited, and no code was published. Any choice here would be "
        "our own null, not theirs.",
        "Two steps of the Methods act on the candidates before decoding, so "
        "this preset, which judges a posterior, does not apply them: each "
        "candidate's bounds were moved inward, if necessary, until the first "
        "and last estimation bins held at least 2 spikes, and candidates in "
        "which fewer than 10% of the clustered units participated, or "
        "shorter than 50 ms or longer than 2,000 ms, were excluded. "
        "ripple_detection's pfeiffer_2013 candidate detector applies them; "
        "apply them to candidates from elsewhere before decoding.",
        "Its agreement with Pfeiffer's own replay labels on the one public "
        "session, the pfeiffer_2013 dataset, is in the "
        "neurospatial-reproductions repository (docs/pfeiffer_2013.md).",
    ),
)

PFEIFFER_FOSTER_2015 = ReplayMethod(
    name="pfeiffer_foster_2015",
    reference=(
        "Pfeiffer, B. E., & Foster, D. J. (2015). Autoassociative dynamics in "
        "the generation of sequences of hippocampal place cells. Science, "
        "349(6244), 180-183."
    ),
    score=None,
    segmentation=ReplaySegmentation(
        {"max_jump": 50.0, "method": "expected", "min_time_bins": 11}
    ),
    criteria=(ReplayCriterion("segment_start_to_end_distance", ">=", 80.0),),
    units="cm",
    decoding={"time_bin": 0.02, "time_step": 0.005},
    notes=(
        "The event is truncated to the longest sequence of time bins whose "
        "posterior mean lies less than 50 cm from the previous one; events "
        "with fewer than 10 steps (11 time bins) or a start-to-end distance "
        "below 80 cm are eliminated.",
        "Fig. S9 repeats the analysis with steps of at most 20 cm and 'the "
        "total distance traversed' of 50 cm or more, 'as opposed to 80 cm "
        "throughout the rest of this work'. The wording is ambiguous: it may "
        "mean the start-to-end distance that the 80 cm applies to, or the "
        "path length. dataclasses.replace with max_jump=20.0 and a "
        "segment_start_to_end_distance criterion of 50.0 builds the first "
        "reading; a segment_path_length criterion of 50.0 builds the second.",
        "No per-event shuffle test.",
        "Both papers describe place fields only as 'the smoothed (Gaussian "
        "kernel, standard deviation of 4 cm) histogram of firing activity "
        "normalized by the time spent per bin', and published no code. Two "
        "codebases that use Pfeiffer's data, Maboudi et al. 2018 (Pfeiffer "
        "and Foster are co-authors; through nelpy) and Krause & Drugowitsch "
        "2022, divide spike counts by occupancy, then smooth the rate with a "
        "4 cm Gaussian. How unvisited bins and speed were handled is not "
        "stated. Its agreement "
        "with Pfeiffer's own replay labels "
        "on the one public session, the pfeiffer_2013 dataset, is in the "
        "neurospatial-reproductions repository (docs/pfeiffer_2013.md).",
    ),
)

OLAFSDOTTIR_2017 = ReplayMethod(
    name="olafsdottir_2017",
    reference=(
        "Ólafsdóttir, H. F., Carpenter, F., & Barry, C. (2017). Task demands "
        "predict a dynamic switch in the content of awake hippocampal replay. "
        "Neuron, 96(4), 925-935."
    ),
    score=detect_trajectory_radon,
    score_options={"band": 30.0, "max_speed": 5000.0, "min_speed": 200.0},
    nulls=("place_field_circular",),
    n_shuffles=100,
    alpha=0.025,
    p_count="k/n",
    empty_time_bins="drop",
    criteria=(
        ReplayCriterion("n_active_cells", ">", 5),
        ReplayCriterion("active_fraction", ">=", 0.15),
    ),
    units="cm",
    decoding={"time_bin": 0.01, "position_bin": 2.0},
    notes=(
        "Line fit of Davidson et al. (2009): the mean posterior within 30 cm "
        "of a line, speeds from 2 to 50 m/s in either direction, normalized "
        "by the summed probability with time bins without spikes set to 0. "
        "Dropping those time bins gives the same score for every line, so "
        "the same best line and p-value up to the resolution of the dense "
        "search, with the score on another scale. Start positions are "
        "searched densely here rather than in 1 cm steps from -15 to 21 m.",
        "Time bins where the line leaves the track: Eq. 1 read literally, "
        "and the Barry-lab port, give 0; here the median over positions of "
        "Davidson et al.",
        "On short events a 2 m/s line stays within 30 cm of a stationary "
        "decode, so stationary events can still score highly, with an "
        "arbitrary direction.",
        "100 shuffles rotating each cell's rate map by 1 to n_bins - 1 bins, "
        "decoded again; here shifts of 0 to n_bins - 1 (a zero shift for one "
        "cell, probability 1 / n_bins, is kept).",
        "'Replay trajectory events were defined as those with an individual "
        "p value below 0.025' (STAR Methods), events 'whose rank against "
        "their own spatial shuffle distribution exceeded the 97.5th "
        "percentile' (Results): p = k / n < 0.025, the event's rank among "
        "its 100 shuffles, which allows at most 2 shuffles scoring as high; "
        "(k + 1) / (n + 1) would allow 1. The paper gives no formula and the "
        "lab's code for it is not public, so k / n is a reading of 'rank' and "
        "'percentile' (no +1); k counts shuffles at least as high, and how "
        "the paper broke ties is not stated.",
        "Measured on 150 simulated events with no sequence (spikes from a "
        "new random position every 20 ms, 40 place cells on a 200 cm "
        "track): 5 were replay (3.3%; 3 / 101 = 3.0% expected, 0 to 11 in "
        "the 99% interval; 4 with the earlier (k + 1) / (n + 1)), but 93 "
        "p-values fell below 0.5 where 59 to 90 "
        "are expected. The verdict at 0.025 is within its interval, but the "
        "place-field shift gives too many small p-values, so a looser "
        "alpha, such as the p < 0.2 of OLAFSDOTTIR_2016, may call more "
        "events than it should; that was not measured. The recipe keeps "
        "the paper's shuffle so results "
        "compare with the paper. Pinned by "
        "TestOlafsdottir::test_calls_random_events_replay_at_alpha "
        "(tests/replay/test_methods.py).",
        "Inbound and outbound runs were decoded separately and the event "
        "takes the direction with the higher best-fit score: score each "
        "direction's decode and keep the higher.",
        "Events need at least 15% and more than 5 of the place cells active "
        "(applied: pass the place cells' counts). Place cells fire above "
        "their mean rate over 20 contiguous bins with a peak above 1 Hz; "
        "events are multi-unit activity above 3 SD lasting at least 40 ms, "
        "with the animal below 3 cm/s at a maze corner (event selection). "
        "Rate maps in 2 cm bins smoothed with a Gaussian of sigma 5 bins "
        "(10 cm).",
        "Ólafsdóttir et al. (2016) used the same line search with p < 0.2 "
        "for 'robust' events and p < 0.025 for the strongest, choosing the "
        "direction with the lower p-value. That paper's Supplementary "
        "Software (lineTraj_decode.m) searches 1 to 50 m/s, zero-pads the "
        "posterior beyond the track and drops lines on it for under a third "
        "of its time bins; OLAFSDOTTIR_2016 follows it.",
    ),
)

CAREY_2019 = ReplayMethod(
    name="carey_2019",
    reference=(
        "Carey, A. A., Tanaka, Y., & van der Meer, M. A. A. (2019). Reward "
        "revaluation biases hippocampal replay content away from the preferred "
        "outcome. Nature Neuroscience, 22(9), 1450-1459."
    ),
    score=None,
    segmentation=ReplaySegmentation(
        {"max_jump": 40.0, "method": "map", "min_time_bins": 10},
        choose="any",
        min_active_cells_per_time_bin=4,
    ),
    criteria=(ReplayCriterion("segment_duration", ">=", 0.05),),
    units="cm",
    decoding={"time_bin": 0.025, "time_step": 0.005, "position_bin": 3.0},
    notes=(
        "From DecSeqDetectZ.m: sequences of at least 10 time bins whose MAP "
        "moves round(40 / bin size) bins or fewer, which on 3 cm bins is "
        "less than 40 cm; time bins with fewer than 4 active cells break "
        "sequences.",
        "getEligibleSequences.m then keeps sequences of at least 50 ms, "
        "between the first and last time-bin centers: 11 time bins on 5 ms "
        "steps.",
        "The code scans whole sessions and keeps every sequence; here an "
        "event is replay when it holds one. The paper also kept only "
        "sequences that overlap a sharp-wave ripple and match one arm, not "
        "both; those event-level rules are not applied here.",
        "Counts in 5 ms bins summed over a 25 ms boxcar.",
        "The paper's text keeps a sequence only when, averaged over its time "
        "bins, the proportion of 500 identity shuffles of the tuning curves "
        "over the session in which a bin was also in a sequence was 0.05 or "
        "less; Generate_DecSeqShuf.m instead permutes "
        "spike counts within each time bin, and shuf_Q(shuf_mask) uses row "
        "numbers as linear indices, so every shuffled time bin is read from "
        "the session's first bin. That session-level filter is not applied "
        "here.",
        "DecodeZ.m uses the 5 ms step as the exposure for the 25 ms counts: "
        "pass dt=0.005 to follow it. MakeQfromS.m smooths each unit's 5 ms "
        "counts with a Gaussian of 2 ms SD before the sum; decode those "
        "smoothed counts with fractional_counts=True.",
        "Two behaviours of DecodeZ.m are not followed. Bins the rat never "
        "occupied have NaN tuning curves, which nansum turns into a "
        "likelihood of 1, so a time bin whose occupied bins all score below "
        "1 decodes to the first unoccupied bin, bin 1 on the paper's tracks; "
        "here those bins are left out of the prior. "
        "And a zero rate raised to a smoothed count is 0 however small the "
        "count, so a spike-density tail of 1e-87 rules a bin out; here such a "
        "count adds almost nothing, as the Poisson likelihood gives.",
    ),
)

IGATA_2021 = ReplayMethod(
    name="igata_2021",
    reference=(
        "Igata, H., Ikegaya, Y., & Sasaki, T. (2021). Prioritized experience "
        "replays on a hippocampal predictive map for learning. Proceedings of "
        "the National Academy of Sciences, 118(1), e2011266118."
    ),
    score=None,
    nulls=("place_field_circular",),
    n_shuffles=1000,
    alpha=0.05,
    p_count="k/n",
    segmentation=ReplaySegmentation(
        {
            "max_jump": 40.0,
            "method": "map",
            "max_gap_bins": 1,
            "min_peak_probability": 5.0,
            "min_time_bins": 5,
        },
        relative_to={"min_peak_probability": "chance"},
    ),
    criteria=(ReplayCriterion("segment_path_length", ">", 20.0),),
    units="cm",
    decoding={"time_bin": 0.02, "time_step": 0.01},
    notes=(
        "Time bins whose MAP exceeds 5 times chance (5 / number of location "
        "bins); MAP steps below 40 cm, allowing one skipped time bin; the "
        "longest sequence must cover more than 4 time bins (60 ms) and a "
        "cumulative distance of more than 20 cm.",
        "Tested against 1,000 surrogate events decoded with each cell's "
        "tuning curve shifted across all location bins: p is the share of "
        "surrogates in which a trajectory event is also detected. The SI does "
        "not say whether a cell's map shifts as a whole, and 'individual "
        "firing rates' may mean each bin; here each cell's whole map shifts. "
        "The paper shifted the unsmoothed rate maps and smoothed them again "
        "(5 cm); here the given rate maps are shifted. The place-field "
        "shuffle needs a 1-D environment or a track.",
        "The paper computed the MAP of each maze path separately and "
        "extended sequences into neighboring paths; here one MAP over the "
        "whole environment.",
        "p = k / n < 0.05, the share of surrogates, as the SI counts: "
        "'p-values were computed to represent the probability of detecting "
        "trajectory events from the 1,000 surrogate synchronous events', "
        "and 'Trajectory events were defined from the trajectory sequences "
        "where p < 0.05'. With 1,000 surrogates it gives the same verdict as "
        "(k + 1) / (n + 1). The score is 1 or 0, so a surrogate that also "
        "holds a trajectory ties the event and counts (p_ties='count'), as "
        "'the probability of detecting trajectory events' from them says.",
        "The score is 1 if an event holds a sequence and 0 if not, so p is "
        "only the share of surrogates that hold one. That share depends on "
        "spike count and event length, not on the event: it rises with "
        "spikes, and a real event's score cannot. A simulated perfect 120 cm "
        "sweep with 240 spikes passes the rule every time and has p = 0.56. "
        "Pfeiffer & Foster's identical test works because at most 0.3% of "
        "surrogates pass their stricter rule; 7 to 56% pass this one on the "
        "same maps and events. The preset does what the SI says; do not read "
        "its verdicts as evidence about replay. The authors' code is not "
        "public, so why the paper's rates are far higher is not settled.",
    ),
)

BERNERS_LEE_2022 = ReplayMethod(
    name="berners_lee_2022",
    reference=(
        "Berners-Lee, A., Feng, T., Silva, D., Wu, X., Ambrose, E. R., "
        "Pfeiffer, B. E., & Foster, D. J. (2022). Hippocampal replays appear "
        "after a single experience and incorporate greater detail with more "
        "experience. Neuron, 110(11), 1829-1842."
    ),
    score=weighted_correlation,
    criteria=(
        ReplayCriterion("score", ">", 0.6, absolute=True),
        ReplayCriterion("max_map_jump", "<", 0.4, relative_to="track_length"),
    ),
    template_choice="sum",
    decoding={
        "time_bin": 0.02,
        "time_step": 0.005,
        "position_bin": 2.5,
        "prior": "uniform",
        "templates": "position x running direction, decoded jointly",
    },
    notes=(
        "Replays have |weighted correlation| > 0.6 and a maximum jump "
        "between MAP positions below 0.4 of the track, on the whole event. "
        "The code decodes position x direction jointly "
        "(decode_spikedensity_events.m) and sums the two directions (D = "
        "OutMatrix' + InMatrix', shuffle_wc_replayscore.m): pass the joint "
        "decode. The lap-by-lap analyses decode with fields from the two "
        "most recent passes (decode_spikedensity_events_lapbylap.m).",
        "With 5 ms steps the jump is measured between windows 5 ms apart, "
        "as in the code; the single-lap significance matrices of Fig. 1 "
        "used non-overlapping 20 ms bins (shuffle_wc_nonoverlap.m).",
        "Significance was tested on the number of events passing, against "
        "5,000 datasets with time bins shuffled (p = (n + 1) / (r + 1)), "
        "not per event; it is not applied here.",
        "Code issues not reproduced: shuffle_wc_nonoverlap.m pads events "
        "with zeros that enter the real event's jump; the quadrant "
        "cumulative p counts an event once per grid cell; column-cycle "
        "offsets are shared by all events and include 0.",
        "The line score (25 cm band) is reported, not a criterion. Putative "
        "pyramidal cells only.",
    ),
)

WIDLOSKI_FOSTER_2022 = ReplayMethod(
    name="widloski_foster_2022",
    reference=(
        "Widloski, J., & Foster, D. J. (2022). Flexible rerouting of "
        "hippocampal replay sequences around changing barriers in the absence "
        "of global place field remapping. Neuron, 110(9), 1547-1558."
    ),
    score=None,
    segmentation=ReplaySegmentation(
        {
            "max_jump": 20.0,
            "method": "expected",
            "jump_rule": "drop_earlier",
            "max_spread": 10.0,
            "merge_max_time_gap": 0.05,
            "merge_max_distance": 20.0,
        },
        choose="any",
    ),
    criteria=(
        ReplayCriterion("segment_duration", ">", 0.1),
        ReplayCriterion("segment_dispersion", ">", 12.0),
    ),
    units="cm",
    decoding={"time_bin": 0.08, "time_step": 0.005, "position_bin": 2.0},
    notes=(
        "Time bins are kept when the animal is slower than 5 cm/s, the "
        "posterior spread is below 10 cm and the center-of-mass jump is "
        "below 20 cm; pass the speed rule as valid_time_bins. The deposited "
        "code gives each time bin the jump to the next one, so a jump "
        "rejects the earlier bin.",
        "Subsequences are merged across gaps below 50 ms and 20 cm; a "
        "replay lasts more than 100 ms and has a dispersion above 12 cm.",
        "The paper prints the spread as a product of the x and y deviations, "
        "which has units of area against a 10 cm threshold; the isotropic "
        "spread of TrajectoryMetrics is used.",
        "The 2022 method scans the whole immobility period rather than "
        "candidate events; applied to event windows, sequences that cross a "
        "window's edge are cut. Pass windows that hold the whole sequence.",
        "No per-event shuffle test in the 2022 paper.",
    ),
)

WIDLOSKI_FOSTER_2025 = dataclasses.replace(
    WIDLOSKI_FOSTER_2022,
    name="widloski_foster_2025",
    reference=(
        "Widloski, J., & Foster, D. J. (2025). Replay without sharp wave "
        "ripples in a spatial memory task. Nature Communications, 16, 10287. "
        "https://doi.org/10.1038/s41467-025-65181-5"
    ),
    nulls=("unit_identity",),
    n_shuffles=100,
    alpha=0.05,
    p_ties="exclude",
    p_comparison="<=",
    tested_quantities={"mean_spread": "less", "mean_mean_jump": "less"},
    decoding={
        "time_bin": 0.08,
        "time_step": 0.005,
        "position_bin": 2.0,
        "rate_map_smoothing_sd": 8.0,
        "prior": "uniform",
    },
    notes=(
        "Candidate events are found as in Widloski & Foster (2022), which "
        "the paper cites for the procedure (Methods, p. 11): time bins are "
        "kept when the animal is slower than 5 cm/s, the posterior spread is "
        "below 10 cm and the center-of-mass jump is below 20 cm (pass the "
        "speed rule as valid_time_bins); subsequences are merged across gaps "
        "below 50 ms and 20 cm; a candidate lasts more than 100 ms and has a "
        "dispersion above 12 cm. The deposited code gives each time bin the "
        "jump to the next one, so a jump rejects the earlier bin.",
        "Each candidate is decoded again 100 times with the rate maps of all "
        "decoding place cells permuted across cells "
        "(load_replayEvents_cellIDshuffle_sameEvents.m, randperm over every "
        "place cell: the unit_identity null with active_only=False). Its mean "
        "posterior spread over every time bin of the merged segment, and its "
        "mean center-of-mass jump over consecutive time bins, are compared "
        "with the shuffles'. The segmentation is not run on the shuffles.",
        "Each p-value is (k + 1) / 101, k the shuffles strictly smaller than "
        "the event (p_ties='exclude'), and both must be at most 0.05, as the "
        "code decides "
        "(Zenodo 15199609, load_replayEvents_cellIDshuffle_sameEvents.m lines "
        "78-79: (1 + nansum(shuf < obs)) / (1 + numShuffles); "
        "plot_replayEvents_rippleStats_allSessions.m line 927: "
        "replays_pvalue <= 0.05). The paper states 'the fraction of shuffle "
        "events less than the "
        "actual value' and p < 0.05; with 100 shuffles all these readings "
        "allow at most 4 smaller shuffles.",
        _TIES_EXCLUDED_NOTE,
        "The code leaves out zero jumps, between overlapping windows with "
        "the same spike counts. These decode to the same posterior under any "
        "permutation, so they are zero in the event and in every shuffle, "
        "and leaving them out rescales every mean alike: the p-value does "
        "not change. The code also counts the last jump twice (padding for "
        "the per-bin jump rule); that is not reproduced.",
        "The paper prints the spread as a product of the x and y deviations, "
        "which has units of area against a 10 cm threshold. The deposited "
        "compute_imageSpread.m takes the exponent as an argument, but the "
        "decoder that calls it is not deposited; the isotropic spread of "
        "TrajectoryMetrics is used, as in WIDLOSKI_FOSTER_2022.",
        "The bugs in load_replayEvents_cellIDshuffle.m (shuffled jumps "
        "computed from the p-value vector, l. 137, which makes every jump "
        "test pass; the wrong segment's time bins, l. 123) are in the "
        "session-level script that repeats the whole detection on cell-ID "
        "shuffles to count replays expected by chance (Supplementary "
        "Fig. 3C-D), not in the per-event test used for the published "
        "replays; they are not reproduced.",
        "The code tests every candidate. detect_replay reports one segment "
        "per window: the segments that meet the duration and dispersion "
        "criteria are tested from the longest down, and the first whose "
        "spread and jump are both significant is reported. Pass windows "
        "that hold the whole sequence, since the method scans the whole "
        "stopping period and a sequence that crosses a window's edge is cut.",
        "Decoding: 80 ms windows stepped by 5 ms, all of the session's place "
        "cells, 2 cm square bins and a uniform prior; rate maps from running "
        "faster than 10 cm/s, smoothed with an 8 cm SD Gaussian. Pass "
        "dt=0.08 so the shuffles are decoded with the windows' duration.",
    ),
)

MALLORY_2025 = ReplayMethod(
    name="mallory_2025",
    reference=(
        "Mallory, C. S., Widloski, J., & Foster, D. J. (2025). The time course "
        "and organization of hippocampal replay. Science, 387(6733), 541-548."
    ),
    score=weighted_correlation,
    score_options={"row_normalization": "none"},
    segmentation=ReplaySegmentation(
        {
            "max_jump": 0.4,
            "method": "map",
            "min_peak_probability": 5.0,
            "merge_max_time_gap": 0.05,
            "merge_max_distance": 0.4,
            "min_duration": 0.03,
        },
        relative_to={
            "max_jump": "track_length",
            "merge_max_distance": "track_length",
            "min_peak_probability": "chance",
        },
        rows="trajectory",
    ),
    criteria=(
        ReplayCriterion("segment_template_fraction", ">=", 0.5),
        ReplayCriterion("template_fraction", ">", 0.665),
        ReplayCriterion("score", ">", 0.6, absolute=True),
        ReplayCriterion("max_map_jump", "<", 0.4, relative_to="track_length"),
        ReplayCriterion("map_range", ">", 0.2, relative_to="track_length"),
        ReplayCriterion("n_active_cells", ">=", 10),
    ),
    units="cm",
    template_choice="most_posterior",
    exclude_end_distance=20.0,
    decoding={
        "time_bin": 0.02,
        "time_step": 0.005,
        "position_bin": 2.0,
        "templates": "the two running directions, decoded jointly",
    },
    notes=(
        "Pass each event's joint decode over the two running directions "
        "(decode_jointly). The tested template holds the most posterior over "
        "the event with 10 bins (20 cm) left out at each track end "
        "(filter_candidate_events.m).",
        "Segmentation from filter_candidate_events.m: MAP jumps below 40% of "
        "the track, peak above 5 times chance over both maps, runs merged "
        "across gaps below 50 ms and 40% of the track, runs of at least "
        "30 ms, longest kept. The code divides the merge distance by the "
        "bin size twice, halving it; the intended threshold is used.",
        "The code rejects the segment when the other map holds more "
        "posterior over its time bins: segment_template_fraction >= 0.5.",
        "The score and metrics use the segment's trajectory time bins only "
        "(load_candidateEvents_cm_new.m drops the NaN rows of the segment), "
        "at their own times; whether the code's weighted_correlation.m, "
        "which is not deposited, uses times or row numbers is unknown.",
        "Criteria from load_replay_criterion.m and the bioRxiv methods: more "
        "than 66.5% of the posterior in one map, weighted correlation above "
        "0.6 in absolute value, maximum MAP jump below 40% of the track, MAP "
        "range above 20% of the track, and at least 10 cells active in the "
        "event.",
        "The script that applies load_replay_criterion.m is not deposited. "
        "The directional rule is read as the |left - right| > 0.33 that "
        "filter_candidate_events.m stores for the whole event with 10 bins "
        "(20 cm) left out at each end, the same as a fraction above 0.665; "
        "the metrics script also computes fractions with 15 bins (30 cm) "
        "left out.",
        "The weighted correlation uses the template's columns of the joint "
        "posterior as weights (best_posterior in "
        "load_candidateEventMetricsDirectionalDecoding.m).",
        "load_replay_criterion.m sets a 50 ms duration threshold; measured "
        "from the start of the first 20 ms window to the end of the last, "
        "that is the segmentation's 30 ms between centers.",
    ),
)

WIKENHEISER_REDISH_2013 = ReplayMethod(
    name="wikenheiser_redish_2013",
    reference=(
        "Wikenheiser, A. M., & Redish, A. D. (2013). The balance of forward "
        "and backward hippocampal sequences shifts across behavioral states. "
        "Hippocampus, 23(1), 22-29. https://doi.org/10.1002/hipo.22049"
    ),
    score=fit_circular_sequence,
    nulls=("time_bin_permutation",),
    n_shuffles=10_000,
    alpha=0.05,
    p_count="k/n",
    p_ties="exclude",
    empty_time_bins="drop",
    criteria=(
        ReplayCriterion("n_active_cells", ">=", 3),
        ReplayCriterion("n_spikes", ">=", 5),
    ),
    decoding={"time_bin": 0.01, "position_bin": 4.0, "prior": "uniform"},
    notes=(
        "Circular mean of each 10 ms time bin's posterior on a circular "
        "track 80 cm across (64 bins of about 4 cm, uniform prior), steps "
        "between successive time bins taken the short way around the loop, "
        "and a line fit to their cumulative sum; its R² is tested against "
        "shuffles of time-bin order, 'the bootstrap procedure of Karlsson "
        "and Frank (2009)', p < 0.05. The slope's sign gives forward or "
        "backward replay. Pass the circular track (Environment.from_graph "
        "on a cycle graph); fit_circular_sequence lists the readings of the "
        "fit (wrapped steps, the first point at 0, regression on time, R² "
        "as the statistic).",
        "The number of shuffles is not stated; 10,000, Karlsson & Frank's "
        "count, is a choice made here.",
        "Only time bins with at least one spike were decoded: the others are "
        "dropped with their times, and steps are taken between successive "
        "decoded time bins.",
        "Events need at least 3 active cells firing at least 5 spikes in "
        "total (applied). Candidate events are 150 ms windows centered where "
        "ripple power (140-220 Hz) exceeded 1 SD above baseline, overlapping "
        "windows concatenated; event selection is not applied here.",
        "p = k / n < 0.05: the paper 'used the bootstrap procedure of "
        "Karlsson and Frank (2009) to identify statistically significant "
        "sequences' and kept 'sequences unlikely to have arisen by chance (p "
        "< 0.05)'; Karlsson & Frank's p is the share of shuffles with a "
        "larger R² (see KARLSSON_FRANK_2009). With 10,000 shuffles, k / n and "
        "(k + 1) / (n + 1) give the same verdict at 0.05. Ties do not count "
        "(p_ties='exclude'), as in Karlsson & Frank's 'greater than'.",
        _TIES_EXCLUDED_NOTE,
    ),
)

OLAFSDOTTIR_2015 = ReplayMethod(
    name="olafsdottir_2015",
    reference=(
        "Ólafsdóttir, H. F., Barry, C., Saleem, A. B., Hassabis, D., & "
        "Spiers, H. J. (2015). Hippocampal place cells construct reward "
        "related sequences through unexplored space. eLife, 4, e06063. "
        "https://doi.org/10.7554/eLife.06063"
    ),
    score=detect_trajectory_radon,
    score_options={"band": 20.0, "max_speed": 5000.0, "min_speed": 200.0},
    nulls=("unit_identity",),
    n_shuffles=1000,
    alpha=0.05,
    empty_time_bins="keep",
    criteria=(ReplayCriterion("n_active_cells", ">=", 7),),
    units="cm",
    decoding={
        "time_bin": 0.005,
        "position_bin": 1.0,
        "rate_map_smoothing_sd": 2.0,
        "prior": "uniform",
    },
    notes=(
        "The Bayesian line fit that corroborates the paper's rank-order "
        "preplay (Fig. 4): the mean over 5 ms time bins of the posterior "
        "within 20 cm of a line, speeds from 2 to 50 m/s in either "
        "direction, against 1,000 posteriors decoded again with the "
        "identities of the cells shuffled. Preplay when the best fit "
        "exceeded the 95th percentile of the shuffles; here p = (k + 1) / "
        "(n + 1) < 0.05, which allows at most 49 shuffles at least as high, "
        "the percentile rule up to interpolation at 50. How the percentile "
        "was computed is not stated and no code is public, so the count is "
        "the default; k / n < 0.05 would give the same verdict.",
        "Time bins without spikes are not mentioned. They are kept here, "
        "reading Eq. 3 as the mean over all n time bins of the decoded "
        "matrix; a choice made here. The lab's 2017 paper set them to zero, "
        "which for this score is the same as dropping them: "
        "dataclasses.replace(OLAFSDOTTIR_2015, empty_time_bins='drop'). With "
        "5 ms time bins most rows of an event are empty, so the choice "
        "matters more than in other recipes: the empty rows decode alike in "
        "the event and in every cell-identity shuffle, but they can change "
        "which line fits best.",
        "'Shuffling the identities of cells included in the event' is read "
        "as permuting every cell the decoder uses: pass the template's "
        "cells as spike_counts and encoding_models; a choice made here. "
        "Permuting only the cells active in the event, as Bush et al. "
        "(2022) of the same lab state, is the other reading: "
        "dataclasses.replace(OLAFSDOTTIR_2015, null_options={'unit_identity': "
        "{'active_only': True}}).",
        "Time bins where a line leaves the track score the median over "
        "positions of Davidson et al. (not stated in the paper). Start "
        "positions are searched densely rather than in 1 cm steps from -15 "
        "to 16 m, speeds rather than in 0.2 m/s steps.",
        "Measured on simulated events with no sequence (spikes from a new "
        "random position every 20 ms, 40 place cells on a 200 cm track, 99 "
        "shuffles): 18 of 150 events (12%) and 18 of 200 further events "
        "(9.0%) were replay, where an exact test gives 4% (at most 13 of "
        "150 in the 99% interval). The cell-identity shuffle alone calls "
        "too many events replay here; the cause has not been measured. The "
        "recipe keeps the paper's shuffle so results compare with the "
        "paper. Pinned by "
        "test_line_searches_call_random_events_replay_at_alpha[olafsdottir_2015] "
        "(tests/replay/test_more_published_recipes.py).",
        "Each arm was decoded with its own rate maps: 1 cm bins smoothed "
        "with a Gaussian of sigma 2 cm, speeds below 3 cm/s and the last "
        "20 cm of each arm excluded, cells with a peak of at least 0.5 Hz, "
        "five contiguous bins above their mean rate and a correlation of at "
        "least 0.3 between session halves. Events need at least 7 active "
        "cells (applied); candidate events, in which at least 15% of a "
        "template's cells fired within 300 ms bounded by 50 ms of silence, "
        "are event selection and not applied here.",
    ),
)

OLAFSDOTTIR_2016 = dataclasses.replace(
    OLAFSDOTTIR_2017,
    name="olafsdottir_2016",
    reference=(
        "Ólafsdóttir, H. F., Carpenter, F., & Barry, C. (2016). Coordinated "
        "grid and place cell replay during rest. Nature Neuroscience, 19(6), "
        "792-794. https://doi.org/10.1038/nn.4291"
    ),
    score_options={
        "band": 30.0,
        "max_speed": 5000.0,
        "min_speed": 100.0,
        "off_track": "zero",
        "min_on_track_fraction": 1 / 3,
        "zero_rows": "zero",
    },
    alpha=0.2,
    empty_time_bins="zero",
    criteria=(ReplayCriterion("active_fraction", ">=", 0.15),),
    template_choice="smallest_p",
    decoding={
        "time_bin": 0.01,
        "position_bin": 2.0,
        "templates": "inbound and outbound rate maps, decoded separately",
    },
    notes=(
        "Line fit of Davidson et al. (2009) as the paper's Supplementary "
        "Software runs it (decode_calcPosterior.m, lineTraj_decode.m, "
        "read): the posterior within 30 cm of a line (Eq. 2, d = 30 cm), "
        "where the code differs from the Online Methods the code is "
        "followed. Speeds from 1 to 50 m/s in either direction "
        "(lineTraj_decode.m:92, spdBnd = [100, 5000] cm/s; the Methods "
        "exclude speeds below 2 m/s); searched densely here, where the code "
        "steps 0.5 m/s and rounds line positions to 2 cm bins "
        "(lineTraj_reget_lnBnd.m:34).",
        "Beyond the track a line holds no probability: the code pads the "
        "posterior with zeros (lineTraj_decode.m:165, padarray), "
        "off_track='zero', where Davidson et al. give the median band mass. "
        "Lines whose centre lies on the track for fewer than a third of the "
        "event's time bins are dropped (lineTraj_decode.m:109 and 173, "
        "minLgth = size(pMat, 2) / 3), min_on_track_fraction=1/3.",
        "Time bins without spikes have a posterior of 0 "
        "(decode_calcPosterior.m:84) and the best band mass is divided by "
        "the summed probability (lineTraj_decode.m:187), the number of time "
        "bins with spikes: empty_time_bins='zero' with zero_rows='zero', "
        "whose score is the mean over every time bin, the code's times the "
        "share of time bins with spikes. That share is the same in an event "
        "and its shuffles, which keep its spike counts, so the best line "
        "and the p-value are the code's. The code's time bins run from the "
        "event's first ms to its last and add one more that counts only "
        "spikes exactly on its left edge (decode_calcPosterior.m:42-44, "
        "histc), almost always empty; that bin is not copied here.",
        "100 shuffles rotating each place cell's rate map by 1 to n_bins - 1 "
        "bins, decoded again; here shifts of 0 to n_bins - 1. 'Robust events, "
        "with an individual P-value of less than 0.2, were accepted as "
        "replay events', each event's goodness of fit compared with its "
        "shuffles' to 'estimate the probability of obtaining a given event "
        "by chance' (Online Methods). The Supplementary Software has no "
        "shuffle or p-value code, so p = k / 100 < 0.2 is inherited from "
        "OLAFSDOTTIR_2017, a reading of the text (no formula is given). It "
        "allows at most 19 shuffles at least as high, as (k + 1) / (n + 1) "
        "would. k counts shuffles that tie the event (p_ties='count', the "
        "default); neither the paper nor its code says how ties were "
        "counted.",
        "Supplementary Fig. 3 marks the 95th percentile of the shuffles as "
        "the threshold for significance, which contradicts the Methods and "
        "main text (p < 0.2 for the 1,826 replay events); the Methods are "
        "followed. The strongest events (p < 0.025) were a control: "
        "dataclasses.replace(OLAFSDOTTIR_2016, alpha=0.025), which with 100 "
        "shuffles allows at most 2 shuffles at least as high.",
        "Each event was decoded separately with inbound and outbound rate "
        "maps, each tested against its own shuffles, and took the direction "
        "with the lower p-value: template_choice='smallest_p', with no "
        "correction for the two directions. Pass a mapping of both "
        "directions' posteriors with encoding_models keyed alike.",
        "Events need activity from at least 15% of the recorded place cells "
        "(applied: pass the place cells' counts); the 'more than 5 cells' "
        "rule is the 2017 paper's. Candidate events (place-cell multi-unit "
        "activity in 1 ms bins smoothed with a 5 ms Gaussian, above its mean "
        "by 3 SD, at least 40 ms) are event selection, not applied here. "
        "Rate maps: 2 cm bins smoothed with a Gaussian of sigma 5 bins, "
        "speeds below 3 cm/s, the last 10 cm at either end and 5 cm around "
        "each corner excluded; place cells peak above 1 Hz with fields at "
        "least 20 cm long. How often a port of the code agrees with this "
        "recipe on the paper's rest candidates is in the "
        "neurospatial-reproductions repository (docs/olafsdottir_2016.md).",
    ),
)

JADHAV_2016 = dataclasses.replace(
    KARLSSON_FRANK_2009,
    name="jadhav_2016",
    reference=(
        "Jadhav, S. P., Rothschild, G., Roumis, D. K., & Frank, L. M. (2016). "
        "Coordinated excitation and inhibition of prefrontal ensembles "
        "during awake hippocampal sharp-wave ripple events. Neuron, 90(1), "
        "113-127. https://doi.org/10.1016/j.neuron.2016.02.010"
    ),
    n_shuffles=500,
    criteria=(ReplayCriterion("n_active_cells", ">=", 4),),
    template_choice="smallest_p",
    decoding={"time_bin": 0.015, "templates": "the four W-track trajectories"},
    notes=(
        "Karlsson & Frank (2009), as the paper cites it: 10,000 posterior "
        "samples per decoded 15 ms time bin, one regression of position on "
        "time, R² against 500 shuffles of time-bin order, p < 0.05. The "
        "score is given only by that citation.",
        "At least 4 CA1 cells spiking in the event (applied). The lineage "
        "code (JadhavLab/PrefrontalRipples) counts place cells (peak rate "
        "of at least 3 Hz): pass those cells' counts.",
        "Each of the four W-track trajectories is tested and the event takes "
        "the one with the smallest p-value, with no correction for four "
        "tests: template_choice='smallest_p'. The paper implies it ('a "
        "series of spatial locations on a trajectory', 'the corresponding "
        "trajectory'); Tang et al. (2017) from the same lab state it, and "
        "the lineage code does it. A choice made here. Pass a joint decode "
        "over the four trajectories (decode_jointly) or each trajectory's "
        "posterior.",
        "The position bin, rate-map smoothing and prior are not stated; the "
        "lineage uses 2 cm bins, a 4 cm SD Gaussian and a uniform prior.",
        "Time bins without spikes are dropped, by citation of Karlsson & "
        "Frank; the lineage code keeps the dropped bins' indices, as these "
        "keep their times.",
        "The lineage code (written for Shin & Jadhav 2024) draws 10,000 "
        "samples in total split by spike count, averages R² over 500 "
        "resamples and scores each of 1,500 shuffles once; the recipe "
        "follows the paper. Its p-value is the share of shuffles with a "
        "larger R² (jds_replay_decoding_CA1_M.m: sum(Res < srvalues) / "
        "length(srvalues), kept if below 0.05), as in Karlsson & Frank "
        "(2009), whose method the paper cites ('Only events with p < 0.05 "
        "criterion were considered as significant events'): p = k / n, "
        "inherited from KARLSSON_FRANK_2009. With 500 shuffles it gives the "
        "same verdict at 0.05 as (k + 1) / (n + 1). Ties do not count "
        "(p_ties='exclude', inherited): the lineage code counts sum(Res < "
        "srvalues), shuffles strictly above.",
        _TIES_EXCLUDED_NOTE,
        "Candidate events are SWRs (150-250 Hz, 3 SD, speed below 4 cm/s, "
        "SWRs within 1 s of another discarded); event selection is not "
        "applied here.",
    ),
)

TANG_2017 = dataclasses.replace(
    KARLSSON_FRANK_2009,
    name="tang_2017",
    reference=(
        "Tang, W., Shin, J. D., Frank, L. M., & Jadhav, S. P. (2017). "
        "Hippocampal-prefrontal reactivation during learning is stronger in "
        "awake compared with sleep states. Journal of Neuroscience, 37(49), "
        "11789-11805. https://doi.org/10.1523/JNEUROSCI.2291-17.2017"
    ),
    template_choice="smallest_p",
    decoding={
        "time_bin": 0.01,
        "position_bin": 2.0,
        "prior": "uniform",
        "templates": "the four W-track trajectories",
    },
    notes=(
        "Karlsson & Frank (2009) in 10 ms time bins: 10,000 posterior "
        "samples per decoded time bin, a regression of position on time-bin "
        "number, R² against 10,000 shuffles of time-bin order, p < 0.05; at "
        "least 5 active place cells (peak rate of at least 3 Hz; pass those "
        "cells' counts).",
        "Four posteriors, one per W-track trajectory (center to left, left "
        "to center, center to right, right to center); 'the decoded "
        "trajectory was determined as the one (among the four possible "
        "trajectories) with the lowest p value': template_choice="
        "'smallest_p', with no correction for four tests. Pass a joint "
        "decode over the four trajectories (decode_jointly) or each "
        "trajectory's posterior.",
        "Time bins without spikes are dropped, by citation of Karlsson & "
        "Frank, and keep their times; the lineage code keeps their indices.",
        "The paper states only 'p < 0.05 versus its shuffled data'; the "
        "p-value as the share of shuffles with a larger R² comes from Karlsson "
        "& Frank (2009), which it cites, and the lineage code "
        "(JadhavLab/PrefrontalRipples): p = k / n, inherited from "
        "KARLSSON_FRANK_2009. With 10,000 shuffles it gives the same verdict "
        "at 0.05 as (k + 1) / (n + 1). Ties do not count (p_ties='exclude', "
        "inherited), as in Karlsson & Frank's 'greater than'.",
        _TIES_EXCLUDED_NOTE,
        "Candidate events are SWRs (150-250 Hz, mean + 3 SD on at least one "
        "tetrode, speed below 4 cm/s) in which at least 5 place cells fired; "
        "event selection is not applied here.",
    ),
)

YAMAMOTO_TONEGAWA_2017 = dataclasses.replace(
    DAVIDSON_2009,
    name="yamamoto_tonegawa_2017",
    reference=(
        "Yamamoto, J., & Tonegawa, S. (2017). Direct medial entorhinal "
        "cortex input to hippocampal CA1 is crucial for extended quiet awake "
        "replay. Neuron, 96(1), 217-227. "
        "https://doi.org/10.1016/j.neuron.2017.09.017"
    ),
    nulls=("column_cycle",),
    n_shuffles=2000,
    alpha=0.05,
    decoding={"prior": "uniform"},
    notes=(
        "A reading of an under-specified method. The paper gives the replay "
        "score of Davidson et al. (2009), the mean over time bins of the "
        "posterior within D of a line, a 'column shuffle' of the posterior "
        "2,000 times, Monte Carlo p-values, and a uniform prior over "
        "position; nothing more.",
        "Unstated, each a choice made here: the band D and speed range, "
        "Davidson et al.'s 15 cm and up to 30 m/s with no minimum (the "
        "defaults of detect_trajectory_radon), since the score and the event "
        "detection cite Davidson et al.; alpha = 0.05 (about 12-15% of "
        "candidates were significant); p = (k + 1) / (n + 1), the usual "
        "Monte Carlo p-value; time bins without spikes kept; and time bins "
        "where a line leaves the track scored with Davidson et al.'s median.",
        "'Spatial column of PDF were randomly shuffled (column shuffle)' is "
        "read as Davidson et al.'s column cycle, each time bin's posterior "
        "shifted circularly in position. Other readings: time bins permuted "
        "(dataclasses.replace(..., nulls=('time_bin_permutation',))), or each "
        "column's values permuted, which is not available.",
        "The decoding time bin, position bin and rate-map smoothing are not "
        "stated (the 10 ms bins in the Methods are for multi-unit activity). "
        "Candidate events: ripple power above 3 SD and multi-unit activity "
        "peaking above 3 SD, extended to 1 SD; event selection is not "
        "applied here.",
    ),
)

FAROOQ_2019 = ReplayMethod(
    name="farooq_2019",
    reference=(
        "Farooq, U., Sibille, J., Liu, K., & Dragoi, G. (2019). Strengthened "
        "temporal coordination within pre-existing sequential cell "
        "assemblies supports trajectory replay. Neuron, 103(4), 719-733. "
        "https://doi.org/10.1016/j.neuron.2019.05.040"
    ),
    score=weighted_correlation,
    nulls=("time_bin_permutation",),
    n_shuffles=500,
    alpha=0.05,
    alternative="two-sided",
    use_absolute=False,
    criteria=(ReplayCriterion("n_active_cells", ">=", 5),),
    decoding={"time_bin": 0.02, "prior": "uniform"},
    notes=(
        "Weighted correlation of each frame against 500 permutations of its "
        "decoded time bins (the 'time-bin shuffle'); a significant sequence "
        "is 'above the 97.5th percentile or below the 2.5th percentile (for "
        "reverse sequences)'. Here the signed correlation is tested two-"
        "sided, p = 2 min(p_greater, p_less) < 0.05 with (k + 1) / (n + 1) "
        "on each side, which rejects with at most 11 shuffles at least as "
        "extreme on one side where the percentile rule allows about 12. "
        "How the percentile was computed is not stated and no code is "
        "public, so the count is the default.",
        "Each running direction was decoded and tested on its own: decode "
        "with one direction's rate maps (1 cm bins smoothed with a 5 cm "
        "Gaussian; the decoding position bin is not stated).",
        "Frames of 100-800 ms with at least 5 distinct neurons active "
        "(applied to the cells passed as spike_counts); frame detection is "
        "not applied here. The paper is inconsistent about the cells: the "
        "main text asks for 'a minimum of 5 distinct place cells', the STAR "
        "Methods for 'at least 5 distinct neurons' among all pyramidal "
        "cells. Pass the counts of the place cells or of every pyramidal "
        "cell, following one reading.",
        "Time bins without spikes are kept, a reading: the paper does not "
        "say how they are treated.",
        "The paper's sequence score rZ is the absolute weighted correlation "
        "z-scored against the shuffles' absolute values, (|r| - mean "
        "|r_shuffled|) / std |r_shuffled|: ShuffleTestResult.z_score of "
        "replay_significance with use_absolute=True (and "
        "alternative='greater'). The recipe's signed two-sided test reports "
        "the z-score of the signed r instead.",
        "The paper's main tests are on the data set, not on each frame: the "
        "share of frames passing |r| and maximum-jump thresholds against "
        "500 time-bin-shuffled data sets, 500 rate-matched Poisson data sets "
        "(make them with null_events(kind='rate_poisson') and decode them), "
        "and, as a check, data sets with each time bin's peak moved to a "
        "position drawn from the mean decoded posterior and kept 10 cm from "
        "the track's ends (the weighted column cycle: "
        "dataclasses.replace(FAROOQ_2019, nulls=('column_cycle_weighted',), "
        "null_options={'column_cycle_weighted': {'edge_exclusion': 10.0}}, "
        "units='cm'), so that detect_replay checks the 10 cm against the "
        "environment's units, "
        "with the session's candidate events as pseudo_event_pool). None of "
        "these is the per-frame test.",
    ),
)

MUESSIG_2019 = ReplayMethod(
    name="muessig_2019",
    reference=(
        "Muessig, L., Lasek, M., Varsavsky, I., Cacucci, F., & Wills, T. J. "
        "(2019). Coordinated emergence of hippocampal replay and theta "
        "sequences during post-natal development. Current Biology, 29(5), "
        "834-840. https://doi.org/10.1016/j.cub.2019.01.005"
    ),
    score=detect_trajectory_radon,
    score_options={"band": 12.5, "max_speed": 2500.0, "min_speed": 0.0, "wrap": True},
    nulls=("unit_identity",),
    n_shuffles=500,
    alpha=0.05,
    units="cm",
    template_choice="max_score",
    decoding={
        "time_bin": 0.02,
        "time_step": 0.01,
        "position_bin": 2.5,
        "rate_map_smoothing_sd": 5.0,
        "templates": "clockwise and counterclockwise rate maps, decoded separately",
    },
    notes=(
        "Summed posterior under 'a linear band, 25 cm wide', read as the "
        "band's full width: a half-width (band) of 12.5 cm, a choice made "
        "here (the Barry lab, of the same lineage, calls a 30 cm band 'the "
        "width of the trajectory (60cm)'); a 25 cm half-width is the other "
        "reading. Lines start every 2.5 cm, with speeds of 0 to 25 m/s in "
        "50 cm/s steps in either direction (searched densely here). The sum "
        "and the mean over time bins give the same best line and p-value.",
        "Lines with speed 0 are searched: events representing a single "
        "location ('stationary events') are part of the paper's results.",
        "The square track is a closed loop, and bands wrap around its first "
        "and last spatial bins: wrap=True. Pass the track built with "
        "Environment.from_graph with an edge_order that closes the loop.",
        "Each event is decoded separately with clockwise and "
        "counterclockwise rate maps; the best fit over both is the event's "
        "score, and each shuffle's score is the best over both directions, "
        "each shuffled independently, not yoked to the direction of the "
        "event's best fit (after Silva et al. 2015): "
        "template_choice='max_score'. Pass a mapping of both posteriors, "
        "with encoding_models keyed alike.",
        "500 cell-identity shuffles (spikes matched to rate maps at random, "
        "decoded again); significant when the best fit exceeded the 95th "
        "percentile of the shuffles: here p = (k + 1) / (n + 1) < 0.05, at "
        "most 24 shuffles at least as high. How the percentile was computed "
        "is not stated (code on request), so the count is the default.",
        "The 'map shuffle' (each rate map given its own random offset, "
        "decoded again) was an alternative test of significance (Figs. "
        "S3D-S3F), not the per-event definition: "
        "dataclasses.replace(MUESSIG_2019, nulls=('place_field_circular',)). "
        "Its offset range is not stated; here 0 to n_bins - 1.",
        "Time bins without spikes are not mentioned; they are kept.",
        "Rate maps from 5 s epochs of constant clockwise or counterclockwise "
        "running, 2.5 cm bins smoothed with a 5 cm SD Gaussian, speeds below "
        "2.5 cm/s excluded; ensembles with more than 25 complex-spike cells "
        "firing more than 75 spikes during the run and a median decoding "
        "error below 10 cm. Candidate events are multi-unit bursts of "
        "100-750 ms overlapping a sharp-wave ripple at rest; ensemble and "
        "event selection are not applied here.",
    ),
)

SHIN_2019 = dataclasses.replace(
    KARLSSON_FRANK_2009,
    name="shin_2019",
    reference=(
        "Shin, J. D., Tang, W., & Jadhav, S. P. (2019). Dynamics of awake "
        "hippocampal-prefrontal replay for spatial learning and "
        "memory-guided decision making. Neuron, 104(6), 1110-1125. "
        "https://doi.org/10.1016/j.neuron.2019.09.012"
    ),
    n_shuffles=1500,
    template_choice="smallest_p",
    decoding={
        "time_bin": 0.01,
        "position_bin": 2.0,
        "rate_map_smoothing_sd": 4.0,
        "prior": "uniform over position and trajectory",
        "templates": "the four W-track trajectories",
    },
    notes=(
        "10,000 posterior samples per decoded 10 ms time bin, a regression "
        "of position on time-bin number, R² against 1,500 shuffles of "
        "time-bin order, p < 0.05; at least 5 active place cells (peak rate "
        "of at least 3 Hz; pass those cells' counts).",
        "One decoder over the four W-track trajectories with a uniform "
        "prior over position and trajectory; 'we considered the trajectory "
        "with the lowest p value ... as the replay trajectory (instead of "
        "the one with the highest summed posterior probability)': "
        "template_choice='smallest_p', with no correction for four tests. "
        "Pass the joint decode over the four trajectories (decode_jointly).",
        "Outside the recipe: the place-field templates leave out positions "
        "within 15 cm of the reward wells (main results were similar "
        "without), so decode on trajectories without those bins; and only "
        "SWRs of at least 50 ms were candidate events, an event-selection "
        "rule not applied here.",
        "Time bins without spikes are dropped, by citation of Karlsson & "
        "Frank, and keep their times.",
        "No code of the 2019 paper is public. The lab's replay script "
        "jds_replay_decoding_CA1_M.m (JadhavLab/PrefrontalRipples, written "
        "for Shin & Jadhav 2024) decodes sleep SWRs (15 ms bins, no well "
        "cut); only its line fit is compared here: it draws 10,000 samples in "
        "total split by spike count, averages R² over 500 resamples and "
        "scores each shuffle once. The recipe follows the paper's text. The "
        "paper says only that 'the p value was calculated based on a Monte "
        "Carlo shuffle'; the p-value as the share of shuffles with a larger "
        "R² comes from Karlsson & Frank (2009), which it cites, and that "
        "script (replay.m line 285: pvalue = sum(Res < srvalues) / "
        "length(srvalues); line 289: if minP < 0.05). p = k / n < 0.05, "
        "inherited from KARLSSON_FRANK_2009; with 1,500 shuffles both k / n "
        "< 0.05 and (k + 1) / (n + 1) < 0.05 hold exactly when k <= 74, so "
        "the count changes no verdict, only the reported p-value. Ties do not "
        "count (p_ties='exclude', inherited): Res < srvalues counts shuffles "
        "strictly above.",
        _TIES_EXCLUDED_NOTE,
        "How often that script's line fit agrees with this recipe on Shin et "
        "al.'s own data is in the neurospatial-reproductions repository "
        "(docs/shin_2019.md).",
    ),
)

BHATTARAI_2020 = ReplayMethod(
    name="bhattarai_2020",
    reference=(
        "Bhattarai, B., Lee, J. W., & Jung, M. W. (2020). Distinct effects of "
        "reward and navigation history on hippocampal forward and reverse "
        "replays. Proceedings of the National Academy of Sciences, 117(1), "
        "689-697."
    ),
    score=fit_linear_trajectory,
    score_options={"method": "map"},
    nulls=("time_bin_circular",),
    n_shuffles=1000,
    alpha=0.05,
    p_count="k/n",
    p_ties="exclude",
    empty_time_bins="drop",
    criteria=(ReplayCriterion("n_active_cells", ">=", 5),),
    units="cm",
    decoding={
        "time_bin": 0.02,
        "time_step": 0.01,
        "position_bin": 2.0,
        "rate_map_smoothing_sd": 6.0,
        "rate_map_speed": 4.0,
    },
    notes=(
        "SI Appendix, 'Replay events': a linear regression of decoded (MAP) "
        "position on time-bin number gives R²; 'The R2 value was then compared "
        "to 1000 shuffled R2 values, that were obtained by circularly shifting "
        "the decoded positions in time by random numbers of bins'; p is the "
        "proportion of shuffles with a larger R², and P < 0.05 is replay.",
        "The shifts are 1 to n - 1 bins for an event of n time bins, drawn "
        "1,000 times; p = k / 1,000 < 0.05, as the SI counts: 'The "
        "proportion of shuffles with R2 values greater than the actual R2 "
        "value was considered to be the P-value for the candidate event. An "
        "event was considered as a significant replay if P < 0.05'. Ties do "
        "not count (p_ties='exclude'): only shuffles with a greater R² are "
        "in k. Shifts repeat, so with fewer than 20 time bins p < 0.05 needs "
        "no shift to score higher than the event. An event with no order then passes "
        "about one time in n if its time bins are independent, and up to about "
        "twice that when neighbouring bins share spikes.",
        _TIES_EXCLUDED_NOTE,
        "Time bins without spikes: not stated. They are dropped with their "
        "times, as Wu et al. (2017) and Karlsson & Frank (2009) do, since with "
        "no spike the MAP names the position of lowest summed rate.",
        "Decode with the current block's place cells and rate maps, from "
        "forced-choice and correct free-choice trials, on the linear path of "
        "the block's correct sequence, as the paper does; pass those cells' "
        "spike counts. 'Five or more place cells' is part of a candidate "
        "event's definition and is applied here to the event's time bins, so "
        "they must reach its last spike, or a candidate can fail for a cell "
        "only that spike holds.",
        "The direction and strength of a replay were measured separately, with "
        "a weighted correlation of time and position over posterior values "
        "above 0.01; it plays no part in the verdict. Session sets whose "
        "median decoding error exceeded 20 cm were excluded (3 of 28).",
    ),
)

BUSH_2022 = ReplayMethod(
    name="bush_2022",
    reference=(
        "Bush, D., Ólafsdóttir, H. F., Barry, C., & Burgess, N. (2022). "
        "Ripple band phase precession of place cell firing during replay. "
        "Current Biology, 32(1), 64-73. "
        "https://doi.org/10.1016/j.cub.2021.10.033"
    ),
    score=detect_trajectory_radon,
    score_options={"band": 15.0, "max_speed": 5000.0, "min_speed": 100.0},
    nulls=("unit_identity",),
    null_options={"unit_identity": {"active_only": True}},
    n_shuffles=100,
    alpha=0.05,
    empty_time_bins="drop",
    criteria=(
        ReplayCriterion("n_active_cells", ">=", 5),
        ReplayCriterion("active_fraction", ">=", 0.15),
    ),
    units="cm",
    decoding={
        "time_bin": 0.01,
        "position_bin": 2.0,
        "rate_map_smoothing_sd": 10.0,
        "templates": "outbound and inbound rate maps",
    },
    notes=(
        "The line search, citing Davidson et al. (2009) for the fit (and "
        "Ólafsdóttir et al. 2015 for the decoding and fitting procedure): "
        "'the linear fit ... which maximizes the summed probability under a "
        "line of fifteen spatial bins in width (i.e., 30cm), testing all "
        "potential spatial bins as a starting point and movement speeds of "
        "100 to 5000 cm/s in steps of 50 cm/s, in either forward or reverse "
        "directions along the track'. Speeds and start positions are "
        "searched densely here; time bins where a line leaves the track "
        "score the median over positions of Davidson et al. (not stated).",
        "The band is a choice made here: 30 cm read as the band's full "
        "width, so band (a half-width) is 15 cm. The same lab's 2016 and "
        "2017 papers score the posterior within d = 30 cm of the line (a 60 "
        "cm band; OLAFSDOTTIR_2016, OLAFSDOTTIR_2017), and the Barry-lab "
        "line-search code counts its y_range bins on each side of the line, "
        "so a 30 cm half-width is as plausible: "
        "dataclasses.replace(BUSH_2022, score_options={"
        "**BUSH_2022.score_options, 'band': 30.0}).",
        "'We decoded location independently in each time bin where at least "
        "one spike was fired by any cell', and the fit score is 'the average "
        "summed probability per time bin': time bins without spikes are "
        "dropped, keeping their times.",
        "'We shuffled the identity of active cells within each event 100 "
        "times ... An event is considered to be significant if the true fit "
        "score exceeds the 95th percentile of the fit score distribution': "
        "null_options={'unit_identity': {'active_only': True}}, decoded "
        "again. Here p = (k + 1) / (n + 1) < 0.05 allows at most 4 of the "
        "100 shuffles at least as high, where a percentile rule allows "
        "about 5. The paper reports no original code, so how the percentile "
        "was computed is unknown and the count is the default.",
        "'We excluded any events during which < 5 or 15% of all pyramidal "
        "cells were active (whichever is the larger)': at least 5 active "
        "cells and 15% of the cells passed (applied). The decoder 'includes "
        "all putative pyramidal cells, whether or not they have a place "
        "field on the track', so pass every putative pyramidal cell as "
        "spike_counts and encoding_models.",
        "Decoding: 'consecutive time bins of T = 10ms throughout the replay "
        "event, starting at the time of the first spike fired by any cell'. "
        "Rate maps: 'dwell time and the total number of spikes fired at "
        "running speeds of >= 10cm/s in 2cm bins ... smoothed using a "
        "Gaussian kernel with standard deviation of 5 bins', spikes in the "
        "final 10 cm at either end and 5 cm around each corner left out, "
        "with 'separate rate maps for runs in the outbound and inbound "
        "directions'. How the two directions are combined for replay is not "
        "stated: run the recipe on each direction's decode.",
        "Measured on simulated events with no sequence (spikes from a new "
        "random position every 20 ms, 40 place cells on a 200 cm track, 99 "
        "shuffles): 14 of 150 events (9.3%) and 10 of 200 further events "
        "(5.0%) were replay, where an exact test gives 4% (at most 13 of "
        "150 in the 99% interval); 24 of 350 together is 6.9% (99% "
        "interval 3.8 to 11.1%; binomial p = 0.013 against 4%). The excess "
        "is weak, and smaller than for OLAFSDOTTIR_2015, which permutes "
        "every cell; another set of 150 events could fall within the "
        "interval. Its cause has not been measured. The recipe keeps the paper's shuffle so results "
        "compare with the paper. Pinned by "
        "test_line_searches_call_random_events_replay_at_alpha[bush_2022] "
        "(tests/replay/test_more_published_recipes.py).",
        "Candidate events are periods of multi-unit activity or ripple-band "
        "amplitude (Z >= 0 with a peak Z >= 3, merged across gaps of 40 ms "
        "or less, longer than 40 ms) with a median running speed of at most "
        "10 cm/s and a duration of at most 0.5 s; event selection is not "
        "applied here.",
    ),
)

HARVEY_2023 = ReplayMethod(
    name="harvey_2023",
    reference=(
        "Harvey, R. E., Robinson, H. L., Liu, C., Oliva, A., & "
        "Fernandez-Ruiz, A. (2023). Hippocampo-cortical circuits for "
        "selective memory encoding, routing, and replay. Neuron, 111(13), "
        "2076-2090. https://doi.org/10.1016/j.neuron.2023.04.015"
    ),
    score=weighted_correlation,
    nulls=("column_cycle",),
    n_shuffles=1000,
    alpha=0.05,
    use_absolute=True,
    empty_time_bins="zero",
    criteria=(
        ReplayCriterion("n_active_cells", ">=", 5),
        ReplayCriterion("empty_fraction", "<=", 0.5),
    ),
    decoding={
        "time_bin": 0.02,
        "position_bin": 3.0,
        "rate_map_smoothing_sd": 3.0,
        "prior": "uniform",
    },
    notes=(
        "Weighted correlation of the posterior against 1,000 shuffles "
        "circularly shifting each time bin's posterior; p = (k + 1) / (n + "
        "1) < 0.05 with k the shuffles whose |r| is at least the event's. "
        "The paper says 'replay scores higher than the observed score'; the "
        "authors' code (ryanharvey1/ripple_heterogeneity, "
        "get_significant_events with tail='both') compares |r|, so forward "
        "and reverse replay both count, and counts with the +1 "
        "(ripple_heterogeneity/utils/functions.py @ bcaf142, lines 879 and "
        "886: r = sum(|shuffled| >= |score|), pvalues = (r + 1) / (n + 1)), "
        "the default count.",
        "Time bins without spikes have no posterior in the authors' decoder "
        "(nelpy) and are set to 0 before scoring, so they carry no weight: "
        "empty_time_bins='zero'.",
        "At least 5 active pyramidal cells with a peak rate of at least 1 Hz "
        "and a peak-to-mean ratio of 1 (1.5 and at least 100 running spikes "
        "in the code): pass those cells' spike counts. Events with more than "
        "50% of their time bins without spikes are discarded, so at most "
        "half is kept (applied); the code keeps only events below 50%.",
        "Code differences not followed: the code's default is 1,500 "
        "shuffles (the paper states 1,000), and it shifts each time bin by "
        "1 to n_bins - 1 bins (here 0 to n_bins - 1). With 1,000 shuffles, "
        "the code's p <= 0.05 in some scripts and the paper's p < 0.05 "
        "select the same events.",
        "One decoder per running direction (rate maps in 3 cm bins smoothed "
        "with a 3 cm SD Gaussian, speeds above 4 cm/s): decode each event "
        "with each direction's maps, test each, and call it replay if either "
        "is.",
        "The paper's alternative check, the posterior within a 21 cm band "
        "of a line fit to the decoded positions, is HARVEY_2023_LINE.",
        "Candidate events are sharp-wave ripples; sessions with a median "
        "running decoding error of 25 cm or more, or a decoding accuracy "
        "that does not beat circular spike-time shuffles, were excluded. "
        "Event and session selection are not applied here.",
    ),
)

LIU_2023 = ReplayMethod(
    name="liu_2023",
    reference=(
        "Liu, C., Todorova, R., Tang, W., Oliva, A., & Fernandez-Ruiz, A. "
        "(2023). Associative and predictive hippocampal codes support "
        "memory-guided behaviors. Science, 382(6668), eadi8237. "
        "https://doi.org/10.1126/science.adi8237"
    ),
    score=detect_trajectory_radon,
    score_options={"band": 22.5, "max_speed": None, "line_ends": "on_track"},
    nulls=("column_cycle",),
    n_shuffles=500,
    alpha=0.05,
    p_count="k/n",
    units="cm",
    decoding={
        "time_bin": 0.02,
        "position_bin": 1.5,
        "templates": "OFF and ON running directions, decoded and tested separately",
    },
    notes=(
        "Mean over 20 ms time bins of the posterior within 22.5 cm of a line "
        "(Davidson et al. 2009), against 500 shuffles shifting each time "
        "bin's posterior along the track by a random distance; significant "
        "when the score exceeds 95% of the shuffles ('An event with a score "
        "exceeding the scores of 95% of its shuffled scores was considered "
        "significant'). p = k / 500 with k shuffles at least as high, as "
        "the authors' code counts (ayalab1/neurocode v1.0.0 @ 4b33b2a, "
        "reactivation/FindReplayScore.m line 292: p = "
        "sum(rShuffled>=r)/nShuffles). The cut is not in that code: p < 0.05 "
        "(k <= 24) is kept; 'exceeding the scores of 95%' could also allow k "
        "= 25.",
        "Lines start and end on the track at the first and last time bins, "
        "as in the code's line family (every start bin to every end bin): "
        "line_ends='on_track', a choice made here from the code, since the "
        "paper gives no speed range. Speeds are then bounded by the track's "
        "length over the event's duration (max_speed=None), stationary lines "
        "included, and band beyond the track's ends holds the time bin's "
        "median posterior, as the code pads it.",
        "The code shifts the band sums rather than the posterior, by "
        "round(rand * (n_bins - 1)) bins (0 and n_bins - 1 at half weight); "
        "here each posterior row is shifted by 0 to n_bins - 1 bins, "
        "uniformly.",
        "OFF and ON running directions were decoded with their own rate maps "
        "and scored independently: run the recipe on each direction's "
        "decode. Rate maps on 1.5 cm bins (the 300 cm track in 200 bins), "
        "speeds above 4 cm/s; the code smooths them with 5 bins (7.5 cm), "
        "which the paper does not state.",
        "The code's decoder (ReconstructPosition.m) uses an occupancy prior "
        "by default and leaves time bins without spikes uniform over "
        "position. To match, decode with the occupancy as prior and set the "
        "posterior rows of time bins without spikes to 1 / n_bins before "
        "detect_replay; the column-cycle shuffles do not decode again, so "
        "this reproduces the code exactly. A Poisson decoder does not give "
        "such time bins a uniform row by itself, even with a uniform prior: "
        "with no spikes the posterior is the prior times exp(-dt * the "
        "cells' summed rate at x), flat only where the summed rate is flat.",
        "Trajectory events (weighted correlation above 0.6 and a maximum "
        "jump below 75 cm), compared in number with 500 cell-identity-"
        "shuffled surrogates over a grid of thresholds, are a test of the "
        "data set, not of each event; not applied here.",
        "Candidate events: pyramidal-cell rate above its mean with a peak "
        "more than 2 SD above it, 100-500 ms, overlapping an independently "
        "detected SWR; event selection is not applied here.",
        "Measured on simulated events with no sequence (spikes from a new "
        "random position every 20 ms, 40 place cells on a 200 cm track, 99 "
        "shuffles): 242 of 5,000 events (4.8%) were replay, where an exact "
        "test gives 4%, and 1,056 (21.1%) had p < 0.2, where it gives 19%. "
        "The column-cycle shuffle with this line search calls slightly too "
        "many events replay, about 1.1 to 1.2 times the nominal rate; the "
        "cause has not been measured. No test pins these counts: the "
        "150-event test of this recipe cannot see an excess this small.",
    ),
)

SOULA_2023 = ReplayMethod(
    name="soula_2023",
    reference=(
        "Soula, M., Maslarova, A., Harvey, R. E., Valero, M., Brandner, S., "
        "Hamer, H., Fernández-Ruiz, A., & Buzsáki, G. (2023). Interictal "
        "epileptiform discharges affect memory in an Alzheimer's disease "
        "mouse model. Proceedings of the National Academy of Sciences, "
        "120(34), e2302676120. https://doi.org/10.1073/pnas.2302676120"
    ),
    score=regression_line_score,
    score_options={"band": 10.5},
    nulls=("column_cycle",),
    n_shuffles=1000,
    alpha=0.05,
    empty_time_bins="zero",
    criteria=(
        ReplayCriterion("n_active_cells", ">=", 5),
        ReplayCriterion("empty_fraction", "<=", 0.5),
    ),
    units="cm",
    decoding={"time_bin": 0.02, "position_bin": 3.0, "prior": "uniform"},
    notes=(
        "'Linear regression was used to fit a line to the posterior "
        "probability distribution. A Bayesian replay score for a given event "
        "was defined as the sum probability mass under the fit line within a "
        "bandwidth (21 cm)', against 1,000 shuffles 'circularly shifting each "
        "column of the posterior probability matrix by a random amount'; p = "
        "(k + 1) / (n + 1) < 0.05 with k the shuffles scoring at least the "
        "event (the paper: 'higher than the observed score'). The paper "
        "gives no formula and no Soula code is public, so the count is the "
        "default; the co-author's code for Harvey et al. (2023) counts the "
        "same way.",
        "The line is read as the least-squares line of each time bin's most "
        "likely position on time, as the same co-author's code does for "
        "Harvey et al. 2023 (nelpy's trajectory_score_array, which regresses "
        "the MAP bin on the time-bin number); no Soula-specific code was "
        "read. A search for the line holding the most posterior (Davidson et "
        "al. 2009, detect_trajectory_radon with band 10.5) is another reading "
        "of 'fit a line', not followed.",
        "Band: 21 cm read as the full width, the 2w + 1 = 7 bins of 3 cm the "
        "code sums around the line (w = 3), so band (a half-width) is 10.5 "
        "cm. The code rounds the line to a bin and wraps the band around the "
        "track's ends (each time bin's posterior is shifted circularly); "
        "here band past an end holds nothing. "
        "score_options={'band': 10.5, 'wrap_band': True} wraps it as the "
        "code does; with the line on bin centers the two then agree.",
        "Time bins without spikes have no posterior in nelpy: set to zero "
        "here (empty_time_bins='zero') and left out of the line and of the "
        "mean band mass, for the event and each shuffle alike. The co-author's "
        "code leaves them out of the event's score only; in its shuffles a "
        "time bin without spikes enters the line fit at MAP bin 0 (see "
        "HARVEY_2023_LINE). Not reproduced.",
        "At least five active pyramidal cells with a peak rate of at least 1 "
        "Hz and a peak-to-mean ratio of 1.5: pass those cells' spike counts. "
        "Events with more than 50% of their time bins without spikes are "
        "discarded, so at most half is kept (applied).",
        "Candidate events are SWRs (30-100 ms) in home-cage sleep; sessions "
        "with a median running decoding error of 25 cm or more (speed > 3 "
        "cm/s) were excluded. Event and session selection are not applied "
        "here.",
    ),
)

HARVEY_2023_LINE = dataclasses.replace(
    SOULA_2023,
    name="harvey_2023_line",
    reference=HARVEY_2023.reference,
    decoding=HARVEY_2023.decoding,
    notes=(
        "The paper's 'alternative approach' (STAR Methods, 'Detection of "
        "replay'): 'linear regression to fit a line to the posterior "
        "probability distribution. A Bayesian replay score for a given event "
        "was defined as the sum probability mass under the fit line within a "
        "bandwidth (21 cm)', with the same 1,000 column-cycle shuffles, alpha "
        "and event rules as its weighted correlation (HARVEY_2023).",
        "The authors' code (ryanharvey1/ripple_heterogeneity, "
        "replay/score.py) scores nelpy's trajectory_score_array(w=3, "
        "normalize=True): the least-squares line of the MAP bin on the "
        "time-bin number, rounded to bins, and the posterior in the 7 bins "
        "of 3 cm around it (21 cm, so band is 10.5 cm), averaged over the "
        "time bins with a posterior. The band wraps around the track's ends "
        "in the code; here band past an end holds nothing. "
        "score_options={'band': 10.5, 'wrap_band': True} wraps it as the "
        "code does.",
        "Code differences not followed: 1,500 shuffles by default (the paper "
        "states 1,000), each time bin shifted by 1 to n_bins - 1 bins "
        "(null_options={'column_cycle': {'exclude_zero_shift': True}}), and "
        "the replay-participation scripts select replay with this score "
        "against time-bin permutations (nulls=('time_bin_permutation',)), "
        "which the paper does not state.",
        "Time bins without spikes have no posterior in nelpy: set to zero "
        "here (empty_time_bins='zero') and left out of the line and of the "
        "mean band mass, for the event and each shuffle, which the paper "
        "scores alike. The code leaves them out of the event's score only: "
        "its weighted correlation, run between the event's score and the "
        "shuffles (trajectory_score_bst), sets the event's missing "
        "posterior to 0 in place, so in each shuffle a time bin without "
        "spikes enters the line fit at MAP bin 0 (it still adds no band "
        "mass, and the mean is still over the time bins with spikes). Not "
        "reproduced.",
        "At least 5 active pyramidal cells with a peak rate of at least 1 Hz "
        "and a peak-to-mean ratio of 1 (1.5 and at least 100 running spikes "
        "in the code): pass those cells' spike counts. Events with more than "
        "50% of their time bins without spikes are discarded (applied).",
        "One decoder per running direction: decode each event with each "
        "direction's maps and test each. Candidate events are sharp-wave "
        "ripples; session selection (median running decoding error below 25 "
        "cm) is not applied here.",
    ),
)

CHANG_2025 = ReplayMethod(
    name="chang_2025",
    reference=(
        "Chang, H., Tang, W., Wulf, A. M., Nyasulu, T., Wolf, M. E., "
        "Fernandez-Ruiz, A., & Oliva, A. (2025). Sleep microstructure "
        "organizes memory replay. Nature, 637(8048), 1161-1169. "
        "https://doi.org/10.1038/s41586-024-08340-w"
    ),
    score=weighted_correlation,
    nulls=("column_cycle",),
    n_shuffles=1000,
    alpha=0.05,
    p_count="k/n",
    p_ties="exclude",
    alternative="two-sided",
    use_absolute=False,
    empty_time_bins="zero",
    criteria=(ReplayCriterion("n_active_cells", ">=", 5),),
    template_choice="smallest_p",
    decoding={
        "time_bin": 0.01,
        "prior": "uniform over position and trajectory",
        "templates": "left and right T-maze trajectories, decoded jointly",
        "rate_map_speed": 2.0,
    },
    notes=(
        "'a weighted correlation was calculated for the posterior "
        "probability matrix of each trajectory, and the significance was "
        "assessed by circularly shifting the time-bins of the posterior "
        "probability matrix (n = 1000 times). A sequence was considered "
        "significant if its weighted correlation exceeded the 97.5th "
        "percentile or was below the 2.5th percentile (for reverse "
        "sequences) of the shuffled distributions (i.e., p < 0.025)': the "
        "signed r tested two-sided at alpha = 0.05 against column cycles "
        "(each time bin's posterior shifted along the track, as the code "
        "does). p = k / n, as the code counts (pupil_project @ aef17a1, "
        "replayHSEseq_decoding_CA1_slidingwin_linfittingR2.m lines 359-361: "
        "sum(rvalues < srvalues) / length(srvalues), or > for a negative r; "
        "line 370: pvalue_r < 0.025), here doubled for the two-sided test "
        "(2 k / n < 0.05 is k / n < 0.025 in the smaller tail). Ties do not "
        "count (p_ties='exclude'), as the code's strict < and > say.",
        _TIES_EXCLUDED_NOTE,
        "'If more than one trajectory type were significant, the trajectory "
        "with the lowest p-value was considered as the replayed trajectory': "
        "template_choice='smallest_p', not corrected for the two "
        "trajectories, as in the paper.",
        "The decoder is joint over position and trajectory with a uniform "
        "prior: pass decode_jointly(...) as the event with both "
        "trajectories' rate maps. The paper does not say how 'the posterior "
        "probability matrix of each trajectory' is weighted; the code "
        "(replayHSEseq_decoding_CA1_slidingwin_linfittingR2.m) takes the "
        "trajectory's rows of the joint posterior and normalizes each time "
        "bin to sum to 1 before the weighted correlation, for the event and "
        "its shuffles, so every time bin weighs the same. That is followed "
        "(the default row_normalization='per_time_bin'); with a uniform "
        "prior it equals a separate decode of the trajectory. The other "
        "reading, the trajectory's share of the joint posterior as weights, "
        "so that time bins it explains less weigh less, is "
        "score_options={'row_normalization': 'none'}.",
        "Each candidate event was 'divided into 10-ms non-overlapping bins'. "
        "Time bins without spikes are set to zero (empty_time_bins='zero'), "
        "as the code shifts only time bins with spikes; the paper does not "
        "say. At least 5 active cells (the paper's 'at least 5 place cells "
        "fired', applied to the event's cells given).",
        "Code differences not followed (pupil_project, "
        "replayHSEseq_decoding_CA1_slidingwin_linfittingR2.m): 20 ms windows "
        "stepped by 10 ms; 500 shuffles of 1 to n_bins - 1 bins; p = k / n "
        "with k shuffles strictly beyond the event, one-sided in the "
        "direction of r's sign; among significant trajectories the largest "
        "|r|; cells with a peak rate of at least 3 Hz, counted for a "
        "trajectory above 2 Hz there; and an event must also pass a "
        "Davidson-type line test (p < 0.025: band of 2 bins of 2 cm on each "
        "side, 100 log-spaced speeds of 100 to 10,000 cm/s in both "
        "directions, mean band mass over the time bins with spikes), which "
        "one method cannot express (it tests one score). Nearest variant: "
        "dataclasses.replace(CHANG_2025, n_shuffles=500, "
        "null_options={'column_cycle': {'exclude_zero_shift': True}}) on 20 "
        "ms windows stepped by 10 ms (sum adjacent 10 ms counts and decode "
        "with dt=0.02), still without the line test.",
        "Rate maps: speed above 2 cm/s, 100 linear bins per trajectory, "
        "Gaussian SD of 1 bin. Candidate events are high-synchrony events "
        "(1 ms bins smoothed with a 15 ms SD Gaussian, above 3 SD, at least "
        "50 ms, overlapping an SWR, immobility below 1 cm/s); event "
        "selection is not applied here.",
    ),
)

LIU_2023_BIAS = BiasSequenceMethod(
    name="liu_2023_bias",
    reference=LIU_2023.reference,
    n_shuffles=100,
    alpha=0.05,
    use_absolute=True,
    notes=(
        "Pairwise bias correlation (Materials and methods, 'Pairwise bias "
        "correlations', after Drieu, Todorova & Zugaro 2018): each event's "
        "skew-bias matrix S(i, j) = 2 n(i before j) / (n_i n_j) - 1 is "
        "compared with the template's by the cosine between them, 'The "
        "activity of cells that are not common to the two sequences is "
        "ignored'. The cosine follows the lab's code (neuro_py "
        "pairwise_bias_correlation): undefined pairs are 0 in each matrix "
        "and stay in its norm.",
        "The paper prints the unwrapped matrix as '2Bk - 2', which runs from "
        "-2 to 0; its stated range [-1, 1] and the lab's code give 2B - 1, "
        "used here.",
        "Template: 'the mean bias matrix of all sequences taking place in "
        "theta cycles during the task': pass mean_pairwise_bias(spike_times, "
        "theta_cycles) as template_bias, with the running theta cycles' "
        "intervals; each pair is averaged over the cycles in which both "
        "cells fired (not stated). The lab's code instead computes one matrix "
        "over all task theta spikes: pass pairwise_bias_matrix(theta_spikes, "
        "(task_start, task_stop)).bias for that form. No theta-cycle detector "
        "is applied here.",
        "Shuffles: 'shuffling the spikes sequence n = 100 times', read as "
        "permuting the cell labels of the event's spikes, as the code does "
        "(each cell keeps its spike count, the event its spike times). "
        "'Significant those sequences with correlations whose absolute value "
        "exceeded 5% of the shuffled distribution': |cosine| against the "
        "shuffles' |cosine|, p = (k + 1) / 101 < 0.05, which allows at most "
        "4 shuffles at or above the event where a percentile rule allows 5.",
        "At least 2 active cells (a pair; not stated). Candidate events "
        "(post-task sleep SWRs) are not detected here.",
        "'We normalized the proportion of significant events by subtracting "
        "the mean proportion of significant events in pre-task sleep': a "
        "session statistic, not applied per event. Run "
        "compare_replay_methods on the pre- and post-task events and "
        "subtract the pre-task detection rate (detection_rates) from the "
        "post-task one.",
    ),
)

MABOUDI_2018 = ReplayMethod(
    name="maboudi_2018",
    reference=(
        "Maboudi, K., Ackermann, E., de Jong, L. W., Pfeiffer, B. E., Foster, "
        "D., Diba, K., & Kemere, C. (2018). Uncovering temporal structure in "
        "hippocampal output patterns. eLife, 7, e34467. "
        "https://doi.org/10.7554/eLife.34467"
    ),
    score=detect_trajectory_radon,
    score_options={
        "band": 3.0,
        "off_track": "bin_median",
        "zero_rows": "line_median",
        "n_lines": 35000,
    },
    nulls=("column_cycle",),
    n_shuffles=5000,
    alpha=0.01,
    p_count="k/n",
    p_comparison="<=",
    empty_time_bins="zero",
    criteria=(
        ReplayCriterion("n_active_cells", ">=", 4),
        ReplayCriterion("n_time_bins", ">=", 4),
    ),
    units="cm",
    decoding={"time_bin": 0.02, "prior": "uniform", "rate_map_time_bin": 0.1},
    notes=(
        "Mean posterior mass within 3 cm of the best of 35,000 random lines "
        "(Davidson et al. 2009, with lines drawn as in Kloosterman 2012), "
        "against 5000 shuffles circularly shifting each time bin's posterior "
        "along the track; replay at the paper's 99% threshold, p = k / n <= "
        "0.01 with k the shuffles scoring at least the event, as the code "
        "decides (below). The "
        "published scores came from nelpy's score_Davidson_final_bst_fast "
        "(nelpy 444d5243, archived with the paper; called with w = 3, "
        "n_samples = 35000 and n_shuffles = 5000 in the analysis notebooks, "
        "kemerelab/UncoveringTemporalStructureHippocampus Figure7.ipynb).",
        "Band: the paper's 'bandwidth (of 3 cm)', read as the half-width d of "
        "Davidson et al. The code sums the 2w + 1 = 7 bins centered on the "
        "line's bin (w = 3), a half-width of 3.5 bins; the decoding bin size "
        "is in no public file, so the two cannot be reconciled.",
        "A time bin where the line leaves the track scores its median "
        "single-bin posterior mass (off_track='bin_median'), as both the text "
        "and the code say; Davidson et al.'s median, used by default, is "
        "over the band's mass.",
        "Time bins without spikes, which the authors' decoder leaves without "
        "a posterior, are set to zero (empty_time_bins='zero') and each "
        "scores the median of the line's band mass over its on-track time "
        "bins with spikes (zero_rows='line_median'), as the text says. The "
        "code computes that median but never adds it, so its empty time bins "
        "score 0; the text's rule is followed and the code's is not "
        "reproduced by default.",
        "Lines: 35,000 drawn at random over every slope (n_lines=35000, "
        "seeded by rng=0), the same for the event and its shuffles, as "
        "in the code, and about the code's center point, one bin past the "
        "center of the event's image of time bins by position bins on both "
        "axes; the code draws new lines for each event, here every "
        "event with the same numbers of time and position bins gets the "
        "same lines. Positions along a line are exact; the code rounds them "
        "to bins. For the dense grid of Davidson et al., which cannot miss "
        "the best line, pass n_lines=None: on a 200 cm track in 2 cm bins, a "
        "200 ms event with two empty time bins took 139 s for 5000 shuffles "
        "on the dense grid and 3.5 s with 35,000 random lines (one laptop).",
        "Shuffles: 5000 independent column cycles, each time bin shifted by "
        "0 to n_bins - 1 bins. The code draws shifts of 1 to n_bins - 1 but "
        "accumulates them from one shuffle to the next (a random walk, not "
        "independent shuffles; not reproduced), so from the second shuffle "
        "on every shift, 0 included, occurs; "
        "null_options={'column_cycle': {'exclude_zero_shift': True}} draws "
        "the code's 1 to n_bins - 1 independently.",
        "p-value: the code calls an event replay at a percentile of at least "
        "99 with ties counted half (nelpy analysis/replay.py, "
        "stats.percentileofscore(..., kind='mean'); "
        "UncoveringTemporalStructureHippocampus Figure5.ipynb, threshold_bayes "
        "= 99 and scores_bayes_percentile >= threshold_bayes), so #greater + "
        "#ties / 2 <= 50 of 5000: p_count='k/n' with p_comparison='<=', k <= "
        "50. Ties cannot count half here: they count in full (p_ties='count'), "
        "the nearer rule that never calls replay an event the code rejects; "
        "p_ties='exclude' would call replay events the code does not. The "
        "paper's text ('the number of shuffled events with replay scores "
        "higher than the raw data') reads as excluding ties; the code is "
        "followed.",
        "To reproduce the code as run: dataclasses.replace(MABOUDI_2018, "
        "empty_time_bins='drop', score_options={'band': 3.5 * bin_size, "
        "'off_track': 'bin_median', 'n_lines': 35000}). Dropping the time "
        "bins without spikes scores every line as the code does, times "
        "n_time_bins over the time bins with spikes, so it gives the code's "
        "ranking of lines and its p-values (up to the random lines and "
        "shuffles drawn and the tie rule). The n_time_bins criterion then "
        "counts only time bins with spikes: apply the four-time-bin rule to "
        "the events before.",
        "Event rules applied: at least 4 time bins of 20 ms and 4 active "
        "pyramidal cells (pass pyramidal cells' counts). Not applied: "
        "interneurons (mean rate above 10 Hz while moving) are excluded, and "
        "population burst events are detected from multi-unit activity (3 "
        "SD) while the animal moves at most 5 cm/s.",
        "Decoding: Poisson, uniform prior, rate maps estimated in 100 ms "
        "bins and events decoded in 20 ms bins; the analysis notebooks "
        "smooth the tuning curves with a 4 cm SD Gaussian (sigma_tc = 4), "
        "which the paper does not state.",
    ),
)

FOSTER_WILSON_2006 = RankOrderMethod(
    name="foster_wilson_2006",
    reference=(
        "Foster, D. J., & Wilson, M. A. (2006). Reverse replay of behavioural "
        "sequences in hippocampal place cells during the awake state. Nature, "
        "440(7084), 680-683."
    ),
    spike_statistic="all_spikes",
    field_order="peak",
    min_peak_rate=5.0,
    min_active_cells=3,
    min_active_fraction=1 / 3,
    test="t_distribution",
    alpha=0.05,
    notes=(
        "Rank-order correlation between cell number, in order of field "
        "peaks, and time, with its probability from Numerical Recipes "
        "(the t-distribution for every sample size); P < 0.05.",
        "That p-value is not calibrated for few cells. When each cell fires "
        "once, in a random order, it calls a third of events replay with 3 "
        "cells (rho = 1 or -1 gives P = 0), 1/12 with 4 or 5 cells and "
        "about 5.4% with 10, the rates behind Tingley & Peyrache's (2020) "
        "simulation with MATLAB's corr. A permutation test holds the rate: "
        "dataclasses.replace(FOSTER_WILSON_2006, test='cell_order'), "
        "rank_order_significance, or RankOrderResult.analytic_p_value "
        "(exact up to 9 pairs). Exactly, no event of 3 or 4 cells reaches "
        "P < 0.05, since the smallest two-sided P is 2 / n!.",
        "The paper does not say which spikes it correlated. Every spike is "
        "used here; Takigawa et al. (2024) group Foster & Wilson with "
        "analyses of whole proto-events rather than of all spikes, so first "
        "or median spikes are defensible readings too. With every spike, a "
        "cell's spikes share one field position, and Takigawa et al. found "
        "about 17% false positives when spikes were permuted one by one, "
        "which, like this p-value, treats them as independent.",
        "Probe sequence: cells with a peak rate of at least 5 Hz for one "
        "running direction, interneurons excluded (exclude them from "
        "encoding_models); events are proto-events in which at least a "
        "third of them fired. The paper gives no fewer-cell limit; 3 is the "
        "fewest for a correlation.",
        "Each running direction was analyzed with its own probe sequence, "
        "during stops facing the direction just run: pass that direction's "
        "rate maps, or a mapping of both with template=.",
        "Events longer than 500 ms were rejected; event selection is not "
        "applied here. The 100 cell-order permutations per event fed a "
        "session-level Kolmogorov-Smirnov test, not a per-event test.",
    ),
)

DIBA_BUZSAKI_2007 = RankOrderMethod(
    name="diba_buzsaki_2007",
    reference=(
        "Diba, K., & Buzsáki, G. (2007). Forward and reverse hippocampal "
        "place-cell sequences during ripples. Nature Neuroscience, 10(10), "
        "1241-1242."
    ),
    spike_statistic="first",
    field_order="peak",
    min_peak_rate=5.0,
    min_active_cells=5,
    min_active_fraction=0.3,
    test="cell_order",
    alternative="two-sided",
    n_shuffles=500,
    alpha=0.1,
    p_count="k/n",
    p_comparison="<=",
    template_choice="most_active",
    notes=(
        "First spike of each cell against the place-field order; 500 "
        "shuffles of neuron identity. 'Events were considered significant "
        "if they were more positively (forward) or negatively (reverse) "
        "correlated to the place-field sequence than 95 percent of the "
        "shuffled events' (Supplementary Methods): read as more correlated "
        "than at least 475 of the 500, so at most 25 shuffles (5%) at least "
        "as extreme in the event's tail, k / n <= 0.05, which is the doubled "
        "two-sided p = 2 k / n <= 0.1 (p_count='k/n', p_comparison='<='). "
        "'Than 95 percent' could also mean more than 475, which allows 24; "
        "the paper does not say, and its code is not public. A shuffle as "
        "correlated as the event is not exceeded by it, so ties count "
        "against the event (p_ties='count').",
        "Templates are each trajectory's cells with a stable, single place "
        "field peaking at 5 Hz or more; the peak rule is applied, stability "
        "and single fields are left to the rate maps passed.",
        "Events were detected for each trajectory template; an event "
        "detected on both (a candidate on both, significant or not) was "
        "assigned to the one with more participating cells, or else the "
        "stronger correlation: pass a mapping of both templates' rate maps.",
        "Events are 300 ms windows, preceded by at least 60 ms of silence, "
        "in which at least 30% or 5 of a template's place cells fired, "
        "whichever was greater; the cell thresholds are applied, the "
        "windows are not.",
    ),
)

CHENANI_2019 = RankOrderMethod(
    name="chenani_2019",
    reference=(
        "Chenani, A., Sabariego, M., Schlesiger, M. I., Leutgeb, J. K., "
        "Leutgeb, S., & Leibold, C. (2019). Hippocampal CA1 replay becomes "
        "less prominent but more rigid without inputs from medial entorhinal "
        "cortex. Nature Communications, 10, 1341."
    ),
    spike_statistic="mean",
    field_order="center",
    min_active_cells=5,
    test="pooled_ssi",
    alternative="greater",
    n_shuffles=100,
    alpha=0.05,
    min_epoch_events=20,
    notes=(
        "Each place cell's mean spike time in a burst against a template "
        "for each running direction, ordered by place-field centers (the "
        "Methods and Fig. 2a; Supplementary Fig. 2b says peak rates, "
        "and the paper does not define the center). Pass the place cells, "
        "with one rate-map set per direction.",
        "The SSI divides the rank correlation over the cells shared by the "
        "event and the template by the standard deviation of correlations "
        "of random orders of the same length; testsession.m estimates it "
        "from 100,000 permutations and subtracts their mean, here the exact "
        "moments are used (mean 0, standard deviation 1 / sqrt(n - 1)).",
        "Each event's cell order is shuffled 100 times and scored against "
        "both templates; the largest SSI of every shuffle of every event in "
        "the epoch forms the null. An event is replay when its largest SSI "
        "exceeds the 95% quantile, taken as in testsession.m on a 0.01 grid "
        "with a strict comparison. Negative SSIs are never significant. "
        "Pass one epoch's events to each compare_replay_methods call.",
        "Only bursts with at least 5 active cells count, and epochs with "
        "fewer than 20 such bursts are excluded (the code keeps exactly 20; "
        "the paper says '20 or less' and the supplement 'more than 20').",
        "testsession.m indexes the shuffled SSIs with the observed lengths "
        "(id0R = find(lenR == n)), so only the first shuffle of each event "
        "enters its null while the cdf divides by all of them: the threshold "
        "falls to -4 and every burst is significant. The intended null, every "
        "shuffle of every event, is used here; checked against a port of the "
        "corrected code on 1,018 simulated bursts, every verdict agrees.",
        "Ties in field positions or spike times get average ranks; the code's "
        "sequences are strict orders. Shuffles without an SSI (fewer than two "
        "shared cells on every template) are left out of the null rather than "
        "counted below the threshold.",
        "Each template holds every cell with a field in encoding_models; to "
        "leave a cell out of one direction's template, set its rate map to NaN "
        "there.",
        "The session-level binomial tests are not applied; testsession.m "
        "also refers to an undefined ns and its binocdf(..., 'upper') leaves "
        "out the observed count. Bursts (place-cell rate 1 SD above its mean, "
        "peaking at 3 SD) are not detected here.",
    ),
)

GUPTA_2010 = PairwiseOrderMethod(
    name="gupta_2010",
    reference=(
        "Gupta, A. S., van der Meer, M. A. A., Touretzky, D. S., & Redish, A. "
        "D. (2010). Hippocampal replay is not a simple function of "
        "experience. Neuron, 65(5), 695-705. "
        "https://doi.org/10.1016/j.neuron.2010.01.034"
    ),
    field_threshold=0.05,
    merge_gap_bins=1,
    field_center="rate_weighted",
    max_time_lag=0.08,
    directions=("forward", "backward"),
    nulls=("spike_time_permutation", "cell_identity"),
    n_shuffles=300,
    alpha=0.05,
    min_active_cells=3,
    notes=(
        "Score (Supplemental Experimental Procedures, 'Sequence detection'): "
        "every pair of spikes less than 80 ms apart adds +1 when the cells "
        "fire in the order of their place-field centers along the lap and -1 "
        "against it, summed over the event; each pair counts once (counting "
        "each twice, as 'compared with the other spikes within its local "
        "region' could mean, doubles every score and leaves the p-values "
        "unchanged). 'Within 80 ms' and 'separated by less than 80 ms' are "
        "read as strictly less.",
        "Multi-field cells: the paper assigns each spike the field center "
        "that maximizes the score without giving the optimizer. Here all "
        "spikes of a cell take one field, the best combination over the "
        "event's multi-field cells is found exactly, in the event and in "
        "every shuffle, and searches over more than 65,536 combinations "
        "are refused.",
        "Fields: contiguous linearized pixels (about 3.5 cm) above 5% of "
        "the highest rate of any cell at any pixel, merged across one-pixel "
        "gaps; the maximum is read as one population-wide value per "
        "template, taken over bins with spatial support. Field centers are "
        "not defined in the paper and are read as rate-weighted. Pass rate "
        "maps in about 3.5 cm bins for the paper's merge rule.",
        "Templates: each lap's linearization (left and right laps, positions "
        "running from maze start in the direction run) is one template: "
        "pass a mapping of environments and rate maps. Each is tested "
        "forward and backward and the smallest p-value is reported without "
        "correction, as in the paper; the score is the forward score or "
        "minus the backward score.",
        "Shuffles: 300 permutations of the scored spikes' times (each spike "
        "keeps its cell; the paper 'randomly shuffled the spike times', and "
        "a uniform redraw is the other reading) and 300 permutations of the "
        "field sets among the cells with a field on the template, active or "
        "not; cells without a field stay unscored (the cell-identity "
        "shuffle of Davidson et al. 2009, which shuffled among spatially "
        "tuned units only). Replay when the score is greater "
        "than 95% of both sets: p = (k + 1) / 301 < 0.05 for each, ties "
        "counted against the event.",
        "The 80 cm limit on the distance between the two spikes' field "
        "centers applied only to the detection scan; the paper removed it "
        "for significance testing, and it is not applied here.",
        "Events: the paper scanned the session in 10 ms steps with windows "
        "growing from 40 ms to 600 ms until five steps added no score, at "
        "reward sites with SWR power more than 2 SD above the mean, and "
        "kept events with at least 3 active cells (counted here over every "
        "cell given). The scan and the event selection are not applied: "
        "pass candidate windows.",
        "Cells firing more than 15,000 spikes in the 40 min session or "
        "fewer than 100 were excluded; leave them out of spike_times and "
        "encoding_models. Replays found on both laps over the central stem "
        "were merged into one in the paper's counts; that is not applied.",
    ),
)

WU_FOSTER_2014 = ArmReplayMethod(
    name="wu_foster_2014",
    reference=(
        "Wu, X., & Foster, D. J. (2014). Hippocampal replay captures the "
        "unique topological structure of a novel environment. Journal of "
        "Neuroscience, 34(19), 6459-6469."
    ),
    peak_threshold=5.0,
    smoothing_sigma=0.01,
    min_duration=0.05,
    min_coverage=0.5,
    min_abs_correlation=0.5,
    joint_min_abs_correlation=0.5,
    decoding={"time_bin": 0.01, "position_bin": 1.85},
    notes=(
        "Subregions around the largest peak of each arm's MAP function "
        "(largest posterior over the arm's bins, smoothed with a 10 ms SD "
        "Gaussian) above 5 / (bins of the whole maze); single-arm replay "
        "when at least 50 ms long (five 10 ms time bins of the smoothed "
        "run), more than 50% of the arm represented and |weighted "
        "correlation| > 0.5.",
        "Joint subregions span the two single-arm subregions over both "
        "arms' bins; replay when |weighted correlation| > 0.5, both arms "
        "meet the length and coverage rules and their correlations have the "
        "joint subregion's sign along the path. A single-arm replay counts "
        "only if no pair is a replay, a joint replay only if no other pair "
        "is.",
        "Positions along a pair run from one arm's end through the junction "
        "to the other's. Fig. 1A lays the center arm out end to junction "
        "and the side arms junction to end, and Fig. 2C draws right-left "
        "replays as V shapes on that axis, which could never pass a "
        "same-sign rule there; the path reading is the one consistent with "
        "the reported right-left replays.",
        "Unstated choices: the posterior is not renormalized within an arm; "
        "the smoothing pads with zeros at the event's edges and is truncated "
        "at 4 SD; the first time bin of the largest peak wins a tie; several "
        "single-arm replays in one event are all reported.",
        "No per-event shuffle: 5,000 place-field shifts tested the number "
        "of replays in a session. Candidate events (not applied here): spike "
        "density of place cells in 10 ms bins smoothed with a 15 ms SD, "
        "above its mean with a peak above 2 SD, while the rat ran slower "
        "than 5 cm/s. Fields were smoothed per arm (SD 5 bins); cells with "
        "peak rate above 1 Hz and spikes wider than 0.34 ms. "
        "Directionality (> 0.3) of a joint position x direction decode was "
        "a separate analysis.",
    ),
)

BERNERS_LEE_2021 = ArmReplayMethod(
    name="berners_lee_2021",
    reference=(
        "Berners-Lee, A., Wu, X., & Foster, D. J. (2021). Prefrontal cortical "
        "neurons are selective for non-local hippocampal representations "
        "during replay and behavior. Journal of Neuroscience, 41(27), "
        "5894-5908."
    ),
    peak_threshold=4.0,
    smoothing_sigma=0.005,
    min_duration=0.055,
    min_coverage=0.5,
    min_abs_correlation=0.3,
    joint_min_abs_correlation=0.3,
    subregions="runs",
    merge_max_gap=0.05,
    coverage="mean_range",
    joint="strongest_pair",
    joint_same_sign=False,
    arm_fallback=True,
    decoding={"time_bin": 0.02, "time_step": 0.005, "position_bin": 2.0},
    notes=(
        "From make_singleandjointreplay_fromPosterior.m (the version "
        "RunAnalysis.m calls). Pass the posterior summed over running "
        "directions (D = OutMatrix + InMatrix), e.g. the joint decode's "
        "shares added together.",
        "Each arm's largest posterior per window, smoothed with a Gaussian "
        "of one 5 ms step (the paper cites Wu & Foster for the smoothing "
        "without a width), against 4 / (bins of the maze). Runs of at least "
        "11 windows (end - start >= 10 steps: min_duration 55 ms here) are "
        "kept and merged when the next starts at most 10 steps after the "
        "previous ends (merge_max_gap 50 ms). The code's merge loses the end "
        "of a chain of three or more runs; the whole chain is merged here.",
        "Single-arm replay: |weighted correlation| > 0.3, the range of the "
        "posterior mean along the arm over more than 50% of its bins, and "
        "at least 50 ms; the code's maximum jump (< the arm's length) never "
        "binds.",
        "Joint replay: among single-arm replays on different arms, ordered "
        "by start, the subregion runs from the first's start to the second's "
        "end along the path through the junction; the strongest pair with "
        "|weighted correlation| >= 0.3 in the code (> here). The paper's "
        "condition that the two replays do not overlap is not checked by the "
        "code, nor here; Wu & Foster's same-sign rule is off "
        "(joint_same_sign=False).",
        "Otherwise the strongest single-arm replay; otherwise, as the paper "
        "defines arm-replays, the run with the largest absolute correlation "
        "on any arm that stayed above the threshold for 50 ms, unless "
        "another run ties it, even when it fails the correlation and "
        "coverage rules "
        "(criteria['sequence'] is False for these). In simulations these "
        "were 40-70% of the single-arm outcomes.",
        "Events were padded by 20 ms on each side and centered on whole "
        "20 ms windows; column-cycle shuffles (5,000, resampling time bins "
        "with replacement) are computed but not part of the arm-replay "
        "definition. Place fields were smoothed with 2 bins in the code, 3 "
        "in the paper. A port of the code agrees with this recipe on 24,000 "
        "of 24,000 simulated events once its merge is corrected.",
    ),
)

PUBLISHED_METHODS: tuple[_AnyReplayMethod, ...] = (
    LEE_WILSON_2002,
    FOSTER_WILSON_2006,
    DIBA_BUZSAKI_2007,
    JI_WILSON_2007,
    DAVIDSON_2009,
    KARLSSON_FRANK_2009,
    GUPTA_2010,
    PFEIFFER_FOSTER_2013,
    WIKENHEISER_REDISH_2013,
    WU_FOSTER_2014,
    OLAFSDOTTIR_2015,
    PFEIFFER_FOSTER_2015,
    SILVA_2015,
    AMBROSE_2016,
    GROSMARK_2016,
    JADHAV_2016,
    OLAFSDOTTIR_2016,
    WU_2017,
    OLAFSDOTTIR_2017,
    TANG_2017,
    YAMAMOTO_TONEGAWA_2017,
    MABOUDI_2018,
    CAREY_2019,
    CHENANI_2019,
    FAROOQ_2019,
    MICHON_2019,
    MUESSIG_2019,
    SHIN_2019,
    BHATTARAI_2020,
    IGATA_2021,
    BERNERS_LEE_2021,
    BUSH_2022,
    TIROLE_2022,
    BERNERS_LEE_2022,
    WIDLOSKI_FOSTER_2022,
    HARVEY_2023,
    HARVEY_2023_LINE,
    LIU_2023,
    LIU_2023_BIAS,
    SOULA_2023,
    MALLORY_2025,
    CHANG_2025,
    WIDLOSKI_FOSTER_2025,
)
"""Every published per-event method recipe in this module.

``NADASDY_1999`` (a :class:`~neurospatial.replay.RecurringSequenceMethod`)
is a session-level test with no per-event verdict and is left out.
"""
