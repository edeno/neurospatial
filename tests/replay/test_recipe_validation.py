"""Replay recipes and results: construction checks and pickling."""

from __future__ import annotations

import copy
import dataclasses
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from neurospatial import Environment
from neurospatial.replay import (
    ArmReplayMethod,
    ReplayCriterion,
    ReplayDetectionResult,
    ReplayMethod,
    ReplaySegmentation,
    replay_segments,
    replay_significance,
    weighted_correlation,
)
from neurospatial.replay.methods import PUBLISHED_METHODS

DT = 0.02


@pytest.fixture(scope="module")
def env():
    return Environment.linear_track(
        endpoints=[[0.0, 0.0], [100.0, 0.0]], bin_size=4.0, units="cm"
    )


@pytest.fixture(scope="module")
def sweep(env):
    posterior = np.zeros((20, env.n_bins))
    posterior[np.arange(20), np.arange(20)] = 1.0
    return posterior, np.arange(20) * DT


def _round_trips(obj):
    return pickle.loads(pickle.dumps(obj)), copy.deepcopy(obj)


def _assert_same_fields(clone, original):
    for item in dataclasses.fields(original):
        got, expected = getattr(clone, item.name), getattr(original, item.name)
        if isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(got, expected)
        else:
            assert got == expected, item.name


def _assert_no_defaults(obj):
    """Every field differs from its default, so a reset would be seen."""
    for item in dataclasses.fields(obj):
        if item.default is not dataclasses.MISSING:
            default = item.default
        elif item.default_factory is not dataclasses.MISSING:
            default = item.default_factory()
        else:
            continue
        assert getattr(obj, item.name) != default, item.name


def _every_field_method() -> ReplayMethod:
    return ReplayMethod(
        name="every_field",
        reference="test",
        score=weighted_correlation,
        score_options={"row_normalization": "none"},
        nulls=("column_cycle", "column_cycle_weighted"),
        null_options={"column_cycle_weighted": {"edge_exclusion": 10.0}},
        n_shuffles=49,
        alpha=0.01,
        p_count="k/n",
        p_ties="exclude",
        p_comparison="<=",
        alternative="two-sided",
        use_absolute=True,
        tested_quantities={"dispersion": "two-sided"},
        empty_time_bins="drop",
        criteria=(
            ReplayCriterion("max_map_jump", "<", 0.4, relative_to="track_length"),
        ),
        # A score with tested quantities tests the longest segment.
        segmentation=dataclasses.replace(_every_field_segmentation(), choose="longest"),
        units="cm",
        template_choice="most_posterior",
        exclude_end_distance=5.0,
        decoding={"time_bin": 0.02},
        notes=("a note",),
    )


def _every_field_segmentation() -> ReplaySegmentation:
    return ReplaySegmentation(
        {"max_jump": 0.4, "min_peak_probability": 5.0},
        relative_to={"max_jump": "track_length", "min_peak_probability": "chance"},
        choose="any",
        min_active_cells_per_time_bin=4,
        rows="trajectory",
    )


def _detection_result() -> ReplayDetectionResult:
    track = Environment.linear_track(
        endpoints=[[0.0, 0.0], [100.0, 0.0]], bin_size=4.0, units="cm"
    )
    segments = replay_segments(
        track, np.eye(track.n_bins)[:6], np.arange(6) * DT, max_jump=10.0
    )
    return ReplayDetectionResult(
        method="m",
        is_replay=True,
        score=0.5,
        p_value=0.01,
        criteria={"score > 0.1": True},
        values={"score > 0.1": 0.5},
        segments=segments,
        segment=0,
        template="a",
        tested_values={"mean_spread": 2.0},
        tested_p_values={"mean_spread": 0.01},
    )


def _every_field_arm_method() -> ArmReplayMethod:
    return ArmReplayMethod(
        name="every_field",
        reference="test",
        peak_threshold=4.0,
        smoothing_sigma=0.02,
        min_duration=0.04,
        min_coverage=0.4,
        min_abs_correlation=0.4,
        joint_min_abs_correlation=0.4,
        subregions="runs",
        merge_max_gap=0.03,
        coverage="mean_range",
        joint="strongest_pair",
        joint_same_sign=False,
        arm_fallback=True,
        decoding={"time_bin": 0.02},
        notes=("a note",),
    )


class TestPickling:
    def test_significance_result_pickles_with_read_only_arrays(self, env, sweep):
        posterior, times = sweep
        result = replay_significance(
            env,
            posterior,
            times,
            score=weighted_correlation,
            nulls="column_cycle",
            n_shuffles=19,
            rng=0,
        )
        for clone in _round_trips(result):
            assert clone.summary() == result.summary()
            null_scores = clone.shuffles["column_cycle"].null_scores
            np.testing.assert_array_equal(
                null_scores, result.shuffles["column_cycle"].null_scores
            )
            assert not null_scores.flags.writeable
            with pytest.raises(TypeError):
                clone.shuffles["x"] = None  # type: ignore[index]

    def test_significance_summary_with_a_custom_score_result(self, env, sweep):
        posterior, times = sweep

        def first_bin_mass(env, posterior, times):
            return SimpleNamespace(score=float(posterior[:, 0].sum()))

        result = replay_significance(
            env,
            posterior,
            times,
            score=first_bin_mass,
            nulls="column_cycle",
            n_shuffles=9,
            rng=0,
        )
        summary = result.summary()
        assert summary["observed.score"] == 1.0
        assert summary["p_value"] == result.p_value
        assert "summary() failed" not in repr(result)

    @pytest.mark.parametrize(
        "build",
        [_every_field_method, _every_field_segmentation, _every_field_arm_method],
        ids=["ReplayMethod", "ReplaySegmentation", "ArmReplayMethod"],
    )
    def test_recipes_keep_every_field(self, build):
        recipe = build()
        _assert_no_defaults(recipe)
        for clone in _round_trips(recipe):
            _assert_same_fields(clone, recipe)

    def test_detection_result_keeps_every_field(self):
        result = _detection_result()
        for clone in _round_trips(result):
            for name in ("method", "is_replay", "score", "p_value", "segment"):
                assert getattr(clone, name) == getattr(result, name)
            assert clone.template == "a"
            assert dict(clone.criteria) == dict(result.criteria)
            assert dict(clone.values) == dict(result.values)
            assert dict(clone.tested_values) == dict(result.tested_values)
            assert dict(clone.tested_p_values) == dict(result.tested_p_values)
            np.testing.assert_array_equal(
                clone.segments.segments, result.segments.segments
            )

    @pytest.mark.parametrize(
        ("base", "build"),
        [
            (ReplayMethod, _every_field_method),
            (ReplaySegmentation, _every_field_segmentation),
            (ArmReplayMethod, _every_field_arm_method),
            (ReplayDetectionResult, _detection_result),
        ],
        ids=["ReplayMethod", "ReplaySegmentation", "ArmReplayMethod", "Result"],
    )
    def test_a_field_added_by_a_subclass_survives_pickling(self, base, build):
        extended = dataclasses.make_dataclass(
            f"Extended{base.__name__}",
            [("extra", int, dataclasses.field(default=0))],
            bases=(base,),
            frozen=True,
            eq=False,
        )
        # make_dataclass takes module= only from Python 3.12.
        extended.__module__ = __name__
        globals()[extended.__name__] = extended  # importable for pickle
        original = build()
        fields = {
            item.name: getattr(original, item.name) for item in dataclasses.fields(base)
        }
        for clone in _round_trips(extended(**fields, extra=7)):
            assert clone.extra == 7

    def test_published_recipes_round_trip_field_by_field(self):
        for method in PUBLISHED_METHODS:
            for clone in _round_trips(method):
                assert type(clone) is type(method)
                _assert_same_fields(clone, method)


class TestCriterionValidation:
    @pytest.mark.parametrize("threshold", [np.nan, np.inf, "0.5", True, None])
    def test_threshold_must_be_a_finite_number(self, threshold):
        with pytest.raises(ValueError, match="threshold must be a finite number"):
            ReplayCriterion("score", ">", threshold)

    def test_numpy_thresholds_are_accepted(self):
        assert ReplayCriterion("score", ">", np.float32(0.5)).label == "score > 0.5"
        assert ReplayCriterion("n_active_cells", ">=", np.int64(5)).threshold == 5

    @pytest.mark.parametrize("absolute", ["no", 1, None])
    def test_absolute_must_be_a_bool(self, absolute):
        with pytest.raises(ValueError, match="absolute must be True or False"):
            ReplayCriterion("score", ">", 0.5, absolute=absolute)

    def test_criteria_with_one_label_are_refused(self):
        # 2.0 and 2.000001 both print as "n_active_cells >= 2"; one would
        # overwrite the other's verdict, so the result depended on order.
        low = ReplayCriterion("n_active_cells", ">=", 2.0)
        high = ReplayCriterion("n_active_cells", ">=", 2.000001)
        assert low.label == high.label
        for criteria in ((low, high), (high, low), (low, low)):
            with pytest.raises(ValueError, match="more than once"):
                ReplayMethod("x", "y", score=weighted_correlation, criteria=criteria)

    def test_criteria_with_distinct_labels_are_kept(self):
        criteria = (
            ReplayCriterion("score", ">", 0.5, absolute=True),
            ReplayCriterion("score", ">", 0.5),
        )
        method = ReplayMethod("x", "y", score=weighted_correlation, criteria=criteria)
        assert method.criteria == criteria


class TestMethodValidation:
    @pytest.mark.parametrize("score", [weighted_correlation, None])
    def test_a_method_that_tests_nothing_is_refused(self, score):
        with pytest.raises(ValueError, match="tests nothing"):
            ReplayMethod("x", "y", score=score)

    @pytest.mark.parametrize("n_shuffles", [2.5, np.float64(99.0), "99", True, 0])
    def test_n_shuffles_must_be_a_positive_integer(self, n_shuffles):
        with pytest.raises(ValueError, match="n_shuffles must be a positive integer"):
            ReplayMethod(
                "x",
                "y",
                score=weighted_correlation,
                nulls=("column_cycle",),
                n_shuffles=n_shuffles,
            )

    def test_numpy_integer_n_shuffles_is_accepted(self):
        method = ReplayMethod(
            "x",
            "y",
            score=weighted_correlation,
            nulls=("column_cycle",),
            n_shuffles=np.int64(99),
        )
        assert method.n_shuffles == 99

    @pytest.mark.parametrize(
        "quantity",
        [
            "max_map_jmp",  # a typo
            "map_jumps",  # one value per time bin
            "well_decoded_fraction",  # a method
            "metric",
            "units",
        ],
    )
    def test_criteria_must_test_a_scalar_quantity(self, quantity):
        with pytest.raises(ValueError, match="not quantities of an event"):
            ReplayMethod(
                "x",
                "y",
                score=weighted_correlation,
                criteria=(ReplayCriterion(quantity, "<", 40.0),),
            )

    @pytest.mark.parametrize(
        "quantity",
        [
            "score",
            "n_active_cells",
            "active_fraction",
            "max_map_jump",
            "map_range",
            "mean_peak_probability",
            "template_fraction",
        ],
    )
    def test_event_quantities_are_accepted(self, quantity):
        method = ReplayMethod(
            "x",
            "y",
            score=weighted_correlation,
            criteria=(ReplayCriterion(quantity, ">", 0.1),),
        )
        assert method.criteria[0].quantity == quantity

    def test_score_must_be_callable(self):
        with pytest.raises(TypeError, match="score must be callable"):
            ReplayMethod("x", "y", score="radon", nulls=("column_cycle",))

    def test_score_options_must_fit_the_score(self):
        with pytest.raises(ValueError, match=r"\['band'\] do not fit"):
            ReplayMethod(
                "x",
                "y",
                score=weighted_correlation,
                score_options={"band": 5},
                nulls=("column_cycle",),
            )

    def test_samples_per_time_bin_needs_a_sampling_score(self):
        with pytest.raises(ValueError, match="do not fit"):
            ReplayMethod(
                "x",
                "y",
                score=weighted_correlation,
                score_options={"n_samples_per_time_bin": 10},
                nulls=("column_cycle",),
            )

    def test_score_options_need_a_score(self):
        with pytest.raises(ValueError, match="need a score"):
            ReplayMethod(
                "x",
                "y",
                score=None,
                score_options={"band": 5},
                criteria=(ReplayCriterion("max_map_jump", "<", 40.0),),
            )

    def test_a_single_null_name_is_one_null(self):
        method = ReplayMethod(
            "x", "y", score=weighted_correlation, nulls="column_cycle", n_shuffles=19
        )
        assert method.nulls == ("column_cycle",)

    def test_a_null_named_twice_is_refused(self):
        with pytest.raises(ValueError, match="named more than once"):
            ReplayMethod(
                "x",
                "y",
                score=weighted_correlation,
                nulls=("column_cycle", "column_cycle"),
            )


class TestSegmentationValidation:
    @pytest.mark.parametrize(
        ("name", "scale"),
        [
            ("max_jump", "chance"),  # would be distance / n_bins
            ("min_peak_probability", "track_length"),
            ("min_duration", "track_length"),  # seconds
            ("min_time_bins", "track_length"),  # a count
            ("max_gap_bins", "chance"),
        ],
    )
    def test_a_scale_must_fit_the_option(self, name, scale):
        options = {"max_jump": 20.0, name: 5}
        with pytest.raises(ValueError, match="not measured in"):
            ReplaySegmentation(options, relative_to={name: scale})

    @pytest.mark.parametrize(
        "relative_to",
        [
            {"max_jump": "track_length"},
            {"max_spread": "track_length"},
            {"merge_max_distance": "track_length"},
            {"min_dispersion": "track_length"},
            {"min_peak_probability": "chance"},
        ],
    )
    def test_each_option_takes_its_scale(self, env, relative_to):
        options = {
            "max_jump": 0.4,
            "max_spread": 0.1,
            "merge_max_time_gap": 0.05,
            "merge_max_distance": 0.2,
            "min_dispersion": 0.1,
            "min_peak_probability": 0.5,
        }
        segmentation = ReplaySegmentation(options, relative_to=relative_to)
        ((name, scale),) = relative_to.items()
        factor = 100.0 if scale == "track_length" else 1.0 / env.n_bins
        resolved = segmentation.resolved_options(env)
        assert resolved[name] == pytest.approx(options[name] * factor)

    @pytest.mark.parametrize(
        ("options", "match"),
        [
            ({"max_jump": -5.0}, "max_jump must be a finite number > 0"),
            ({"max_jump": np.nan}, "max_jump must be a finite number > 0"),
            ({"max_jump": "20"}, "max_jump must be a number"),
            ({"max_jump": 20.0, "method": "mean"}, "method must be one of"),
            ({"max_jump": 20.0, "jump_rule": "after"}, "jump_rule must be one of"),
            ({"max_jump": 20.0, "min_time_bins": 2.5}, "min_time_bins must be an"),
            ({"max_jump": 20.0, "max_gap_bins": -1}, "max_gap_bins must be an"),
            ({"max_jump": 20.0, "min_peak_probability": 1.0}, "below 1"),
            ({"max_jump": 20.0, "merge_max_time_gap": 0.05}, "given together"),
            ({"max_jump": 20.0, "metric": "manhattan"}, "metric must be one of"),
        ],
    )
    def test_option_values_are_checked_when_made(self, options, match):
        with pytest.raises(ValueError, match=rf"ReplaySegmentation\b.*{match}"):
            ReplaySegmentation(options)

    def test_an_option_relative_to_chance_may_exceed_one(self):
        # 5 times chance is below 1 on any environment with more than 5 bins.
        segmentation = ReplaySegmentation(
            {"max_jump": 20.0, "min_peak_probability": 5.0},
            relative_to={"min_peak_probability": "chance"},
        )
        assert segmentation.options["min_peak_probability"] == 5.0
        with pytest.raises(ValueError, match="min_peak_probability must be a finite"):
            ReplaySegmentation(
                {"max_jump": 20.0, "min_peak_probability": -5.0},
                relative_to={"min_peak_probability": "chance"},
            )

    def test_replay_segments_still_names_itself_in_errors(self, env, sweep):
        posterior, times = sweep
        with pytest.raises(ValueError, match=r"replay_segments\(\): max_jump"):
            replay_segments(env, posterior, times, max_jump=-5.0)


class TestResultEquality:
    def test_every_replay_result_compares_equal_only_to_itself(self):
        import neurospatial.replay as replay

        results = [name for name in replay.__all__ if name.endswith("Result")]
        assert "WeightedCorrelationResult" in results
        by_value = [
            name
            for name in results
            if getattr(replay, name).__eq__ is not object.__eq__
        ]
        assert by_value == []

    def test_equal_scores_are_distinct_results(self, env, sweep):
        posterior, times = sweep
        first = weighted_correlation(env, posterior, times)
        second = weighted_correlation(env, posterior, times)
        assert first.score == second.score
        assert first == first
        assert first != second


@pytest.mark.parametrize(
    "name", ["_DECODING_NULLS", "_ROW_MOVING_NULLS", "_SCORE_DECIMALS"]
)
def test_shared_replay_constants_are_defined_once(name):
    """Copies of a constant in several modules could drift apart."""
    import ast
    from pathlib import Path

    import neurospatial.replay as replay

    defining = [
        path.name
        for path in sorted(Path(replay.__file__).parent.glob("*.py"))
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    ]
    assert len(defining) == 1, defining


def test_replay_alternatives_are_the_stats_alternatives():
    """Replay's test directions are the ones the stats p-value accepts."""
    from neurospatial import stats
    from neurospatial.replay import significance

    assert significance._ALTERNATIVES is stats._ALTERNATIVES


class TestArmMethodValidation:
    @pytest.mark.parametrize(
        "name",
        [
            "peak_threshold",
            "smoothing_sigma",
            "min_duration",
            "min_coverage",
            "min_abs_correlation",
            "joint_min_abs_correlation",
            "merge_max_gap",
        ],
    )
    @pytest.mark.parametrize("value", [True, False, "5"])
    def test_numeric_settings_refuse_bools_and_strings(self, name, value):
        with pytest.raises(ValueError, match=f"{name} must be a number"):
            ArmReplayMethod("x", "y", subregions="runs", **{name: value})

    def test_numpy_numbers_are_accepted(self):
        method = ArmReplayMethod(
            "x", "y", peak_threshold=np.int64(5), min_coverage=np.float32(0.5)
        )
        assert method.peak_threshold == 5
