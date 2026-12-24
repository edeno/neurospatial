"""Tests for calibrating replay methods on comparison tables."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest
from calibration_helpers import (
    COVERAGE,
    assert_rejections_at_rate,
    monte_carlo_rejection_rate,
)
from scipy.stats import binomtest, nhypergeom, pearsonr

from neurospatial import Environment
from neurospatial.decoding import (
    DecodingResult,
    JointDecodingResult,
    bin_spikes_in_time,
    decode_position,
)
from neurospatial.replay import (
    NullSpikeData,
    ReplayMethod,
    ReplaySegmentation,
    apply_alpha,
    compare_replay_methods,
    decode_intervals,
    detection_rates,
    event_properties,
    matched_alpha,
    method_agreement,
    null_events,
    replay_significance,
    score_agreement,
    simulated_null_events,
    weighted_correlation,
)
from neurospatial.replay.methods import (
    CHENANI_2019,
    DAVIDSON_2009,
    DIBA_BUZSAKI_2007,
    FOSTER_WILSON_2006,
    IGATA_2021,
    KARLSSON_FRANK_2009,
    SILVA_2015,
    WIDLOSKI_FOSTER_2025,
    WU_2017,
    WU_FOSTER_2014,
)
from neurospatial.simulation import simulate_replay_event

DT = 0.02


@pytest.fixture(scope="module")
def track():
    return Environment.linear_track(
        endpoints=[[0.0, 0.0], [100.0, 0.0]], bin_size=10.0, units="cm"
    )


def _table(verdicts, errors=None, **columns):
    """A comparison table from {method: [verdict per event]}."""
    rows = []
    for method, calls in verdicts.items():
        for event, call in enumerate(calls):
            error = "" if errors is None else errors.get((event, method), "")
            rows.append(
                {"event": event, "method": method, "is_replay": call, "error": error}
            )
    table = pd.DataFrame(rows)
    for name, values in columns.items():
        table[name] = table["event"].map(dict(enumerate(values)))
    return table


def _joint(track_a, track_b, rows_a, rows_b):
    times = np.arange(len(rows_a)) * DT
    return JointDecodingResult(
        template_names=("a", "b"),
        log_template_probability=np.log(np.full((len(rows_a), 2), 0.5)),
        conditional={
            "a": DecodingResult(
                posterior=np.eye(track_a.n_bins)[rows_a], env=track_a, times=times
            ),
            "b": DecodingResult(
                posterior=np.eye(track_b.n_bins)[rows_b], env=track_b, times=times
            ),
        },
    )


class TestEventProperties:
    def test_measures_each_event(self, track):
        counts = np.array([[1, 0, 2], [0, 0, 1], [0, 0, 0]])
        event = DecodingResult(
            posterior=np.eye(10)[[2, 5, 8]] * 0.5 + 0.05,
            env=track,
            times=np.arange(3) * DT,
        )
        row = event_properties(track, [event], spike_counts=[counts], dt=DT).iloc[0]
        assert row["n_time_bins"] == 3
        assert row["duration"] == pytest.approx(0.04)
        assert row["window_duration"] == pytest.approx(0.06)
        assert row["mean_peak_probability"] == pytest.approx(0.55)
        assert row["map_range_fraction"] == pytest.approx(0.6)
        assert row["map_path_length"] == pytest.approx(60.0)
        assert (row["n_active_cells"], row["n_spikes"]) == (2, 4)
        assert row["spikes_per_active_cell"] == pytest.approx(2.0)
        assert row["empty_fraction"] == pytest.approx(1 / 3)

    def test_spread_does_not_depend_on_the_bin_size(self):
        """A Gaussian bump of SD 8 cm decoded on 2 cm and 10 cm bins."""
        spreads, peaks = [], []
        for bin_size in (2.0, 10.0):
            env = Environment.linear_track(
                endpoints=[[0.0, 0.0], [200.0, 0.0]], bin_size=bin_size, units="cm"
            )
            x = env.bin_centers[:, 0]
            bump = np.exp(-0.5 * ((x - 100.0) / 8.0) ** 2)
            event = DecodingResult(
                posterior=np.tile(bump / bump.sum(), (3, 1)),
                env=env,
                times=np.arange(3) * DT,
            )
            row = event_properties(env, [event]).iloc[0]
            spreads.append(row["mean_spread"])
            peaks.append(row["mean_peak_probability"])
        assert spreads[0] == pytest.approx(8.0, rel=0.05)
        assert spreads[1] == pytest.approx(8.0, rel=0.1)
        assert peaks[1] > 3 * peaks[0]

    def test_a_joint_decode_on_one_track_is_summed(self, track):
        joint = _joint(track, track, [1, 2, 3, 4], [1, 2, 3, 4])
        row = event_properties(track, [joint]).iloc[0]
        assert row["mean_peak_probability"] == pytest.approx(1.0)
        assert row["map_range_fraction"] == pytest.approx(0.3)

    def test_separate_tracks_need_a_template(self, track):
        other = Environment.linear_track(
            endpoints=[[0.0, 50.0], [100.0, 50.0]], bin_size=10.0, units="cm"
        )
        joint = _joint(track, other, [0, 1, 2, 3], [9, 8, 7, 6])
        with pytest.raises(ValueError, match="separate"):
            event_properties(track, [joint])
        row = event_properties({"a": track, "b": other}, [joint], template="b").iloc[0]
        assert row["mean_peak_probability"] == pytest.approx(0.5)
        assert row["map_range_fraction"] == pytest.approx(0.3)

    def test_refuses_bad_inputs(self, track):
        with pytest.raises(ValueError, match="no times"):
            event_properties(
                track, [DecodingResult(posterior=np.eye(10)[:3], env=track)]
            )
        timed = DecodingResult(
            posterior=np.eye(10)[:3], env=track, times=np.arange(3) * DT
        )
        with pytest.raises(ValueError, match="has 2 rows"):
            event_properties(track, [timed], spike_counts=[np.ones((2, 4))])
        with pytest.raises(ValueError, match="2 entries"):
            event_properties(track, [timed], spike_counts=[np.ones((3, 4))] * 2)
        with pytest.raises(ValueError, match="non-integer"):
            event_properties(track, [timed], spike_counts=[np.full((3, 2), 0.5)])
        with pytest.raises(ValueError, match="empty"):
            event_properties(track, [])


class TestDetectionRates:
    def test_rates_with_exact_binomial_intervals(self):
        table = _table({"a": [True] * 3 + [False] * 17, "b": [False] * 20})
        rates = detection_rates(table).set_index("method")
        interval = binomtest(3, 20).proportion_ci(0.95, method="exact")
        assert rates.loc["a", "rate"] == pytest.approx(0.15)
        assert rates.loc["a", "ci_low"] == pytest.approx(interval.low)
        assert rates.loc["a", "ci_high"] == pytest.approx(interval.high)
        assert rates.loc["b", "rate"] == 0.0

    def test_confidence_level_and_interval_ends(self):
        table = _table(
            {
                "some": [True] * 3 + [False] * 17,
                "none": [False] * 20,
                "all": [True] * 20,
            }
        )
        rates = detection_rates(table, confidence=0.8).set_index("method")
        interval = binomtest(3, 20).proportion_ci(0.8, method="exact")
        assert rates.loc["some", "ci_low"] == pytest.approx(interval.low)
        assert rates.loc["some", "ci_high"] == pytest.approx(interval.high)
        wider = detection_rates(table).set_index("method")
        assert wider.loc["some", "ci_low"] < interval.low
        assert rates.loc["none", "ci_low"] == 0.0
        assert rates.loc["none", "ci_high"] < 1.0
        assert rates.loc["all", "ci_high"] == 1.0
        assert rates.loc["all", "ci_low"] > 0.0

    def test_a_missing_group_is_its_own_group(self):
        """As in matched_alpha: events with a NaN group are counted."""
        table = _table(
            {"a": [True, False, True, True], "b": [False] * 4},
            session=["s1", "s1", np.nan, np.nan],
        )
        rates = detection_rates(table, groups=["session"])
        assert rates["n_events"].tolist() == [2, 2, 2, 2]
        assert rates["n_replay"].tolist() == [1, 2, 0, 0]
        assert rates["session"].isna().tolist() == [False, True, False, True]
        agreement = method_agreement(table, groups=["session"]).iloc[0]
        assert agreement["n_events"] == 4
        assert agreement["n_first_only"] == 3

    def test_properties_join_on_groups_and_event(self):
        """Two sessions number their events from 0; each keeps its own cells."""
        table = pd.concat(
            [
                _table({"a": [True, False]}, session=["s1", "s1"]),
                _table({"a": [False, True]}, session=["s2", "s2"]),
            ]
        )
        properties = pd.concat(
            [
                pd.DataFrame(
                    {"n_active_cells": [4, 12]}, index=pd.Index([0, 1], name="event")
                ).assign(session="s1"),
                pd.DataFrame(
                    {"n_active_cells": [12, 4]}, index=pd.Index([0, 1], name="event")
                ).assign(session="s2"),
            ]
        )
        rates = detection_rates(
            table,
            properties=properties,
            by={"n_active_cells": [0, 10, np.inf]},
            groups=["session"],
        )
        few = rates[rates["n_active_cells"] == pd.Interval(0.0, 10.0, closed="left")]
        # s1's event 0 (4 cells) is replay; s2's event 1 (4 cells) is replay.
        assert few["n_replay"].tolist() == [1, 1]
        assert few["n_events"].tolist() == [1, 1]
        # The same properties as columns join alike.
        flat = detection_rates(
            table,
            properties=properties.reset_index(),
            by={"n_active_cells": [0, 10, np.inf]},
            groups=["session"],
        )
        pd.testing.assert_frame_equal(flat, rates)

    def test_properties_without_the_groups_are_refused(self):
        table = pd.concat(
            [
                _table({"a": [True, False]}, session=["s1", "s1"]),
                _table({"a": [False, True]}, session=["s2", "s2"]),
            ]
        )
        properties = pd.DataFrame(
            {"n_active_cells": [4, 12]}, index=pd.Index([0, 1], name="event")
        )
        with pytest.raises(ValueError, match=r"lacks \['session'\]"):
            detection_rates(
                table,
                properties=properties,
                by={"n_active_cells": [0, 10, np.inf]},
                groups=["session"],
            )
        repeated = pd.concat([properties, properties]).assign(session="s1")
        with pytest.raises(ValueError, match="repeated"):
            detection_rates(
                table,
                properties=repeated,
                by={"n_active_cells": [0, 10, np.inf]},
                groups=["session"],
            )

    def test_errors_count_as_not_replay_unless_excluded(self):
        table = _table(
            {"a": [True, False, True, True]},
            errors={(2, "a"): "too few cells", (3, "a"): "too few cells"},
        )
        same_events = detection_rates(table).iloc[0]
        scored_only = detection_rates(table, errors="exclude").iloc[0]
        assert (same_events["n_events"], same_events["n_replay"]) == (4, 1)
        assert (scored_only["n_events"], scored_only["n_replay"]) == (2, 1)
        assert same_events["n_errors"] == scored_only["n_errors"] == 2

    def test_rates_by_event_property(self):
        table = _table({"a": [True, True, False, False, True, False]})
        properties = pd.DataFrame(
            {"n_active_cells": [4, 5, 6, 10, 15, 30]},
            index=pd.Index(range(6), name="event"),
        )
        rates = detection_rates(
            table,
            properties=properties,
            by={"n_active_cells": [0, 5, 10, 20, np.inf]},
        )
        # Left-closed: 5 falls in [5, 10) and 10 in [10, 20).
        assert rates["n_events"].tolist() == [1, 2, 2, 1]
        assert rates["n_replay"].tolist() == [1, 1, 1, 0]

    def test_two_keys_give_every_combination(self):
        table = _table(
            {"a": [True, False, True, False], "b": [False] * 4},
            n_spikes=[10, 30, 10, 30],
            null_kind=["shuffle", "shuffle", "poisson", "poisson"],
        )
        rates = detection_rates(
            table, by={"n_spikes": [0, 20, np.inf]}, groups=["null_kind"]
        )
        assert len(rates) == 2 * 2 * 2
        cell = rates[
            (rates["method"] == "a")
            & (rates["null_kind"] == "poisson")
            & (rates["n_spikes"] == pd.Interval(0.0, 20.0, closed="left"))
        ]
        assert cell["n_replay"].item() == 1
        assert cell["n_events"].item() == 1

    def test_events_outside_every_bin_are_refused(self):
        table = _table({"a": [True, False, True]})
        properties = pd.DataFrame(
            {"map_range_fraction": [0.2, np.nan, 0.5]},
            index=pd.Index(range(3), name="event"),
        )
        with pytest.raises(ValueError, match=r"events \[1\] have no bin"):
            detection_rates(
                table, properties=properties, by={"map_range_fraction": [0, 1]}
            )
        with pytest.raises(ValueError, match="at least two bin edges"):
            detection_rates(
                table, properties=properties, by={"map_range_fraction": [0]}
            )

    def test_concatenated_tables_need_groups(self):
        first = _table({"a": [True, False]}, session=["s1", "s1"])
        second = _table({"a": [False, False]}, session=["s2", "s2"])
        both = pd.concat([first, second])
        with pytest.raises(ValueError, match="repeats 2"):
            detection_rates(both)
        rates = detection_rates(both, groups=["session"]).set_index("session")
        assert rates.loc["s1", "rate"] == 0.5
        assert rates.loc["s2", "rate"] == 0.0

    def test_refusals(self):
        table = _table({"a": [True]})
        with pytest.raises(ValueError, match="neither a column"):
            detection_rates(table, by={"n_spikes": [0, 10]})
        with pytest.raises(ValueError, match="lacks columns"):
            detection_rates(table.drop(columns="is_replay"))
        with pytest.raises(ValueError, match="boolean"):
            detection_rates(table.assign(is_replay="False"))
        with pytest.raises(ValueError, match="confidence"):
            detection_rates(table, confidence=1.0)
        with pytest.raises(ValueError, match="errors must be"):
            detection_rates(table, errors="drop")


class TestMethodAgreement:
    def test_counts_and_kappa_by_hand(self):
        table = _table(
            {
                "a": [True, False, True, False, True, False],
                "b": [True, False, False, False, True, True],
            }
        )
        row = method_agreement(table).iloc[0]
        assert (row["first"], row["second"]) == ("a", "b")
        assert (row["n_both"], row["n_first_only"]) == (2, 1)
        assert (row["n_second_only"], row["n_neither"]) == (1, 2)
        assert row["agreement"] == pytest.approx(4 / 6)
        # Agreement 4/6; chance 0.5 * 0.5 + 0.5 * 0.5 = 0.5.
        assert row["kappa"] == pytest.approx((4 / 6 - 0.5) / 0.5)

    def test_kappa_matches_a_reference(self):
        rng = np.random.default_rng(4)
        a = rng.random(200) < 0.3
        b = np.where(rng.random(200) < 0.7, a, rng.random(200) < 0.3)
        kappa = method_agreement(_table({"a": list(a), "b": list(b)}))["kappa"].item()
        observed = np.mean(a == b)
        chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
        assert kappa == pytest.approx((observed - chance) / (1 - chance))

    def test_groups_tell_concatenated_tables_apart(self):
        table = pd.concat(
            [
                _table({"a": [True, False], "b": [True, True]}, session=["s1"] * 2),
                _table({"a": [True, False], "b": [False, False]}, session=["s2"] * 2),
            ]
        )
        with pytest.raises(ValueError, match="repeats"):
            method_agreement(table)
        row = method_agreement(table, groups=["session"]).iloc[0]
        assert row["n_events"] == 4
        assert (row["n_both"], row["n_first_only"]) == (1, 1)
        assert (row["n_second_only"], row["n_neither"]) == (1, 1)

    def test_same_constant_verdicts_have_no_kappa(self):
        assert np.isnan(
            method_agreement(_table({"a": [False] * 4, "b": [False] * 4}))[
                "kappa"
            ].item()
        )
        one_constant = method_agreement(
            _table({"a": [False] * 4, "b": [True, False] * 2})
        )
        assert one_constant["kappa"].item() == pytest.approx(0.0)

    def test_errors_count_as_not_replay_unless_excluded(self):
        table = _table(
            {"a": [True, False, True], "b": [True, False, True]},
            errors={(2, "b"): "too few cells"},
        )
        counted = method_agreement(table).iloc[0]
        dropped = method_agreement(table, errors="exclude").iloc[0]
        assert (counted["n_events"], counted["n_first_only"]) == (3, 1)
        assert (dropped["n_events"], dropped["agreement"]) == (2, 1.0)


def _score_table(scores, **columns):
    """A comparison table from {method: [score per event]}."""
    rows = [
        {"event": event, "method": method, "is_replay": False, "score": score}
        for method, values in scores.items()
        for event, score in enumerate(values)
    ]
    table = pd.DataFrame(rows)
    for name, values in columns.items():
        table[name] = table["event"].map(dict(enumerate(values)))
    return table


class TestScoreAgreement:
    def test_matches_scipy_pearson_over_events_both_scored(self):
        rng = np.random.default_rng(7)
        a, b, c = rng.normal(size=(3, 12))
        b = a + 0.5 * b
        c[3] = np.nan  # method c could not score event 3
        result = score_agreement(_score_table({"a": a, "b": b, "c": c}))
        result = result.set_index(["first", "second"])
        assert list(result.index) == [("a", "b"), ("a", "c"), ("b", "c")]
        assert result.loc[("a", "b"), "n_events"] == 12
        assert result.loc[("a", "b"), "correlation"] == pytest.approx(
            pearsonr(a, b).statistic
        )
        kept = np.arange(12) != 3
        assert result.loc[("b", "c"), "n_events"] == 11
        assert result.loc[("b", "c"), "correlation"] == pytest.approx(
            pearsonr(b[kept], c[kept]).statistic
        )

    def test_signed_against_unsigned_score_by_hand(self):
        """Mirrored signs cancel: r = 0 signed, 1 with absolute values."""
        line_fit = [0.9, 0.9, 0.3, 0.3, 0.6, 0.6]
        signed = [0.8, -0.8, 0.2, -0.2, 0.5, -0.5]  # |signed| = line_fit - 0.1
        table = _score_table({"line_fit": line_fit, "wc": signed})
        # Deviations of line_fit pair up with +s and -s, so their products cancel.
        assert score_agreement(table)["correlation"].item() == pytest.approx(
            0.0, abs=1e-12
        )
        absolute = score_agreement(table, absolute=True)["correlation"].item()
        assert absolute == pytest.approx(pearsonr(line_fit, np.abs(signed)).statistic)
        assert absolute == pytest.approx(1.0)

    def test_groups_give_one_correlation_each(self):
        """Sessions numbered from 0 are correlated separately, NaN its own group."""
        table = pd.concat(
            [
                _score_table(
                    {"a": [1.0, 2.0, 3.0, 4.0], "b": [1.0, 3.0, 2.0, 5.0]},
                    session=["s1"] * 4,
                ),
                _score_table(
                    {"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0]},
                    session=["s2"] * 3,
                ),
                _score_table(
                    {"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 4.0]},
                    session=[None] * 3,
                ),
            ]
        )
        with pytest.raises(ValueError, match="repeats"):
            score_agreement(table)
        result = score_agreement(table, groups=["session"])
        assert result["session"].iloc[:2].tolist() == ["s1", "s2"]
        assert result["session"].isna().tolist() == [False, False, True]
        assert result["n_events"].tolist() == [4, 3, 3]
        assert result["correlation"].tolist() == pytest.approx(
            [
                pearsonr([1, 2, 3, 4], [1, 3, 2, 5]).statistic,
                -1.0,
                pearsonr([1, 2, 3], [1, 2, 4]).statistic,
            ]
        )

    def test_undefined_correlations_are_nan(self):
        two_events = _score_table({"a": [1.0, 2.0], "b": [2.0, 1.0]})
        # 0.1 is not exact in binary: its mean differs from it by round-off.
        constant = _score_table({"a": [0.1, 0.1, 0.1], "b": [1.0, 2.0, 4.0]})
        unscored = _score_table({"a": [1.0, 2.0, 3.0], "b": [np.nan] * 3})
        for table, n_events in ((two_events, 2), (constant, 3), (unscored, 0)):
            row = score_agreement(table).iloc[0]
            assert row["n_events"] == n_events
            assert np.isnan(row["correlation"])

    def test_needs_a_score_column(self):
        with pytest.raises(ValueError, match="score"):
            score_agreement(_table({"a": [True], "b": [False]}))


def test_signed_score_hides_agreement_on_forward_and_reverse_sweeps(track):
    """Simulated sweeps both ways: the sign, not the fit, drives the signed r."""
    x = track.bin_centers[:, 0]
    rates = 0.5 + 25.0 * np.exp(
        -0.5 * ((x - np.linspace(0.0, 100.0, 20)[:, None]) / 8.0) ** 2
    )
    rng = np.random.default_rng(0)
    trains = [[] for _ in range(20)]
    intervals, direction = [], []
    for index in range(40):
        sign = 1 if index % 2 == 0 else -1
        event = simulate_replay_event(
            track,
            rates,
            kind="sweep",
            speed=sign * float(rng.uniform(250.0, 500.0)),
            rate_gain=4.0,
            rng=index,
        )
        start = 2.0 * index
        for cell, train in enumerate(event.spike_times):
            trains[cell].append(np.asarray(train) + start)
        intervals.append((start, start + event.duration))
        direction.append(sign)
    trains = [np.concatenate(parts) for parts in trains]
    events, counts = decode_intervals(
        track, trains, np.asarray(intervals), rates, dt=DT
    )
    methods = [
        SILVA_2015,  # weighted correlation, signed
        dataclasses.replace(WU_2017, n_shuffles=10),  # R², unsigned
        # Line fit: posterior mass near the best line, unsigned.
        dataclasses.replace(DAVIDSON_2009, nulls=("column_cycle",), n_shuffles=10),
    ]
    table = compare_replay_methods(
        track,
        events,
        replay_methods=methods,
        spike_counts=counts,
        encoding_models=rates,
        dt=DT,
        rng=0,
    )
    weighted = table.loc[table["method"] == SILVA_2015.name, "score"].to_numpy()
    assert np.array_equal(np.sign(weighted), direction)
    signed = score_agreement(table).set_index(["first", "second"])["correlation"]
    absolute = score_agreement(table, absolute=True).set_index(["first", "second"])[
        "correlation"
    ]
    unsigned = (WU_2017.name, DAVIDSON_2009.name)
    for other in unsigned:
        pair = (SILVA_2015.name, other)
        assert abs(signed[pair]) < 0.3
        assert absolute[pair] > 0.5
    # Two unsigned scores are unchanged by taking absolute values.
    assert signed[unsigned] == pytest.approx(absolute[unsigned])
    assert signed[unsigned] > 0.5


def test_detection_rates_by_kind_and_strata_on_simulated_events(track):
    """Rates by event kind and by stratum add up to the table's verdicts.

    Sweeps nearly always pass and random events mostly do not. Twelve
    random events cannot measure a false-positive rate; the recipes'
    rates on random events are tested in ``test_methods.py``,
    ``test_more_published_recipes.py`` and
    ``test_fernandez_ruiz_recipes.py``.
    """
    x = track.bin_centers[:, 0]
    rates = 0.5 + 25.0 * np.exp(
        -0.5 * ((x - np.linspace(0.0, 100.0, 20)[:, None]) / 8.0) ** 2
    )
    events, counts, spikes, kinds = [], [], [], []
    offset = 0.0
    for seed in range(16):
        kind = "sweep" if seed % 4 == 0 else "random"
        event = simulate_replay_event(
            track,
            rates,
            kind=kind,
            rate_gain=4.0,
            rng=seed,
            **({"speed": 400.0} if kind == "sweep" else {}),
        )
        event_counts, grid = bin_spikes_in_time(
            list(event.spike_times), dt=DT, t_start=0.0, t_stop=event.duration
        )
        events.append(
            decode_position(track, event_counts, rates, dt=DT, times=grid + offset)
        )
        counts.append(event_counts)
        spikes.append([train + offset for train in event.spike_times])
        kinds.append(kind)
        offset += 10.0
    session_spikes = [
        np.concatenate([event[cell] for event in spikes]) for cell in range(20)
    ]
    table = compare_replay_methods(
        track,
        events,
        replay_methods=[SILVA_2015, WU_2017, DIBA_BUZSAKI_2007],
        spike_counts=counts,
        spike_times=session_spikes,
        encoding_models=rates,
        dt=DT,
        rng=0,
    )
    table["kind"] = table["event"].map(dict(enumerate(kinds)))
    properties = event_properties(track, events, spike_counts=counts, dt=DT)
    by_kind = detection_rates(table, groups=["kind"]).set_index(["method", "kind"])
    assert (by_kind.xs("random", level="kind")["rate"] <= 0.25).all()
    assert (by_kind.xs("sweep", level="kind")["rate"] >= 0.75).all()
    strata = detection_rates(
        table,
        properties=properties,
        by={"n_active_cells": [0, 10, np.inf]},
        groups=["kind"],
    )
    totals = strata.groupby(["method", "kind"])[["n_events", "n_replay"]].sum()
    assert totals.loc[("silva_2015", "random"), "n_events"] == 12
    assert (
        totals["n_replay"].to_numpy()
        == by_kind.loc[totals.index, "n_replay"].to_numpy()
    ).all()
    agreement = method_agreement(table)
    assert len(agreement) == 3
    assert (agreement["n_events"] == 16).all()


@pytest.fixture(scope="module")
def recording():
    """Three 200 ms events of 6 cells, with spikes outside them too."""
    rng = np.random.default_rng(2)
    intervals = np.array([[1.0, 1.2], [3.0, 3.2], [7.0, 7.2]])
    trains = []
    for cell in range(6):
        inside = [start + rng.uniform(0, 0.2, cell + 1) for start, _ in intervals]
        outside = rng.uniform(0, 10, 5)
        trains.append(np.sort(np.concatenate([*inside, outside])))
    return trains, intervals


def _in_events(trains, intervals):
    """Each event's spikes relative to its start, per cell."""
    return [
        [np.sort(train[(train >= a) & (train < b)] - a) for train in trains]
        for a, b in intervals
    ]


class TestNullEvents:
    @pytest.mark.parametrize(
        "kind", ["cell_identity", "spike_shift", "spike_time_uniform"]
    )
    def test_layout_and_what_is_kept(self, recording, kind):
        trains, intervals = recording
        null = null_events(trains, intervals, kind=kind, n_copies=3, rng=0)
        assert null.n_events == 9
        assert null.kind == kind
        np.testing.assert_array_equal(null.source_events, np.repeat([0, 1, 2], 3))
        np.testing.assert_allclose(np.diff(null.intervals, axis=1).ravel(), 0.2)
        # Null events do not overlap, and no spike falls outside them.
        assert np.all(null.intervals[1:, 0] >= null.intervals[:-1, 1] + 1.0 - 1e-9)
        real = _in_events(trains, intervals)
        copies = _in_events(null.spike_times, null.intervals)
        assert sum(t.size for t in null.spike_times) == sum(
            sum(c.size for c in event) for event in copies
        )
        for copy, source in zip(copies, null.source_events, strict=True):
            original = real[source]
            sizes = sorted(c.size for c in copy)
            assert sizes == sorted(c.size for c in original)
            if kind == "cell_identity":
                rounded = [tuple(np.round(c, 9)) for c in copy]
                assert sorted(rounded) == sorted(
                    tuple(np.round(c, 9)) for c in original
                )
            else:
                assert [c.size for c in copy] == [c.size for c in original]
                assert all(np.all((c >= 0) & (c < 0.2)) for c in copy)

    def test_cell_identity_moves_spike_trains_between_cells(self, recording):
        trains, intervals = recording
        null = null_events(trains, intervals, kind="cell_identity", n_copies=5, rng=1)
        copies = _in_events(null.spike_times, null.intervals)
        real = _in_events(trains, intervals)
        moved = sum(
            copy[cell].size != real[source][cell].size
            for copy, source in zip(copies, null.source_events, strict=True)
            for cell in range(6)
        )
        assert moved > 0

    def test_results_are_read_only_and_pickle(self, recording):
        import pickle

        trains, intervals = recording
        null = null_events(trains, intervals, kind="spike_time_uniform", rng=0)
        assert not null.intervals.flags.writeable
        assert not null.spike_times[0].flags.writeable
        clone = pickle.loads(pickle.dumps(null))
        assert not clone.spike_times[0].flags.writeable
        assert clone.summary() == null.summary()

    def test_refusals(self, recording):
        trains, intervals = recording
        with pytest.raises(ValueError, match="kind must be"):
            null_events(trains, intervals, kind="jitter")
        with pytest.raises(ValueError, match="n_copies"):
            null_events(trains, intervals, kind="spike_time_uniform", n_copies=0)
        with pytest.raises(ValueError, match="start < stop"):
            null_events(trains, np.array([[1.0, 0.5]]), kind="spike_time_uniform")
        with pytest.raises(ValueError, match="1 intervals overlap"):
            null_events(
                trains,
                np.array([[3.0, 3.2], [1.0, 1.2], [3.1, 3.3]]),
                kind="spike_time_uniform",
            )
        # Touching intervals are fine: each is closed on the left only.
        null = null_events(
            trains, np.array([[1.0, 1.1], [1.1, 1.2]]), kind="spike_time_uniform"
        )
        assert null.n_events == 2

    def test_simulated_events(self, track):
        x = track.bin_centers[:, 0]
        rates = 20.0 * np.exp(-0.5 * ((x - np.linspace(5, 95, 8)[:, None]) / 8.0) ** 2)
        null = simulated_null_events(track, rates, n_events=3, kind="stationary", rng=0)
        assert isinstance(null, NullSpikeData)
        assert null.kind == "simulated_stationary"
        np.testing.assert_array_equal(null.source_events, [-1, -1, -1])
        assert len(null.spike_times) == 8
        with pytest.raises(ValueError, match="kind must be"):
            simulated_null_events(track, rates, n_events=3, kind="sweep")
        with pytest.raises(ValueError, match="n_events must be a positive"):
            simulated_null_events(track, rates, n_events=0)


class TestNullRandomization:
    def test_spike_shift_moves_spikes_but_keeps_their_intervals(self, recording):
        trains, intervals = recording
        null = null_events(trains, intervals, kind="spike_shift", rng=0)
        real = _in_events(trains, intervals)
        copies = _in_events(null.spike_times, null.intervals)
        moved = 0
        for copy, source in zip(copies, null.source_events, strict=True):
            for cell, spikes in enumerate(copy):
                original = real[source][cell]
                moved += not np.allclose(spikes, original)

                # Circular intervals between consecutive spikes are kept.
                def circular(t):
                    return np.sort(np.mod(np.diff(np.r_[t, t[0] + 0.2]), 0.2))

                np.testing.assert_allclose(
                    circular(spikes), circular(original), atol=1e-9
                )
        assert moved > 10

    def test_spike_time_uniform_redraws_spike_times(self, recording):
        trains, intervals = recording
        null = null_events(trains, intervals, kind="spike_time_uniform", rng=0)
        real = _in_events(trains, intervals)
        copies = _in_events(null.spike_times, null.intervals)
        same = sum(
            np.allclose(copy[cell], real[source][cell])
            for copy, source in zip(copies, null.source_events, strict=True)
            for cell in range(6)
        )
        assert same == 0

    @pytest.mark.parametrize(
        "kind", ["cell_identity", "spike_shift", "spike_time_uniform"]
    )
    def test_a_seed_reproduces_and_copies_differ(self, recording, kind):
        trains, intervals = recording
        first = null_events(trains, intervals, kind=kind, n_copies=2, rng=3)
        again = null_events(trains, intervals, kind=kind, n_copies=2, rng=3)
        for a, b in zip(first.spike_times, again.spike_times, strict=True):
            np.testing.assert_array_equal(a, b)
        copies = _in_events(first.spike_times, first.intervals)
        assert any(
            a.size != b.size or not np.allclose(a, b)
            for a, b in zip(copies[0], copies[1], strict=True)
        )

    def test_cells_outside_the_mask_keep_their_spikes(self, recording):
        trains, intervals = recording
        cells = np.array([True, True, True, False, False, False])
        null = null_events(
            trains,
            intervals,
            kind="spike_time_uniform",
            unit_ids=np.flatnonzero(cells),
            rng=0,
        )
        real = _in_events(trains, intervals)
        copies = _in_events(null.spike_times, null.intervals)
        for copy, source in zip(copies, null.source_events, strict=True):
            for cell in range(3, 6):
                np.testing.assert_allclose(copy[cell], real[source][cell])
        with pytest.raises(ValueError, match="boolean array"):
            null_events(trains, intervals, kind="spike_time_uniform", unit_ids=cells)

    def test_simulated_random_events_are_laid_out(self, track):
        x = track.bin_centers[:, 0]
        rates = 20.0 * np.exp(-0.5 * ((x - np.linspace(5, 95, 8)[:, None]) / 8.0) ** 2)
        null = simulated_null_events(
            track, rates, n_events=3, kind="random", duration=0.3, rng=0
        )
        np.testing.assert_allclose(null.intervals, [[0, 0.3], [1.3, 1.6], [2.6, 2.9]])
        inside = _in_events(null.spike_times, null.intervals)
        assert sum(t.size for t in null.spike_times) == sum(
            sum(c.size for c in event) for event in inside
        )

    def test_stationary_events_sit_along_the_whole_track(self, track):
        x = track.bin_centers[:, 0]
        rates = 0.5 + 40.0 * np.exp(
            -0.5 * ((x - np.linspace(5, 95, 10)[:, None]) / 6.0) ** 2
        )
        null = simulated_null_events(
            track, rates, n_events=20, kind="stationary", rate_gain=3.0, rng=0
        )
        events, _ = decode_intervals(
            track, null.spike_times, null.intervals, rates, dt=DT
        )
        positions = [
            x[np.bincount(event.posterior.argmax(axis=1)).argmax()] for event in events
        ]
        assert np.ptp(positions) >= 50.0


class TestDecodeIntervals:
    def test_decodes_each_interval(self, track, recording):
        trains, intervals = recording
        rates = np.full((6, track.n_bins), 5.0)
        events, counts = decode_intervals(track, trains, intervals, rates, dt=DT)
        assert len(events) == len(counts) == 3
        np.testing.assert_allclose(events[1].times, 3.0 + DT / 2 + DT * np.arange(10))
        assert counts[0].shape == (10, 6)
        assert counts[0].sum() == sum(c.size for c in _in_events(trains, intervals)[0])

    def test_passes_the_prior_to_the_decoder(self, track, recording):
        trains, intervals = recording
        x = track.bin_centers[:, 0]
        rates = 1.0 + 20.0 * np.exp(
            -0.5 * ((x - np.linspace(5, 95, 6)[:, None]) / 10.0) ** 2
        )
        prior = np.where(x < 50.0, 1.0, 0.0)
        prior = prior / prior.sum()
        events, _ = decode_intervals(
            track, trains, intervals[:1], rates, dt=DT, prior=prior
        )
        counts, grid = bin_spikes_in_time(trains, dt=DT, t_start=1.0, t_stop=1.2)
        direct = decode_position(track, counts, rates, dt=DT, prior=prior, times=grid)
        np.testing.assert_array_equal(events[0].posterior, direct.posterior)
        assert np.all(events[0].posterior[:, x > 50.0] == 0.0)

    def test_drops_a_trailing_remainder_and_keeps_one_whole_bin(self, track, recording):
        trains, _ = recording
        rates = np.full((6, track.n_bins), 5.0)
        events, counts = decode_intervals(
            track, trains, np.array([[1.0, 1.05], [0.1, 0.12]]), rates, dt=DT
        )
        assert [len(event.posterior) for event in events] == [2, 1]
        assert counts[1].shape == (1, 6)

    def test_refuses_an_interval_shorter_than_a_bin(self, track, recording):
        trains, _ = recording
        with pytest.raises(ValueError, match="smaller than one bin"):
            decode_intervals(
                track, trains, np.array([[1.0, 1.01]]), np.ones((6, 10)), dt=DT
            )


_MATCHING_SHUFFLE = {
    "cell_identity": "unit_identity",
    "spike_shift": "spike_train_circular",
    "spike_time_uniform": "spike_time_uniform",
}


@pytest.mark.parametrize("kind", ["cell_identity", "spike_shift", "spike_time_uniform"])
def test_false_positives_on_null_copies(track, kind):
    """Every null kind removes the replay of real sweeps.

    Silva et al.'s criteria have no alpha. Their bound of 0.1 is
    calibrated: over seeds 0-9, these 100 null events give rates of at
    most 0.07 for every kind, and 0.13 at seed 0 when one spike shift is
    shared by every cell, which keeps the sweep's order.

    Each copy is itself a draw of the shuffle that does the same to the
    spikes, so that shuffle tests it exactly, from both sides: given the
    sweep, a copy and its shuffles are exchangeable, and P(p <= level) with
    39 shuffles is the level for every copy. 1000 further copies, 100 of
    each sweep, are counted at 0.1, 0.2 and 0.5. With 80% power the count
    at 0.1 (76 to 125) detects a true rate of 0.135, 1.35 times the level,
    and the counts at 0.2 and 0.5 detect 1.2 and 1.1 times theirs.
    """
    x = track.bin_centers[:, 0]
    rates = 0.5 + 25.0 * np.exp(
        -0.5 * ((x - np.linspace(0.0, 100.0, 20)[:, None]) / 8.0) ** 2
    )
    trains = [[] for _ in range(20)]
    intervals = []
    for index in range(10):
        event = simulate_replay_event(
            track, rates, kind="sweep", speed=400.0, rate_gain=4.0, rng=index
        )
        start = 2.0 * index
        for cell, train in enumerate(event.spike_times):
            trains[cell].append(np.asarray(train) + start)
        intervals.append((start, start + event.duration))
    trains = [np.concatenate(parts) for parts in trains]
    intervals = np.asarray(intervals)
    real_events, real_counts = decode_intervals(track, trains, intervals, rates, dt=DT)
    null = null_events(trains, intervals, kind=kind, n_copies=10, rng=0)
    null_decoded, null_counts = decode_intervals(
        track, null.spike_times, null.intervals, rates, dt=DT
    )
    tables = []
    for name, events, counts in (
        ("real", real_events, real_counts),
        ("null", null_decoded, null_counts),
    ):
        table = compare_replay_methods(
            track, events, replay_methods=[SILVA_2015], spike_counts=counts, rng=0
        )
        table["data"] = name
        tables.append(table)
    rates_by_data = detection_rates(pd.concat(tables), groups=["data"]).set_index(
        "data"
    )
    assert rates_by_data.loc["real", "rate"] >= 0.8
    assert rates_by_data.loc["null", "rate"] <= 0.1

    many = null_events(trains, intervals, kind=kind, n_copies=100, rng=1)
    many_decoded, many_counts = decode_intervals(
        track, many.spike_times, many.intervals, rates, dt=DT
    )
    shuffle_rng = np.random.default_rng(1)
    p_values = np.array(
        [
            replay_significance(
                track,
                event.posterior,
                event.times,
                score=weighted_correlation,
                nulls=_MATCHING_SHUFFLE[kind],
                spike_counts=event_counts,
                encoding_models=rates,
                dt=DT,
                n_shuffles=39,
                rng=shuffle_rng,
            ).p_value
            for event, event_counts in zip(many_decoded, many_counts, strict=True)
        ]
    )
    assert len(p_values) == 1000
    assert np.isfinite(p_values).all()
    for level in (0.1, 0.2, 0.5):
        assert_rejections_at_rate(
            p_values <= level, monte_carlo_rejection_rate(39, level, strict=False)
        )


KF = KARLSSON_FRANK_2009
KF_CRITERION = "criteria[n_active_cells >= 5]"


def _p_table(p_values, criteria=None, errors=None, method=KF):
    """A table of one method's p-values, verdicts at its own alpha."""
    n = len(p_values)
    criteria = np.ones(n, bool) if criteria is None else np.asarray(criteria)
    errors = np.zeros(n, bool) if errors is None else np.asarray(errors)
    p_values = np.asarray(p_values, dtype=float)
    table = pd.DataFrame(
        {
            "event": np.arange(n),
            "method": method.name,
            "is_replay": criteria
            & ~errors
            & method._passes_alpha(p_values, method.alpha),
            "p_value": p_values,
            "error": np.where(errors, "fewer than two time bins to score", ""),
        }
    )
    for criterion in method.criteria:
        table[f"criteria[{criterion.label}]"] = criteria
    return table


class TestMatchedAlpha:
    @pytest.mark.parametrize("seed", range(20))
    def test_is_the_largest_alpha_within_the_target(self, seed):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(5, 60))
        # Discrete p-values, as from 100 shuffles, with ties.
        p_values = (rng.integers(0, 101, n) + 1) / 101
        criteria = rng.random(n) < 0.8
        errors = rng.random(n) < 0.1
        target = float(rng.choice([0.02, 0.05, 0.1, 0.3]))
        table = _p_table(p_values, criteria, errors)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            row = matched_alpha(table, replay_methods=[KF], target=target).iloc[0]

        def rate(alpha):
            return np.mean(criteria & ~errors & (p_values < alpha))

        assert row["n_events"] == n
        assert row["rate"] == pytest.approx(rate(row["alpha"]))
        assert row["rate"] <= target
        assert row["published_rate"] == pytest.approx(rate(KF.alpha))
        # Any larger alpha, down to the next p-value, exceeds the target.
        if row["alpha"] < 1:
            assert rate(np.nextafter(row["alpha"], 2.0)) > target

    def test_criteria_and_errors_never_count(self):
        table = _p_table(
            [0.001, 0.001, 0.001, 0.02, 0.5],
            criteria=[False, True, True, True, True],
            errors=[False, True, False, False, False],
        )
        row = matched_alpha(table, replay_methods=[KF], target=0.2).iloc[0]
        # One allowed of five: the scored event at 0.001; 0.02 is excluded.
        assert row["alpha"] == 0.02
        assert row["rate"] == 0.2

    def test_criteria_alone_can_hold_the_rate(self):
        table = _p_table([0.001] * 10, criteria=[False] * 10)
        row = matched_alpha(table, replay_methods=[KF]).iloc[0]
        assert row["alpha"] == 1.0
        assert row["rate"] == 0.0

    def test_warns_at_the_smallest_p_value_the_shuffles_give(self):
        plus_one = dataclasses.replace(KF, p_count="(k+1)/(n+1)")
        floor = 1 / (KF.n_shuffles + 1)
        table = _p_table([floor] * 3 + [0.5] * 17, method=plus_one)
        with pytest.warns(UserWarning, match="more shuffles"):
            row = matched_alpha(table, replay_methods=[plus_one]).iloc[0]
        assert row["alpha"] == floor
        assert row["rate"] == 0.0

    def test_k_over_n_has_no_alpha_when_too_many_null_events_have_p_zero(self):
        """KARLSSON_FRANK_2009 counts k / n, so an event no shuffle beats has p = 0."""
        table = _p_table([0.0] * 3 + [0.5] * 17)
        with pytest.warns(UserWarning, match="p_count='k/n'"):
            row = matched_alpha(table, replay_methods=[KF]).iloc[0]
        assert np.isnan(row["alpha"])

    def test_warns_at_the_two_sided_floor(self):
        """A two-sided shuffle p-value is at least 2 / (n_shuffles + 1)."""
        diba = dataclasses.replace(
            DIBA_BUZSAKI_2007, p_count="(k+1)/(n+1)", p_comparison="<"
        )
        floor = 2 / (diba.n_shuffles + 1)
        table = _p_table([floor] * 3 + [0.5] * 17, method=diba)
        with pytest.warns(UserWarning, match="more shuffles"):
            row = matched_alpha(table, replay_methods=[diba]).iloc[0]
        assert row["alpha"] == floor
        assert row["rate"] == 0.0

    def test_warns_with_too_few_null_events(self):
        table = _p_table([0.3] + [0.6] * 9)
        with pytest.warns(UserWarning, match="more null events"):
            row = matched_alpha(table, replay_methods=[KF]).iloc[0]
        assert row["alpha"] == 0.3
        assert row["rate"] == 0.0

    def test_no_alpha_when_too_many_correlations_are_perfect(self):
        fw = FOSTER_WILSON_2006
        table = _p_table([0.0] * 3 + [0.5] * 17, method=fw)
        with pytest.warns(UserWarning, match="p = 0"):
            row = matched_alpha(table, replay_methods=[fw]).iloc[0]
        assert np.isnan(row["alpha"])
        assert np.isnan(row["rate"])
        with pytest.raises(ValueError, match="no alpha holds"):
            apply_alpha(table, alpha={fw.name: row["alpha"]}, replay_methods=[fw])

    def test_an_ordinary_match_does_not_warn(self):
        table = _p_table([0.002, 0.01, 0.03, 0.04] + [0.5] * 16)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            matched_alpha(table, replay_methods=[KF])

    def test_a_missing_group_is_its_own_group(self):
        table = _p_table([0.01, 0.5, 0.01, 0.5]).assign(session=["a", "a", None, None])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            matched = matched_alpha(table, replay_methods=[KF], groups=["session"])
        assert matched["n_events"].tolist() == [2, 2]

    def test_matches_each_group_separately(self):
        table = pd.concat(
            [
                _p_table([0.001, 0.01, 0.5, 0.5]).assign(kind="shift"),
                _p_table([0.001, 0.03, 0.04, 0.5]).assign(kind="spike_time_uniform"),
            ]
        )
        matched = matched_alpha(
            table, replay_methods=[KF], target=0.25, groups=["kind"]
        ).set_index("kind")
        assert matched.loc["shift", "alpha"] == 0.01
        assert matched.loc["spike_time_uniform", "alpha"] == 0.03

    def test_refusals(self):
        table = _p_table([0.01, 0.5])
        with pytest.raises(ValueError, match="target must be"):
            matched_alpha(table, replay_methods=[KF], target=0.0)
        with pytest.raises(ValueError, match="not in replay_methods"):
            matched_alpha(table, replay_methods=[WU_2017])
        stricter = dataclasses.replace(KF, alpha=0.005)
        with pytest.raises(ValueError, match="do not follow"):
            matched_alpha(table, replay_methods=[stricter])
        with pytest.raises(ValueError, match="lacks columns"):
            matched_alpha(table.drop(columns=KF_CRITERION), replay_methods=[KF])
        with pytest.raises(ValueError, match="p_value"):
            matched_alpha(table.drop(columns="p_value"), replay_methods=[KF])
        for method in (SILVA_2015, CHENANI_2019, WU_FOSTER_2014):
            other = table.assign(method=method.name)
            with pytest.raises(ValueError, match="do not test a p-value"):
                matched_alpha(other, replay_methods=[method])
        diba = _p_table([0.01, 0.5], method=DIBA_BUZSAKI_2007)
        with pytest.warns(UserWarning, match="more null events"):
            matched_alpha(diba, replay_methods=[DIBA_BUZSAKI_2007])


class TestApplyAlpha:
    def test_rethresholds_named_methods_only(self):
        table = pd.concat(
            [
                _p_table([0.002, 0.03, 0.03], criteria=[True, True, False]),
                pd.DataFrame(
                    {
                        "event": [0, 1, 2],
                        "method": SILVA_2015.name,
                        "is_replay": [False, True, True],
                        "p_value": np.nan,
                        "error": "",
                    }
                ),
            ],
            ignore_index=True,
        )
        out = apply_alpha(table, alpha={KF.name: 0.01}, replay_methods=[KF, SILVA_2015])
        assert out["is_replay"].tolist() == [True, False, False, False, True, True]
        assert out["alpha"].tolist() == [0.01] * 3 + [SILVA_2015.alpha] * 3
        assert table["is_replay"].tolist()[:3] == [True, True, False]
        # A table method not in replay_methods keeps its verdicts, alpha NaN.
        unlisted = apply_alpha(table, alpha={KF.name: 0.01}, replay_methods=[KF])
        assert unlisted["is_replay"].tolist()[3:] == [False, True, True]
        assert unlisted["alpha"].isna().tolist() == [False] * 3 + [True] * 3

    def test_refusals(self):
        table = _p_table([0.01, 0.5])
        with pytest.raises(ValueError, match=r"in \(0, 1\]"):
            apply_alpha(table, alpha={KF.name: 0.0}, replay_methods=[KF])
        with pytest.raises(ValueError, match="not in the table"):
            apply_alpha(table, alpha={"kf": 0.01}, replay_methods=[KF])
        per_kind = pd.Series([0.01, 0.02], index=[KF.name, KF.name])
        with pytest.raises(ValueError, match="more than once"):
            apply_alpha(table, alpha=per_kind, replay_methods=[KF])
        with pytest.raises(ValueError, match="do not test a p-value"):
            apply_alpha(
                table.assign(method=SILVA_2015.name),
                alpha={SILVA_2015.name: 0.01},
                replay_methods=[SILVA_2015],
            )


@pytest.fixture(scope="module")
def sweeps_and_nulls(track):
    """Simulated sweeps, their cell-identity copies, decoded."""
    x = track.bin_centers[:, 0]
    rates = 0.5 + 25.0 * np.exp(
        -0.5 * ((x - np.linspace(0.0, 100.0, 20)[:, None]) / 8.0) ** 2
    )
    trains = [[] for _ in range(20)]
    intervals = []
    for index in range(8):
        event = simulate_replay_event(
            track, rates, kind="sweep", speed=400.0, rate_gain=4.0, rng=index
        )
        start = 2.0 * index
        for cell, train in enumerate(event.spike_times):
            trains[cell].append(np.asarray(train) + start)
        intervals.append((start, start + event.duration))
    trains = [np.concatenate(parts) for parts in trains]
    intervals = np.asarray(intervals)
    null = null_events(trains, intervals, kind="cell_identity", n_copies=4, rng=0)
    return rates, (trains, intervals), (null.spike_times, null.intervals)


def _compare(track, rates, trains, intervals, methods):
    events, counts = decode_intervals(track, trains, intervals, rates, dt=DT)
    return compare_replay_methods(
        track,
        events,
        replay_methods=methods,
        spike_counts=counts,
        spike_times=trains,
        encoding_models=rates,
        dt=DT,
        rng=0,
    )


def test_apply_alpha_matches_running_the_method_at_that_alpha(track, sweeps_and_nulls):
    """Rethresholding the table equals running the method at the new alpha."""
    # Real sweeps and their cell-identity copies, so p-values spread out.
    rates, real, null = sweeps_and_nulls
    trains = [
        np.concatenate([a, b + 100.0]) for a, b in zip(*[real[0], null[0]], strict=True)
    ]
    intervals = np.vstack([real[1], null[1] + 100.0])
    methods = [
        dataclasses.replace(WU_2017, n_shuffles=200),
        dataclasses.replace(DIBA_BUZSAKI_2007, n_shuffles=200),
        FOSTER_WILSON_2006,
        # A segment-detection test with a decoding null.
        dataclasses.replace(IGATA_2021, n_shuffles=50),
    ]
    table = _compare(track, rates, trains, intervals, methods)
    # Igata's p-values over 50 shuffles sit near 0.5 to 0.8 for these
    # events, so an alpha of 0.8 changes some verdict for any seed.
    alphas = dict(zip([m.name for m in methods], [0.011, 0.3, 0.5, 0.8], strict=True))
    rerun = _compare(
        track,
        rates,
        trains,
        intervals,
        [dataclasses.replace(m, alpha=alphas[m.name]) for m in methods],
    )
    applied = apply_alpha(table, alpha=alphas, replay_methods=methods)
    np.testing.assert_array_equal(applied["is_replay"], rerun["is_replay"])
    np.testing.assert_array_equal(applied["p_value"], rerun["p_value"])
    # Each method's verdicts change at its new alpha, so the check bites.
    changed = applied["is_replay"].to_numpy() != table["is_replay"].to_numpy()
    assert set(table.loc[changed, "method"]) == set(alphas)


def test_apply_alpha_matches_a_rerun_with_two_templates(track, sweeps_and_nulls):
    """Diba & Buzsáki's template choice does not depend on alpha.

    Each event goes to the template with more active cells, then larger
    ``|rho|``, significant or not, so rethresholding the table equals running
    the method at the new alpha on both templates. The sweeps follow
    ``partial``'s order, which keeps half the cells; ``shuffled`` keeps them
    all in a shuffled order. A choice among the significant templates first
    would take ``partial`` at 0.1 and ``shuffled`` at 0.001, where nothing
    is significant.
    """
    rates, (trains, intervals), _ = sweeps_and_nulls
    partial = rates.copy()
    partial[len(rates) // 2 :] = 1.0  # below 5 Hz: not template cells
    shuffled = rates[np.random.default_rng(3).permutation(len(rates))]
    templates = {"partial": partial, "shuffled": shuffled}
    method = dataclasses.replace(DIBA_BUZSAKI_2007, n_shuffles=200)

    def run(alpha):
        events, counts = decode_intervals(track, trains, intervals, rates, dt=DT)
        return compare_replay_methods(
            track,
            events,
            replay_methods=[dataclasses.replace(method, alpha=alpha)],
            spike_counts=counts,
            spike_times=trains,
            encoding_models=templates,
            dt=DT,
            rng=0,
        )

    table, rerun = run(method.alpha), run(0.001)
    assert table["template"].notna().all()
    applied = apply_alpha(table, alpha={method.name: 0.001}, replay_methods=[method])
    np.testing.assert_array_equal(applied["template"], rerun["template"])
    np.testing.assert_array_equal(applied["is_replay"], rerun["is_replay"])
    np.testing.assert_array_equal(applied["p_value"], rerun["p_value"])


def _two_segment_method(choose):
    """Tested quantities on segments under a 10 cm jump rule."""
    return ReplayMethod(
        name=f"two_segments_{choose}",
        reference="test",
        score=None,
        nulls=("time_bin_permutation",),
        n_shuffles=999,
        tested_quantities={"mean_mean_jump": "less"},
        segmentation=ReplaySegmentation({"max_jump": 10.0}, choose=choose),
    )


@pytest.fixture(scope="module")
def two_segment_event():
    """A jumpy 12-bin segment, then a smooth 10-bin one."""
    env = Environment.linear_track(
        endpoints=[[0.0, 0.0], [40.0, 0.0]], bin_size=1.0, units="cm"
    )
    path = [0, 1, 6, 8, 2, 3, 7, 9, 4, 5, 10, 11, *range(25, 35)]
    event = DecodingResult(
        posterior=np.eye(env.n_bins)[path], env=env, times=np.arange(len(path)) * DT
    )
    return env, event


def test_alpha_recalibration_refuses_a_segment_chosen_by_its_p_value(
    two_segment_event,
):
    """choose='any' with tested quantities reports a segment that alpha picks."""
    env, event = two_segment_event
    method = _two_segment_method("any")
    table = compare_replay_methods(env, [event], replay_methods=[method], rng=0)
    rerun = compare_replay_methods(
        env,
        [event],
        replay_methods=[dataclasses.replace(method, alpha=0.01)],
        rng=0,
    )
    # At 0.05 the longest segment is significant and reported; at 0.01 it
    # is not, and the next segment is reported with a smaller p-value, so
    # the table's single p-value cannot give the verdict at 0.01.
    assert table["p_value"].iloc[0] > 0.01
    assert rerun["is_replay"].iloc[0]
    assert rerun["p_value"].iloc[0] < 0.01
    assert rerun["segment_start_time"].iloc[0] > table["segment_start_time"].iloc[0]
    with pytest.raises(ValueError, match="chose among segments"):
        apply_alpha(table, alpha={method.name: 0.01}, replay_methods=[method])
    with pytest.raises(ValueError, match="chose among segments"):
        matched_alpha(table, replay_methods=[method])
    published = table.assign(method=WIDLOSKI_FOSTER_2025.name)
    with pytest.raises(ValueError, match="chose among segments"):
        matched_alpha(published, replay_methods=[WIDLOSKI_FOSTER_2025])


def test_apply_alpha_matches_a_rerun_on_the_longest_segment(two_segment_event):
    """choose='longest' tests one segment whatever alpha is."""
    env, event = two_segment_event
    method = _two_segment_method("longest")
    table = compare_replay_methods(env, [event], replay_methods=[method], rng=0)
    rerun = compare_replay_methods(
        env,
        [event],
        replay_methods=[dataclasses.replace(method, alpha=0.01)],
        rng=0,
    )
    applied = apply_alpha(table, alpha={method.name: 0.01}, replay_methods=[method])
    assert table["is_replay"].iloc[0] != applied["is_replay"].iloc[0]
    np.testing.assert_array_equal(applied["is_replay"], rerun["is_replay"])
    np.testing.assert_array_equal(applied["p_value"], rerun["p_value"])


def test_matched_alpha_holds_the_false_positive_rate(track, sweeps_and_nulls):
    """Workflow: match on cell-identity copies, then call the real events.

    ``matched_alpha`` promises the target rate, 0.1, on the copies it was
    given: at most 12 of the 128 may be replay, so alpha is their 13th
    smallest p-value. On fresh copies it promises no rate. Alpha is an
    estimate from 128 events, and 128 fresh events add their own spread.

    What holds on fresh copies is an upper bound. If they are exchangeable
    with the fitted copies, the fresh p-values below the 13th smallest
    fitted one are the fresh ones met before the 13th fitted one when all
    256 are read in increasing order, in random order of origin. That count
    is negative hypergeometric: 12.9 on average, and above 27 with
    probability 0.0046 for each method. Tied p-values (200 shuffles give 201
    values) only lower the count, so no lower bound holds.

    The copies are 16 of each of 8 real events, so they are exchangeable
    within a real event only. That did not widen the count's spread:
    splitting the null p-values of 60 such tables (seeds 0 to 59) within
    events, 100,000 times, put the count above 27 with probability 0.0034
    (Wu) and 0.0036 (Diba).
    """
    rates, real, _ = sweeps_and_nulls
    methods = [
        dataclasses.replace(WU_2017, n_shuffles=200),
        dataclasses.replace(DIBA_BUZSAKI_2007, n_shuffles=200),
    ]

    def copies(seed):
        null = null_events(*real, kind="cell_identity", n_copies=16, rng=seed)
        return _compare(track, rates, null.spike_times, null.intervals, methods)

    fit_table = copies(seed=0)
    matched = matched_alpha(fit_table, replay_methods=methods, target=0.1)
    assert (matched["n_events"] == 128).all()
    assert (matched["rate"] <= 0.1).all()
    alphas = matched.set_index("method")["alpha"]
    # apply_alpha at the matched alpha reproduces the rate matched_alpha reports.
    on_fit = detection_rates(
        apply_alpha(fit_table, alpha=alphas, replay_methods=methods)
    )
    np.testing.assert_allclose(on_fit["rate"], matched["rate"])

    held_out = detection_rates(
        apply_alpha(copies(seed=1), alpha=alphas, replay_methods=methods)
    )
    assert held_out["n_events"].eq(128).all()
    # 256 p-values, 128 of them fresh, read until the 13th fitted one.
    fresh_below_alpha = nhypergeom(256, 128, int(0.1 * 128) + 1)
    high = int(fresh_below_alpha.ppf(1 - (1 - COVERAGE) / 2))
    assert (held_out["n_replay"] <= high).all(), held_out
    real_table = apply_alpha(
        _compare(track, rates, *real, methods), alpha=alphas, replay_methods=methods
    )
    assert (detection_rates(real_table)["rate"] >= 0.5).all()
