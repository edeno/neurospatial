"""A method's p-value counts shuffles, and meets alpha, as its paper did."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from neurospatial import Environment
from neurospatial.decoding import DecodingResult
from neurospatial.replay import (
    ReplayMethod,
    apply_alpha,
    compare_replay_methods,
    detect_rank_order_replay,
    detect_replay,
    fit_linear_trajectory,
    matched_alpha,
    weighted_correlation,
)
from neurospatial.replay.methods import DIBA_BUZSAKI_2007, IGATA_2021
from neurospatial.stats.shuffle import ShuffleTestResult

DT = 0.02


@pytest.fixture(scope="module")
def sweep():
    """A noisy sweep along a 100 cm track, decoded in 12 time bins."""
    env = Environment.linear_track(
        endpoints=[[0.0, 0.0], [100.0, 0.0]], bin_size=5.0, units="cm"
    )
    rng = np.random.default_rng(3)
    posterior = rng.uniform(0.0, 1.0, (12, env.n_bins))
    posterior[np.arange(12), np.arange(12)] += 2.0
    posterior /= posterior.sum(axis=1, keepdims=True)
    return env, posterior, DT * np.arange(12)


def _method(**changes):
    fields = {
        "name": "counted",
        "reference": "test",
        "score": weighted_correlation,
        "nulls": ("column_cycle",),
        "n_shuffles": 99,
    }
    return ReplayMethod(**{**fields, **changes})


@pytest.fixture
def spy(monkeypatch):
    """Every replay_significance result detect_replay gets."""
    import neurospatial.replay.significance as significance

    results = []
    original = significance.replay_significance

    def recorded(*args, **kwargs):
        results.append(original(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(significance, "replay_significance", recorded)
    return results


@pytest.mark.parametrize("p_count", ["(k+1)/(n+1)", "k/n"])
def test_the_p_value_counts_the_shuffles_as_the_method_says(sweep, spy, p_count):
    """Counted by hand from the null scores the test drew."""
    env, posterior, times = sweep
    result = detect_replay(
        env, posterior, times, replay_method=_method(p_count=p_count), rng=0
    )
    (test,) = spy[0].shuffles.values()
    k = int(np.sum(test.null_scores >= test.observed_score))
    n = test.null_scores.size
    assert 0 < k < n  # the two counts differ on this event
    expected = (k + 1) / (n + 1) if p_count == "(k+1)/(n+1)" else k / n
    assert result.p_value == pytest.approx(expected, rel=1e-12)


def _null(observed: float, n_at_least: int, n: int) -> ShuffleTestResult:
    """``n`` shuffles, ``n_at_least`` of them at least ``observed``."""
    null = np.r_[np.full(n_at_least, observed + 1.0), np.full(n - n_at_least, -1.0)]
    return ShuffleTestResult.from_null(observed, null, shuffle_type="column_cycle")


@pytest.mark.parametrize(
    ("p_count", "p_comparison", "p_value", "is_replay"),
    [
        ("(k+1)/(n+1)", "<", 6 / 101, False),
        ("k/n", "<", 0.05, False),
        ("k/n", "<=", 0.05, True),
    ],
)
def test_an_event_at_the_threshold_passes_only_an_inclusive_cut(
    sweep, monkeypatch, p_count, p_comparison, p_value, is_replay
):
    """5 of 100 shuffles at least as high: k / n is alpha exactly."""
    import neurospatial.replay.significance as significance
    from neurospatial.replay.significance import ReplaySignificanceResult

    env, posterior, times = sweep
    observed = float(weighted_correlation(env, posterior, times).score)

    def fixed(*args, **kwargs):
        return ReplaySignificanceResult(
            observed=weighted_correlation(env, posterior, times),
            shuffles={"column_cycle": _null(abs(observed), 5, 100)},
            alternative="greater",
            use_absolute=True,
        )

    monkeypatch.setattr(significance, "replay_significance", fixed)
    method = _method(n_shuffles=100, p_count=p_count, p_comparison=p_comparison)
    result = detect_replay(env, posterior, times, replay_method=method, rng=0)
    assert result.p_value == pytest.approx(p_value, rel=1e-12)
    assert result.is_replay is is_replay


@pytest.fixture(scope="module")
def place_code():
    """40 cells with fields in order along a 200 cm track."""
    env = Environment.linear_track(
        endpoints=[[0.0, 0.0], [200.0, 0.0]], bin_size=4.0, units="cm"
    )
    x = env.bin_centers[:, 0]
    rates = 0.5 + 25.0 * np.exp(
        -0.5 * ((x - np.linspace(0.0, 200.0, 40)[:, None]) / 10.0) ** 2
    )
    return env, rates


@pytest.mark.parametrize(("n_at_least", "is_replay"), [(25, True), (26, False)])
def test_diba_allows_25_of_500_shuffles_in_one_tail(
    place_code, monkeypatch, n_at_least, is_replay
):
    """'More ... correlated ... than 95 percent of the shuffled events'.

    An event at least as correlated as all but 25 of 500 shuffles is more
    correlated than 475 of them, 95%: k / n = 0.05 in its tail, doubled to
    the two-sided 0.1, which passes alpha = 0.1 inclusively.
    """
    import neurospatial.replay.rank_order as rank_order

    env, rates = place_code
    trains = [np.array([]) for _ in range(40)]
    for k, cell in enumerate(range(10, 22)):
        trains[cell] = np.array([1.0 + 0.005 * k])

    def fixed(pairs, score, n_shuffles, alternative, rng):
        null = np.r_[
            np.full(n_at_least, score + 0.01), np.zeros(n_shuffles - n_at_least)
        ]
        return ShuffleTestResult.from_null(
            score, null, shuffle_type="cell_order", alternative=alternative
        )

    monkeypatch.setattr(rank_order, "_cell_order_test", fixed)
    result = detect_rank_order_replay(
        env, trains, (1.0, 1.2), rates, rank_order_method=DIBA_BUZSAKI_2007, rng=0
    )
    assert result.p_value == pytest.approx(2 * n_at_least / 500, rel=1e-12)
    assert result.is_replay is is_replay
    default = dataclasses.replace(
        DIBA_BUZSAKI_2007, p_count="(k+1)/(n+1)", p_comparison="<"
    )
    assert not detect_rank_order_replay(
        env, trains, (1.0, 1.2), rates, rank_order_method=default, rng=0
    ).is_replay


def test_apply_alpha_compares_as_the_method_does():
    """A p-value equal to the new alpha passes only an inclusive method."""
    methods = [
        _method(name=name, p_count="k/n", p_comparison=comparison)
        for name, comparison in (("strict", "<"), ("inclusive", "<="))
    ]
    table = pd.DataFrame(
        {
            "event": [0, 0],
            "method": ["strict", "inclusive"],
            "is_replay": [False, True],
            "p_value": [0.05, 0.05],
            "error": ["", ""],
        }
    )
    redone = apply_alpha(
        table, alpha={"strict": 0.05, "inclusive": 0.05}, replay_methods=methods
    )
    assert redone["is_replay"].tolist() == [False, True]


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: _method(p_count="k / n"), "p_count"),
        (lambda: _method(p_comparison=">"), "p_comparison"),
        (lambda: _method(p_ties="strict"), "p_ties"),
    ],
)
def test_unknown_rules_are_refused(build, match):
    with pytest.raises(ValueError, match=match):
        build()


@pytest.fixture(scope="module")
def tied():
    """A 4-bin straight line: its reversal and itself tie it under permutation."""
    env = Environment.linear_track(
        endpoints=[[0.0, 0.0], [100.0, 0.0]], bin_size=5.0, units="cm"
    )
    return env, np.eye(env.n_bins)[[2, 5, 8, 11]], DT * np.arange(4)


def _line_method(**changes):
    fields = {
        "name": "line",
        "reference": "test",
        "score": fit_linear_trajectory,
        "score_options": {"method": "map"},
        "nulls": ("time_bin_permutation",),
        "n_shuffles": 99,
    }
    return ReplayMethod(**{**fields, **changes})


@pytest.mark.parametrize("p_count", ["(k+1)/(n+1)", "k/n"])
@pytest.mark.parametrize("p_ties", ["count", "exclude"])
def test_tied_shuffles_count_against_the_event_only_when_counted(
    tied, spy, p_count, p_ties
):
    """R² = 1 for the line, its reversal and itself; no shuffle beats it.

    Counted by hand from the null scores: the shuffles at least as high are
    the ties, so excluding them leaves k = 0.
    """
    env, posterior, times = tied
    method = _line_method(p_count=p_count, p_ties=p_ties)
    result = detect_replay(env, posterior, times, replay_method=method, rng=0)
    (test,) = spy[-1].shuffles.values()
    ties = int(np.sum(test.null_scores == test.observed_score))
    assert ties > 5  # 99 permutations of 4 bins: about 2 in 24 tie
    assert np.sum(test.null_scores > test.observed_score) == 0
    k = ties if p_ties == "count" else 0
    n = test.null_scores.size
    expected = (k + 1) / (n + 1) if p_count == "(k+1)/(n+1)" else k / n
    assert result.p_value == pytest.approx(expected, rel=1e-12)
    assert result.is_replay is (p_ties == "exclude")


def test_tables_keep_the_tie_rule_through_alpha(tied):
    """compare_replay_methods p-values follow the tie rule; apply_alpha and
    matched_alpha then threshold them as the method compares."""
    env, posterior, times = tied
    methods = [
        _line_method(name=name, p_ties=ties)
        for name, ties in (("counted", "count"), ("excluded", "exclude"))
    ]
    events = [DecodingResult(posterior=posterior, env=env, times=times)] * 4
    table = compare_replay_methods(env, events, replay_methods=methods, rng=0)
    rows = table.set_index("method")
    assert (rows.loc["excluded", "p_value"] == 0.01).all()
    assert (rows.loc["counted", "p_value"] > 0.05).all()
    assert rows.loc["excluded", "is_replay"].all()
    assert not rows.loc["counted", "is_replay"].any()
    redone = apply_alpha(
        table, alpha={"counted": 0.2, "excluded": 0.01}, replay_methods=methods
    ).set_index("method")
    assert redone.loc["counted", "is_replay"].all()
    assert not redone.loc["excluded", "is_replay"].any()  # p = 0.01 is not < 0.01
    # The excluded method's matched alpha is its floor, 1 / (n + 1).
    with pytest.warns(UserWarning, match="smallest p-value"):
        matched = matched_alpha(table, replay_methods=methods, target=0.5)
    alphas = matched.set_index("method")["alpha"]
    assert alphas["excluded"] == 0.01


@pytest.mark.parametrize(("p_ties", "is_replay"), [("count", False), ("exclude", True)])
def test_an_event_every_shuffle_ties_passes_only_when_ties_are_excluded(
    tied, spy, p_ties, is_replay
):
    """Two time bins: the only other order is the line reversed, R² = 1 again.

    Every shuffle ties the event, so no shuffle can change it: counted ties
    give p = 1, excluded ties give k = 0, and the event is always replay,
    whatever it holds.
    """
    env, posterior, times = tied
    method = _line_method(p_count="k/n", p_ties=p_ties)
    result = detect_replay(env, posterior[:2], times[:2], replay_method=method, rng=0)
    (test,) = spy[-1].shuffles.values()
    assert np.all(test.null_scores == test.observed_score)
    assert result.p_value == (1.0 if p_ties == "count" else 0.0)
    assert result.is_replay is is_replay


def test_ties_cannot_be_excluded_when_the_shuffles_only_look_for_a_segment():
    """A shuffle with a segment ties the event, so none could count against it."""
    with pytest.raises(ValueError, match="trajectory segment is found"):
        dataclasses.replace(IGATA_2021, p_ties="exclude")
    with_score = dataclasses.replace(
        IGATA_2021, score=weighted_correlation, p_ties="exclude"
    )
    assert with_score.p_ties == "exclude"


@pytest.mark.parametrize(("p_ties", "p_value"), [("count", 1.0), ("exclude", 0.01)])
def test_tested_quantities_count_ties_as_the_method_says(sweep, p_ties, p_value):
    """A decoded position that never moves: every permutation has the same jump.

    WIDLOSKI_FOSTER_2025 tests its mean jump this way. 99 ties of 99 give
    100 / 100 when they count and 1 / 100 when they do not.
    """
    env, _, times = sweep
    posterior = np.zeros((len(times), env.n_bins))
    posterior[:, 5] = 1.0
    method = _method(
        score=None,
        nulls=("time_bin_permutation",),
        p_ties=p_ties,
        tested_quantities={"mean_mean_jump": "less"},
    )
    result = detect_replay(env, posterior, times, replay_method=method, rng=0)
    assert result.tested_p_values["mean_mean_jump"] == pytest.approx(p_value)
    assert result.is_replay == (p_ties == "exclude")
