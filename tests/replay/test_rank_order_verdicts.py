"""Rank-order verdicts: the t-distribution, alpha, templates and pooled SSIs."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy import stats

from neurospatial import Environment
from neurospatial.decoding import DecodingResult
from neurospatial.replay import (
    RankOrderMethod,
    compare_replay_methods,
    detect_rank_order_replay,
)
from neurospatial.replay.methods import (
    CHENANI_2019,
    DIBA_BUZSAKI_2007,
    FOSTER_WILSON_2006,
)

DT = 0.02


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


def _firing(order, n_cells=40, start=1.0, step=0.005):
    """One spike per cell, the k-th cell of ``order`` at start + k * step."""
    trains = [np.array([]) for _ in range(n_cells)]
    for k, cell in enumerate(order):
        trains[cell] = np.array([start + step * k])
    return trains


class TestFosterWilson:
    def test_p_value_is_the_t_distribution_of_rho_with_n_minus_2_df(self, place_code):
        """14 cells fire in a partly shuffled field order: rho = 0.69."""
        env, rates = place_code
        order = [11, 10, 14, 12, 22, 13, 17, 15, 23, 16, 19, 21, 18, 20]
        result = detect_rank_order_replay(
            env, _firing(order), (1.0, 1.2), rates, rank_order_method=FOSTER_WILSON_2006
        )
        reference = stats.spearmanr(np.arange(14), order)
        assert result.score == pytest.approx(reference.statistic)
        assert 0.6 < result.score < 0.8
        t = result.score * np.sqrt(12 / (1 - result.score**2))
        assert result.p_value == pytest.approx(2 * stats.t.sf(t, 12), rel=1e-9)
        # scipy's spearmanr p-value uses the same t-distribution.
        assert result.p_value == pytest.approx(reference.pvalue, rel=1e-9)
        assert result.is_replay

    def test_a_perfect_sequence_has_p_zero(self, place_code):
        env, rates = place_code
        result = detect_rank_order_replay(
            env,
            _firing(range(10, 24)),
            (1.0, 1.2),
            rates,
            rank_order_method=FOSTER_WILSON_2006,
        )
        assert result.score == pytest.approx(1.0)
        assert result.p_value == 0.0
        assert result.is_replay


def test_a_p_value_equal_to_alpha_is_not_replay(place_code):
    """12 cells in field order against 19 permutations: p = 1 / 20 = alpha."""
    env, rates = place_code
    method = RankOrderMethod(
        name="cell_order_19",
        reference="test",
        test="cell_order",
        alternative="greater",
        n_shuffles=19,
        alpha=0.05,
    )
    spikes = _firing(range(10, 22))
    result = detect_rank_order_replay(
        env, spikes, (1.0, 1.2), rates, rank_order_method=method, rng=0
    )
    assert result.p_value == 1 / 20
    assert not result.is_replay
    above = dataclasses.replace(method, name="alpha_above", alpha=0.051)
    assert detect_rank_order_replay(
        env, spikes, (1.0, 1.2), rates, rank_order_method=above, rng=0
    ).is_replay


def test_diba_prefers_the_template_with_more_cells(place_code):
    """Diba & Buzsaki (2007): more participating cells first, then |rho|.

    20 cells fire; on template "all" (40 template cells) their order gives
    rho = 0.86. Template "few" keeps 15 of them as template cells (the
    others peak below 5 Hz), which fire in perfect order: rho = 1 on 15
    cells. Both are replay; "all" has more cells.
    """
    env, rates = place_code
    few = rates.copy()
    few[[c for c in range(40) if not 10 <= c < 25]] *= 0.1
    order = [10, 11, 12, 13, 14, 15, 16, 17, 25, 18, 19, 26, 20, 27, 21, 28, 22, 29]
    order += [23, 24]
    templates = {"all": rates, "few": few}
    spikes = _firing(order)
    each = {
        name: detect_rank_order_replay(
            env,
            spikes,
            (1.0, 1.2),
            templates,
            rank_order_method=DIBA_BUZSAKI_2007,
            template=name,
            rng=0,
        )
        for name in templates
    }
    assert each["all"].is_replay
    assert each["few"].is_replay
    assert each["all"].score == pytest.approx(stats.spearmanr(range(20), order)[0])
    assert each["few"].score == pytest.approx(1.0)
    chosen = detect_rank_order_replay(
        env,
        spikes,
        (1.0, 1.2),
        templates,
        rank_order_method=DIBA_BUZSAKI_2007,
        rng=0,
    )
    assert chosen.template == "all"


def test_diba_breaks_a_tie_in_cells_by_the_size_of_rho_not_its_sign():
    """Reverse replay of one direction: rho = -1 beats a weak positive rho.

    12 cells have fields in order along "right_runs" and in a random order
    along "left_runs". They fire in the reverse of "right_runs", so both
    templates have 12 active cells and "right_runs" has the larger |rho|.
    """
    env = Environment.linear_track(
        endpoints=[[0.0, 0.0], [200.0, 0.0]], bin_size=4.0, units="cm"
    )
    x = env.bin_centers[:, 0]
    centers = np.linspace(5.0, 195.0, 12)
    shuffled = np.random.default_rng(1).permutation(centers)
    templates = {
        "left_runs": 20 * np.exp(-((x - shuffled[:, None]) ** 2) / 200),
        "right_runs": 20 * np.exp(-((x - centers[:, None]) ** 2) / 200),
    }
    spikes = _firing(range(11, -1, -1), n_cells=12, step=0.01)
    other = stats.spearmanr(-centers, shuffled).statistic
    assert 0 < other < 0.5  # a choice by signed rho would take "left_runs"
    result = detect_rank_order_replay(
        env,
        spikes,
        (1.0, 1.12),
        templates,
        rank_order_method=DIBA_BUZSAKI_2007,
        rng=0,
    )
    assert result.template == "right_runs"
    assert result.score == pytest.approx(-1.0)
    assert result.is_replay


def test_only_the_chosen_template_is_shuffled(place_code, monkeypatch):
    """The template is chosen without p-values, so one cell-order test runs.

    The chosen template keeps its own stream: the result is the one testing
    every template gave (pinned from that code: p = 2 / 501, z = 3.887...).
    """
    import neurospatial.replay.rank_order as rank_order

    env, rates = place_code
    few = rates.copy()
    few[[c for c in range(40) if not 10 <= c < 25]] *= 0.1
    order = [10, 11, 12, 13, 14, 15, 16, 17, 25, 18, 19, 26, 20, 27, 21, 28, 22, 29]
    order += [23, 24]
    tests = []
    original = rank_order._cell_order_test

    def counting(*args, **kwargs):
        tests.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(rank_order, "_cell_order_test", counting)
    result = detect_rank_order_replay(
        env,
        _firing(order),
        (1.0, 1.2),
        {"all": rates, "few": few, "rev": rates[::-1]},
        rank_order_method=DIBA_BUZSAKI_2007,
        rng=3,
    )
    assert len(tests) == 1
    assert result.template == "all"
    assert result.p_value == 0.0  # k / n: no permutation is as extreme
    assert result.n_shuffles_used == 500
    assert result.z_scores["cell_order"] == pytest.approx(3.887256637203999, rel=1e-9)


def _epoch(env, n_cells, orders, start=10.0):
    """One event per order, 1 s apart, and decoded events holding only times."""
    trains = [[] for _ in range(n_cells)]
    events = []
    for index, order in enumerate(orders):
        onset = start + index
        for k, cell in enumerate(order):
            trains[cell].append(onset + 0.01 * k)
        times = onset + DT / 2 + DT * np.arange(5)
        events.append(
            DecodingResult(
                posterior=np.full((5, env.n_bins), 1.0 / env.n_bins),
                env=env,
                times=times,
            )
        )
    return [np.sort(np.array(train)) for train in trains], events


class TestChenaniPooledShuffles:
    def test_the_null_is_the_largest_ssi_over_templates(self, place_code):
        """With a second template in reverse field order, every shuffle's
        largest SSI is |SSI| >= 0. An event with rho = 0 then has p = 1;
        from one template alone, about half the shuffles fall below 0.
        """
        env, rates = place_code
        cells = [5, 10, 15, 20, 25, 30, 35]
        order = [cells[k] for k in (0, 3, 5, 6, 4, 2, 1)]  # rho = 0
        assert stats.spearmanr(range(7), order)[0] == pytest.approx(0.0, abs=1e-12)
        trains, events = _epoch(env, 40, [order] * 3)
        table = compare_replay_methods(
            env,
            events,
            replay_methods=[CHENANI_2019],
            spike_times=trains,
            encoding_models={"out": rates, "in": rates[::-1]},
            dt=DT,
            rng=0,
        )
        np.testing.assert_allclose(table["score"], 0.0, atol=1e-12)
        np.testing.assert_array_equal(table["p_value"], 1.0)

    def test_cells_without_a_field_are_not_active(self, place_code):
        """3 cells with a field and 3 without fire: fewer than 5 active cells."""
        env, rates = place_code
        maps = rates[[5, 20, 35, 0, 1, 2]].copy()
        maps[3:] = 0.0
        trains, events = _epoch(env, 6, [[0, 3, 1, 4, 2, 5]] * 2)
        table = compare_replay_methods(
            env,
            events,
            replay_methods=[dataclasses.replace(CHENANI_2019, min_epoch_events=1)],
            spike_times=trains,
            encoding_models=maps,
            dt=DT,
            rng=0,
        )
        assert table["score"].isna().all()
        assert not table["is_replay"].any()
        assert (table["error"] != "").all()


def _spike_order_call(name):
    """A spike-order entry point that reads templates, as f(env, models, template)."""
    from neurospatial.replay import dataset_values, detect_template_match_replay
    from neurospatial.replay.methods import JI_WILSON_2007

    method = dataclasses.replace(DIBA_BUZSAKI_2007, template_choice="most_active")
    trains = _firing(range(40))
    calls = {
        "rank_order": lambda env, models, template: detect_rank_order_replay(
            env,
            trains,
            (1.0, 1.2),
            models,
            rank_order_method=method,
            template=template,
            rng=0,
        ),
        "template_match": lambda env, models, template: detect_template_match_replay(
            env,
            trains,
            (1.0, 1.2),
            models,
            template_match_method=JI_WILSON_2007,
            template=template,
            rng=0,
        ),
        "dataset": lambda env, models, template: dataset_values(
            env,
            np.array([[1.0, 1.2]]),
            replay_method=method,
            encoding_models=models,
            template=template,
            spike_times=trains,
        ),
    }
    return calls[name]


@pytest.mark.parametrize("name", ["rank_order", "template_match", "dataset"])
def test_spike_order_methods_refuse_the_same_template_inputs(place_code, name):
    """Every spike-order entry point refuses unusable templates alike."""
    env, rates = place_code
    run = _spike_order_call(name)
    with pytest.raises(ValueError, match="needs a mapping of rate maps"):
        run(env, rates, "left")
    with pytest.raises(ValueError, match="not one of"):
        run(env, {"left": rates}, "right")
    with pytest.raises(ValueError, match="empty mapping"):
        run(env, {}, None)
    with pytest.raises(ValueError, match="no environment in env"):
        run({"left": env}, {"left": rates, "right": rates}, None)
    with pytest.raises(ValueError, match="mapping of environments needs"):
        run({"left": env}, rates, None)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("name", ["rank_order", "template_match"])
def test_template_order_does_not_change_the_shuffles(place_code, name, seed):
    """Each template draws from a stream named for it, as in every replay test.

    A weak sequence keeps the p-values between their floor and 1, so a
    template given another template's random draws would get another
    p-value. The two templates score differently: template matching
    breaks a tie of score and p-value by order, so with identical templates
    the order would decide whenever their p-values happen to tie.
    """
    from neurospatial.replay import detect_template_match_replay
    from neurospatial.replay.methods import LEE_WILSON_2002

    env, rates = place_code
    order = [12, 30, 14, 11, 25, 16, 13, 33, 18, 15, 20, 28, 17, 22, 19, 35]
    spikes = _firing(order)
    # Only cells 10-19 have a field on the second template.
    few = rates.copy()
    few[[c for c in range(40) if not 10 <= c < 20]] = np.nan
    templates = {"forward": rates, "few": few}
    reordered = dict(reversed(list(templates.items())))

    def run(models, template=None):
        if name == "rank_order":
            method = dataclasses.replace(
                DIBA_BUZSAKI_2007, template_choice="most_active", n_shuffles=99
            )
            return detect_rank_order_replay(
                env,
                spikes,
                (1.0, 1.2),
                models,
                rank_order_method=method,
                template=template,
                rng=seed,
            )
        # Sampled, not enumerated, match probabilities draw from the stream.
        method = dataclasses.replace(
            LEE_WILSON_2002,
            template_choice="largest_score",
            exact_max_letters=2,
            n_samples=200,
        )
        return detect_template_match_replay(
            env,
            spikes,
            (1.0, 1.2),
            models,
            template_match_method=method,
            template=template,
            rng=seed,
        )

    assert run(templates, "forward").score != run(templates, "few").score
    first, second = run(templates), run(reordered)
    assert first.template == second.template
    assert first.p_value < 1.0
    assert first.p_value == second.p_value
    assert dict(first.z_scores) == dict(second.z_scores)
    assert first.score == second.score
