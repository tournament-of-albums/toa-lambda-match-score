import itertools

import numpy as np
import pytest
from scipy.special import expit

from match_score import robustness as robustness_module
from match_score.fit import group_by_size
from match_score.models import MODELS
from match_score.robustness import robustness

ADJACENT_BT = MODELS["adjacent-bt"]
PL = MODELS["pl"]
SYM_PL = MODELS["sym-pl"]
DISTRIBUTIONS = [m for m in MODELS.values() if m.is_distribution]

ALBUMS = [f"album{i}" for i in range(12)]


def random_matches(seed, sizes, albums=12):
    rng = np.random.default_rng(seed)
    return [list(rng.choice(albums, size=n, replace=False)) for n in sizes]


def test_adjacent_bt_is_toa_lambda_scores_formula():
    """4 p (1 - p) summed over adjacent pairs, p = expit(s_winner - s_loser)."""
    s = np.array([0.5, -0.2, 1.1, 0.0])
    orders = [[0, 1, 2], [2, 3]]
    expected = np.zeros(4)
    for order in orders:
        for w, lo in zip(order, order[1:]):
            p = expit(s[w] - s[lo])
            expected[w] += 4 * p * (1 - p)
            expected[lo] += 4 * p * (1 - p)
    actual = robustness(ADJACENT_BT, group_by_size(orders), s, ALBUMS)
    assert actual == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("model", MODELS.values(), ids=str)
def test_even_bradley_terry_pair_contributes_one(model):
    groups = group_by_size([[0, 1]])
    assert robustness(model, groups, np.zeros(2), ALBUMS) == pytest.approx([1, 1])


def harmonic(n):
    return sum(1 / k for k in range(1, n + 1))


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_pl_perfect_match_value(n):
    """At equal scores, PL's expected curvature per album is (n - H_n)/n, where
    H_n = 1 + 1/2 + ... + 1/n; robustness is 4 times that."""
    groups = group_by_size([list(range(n))])
    r = robustness(PL, groups, np.zeros(n), ALBUMS)
    assert r == pytest.approx(np.full(n, 4 * (n - harmonic(n)) / n), rel=1e-12)


def test_sym_pl_perfect_match_values():
    """Golden values at equal scores: a perfect 5-album match is worth about 2
    evenly matched head-to-heads to each album."""
    golden = {2: 1.0, 3: 1.5, 4: 1.8056, 5: 2.0139}
    for n, value in golden.items():
        groups = group_by_size([list(range(n))])
        r = robustness(SYM_PL, groups, np.zeros(n), ALBUMS)
        assert r == pytest.approx(np.full(n, value), abs=1e-4)


def test_sym_pl_contribution_peaks_at_the_perfect_match():
    """As for a Bradley-Terry pair, sym-pl's per-match robustness is largest
    when the scores are equal."""
    rng = np.random.default_rng(0)
    for n in (3, 4, 5):
        groups = group_by_size([list(range(n))])
        peak = robustness(SYM_PL, groups, np.zeros(n), ALBUMS)[0]
        for _ in range(200):
            s = rng.normal(0, 1, n)
            assert robustness(SYM_PL, groups, s, ALBUMS)[0] <= peak + 1e-12


@pytest.mark.parametrize("model", DISTRIBUTIONS, ids=str)
def test_is_never_negative(model):
    for seed in range(20):
        groups = group_by_size(random_matches(seed, [5, 5, 4, 3]))
        s = np.random.default_rng(seed).normal(0, 3, 12)
        assert (robustness(model, groups, s, ALBUMS) >= 0).all()


@pytest.mark.parametrize("model", DISTRIBUTIONS, ids=str)
def test_is_the_probability_weighted_observed_curvature(model):
    """The definition, checked by brute force for one 4-album match."""
    s = np.array([0.7, -0.4, 1.3, 0.1])
    total = np.zeros(4)
    for perm in itertools.permutations(range(4)):
        order = [list(perm)]
        p = np.exp(model.log_prob(s[order]))[0]
        total += p * robustness_module._observed(model, group_by_size(order), s)
    actual = robustness(model, group_by_size([[0, 1, 2, 3]]), s, ALBUMS)
    assert actual == pytest.approx(total, rel=1e-12)


def test_does_not_depend_on_the_actual_order():
    s = np.array([0.7, -0.4, 1.3, 0.1])
    first = robustness(SYM_PL, group_by_size([[0, 1, 2, 3]]), s, ALBUMS)
    second = robustness(SYM_PL, group_by_size([[3, 1, 0, 2]]), s, ALBUMS)
    assert first == pytest.approx(second, rel=1e-12)


def test_observed_sym_pl_goes_negative_after_an_upset():
    """Why the observed curvature isn't used: the order runs against the
    scores, so the mixture's two halves disagree."""
    s = np.array([-3.9, -1.11, 1.7]) * np.log(9)
    groups = group_by_size([[0, 1, 2]])
    assert robustness_module._observed(SYM_PL, groups, s).min() < 0


def test_albums_in_no_match_get_zero():
    r = robustness(SYM_PL, group_by_size([[0, 1]]), np.zeros(4), ALBUMS)
    assert r[2:] == pytest.approx([0.0, 0.0])


@pytest.mark.parametrize("model", DISTRIBUTIONS, ids=str)
def test_sampled_is_close_to_exact_for_large_match(model):
    """An 8-album match is above the exact cutoff, so it is sampled. Raising the
    cutoff gives the exact value (8! = 40,320 orders) to compare against."""
    groups = group_by_size([list(range(8))])
    s = np.random.default_rng(3).normal(0, 1.5, 12)
    sampled = robustness(model, groups, s, ALBUMS)
    exact = robustness(model, groups, s, ALBUMS, exact_max_size=8)
    assert sampled[:8] == pytest.approx(exact[:8], rel=0.03)


def test_sampled_repeats_exactly():
    groups = group_by_size([list(range(9))])
    s = np.random.default_rng(4).normal(0, 1.5, 12)
    first = robustness(SYM_PL, groups, s, ALBUMS)
    second = robustness(SYM_PL, groups, s, ALBUMS)
    assert (first == second).all()


def test_sampled_does_not_depend_on_match_order():
    orders = [list(range(9)), [9, 10, 0, 1, 2, 3, 4, 5, 6]]
    s = np.random.default_rng(5).normal(0, 1.5, 12)
    forward = robustness(SYM_PL, group_by_size(orders), s, ALBUMS)
    backward = robustness(SYM_PL, group_by_size(orders[::-1]), s, ALBUMS)
    assert forward == pytest.approx(backward, rel=1e-12)
