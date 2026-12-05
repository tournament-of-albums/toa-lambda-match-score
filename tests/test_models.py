import itertools

import numpy as np
import pytest
from scipy.optimize import check_grad
from scipy.special import expit
from scipy.stats import chisquare

from match_score.models import MODELS, AdjacentBT, Model, PlackettLuce, SymmetrizedPL

# Shared checks run on every registered model; distribution checks on every
# model whose probabilities over all orders sum to 1. A new model in MODELS
# picks these up without changes here.
ALL_MODELS = list(MODELS.values())
DISTRIBUTIONS = [m for m in ALL_MODELS if m.is_distribution]

ADJACENT_BT = MODELS["adjacent-bt"]
PL = MODELS["pl"]
SYM_PL = MODELS["sym-pl"]

# Strengths x for albums 1..5, and exact probabilities from the sympy reference
# shuffle-model/run_mixture.py (plackett_luce and mixture), evaluated at these
# rational points and rounded to 17 significant digits.
X = {1: 2.0, 2: 1 / 3, 3: 5.0, 4: 0.75, 5: 1.0}
GOLDEN = [
    # order, sym-pl, pl
    ((1, 2), 0.85714285714285714, 0.85714285714285714),  # 6/7, 6/7
    ((3, 1, 2), 0.58178308178308178, 0.58441558441558442),  # 3315/5698, 45/77
    ((1, 2, 3, 4), 0.012031219724452972, 0.011789049692072478),
    ((3, 1, 4, 5, 2), 0.074787484734752651, 0.072795356674780004),
    ((2, 4, 5, 1, 3), 0.00013813149335187234, 0.00011233851338700618),
]


def scores_of(order, x=X):
    return np.log([[x[i] for i in order]])


def prob(model, S):
    return np.exp(model.log_prob(np.atleast_2d(S)))


# The registry


def test_registry_is_keyed_by_name():
    assert list(MODELS) == ["adjacent-bt", "pl", "sym-pl"]
    for name, model in MODELS.items():
        assert isinstance(model, Model)
        assert model.name == name


def test_registered_classes():
    assert isinstance(ADJACENT_BT, AdjacentBT) and not ADJACENT_BT.is_distribution
    assert isinstance(PL, PlackettLuce) and PL.is_distribution
    assert isinstance(SYM_PL, SymmetrizedPL) and SYM_PL.is_distribution


def test_model_is_abstract():
    with pytest.raises(TypeError):
        Model()


@pytest.mark.parametrize("model", ALL_MODELS, ids=str)
def test_evaluate_rejects_bad_shapes(model):
    for S in (np.zeros(3), np.zeros((2, 1)), np.zeros((1, 2, 3))):
        with pytest.raises(ValueError):
            model.evaluate(S)


# Exact values and shared properties


@pytest.mark.parametrize("order, sym, pl", GOLDEN)
def test_matches_sympy_reference(order, sym, pl):
    S = scores_of(order)
    assert prob(SYM_PL, S)[0] == pytest.approx(sym, rel=1e-12)
    assert prob(PL, S)[0] == pytest.approx(pl, rel=1e-12)


@pytest.mark.parametrize("model", ALL_MODELS, ids=str)
def test_every_model_is_bradley_terry_at_n_2(model):
    rng = np.random.default_rng(0)
    S = rng.normal(0, 2, (50, 2))
    assert prob(model, S) == pytest.approx(expit(S[:, 0] - S[:, 1]), rel=1e-12)


@pytest.mark.parametrize("model", DISTRIBUTIONS, ids=str)
@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_probabilities_sum_to_one(model, n):
    s = np.random.default_rng(n).normal(0, 2, n)
    perms = list(itertools.permutations(range(n)))
    assert prob(model, s[perms]).sum() == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_adjacent_bt_probabilities_do_not_sum_to_one(n):
    """At equal scores every order has probability (1/2)^(n-1), so the total is
    n! / 2^(n-1): 1.5 at n = 3. (Random scores can land close to 1 by chance.)"""
    perms = list(itertools.permutations(range(n)))
    total = prob(ADJACENT_BT, np.zeros(n)[perms]).sum()
    assert total == pytest.approx(len(perms) / 2 ** (n - 1), rel=1e-12)


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_sym_pl_is_symmetric(n):
    """P_SymPL(order; s) = P_SymPL(reversed order; -s): reverse the order, and
    invert the strengths."""
    S = np.random.default_rng(n).normal(0, 2, (20, n))
    assert prob(SYM_PL, S) == pytest.approx(prob(SYM_PL, -S[:, ::-1]), rel=1e-12)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_pl_is_not_symmetric(n):
    S = np.random.default_rng(n).normal(0, 2, (20, n))
    assert not np.allclose(prob(PL, S), prob(PL, -S[:, ::-1]))


# Shuffle independence


def riffles(block_a, block_b):
    """Every interleaving that keeps each block's internal order."""
    n = len(block_a) + len(block_b)
    for spots in itertools.combinations(range(n), len(block_a)):
        a, b = iter(block_a), iter(block_b)
        yield [next(a) if k in spots else next(b) for k in range(n)]


def block_prob(model, s):
    """Probability of a block's own order; a single album has probability 1."""
    return 1.0 if len(s) == 1 else prob(model, s)[0]


def shuffle_defect(model, s, j, k):
    """sum over riffles of P(riffle) - P(block 1) * P(block 2)."""
    block_1, block_2 = list(range(j)), list(range(j, j + k))
    lhs = sum(prob(model, s[r])[0] for r in riffles(block_1, block_2))
    return lhs - block_prob(model, s[block_1]) * block_prob(model, s[block_2])


SPLITS_UP_TO_5 = [(j, k) for j in range(1, 5) for k in range(1, 5) if j + k <= 5]


@pytest.mark.parametrize("j, k", SPLITS_UP_TO_5)
def test_sym_pl_is_shuffle_independent_up_to_5(j, k):
    for seed in range(5):
        s = np.random.default_rng(seed).normal(0, 2, j + k)
        assert shuffle_defect(SYM_PL, s, j, k) == pytest.approx(0.0, abs=1e-12)


def sym_defect(s):
    """P_PL(order; x) - P_PL(reversed order; 1/x), for one block."""
    return prob(PL, s)[0] - prob(PL, -s[::-1])[0]


def test_sym_pl_shuffle_defect_at_3_3_is_product_of_sym_defects():
    """The boundary recorded in shuffle-model/run_mixture.py: at the (3,3)
    split, the shuffle defect is a quarter of the product of the two blocks'
    symmetry defects, so independence first fails at n = 6."""
    for seed in range(5):
        s = np.random.default_rng(seed).normal(0, 2, 6)
        expected = sym_defect(s[:3]) * sym_defect(s[3:]) / 4
        assert abs(expected) > 1e-9
        assert shuffle_defect(SYM_PL, s, 3, 3) == pytest.approx(expected, rel=1e-9)


def test_adjacent_bt_is_not_shuffle_independent_at_n_3():
    s = np.random.default_rng(0).normal(0, 2, 3)
    assert shuffle_defect(ADJACENT_BT, s, 2, 1) != pytest.approx(0.0, abs=1e-6)


# Derivatives and numerics


@pytest.mark.parametrize("model", ALL_MODELS, ids=str)
@pytest.mark.parametrize("n", [2, 3, 4, 5, 8])
def test_gradient(model, n):
    rng = np.random.default_rng(n)
    for _ in range(5):
        s = rng.normal(0, 2, n)
        err = check_grad(
            lambda v: model.evaluate(v[None, :])[0][0],
            lambda v: model.evaluate(v[None, :])[1][0],
            s,
        )
        assert err < 1e-5


@pytest.mark.parametrize("model", ALL_MODELS, ids=str)
@pytest.mark.parametrize("n", [2, 3, 4, 5, 8])
def test_second_derivative(model, n):
    """d2 against a central difference of the analytic gradient."""
    rng = np.random.default_rng(n)
    h = 1e-6
    for _ in range(5):
        s = rng.normal(0, 2, n)
        _, _, d2 = model.evaluate(s[None, :])
        for j in range(n):
            step = np.zeros(n)
            step[j] = h
            up = model.evaluate((s + step)[None, :])[1][0, j]
            down = model.evaluate((s - step)[None, :])[1][0, j]
            assert d2[0, j] == pytest.approx((up - down) / (2 * h), abs=1e-6)


@pytest.mark.parametrize("model", ALL_MODELS, ids=str)
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_extreme_scores_stay_finite_without_warnings(model):
    S = np.array([[-800.0, 800.0, 0.0, 30.0, -30.0], [60.0, -60.0, 0.0, 30.0, -30.0]])
    for value in model.evaluate(S):
        assert np.all(np.isfinite(value))


@pytest.mark.parametrize("model", ALL_MODELS, ids=str)
def test_batch_matches_rows_one_at_a_time(model):
    S = np.random.default_rng(0).normal(0, 2, (10, 4))
    batch = model.evaluate(S)
    for r in range(10):
        single = model.evaluate(S[r : r + 1])
        for b, s1 in zip(batch, single):
            assert b[r] == pytest.approx(s1[0], rel=1e-12)


# Sampling


@pytest.mark.parametrize("model", DISTRIBUTIONS, ids=str)
@pytest.mark.parametrize("n", [3, 4])
def test_sampler_matches_exact_probabilities(model, n):
    s = np.random.default_rng(10 + n).normal(0, 1, n)
    draws = 40_000
    orders = model.sample_orders(s, draws, np.random.default_rng(1))
    perms = list(itertools.permutations(range(n)))
    lookup = {p: i for i, p in enumerate(perms)}
    counts = np.bincount(
        [lookup[tuple(o)] for o in orders.tolist()], minlength=len(perms)
    )
    expected = prob(model, s[perms]) * draws
    assert chisquare(counts, expected).pvalue > 1e-3


@pytest.mark.parametrize("model", DISTRIBUTIONS, ids=str)
def test_sampler_returns_permutations(model):
    s = np.random.default_rng(0).normal(0, 3, 9)
    orders = model.sample_orders(s, 500, np.random.default_rng(0))
    assert (np.sort(orders, axis=1) == np.arange(9)).all()


def test_adjacent_bt_cannot_be_sampled():
    with pytest.raises(NotImplementedError):
        ADJACENT_BT.sample_orders(np.zeros(3), 10, np.random.default_rng(0))
