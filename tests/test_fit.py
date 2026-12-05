import numpy as np
import pytest
from scipy.optimize import check_grad

from match_score.fit import FitFailed, fit, group_by_size, make_objective
from match_score.models import MODELS


def test_group_by_size():
    groups = group_by_size([[0, 1, 2], [3, 4], [2, 0, 4], [1, 3]])
    assert sorted(groups) == [2, 3]
    assert groups[2].tolist() == [[3, 4], [1, 3]]
    assert groups[3].tolist() == [[0, 1, 2], [2, 0, 4]]


ORDERS = [[0, 1, 2, 3, 4], [2, 5, 0, 6], [6, 1, 3], [4, 5], [7, 0, 5, 2, 1]]


@pytest.mark.parametrize("model", MODELS.values(), ids=str)
@pytest.mark.parametrize("sd, scale", [(0.6, 1.0), (1.5, 2.2)])
def test_objective_gradient(model, sd, scale):
    objective = make_objective(model, group_by_size(ORDERS), 8, sd, scale)
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = rng.normal(0, 1, 8)
        err = check_grad(lambda v: objective(v)[0], lambda v: objective(v)[1], x)
        assert err < 1e-5


@pytest.mark.parametrize("model", MODELS.values(), ids=str)
def test_fit_sums_to_zero_and_is_stationary(model):
    objective = make_objective(model, group_by_size(ORDERS), 8, 1.5, 2.2)
    res = fit(objective, np.zeros(8))
    assert res.x.sum() == pytest.approx(0.0, abs=1e-8)
    assert objective(res.x)[1] == pytest.approx(np.zeros(8), abs=1e-4)


def test_failure_to_converge_raises():
    objective = make_objective(MODELS["sym-pl"], group_by_size(ORDERS), 8, 1.5, 2.2)
    with pytest.raises(FitFailed):
        fit(objective, np.zeros(8), maxiter=1)


@pytest.mark.parametrize("model", MODELS.values(), ids=str)
def test_warm_start_just_off_the_optimum_converges(model):
    """The case that exposed L-BFGS-B's relative-improvement stop: a warm start
    so close to the answer that the objective barely improves."""
    objective = make_objective(model, group_by_size(ORDERS), 8, 1.5, 2.2)
    best = fit(objective, np.zeros(8)).x
    rng = np.random.default_rng(0)
    for scale in (1e-3, 1e-5, 1e-7):
        res = fit(objective, best + rng.normal(0, scale, 8))
        assert res.x == pytest.approx(best, abs=1e-6)


def test_restarts_rescue_a_fit_that_stops_early(monkeypatch):
    """With one iteration per run, the first run can't converge, so the fit
    needs its restarts."""
    import match_score.fit as fit_module

    objective = make_objective(MODELS["pl"], group_by_size([[0, 1]]), 2, 1.5, 2.2)
    monkeypatch.setattr(fit_module, "RESTARTS", 50)
    res = fit(objective, np.zeros(2), maxiter=1)
    assert np.abs(objective(res.x)[1]).max() < fit_module.GRADIENT_TOLERANCE


def test_large_fit():
    """2,000 albums in 2,000 random 5-album matches: SLSQP's dense subproblem
    made this take seconds; L-BFGS-B should not notice."""
    rng = np.random.default_rng(0)
    orders = [list(rng.choice(2000, size=5, replace=False)) for _ in range(2000)]
    objective = make_objective(MODELS["sym-pl"], group_by_size(orders), 2000, 1.5, 2.2)
    res = fit(objective, np.zeros(2000))
    assert res.x.sum() == pytest.approx(0.0, abs=1e-8)
