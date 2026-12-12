"""The objective function and its maximization.

The optimization variable is the vector of scores, one per album. With
s = lambda * score the scaled scores, the objective is

    of(score) = - sum score^2 / (2 sd^2) + sum over matches of l_m(s)

where l_m is the match's log-probability under the chosen model (see
`models.py`). Its gradient is

    d of / d score_i = - score_i / sd^2 + lambda * sum_m dl_m/ds_i
"""

from collections.abc import Callable

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from .models import Model


class FitFailed(RuntimeError):
    """The optimizer stopped without converging."""


def group_by_size(orders: list[list[int]]) -> dict[int, np.ndarray]:
    """Group matches by size: n -> array of album indices, shape (matches, n).

    Each row is one match's order, best first. Grouping lets each model work on
    one rectangular array per match size.
    """
    groups: dict[int, list[list[int]]] = {}
    for order in orders:
        groups.setdefault(len(order), []).append(order)
    return {n: np.array(rows, dtype=np.intp) for n, rows in sorted(groups.items())}


def make_objective(
    model: Model,
    groups: dict[int, np.ndarray],
    album_count: int,
    sd: float,
    scale: float,
) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    """Return of(score) -> (value, gradient). `scale` is lambda."""
    variance = sd**2

    def objective(score):
        score = np.asarray(score, dtype=float)
        s = scale * score
        value = -np.dot(score, score) / (2.0 * variance)
        grad_s = np.zeros(album_count)
        for idx in groups.values():
            ll, grad, _ = model.evaluate(s[idx])
            value += ll.sum()
            grad_s += np.bincount(idx.ravel(), grad.ravel(), minlength=album_count)
        return value, -score / variance + scale * grad_s

    return objective


# A fit counts as converged when no score's gradient exceeds this. Scores are
# reported to 3 decimals. Near a maximum, the gradient is about the curvature
# times the distance from it, so a gradient this small leaves every score within
# 0.001 unless the curvature there is below 10^-3. For pl and adjacent-bt, which
# are log-concave, the curvature in each score is at least the prior's 1/sd^2.
# sym-pl has no such floor: after an upset a match can curve the wrong way, so
# only the matches' total, with the prior's, keeps the curvature positive at a
# maximum. On the real data it is nowhere near 10^-3.
#
# The test is on the gradient alone, so it would also pass at a saddle point,
# which sym-pl's objective can have. score_fn's start offsets keep a fit off
# the saddles that symmetric data create.
GRADIENT_TOLERANCE = 1e-6

# Extra L-BFGS-B runs from the last result if the gradient test fails. A fresh
# run discards the curvature history the previous one built up.
RESTARTS = 2


def fit(
    objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
    x0: np.ndarray,
    maxiter: int = 10_000,
) -> OptimizeResult:
    """Maximize the objective with L-BFGS-B, without constraints.

    Every model is unchanged by adding the same constant to all scores, and the
    prior's gradient sums to -sum(score)/sd^2, so the maximum is the one point
    where the scores sum to 0. No constraint is needed to get there. The result
    is recentered anyway, which only removes round-off.

    L-BFGS-B's cost per iteration grows linearly with the number of albums.
    SLSQP, used before, solves a dense subproblem in every iteration, and its
    cost grows roughly with the cube of the number of albums.

    Convergence is judged by the gradient alone: the largest gradient component
    at the result must be below GRADIENT_TOLERANCE. L-BFGS-B's test on the
    objective's relative improvement is switched off (ftol = 0), because it can
    stop a warm-started fit just short of that. The optimizer's own success flag
    isn't used either, since it can report a line-search failure at a point that
    has already converged. If the test fails, the fit is restarted from its
    result, up to RESTARTS times, and FitFailed is raised if it still fails.
    """

    def negated(x):
        value, grad = objective(x)
        return -value, -grad

    x = np.asarray(x0, dtype=float)
    for _ in range(1 + RESTARTS):
        res = minimize(
            negated,
            x0=x,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxiter, "ftol": 0.0, "gtol": 1e-9},
        )
        x = res.x - res.x.mean()
        largest = np.abs(objective(x)[1]).max()
        if largest < GRADIENT_TOLERANCE:
            break
    res.x = x
    if not largest < GRADIENT_TOLERANCE:
        raise FitFailed(
            f"fit did not converge: {res.message} "
            f"(largest gradient {largest:.2e} after {res.nit} iterations)"
        )
    return res
