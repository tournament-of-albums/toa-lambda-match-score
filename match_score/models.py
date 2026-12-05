"""Match models: the log-probability of a finishing order, with its derivatives.

A model is a subclass of `Model`, registered by name in `MODELS`. Its `evaluate`
works on a batch of matches of one size n, given as `S`, an array of shape
(m, n). Row r holds the scaled scores s = lambda * score of match r's albums, in
finishing order, best first. The strength of an album is x = exp(s).

`evaluate(S)` returns three arrays:

- `ll`, shape (m,): the log-probability l of each match's order.
- `grad`, shape (m, n): dl/ds_j for the album in position j.
- `d2`, shape (m, n): d2l/ds_j2, the second derivative in s_j alone. Only the
  diagonal of the Hessian is needed, for robustness.

The models:

- `adjacent-bt`: sum over adjacent pairs of log expit(s_k - s_{k+1}). This is
  the model toa-lambda-score fits, after the pipeline splits a match into its
  adjacent pairs.
- `pl`: Plackett-Luce. P_PL = prod_k x_k / (x_k + ... + x_n).
- `sym-pl`: symmetrized Plackett-Luce,
  P_SymPL = (P_PL(order; x) + P_PL(reversed order; 1/x)) / 2.

To add a model, subclass `Model` and add an instance to `MODELS`. The tests run
the shared checks (gradient, second derivative, batching, Bradley-Terry at
n = 2) on every registered model, and the distribution checks on every model
whose `is_distribution` is true.
"""

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from scipy.special import expit

LOG_2 = np.log(2.0)

Evaluation = tuple[np.ndarray, np.ndarray, np.ndarray]


class Model(ABC):
    """A probability model for the finishing order of a match."""

    #: The name used in the payload's `model` field.
    name: ClassVar[str]

    #: True if the probabilities over all n! orders of a match sum to 1. Only
    #: such a model can be sampled, or averaged over orders for robustness.
    is_distribution: ClassVar[bool]

    def evaluate(self, S) -> Evaluation:
        """Return (ll, grad, d2) for a batch of matches of one size."""
        S = np.asarray(S, dtype=float)
        if S.ndim != 2 or S.shape[1] < 2:
            raise ValueError("S must have shape (matches, n) with n >= 2")
        return self._evaluate(S)

    def log_prob(self, S) -> np.ndarray:
        """Log-probability of each row's order, shape (m,)."""
        return self.evaluate(S)[0]

    def sample_orders(self, s, draws: int, rng) -> np.ndarray:
        """Draw finishing orders for one match.

        `s` holds the scaled scores of the match's albums, shape (n,). Returns an
        integer array of shape (draws, n): each row lists positions into `s`,
        best first. Only models with `is_distribution` can be sampled.
        """
        raise NotImplementedError(f"cannot sample orders from model {self.name!r}")

    @abstractmethod
    def _evaluate(self, S: np.ndarray) -> Evaluation:
        """evaluate() after its input checks: S is a float array (m, n), n >= 2."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class AdjacentBT(Model):
    """Sum of log expit(s_k - s_{k+1}) over adjacent pairs.

    Not a distribution over orders: the product of adjacent pair probabilities
    does not sum to 1 over all n! orders once n > 2.
    """

    name = "adjacent-bt"
    is_distribution = False

    def _evaluate(self, S):
        diff = S[:, :-1] - S[:, 1:]
        ll = -np.logaddexp(0.0, -diff).sum(axis=1)
        lose = expit(-diff)  # 1 - p for each pair, where p is the winner's chance
        grad = np.zeros_like(S)
        grad[:, :-1] += lose
        grad[:, 1:] -= lose
        curvature = lose * (1.0 - lose)  # p (1 - p)
        d2 = np.zeros_like(S)
        d2[:, :-1] -= curvature
        d2[:, 1:] -= curvature
        return ll, grad, d2


class PlackettLuce(Model):
    """Plackett-Luce.

    With L_k the log-sum-exp of s over positions k..n-1, and
    pi_k(j) = exp(s_j - L_k) the chance that the album in position j is picked
    from positions k..n-1:

        l        = sum_k (s_k - L_k)
        dl/ds_j  = 1 - sum_{k <= j} pi_k(j)
        d2l/ds_j2 = - sum_{k <= j} pi_k(j) (1 - pi_k(j))
    """

    name = "pl"
    is_distribution = True

    def _evaluate(self, S):
        n = S.shape[1]
        L = np.logaddexp.accumulate(S[:, ::-1], axis=1)[:, ::-1]
        ll = (S - L).sum(axis=1)
        # pi[:, k, j] = exp(s_j - L_k) where k <= j, else 0. Masking the exponent
        # (not the result) keeps exp() from overflowing on the unused entries,
        # where s_j - L_k can be large and positive.
        stage_le_position = np.triu(np.ones((n, n), dtype=bool))
        pi = np.exp(np.where(stage_le_position, S[:, None, :] - L[:, :, None], -np.inf))
        grad = 1.0 - pi.sum(axis=1)
        d2 = -(pi * (1.0 - pi)).sum(axis=1)
        return ll, grad, d2

    def sample_orders(self, s, draws, rng):
        """Pick the first album with probability x_i / sum(x) over the albums
        not yet placed, remove it, and repeat."""
        s = np.asarray(s, dtype=float)
        return self.sample_rows(np.broadcast_to(s, (draws, s.size)), rng)

    @staticmethod
    def sample_rows(S: np.ndarray, rng) -> np.ndarray:
        """One sequential draw per row of scaled scores, shape (draws, n)."""
        draws, n = S.shape
        # Subtract each row's max before exponentiating, to keep exp() finite.
        weights = np.exp(S - S.max(axis=1, keepdims=True))
        orders = np.empty((draws, n), dtype=np.intp)
        rows = np.arange(draws)
        for position in range(n):
            cumulative = np.cumsum(weights, axis=1)
            # A target in (0, total] picks the first album whose cumulative
            # weight reaches it. An album already placed has weight 0, so its
            # cumulative equals its predecessor's and it can never be the first
            # to reach a target above 0. The last entry covers the top.
            target = (1.0 - rng.random(draws)) * cumulative[:, -1]
            picked = (cumulative < target[:, None]).sum(axis=1)
            orders[:, position] = picked
            weights[rows, picked] = 0.0
        return orders


class SymmetrizedPL(Model):
    """Symmetrized Plackett-Luce: the average of Plackett-Luce on the order, and
    Plackett-Luce on the reversed order with inverted strengths.

    u = log P_PL(order; x) and v = log P_PL(reversed order; 1/x). The reflected
    term is Plackett-Luce evaluated at R = -S reversed, so its derivatives with
    respect to s_j are the ones at position n-1-j of R, with the sign flipped for
    the gradient and unchanged for the second derivative.

    With w = P_PL / (P_PL + P_PL') = expit(u - v), the forward share:

        l        = logaddexp(u, v) - log 2
        dl/ds_j  = w u_j + (1 - w) v_j
        d2l/ds_j2 = w u_jj + (1 - w) v_jj + w (1 - w) (u_j - v_j)^2

    The last term is never negative, so l is not concave in general: see the
    README's note on robustness.
    """

    name = "sym-pl"
    is_distribution = True

    def __init__(self):
        self._pl = PlackettLuce()

    def _evaluate(self, S):
        u, u_grad, u_d2 = self._pl.evaluate(S)
        v, r_grad, r_d2 = self._pl.evaluate(-S[:, ::-1])
        v_grad = -r_grad[:, ::-1]
        v_d2 = r_d2[:, ::-1]
        ll = np.logaddexp(u, v) - LOG_2
        w = expit(u - v)[:, None]
        grad = w * u_grad + (1.0 - w) * v_grad
        d2 = w * u_d2 + (1.0 - w) * v_d2 + w * (1.0 - w) * (u_grad - v_grad) ** 2
        return ll, grad, d2

    def sample_orders(self, s, draws, rng):
        """Flip a fair coin per draw. Heads, sample Plackett-Luce with strengths
        x. Tails, sample it with strengths 1/x and reverse the order; that
        samples the reflected half, P_PL(reversed order; 1/x)."""
        s = np.asarray(s, dtype=float)
        tails = rng.random(draws) < 0.5
        orders = self._pl.sample_rows(np.where(tails[:, None], -s, s), rng)
        orders[tails] = orders[tails, ::-1]
        return orders


MODELS: dict[str, Model] = {
    model.name: model for model in (AdjacentBT(), PlackettLuce(), SymmetrizedPL())
}
