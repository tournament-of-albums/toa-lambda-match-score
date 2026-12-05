"""Robustness: how much the data pins down each album's score.

An album's robustness is the expected curvature of the log-likelihood in its
scaled score s = lambda * score, summed over its matches and multiplied by 4:

    r_i = sum over matches of 4 * E[-d2l/ds_i2]

The expectation is over every finishing order of the match, weighted by the
model's probability of that order (the Fisher information), so it depends only
on the scores and on who played, and it is never negative.

The factor 4 is the same for every model and match size. It makes the unit "one
evenly matched head-to-head": a Bradley-Terry match between two albums with
equal scores contributes 1 to each, exactly as in toa-lambda-score. A single
constant keeps robustness proportional to the curvature, so
1 / sqrt(1/sd^2 + lambda^2 * r_i / 4) approximates the score's standard error
whatever mix of match sizes the album played. A perfect 5-album match (all
scores equal) contributes about 2.0 per album under sym-pl.

The observed curvature, at the actual orders only, was considered and not used:
for sym-pl it can be negative after an upset.

A model that is not a distribution over orders (`is_distribution` false, as for
`adjacent-bt`) has nothing to average over, so the curvature at the actual
orders is used. For `adjacent-bt` that is also the exact answer: with the
pairings held fixed and only each pair's winner varying, Bradley-Terry's
curvature does not depend on who won. It reproduces toa-lambda-score's
robustness, 4 p (1 - p) over adjacent pairs.

For matches above EXACT_MAX_SIZE albums, the expectation is estimated from
SAMPLE_DRAWS sampled orders (see each model's `sample_orders`) instead of summing over
all n! orders. The generator is seeded from SAMPLE_SEED and the match's album
ids, so the estimate is the same on every run and in any match order.
"""

import itertools
import zlib

import numpy as np

from .models import Model

EXACT_MAX_SIZE = 7
SAMPLE_DRAWS = 10_000
SAMPLE_SEED = 20261205


def _scatter(idx: np.ndarray, values: np.ndarray, album_count: int) -> np.ndarray:
    return np.bincount(idx.ravel(), values.ravel(), minlength=album_count)


def _observed(model: Model, groups: dict[int, np.ndarray], s: np.ndarray) -> np.ndarray:
    """4 * (-d2l/ds_i2) at the actual orders, summed per album."""
    total = np.zeros(s.size)
    for idx in groups.values():
        _, _, d2 = model.evaluate(s[idx])
        total += _scatter(idx, -4.0 * d2, s.size)
    return total


def robustness(
    model: Model,
    groups: dict[int, np.ndarray],
    s: np.ndarray,
    album_ids: list[str],
    exact_max_size: int = EXACT_MAX_SIZE,
) -> np.ndarray:
    """Robustness per album: 4 * E[-d2l/ds_i2], summed over its matches."""
    if not model.is_distribution:
        # No distribution to average over: hold the pairings fixed, as for
        # adjacent-bt, whose curvature doesn't depend on who won each pair.
        return _observed(model, groups, s)
    total = np.zeros(s.size)
    for n, idx in groups.items():
        if n <= exact_max_size:
            contribution = _expected_exact(model, s[idx])
        else:
            contribution = np.stack(
                [_expected_sampled(model, s[row], _seed(album_ids, row)) for row in idx]
            )
        total += _scatter(idx, contribution, s.size)
    return total


def _expected_exact(model: Model, S: np.ndarray) -> np.ndarray:
    """Sum over all n! orders of P(order) * 4 * (-d2l/ds_j2), per position.

    S has shape (m, n); the result has the same shape, indexed by each album's
    position in the match as given.
    """
    m, n = S.shape
    perms = np.array(list(itertools.permutations(range(n))), dtype=np.intp)
    # permuted[r, p, k] is the score of the album in place k of order p.
    permuted = S[:, perms]
    ll, _, d2 = model.evaluate(permuted.reshape(-1, n))
    prob = np.exp(ll).reshape(m, len(perms))
    d2 = d2.reshape(m, len(perms), n)
    # Put each order's curvatures back in the match's own album positions.
    inverse = np.argsort(perms, axis=1)
    d2_by_album = np.take_along_axis(d2, inverse[None, :, :], axis=2)
    return np.einsum("rp,rpj->rj", prob, -4.0 * d2_by_album)


def _expected_sampled(model: Model, s: np.ndarray, seed: int) -> np.ndarray:
    """Monte Carlo estimate of _expected_exact for one match, shape (n,)."""
    rng = np.random.default_rng([SAMPLE_SEED, seed])
    orders = model.sample_orders(s, SAMPLE_DRAWS, rng)
    _, _, d2 = model.evaluate(s[orders])
    # d2[:, k] belongs to album orders[:, k]; average per album.
    total = np.zeros(s.size)
    np.add.at(total, orders.ravel(), (-4.0 * d2).ravel())
    return total / SAMPLE_DRAWS


def _seed(album_ids: list[str], row: np.ndarray) -> int:
    """A stable seed for one match, from its albums' ids."""
    return zlib.crc32("|".join(album_ids[i] for i in row).encode())
