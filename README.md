# toa-lambda-match-score

This function scores albums from whole match results for the Tournament of Albums. Each
match is one finishing order of several albums, best first. The probability model is
chosen per request, so models can be compared side by side and swapped later.

It is the successor to [toa-lambda-score](https://github.com/tournament-of-albums/toa-lambda-score),
which takes only pairwise results. With `"model": "adjacent-bt"` this function reproduces
that Lambda's output exactly.

## Payload

```json
{
  "model": "sym-pl",
  "sd": 1.5,
  "unit_win_prob": 0.9,
  "matches": [
    {"match_id": "006d9ae5", "order": ["9a0dc2ad4e6bba61", "fca460fe7220b0ff", "f0da..."]},
    // ... more matches
  ],
  "initial_scores": [
    {"id": "9a0dc2ad4e6bba61", "score": 0.478},
    // ... more scores
  ]
}
```

| Field | Notes |
|---|---|
| `matches` | Required, non-empty. Each has a unique `match_id` and an `order` of at least 2 distinct album ids, best first. Any size is accepted. |
| `model` | `adjacent-bt`, `pl` or `sym-pl` (see [Models](#models)). Falls back to the `MODEL` env var. |
| `sd` | A number > 0. Falls back to the `SD` env var. |
| `unit_win_prob` | A number strictly between 0.5 and 1. Falls back to the `UNIT_WIN_PROB` env var. |
| `initial_scores` | Optional starting values, in the same shape the response returns. Ids that play in no match are ignored, albums without one start within 0.01 of 0 (an offset fixed by the album id; see [Fitting](#fitting)), and the values are recentered to sum to 0. A repeated id is an error. |

## Response

`{"statusCode": ..., "body": ...}`, where `body` is a JSON string:

```json
{
  "model": "sym-pl",
  "scores": [
    {"id": "a", "score": 0.576, "robustness": 3.197},
    // ... one record per album, sorted by id
  ]
}
```

This is the same shape toa-lambda-score returns. `robustness` is described under
[Robustness](#robustness). All values are rounded to 3 decimals. On invalid input the status is 400 and the body is
`{"error": "..."}`. Anything else, including an optimizer that fails to converge, surfaces
as a Lambda `FunctionError`.

## Notation

- **score**: the value the API shows. The prior is score ~ N(0, sd²): normal, mean 0,
  standard deviation sd.
- **λ** = logit(unit_win_prob) = log(unit_win_prob / (1 − unit_win_prob)).
- **s** = λ · score, the *scaled score*. An album's **strength** is x = exp(s).
  Two albums whose scores differ by 1 then have a unit_win_prob chance of the higher one
  winning a head-to-head match.
- A match lists albums 1, …, n in finishing order, best first. s_k and x_k belong to the
  album in place k.
- **ℓ** is the log-probability of a match's order under the chosen model.

## Models

**Plackett-Luce** picks the winner with probability proportional to strength, removes
it, and repeats:

$$P_{PL}(1 \succ 2 \succ \cdots \succ n;\ x) = \prod_{k=1}^{n} \frac{x_k}{x_k + x_{k+1} + \cdots + x_n}$$

**Symmetrized Plackett-Luce** averages that with the reversed order under inverted
strengths 1/x:

$$P_{SymPL}(1 \succ \cdots \succ n;\ x) = \tfrac{1}{2}\left[P_{PL}(1 \succ \cdots \succ n;\ x) + P_{PL}(n \succ \cdots \succ 1;\ 1/x)\right]$$

| `model` | ℓ |
|---|---|
| `adjacent-bt` | Σ over adjacent places k of log expit(s_k − s_{k+1}). This is toa-lambda-score's model, after a match is split into its adjacent pairs. |
| `pl` | log P_PL |
| `sym-pl` | log P_SymPL |

At n = 2 all three are the same Bradley-Terry model: P(1 ≻ 2) = x_1 / (x_1 + x_2). The
properties each one keeps:

| Property | `adjacent-bt` | `pl` | `sym-pl` |
|---|---|---|---|
| Probabilities over all n! orders sum to 1 | only n = 2 | yes | yes |
| Symmetric: P(order; x) = P(reversed order; 1/x) | yes | only n = 2 | yes |
| Shuffle independence (below) | only n = 2 | yes | only n ≤ 5 |

*Shuffle independence*: take two disjoint blocks of albums, X₁, …, X_j and Y₁, …, Y_m, each
in its own order. Then

$$P\big((X_1 \succ \cdots \succ X_j) ⧢ (Y_1 \succ \cdots \succ Y_m)\big) = P(X_1 \succ \cdots \succ X_j) \cdot P(Y_1 \succ \cdots \succ Y_m)$$

Here ⧢ is the [shuffle product](https://en.wikipedia.org/wiki/Shuffle_algebra): the set of
all orders of the j + m albums that interleave the two blocks while keeping each block's
own order. The left side sums the probabilities of those orders. In words, knowing how one
block finished tells you nothing about how the other did. For `sym-pl` it first fails at
n = 6, where the defect is
¼ · Δ₁ · Δ₂, with Δ the *symmetry defect* P_PL(order; x) − P_PL(reversed order; 1/x) of
each block. That limit is no reason to reject a match: every model accepts every size.

## Fitting

The fit maximizes

$$\mathrm{of}(\mathbf{score}) = -\frac{1}{2\mathrm{sd}^2}\sum_i \mathrm{score}_i^2 + \sum_{\text{matches}} \ell(\lambda \cdot \mathbf{score})$$

with an analytic gradient, using scipy's L-BFGS-B. No constraint is needed. Every model is
unchanged when the same constant is added to all scores, and the prior's gradient sums to
−Σ score / sd², so the maximum is the one point where the scores sum to 0. The result is
recentered anyway, which only removes round-off.

L-BFGS-B's cost per iteration grows linearly with the number of albums. toa-lambda-score's
SLSQP solves a dense subproblem in every iteration, whose cost grows roughly with the cube
of the number of albums. On the current data (427 albums) a `sym-pl` call takes about
25 ms on a desktop, against 114 ms for toa-lambda-score.

A fit has converged when no score's gradient exceeds 10⁻⁶ (`GRADIENT_TOLERANCE`).
L-BFGS-B's stop on small relative improvement is switched off, because it can end a
warm-started fit just short of that. A fit that still falls short is restarted from its
result, up to twice (`RESTARTS`). One that fails after that raises an error, which
surfaces as a Lambda `FunctionError`.

`sym-pl` is not log-concave: ℓ can curve upward in some directions after an upset (see
[Robustness](#robustness)). So the objective can have more than one local maximum, and
saddle points. Constructed data show it: albums w, m and l, where l beats w 60–1 head to
head and w ≻ m ≻ l in one 3-album match, have two maxima, with m either near w or near l.
On the real data so far, fits from random starts all agree; `dev/compare_adjacent_bt.py`
checks this.

The gradient test above can't tell a saddle from a maximum. Data that are symmetric under
some relabeling of albums have a saddle at a symmetric point, and a symmetric start would
stop there: every step stays symmetric. So an album without a starting score starts not
at exactly 0 but at a small offset, within 0.01 (`START_JITTER`), fixed by a hash of its
id. That breaks any symmetry from the first step and keeps fits deterministic.

## Robustness

Robustness measures how firmly the data pins down an album's score. It is the
log-likelihood's expected curvature in the album's scaled score, summed over its matches:

$$r_i = \sum_{\text{matches}} 4 \cdot \mathrm{E}\left[-\frac{\partial^2 \ell}{\partial s_i^2}\right]$$

The expectation E averages over every possible finishing order of the match, weighted by
the model's probability of that order. So robustness depends only on the scores and on
who played, as toa-lambda-score's does, and it is never negative.

**The factor 4** is the same for every model and every match size. It makes the unit
*one evenly matched head-to-head*: a Bradley-Terry match between two albums with equal
scores contributes exactly 1 to each, as in toa-lambda-score. A whole match carries more
than one comparison's worth. When all of a match's scores are equal, each album gets:

| Albums in the match | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| `pl`: 4 · (n − Hₙ)/n, where Hₙ = 1 + ½ + … + 1/n | 1 | 1.556 | 1.917 | 2.173 |
| `sym-pl` | 1 | 1.5 | 1.806 | 2.014 |

For `sym-pl`, as for a Bradley-Terry pair, that is the most one match can contribute.
For `pl` the maximum is slightly higher and sits slightly away from equal scores.

A single factor keeps robustness proportional to the curvature, whatever mix of match
sizes an album played. That gives it a concrete reading: roughly, an album's score has
standard error

$$\frac{1}{\sqrt{1/\mathrm{sd}^2 + \lambda^2 r_i / 4}}$$

A factor that depended on match size, so that a perfect match of any size counted 1,
would add 4- and 5-album contributions in different units and lose this reading.

**`adjacent-bt`** is not a distribution over orders, so it has nothing to average over.
Its pairings stay fixed and only each pair's winner varies, which leaves Bradley-Terry's
curvature unchanged. Its robustness is exactly toa-lambda-score's: over each adjacent
pair, 4 · p · (1 − p), with p = expit(s_winner − s_loser).

**Why not the curvature at the actual orders?** For `sym-pl`, with u and v the
log-probabilities of the two Plackett-Luce terms and w = P_PL / (P_PL + P_PL′) the
forward term's share:

$$-\frac{\partial^2 \ell}{\partial s_i^2} = w\left(-u_{ii}\right) + (1-w)\left(-v_{ii}\right) - w(1-w)\left(u_i - v_i\right)^2$$

Subscripts are derivatives with respect to s_i. The last term subtracts, so after an
upset this can be negative. Its maximum, (n − 1)/4 for the last-place album, is only
approached in a degenerate upset. The expected value has neither problem.

**Large matches.** Robustness sums over all n! orders exactly for
n ≤ 7 (`EXACT_MAX_SIZE`). Above that it averages over 10,000 sampled orders
(`SAMPLE_DRAWS`), drawn straight from the model's definition. For `pl`: pick an album
with probability proportional to strength, remove it, repeat. For `sym-pl`: flip a fair
coin first; on tails, sample `pl` with strengths 1/x and reverse the order. The generator
is seeded (`SAMPLE_SEED`, plus the match's album ids), so the estimate repeats exactly.

## Development

```sh
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r dev/requirements-dev.txt
make check          # lint + tests
```

Tests need [toa-lambda-layer-common](https://github.com/tournament-of-albums/toa-lambda-layer-common)
checked out beside this repo. `make test` runs `tests/`, `make lint` runs
black/isort/flake8, and `make format` rewrites in place.

To add a model, subclass `Model` in `match_score/models.py`. Set its `name` and
`is_distribution`, implement `_evaluate`, and implement `sample_orders` if it is a
distribution over orders. Then add an instance to `MODELS`. The payload accepts the new
name at once. The tests in `tests/test_models.py` run the gradient, second-derivative,
batching and Bradley-Terry-at-n = 2 checks on every registered model, and the
sum-to-1 and sampler checks on every distribution.

Run the scoring locally on a payload file:

```sh
./dev/run.sh dev/sample_payload.json
```

Compare with toa-lambda-score on the real match data (needs toa-lambda-score, and the
tournament-data repo checked out as `data/`, beside this repo):

```sh
PYTHONPATH=. .venv/bin/python dev/compare_adjacent_bt.py
```

## Related projects

These live in their own repositories.

- [toa-lambda-score](https://github.com/tournament-of-albums/toa-lambda-score): the pairwise scoring Lambda this one succeeds.
- [toa-data-pipeline](https://github.com/tournament-of-albums/toa-data-pipeline): its scores-updater calls the scoring Lambda once per date being scored.
- [toa-lambda-layer-common](https://github.com/tournament-of-albums/toa-lambda-layer-common): shared layer providing logging and the response envelope.
- [toa-lambda-layer-scipy](https://github.com/tournament-of-albums/toa-lambda-layer-scipy): the layer with scipy, used to maximize the objective.
