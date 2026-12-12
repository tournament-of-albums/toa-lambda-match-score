# toa-lambda-match-score

This function implements the scoring algorithm for the Tournament of Albums.

It accepts a set of match results from the tournament, and returns a score for each album. 

The scoring system uses [MAP estimation](https://en.wikipedia.org/wiki/Maximum_a_posteriori_estimation) to fit the tournament results to a [choice of models](#models).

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

## The Prior Distribution
The prior distribution is score ~ N(0, sd²): normal, with mean 0 and standard deviation sd (specified in the [request payload](#payload)).


## Models
Currently, three models are supported:
- `adjacent-bt`: Adjacent [Bradley-Terry](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model). This is the model used by an [earlier scoring function](https://github.com/tournament-of-albums/toa-lambda-score).
- `pl`: The Plackett-Luce model.
- `sym-pl`: Symmetrized Plackett-Luce.

Details on these models are below.

### Adjacent Bradley-Terry
Adjacent Bradley-Terry treats each pair of neighbors in the finishing order as its own
head-to-head match, a win for the higher-placed album, and multiplies their
Bradley-Terry probabilities:

$$P_{ABT}(1 \succ 2 \succ \cdots \succ n;\ x) = \prod_{k=1}^{n-1} \frac{x_k}{x_k + x_{k+1}}$$

A previous implementation used this model -- every match was split up into adjacent pairs before sending to [toa-lambda-score](https://github.com/tournament-of-albums/toa-lambda-score), the predecessor to this Lambda.  The `adjacent-bt` model reproduces this logic.

Note that this is really a composite likelihood, not a true distribution over orders. To get a distribution, you would divide by the sum over all n! orders, which would be a different model: that sum depends on the scores, so dividing by it changes the fit.

### Plackett-Luce
Plackett-Luce picks the winner with probability proportional to strength, removes
it, and repeats:

$$P_{PL}(1 \succ 2 \succ \cdots \succ n;\ x) = \prod_{k=1}^{n} \frac{x_k}{x_k + x_{k+1} + \cdots + x_n}$$

### Symmetrized Plackett-Luce
Symmetrized Plackett-Luce averages that with the reversed order under inverted
strengths 1/x:

$$P_{SymPL}(1 \succ \cdots \succ n;\ x) = \tfrac{1}{2}\left[P_{PL}(1 \succ \cdots \succ n;\ x) + P_{PL}(n \succ \cdots \succ 1;\ 1/x)\right]$$


### Model properties


#### Shuffle independence
Take two disjoint blocks of albums, X₁, …, X_j and Y₁, …, Y_m, each
in its own order. Then

$$P\big((X_1 \succ \cdots \succ X_j) ⧢ (Y_1 \succ \cdots \succ Y_m)\big) = P(X_1 \succ \cdots \succ X_j) \cdot P(Y_1 \succ \cdots \succ Y_m)$$

Here ⧢ is the [shuffle product](https://en.wikipedia.org/wiki/Shuffle_algebra): the set of all orders of the j + m albums that interleave the two blocks while keeping each block's own order. 

##### Compared to IIA
Shuffle independence is strictly weaker than the probabilistic form of the [Independence of Irrelevant Alternatives](https://en.wikipedia.org/wiki/Independence_of_irrelevant_alternatives) (IIA) axiom.  For the Tournament of Albums, shuffle independence is desirable, but IIA is not, as it is incompatible with [symmetry](#symmetry).

#### Symmetry
Symmetry means P(order; x) = P(reversed order; 1/x).  

That is, the model doesn't care if we are ranking albums from best to worst, or from worst to best. 

#### Log Concavity
We want the model to be [log-concave](https://en.wikipedia.org/wiki/Logarithmically_concave_function): ℓ, the log-probability of a match's order, is concave in the scaled scores s (see [Notation](#notation)). The prior adds a strictly concave term, so the whole objective is then strictly concave: it has a unique maximum and no saddle points, and the [fit](#fitting) finds it.

At n = 2, all three reduce to the same Bradley-Terry model: P(1 ≻ 2) = x_1 / (x_1 + x_2), and satisfy each of the above properties. For n > 2, not all properties are preserved:

| Property | `adjacent-bt` | `pl` | `sym-pl` |
|---|---|---|---|
| Probabilities over all n! orders sum to 1 | only n = 2 | yes | yes |
| Symmetry | yes | only n = 2 | yes |
| Shuffle independence | only n = 2 | yes | only n ≤ 5 |
| Log concavity | yes | yes | only n = 2 |


## Fitting

### Notation

- **score**: the value the API shows. The prior is score ~ N(0, sd²): normal, mean 0,
  standard deviation sd.
- **λ** = logit(unit_win_prob) = log(unit_win_prob / (1 − unit_win_prob)).
- **s** = λ · score, the *scaled score*. An album's **strength** is x = exp(s).
  Two albums whose scores differ by 1 then have a unit_win_prob chance of the higher one winning a head-to-head match.
- A match lists albums 1, …, n in finishing order, best first. s_k and x_k belong to the album in place k.
- **ℓ** is the log-probability of a match's order under the chosen model.

### The fit
The fit maximizes

$$\mathrm{of}(\mathbf{score}) = -\frac{1}{2\mathrm{sd}^2}\sum_i \mathrm{score}_i^2 + \sum_{\text{matches}} \ell(\lambda \cdot \mathbf{score})$$

with an analytic gradient, using scipy's L-BFGS-B. No constraint is needed. Every model is
unchanged when the same constant is added to all scores, and the prior's gradient sums to
−Σ score / sd², so every maximum (indeed every stationary point) has scores summing to 0. The result is
recentered anyway, which only removes round-off.

L-BFGS-B's cost per iteration grows linearly with the number of albums.

### Convergence issues

A fit has converged when no score's gradient exceeds 10⁻⁶ (`GRADIENT_TOLERANCE`).
L-BFGS-B's stop on small relative improvement is switched off. A fit that falls short of the tolerance is restarted from its result, up to twice (`RESTARTS`). One that fails after that raises an error, which surfaces as a Lambda `FunctionError`.

The gradient test can't tell a saddle point from a maximum. On data that are symmetric under some relabeling of albums, a symmetric start keeps every step symmetric and can stop on a saddle. So an album without a starting score starts not at exactly 0 but at a small offset, within 0.01 (`START_JITTER`), fixed by a hash of its id. That breaks any symmetry from the first step and keeps fits deterministic.

### `sym-pl` and log-concavity
`sym-pl` is the only non-log-concave model supported. Because it is not log-concave, the objective can have saddle points and multiple maxima. Experimentally, this does not seem to happen with realistic data, but it is possible, especially with extreme upsets.

Here is a toy example: Suppose there are three albums, A, B, and C.  The tournament consists entirely of:

- 42 head-to-head matchups between A and B, in which A beats B 41-1.
- A single three-way match, B > C > A.

In this case, using `sym-pl` and a prior distribution of `sd=1.5` or higher, there will be two maxima.  Without a prior distribution, the two maxima appear earlier, at 31-1 in head-to-head matchups.

## Robustness

Robustness measures how firmly the data pins down an album's score. It is proportional to the log-likelihood's expected curvature in the album's scaled score, summed over its matches:

$$r_i = \sum_{\text{matches}} 4 \cdot \mathrm{E}\left[-\frac{\partial^2 \ell}{\partial s_i^2}\right]$$

So for `pl` and `sym-pl`, $r_i = 4 \cdot I_{ii}$, where $I$ is the [Fisher information](https://en.wikipedia.org/wiki/Fisher_information) matrix of the album's matches, in the scaled scores s and without the prior. (`adjacent-bt` is not a distribution over orders; see [below](#adjacent-bt-robustness).)

### The factor of 4
This factor is chosen so that the unit of robustness is *one evenly matched head-to-head match*: a head-to-head match between two albums with equal scores contributes exactly 1 to each album's robustness.

Evenly matched matches of larger sizes contribute more to robustness:

| Albums in the match | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| `pl`: 4 · (n − Hₙ)/n, where Hₙ = 1 + ½ + … + 1/n | 1 | 1.556 | 1.917 | 2.173 |
| `sym-pl` | 1 | 1.5 | 1.806 | 2.014 |

For `sym-pl`, as for a Bradley-Terry pair, that is the most one match can contribute.
(For `pl` the maximum is slightly higher and sits slightly away from equal scores.)

A rough estimate of a score's standard error can be read from robustness. It is optimistic: it uses only the diagonal entry $I_{ii}$, as if every other album's score were known exactly.


$$\frac{1}{\sqrt{1/\mathrm{sd}^2 + \lambda^2 r_i / 4}}$$



<a id="adjacent-bt-robustness"></a>`adjacent-bt` is not a distribution over orders, so it has nothing to average over: its robustness is the curvature at the actual orders. For Bradley-Terry that curvature doesn't depend on who won, so it is still 4 times a Fisher information, that of independent head-to-head pairs. It is exactly the [robustness of the predecessor scoring function](https://github.com/tournament-of-albums/toa-lambda-score#robustness): the sum over each adjacent
pair of 4 · p · (1 − p), with p = expit(s_winner − s_loser).

### Large matches
For `pl` and `sym-pl`, robustness sums over all n! orders exactly for n ≤ 7 (`EXACT_MAX_SIZE`). Above that it averages over 10,000 sampled orders (`SAMPLE_DRAWS`), drawn straight from the model's definition. For `pl`: pick an album with probability proportional to strength, remove it, repeat. For `sym-pl`: flip a fair coin first; on tails, sample `pl` with strengths 1/x and reverse the order. The generator is seeded (`SAMPLE_SEED`, plus the match's album ids), so the estimate repeats exactly.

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
