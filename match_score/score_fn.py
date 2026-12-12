import zlib
from math import log

import numpy as np

from .fit import fit, group_by_size, make_objective
from .models import MODELS
from .robustness import robustness

ID = "id"
SCORE = "score"
ROBUSTNESS = "robustness"

# Albums without a starting score start at a small offset from 0, between
# -START_JITTER and +START_JITTER, taken from a hash of the album's id. Starting
# them all at exactly 0 can put the fit on a saddle point of sym-pl's objective,
# which is not log-concave: when the data are symmetric under some relabeling,
# a symmetric start keeps every step symmetric, and the gradient test cannot
# tell the saddle from a maximum. The offset breaks such symmetry from the
# first step. It depends only on the id, so a fit is deterministic and an
# album's offset doesn't depend on which other albums play.
START_JITTER = 0.01


def start_offset(album: str) -> float:
    """The starting score of an album without one: in [-START_JITTER, START_JITTER]."""
    unit = zlib.crc32(album.encode()) / 0xFFFFFFFF
    return START_JITTER * (2.0 * unit - 1.0)


def score(
    matches: list[dict],
    model_name: str,
    sd: float,
    unit_win_prob: float,
    initial_scores: dict[str, float] | None = None,
) -> list[dict]:
    """Fit a score to every album that appears in `matches`.

    matches: list of {"match_id": str, "order": [album id, ...]}, best first.
    model_name: a key of models.MODELS.
    initial_scores: optional id -> score starting values. Ids that play in no
        match are ignored; albums without one start at `start_offset`, within
        START_JITTER of 0. They are recentered to sum to 0 before the fit.
    returns: one record per album, sorted by id: {"id", "score", "robustness"},
        rounded to 3 decimals.
    """
    albums = sorted({album for match in matches for album in match["order"]})
    index = {album: i for i, album in enumerate(albums)}
    groups = group_by_size([[index[a] for a in match["order"]] for match in matches])

    model = MODELS[model_name]
    scale = log(unit_win_prob / (1 - unit_win_prob))
    objective = make_objective(model, groups, len(albums), sd, scale)

    initial_scores = initial_scores or {}
    x0 = np.array([initial_scores.get(album, start_offset(album)) for album in albums])
    x0 -= x0.mean()

    res = fit(objective, x0)

    # As in toa-lambda-score, robustness is computed from the rounded scores.
    scores = res.x.round(3)
    s = scale * scores
    r = robustness(model, groups, s, albums)
    return [
        {ID: album, SCORE: float(scores[i]), ROBUSTNESS: round(float(r[i]), 3)}
        for i, album in enumerate(albums)
    ]
