from math import log

import numpy as np

from .fit import fit, group_by_size, make_objective
from .models import MODELS
from .robustness import robustness

ID = "id"
SCORE = "score"
ROBUSTNESS = "robustness"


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
        match are ignored; albums without one start at 0. They are recentered to
        sum to 0 before the fit.
    returns: one record per album, sorted by id: {"id", "score", "robustness"},
        rounded to 3 decimals.
    """
    albums = sorted({album for match in matches for album in match["order"]})
    index = {album: i for i, album in enumerate(albums)}
    groups = group_by_size([[index[a] for a in match["order"]] for match in matches])

    model = MODELS[model_name]
    scale = log(unit_win_prob / (1 - unit_win_prob))
    objective = make_objective(model, groups, len(albums), sd, scale)

    if initial_scores:
        x0 = np.array([initial_scores.get(album, 0.0) for album in albums])
        x0 -= x0.mean()
    else:
        x0 = np.zeros(len(albums))

    res = fit(objective, x0)

    # As in toa-lambda-score, robustness is computed from the rounded scores.
    scores = res.x.round(3)
    s = scale * scores
    r = robustness(model, groups, s, albums)
    return [
        {ID: album, SCORE: float(scores[i]), ROBUSTNESS: round(float(r[i]), 3)}
        for i, album in enumerate(albums)
    ]
