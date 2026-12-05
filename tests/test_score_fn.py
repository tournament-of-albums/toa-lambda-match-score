import numpy as np
import pytest

from match_score import fit as fit_module
from match_score.models import MODELS
from match_score.score_fn import score

# toa-lambda-score's golden test data (tests/test_score_fn.py there), with each
# pairwise result as a 2-album match. Every model is Bradley-Terry at n = 2, so
# all three must reproduce the old Lambda's scores and robustness exactly.
PAIR_MATCHES = [
    {"match_id": "1", "order": ["a", "b"]},
    {"match_id": "2", "order": ["a", "b"]},
    {"match_id": "3", "order": ["a", "c"]},
    {"match_id": "4", "order": ["b", "c"]},
]
SD = 0.622
UWP = 0.9
GOLDEN_SCORES = {"a": 0.484, "b": -0.089, "c": -0.395}
GOLDEN_ROBUSTNESS = {"a": 1.82, "b": 2.273, "c": 1.337}

MATCHES = [
    {"match_id": "m1", "order": ["a", "b", "c", "d", "e"]},
    {"match_id": "m2", "order": ["c", "f", "a", "g"]},
    {"match_id": "m3", "order": ["g", "b", "d"]},
    {"match_id": "m4", "order": ["e", "f", "h", "c", "b"]},
    {"match_id": "m5", "order": ["h", "a", "f", "c", "g"]},
]

FIELDS = ["id", "score", "robustness"]


@pytest.mark.parametrize("model", MODELS)
def test_reproduces_toa_lambda_score_on_pairs(model):
    result = score(PAIR_MATCHES, model, SD, UWP)
    assert {r["id"]: r["score"] for r in result} == GOLDEN_SCORES
    assert {r["id"]: r["robustness"] for r in result} == GOLDEN_ROBUSTNESS


@pytest.mark.parametrize("model", MODELS)
def test_one_record_per_album_sorted_by_id(model):
    result = score(MATCHES, model, 1.5, UWP)
    assert [r["id"] for r in result] == list("abcdefgh")
    assert all(list(r) == FIELDS for r in result)


@pytest.mark.parametrize("model", MODELS)
def test_scores_sum_to_zero(model):
    result = score(MATCHES, model, 1.5, UWP)
    assert abs(sum(r["score"] for r in result)) < 0.01


@pytest.mark.parametrize("model", MODELS)
def test_everything_is_rounded_to_three_decimals(model):
    for r in score(MATCHES, model, 1.5, UWP):
        for field in FIELDS[1:]:
            assert r[field] == round(r[field], 3)


@pytest.mark.parametrize("model", MODELS)
def test_does_not_depend_on_match_order(model):
    forward = score(MATCHES, model, 1.5, UWP)
    backward = score(MATCHES[::-1], model, 1.5, UWP)
    assert forward == backward


def test_dominant_album_scores_highest():
    matches = [
        {"match_id": "1", "order": ["a", "b", "c"]},
        {"match_id": "2", "order": ["a", "c", "b"]},
    ]
    for model in MODELS:
        by_id = {r["id"]: r["score"] for r in score(matches, model, 1.5, UWP)}
        assert by_id["a"] > by_id["b"] and by_id["a"] > by_id["c"]


def test_large_match_is_scored():
    matches = [
        {"match_id": "big", "order": list("abcdefghij")},
        {"match_id": "small", "order": ["j", "a"]},
    ]
    for model in MODELS:
        result = score(matches, model, 1.5, UWP)
        assert len(result) == 10


@pytest.mark.parametrize("model", MODELS)
def test_warm_start_from_the_answer_gives_the_answer(model):
    cold = score(MATCHES, model, 1.5, UWP)
    warm = score(MATCHES, model, 1.5, UWP, {r["id"]: r["score"] for r in cold})
    assert warm == cold


def capture_x0(monkeypatch):
    captured = {}
    real_fit = fit_module.fit

    def spy(objective, x0, **kwargs):
        captured["x0"] = x0.copy()
        return real_fit(objective, x0, **kwargs)

    monkeypatch.setattr("match_score.score_fn.fit", spy)
    return captured


def test_unseeded_start_is_zero(monkeypatch):
    captured = capture_x0(monkeypatch)
    score(MATCHES, "sym-pl", 1.5, UWP)
    assert (captured["x0"] == 0).all()


def test_seed_is_recentered_and_unknown_ids_ignored(monkeypatch):
    captured = capture_x0(monkeypatch)
    seed = {"a": 2.0, "b": 1.0, "zzz": 50.0}
    score(MATCHES, "sym-pl", 1.5, UWP, seed)
    x0 = captured["x0"]
    assert x0.sum() == pytest.approx(0.0)
    assert x0[0] - x0[1] == pytest.approx(1.0)  # gaps are kept
    assert x0[2] == pytest.approx(x0[3])  # unseeded albums start level


def test_sym_pl_fit_does_not_depend_on_the_start():
    """sym-pl is not log-concave, so check several random starts agree."""
    cold = score(MATCHES, "sym-pl", 1.5, UWP)
    rng = np.random.default_rng(0)
    for _ in range(5):
        seed = {r["id"]: float(rng.normal(0, 2)) for r in cold}
        assert score(MATCHES, "sym-pl", 1.5, UWP, seed) == cold
