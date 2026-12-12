import numpy as np
import pytest

from match_score import fit as fit_module
from match_score.models import MODELS
from match_score.score_fn import START_JITTER, score, start_offset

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


def test_unseeded_start_is_a_small_offset_from_the_id(monkeypatch):
    captured = capture_x0(monkeypatch)
    score(MATCHES, "sym-pl", 1.5, UWP)
    x0 = captured["x0"]
    offsets = np.array([start_offset(a) for a in "abcdefgh"])
    assert x0 == pytest.approx(offsets - offsets.mean())
    assert np.abs(offsets).max() <= START_JITTER
    assert len(set(offsets)) == len(offsets)  # no two albums start level


def test_start_offset_is_stable():
    """Fits are reproducible only if the offset never changes for an id."""
    assert start_offset("a") == start_offset("a")
    assert start_offset("a") != start_offset("b")


# Data symmetric under swapping w and l and negating every score: sym-pl gives
# P(order; s) = P(reversed order; -s), and reversing w > m > l then swapping w
# and l gives w > m > l back. l beats w 60-1, so their gap is pinned wide, and m
# can sit either near w or near l: two maxima, mirror images of each other,
# with a saddle at m = 0 between them. A start at exactly 0 is symmetric, so
# every step stays symmetric and the fit stops on the saddle.
SADDLE_MATCHES = (
    [{"match_id": "t", "order": ["w", "m", "l"]}]
    + [{"match_id": f"lw{i}", "order": ["l", "w"]} for i in range(60)]
    + [{"match_id": "wl", "order": ["w", "l"]}]
)


def test_cold_start_avoids_the_saddle():
    scores = {r["id"]: r["score"] for r in score(SADDLE_MATCHES, "sym-pl", 1.5, UWP)}
    assert abs(scores["m"]) == pytest.approx(0.288, abs=0.002)


def test_the_saddle_exists_at_an_exactly_zero_start():
    """Guards the test above: without the offsets the fit lands on the saddle."""
    albums = ["l", "m", "w"]
    index = {a: i for i, a in enumerate(albums)}
    orders = [[index[a] for a in m["order"]] for m in SADDLE_MATCHES]
    objective = fit_module.make_objective(
        MODELS["sym-pl"], fit_module.group_by_size(orders), 3, 1.5, np.log(9)
    )
    res = fit_module.fit(objective, np.zeros(3))
    assert res.x[index["m"]] == pytest.approx(0.0, abs=1e-6)


def test_seed_is_recentered_and_unknown_ids_ignored(monkeypatch):
    captured = capture_x0(monkeypatch)
    seed = {"a": 2.0, "b": 1.0, "zzz": 50.0}
    score(MATCHES, "sym-pl", 1.5, UWP, seed)
    x0 = captured["x0"]
    assert x0.sum() == pytest.approx(0.0)
    assert x0[0] - x0[1] == pytest.approx(1.0)  # gaps are kept
    # unseeded albums keep their offsets' gap
    assert x0[2] - x0[3] == pytest.approx(start_offset("c") - start_offset("d"))


def test_sym_pl_fit_does_not_depend_on_the_start():
    """sym-pl is not log-concave, so check several random starts agree."""
    cold = score(MATCHES, "sym-pl", 1.5, UWP)
    rng = np.random.default_rng(0)
    for _ in range(5):
        seed = {r["id"]: float(rng.normal(0, 2)) for r in cold}
        assert score(MATCHES, "sym-pl", 1.5, UWP, seed) == cold
