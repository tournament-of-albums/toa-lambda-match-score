import json

import pytest

from payload import (
    InvalidPayload,
    get_initial_scores,
    get_matches,
    get_model,
    get_params,
    parse_body,
)

MATCH = {"match_id": "m1", "order": ["a", "b", "c"]}


# parse_body


@pytest.mark.parametrize(
    "event",
    [
        {"matches": []},
        {"body": {"matches": []}},
        {"body": json.dumps({"matches": []})},
        json.dumps({"matches": []}),
    ],
)
def test_parse_body_shapes(event):
    assert parse_body(event) == {"matches": []}


def test_parse_body_rejects_bad_json():
    with pytest.raises(InvalidPayload, match="not valid JSON"):
        parse_body({"body": "{nope"})


def test_parse_body_rejects_non_object():
    with pytest.raises(InvalidPayload, match="JSON object"):
        parse_body({"body": "[1, 2]"})


# get_matches


def test_matches_returned_as_is():
    matches = [MATCH, {"match_id": "m2", "order": ["c", "a"], "date": "x"}]
    assert get_matches({"matches": matches}) == matches


def test_large_match_is_accepted():
    order = [f"album{i}" for i in range(9)]
    assert get_matches({"matches": [{"match_id": "m", "order": order}]})


@pytest.mark.parametrize(
    "body, message",
    [
        ({}, "must include 'matches'"),
        ({"matches": "x"}, "must be an array"),
        ({"matches": []}, "must not be empty"),
        ({"matches": ["x"]}, r"matches\[0\] must be an object"),
        ({"matches": [{"order": ["a", "b"]}]}, "missing 'match_id'"),
        ({"matches": [{"match_id": None, "order": ["a", "b"]}]}, "missing 'match_id'"),
        ({"matches": [MATCH, MATCH]}, r"matches\[1\] has a duplicate match_id"),
        ({"matches": [{"match_id": "m"}]}, "missing 'order'"),
        ({"matches": [{"match_id": "m", "order": "ab"}]}, "must be an array"),
        ({"matches": [{"match_id": "m", "order": ["a"]}]}, "at least 2 albums"),
        ({"matches": [{"match_id": "m", "order": ["a", 3]}]}, "non-empty string"),
        ({"matches": [{"match_id": "m", "order": ["a", ""]}]}, "non-empty string"),
        (
            {"matches": [{"match_id": "m", "order": ["a", "b", "a"]}]},
            "more than once",
        ),
    ],
)
def test_matches_rejected(body, message):
    with pytest.raises(InvalidPayload, match=message):
        get_matches(body)


# get_model


@pytest.mark.parametrize("model", ["adjacent-bt", "pl", "sym-pl"])
def test_model_from_payload(model):
    assert get_model({"model": model}, {}) == model


def test_model_falls_back_to_env():
    assert get_model({}, {"MODEL": "pl"}) == "pl"


def test_payload_model_beats_env():
    assert get_model({"model": "sym-pl"}, {"MODEL": "pl"}) == "sym-pl"


def test_unknown_model_rejected():
    with pytest.raises(InvalidPayload, match="must be one of"):
        get_model({"model": "elo"}, {})


def test_unknown_env_model_rejected():
    with pytest.raises(InvalidPayload, match="MODEL env var"):
        get_model({}, {"MODEL": "elo"})


def test_missing_model_rejected():
    with pytest.raises(InvalidPayload, match="missing required parameter 'model'"):
        get_model({}, {})


# get_initial_scores


def test_initial_scores_absent():
    assert get_initial_scores({}) == {}
    assert get_initial_scores({"initial_scores": None}) == {}


def test_initial_scores_parsed():
    body = {"initial_scores": [{"id": "a", "score": "0.5", "extra": 1}]}
    assert get_initial_scores(body) == {"a": 0.5}


@pytest.mark.parametrize(
    "rows, message",
    [
        ("x", "must be an array"),
        (["x"], "must be an object"),
        ([{"score": 1}], "missing 'id'"),
        ([{"id": "a", "score": 1}, {"id": "a", "score": 2}], "duplicate id"),
        ([{"id": "a"}], "missing 'score'"),
        ([{"id": "a", "score": "abc"}], "must be a number"),
        ([{"id": "a", "score": float("nan")}], "must be finite"),
    ],
)
def test_initial_scores_rejected(rows, message):
    with pytest.raises(InvalidPayload, match=message):
        get_initial_scores({"initial_scores": rows})


# get_params


def test_params_from_payload():
    assert get_params({"sd": 1.5, "unit_win_prob": 0.9}, {}) == (1.5, 0.9)


def test_params_fall_back_to_env_independently():
    env = {"SD": "2.0", "UNIT_WIN_PROB": "0.8"}
    assert get_params({"sd": 1.5}, env) == (1.5, 0.8)
    assert get_params({"unit_win_prob": 0.9}, env) == (2.0, 0.9)


def test_explicit_zero_does_not_fall_back():
    with pytest.raises(InvalidPayload, match="greater than 0"):
        get_params({"sd": 0, "unit_win_prob": 0.9}, {"SD": "1.5"})


@pytest.mark.parametrize(
    "body, message",
    [
        ({"unit_win_prob": 0.9}, "missing required parameter 'sd'"),
        ({"sd": 1.5}, "missing required parameter 'unit_win_prob'"),
        ({"sd": -1, "unit_win_prob": 0.9}, "greater than 0"),
        ({"sd": 1.5, "unit_win_prob": 0.5}, "strictly between"),
        ({"sd": 1.5, "unit_win_prob": 1}, "strictly between"),
        ({"sd": "x", "unit_win_prob": 0.9}, "must be a number"),
    ],
)
def test_params_rejected(body, message):
    with pytest.raises(InvalidPayload, match=message):
        get_params(body, {})


def test_env_values_are_range_checked():
    with pytest.raises(InvalidPayload, match="strictly between"):
        get_params({}, {"SD": "1.5", "UNIT_WIN_PROB": "1.5"})
