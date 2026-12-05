import json

import pytest

import handler as handler_module
from handler import handler

PAYLOAD = {
    "model": "sym-pl",
    "matches": [
        {"match_id": "m1", "order": ["a", "b", "c"]},
        {"match_id": "m2", "order": ["c", "a"]},
    ],
    "sd": 1.5,
    "unit_win_prob": 0.9,
}


def test_success_envelope():
    """scores-updater and the CLI both do json.loads(payload["body"]), so the
    body must be a JSON string and there must be no CORS headers."""
    response = handler(PAYLOAD, None)
    assert set(response) == {"statusCode", "body"}
    assert response["statusCode"] == 200
    body = json.loads(response["body"])
    assert body["model"] == "sym-pl"
    assert [r["id"] for r in body["scores"]] == ["a", "b", "c"]


def test_body_as_json_string_is_accepted():
    response = handler({"body": json.dumps(PAYLOAD)}, None)
    assert response["statusCode"] == 200


def test_invalid_payload_is_a_400_not_an_exception():
    response = handler({"matches": []}, None)
    assert response["statusCode"] == 400
    assert "must not be empty" in json.loads(response["body"])["error"]


def test_unexpected_error_propagates(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(handler_module, "score", broken)
    with pytest.raises(RuntimeError, match="boom"):
        handler(PAYLOAD, None)


def test_environment_reaches_the_parameters(monkeypatch):
    monkeypatch.setenv("MODEL", "pl")
    monkeypatch.setenv("SD", "1.5")
    monkeypatch.setenv("UNIT_WIN_PROB", "0.9")
    response = handler({"matches": PAYLOAD["matches"]}, None)
    assert response["statusCode"] == 200
    assert json.loads(response["body"])["model"] == "pl"
