import json
import math
from collections.abc import Mapping

from match_score.models import MODELS

MATCHES_FIELD = "matches"
MATCH_ID_FIELD = "match_id"
ORDER_FIELD = "order"
MODEL_FIELD = "model"
INITIAL_SCORES_FIELD = "initial_scores"
ID_FIELD = "id"
SCORE_FIELD = "score"
SD_FIELD = "sd"
UNIT_WIN_PROB_FIELD = "unit_win_prob"

MODEL_ENV_VAR = "MODEL"
SD_ENV_VAR = "SD"
UNIT_WIN_PROB_ENV_VAR = "UNIT_WIN_PROB"


class InvalidPayload(ValueError):
    """Input the caller could fix by sending a different payload."""


def parse_body(event) -> dict:
    """Unwrap the request body from a Lambda event.  There are three cases we
    accept:
    - The event *is* the body
    - The event is a dict with a "body" value...
      - ... which is a dict
      - ... which is a json string.
    """
    body = event.get("body", event) if isinstance(event, dict) else event
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except json.JSONDecodeError as e:
            raise InvalidPayload(f"body is not valid JSON: {e}") from e
    if not isinstance(body, dict):
        raise InvalidPayload("payload must be a JSON object")
    return body


def get_matches(body: dict) -> list[dict]:
    """Extract the 'matches' part of the body. It should look like this:
    ```
    {
        // other fields
        "matches": [
            {"match_id": "006d9ae5", "order": ["aaa", "bbb", "ccc"]},
            // ...
        ]
    }
    ```
    Each `order` lists album ids best first: at least 2, none repeated. Match
    ids must be unique. Extra fields in a match are tolerated.
    """
    if MATCHES_FIELD not in body:
        raise InvalidPayload(f"payload must include '{MATCHES_FIELD}' array")
    matches = body[MATCHES_FIELD]
    if not isinstance(matches, list):
        raise InvalidPayload(f"'{MATCHES_FIELD}' must be an array")
    if not matches:
        raise InvalidPayload(f"'{MATCHES_FIELD}' must not be empty")

    seen_match_ids: set = set()
    for i, match in enumerate(matches):
        where = f"{MATCHES_FIELD}[{i}]"
        if not isinstance(match, dict):
            raise InvalidPayload(f"{where} must be an object")
        match_id = match.get(MATCH_ID_FIELD)
        if match_id is None:
            raise InvalidPayload(f"{where} is missing '{MATCH_ID_FIELD}'")
        if match_id in seen_match_ids:
            raise InvalidPayload(f"{where} has a duplicate match_id {match_id!r}")
        seen_match_ids.add(match_id)

        order = match.get(ORDER_FIELD)
        if order is None:
            raise InvalidPayload(f"{where} is missing '{ORDER_FIELD}'")
        if not isinstance(order, list):
            raise InvalidPayload(f"{where}.{ORDER_FIELD} must be an array")
        if len(order) < 2:
            raise InvalidPayload(
                f"{where}.{ORDER_FIELD} must list at least 2 albums, got {len(order)}"
            )
        for k, album in enumerate(order):
            if not isinstance(album, str) or not album:
                raise InvalidPayload(
                    f"{where}.{ORDER_FIELD}[{k}] must be a non-empty string"
                )
        if len(set(order)) != len(order):
            raise InvalidPayload(f"{where}.{ORDER_FIELD} lists an album more than once")
    return matches


def get_initial_scores(body: dict) -> dict:
    """Extract the optional 'initial_scores' part of the body, as a dict of
    id -> score. It should look like this:
    ```
    {
        // other fields
        "initial_scores": [
            {"id": "aaa", "score": 0.484},
            // ...
        ]
    }
    ```
    This is the shape of the response's `scores`, so an earlier run's output can
    be sent straight back. Any malformed row raises an error, as does an `id`
    that appears twice. Extra fields in the rows are tolerated.
    """
    rows = body.get(INITIAL_SCORES_FIELD)
    if rows is None:
        return {}
    if not isinstance(rows, list):
        raise InvalidPayload(f"'{INITIAL_SCORES_FIELD}' must be an array")

    seeds: dict = {}
    for i, row in enumerate(rows):
        where = f"{INITIAL_SCORES_FIELD}[{i}]"
        if not isinstance(row, dict):
            raise InvalidPayload(f"{where} must be an object")
        album_id = row.get(ID_FIELD)
        if album_id is None:
            raise InvalidPayload(f"{where} is missing '{ID_FIELD}'")
        if album_id in seeds:
            raise InvalidPayload(f"{where} has a duplicate id {album_id!r}")
        if SCORE_FIELD not in row:
            raise InvalidPayload(f"{where} is missing '{SCORE_FIELD}'")
        seeds[album_id] = _finite_float(row[SCORE_FIELD], f"{where}.{SCORE_FIELD}")
    return seeds


def _finite_float(raw, source: str) -> float:
    """Coerce `raw` to a finite float, blaming `source` if it isn't one."""
    try:
        value = float(raw)
    except (TypeError, ValueError) as e:
        raise InvalidPayload(f"{source} must be a number, got {raw!r}") from e
    if not math.isfinite(value):
        raise InvalidPayload(f"{source} must be finite, got {value}")
    return value


def _get_raw(body: dict, field: str, env_var: str, env: Mapping[str, str]):
    """Get a raw value from the body, falling back to `env` if not present."""
    if field in body:
        return body[field], f"payload field '{field}'"
    raw = env.get(env_var)
    if raw is None:
        raise InvalidPayload(
            f"missing required parameter '{field}' "
            f"(payload field or {env_var} env var)"
        )
    return raw, f"{env_var} env var"


def get_model(body: dict, env: Mapping[str, str]) -> str:
    """Return the model name, from the payload or falling back to `env`."""
    model, source = _get_raw(body, MODEL_FIELD, MODEL_ENV_VAR, env)
    if model not in MODELS:
        raise InvalidPayload(
            f"{source} must be one of {', '.join(MODELS)}, got {model!r}"
        )
    return model


def get_params(body: dict, env: Mapping[str, str]) -> tuple[float, float]:
    """Return (sd, unit_win_prob), from the payload or falling back to `env`.

    The handler will pass `os.environ` for `env`.
    """
    sd = _finite_float(*_get_raw(body, SD_FIELD, SD_ENV_VAR, env))
    if sd <= 0:
        raise InvalidPayload(f"'{SD_FIELD}' must be greater than 0, got {sd}")

    unit_win_prob = _finite_float(
        *_get_raw(body, UNIT_WIN_PROB_FIELD, UNIT_WIN_PROB_ENV_VAR, env)
    )
    if not 0.5 < unit_win_prob < 1:
        raise InvalidPayload(
            f"'{UNIT_WIN_PROB_FIELD}' must be strictly between 0.5 and 1, "
            f"got {unit_win_prob}"
        )
    return sd, unit_win_prob
