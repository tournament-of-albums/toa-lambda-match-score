import os
import time

from toa.http import json_envelope
from toa.logging import Domain, get_logger

from match_score.score_fn import score
from payload import (
    InvalidPayload,
    get_initial_scores,
    get_matches,
    get_model,
    get_params,
    parse_body,
)

logger = get_logger(name="match-score", domain=Domain.SCORING_PIPELINE)


def handler(event, context):
    try:
        body = parse_body(event)
        matches = get_matches(body)
        model = get_model(body, os.environ)
        initial_scores = get_initial_scores(body)
        sd, unit_win_prob = get_params(body, os.environ)
    except InvalidPayload as e:
        logger.warning("rejected invalid payload", extra={"error": str(e)})
        return json_envelope(400, {"error": str(e)})

    t0 = time.monotonic()
    logger.info(
        "handler started",
        extra={
            "model": model,
            "num_matches": len(matches),
            "num_initial_scores": len(initial_scores),
        },
    )
    try:
        scores = score(matches, model, sd, unit_win_prob, initial_scores)
        duration_ms = round((time.monotonic() - t0) * 1000)
        logger.info(
            "scoring complete",
            extra={"num_scores": len(scores), "duration_ms": duration_ms},
        )
        return json_envelope(200, {"model": model, "scores": scores})
    except Exception:
        logger.exception(
            "handler error",
            extra={"duration_ms": round((time.monotonic() - t0) * 1000)},
        )
        raise
