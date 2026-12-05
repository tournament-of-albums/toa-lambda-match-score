"""Check this Lambda against toa-lambda-score on the real match data.

1. Parity: score every match with `adjacent-bt` here, and with toa-lambda-score's
   score() on the same matches split into adjacent pairs, as scores-updater does.
   Every score and robustness value must agree within 0.001.
2. sym-pl: fit from several random starts and check they agree, since sym-pl is
   not log-concave.
3. Compare sym-pl's robustness with toa-lambda-score's, and show the approximate
   score standard error each implies.

Needs toa-lambda-score and the tournament-data repo (as data/) checked out
beside this repo. Run from this repo's root:

    PYTHONPATH=. .venv/bin/python dev/compare_adjacent_bt.py
"""

import json
import sys
from pathlib import Path

import numpy as np

from match_score.score_fn import score

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "data" / "results-new" / "processed"
sys.path.insert(0, str(ROOT / "toa-lambda-score"))

from score.score_fn import score as old_score  # noqa: E402

SD = 1.5  # prod and test terraform.tfvars
UNIT_WIN_PROB = 0.9
TOLERANCE = 0.001
RANDOM_STARTS = 5


def load_matches() -> list[dict]:
    matches = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        result = json.loads(path.read_text())
        matches.append({"match_id": result["match_id"], "order": result["order"]})
    return matches


def adjacent_pairs(matches: list[dict]) -> list[dict]:
    """The split scores-updater's expand_pairs makes."""
    return [
        {"winner": m["order"][i], "loser": m["order"][i + 1], "match_id": m["match_id"]}
        for m in matches
        for i in range(len(m["order"]) - 1)
    ]


def check_parity(matches: list[dict]) -> bool:
    new = {r["id"]: r for r in score(matches, "adjacent-bt", SD, UNIT_WIN_PROB)}
    old = {r["id"]: r for r in old_score(adjacent_pairs(matches), SD, UNIT_WIN_PROB)}
    assert new.keys() == old.keys(), "the two Lambdas scored different albums"
    worst_score = max(abs(new[a]["score"] - old[a]["score"]) for a in new)
    worst_robustness = max(
        abs(new[a]["robustness"] - old[a]["robustness"]) for a in new
    )
    ok = worst_score <= TOLERANCE and worst_robustness <= TOLERANCE
    print(f"parity with toa-lambda-score on {len(new)} albums:")
    print(f"  largest score difference      {worst_score:.4f}")
    print(f"  largest robustness difference {worst_robustness:.4f}")
    print(f"  {'OK' if ok else 'FAILED'} (tolerance {TOLERANCE})")
    return ok


def check_sym_pl_starts(matches: list[dict]) -> tuple[bool, list[dict]]:
    cold = score(matches, "sym-pl", SD, UNIT_WIN_PROB)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(RANDOM_STARTS):
        seed = {r["id"]: float(rng.normal(0, 2 * SD)) for r in cold}
        warm = score(matches, "sym-pl", SD, UNIT_WIN_PROB, seed)
        worst = max(
            worst, max(abs(a["score"] - b["score"]) for a, b in zip(cold, warm))
        )
    ok = worst <= TOLERANCE
    print(f"\nsym-pl from {RANDOM_STARTS} random starts:")
    print(f"  largest score difference from the cold start {worst:.4f}")
    print(f"  {'OK' if ok else 'FAILED'} (tolerance {TOLERANCE})")
    return ok, cold


def summarize_robustness(matches: list[dict], sym_scores: list[dict]):
    """sym-pl's robustness against toa-lambda-score's (adjacent-bt), and the
    standard error each implies: 1 / sqrt(1/sd^2 + lambda^2 * r / 4)."""
    lam = np.log(UNIT_WIN_PROB / (1 - UNIT_WIN_PROB))
    adjacent = {
        r["id"]: r["robustness"]
        for r in score(matches, "adjacent-bt", SD, UNIT_WIN_PROB)
    }
    values = {
        "adjacent-bt": np.array([adjacent[r["id"]] for r in sym_scores]),
        "sym-pl": np.array([r["robustness"] for r in sym_scores]),
    }
    print(f"\nrobustness over {len(sym_scores)} albums:")
    print(f"  {'model':<13}{'min':>8}{'median':>8}{'max':>8}{'median std error':>18}")
    for name, v in values.items():
        se = 1 / np.sqrt(1 / SD**2 + lam**2 * v / 4)
        print(
            f"  {name:<13}{v.min():>8.3f}{np.median(v):>8.3f}{v.max():>8.3f}"
            f"{np.median(se):>18.3f}"
        )
    ratio = np.median(values["sym-pl"] / values["adjacent-bt"])
    corr = np.corrcoef(values["adjacent-bt"], values["sym-pl"])[0, 1]
    print(f"  sym-pl / adjacent-bt: median ratio {ratio:.2f}, correlation {corr:.3f}")


def main():
    matches = load_matches()
    sizes = sorted({len(m["order"]) for m in matches})
    print(f"{len(matches)} matches from {RESULTS_DIR}, sizes {sizes}\n")
    parity_ok = check_parity(matches)
    starts_ok, sym_scores = check_sym_pl_starts(matches)
    summarize_robustness(matches, sym_scores)
    sys.exit(0 if parity_ok and starts_ok else 1)


if __name__ == "__main__":
    main()
