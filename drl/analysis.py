"""Evaluation analysis: measured facts vs heuristic interpretation.

Inputs are genuine *evaluation* entries only (the dict produced by
``train.evaluate`` and appended to ``history.json``), each carrying
``level``, ``success``, ``avg_ret``, ``avg_dist``, ``min_dist`` and
``steps``. Training reward is NEVER used here as evidence of mastery.

Structure of ``analyze()`` output:

- ``facts`` — computed directly from the data (numbers only).
- ``heuristics`` — interpretations with documented, fixed thresholds:
    * trend       OLS slope of success rate over the last up-to-10
                  evaluations (>=4 required): > +0.02/eval improving,
                  < -0.02/eval declining, otherwise stagnating.
    * consistency standard deviation of those success rates:
                  <= 0.10 consistent, > 0.25 variable, else moderate.
    * mastery     latest evaluation success >= threshold (default 0.8,
                  the same bar the training loop promotes on).
    * promotion_justified  ADVISORY ONLY — the training loop's actual
                  promotion rule (single eval >= thresh) is unchanged;
                  this adds trend-not-declining and >=2 evals as a
                  second opinion, clearly separated from the fact.
"""

from __future__ import annotations

import math

TREND_EVALS = 10
TREND_MIN = 4
TREND_SLOPE = 0.02       # success-rate points per eval
CONSISTENT_STD = 0.10
VARIABLE_STD = 0.25


def _recent_successes(entries: list[dict], n: int = TREND_EVALS) -> list[float]:
    return [float(e["success"]) for e in entries[-n:]]


def _slope(ys: list[float]) -> float:
    """Ordinary least-squares slope over index 0..len-1."""
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def _std(xs: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def trend_label(entries: list[dict]) -> str:
    """Short honest trend word for HUD/telemetry (same rule as analyze)."""
    ys = _recent_successes(entries)
    if len(ys) < TREND_MIN:
        return "insufficient data"
    s = _slope(ys)
    if s > TREND_SLOPE:
        return "improving"
    if s < -TREND_SLOPE:
        return "declining"
    return "stagnating"


def analyze(entries: list[dict], thresh: float = 0.8) -> dict:
    """Analyze ONE level's evaluation history (caller filters by level)."""
    if not entries:
        return {
            "facts": {"n_evals": 0},
            "heuristics": {
                "trend": "insufficient data",
                "consistency": "insufficient data",
                "mastery": False,
                "promotion_justified": False,
            },
        }

    recent = _recent_successes(entries)
    last = entries[-1]
    min_dists = [float(e["min_dist"]) for e in entries if e.get("min_dist") is not None]
    facts = {
        "n_evals": len(entries),
        "last_success": float(last["success"]),
        "last_steps": int(last.get("steps", 0)),
        "best_success": max(float(e["success"]) for e in entries),
        "mean_success": sum(float(e["success"]) for e in entries) / len(entries),
        "mean_avg_ret": sum(float(e["avg_ret"]) for e in entries) / len(entries),
        "mean_avg_dist": sum(float(e["avg_dist"]) for e in entries) / len(entries),
        "best_dist": min(min_dists) if min_dists else None,
        "recent_std_success": _std(recent),
        "recent_mean_success": sum(recent) / len(recent),
        "eval_episode_count": sum(int(e.get("episodes", 0)) for e in entries),
    }

    if len(recent) < TREND_MIN:
        trend = "insufficient data"
    else:
        s = _slope(recent)
        trend = (
            "improving" if s > TREND_SLOPE
            else "declining" if s < -TREND_SLOPE
            else "stagnating"
        )

    std = facts["recent_std_success"]
    consistency = (
        "insufficient data" if len(recent) < TREND_MIN
        else "consistent" if std <= CONSISTENT_STD
        else "variable" if std > VARIABLE_STD
        else "moderate"
    )

    mastery = facts["last_success"] >= thresh
    sustained = (
        len(recent) >= 2
        and recent[-1] >= thresh
        and recent[-2] >= thresh
    )
    promotion_justified = bool(
        mastery and trend != "declining" and facts["n_evals"] >= 2
    )

    return {
        "facts": facts,
        "heuristics": {
            "trend": trend,
            "consistency": consistency,
            "mastery": mastery,
            "mastery_sustained": sustained,
            "promotion_justified": promotion_justified,
            "threshold": thresh,
        },
    }


def summarize_line(entries: list[dict], thresh: float = 0.8) -> str:
    """One printable line mixing facts + labelled heuristics."""
    a = analyze(entries, thresh)
    f, h = a["facts"], a["heuristics"]
    if f["n_evals"] == 0:
        return "[analysis] no evaluations yet"
    bd = f"{f['best_dist']:.2f} m" if f.get("best_dist") is not None else "-"
    return (
        f"[analysis] evals={f['n_evals']} last={f['last_success']:.0%} "
        f"recent_mean={f['recent_mean_success']:.0%} best_dist={bd} | "
        f"HEURISTIC trend={h['trend']} consistency={h['consistency']} "
        f"mastery={h['mastery']} promotion_justified={h['promotion_justified']}"
    )
