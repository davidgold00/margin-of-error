"""Compare local and global CQR corrections on strictly past-only Ames sales.

Run from the repository root with the documented De Cock CSV. No existing
model artifacts, app defaults, or economic assumptions are modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from margin_of_error.config import load_model_config
from margin_of_error.data.loaders import load_ames_full
from margin_of_error.data.schemas import validate_ames_full
from margin_of_error.models.conformal import (
    build_quantile_pipeline,
    compute_conformal_quantile,
)

GROUPS = (
    "lower-price / newer",
    "lower-price / older",
    "higher-price / newer",
    "higher-price / older",
)
YEARS = (2009, 2010)
MIN_CAL = 40
MIN_EVAL = 40
ALPHA = 0.10
WIDTH_CAP = 60000
BOOTSTRAPS = 2000


def membership(mid: np.ndarray, age: np.ndarray, cutoff: float) -> np.ndarray:
    """Group assignment depends only on predictions and known property age."""
    mid, age = np.asarray(mid), np.asarray(age)
    if mid.shape != age.shape or not np.isfinite(mid).all() or not np.isfinite(age).all():
        raise ValueError("Expected aligned, finite prices and ages")
    return 2 * (mid >= cutoff).astype(int) + (age >= 40).astype(int)


def corrections(scores: np.ndarray, group: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit corrections without test outcomes; sparse groups use the global value."""
    scores, group = np.asarray(scores), np.asarray(group)
    if scores.ndim != 1 or scores.shape != group.shape or not np.isfinite(scores).all():
        raise ValueError("Expected finite aligned calibration scores")
    if len(scores) < MIN_CAL or not np.isin(group, np.arange(len(GROUPS))).all():
        raise ValueError("Insufficient calibration data or invalid group")
    global_q = compute_conformal_quantile(scores, ALPHA)
    counts = np.bincount(group.astype(int), minlength=len(GROUPS))
    local = np.array(
        [
            compute_conformal_quantile(scores[group == i], ALPHA)
            if counts[i] >= MIN_CAL
            else global_q
            for i in range(len(GROUPS))
        ]
    )
    return global_q, local, counts


def ordered_arms(lower, upper):
    lower, upper = np.asarray(lower), np.asarray(upper)
    if lower.shape != upper.shape or not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("Invalid quantile predictions")
    return np.minimum(lower, upper), np.maximum(lower, upper), int(np.sum(lower > upper))


def interval(lower, upper, q):
    lo, hi = lower - q, upper + q
    inverted = lo > hi
    mid = (lower + upper) / 2
    return np.where(inverted, mid, lo), np.where(inverted, mid, hi), int(inverted.sum())


def score_year(raw: pd.DataFrame, year: int, config) -> tuple[pd.DataFrame, dict]:
    """Rerun the exact past-only split and common model for both policies."""
    past = raw.loc[raw.YrSold < year].reset_index(drop=True)
    test = raw.loc[raw.YrSold == year].reset_index(drop=True)
    if len(past) < config.backtest.warmup_min_train_rows or test.empty:
        raise ValueError(f"Insufficient data for {year}")
    fit_idx, cal_idx = train_test_split(
        np.arange(len(past)),
        test_size=config.backtest.calibration_fraction,
        random_state=config.global_seed,
    )
    fit, cal = past.iloc[fit_idx], past.iloc[cal_idx]

    def features(d):
        return d.drop(columns=["SalePrice"])

    model_lo = build_quantile_pipeline(config.features.drop, ALPHA / 2, config, config.global_seed)
    model_hi = build_quantile_pipeline(
        config.features.drop, 1 - ALPHA / 2, config, config.global_seed
    )
    for model in (model_lo, model_hi):
        model.fit(features(fit), np.log1p(fit.SalePrice.to_numpy()))

    def predict(d):
        return ordered_arms(model_lo.predict(features(d)), model_hi.predict(features(d)))

    fl, fu, fit_cross = predict(fit)
    cl, cu, cal_cross = predict(cal)
    tl, tu, test_cross = predict(test)
    cutoff = float(np.median((fl + fu) / 2))
    cal_grp = membership((cl + cu) / 2, year - cal.YearBuilt.to_numpy(), cutoff)
    test_grp = membership((tl + tu) / 2, year - test.YearBuilt.to_numpy(), cutoff)
    ycal = np.log1p(cal.SalePrice.to_numpy())
    global_q, local_q, counts = corrections(np.maximum(cl - ycal, ycal - cu), cal_grp)
    bl, bu, binv = interval(tl, tu, global_q)
    al, au, ainv = interval(tl, tu, local_q[test_grp])
    actual = np.log1p(test.SalePrice.to_numpy())
    rows = pd.DataFrame(
        {
            "year": year,
            "month": test.MoSold.to_numpy(),
            "group": test_grp,
            "fallback": counts[test_grp] < MIN_CAL,
            "global_miss": (actual < bl) | (actual > bu),
            "adaptive_miss": (actual < al) | (actual > au),
            "global_width": np.expm1(bu) - np.expm1(bl),
            "adaptive_width": np.expm1(au) - np.expm1(al),
        }
    )
    return rows, {
        "year": year,
        "latest_training_year": int(past.YrSold.max()),
        "fit_rows": len(fit),
        "calibration_rows": len(cal),
        "test_rows": len(test),
        "fit_predicted_midpoint_cutoff_usd": float(np.expm1(cutoff)),
        "global_q_log": global_q,
        "group_calibration": {
            label: {
                "count": int(counts[i]),
                "q_log": float(local_q[i]),
                "fallback": bool(counts[i] < MIN_CAL),
            }
            for i, label in enumerate(GROUPS)
        },
        "raw_crossings": {"fit": fit_cross, "calibration": cal_cross, "test": test_cross},
        "corrected_inversions": {"global": binv, "adaptive": ainv},
    }


def stats(rows):
    result = {"n": len(rows), "pooled_fallback": int(rows.fallback.sum())}
    for method in ("global", "adaptive"):
        miss = int(rows[f"{method}_miss"].sum())
        width = rows[f"{method}_width"]
        result[method] = {
            "misses": miss,
            "coverage": 1 - miss / len(rows),
            "median_width_usd": float(width.median()),
            "over_width_cap": int((width > WIDTH_CAP).sum()),
            # Counts all observations; overlap with width cap counted once.
            "review_flag": int(
                ((width > WIDTH_CAP) | (rows.fallback if method == "adaptive" else False)).sum()
            ),
        }
    return result


def worst_rate(rows, method, groups):
    return max(float(rows.loc[rows.group == g, f"{method}_miss"].mean()) for g in groups)


def evaluate(rows):
    overall = stats(rows)
    by_group = {
        label: stats(rows[rows.group == i])
        for i, label in enumerate(GROUPS)
        if (rows.group == i).any()
    }
    eligible = [i for i in range(len(GROUPS)) if int((rows.group == i).sum()) >= MIN_EVAL]
    base, alt = (
        worst_rate(rows, m, eligible) if eligible else None for m in ("global", "adaptive")
    )
    relative = (base - alt) / base if base and alt is not None else None
    width_ratio = overall["adaptive"]["median_width_usd"] / overall["global"]["median_width_usd"]
    gates = {
        "all_groups_adequate": len(eligible) == len(GROUPS),
        "worst_miss_relative_reduction_at_least_25pct": relative is not None and relative >= 0.25,
        "overall_coverage_at_least_90pct": overall["adaptive"]["coverage"] >= 0.90,
        "median_width_no_more_than_105pct": width_ratio <= 1.05,
    }
    return {
        "overall": overall,
        "by_group": by_group,
        "eligible_groups": [GROUPS[i] for i in eligible],
        "worst_miss_rate_global": base,
        "worst_miss_rate_adaptive": alt,
        "worst_miss_relative_reduction": relative,
        "median_width_ratio": width_ratio,
        "gates": gates,
        "gate_passed": all(gates.values()),
    }


def block_bootstrap(rows, groups):
    """Paired month-block bootstrap; keep fixed groups across resamples."""
    blocks = []
    for _, block in rows.groupby(["year", "month"]):
        counts = np.bincount(block.group, minlength=len(GROUPS))
        misses = [
            np.bincount(block.group, weights=block[f"{m}_miss"], minlength=len(GROUPS))
            for m in ("global", "adaptive")
        ]
        blocks.append(np.stack([counts, *misses]))
    blocks = np.asarray(blocks)
    rng = np.random.default_rng(42)
    draws = blocks[rng.integers(len(blocks), size=(BOOTSTRAPS, len(blocks)))].sum(axis=1)
    draws = draws[(draws[:, 0, groups] > 0).all(axis=1)]
    if len(draws) == 0:
        return {"valid_draws": 0}
    overall_diff = (draws[:, 2].sum(axis=1) - draws[:, 1].sum(axis=1)) / draws[:, 0].sum(axis=1)
    rates = draws[:, 1:, groups] / draws[:, 0:1, groups]
    worst_diff = rates[:, 1].max(axis=1) - rates[:, 0].max(axis=1)
    return {
        "valid_draws": len(draws),
        "months": len(blocks),
        "overall_miss_rate_difference_95pct": np.quantile(overall_diff, [0.025, 0.975]).tolist(),
        "worst_miss_rate_difference_95pct": np.quantile(worst_diff, [0.025, 0.975]).tolist(),
    }


def replay(path: Path) -> dict:
    cfg = load_model_config()
    raw = validate_ames_full(load_ames_full(path))
    if len(raw) != 2930 or set(raw.YrSold) != set(range(2006, 2011)):
        raise ValueError("Expected full 2,930-row 2006-2010 De Cock Ames dataset")
    frames, generation = zip(*(score_year(raw, year, cfg) for year in YEARS), strict=True)
    rows = pd.concat(frames, ignore_index=True)
    result = evaluate(rows)
    eligible = [GROUPS.index(g) for g in result["eligible_groups"]]
    return {
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_rows": len(raw),
        "test_years": list(YEARS),
        "seed": cfg.global_seed,
        "versions": {
            name: version(name)
            for name in ("numpy", "pandas", "scikit-learn", "lightgbm", "pandera", "pydantic")
        },
        "generation": list(generation),
        "results": result,
        "by_year": {str(y): stats(rows[rows.year == y]) for y in YEARS},
        "bootstrap": block_bootstrap(rows, eligible) if eligible else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/raw/ames/AmesHousing.csv"))
    p.add_argument("--out", type=Path, default=Path("reports/adaptive_calibration.json"))
    args = p.parse_args()
    results = replay(args.data)
    body = json.dumps(results, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and args.out.read_text() != body:
        raise FileExistsError("Choose a new output path; existing result differs")
    args.out.write_text(body)
    print(body)


if __name__ == "__main__":
    main()
