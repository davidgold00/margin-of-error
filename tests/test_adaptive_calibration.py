"""Guards for the new endpoint; no housing data or trained artifacts required."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from margin_of_error.models import adaptive_calibration as ac


def test_group_boundaries_are_ex_ante():
    np.testing.assert_array_equal(
        ac.membership(np.array([1, 1, 2, 2]), np.array([39, 40, 39, 40]), 2),
        [0, 1, 2, 3],
    )
    with pytest.raises(ValueError):
        ac.membership(np.array([1, np.nan]), np.array([30, 50]), 2)


def test_sparse_groups_fall_back_to_global():
    scores = np.arange(99, dtype=float)
    group = np.repeat([0, 1, 2], [40, 39, 20])
    global_q, local, counts = ac.corrections(scores, group)
    assert counts.tolist() == [40, 39, 20, 0]
    assert local[0] == 36  # rank ceil(0.9 * 41) = 37
    assert np.all(local[1:] == global_q)


def test_intervals_never_invert():
    low, high, crossed = ac.ordered_arms([2, 4], [1, 5])
    assert crossed == 1
    lo, hi, inverted = ac.interval(low, high, -1.0)
    assert inverted == 2
    np.testing.assert_array_equal(lo, hi)
    np.testing.assert_array_equal(lo, [1.5, 4.5])


def test_gate_counts_all_rows_and_fails_below_nominal():
    row = pd.DataFrame(
        {
            "group": np.repeat(range(4), 50),
            "fallback": [False] * 199 + [True],
            "global_miss": np.tile(np.arange(50) < 10, 4),
            "adaptive_miss": np.tile(np.arange(50) < 6, 4),
            "global_width": 50000.0,
            "adaptive_width": 51000.0,
        }
    )
    result = ac.evaluate(row)
    assert result["overall"]["n"] == 200
    assert result["overall"]["adaptive"]["review_flag"] == 1
    assert result["gates"]["worst_miss_relative_reduction_at_least_25pct"]
    assert not result["gates"]["overall_coverage_at_least_90pct"]
    assert not result["gate_passed"]
    assert not ac.evaluate(row[row.group != 3])["gates"]["all_groups_adequate"]


def test_temporal_fit_and_target_mutation(monkeypatch):
    # Fake quantile model asserts no sale-price input and records fit/cal/test dates.
    fitted = []

    class Arm:
        def __init__(self, quantile):
            self.quantile = quantile

        def fit(self, features, target):
            assert "SalePrice" not in features
            fitted.append((set(features.YrSold), set(features.index)))
            assert features.YrSold.max() < 2009
            return self

        def predict(self, features):
            assert "SalePrice" not in features
            return np.log1p(100_000 + 10 * features.YearBuilt.to_numpy()) + self.quantile - 0.5

    monkeypatch.setattr(ac, "build_quantile_pipeline", lambda _, q, cfg, seed: Arm(q))
    df = pd.DataFrame(
        {
            "YrSold": [2008] * 400 + [2009] * 100 + [2010] * 10,
            "MoSold": [1] * 510,
            "YearBuilt": np.tile([1960, 1980], 255),
            "SalePrice": np.tile([115000, 125000], 255),
        }
    )
    cfg = SimpleNamespace(
        backtest=SimpleNamespace(warmup_min_train_rows=100, calibration_fraction=0.2),
        features=SimpleNamespace(drop=[]),
        global_seed=42,
    )
    a, metadata_a = ac.score_year(df, 2009, cfg)
    modified = df.copy()
    modified.loc[modified.YrSold >= 2009, "SalePrice"] = 999999
    b, metadata_b = ac.score_year(modified, 2009, cfg)
    assert metadata_a == metadata_b
    assert metadata_a["latest_training_year"] == 2008
    assert metadata_a["fit_rows"] == 320 and metadata_a["calibration_rows"] == 80
    assert fitted[0] == fitted[1] == fitted[2] == fitted[3]
    pd.testing.assert_frame_equal(
        a.drop(columns=["global_miss", "adaptive_miss"]),
        b.drop(columns=["global_miss", "adaptive_miss"]),
    )
    assert not a.global_miss.equals(b.global_miss)


def test_bootstrap_identical_policies_have_zero_paired_difference():
    rows = pd.DataFrame(
        {
            "year": [2009] * 8,
            "month": [1] * 4 + [2] * 4,
            "group": list(range(4)) * 2,
            "global_miss": [1, 0, 1, 0] * 2,
            "adaptive_miss": [1, 0, 1, 0] * 2,
        }
    )
    got = ac.block_bootstrap(rows, [0, 1, 2, 3])
    assert got["valid_draws"] == ac.BOOTSTRAPS
    assert got["overall_miss_rate_difference_95pct"] == [0.0, 0.0]
    assert got["worst_miss_rate_difference_95pct"] == [0.0, 0.0]


def test_bootstrap_worst_group_compares_each_policy_maximum():
    rows = pd.DataFrame(
        {
            "year": [2009] * 8,
            "month": [1] * 4 + [2] * 4,
            "group": list(range(4)) * 2,
            "global_miss": [1, 0, 0, 0] * 2,
            "adaptive_miss": [0, 1, 0, 0] * 2,
        }
    )
    got = ac.block_bootstrap(rows, [0, 1, 2, 3])
    assert got["overall_miss_rate_difference_95pct"] == [0.0, 0.0]
    assert got["worst_miss_rate_difference_95pct"] == [0.0, 0.0]
    rows["adaptive_miss"] = 0
    got = ac.block_bootstrap(rows, [0, 1, 2, 3])
    assert got["overall_miss_rate_difference_95pct"] == [-0.25, -0.25]
    assert got["worst_miss_rate_difference_95pct"] == [-1.0, -1.0]
