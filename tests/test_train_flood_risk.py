"""Offline tests for chronological flood-risk training helpers."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from ml.train_flood_risk import (
    assert_zero_leakage,
    chronological_split,
    daily_top_k_metrics,
    evaluate_scores,
    rows_to_matrix,
    run_benchmark,
    safe_auc,
    top_k_precision_recall,
)


def _row(
    sensor_id: str,
    obs_date: date,
    *,
    did_flood: int,
    prior_flood_count: int,
    precipitation_sum_mm: float = 0.0,
) -> dict[str, object]:
    return {
        "sensor_id": sensor_id,
        "obs_date": obs_date,
        "borough": "Brooklyn",
        "latitude": 40.68,
        "longitude": -73.99,
        "month": obs_date.month,
        "day_of_year": obs_date.timetuple().tm_yday,
        "is_hurricane_season": 1 if obs_date.month in range(6, 12) else 0,
        "temporary_fix_hotspot_count": 1,
        "repeat_after_close_180d_count": 2,
        "precipitation_sum_mm": precipitation_sum_mm,
        "rain_sum_mm": precipitation_sum_mm,
        "precipitation_hours": 1.0 if precipitation_sum_mm else 0.0,
        "wind_speed_10m_max": 20.0,
        "rain_3d_sum": 1.0,
        "rain_7d_sum": 2.0,
        "max_tide_ft": 5.1,
        "tide_range_ft": 4.0,
        "prior_flood_count": prior_flood_count,
        "prior_flood_count_30d": prior_flood_count,
        "prior_flood_count_90d": prior_flood_count,
        "prior_avg_max_depth_inches": 3.5 if prior_flood_count else None,
        "prior_avg_drain_mins": 40.0 if prior_flood_count else None,
        "days_since_last_flood": 4 if prior_flood_count else None,
        "did_flood": did_flood,
        "event_count_on_date": did_flood,
        "max_depth_inches": 3.5 if did_flood else 0.0,
    }


def _synthetic_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    start = date(2025, 12, 20)
    priors = {"S1": 0, "S2": 0, "S3": 0}
    for offset in range(20):
        obs_date = start + timedelta(days=offset)
        rain = 18.0 if offset % 5 == 0 else 0.4
        floods = {
            "S1": 1 if rain >= 10 else 0,
            "S2": 1 if offset in {6, 16} else 0,
            "S3": 0,
        }
        for sensor_id, did_flood in floods.items():
            rows.append(
                _row(
                    sensor_id,
                    obs_date,
                    did_flood=did_flood,
                    prior_flood_count=priors[sensor_id],
                    precipitation_sum_mm=rain,
                )
            )
            priors[sensor_id] += did_flood
    return rows


def test_chronological_split_keeps_future_rows_out_of_train() -> None:
    rows = _synthetic_rows()
    split_date = date(2026, 1, 1)
    train, test = chronological_split(rows, split_date)
    assert train
    assert test
    assert max(row["obs_date"] for row in train) < split_date
    assert min(row["obs_date"] for row in test) >= split_date
    assert all(row["obs_date"] < split_date for row in train)
    assert all(row["obs_date"] >= split_date for row in test)


def test_zero_leakage_check_on_first_sensor_day() -> None:
    rows = _synthetic_rows()
    assert_zero_leakage(rows)
    leaked = [dict(row) for row in rows]
    leaked[0]["prior_flood_count"] = 3
    try:
        assert_zero_leakage(leaked)
    except AssertionError as exc:
        assert "prior_flood_count" in str(exc)
    else:
        raise AssertionError("expected leakage assertion to fail")


def test_metric_computation_on_synthetic_scores() -> None:
    y_true = np.asarray([0, 0, 1, 1, 0, 1], dtype=int)
    scores = np.asarray([0.1, 0.2, 0.9, 0.8, 0.3, 0.7], dtype=float)
    aucs = safe_auc(y_true, scores)
    assert aucs["pr_auc"] is not None and aucs["pr_auc"] > 0.9
    assert aucs["roc_auc"] is not None and aucs["roc_auc"] > 0.9

    topk = top_k_precision_recall(y_true, scores, k=3)
    assert topk["precision_at_k"] == 1.0
    assert topk["recall_at_k"] == 1.0

    rows = [
        _row("A", date(2026, 1, 2), did_flood=1, prior_flood_count=2, precipitation_sum_mm=20),
        _row("B", date(2026, 1, 2), did_flood=0, prior_flood_count=0, precipitation_sum_mm=20),
        _row("C", date(2026, 1, 3), did_flood=0, prior_flood_count=0, precipitation_sum_mm=1),
    ]
    daily = daily_top_k_metrics(rows, np.asarray([0.9, 0.1, 0.2]), k=1, high_rain_only=True)
    assert daily["precision_at_k"] == 1.0
    assert daily["recall_at_k"] == 1.0
    evaluated = evaluate_scores(rows, np.asarray([1, 0, 0]), np.asarray([0.9, 0.1, 0.2]))
    assert evaluated["pr_auc"] is not None


def test_run_benchmark_fits_three_models_on_synthetic_split() -> None:
    summary = run_benchmark(_synthetic_rows(), date(2026, 1, 1))
    assert summary["message"] is None
    assert set(summary["results"]) == {
        "static_baseline",
        "logistic_regression",
        "hist_gradient_boosting",
    }
    for metrics in summary["results"].values():
        assert metrics["pr_auc"] is not None
        assert metrics["roc_auc"] is not None
    assert summary["logistic_coefficients"]
    matrix, labels = rows_to_matrix(_synthetic_rows())
    assert matrix.shape[0] == labels.shape[0]
    assert matrix.shape[1] > 10


def test_tiny_smoke_split_without_test_positives_is_graceful() -> None:
    rows = [
        _row("S1", date(2024, 6, 1), did_flood=1, prior_flood_count=0),
        _row("S1", date(2024, 6, 2), did_flood=0, prior_flood_count=1),
    ]
    summary = run_benchmark(rows, date(2026, 1, 1))
    assert summary["test_rows"] == 0
    assert summary["message"]
    assert "empty train or test" in summary["message"]
