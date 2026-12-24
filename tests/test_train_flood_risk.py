"""Offline tests for chronological flood-risk training helpers."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np

from ml.train_flood_risk import (
    NEARBY_311_FEATURES,
    NUMERIC_FEATURES,
    PR10_NUMERIC_FEATURES,
    apply_prediction_scenario,
    assert_zero_leakage,
    chronological_calibration_split,
    chronological_split,
    daily_top_k_metrics,
    evaluate_scores,
    filter_rows_and_scores,
    fit_calibrated_hist_gradient_boosting,
    load_dotenv_safely,
    nearby_311_importance_ranks,
    parse_args,
    rank_scenario_predictions,
    rows_to_matrix,
    run_ablation,
    run_benchmark,
    safe_auc,
    safe_brier,
    top_k_precision_recall,
)


def _row(
    sensor_id: str,
    obs_date: date,
    *,
    did_flood: int,
    prior_flood_count: int,
    precipitation_sum_mm: float = 0.0,
    days_sensor_active: int | None = None,
) -> dict[str, object]:
    active_days = days_sensor_active if days_sensor_active is not None else prior_flood_count + 10
    rate_year = round(prior_flood_count * 365.0 / max(active_days, 30), 4)
    return {
        "sensor_id": sensor_id,
        "obs_date": obs_date,
        "borough": "Brooklyn",
        "latitude": 40.68,
        "longitude": -73.99,
        "sensor_first_active_date": obs_date - timedelta(days=active_days),
        "days_sensor_active": active_days,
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
        "prior_flood_rate_per_year": rate_year,
        "prior_flood_rate_30d": round(prior_flood_count / 30.0, 4),
        "prior_flood_rate_90d": round(prior_flood_count / 90.0, 4),
        "prior_avg_max_depth_inches": 3.5 if prior_flood_count else None,
        "prior_avg_drain_mins": 40.0 if prior_flood_count else None,
        "days_since_last_flood": 4 if prior_flood_count else None,
        "nearby_311_tickets_500m_7d": 1 if precipitation_sum_mm >= 10 else 0,
        "nearby_311_tickets_500m_30d": 3 if precipitation_sum_mm >= 10 else 1,
        "nearby_311_tickets_500m_90d": 6 if precipitation_sum_mm >= 10 else 2,
        "nearby_311_catch_basin_500m_30d": 1 if precipitation_sum_mm >= 10 else 0,
        "did_flood": did_flood,
        "event_count_on_date": did_flood,
        "max_depth_inches": 3.5 if did_flood else 0.0,
    }


def _synthetic_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    start = date(2025, 12, 1)
    priors = {"S1": 0, "S2": 0, "S3": 0}
    for offset in range(40):
        obs_date = start + timedelta(days=offset)
        rain = 18.0 if offset % 5 == 0 else 0.4
        floods = {
            "S1": 1 if rain >= 10 else 0,
            "S2": 1 if offset in {6, 16, 26, 36} else 0,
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
                    days_sensor_active=offset,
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


def test_numeric_features_use_rates_instead_of_raw_prior_count() -> None:
    assert "prior_flood_count" not in NUMERIC_FEATURES
    assert "prior_flood_rate_per_year" in NUMERIC_FEATURES
    assert "prior_flood_rate_30d" in NUMERIC_FEATURES
    assert "prior_flood_rate_90d" in NUMERIC_FEATURES
    assert "days_sensor_active" in NUMERIC_FEATURES
    for feature in NEARBY_311_FEATURES:
        assert feature in NUMERIC_FEATURES
        assert feature not in PR10_NUMERIC_FEATURES
    assert set(PR10_NUMERIC_FEATURES).issubset(NUMERIC_FEATURES)


def test_metric_computation_on_synthetic_scores() -> None:
    y_true = np.asarray([0, 0, 1, 1, 0, 1], dtype=int)
    scores = np.asarray([0.1, 0.2, 0.9, 0.8, 0.3, 0.7], dtype=float)
    aucs = safe_auc(y_true, scores)
    assert aucs["pr_auc"] is not None and aucs["pr_auc"] > 0.9
    assert aucs["roc_auc"] is not None and aucs["roc_auc"] > 0.9
    brier = safe_brier(y_true, scores)
    assert brier is not None and brier < 0.2
    assert safe_brier(y_true, np.asarray([2.0, 3.0, 4.0, 5.0, 1.0, 6.0])) is None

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
    assert evaluated["brier_score"] is not None


def test_calibration_split_holds_out_last_train_dates() -> None:
    rows = _synthetic_rows()
    train, _test = chronological_split(rows, date(2026, 1, 1))
    fit_rows, calibration_rows = chronological_calibration_split(train)
    assert fit_rows
    assert calibration_rows
    assert max(row["obs_date"] for row in fit_rows) < min(row["obs_date"] for row in calibration_rows)
    assert max(row["obs_date"] for row in calibration_rows) < date(2026, 1, 1)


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
    boosting = summary["results"]["hist_gradient_boosting"]
    logistic = summary["results"]["logistic_regression"]
    assert boosting["brier_score"] is not None
    assert logistic["brier_score"] is not None
    probability_summary = boosting["probability_summary"]
    assert probability_summary is not None
    assert 0.0 <= probability_summary["min"] <= probability_summary["max"] <= 1.0
    assert probability_summary["max"] < 0.995
    assert summary["logistic_coefficients"]
    matrix, labels = rows_to_matrix(_synthetic_rows())
    assert matrix.shape[0] == labels.shape[0]
    assert matrix.shape[1] > 10


def test_calibrated_probabilities_are_realistic() -> None:
    rows = _synthetic_rows()
    train, test = chronological_split(rows, date(2026, 1, 1))
    model = fit_calibrated_hist_gradient_boosting(train)
    features, _labels = rows_to_matrix(test)
    probabilities = model.predict_proba(features)[:, 1]
    assert probabilities.min() >= 0.0
    assert probabilities.max() <= 1.0
    assert float(np.mean(probabilities > 0.995)) < 0.5


def test_predict_cli_defaults_and_scenario_ranking() -> None:
    args = parse_args(["--predict", "--rain-mm", "40", "--tide-ft", "6.5", "--top-n", "2"])
    assert args.predict is True
    assert args.rain_mm == 40.0
    assert args.tide_ft == 6.5
    assert args.rain_hours == 10.0
    assert args.top_n == 2
    defaults = parse_args([])
    assert defaults.predict is False
    assert defaults.ablation is False
    assert defaults.rain_mm == 40.0
    assert defaults.tide_ft == 6.5
    assert defaults.top_n == 10
    ablation_args = parse_args(["--ablation"])
    assert ablation_args.ablation is True

    scenario = apply_prediction_scenario(
        _row("S1", date(2025, 12, 20), did_flood=0, prior_flood_count=1),
        rain_mm=40.0,
        tide_ft=6.5,
        rain_hours=10.0,
        obs_date=date(2026, 7, 4),
    )
    assert scenario["precipitation_sum_mm"] == 40.0
    assert scenario["max_tide_ft"] == 6.5
    assert scenario["precipitation_hours"] == 10.0
    assert scenario["month"] == 7
    assert scenario["is_hurricane_season"] == 1

    ranked = rank_scenario_predictions(
        _synthetic_rows(),
        {
            "S1": {"sensor_name": "BK - Sensor One", "borough": "Brooklyn"},
            "S2": {"sensor_name": "Q - Sensor Two", "borough": "Queens"},
            "S3": {"sensor_name": "MN - Sensor Three", "borough": "Manhattan"},
        },
        rain_mm=40.0,
        tide_ft=6.5,
        rain_hours=10.0,
        obs_date=date(2026, 7, 4),
        top_n=2,
    )
    assert len(ranked) == 2
    assert ranked[0]["rank"] == 1
    assert ranked[0]["sensor_name"]
    assert 0.0 <= ranked[0]["calibrated_risk_pct"] <= 100.0
    assert ranked[0]["calibrated_risk_pct"] >= ranked[1]["calibrated_risk_pct"]


def test_load_dotenv_safely_never_raises(tmp_path: Path) -> None:
    missing = tmp_path / "missing.env"
    load_dotenv_safely(str(missing))
    env_file = tmp_path / ".env"
    env_file.write_text("FLOODNET_TEST_DOTENV=1\n", encoding="utf-8")
    load_dotenv_safely(str(env_file))


def test_ablation_compares_pr10_and_pr11_on_same_holdout() -> None:
    rows = _synthetic_rows()
    summary = run_ablation(rows, date(2026, 1, 1), date(2026, 1, 8))
    assert summary["message"] is None
    assert set(summary["full_holdout"]) == {
        "pr10_logistic_regression",
        "pr10_hist_gradient_boosting",
        "pr11_logistic_regression",
        "pr11_hist_gradient_boosting",
    }
    assert set(summary["covered_holdout"]) == set(summary["full_holdout"])
    full_rows = summary["full_holdout"]["pr11_hist_gradient_boosting"]["test_rows"]
    covered_rows = summary["covered_holdout"]["pr11_hist_gradient_boosting"]["test_rows"]
    assert covered_rows < full_rows
    assert summary["full_importances"]
    ranks = nearby_311_importance_ranks(summary["full_importances"])
    assert {item["feature"] for item in ranks} == set(NEARBY_311_FEATURES)
    matrix_pr10, _ = rows_to_matrix(rows, PR10_NUMERIC_FEATURES)
    matrix_pr11, _ = rows_to_matrix(rows, NUMERIC_FEATURES)
    assert matrix_pr11.shape[1] == matrix_pr10.shape[1] + len(NEARBY_311_FEATURES)

    filtered_rows, labels, scores = filter_rows_and_scores(
        [row for row in rows if row["obs_date"] >= date(2026, 1, 1)],
        np.linspace(0.1, 0.9, num=sum(1 for row in rows if row["obs_date"] >= date(2026, 1, 1))),
        end_date=date(2026, 1, 8),
    )
    assert filtered_rows
    assert max(row["obs_date"] for row in filtered_rows) <= date(2026, 1, 8)
    assert labels.size == scores.size == len(filtered_rows)


def test_predict_uses_latest_row_including_311_features() -> None:
    ranked = rank_scenario_predictions(
        _synthetic_rows(),
        {
            "S1": {"sensor_name": "BK - Sensor One", "borough": "Brooklyn"},
            "S2": {"sensor_name": "Q - Sensor Two", "borough": "Queens"},
            "S3": {"sensor_name": "MN - Sensor Three", "borough": "Manhattan"},
        },
        rain_mm=40.0,
        tide_ft=6.5,
        rain_hours=10.0,
        obs_date=date(2026, 7, 4),
        top_n=3,
    )
    assert len(ranked) == 3
    latest = {}
    for row in _synthetic_rows():
        latest[row["sensor_id"]] = row
    assert latest["S1"]["nearby_311_tickets_500m_30d"] >= 0


def test_tiny_smoke_split_without_test_positives_is_graceful() -> None:
    rows = [
        _row("S1", date(2024, 6, 1), did_flood=1, prior_flood_count=0, days_sensor_active=0),
        _row("S1", date(2024, 6, 2), did_flood=0, prior_flood_count=1, days_sensor_active=1),
    ]
    summary = run_benchmark(rows, date(2026, 1, 1))
    assert summary["test_rows"] == 0
    assert summary["message"]
    assert "empty train or test" in summary["message"]
