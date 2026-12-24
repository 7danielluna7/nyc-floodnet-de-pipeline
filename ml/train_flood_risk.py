"""Chronological flood-risk training, calibration, and scenario prediction.

Reads ``marts.mart_ml_flood_features``, splits strictly on ``obs_date``, and
compares a static prior-flood baseline, balanced logistic regression, and
calibrated histogram gradient boosting on the held-out future window.

``--predict`` fits the calibrated booster on all available rows and ranks
sensors for a same-day rain/tide scenario.
"""

from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ingestion.socrata_extract import load_database_config
from ingestion.weather_tides_extract import parse_iso_date

LOGGER = logging.getLogger("ml.train_flood_risk")

DEFAULT_SPLIT_DATE = date(2026, 1, 1)
TOP_K = 20
HIGH_RAIN_MM = 10.0
DEFAULT_RAIN_MM = 40.0
DEFAULT_TIDE_FT = 6.5
DEFAULT_RAIN_HOURS = 10.0
DEFAULT_TOP_N = 10
CALIBRATION_FRACTION = 0.2
MIN_ISOTONIC_CALIBRATION_ROWS = 50
BOROUGHS = (
    "Brooklyn",
    "Queens",
    "Manhattan",
    "Bronx",
    "Staten Island",
    "Unknown",
)

PR10_NUMERIC_FEATURES = (
    "latitude",
    "longitude",
    "month",
    "day_of_year",
    "is_hurricane_season",
    "temporary_fix_hotspot_count",
    "repeat_after_close_180d_count",
    "precipitation_sum_mm",
    "rain_sum_mm",
    "precipitation_hours",
    "wind_speed_10m_max",
    "rain_3d_sum",
    "rain_7d_sum",
    "max_tide_ft",
    "tide_range_ft",
    "days_sensor_active",
    "prior_flood_rate_per_year",
    "prior_flood_rate_30d",
    "prior_flood_rate_90d",
    "prior_flood_count_30d",
    "prior_flood_count_90d",
    "prior_avg_max_depth_inches",
    "prior_avg_drain_mins",
    "days_since_last_flood",
)

NEARBY_311_FEATURES = (
    "nearby_311_tickets_500m_7d",
    "nearby_311_tickets_500m_30d",
    "nearby_311_tickets_500m_90d",
    "nearby_311_catch_basin_500m_30d",
)

NUMERIC_FEATURES = PR10_NUMERIC_FEATURES + NEARBY_311_FEATURES

FEATURE_QUERY = """
SELECT
    sensor_id,
    obs_date,
    borough,
    latitude,
    longitude,
    sensor_first_active_date,
    days_sensor_active,
    month,
    day_of_year,
    is_hurricane_season,
    temporary_fix_hotspot_count,
    repeat_after_close_180d_count,
    precipitation_sum_mm,
    rain_sum_mm,
    precipitation_hours,
    wind_speed_10m_max,
    rain_3d_sum,
    rain_7d_sum,
    max_tide_ft,
    tide_range_ft,
    prior_flood_count,
    prior_flood_count_30d,
    prior_flood_count_90d,
    prior_flood_rate_per_year,
    prior_flood_rate_30d,
    prior_flood_rate_90d,
    prior_avg_max_depth_inches,
    prior_avg_drain_mins,
    days_since_last_flood,
    nearby_311_tickets_500m_7d,
    nearby_311_tickets_500m_30d,
    nearby_311_tickets_500m_90d,
    nearby_311_catch_basin_500m_30d,
    did_flood
FROM marts.mart_ml_flood_features
ORDER BY obs_date, sensor_id
"""

MAX_311_DATE_QUERY = """
SELECT MAX(created_date)::DATE AS max_created_date
FROM raw.nyc311_drainage_requests
"""

SENSOR_NAME_QUERY = """
SELECT sensor_id, sensor_name, borough
FROM marts.dim_sensor
"""


class CalibratedBoostingModel:
    """Unweighted HistGradientBoosting plus a chronological probability calibrator."""

    def __init__(
        self,
        base_model: HistGradientBoostingClassifier,
        calibrator: Any | None,
        method: str | None,
    ) -> None:
        self.base_model = base_model
        self.calibrator = calibrator
        self.method = method

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        raw = self.base_model.predict_proba(features)[:, 1]
        if self.calibrator is None or self.method is None:
            positive = raw
        elif self.method == "isotonic":
            positive = self.calibrator.predict(raw)
        else:
            positive = self.calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
        positive = np.clip(np.asarray(positive, dtype=float), 0.0, 1.0)
        return np.column_stack([1.0 - positive, positive])

    def fit(self, features: np.ndarray, labels: np.ndarray) -> CalibratedBoostingModel:
        return self


def configure_logging() -> None:
    if LOGGER.handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def load_dotenv_safely(dotenv_path: str = ".env") -> None:
    """Load ``.env`` when it is a real file; never fail from stdin or missing paths."""
    try:
        path = Path(dotenv_path)
        if path.is_file():
            load_dotenv(dotenv_path=str(path))
            return
        load_dotenv(dotenv_path)
    except (OSError, ValueError, AssertionError) as exc:
        LOGGER.warning("dotenv_load_skipped path=%s error=%s", dotenv_path, exc)


def as_date(value: Any) -> date:
    parsed = parse_iso_date(value)
    if parsed is None:
        raise ValueError(f"invalid obs_date {value!r}")
    return parsed


def chronological_split(
    rows: Sequence[Mapping[str, Any]],
    split_date: date,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Split rows with train strictly before ``split_date`` and test on/after."""
    train: list[Mapping[str, Any]] = []
    test: list[Mapping[str, Any]] = []
    for row in rows:
        obs_date = as_date(row["obs_date"])
        if obs_date < split_date:
            train.append(row)
        else:
            test.append(row)
    return train, test


def chronological_calibration_split(
    rows: Sequence[Mapping[str, Any]],
    calibration_fraction: float = CALIBRATION_FRACTION,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Hold out the last chronological slice of ``rows`` for calibration only."""
    if not rows:
        return [], []
    unique_dates = sorted({as_date(row["obs_date"]) for row in rows})
    if len(unique_dates) < 5:
        return list(rows), []
    cut_index = max(1, int(len(unique_dates) * (1.0 - calibration_fraction)))
    if cut_index >= len(unique_dates):
        cut_index = len(unique_dates) - 1
    cutoff = unique_dates[cut_index]
    fit_rows = [row for row in rows if as_date(row["obs_date"]) < cutoff]
    calibration_rows = [row for row in rows if as_date(row["obs_date"]) >= cutoff]
    if not fit_rows or not calibration_rows:
        return list(rows), []
    return fit_rows, calibration_rows


def assert_zero_leakage(rows: Sequence[Mapping[str, Any]]) -> None:
    """Fail if any sensor's first observed day already has prior floods."""
    first_dates: dict[str, date] = {}
    for row in rows:
        sensor_id = str(row["sensor_id"])
        obs_date = as_date(row["obs_date"])
        current = first_dates.get(sensor_id)
        if current is None or obs_date < current:
            first_dates[sensor_id] = obs_date
    for row in rows:
        sensor_id = str(row["sensor_id"])
        if as_date(row["obs_date"]) != first_dates[sensor_id]:
            continue
        prior = int(row.get("prior_flood_count") or 0)
        if prior != 0:
            raise AssertionError(
                f"leakage: sensor {sensor_id} first obs_date has prior_flood_count={prior}"
            )
        rate = float(row.get("prior_flood_rate_per_year") or 0)
        if rate != 0:
            raise AssertionError(
                f"leakage: sensor {sensor_id} first obs_date has prior_flood_rate_per_year={rate}"
            )


def _to_float(value: Any) -> float:
    if value is None:
        return np.nan
    return float(value)


def feature_names(numeric_features: Sequence[str] = NUMERIC_FEATURES) -> list[str]:
    names = list(numeric_features)
    names.extend(f"borough_{borough.replace(' ', '_').lower()}" for borough in BOROUGHS)
    return names


def rows_to_matrix(
    rows: Sequence[Mapping[str, Any]],
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[int] = []
    for row in rows:
        values = [_to_float(row.get(name)) for name in numeric_features]
        borough = str(row.get("borough") or "Unknown")
        values.extend(1.0 if borough == candidate else 0.0 for candidate in BOROUGHS)
        features.append(values)
        labels.append(int(row.get("did_flood") or 0))
    if not features:
        return np.empty((0, len(feature_names(numeric_features)))), np.empty((0,), dtype=int)
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=int)


def safe_auc(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    positives = int(np.sum(y_true == 1))
    negatives = int(np.sum(y_true == 0))
    result: dict[str, float | None] = {"pr_auc": None, "roc_auc": None}
    if positives == 0:
        return result
    result["pr_auc"] = float(average_precision_score(y_true, scores))
    if negatives > 0:
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
    return result


def safe_brier(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """Brier score is defined only for probability forecasts in ``[0, 1]``."""
    if y_true.size == 0 or scores.size == 0:
        return None
    if float(np.nanmin(scores)) < 0.0 or float(np.nanmax(scores)) > 1.0:
        return None
    return float(brier_score_loss(y_true, scores))


def top_k_precision_recall(
    y_true: np.ndarray,
    scores: np.ndarray,
    k: int = TOP_K,
) -> dict[str, float | None]:
    if y_true.size == 0:
        return {"precision_at_k": None, "recall_at_k": None, "k": float(k)}
    k_eff = min(k, int(y_true.size))
    order = np.argsort(-scores, kind="mergesort")[:k_eff]
    hits = float(np.sum(y_true[order] == 1))
    positives = float(np.sum(y_true == 1))
    precision = hits / float(k_eff) if k_eff else None
    recall = hits / positives if positives else None
    return {"precision_at_k": precision, "recall_at_k": recall, "k": float(k_eff)}


def daily_top_k_metrics(
    rows: Sequence[Mapping[str, Any]],
    scores: np.ndarray,
    *,
    k: int = TOP_K,
    high_rain_only: bool = False,
    high_rain_mm: float = HIGH_RAIN_MM,
) -> dict[str, float | None]:
    grouped: dict[date, list[tuple[int, float]]] = {}
    for row, score in zip(rows, scores, strict=True):
        precip = row.get("precipitation_sum_mm")
        if high_rain_only and (precip is None or float(precip) < high_rain_mm):
            continue
        grouped.setdefault(as_date(row["obs_date"]), []).append(
            (int(row.get("did_flood") or 0), float(score))
        )

    precisions: list[float] = []
    recalls: list[float] = []
    evaluated_days = 0
    for day_rows in grouped.values():
        labels = np.asarray([item[0] for item in day_rows], dtype=int)
        day_scores = np.asarray([item[1] for item in day_rows], dtype=float)
        metrics = top_k_precision_recall(labels, day_scores, k=k)
        if metrics["precision_at_k"] is None:
            continue
        evaluated_days += 1
        precisions.append(float(metrics["precision_at_k"]))
        if metrics["recall_at_k"] is not None:
            recalls.append(float(metrics["recall_at_k"]))
    return {
        "precision_at_k": float(np.mean(precisions)) if precisions else None,
        "recall_at_k": float(np.mean(recalls)) if recalls else None,
        "days": float(evaluated_days),
    }


def evaluate_scores(
    test_rows: Sequence[Mapping[str, Any]],
    y_test: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    aucs = safe_auc(y_test, scores)
    overall = top_k_precision_recall(y_test, scores, k=TOP_K)
    daily = daily_top_k_metrics(test_rows, scores, k=TOP_K, high_rain_only=False)
    high_rain = daily_top_k_metrics(test_rows, scores, k=TOP_K, high_rain_only=True)
    probability_summary = None
    if scores.size and float(np.nanmin(scores)) >= 0.0 and float(np.nanmax(scores)) <= 1.0:
        probability_summary = {
            "min": float(np.min(scores)),
            "median": float(np.median(scores)),
            "max": float(np.max(scores)),
            "mean": float(np.mean(scores)),
        }
    return {
        "pr_auc": aucs["pr_auc"],
        "roc_auc": aucs["roc_auc"],
        "brier_score": safe_brier(y_test, scores),
        "precision_at_20": overall["precision_at_k"],
        "recall_at_20": overall["recall_at_k"],
        "daily_precision_at_20": daily["precision_at_k"],
        "daily_recall_at_20": daily["recall_at_k"],
        "high_rain_daily_precision_at_20": high_rain["precision_at_k"],
        "high_rain_daily_recall_at_20": high_rain["recall_at_k"],
        "high_rain_days": high_rain["days"],
        "probability_summary": probability_summary,
    }


def fit_logistic(x_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def fit_hist_gradient_boosting(
    x_train: np.ndarray,
    y_train: np.ndarray,
) -> HistGradientBoostingClassifier:
    """Fit an unweighted booster so raw scores stay closer to observed frequencies."""
    model = HistGradientBoostingClassifier(
        max_depth=5,
        learning_rate=0.05,
        max_iter=200,
        random_state=42,
    )
    model.fit(x_train, y_train)
    return model


def _labels_have_both_classes(labels: np.ndarray) -> bool:
    return labels.size > 0 and len(np.unique(labels)) == 2


def fit_calibrated_hist_gradient_boosting(
    train_rows: Sequence[Mapping[str, Any]],
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
) -> CalibratedBoostingModel:
    """Fit HGB on the earlier train slice and calibrate on the last train slice.

    Calibration never sees the held-out test window, so there is zero future leakage.
    """
    fit_rows, calibration_rows = chronological_calibration_split(train_rows)
    x_fit, y_fit = rows_to_matrix(fit_rows, numeric_features)
    if not _labels_have_both_classes(y_fit):
        x_all, y_all = rows_to_matrix(train_rows, numeric_features)
        base = fit_hist_gradient_boosting(x_all, y_all)
        return CalibratedBoostingModel(base, None, None)

    base = fit_hist_gradient_boosting(x_fit, y_fit)
    if not calibration_rows:
        return CalibratedBoostingModel(base, None, None)

    x_cal, y_cal = rows_to_matrix(calibration_rows, numeric_features)
    if not _labels_have_both_classes(y_cal):
        return CalibratedBoostingModel(base, None, None)

    raw_cal = base.predict_proba(x_cal)[:, 1]
    if len(calibration_rows) >= MIN_ISOTONIC_CALIBRATION_ROWS:
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(raw_cal, y_cal)
        return CalibratedBoostingModel(base, calibrator, "isotonic")

    calibrator = LogisticRegression(max_iter=1000)
    calibrator.fit(raw_cal.reshape(-1, 1), y_cal)
    return CalibratedBoostingModel(base, calibrator, "sigmoid")


def logistic_top_coefficients(
    model: Pipeline,
    top_n: int = 10,
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
) -> list[tuple[str, float]]:
    coefs = model.named_steps["clf"].coef_[0]
    names = feature_names(numeric_features)
    ranked = sorted(zip(names, coefs, strict=True), key=lambda item: abs(item[1]), reverse=True)
    return [(name, float(weight)) for name, weight in ranked[:top_n]]


def boosting_top_importances(
    model: CalibratedBoostingModel | HistGradientBoostingClassifier,
    x_test: np.ndarray,
    y_test: np.ndarray,
    top_n: int | None = 10,
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
) -> list[tuple[str, float]]:
    if x_test.shape[0] == 0 or len(np.unique(y_test)) < 2:
        return []
    estimator = model.base_model if isinstance(model, CalibratedBoostingModel) else model
    sample_size = min(4000, x_test.shape[0])
    rng = np.random.default_rng(42)
    index = rng.choice(x_test.shape[0], size=sample_size, replace=False)
    result = permutation_importance(
        estimator,
        x_test[index],
        y_test[index],
        n_repeats=5,
        random_state=42,
        scoring="average_precision",
    )
    names = feature_names(numeric_features)
    ranked = sorted(
        zip(names, result.importances_mean, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )
    ranked_pairs = [(name, float(weight)) for name, weight in ranked]
    if top_n is None:
        return ranked_pairs
    return ranked_pairs[:top_n]


def format_metric(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def print_benchmark_table(results: Mapping[str, Mapping[str, Any]]) -> None:
    headers = (
        "model",
        "PR-AUC",
        "ROC-AUC",
        "Brier",
        "P@20",
        "R@20",
        "daily_P@20",
        "daily_R@20",
        "rain_P@20",
        "rain_R@20",
    )
    print(" | ".join(f"{header:>12}" for header in headers))
    print("-" * 139)
    for name, metrics in results.items():
        row = (
            name,
            format_metric(metrics.get("pr_auc")),
            format_metric(metrics.get("roc_auc")),
            format_metric(metrics.get("brier_score")),
            format_metric(metrics.get("precision_at_20")),
            format_metric(metrics.get("recall_at_20")),
            format_metric(metrics.get("daily_precision_at_20")),
            format_metric(metrics.get("daily_recall_at_20")),
            format_metric(metrics.get("high_rain_daily_precision_at_20")),
            format_metric(metrics.get("high_rain_daily_recall_at_20")),
        )
        print(" | ".join(f"{cell:>12}" for cell in row))


def connect_warehouse() -> psycopg.Connection[Any]:
    config = load_database_config()
    return psycopg.connect(
        host=config.host,
        port=config.port,
        user=config.user,
        password=config.password,
        dbname=config.dbname,
        row_factory=dict_row,
    )


def load_max_311_created_date(conn: psycopg.Connection[Any] | None = None) -> date | None:
    owns_conn = conn is None
    if conn is None:
        conn = connect_warehouse()
    try:
        with conn.cursor() as cur:
            cur.execute(MAX_311_DATE_QUERY)
            row = cur.fetchone()
    except Exception as exc:
        LOGGER.warning("max_311_created_date_unavailable error=%s", exc)
        return None
    finally:
        if owns_conn:
            conn.close()
    if not row:
        return None
    value = row["max_created_date"] if isinstance(row, Mapping) else row[0]
    if value is None:
        return None
    return as_date(value)


def filter_rows_and_scores(
    rows: Sequence[Mapping[str, Any]],
    scores: np.ndarray,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> tuple[list[Mapping[str, Any]], np.ndarray, np.ndarray]:
    kept_rows: list[Mapping[str, Any]] = []
    kept_scores: list[float] = []
    kept_labels: list[int] = []
    for row, score in zip(rows, scores, strict=True):
        obs_date = as_date(row["obs_date"])
        if start_date is not None and obs_date < start_date:
            continue
        if end_date is not None and obs_date > end_date:
            continue
        kept_rows.append(row)
        kept_scores.append(float(score))
        kept_labels.append(int(row.get("did_flood") or 0))
    return (
        kept_rows,
        np.asarray(kept_labels, dtype=int),
        np.asarray(kept_scores, dtype=float),
    )


def fit_feature_set_models(
    train_rows: Sequence[Mapping[str, Any]],
    numeric_features: Sequence[str],
) -> tuple[Pipeline, CalibratedBoostingModel]:
    x_train, y_train = rows_to_matrix(train_rows, numeric_features)
    logistic = fit_logistic(x_train, y_train)
    boosting = fit_calibrated_hist_gradient_boosting(train_rows, numeric_features)
    return logistic, boosting


def score_feature_set(
    model: Pipeline | CalibratedBoostingModel,
    test_rows: Sequence[Mapping[str, Any]],
    numeric_features: Sequence[str],
) -> np.ndarray:
    x_test, _y_test = rows_to_matrix(test_rows, numeric_features)
    return model.predict_proba(x_test)[:, 1]


def evaluate_holdout(
    test_rows: Sequence[Mapping[str, Any]],
    scores: np.ndarray,
    *,
    end_date: date | None = None,
) -> dict[str, Any]:
    filtered_rows, y_true, filtered_scores = filter_rows_and_scores(
        test_rows,
        scores,
        end_date=end_date,
    )
    metrics = evaluate_scores(filtered_rows, y_true, filtered_scores)
    metrics["test_rows"] = len(filtered_rows)
    metrics["test_positives"] = int(np.sum(y_true == 1)) if y_true.size else 0
    if filtered_rows:
        metrics["min_obs_date"] = min(as_date(row["obs_date"]) for row in filtered_rows).isoformat()
        metrics["max_obs_date"] = max(as_date(row["obs_date"]) for row in filtered_rows).isoformat()
    else:
        metrics["min_obs_date"] = None
        metrics["max_obs_date"] = None
    return metrics


def nearby_311_importance_ranks(
    importances: Sequence[tuple[str, float]],
) -> list[dict[str, Any]]:
    ranks: list[dict[str, Any]] = []
    lookup = {name: index for index, (name, _weight) in enumerate(importances, start=1)}
    weights = {name: weight for name, weight in importances}
    for name in NEARBY_311_FEATURES:
        ranks.append(
            {
                "feature": name,
                "rank": lookup.get(name),
                "importance": weights.get(name),
                "feature_count": len(importances),
            }
        )
    return ranks


def run_ablation(
    rows: Sequence[Mapping[str, Any]],
    split_date: date,
    max_311_date: date | None,
) -> dict[str, Any]:
    """Compare PR #10 features against PR #11 311 features on the same holdout."""
    train_rows, test_rows = chronological_split(rows, split_date)
    summary: dict[str, Any] = {
        "split_date": split_date.isoformat(),
        "max_311_created_date": max_311_date.isoformat() if max_311_date else None,
        "train_rows": len(train_rows),
        "full_holdout": {},
        "covered_holdout": {},
        "full_importances": [],
        "covered_importances": [],
        "nearby_311_ranks_full": [],
        "nearby_311_ranks_covered": [],
        "message": None,
    }
    if not train_rows or not test_rows:
        summary["message"] = "Ablation skipped because the chronological split is empty."
        return summary
    y_train = np.asarray([int(row.get("did_flood") or 0) for row in train_rows], dtype=int)
    y_test = np.asarray([int(row.get("did_flood") or 0) for row in test_rows], dtype=int)
    if int(np.sum(y_train == 1)) == 0 or int(np.sum(y_test == 1)) == 0:
        summary["message"] = "Ablation skipped because train or test has no positive labels."
        return summary

    pr10_logistic, pr10_boosting = fit_feature_set_models(train_rows, PR10_NUMERIC_FEATURES)
    pr11_logistic, pr11_boosting = fit_feature_set_models(train_rows, NUMERIC_FEATURES)
    scored = {
        "pr10_logistic_regression": score_feature_set(
            pr10_logistic, test_rows, PR10_NUMERIC_FEATURES
        ),
        "pr10_hist_gradient_boosting": score_feature_set(
            pr10_boosting, test_rows, PR10_NUMERIC_FEATURES
        ),
        "pr11_logistic_regression": score_feature_set(
            pr11_logistic, test_rows, NUMERIC_FEATURES
        ),
        "pr11_hist_gradient_boosting": score_feature_set(
            pr11_boosting, test_rows, NUMERIC_FEATURES
        ),
    }
    summary["full_holdout"] = {
        name: evaluate_holdout(test_rows, scores) for name, scores in scored.items()
    }
    if max_311_date is not None:
        summary["covered_holdout"] = {
            name: evaluate_holdout(test_rows, scores, end_date=max_311_date)
            for name, scores in scored.items()
        }
        covered_rows, covered_y, _covered_scores = filter_rows_and_scores(
            test_rows,
            scored["pr11_hist_gradient_boosting"],
            end_date=max_311_date,
        )
        x_covered, _ = rows_to_matrix(covered_rows, NUMERIC_FEATURES)
        summary["covered_importances"] = boosting_top_importances(
            pr11_boosting,
            x_covered,
            covered_y,
            top_n=None,
            numeric_features=NUMERIC_FEATURES,
        )
        summary["nearby_311_ranks_covered"] = nearby_311_importance_ranks(
            summary["covered_importances"]
        )

    x_test, y_test_matrix = rows_to_matrix(test_rows, NUMERIC_FEATURES)
    summary["full_importances"] = boosting_top_importances(
        pr11_boosting,
        x_test,
        y_test_matrix,
        top_n=None,
        numeric_features=NUMERIC_FEATURES,
    )
    summary["nearby_311_ranks_full"] = nearby_311_importance_ranks(summary["full_importances"])
    return summary


def print_ablation_table(title: str, results: Mapping[str, Mapping[str, Any]]) -> None:
    print(title)
    headers = (
        "model",
        "PR-AUC",
        "ROC-AUC",
        "Brier",
        "P@20",
        "rain_R@20",
        "test_rows",
        "positives",
    )
    print(" | ".join(f"{header:>28}" if header == "model" else f"{header:>10}" for header in headers))
    print("-" * 120)
    for name, metrics in results.items():
        row = (
            f"{name:>28}",
            f"{format_metric(metrics.get('pr_auc')):>10}",
            f"{format_metric(metrics.get('roc_auc')):>10}",
            f"{format_metric(metrics.get('brier_score')):>10}",
            f"{format_metric(metrics.get('precision_at_20')):>10}",
            f"{format_metric(metrics.get('high_rain_daily_recall_at_20')):>10}",
            f"{str(metrics.get('test_rows', 'n/a')):>10}",
            f"{str(metrics.get('test_positives', 'n/a')):>10}",
        )
        print(" | ".join(row))


def print_importance_ranks(
    title: str,
    importances: Sequence[tuple[str, float]],
    nearby_ranks: Sequence[Mapping[str, Any]],
) -> None:
    if not importances:
        return
    print(title)
    for index, (name, weight) in enumerate(importances, start=1):
        marker = "  <--- nearby_311" if name in NEARBY_311_FEATURES else ""
        print(f"  {index:>2}. {name}: {weight:.6f}{marker}")
    print("nearby_311_feature_ranks")
    for item in nearby_ranks:
        rank = item.get("rank")
        importance = item.get("importance")
        importance_text = "n/a" if importance is None else f"{float(importance):.6f}"
        print(
            f"  {item['feature']}: rank={rank}/{item['feature_count']} importance={importance_text}"
        )


def load_feature_rows(conn: psycopg.Connection[Any] | None = None) -> list[dict[str, Any]]:
    owns_conn = conn is None
    if conn is None:
        conn = connect_warehouse()
    try:
        with conn.cursor() as cur:
            cur.execute(FEATURE_QUERY)
            return list(cur.fetchall())
    finally:
        if owns_conn:
            conn.close()


def load_sensor_names(conn: psycopg.Connection[Any] | None = None) -> dict[str, dict[str, Any]]:
    owns_conn = conn is None
    if conn is None:
        conn = connect_warehouse()
    try:
        with conn.cursor() as cur:
            cur.execute(SENSOR_NAME_QUERY)
            rows = list(cur.fetchall())
    finally:
        if owns_conn:
            conn.close()
    return {str(row["sensor_id"]): dict(row) for row in rows}


def latest_sensor_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        sensor_id = str(row["sensor_id"])
        current = latest.get(sensor_id)
        if current is None or as_date(row["obs_date"]) >= as_date(current["obs_date"]):
            latest[sensor_id] = dict(row)
    return [latest[sensor_id] for sensor_id in sorted(latest)]


def apply_prediction_scenario(
    row: Mapping[str, Any],
    *,
    rain_mm: float,
    tide_ft: float,
    rain_hours: float,
    obs_date: date,
) -> dict[str, Any]:
    scenario = dict(row)
    scenario["obs_date"] = obs_date
    scenario["precipitation_sum_mm"] = rain_mm
    scenario["rain_sum_mm"] = rain_mm
    scenario["precipitation_hours"] = rain_hours
    scenario["max_tide_ft"] = tide_ft
    scenario["month"] = obs_date.month
    scenario["day_of_year"] = obs_date.timetuple().tm_yday
    scenario["is_hurricane_season"] = 1 if obs_date.month in range(6, 12) else 0
    return scenario


def rank_scenario_predictions(
    rows: Sequence[Mapping[str, Any]],
    sensor_lookup: Mapping[str, Mapping[str, Any]],
    *,
    rain_mm: float,
    tide_ft: float,
    rain_hours: float,
    obs_date: date,
    top_n: int,
) -> list[dict[str, Any]]:
    if not rows:
        return []
    model = fit_calibrated_hist_gradient_boosting(rows)
    latest_rows = latest_sensor_rows(rows)
    scenario_rows = [
        apply_prediction_scenario(
            row,
            rain_mm=rain_mm,
            tide_ft=tide_ft,
            rain_hours=rain_hours,
            obs_date=obs_date,
        )
        for row in latest_rows
    ]
    features, _labels = rows_to_matrix(scenario_rows)
    probabilities = model.predict_proba(features)[:, 1]
    ranked: list[dict[str, Any]] = []
    for row, probability in zip(scenario_rows, probabilities, strict=True):
        sensor_id = str(row["sensor_id"])
        lookup = sensor_lookup.get(sensor_id, {})
        ranked.append(
            {
                "sensor_id": sensor_id,
                "sensor_name": lookup.get("sensor_name") or sensor_id,
                "borough": lookup.get("borough") or row.get("borough") or "Unknown",
                "calibrated_risk_pct": float(probability) * 100.0,
                "days_sensor_active": int(row.get("days_sensor_active") or 0),
                "prior_flood_rate_per_year": float(row.get("prior_flood_rate_per_year") or 0.0),
            }
        )
    ranked.sort(
        key=lambda item: (
            -item["calibrated_risk_pct"],
            -item["prior_flood_rate_per_year"],
            str(item["sensor_name"]),
        )
    )
    top = ranked[: max(top_n, 0)]
    for index, item in enumerate(top, start=1):
        item["rank"] = index
    return top


def print_prediction_table(rows: Sequence[Mapping[str, Any]]) -> None:
    headers = (
        "rank",
        "sensor_name",
        "borough",
        "calibrated_risk_pct",
        "days_sensor_active",
        "prior_flood_rate_per_year",
    )
    print(" | ".join(headers))
    print("-" * 110)
    for row in rows:
        print(
            " | ".join(
                [
                    str(row["rank"]),
                    str(row["sensor_name"]),
                    str(row["borough"]),
                    f"{float(row['calibrated_risk_pct']):.2f}",
                    str(row["days_sensor_active"]),
                    f"{float(row['prior_flood_rate_per_year']):.4f}",
                ]
            )
        )


def run_benchmark(
    rows: Sequence[Mapping[str, Any]],
    split_date: date,
) -> dict[str, Any]:
    assert_zero_leakage(rows)
    train_rows, test_rows = chronological_split(rows, split_date)
    x_train, y_train = rows_to_matrix(train_rows)
    x_test, y_test = rows_to_matrix(test_rows)

    summary: dict[str, Any] = {
        "split_date": split_date.isoformat(),
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "train_positives": int(np.sum(y_train == 1)) if y_train.size else 0,
        "test_positives": int(np.sum(y_test == 1)) if y_test.size else 0,
        "results": {},
        "logistic_coefficients": [],
        "boosting_importances": [],
        "message": None,
    }

    if not train_rows or not test_rows:
        summary["message"] = (
            "Chronological split produced an empty train or test set. "
            "This is expected for a tiny CI smoke warehouse; skipping model fit."
        )
        return summary
    if summary["train_positives"] == 0 or summary["test_positives"] == 0:
        summary["message"] = (
            "Train or test split has no positive flood labels. "
            "Skipping model fit so a tiny smoke dataset cannot crash the benchmark."
        )
        # Still score the static baseline on whatever test rows exist.
        if test_rows:
            baseline_scores = np.asarray(
                [float(row.get("prior_flood_count") or 0) for row in test_rows],
                dtype=float,
            )
            summary["results"]["static_baseline"] = evaluate_scores(
                test_rows, y_test, baseline_scores
            )
        return summary

    baseline_scores = np.asarray(
        [float(row.get("prior_flood_count") or 0) for row in test_rows],
        dtype=float,
    )
    logistic = fit_logistic(x_train, y_train)
    boosting = fit_calibrated_hist_gradient_boosting(train_rows)
    logistic_scores = logistic.predict_proba(x_test)[:, 1]
    boosting_scores = boosting.predict_proba(x_test)[:, 1]

    summary["results"] = {
        "static_baseline": evaluate_scores(test_rows, y_test, baseline_scores),
        "logistic_regression": evaluate_scores(test_rows, y_test, logistic_scores),
        "hist_gradient_boosting": evaluate_scores(test_rows, y_test, boosting_scores),
    }
    summary["logistic_coefficients"] = logistic_top_coefficients(logistic)
    summary["boosting_importances"] = boosting_top_importances(boosting, x_test, y_test)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and benchmark leak-free FloodNet daily flood-risk models.",
    )
    parser.add_argument(
        "--split-date",
        default=DEFAULT_SPLIT_DATE.isoformat(),
        help="Train on obs_date < split-date; test on obs_date >= split-date.",
    )
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Fit the calibrated booster on all rows and rank sensors for a rain/tide scenario.",
    )
    parser.add_argument("--rain-mm", type=float, default=DEFAULT_RAIN_MM)
    parser.add_argument("--tide-ft", type=float, default=DEFAULT_TIDE_FT)
    parser.add_argument("--rain-hours", type=float, default=DEFAULT_RAIN_HOURS)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    parser.add_argument(
        "--obs-date",
        default=None,
        help="ISO date used for month/day_of_year/is_hurricane_season. Defaults to today.",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Compare the PR #10 feature set with the PR #11 500m rolling 311 features.",
    )
    return parser.parse_args(argv)


def resolve_obs_date(raw_value: str | None) -> date:
    if raw_value is None:
        return date.today()
    parsed = parse_iso_date(raw_value)
    if parsed is None:
        raise ValueError("--obs-date must be an ISO date YYYY-MM-DD")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    load_dotenv_safely(".env")
    args = parse_args(argv)

    if args.predict:
        obs_date = resolve_obs_date(args.obs_date)
        conn = connect_warehouse()
        try:
            rows = load_feature_rows(conn)
            sensor_lookup = load_sensor_names(conn)
        finally:
            conn.close()
        LOGGER.info(
            "predict_scenario rows=%s rain_mm=%s tide_ft=%s rain_hours=%s obs_date=%s top_n=%s",
            len(rows),
            args.rain_mm,
            args.tide_ft,
            args.rain_hours,
            obs_date,
            args.top_n,
        )
        ranked = rank_scenario_predictions(
            rows,
            sensor_lookup,
            rain_mm=args.rain_mm,
            tide_ft=args.tide_ft,
            rain_hours=args.rain_hours,
            obs_date=obs_date,
            top_n=args.top_n,
        )
        print(
            f"scenario rain_mm={args.rain_mm} tide_ft={args.tide_ft} "
            f"rain_hours={args.rain_hours} obs_date={obs_date.isoformat()} top_n={args.top_n}"
        )
        print_prediction_table(ranked)
        if ranked:
            risks = [float(item["calibrated_risk_pct"]) for item in ranked]
            print(
                "calibrated_top_n_risk_pct "
                f"min={min(risks):.2f} max={max(risks):.2f} mean={sum(risks) / len(risks):.2f}"
            )
        return 0

    split_date = parse_iso_date(args.split_date)
    if split_date is None:
        raise ValueError("--split-date must be an ISO date YYYY-MM-DD")

    conn = connect_warehouse()
    try:
        rows = load_feature_rows(conn)
        max_311_date = load_max_311_created_date(conn)
    finally:
        conn.close()
    LOGGER.info(
        "loaded_feature_rows count=%s split_date=%s max_311_created_date=%s",
        len(rows),
        split_date,
        max_311_date,
    )
    summary = run_benchmark(rows, split_date)

    print(
        "split_date={split_date} train_rows={train_rows} test_rows={test_rows} "
        "train_positives={train_positives} test_positives={test_positives}".format(**summary)
    )
    if summary["message"]:
        print(summary["message"])
    if summary["results"]:
        print_benchmark_table(summary["results"])
        boosting = summary["results"].get("hist_gradient_boosting") or {}
        probability_summary = boosting.get("probability_summary")
        if probability_summary:
            print(
                "hist_gradient_boosting_calibrated_probability "
                "min={min:.4f} median={median:.4f} max={max:.4f} mean={mean:.4f}".format(
                    **probability_summary
                )
            )
    if summary["logistic_coefficients"]:
        print("top_logistic_coefficients")
        for name, weight in summary["logistic_coefficients"]:
            print(f"  {name}: {weight:.6f}")
    if summary["boosting_importances"]:
        print("top_hist_gradient_boosting_permutation_importance")
        for name, weight in summary["boosting_importances"]:
            print(f"  {name}: {weight:.6f}")

    ablation = run_ablation(rows, split_date, max_311_date)
    print(
        "ablation split_date={split_date} max_311_created_date={max_311_created_date} "
        "train_rows={train_rows}".format(**ablation)
    )
    if ablation["message"]:
        print(ablation["message"])
    if ablation["full_holdout"]:
        sample = next(iter(ablation["full_holdout"].values()))
        print_ablation_table(
            "ablation_full_2026_holdout "
            f"{sample.get('min_obs_date')} -> {sample.get('max_obs_date')}",
            ablation["full_holdout"],
        )
        print_importance_ranks(
            "ablation_full_2026_permutation_importance",
            ablation["full_importances"],
            ablation["nearby_311_ranks_full"],
        )
    if ablation["covered_holdout"]:
        sample = next(iter(ablation["covered_holdout"].values()))
        print_ablation_table(
            "ablation_311_covered_2026_holdout "
            f"{sample.get('min_obs_date')} -> {sample.get('max_obs_date')}",
            ablation["covered_holdout"],
        )
        print_importance_ranks(
            "ablation_311_covered_2026_permutation_importance",
            ablation["covered_importances"],
            ablation["nearby_311_ranks_covered"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
