"""Chronological flood-risk training and head-to-head benchmark.

Reads ``marts.mart_ml_flood_features``, splits strictly on ``obs_date``, and
compares a static prior-flood baseline, balanced logistic regression, and
histogram gradient boosting on the held-out future window.
"""

from __future__ import annotations

import argparse
import logging
from datetime import date
from typing import Any, Mapping, Sequence

import numpy as np
import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from ingestion.socrata_extract import load_database_config
from ingestion.weather_tides_extract import parse_iso_date

LOGGER = logging.getLogger("ml.train_flood_risk")

DEFAULT_SPLIT_DATE = date(2026, 1, 1)
TOP_K = 20
HIGH_RAIN_MM = 10.0
BOROUGHS = (
    "Brooklyn",
    "Queens",
    "Manhattan",
    "Bronx",
    "Staten Island",
    "Unknown",
)

NUMERIC_FEATURES = (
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
    "prior_flood_count",
    "prior_flood_count_30d",
    "prior_flood_count_90d",
    "prior_avg_max_depth_inches",
    "prior_avg_drain_mins",
    "days_since_last_flood",
)

FEATURE_QUERY = """
SELECT
    sensor_id,
    obs_date,
    borough,
    latitude,
    longitude,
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
    prior_avg_max_depth_inches,
    prior_avg_drain_mins,
    days_since_last_flood,
    did_flood
FROM marts.mart_ml_flood_features
ORDER BY obs_date, sensor_id
"""


def configure_logging() -> None:
    if LOGGER.handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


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


def _to_float(value: Any) -> float:
    if value is None:
        return np.nan
    return float(value)


def feature_names() -> list[str]:
    names = list(NUMERIC_FEATURES)
    names.extend(f"borough_{borough.replace(' ', '_').lower()}" for borough in BOROUGHS)
    return names


def rows_to_matrix(rows: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[int] = []
    for row in rows:
        values = [_to_float(row.get(name)) for name in NUMERIC_FEATURES]
        borough = str(row.get("borough") or "Unknown")
        values.extend(1.0 if borough == candidate else 0.0 for candidate in BOROUGHS)
        features.append(values)
        labels.append(int(row.get("did_flood") or 0))
    if not features:
        return np.empty((0, len(feature_names()))), np.empty((0,), dtype=int)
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
    return {
        "pr_auc": aucs["pr_auc"],
        "roc_auc": aucs["roc_auc"],
        "precision_at_20": overall["precision_at_k"],
        "recall_at_20": overall["recall_at_k"],
        "daily_precision_at_20": daily["precision_at_k"],
        "daily_recall_at_20": daily["recall_at_k"],
        "high_rain_daily_precision_at_20": high_rain["precision_at_k"],
        "high_rain_daily_recall_at_20": high_rain["recall_at_k"],
        "high_rain_days": high_rain["days"],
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
    model = HistGradientBoostingClassifier(
        max_depth=5,
        learning_rate=0.05,
        max_iter=200,
        random_state=42,
    )
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
    model.fit(x_train, y_train, sample_weight=sample_weight)
    return model


def logistic_top_coefficients(model: Pipeline, top_n: int = 10) -> list[tuple[str, float]]:
    coefs = model.named_steps["clf"].coef_[0]
    names = feature_names()
    ranked = sorted(zip(names, coefs, strict=True), key=lambda item: abs(item[1]), reverse=True)
    return [(name, float(weight)) for name, weight in ranked[:top_n]]


def boosting_top_importances(
    model: HistGradientBoostingClassifier,
    x_test: np.ndarray,
    y_test: np.ndarray,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    if x_test.shape[0] == 0 or len(np.unique(y_test)) < 2:
        return []
    sample_size = min(4000, x_test.shape[0])
    rng = np.random.default_rng(42)
    index = rng.choice(x_test.shape[0], size=sample_size, replace=False)
    result = permutation_importance(
        model,
        x_test[index],
        y_test[index],
        n_repeats=5,
        random_state=42,
        scoring="average_precision",
    )
    names = feature_names()
    ranked = sorted(
        zip(names, result.importances_mean, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )
    return [(name, float(weight)) for name, weight in ranked[:top_n]]


def format_metric(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def print_benchmark_table(results: Mapping[str, Mapping[str, Any]]) -> None:
    headers = (
        "model",
        "PR-AUC",
        "ROC-AUC",
        "P@20",
        "R@20",
        "daily_P@20",
        "daily_R@20",
        "rain_P@20",
        "rain_R@20",
    )
    print(" | ".join(f"{header:>12}" for header in headers))
    print("-" * 125)
    for name, metrics in results.items():
        row = (
            name,
            format_metric(metrics.get("pr_auc")),
            format_metric(metrics.get("roc_auc")),
            format_metric(metrics.get("precision_at_20")),
            format_metric(metrics.get("recall_at_20")),
            format_metric(metrics.get("daily_precision_at_20")),
            format_metric(metrics.get("daily_recall_at_20")),
            format_metric(metrics.get("high_rain_daily_precision_at_20")),
            format_metric(metrics.get("high_rain_daily_recall_at_20")),
        )
        print(" | ".join(f"{cell:>12}" for cell in row))


def load_feature_rows(conn: psycopg.Connection[Any] | None = None) -> list[dict[str, Any]]:
    owns_conn = conn is None
    if conn is None:
        config = load_database_config()
        conn = psycopg.connect(
            host=config.host,
            port=config.port,
            user=config.user,
            password=config.password,
            dbname=config.dbname,
            row_factory=dict_row,
        )
    try:
        with conn.cursor() as cur:
            cur.execute(FEATURE_QUERY)
            return list(cur.fetchall())
    finally:
        if owns_conn:
            conn.close()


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
    boosting = fit_hist_gradient_boosting(x_train, y_train)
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
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    load_dotenv()
    args = parse_args(argv)
    split_date = parse_iso_date(args.split_date)
    if split_date is None:
        raise ValueError("--split-date must be an ISO date YYYY-MM-DD")

    rows = load_feature_rows()
    LOGGER.info("loaded_feature_rows count=%s split_date=%s", len(rows), split_date)
    summary = run_benchmark(rows, split_date)

    print(
        "split_date={split_date} train_rows={train_rows} test_rows={test_rows} "
        "train_positives={train_positives} test_positives={test_positives}".format(**summary)
    )
    if summary["message"]:
        print(summary["message"])
    if summary["results"]:
        print_benchmark_table(summary["results"])
    if summary["logistic_coefficients"]:
        print("top_logistic_coefficients")
        for name, weight in summary["logistic_coefficients"]:
            print(f"  {name}: {weight:.6f}")
    if summary["boosting_importances"]:
        print("top_hist_gradient_boosting_permutation_importance")
        for name, weight in summary["boosting_importances"]:
            print(f"  {name}: {weight:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
