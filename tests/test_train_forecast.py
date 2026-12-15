import json
from pathlib import Path

import joblib
import pandas as pd
from src.train_forecast import (
    build_supervised_features,
    evaluate_predictions,
    train_and_evaluate,
)


def test_supervised_features_have_no_contemporaneous_leakage_or_month_gaps():
    df = pd.read_csv("data/processed/oil_gpr_monthly.csv", parse_dates=["date"])
    feat_df, feature_cols = build_supervised_features(df)
    forbidden = {"brent_mean", "brent_close", "wti_mean", "gpr", "gprt", "gpra"}
    assert forbidden.isdisjoint(set(feature_cols))
    assert all("_lag" in c or "_roll" in c for c in feature_cols)
    assert feat_df["date"].is_monotonic_increasing
    # Review Finding #3: Verify strictly contiguous monthly sequence (zero missing months)
    month_steps = feat_df["date"].dt.to_period("M").astype(int).diff().dropna()
    assert (month_steps == 1).all(), f"Found non-contiguous month jumps: {month_steps[month_steps != 1].to_dict()}"


def test_evaluate_predictions_metrics_range():
    y_prev = pd.Series([70.0, 75.0, 72.0, 80.0])
    y_true = pd.Series([75.0, 72.0, 80.0, 85.0])
    y_pred = pd.Series([74.0, 73.0, 79.0, 82.0])
    m = evaluate_predictions(y_true, y_pred, y_prev)
    assert m["mae"] > 0 and m["rmse"] >= m["mae"] and m["mape"] > 0
    assert m["directional_accuracy"] == 100.0


def test_train_and_evaluate_outputs_four_models_and_artifacts(tmp_path):
    paths = train_and_evaluate(
        Path("data/processed/oil_gpr_monthly.csv"), tmp_path
    )
    metrics = pd.read_csv(paths["metrics"])
    preds = pd.read_csv(paths["predictions"], parse_dates=["date"])
    fi = pd.read_csv(paths["feature_importance"])
    diag = json.loads(paths["diagnostics"].read_text(encoding="utf-8"))
    bundle = joblib.load(paths["model_bundle"])
    assert len(metrics) == 4
    assert {
        "Naive (Last Month)",
        "ARIMA",
        "SARIMAX + GPR",
        "Gradient Boosting + GPR",
    } == set(metrics["model"])
    assert (metrics["mae"] > 0).all() and (metrics["mape"] < 50).all()
    assert preds["date"].is_monotonic_increasing and len(preds) >= 60
    assert len(fi) == len(bundle["feature_cols"])
    assert "adf_level" in diag and "adf_diff1" in diag
