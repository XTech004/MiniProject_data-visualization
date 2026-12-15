"""Time-series diagnostics and chronological Brent oil price forecasting models."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore", category=UserWarning)


def run_diagnostics(monthly_df: pd.DataFrame) -> dict[str, Any]:
    """Run ADF stationarity tests (level & diff1), ACF/PACF, and seasonal decomposition."""
    df = monthly_df.sort_values("date").dropna(subset=["brent_mean"]).copy()
    series = df["brent_mean"].astype(float)
    diff1 = series.diff().dropna()

    adf_lvl = adfuller(series, autolag="AIC", result_object=False)
    adf_d1 = adfuller(diff1, autolag="AIC", result_object=False)

    acf_vals = acf(diff1, nlags=12, fft=True).tolist()
    pacf_vals = pacf(diff1, nlags=12, method="ywm").tolist()

    decomp = seasonal_decompose(series.values, model="additive", period=12, extrapolate_trend="period")
    return {
        "n_months": int(len(series)),
        "start_date": str(df["date"].min().date()),
        "end_date": str(df["date"].max().date()),
        "adf_level": {
            "statistic": round(float(adf_lvl[0]), 4),
            "p_value": round(float(adf_lvl[1]), 4),
            "is_stationary_5pct": bool(adf_lvl[1] < 0.05),
        },
        "adf_diff1": {
            "statistic": round(float(adf_d1[0]), 4),
            "p_value": round(float(adf_d1[1]), 6),
            "is_stationary_5pct": bool(adf_d1[1] < 0.05),
        },
        "acf_lags": [round(float(v), 4) for v in acf_vals],
        "pacf_lags": [round(float(v), 4) for v in pacf_vals],
        "decomposition_summary": {
            "trend_min": round(float(np.nanmin(decomp.trend)), 2),
            "trend_max": round(float(np.nanmax(decomp.trend)), 2),
            "seasonal_amplitude": round(float(np.nanmax(decomp.seasonal) - np.nanmin(decomp.seasonal)), 2),
            "resid_std": round(float(np.nanstd(decomp.resid)), 2),
        },
    }


def build_supervised_features(monthly_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Create strictly lagged (t-1 and older) features for predicting month t Brent price."""
    df = monthly_df.sort_values("date").copy().reset_index(drop=True)

    df["brent_lag1"] = df["brent_mean"].shift(1)
    df["brent_lag2"] = df["brent_mean"].shift(2)
    df["brent_lag3"] = df["brent_mean"].shift(3)
    df["brent_mom_lag1"] = df["brent_mean"].shift(1) - df["brent_mean"].shift(2)
    df["brent_mom_lag2"] = df["brent_mean"].shift(2) - df["brent_mean"].shift(3)
    df["brent_roll3_lag1"] = df["brent_mean"].shift(1).rolling(3).mean()
    df["brent_roll6_lag1"] = df["brent_mean"].shift(1).rolling(6).mean()

    df["spread_lag1"] = df["brent_wti_spread"].shift(1)
    df["vol_lag1"] = df["brent_vol_m"].shift(1)
    df["vol_roll3_lag1"] = df["brent_vol_m"].shift(1).rolling(3).mean()

    df["gpr_lag1"] = df["gpr"].shift(1)
    df["gpr_lag2"] = df["gpr"].shift(2)
    df["gprt_lag1"] = df["gprt"].shift(1)
    df["gpra_lag1"] = df["gpra"].shift(1)
    df["gpr_roll3_lag1"] = df["gpr"].shift(1).rolling(3).mean()
    df["gpr_roll6_lag1"] = df["gpr"].shift(1).rolling(6).mean()
    df["gpr_change_lag1"] = df["gpr"].shift(1) - df["gpr"].shift(2)
    df["gpr_shock_ratio_lag1"] = df["gpr_lag1"] / df["gpr_roll6_lag1"].replace(0, np.nan)

    df["target_brent"] = df["brent_mean"]
    df["target_delta"] = df["brent_mean"] - df["brent_lag1"]

    feature_cols = [
        "brent_lag1",
        "brent_lag2",
        "brent_lag3",
        "brent_mom_lag1",
        "brent_mom_lag2",
        "brent_roll3_lag1",
        "brent_roll6_lag1",
        "spread_lag1",
        "vol_lag1",
        "vol_roll3_lag1",
        "gpr_lag1",
        "gpr_lag2",
        "gprt_lag1",
        "gpra_lag1",
        "gpr_roll3_lag1",
        "gpr_roll6_lag1",
        "gpr_change_lag1",
        "gpr_shock_ratio_lag1",
    ]
    clean = df.dropna(subset=feature_cols + ["target_brent", "target_delta"]).reset_index(drop=True)
    return clean, feature_cols


def evaluate_predictions(
    y_true: pd.Series, y_pred: pd.Series, y_prev: pd.Series
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and Directional Accuracy (%)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    y0 = np.asarray(y_prev, dtype=float)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    mape = float(np.mean(np.abs((yt - yp) / np.where(yt == 0, np.nan, yt))) * 100.0)

    actual_dir = np.sign(yt - y0)
    pred_dir = np.sign(yp - y0)
    dir_acc = float(np.mean(actual_dir == pred_dir) * 100.0)
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "mape": round(mape, 2),
        "directional_accuracy": round(dir_acc, 2),
    }


def _one_step_sarimax_predictions(
    train_y: np.ndarray,
    test_y: np.ndarray,
    train_exog: np.ndarray | None = None,
    test_exog: np.ndarray | None = None,
) -> np.ndarray:
    """Fit SARIMAX(1,1,1) on training split only, then generate strict 1-step-ahead test forecasts."""
    model = SARIMAX(
        train_y,
        exog=train_exog,
        order=(1, 1, 1),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)

    # Filter full series with frozen training parameters (no refitting on test data = zero leakage)
    full_y = np.concatenate([train_y, test_y])
    full_exog = (
        np.vstack([train_exog, test_exog])
        if (train_exog is not None and test_exog is not None)
        else None
    )
    full_model = SARIMAX(
        full_y,
        exog=full_exog,
        order=(1, 1, 1),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    filtered = full_model.filter(fitted.params)
    start_idx = len(train_y)
    preds = filtered.predict(start=start_idx, end=len(full_y) - 1, dynamic=False)
    return np.asarray(preds, dtype=float)


def train_and_evaluate(monthly_csv: Path, out_dir: Path) -> dict[str, Path]:
    """Run diagnostics, train 4 chronological models, evaluate, and persist all artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    monthly_df = pd.read_csv(monthly_csv, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

    diagnostics = run_diagnostics(monthly_df)
    feat_df, feature_cols = build_supervised_features(monthly_df)

    split_idx = int(len(feat_df) * 0.80)
    train_df = feat_df.iloc[:split_idx].copy()
    test_df = feat_df.iloc[split_idx:].copy()
    assert train_df["date"].max() < test_df["date"].min(), "Temporal leakage detected!"

    y_true = test_df["target_brent"].reset_index(drop=True)
    y_prev = test_df["brent_lag1"].reset_index(drop=True)

    # 1. Naive Baseline (Last Month)
    pred_naive = y_prev.values.copy()

    # 2. ARIMA (1,1,1) — price-only benchmark
    pred_arima = _one_step_sarimax_predictions(
        train_df["target_brent"].values,
        test_df["target_brent"].values,
    )

    # 3. SARIMAX + GPR (lagged standardized GPR, GPRT, GPRA)
    exog_cols = ["gpr_lag1", "gprt_lag1", "gpra_lag1"]
    exog_mean = train_df[exog_cols].mean()
    exog_std = train_df[exog_cols].std().replace(0, 1.0)
    train_exog = ((train_df[exog_cols] - exog_mean) / exog_std).values
    test_exog = ((test_df[exog_cols] - exog_mean) / exog_std).values
    pred_sarimax_gpr = _one_step_sarimax_predictions(
        train_df["target_brent"].values,
        test_df["target_brent"].values,
        train_exog=train_exog,
        test_exog=test_exog,
    )

    # 4. Gradient Boosting + GPR (predicts month-over-month delta -> reconstructed level)
    gb = GradientBoostingRegressor(
        n_estimators=180,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.85,
        min_samples_leaf=8,
        random_state=42,
    )
    gb.fit(train_df[feature_cols], train_df["target_delta"])
    pred_gb_delta = gb.predict(test_df[feature_cols])
    pred_gb = y_prev.values + pred_gb_delta

    model_preds = {
        "Naive (Last Month)": pred_naive,
        "ARIMA": pred_arima,
        "SARIMAX + GPR": pred_sarimax_gpr,
        "Gradient Boosting + GPR": pred_gb,
    }

    metric_rows = []
    for name, preds in model_preds.items():
        m = evaluate_predictions(y_true, pd.Series(preds), y_prev)
        metric_rows.append(
            {
                "model": name,
                "train_start": str(train_df["date"].min().date()),
                "train_end": str(train_df["date"].max().date()),
                "test_start": str(test_df["date"].min().date()),
                "test_end": str(test_df["date"].max().date()),
                "n_test": int(len(test_df)),
                **m,
            }
        )
    metrics_df = pd.DataFrame(metric_rows).sort_values("rmse").reset_index(drop=True)

    preds_df = pd.DataFrame(
        {
            "date": test_df["date"].values,
            "actual_brent": y_true.values,
            "gpr_lag1": test_df["gpr_lag1"].values,
            "pred_naive": pred_naive,
            "pred_arima": pred_arima,
            "pred_sarimax_gpr": pred_sarimax_gpr,
            "pred_gb_gpr": pred_gb,
        }
    )

    fi_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "importance": gb.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # Fit final production bundle on full supervised history for next-month Scenario Explorer
    gb_full = GradientBoostingRegressor(
        n_estimators=180,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.85,
        min_samples_leaf=8,
        random_state=42,
    )
    gb_full.fit(feat_df[feature_cols], feat_df["target_delta"])

    # Build next-month feature vector from latest realized monthly rows
    tail = monthly_df.tail(6).reset_index(drop=True)
    latest_brent = float(tail["brent_mean"].iloc[-1])
    prev_brent = float(tail["brent_mean"].iloc[-2])
    prev2_brent = float(tail["brent_mean"].iloc[-3])
    latest_gpr = float(tail["gpr"].iloc[-1])
    prev_gpr = float(tail["gpr"].iloc[-2])
    gpr_roll6 = float(tail["gpr"].mean())
    latest_features = {
        "brent_lag1": latest_brent,
        "brent_lag2": prev_brent,
        "brent_lag3": prev2_brent,
        "brent_mom_lag1": latest_brent - prev_brent,
        "brent_mom_lag2": prev_brent - prev2_brent,
        "brent_roll3_lag1": float(tail["brent_mean"].tail(3).mean()),
        "brent_roll6_lag1": float(tail["brent_mean"].mean()),
        "spread_lag1": float(tail["brent_wti_spread"].iloc[-1]),
        "vol_lag1": float(tail["brent_vol_m"].iloc[-1]),
        "vol_roll3_lag1": float(tail["brent_vol_m"].tail(3).mean()),
        "gpr_lag1": latest_gpr,
        "gpr_lag2": prev_gpr,
        "gprt_lag1": float(tail["gprt"].iloc[-1]),
        "gpra_lag1": float(tail["gpra"].iloc[-1]),
        "gpr_roll3_lag1": float(tail["gpr"].tail(3).mean()),
        "gpr_roll6_lag1": gpr_roll6,
        "gpr_change_lag1": latest_gpr - prev_gpr,
        "gpr_shock_ratio_lag1": latest_gpr / gpr_roll6 if gpr_roll6 else 1.0,
    }
    bundle = {
        "model": gb_full,
        "feature_cols": feature_cols,
        "latest_features": latest_features,
        "latest_date": str(monthly_df["date"].max().date()),
        "latest_brent": latest_brent,
    }

    paths = {
        "diagnostics": out_dir / "diagnostics.json",
        "metrics": out_dir / "model_metrics.csv",
        "predictions": out_dir / "forecast_results.csv",
        "feature_importance": out_dir / "feature_importance.csv",
        "model_bundle": out_dir / "gb_brent_model.joblib",
    }
    paths["diagnostics"].write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    metrics_df.to_csv(paths["metrics"], index=False)
    preds_df.to_csv(paths["predictions"], index=False)
    fi_df.to_csv(paths["feature_importance"], index=False)
    joblib.dump(bundle, paths["model_bundle"])
    return paths


if __name__ == "__main__":
    out = train_and_evaluate(Path("data/processed/oil_gpr_monthly.csv"), Path("data/processed"))
    print(pd.read_csv(out["metrics"]).to_string(index=False))
    print("\nDiagnostics:", out["diagnostics"].read_text(encoding="utf-8"))
