"""Pure data-loading, filtering, KPI, event-study, correlation, and scenario helpers for app.py."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.exceptions import InconsistentVersionWarning

from src.train_forecast import build_supervised_features


def _fit_fallback_model_bundle(monthly: pd.DataFrame) -> dict[str, Any]:
    """Fit GradientBoostingRegressor directly from monthly CSV when joblib pickle is incompatible."""
    feat_df, feature_cols = build_supervised_features(monthly)
    gb_full = GradientBoostingRegressor(
        n_estimators=180,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.85,
        min_samples_leaf=8,
        random_state=42,
    )
    gb_full.fit(feat_df[feature_cols], feat_df["target_delta"])

    tail = monthly.sort_values("date").tail(6).reset_index(drop=True)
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
    return {
        "model": gb_full,
        "feature_cols": feature_cols,
        "latest_features": latest_features,
        "latest_date": str(monthly["date"].max().date()),
        "latest_brent": latest_brent,
    }


def _load_or_fit_model_bundle(data_dir: Path, monthly: pd.DataFrame) -> dict[str, Any]:
    """Load saved joblib bundle if compatible; otherwise fit cleanly from monthly CSV."""
    bundle_path = data_dir / "gb_brent_model.joblib"
    if bundle_path.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                bundle = joblib.load(bundle_path)
            if isinstance(bundle, dict) and "model" in bundle and "feature_cols" in bundle:
                return bundle
        except Exception:
            pass
    return _fit_fallback_model_bundle(monthly)


def load_dashboard_data(data_dir: Path) -> dict[str, Any]:
    """Load all processed CSVs, diagnostics JSON, and fitted ML bundle from data_dir."""
    daily = pd.read_csv(data_dir / "oil_gpr_daily.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    monthly = pd.read_csv(data_dir / "oil_gpr_monthly.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    ohlc_daily = pd.read_csv(data_dir / "oil_ohlc_daily.csv", parse_dates=["date"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    events = pd.read_csv(data_dir / "war_events.csv")
    metrics = pd.read_csv(data_dir / "model_metrics.csv")
    forecasts = pd.read_csv(data_dir / "forecast_results.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    feature_importance = pd.read_csv(data_dir / "feature_importance.csv")
    diagnostics = json.loads((data_dir / "diagnostics.json").read_text(encoding="utf-8"))
    model_bundle = _load_or_fit_model_bundle(data_dir, monthly)
    return {
        "daily": daily,
        "monthly": monthly,
        "ohlc_daily": ohlc_daily,
        "events": events,
        "metrics": metrics,
        "forecasts": forecasts,
        "feature_importance": feature_importance,
        "diagnostics": diagnostics,
        "model_bundle": model_bundle,
    }


def filter_by_date_range(
    df: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp
) -> pd.DataFrame:
    """Return subset of df within [start_date, end_date] inclusive."""
    return df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))].copy()


def compute_kpis(
    daily_df: pd.DataFrame, reference_gpr: pd.Series | None = None
) -> dict[str, Any]:
    """Compute top-strip KPI metrics safely even for empty or 1-row DataFrames."""
    if daily_df is None or daily_df.empty:
        return {
            "has_data": False,
            "latest_date": None,
            "brent_latest": 0.0,
            "brent_delta": 0.0,
            "brent_pct": 0.0,
            "wti_latest": 0.0,
            "spread_latest": 0.0,
            "vol_latest": 0.0,
            "regime": "N/A",
            "gpr_latest": 0.0,
            "gpr_percentile": 0.0,
        }

    d = daily_df.sort_values("date").reset_index(drop=True)
    last = d.iloc[-1]
    brent_latest = float(last["brent_price"])
    wti_latest = float(last["wti_price"])
    spread_latest = float(last["brent_wti_spread"])

    if len(d) >= 2:
        prev_brent = float(d.iloc[-2]["brent_price"])
        brent_delta = brent_latest - prev_brent
        brent_pct = (brent_delta / prev_brent * 100.0) if prev_brent > 0 else 0.0
    else:
        brent_delta = 0.0
        brent_pct = 0.0

    vol_series = d["brent_vol_30d"].dropna()
    vol_latest = float(vol_series.iloc[-1]) if not vol_series.empty else 0.0
    regime_series = d["volatility_regime"].dropna()
    regime = str(regime_series.iloc[-1]) if not regime_series.empty else "Normal"

    gpr_series = d["gprd"].dropna()
    gpr_latest = float(gpr_series.iloc[-1]) if not gpr_series.empty else 0.0
    ref = reference_gpr.dropna() if reference_gpr is not None else gpr_series
    gpr_pct = float((ref <= gpr_latest).mean() * 100.0) if not ref.empty else 0.0

    return {
        "has_data": True,
        "latest_date": str(pd.Timestamp(last["date"]).date()),
        "brent_latest": round(brent_latest, 2),
        "brent_delta": round(brent_delta, 2),
        "brent_pct": round(brent_pct, 2),
        "wti_latest": round(wti_latest, 2),
        "spread_latest": round(spread_latest, 2),
        "vol_latest": round(vol_latest, 1),
        "regime": regime,
        "gpr_latest": round(gpr_latest, 1),
        "gpr_percentile": round(gpr_pct, 1),
    }


def compute_event_study(
    daily_df: pd.DataFrame,
    events_df: pd.DataFrame,
    selected_ids: list[str],
    pre_days: int = 30,
    post_days: int = 90,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slice normalized T-pre..T+post trading-day trajectories and KPI table for selected war events."""
    if daily_df.empty or events_df.empty or not selected_ids:
        return pd.DataFrame(), pd.DataFrame()

    d = daily_df.sort_values("date").reset_index(drop=True)
    trajectories = []
    summaries = []

    sub_events = events_df[events_df["event_id"].isin(selected_ids)]
    for _, ev in sub_events.iterrows():
        t0 = pd.to_datetime(ev["start_date"])
        pos = int(d["date"].searchsorted(t0))
        if pos >= len(d):
            continue
        base_price = float(d.iloc[pos]["brent_price"])
        if base_price <= 0:
            continue
        s_i = max(0, pos - pre_days)
        e_i = min(len(d) - 1, pos + post_days)
        window = d.iloc[s_i : e_i + 1].copy()
        window["rel_day"] = np.arange(s_i - pos, e_i - pos + 1)
        window["indexed_brent"] = (window["brent_price"] / base_price) * 100.0
        window["event_id"] = ev["event_id"]
        window["event_name"] = ev["event_name"]
        trajectories.append(window[["event_id", "event_name", "date", "rel_day", "brent_price", "indexed_brent", "brent_vol_30d", "gprd"]])

        post = window[window["rel_day"] >= 0]
        if not post.empty:
            peak_idx = post["indexed_brent"].idxmax()
            peak_gain = float(post.loc[peak_idx, "indexed_brent"] - 100.0)
            days_to_peak = int(post.loc[peak_idx, "rel_day"])
            end_change = float(post["indexed_brent"].iloc[-1] - 100.0)
            max_vol = float(post["brent_vol_30d"].max()) if post["brent_vol_30d"].notna().any() else 0.0
            summaries.append(
                {
                    "Conflict": ev["event_name"],
                    "Start Date": ev["start_date"],
                    "Region": ev["region"],
                    "Brent at T0 ($)": round(base_price, 2),
                    "Peak Surge (%)": round(peak_gain, 1),
                    "Days to Peak": days_to_peak,
                    f"Net Change T+{post_days} (%)": round(end_change, 1),
                    "Peak 30d Volatility (%)": round(max_vol, 1),
                }
            )

    traj_df = pd.concat(trajectories, ignore_index=True) if trajectories else pd.DataFrame()
    sum_df = pd.DataFrame(summaries)
    return traj_df, sum_df


def compute_regime_correlations(
    monthly_df: pd.DataFrame, high_gpr_quantile: float = 0.75
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute side-by-side Pearson correlation matrices for Normal vs. High-GPR/War regimes."""
    cols = ["brent_mean", "wti_mean", "brent_wti_spread", "brent_return_m", "brent_vol_m", "gpr", "gprt", "gpra"]
    labels = ["Brent", "WTI", "Spread", "Return %", "Vol %", "GPR", "Threats", "Acts"]
    m = monthly_df.dropna(subset=cols)
    if len(m) < 10:
        empty = pd.DataFrame(np.nan, index=labels, columns=labels)
        return empty, empty

    thresh = float(m["gpr"].quantile(high_gpr_quantile))
    norm_corr = m[m["gpr"] < thresh][cols].corr()
    war_corr = m[m["gpr"] >= thresh][cols].corr()
    norm_corr.index = norm_corr.columns = labels
    war_corr.index = war_corr.columns = labels
    return norm_corr.round(2), war_corr.round(2)


def compute_country_correlations(monthly_df: pd.DataFrame) -> pd.DataFrame:
    """Compute correlation matrix between country-level GPRC indices and oil market metrics."""
    country_cols = [c for c in monthly_df.columns if c.startswith("gprc_")]
    oil_cols = ["brent_mean", "wti_mean", "brent_wti_spread", "brent_vol_m", "brent_return_m"]
    oil_labels = ["Brent Price", "WTI Price", "Brent-WTI Spread", "Volatility %", "Monthly Return %"]
    m = monthly_df.dropna(subset=oil_cols + country_cols)
    mat = pd.DataFrame(
        [[round(float(m[c].corr(m[o])), 2) for o in oil_cols] for c in country_cols],
        index=[c.replace("gprc_", "").upper() for c in country_cols],
        columns=oil_labels,
    )
    return mat


def predict_scenario_brent(
    bundle: dict[str, Any], gpr_shock_multiplier: float = 1.0
) -> dict[str, float]:
    """Run what-if next-month Brent forecast under a scaled GPR shock multiplier."""
    feats = dict(bundle["latest_features"])
    base_gpr = float(feats["gpr_lag1"])
    sim_gpr = base_gpr * float(gpr_shock_multiplier)
    feats["gpr_lag1"] = sim_gpr
    feats["gprt_lag1"] = float(feats["gprt_lag1"]) * float(gpr_shock_multiplier)
    feats["gpra_lag1"] = float(feats["gpra_lag1"]) * float(gpr_shock_multiplier)
    feats["gpr_change_lag1"] = sim_gpr - float(feats["gpr_lag2"])
    roll6 = float(feats["gpr_roll6_lag1"])
    feats["gpr_shock_ratio_lag1"] = sim_gpr / roll6 if roll6 > 0 else 1.0

    X = pd.DataFrame([feats])[bundle["feature_cols"]]
    pred_delta = float(bundle["model"].predict(X)[0])
    base_brent = float(bundle["latest_brent"])
    pred_brent = max(1.0, base_brent + pred_delta)
    pct_chg = (pred_brent - base_brent) / base_brent * 100.0 if base_brent > 0 else 0.0
    return {
        "latest_brent": round(base_brent, 2),
        "simulated_gpr": round(sim_gpr, 1),
        "predicted_delta": round(pred_delta, 2),
        "predicted_brent": round(pred_brent, 2),
        "pct_change": round(pct_chg, 2),
    }
