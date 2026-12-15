from pathlib import Path
import numpy as np
import pandas as pd
from src.prepare_data import (
    WAR_EVENTS,
    assign_volatility_regime,
    build_processed_datasets,
    compute_safe_returns,
)


def test_compute_safe_returns_handles_negative_wti():
    s = pd.Series([18.27, -36.98, 10.01, 13.78])
    ret, neg_flag = compute_safe_returns(s)
    assert neg_flag.tolist() == [False, True, False, False]
    assert pd.isna(ret.iloc[1])  # non-positive price guarded
    assert pd.isna(ret.iloc[2])  # return from negative prior price guarded
    assert np.isfinite(ret.iloc[3])


def test_assign_volatility_regime_uses_75_90_quantiles():
    vol = pd.Series(range(1, 101), dtype=float)
    regimes = assign_volatility_regime(vol)
    assert set(regimes.dropna().unique()) == {"Normal", "Elevated", "Oil Shock"}
    assert regimes.iloc[0] == "Normal"
    assert regimes.iloc[80] == "Elevated"
    assert regimes.iloc[95] == "Oil Shock"


def test_war_events_has_six_core_conflicts():
    assert len(WAR_EVENTS) >= 6
    assert all(
        {"event_id", "event_name", "start_date", "region"} <= set(e.keys())
        for e in WAR_EVENTS
    )


def test_processed_datasets_schema_and_invariants(tmp_path):
    out = build_processed_datasets(Path("data/raw"), tmp_path)
    daily = pd.read_csv(out["daily"], parse_dates=["date"])
    monthly = pd.read_csv(out["monthly"], parse_dates=["date"])
    ohlc = pd.read_csv(out["ohlc_daily"], parse_dates=["date"])
    assert daily["date"].is_monotonic_increasing
    assert len(daily) > 8000
    assert {
        "brent_price",
        "wti_price",
        "brent_wti_spread",
        "brent_vol_30d",
        "volatility_regime",
        "gprd",
        "gprd_threat",
        "gprd_act",
    } <= set(daily.columns)
    assert daily["wti_negative_flag"].sum() >= 1
    assert len(monthly) > 400
    assert (monthly["brent_low"] <= monthly["brent_high"]).all()
    # Review Finding #3: July 1999 must not have NaN monthly Brent volatility
    jul_1999 = monthly[monthly["date"] == pd.Timestamp("1999-07-01")]
    assert len(jul_1999) == 1 and pd.notna(jul_1999["brent_vol_m"].iloc[0])
    # Review Finding #2: Historic April 20, 2020 negative WTI futures row must be preserved & flagged
    assert (ohlc["low"] <= ohlc["high"]).all()
    assert set(ohlc["symbol"].unique()) == {"Brent", "WTI"}
    assert "negative_price_flag" in ohlc.columns
    wti_crash = ohlc[(ohlc["symbol"] == "WTI") & (ohlc["date"] == pd.Timestamp("2020-04-20"))]
    assert len(wti_crash) == 1 and bool(wti_crash["negative_price_flag"].iloc[0]) is True
    assert float(wti_crash["close"].iloc[0]) < 0
