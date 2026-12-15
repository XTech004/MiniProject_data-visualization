"""Data ingestion, cleaning, and feature engineering for Oil Market & War Volatility Monitor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

DATA_URLS: dict[str, str] = {
    "eia_brent": "https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls",
    "eia_wti": "https://www.eia.gov/dnav/pet/hist_xls/RWTCd.xls",
    "gpr_daily": "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls",
    "gpr_monthly": "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls",
    "yahoo_brent_ohlc": "https://query1.finance.yahoo.com/v8/finance/chart/BZ=F?range=10y&interval=1d",
    "yahoo_wti_ohlc": "https://query1.finance.yahoo.com/v8/finance/chart/CL=F?range=10y&interval=1d",
}

RAW_FILENAMES: dict[str, str] = {
    "eia_brent": "RBRTEd.xls",
    "eia_wti": "RWTCd.xls",
    "gpr_daily": "data_gpr_daily_recent.xls",
    "gpr_monthly": "data_gpr_export.xls",
    "yahoo_brent_ohlc": "yahoo_brent_ohlc.json",
    "yahoo_wti_ohlc": "yahoo_wti_ohlc.json",
}

WAR_EVENTS: list[dict[str, str]] = [
    {
        "event_id": "gulf_war_1990",
        "event_name": "Gulf War (Kuwait Invasion)",
        "start_date": "1990-08-02",
        "end_date": "1991-02-28",
        "region": "Middle East",
        "category": "Interstate War",
        "description": "Iraq invaded Kuwait, triggering a sharp oil supply shock and coalition military response.",
    },
    {
        "event_id": "sep11_afghanistan_2001",
        "event_name": "9/11 & Afghanistan War",
        "start_date": "2001-09-11",
        "end_date": "2001-12-31",
        "region": "Global / Central Asia",
        "category": "Terrorism & War",
        "description": "9/11 attacks followed by US-led military operations in Afghanistan; aviation demand collapsed briefly.",
    },
    {
        "event_id": "iraq_war_2003",
        "event_name": "Iraq War Invasion",
        "start_date": "2003-03-20",
        "end_date": "2003-05-01",
        "region": "Middle East",
        "category": "Interstate War",
        "description": "US-led invasion of Iraq; market priced in pre-war threat premium before prices eased post-invasion.",
    },
    {
        "event_id": "arab_spring_libya_2011",
        "event_name": "Arab Spring & Libyan Civil War",
        "start_date": "2011-02-15",
        "end_date": "2011-10-20",
        "region": "Middle East & North Africa",
        "category": "Regional Conflict",
        "description": "Uprisings across MENA and Libyan oil export disruption pushed Brent well above WTI.",
    },
    {
        "event_id": "russia_ukraine_2022",
        "event_name": "Russia-Ukraine War",
        "start_date": "2022-02-24",
        "end_date": "2022-08-31",
        "region": "Eastern Europe",
        "category": "Interstate War",
        "description": "Russia's full-scale invasion of Ukraine and Western energy sanctions drove Brent above $120/bbl.",
    },
    {
        "event_id": "middle_east_2023",
        "event_name": "Israel-Hamas & Red Sea Escalation",
        "start_date": "2023-10-07",
        "end_date": "2024-04-30",
        "region": "Middle East",
        "category": "Regional Conflict",
        "description": "Israel-Hamas war and Red Sea shipping disruptions heightened Middle East supply-route risk.",
    },
]

KEY_COUNTRY_GPR_COLS: list[str] = [
    "gprc_usa",
    "gprc_rus",
    "gprc_ukr",
    "gprc_isr",
    "gprc_sau",
    "gprc_chn",
    "gprc_gbr",
    "gprc_deu",
    "gprc_fra",
    "gprc_jpn",
]


def download_raw_data(raw_dir: Path, force: bool = False) -> dict[str, Path]:
    """Download official EIA, Fed GPR, and Yahoo Finance OHLCV files into raw_dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (compatible; MiniProjectDataViz/1.0)"}
    saved: dict[str, Path] = {}
    for key, url in DATA_URLS.items():
        dest = raw_dir / RAW_FILENAMES[key]
        if force or not dest.exists() or dest.stat().st_size == 0:
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
        saved[key] = dest
    return saved


def parse_eia_spot_xls(path: Path, value_col: str) -> pd.DataFrame:
    """Parse EIA daily spot price XLS (Data 1 sheet) into [date, value_col]."""
    raw = pd.read_excel(path, sheet_name="Data 1", skiprows=2, engine="xlrd")
    df = raw.iloc[:, :2].copy()
    df.columns = ["date", value_col]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=["date", value_col]).drop_duplicates(subset=["date"])
    return df.sort_values("date").reset_index(drop=True)


def parse_gpr_daily_xls(path: Path) -> pd.DataFrame:
    """Parse Caldara & Iacoviello daily GPR XLS into [date, gprd, gprd_act, gprd_threat]."""
    raw = pd.read_excel(path, engine="xlrd")
    raw.columns = [str(c).strip().upper() for c in raw.columns]

    if "DATE" in raw.columns:
        dates = pd.to_datetime(raw["DATE"], errors="coerce")
    elif "DAY" in raw.columns:
        day_str = raw["DAY"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        dates = pd.to_datetime(day_str, format="%Y%m%d", errors="coerce")
        if dates.isna().mean() > 0.5:
            dates = pd.to_datetime(raw["DAY"], errors="coerce")
    else:
        raise ValueError(f"Unrecognized date column in daily GPR file: {list(raw.columns[:10])}")

    out = pd.DataFrame({"date": dates})
    for src_col, dst_col in [
        ("GPRD", "gprd"),
        ("GPRD_ACT", "gprd_act"),
        ("GPRD_THREAT", "gprd_threat"),
    ]:
        if src_col in raw.columns:
            out[dst_col] = pd.to_numeric(raw[src_col], errors="coerce")
        else:
            out[dst_col] = np.nan

    out = out.dropna(subset=["date", "gprd"]).drop_duplicates(subset=["date"])
    return out.sort_values("date").reset_index(drop=True)


def parse_gpr_monthly_xls(path: Path) -> pd.DataFrame:
    """Parse Caldara & Iacoviello monthly GPR XLS including country-specific GPRC columns."""
    raw = pd.read_excel(path, engine="xlrd")
    raw.columns = [str(c).strip().lower() for c in raw.columns]

    date_col = "month" if "month" in raw.columns else "date"
    dates = pd.to_datetime(raw[date_col], errors="coerce")
    out = pd.DataFrame({"date": dates.dt.to_period("M").dt.to_timestamp()})

    for col in ["gpr", "gprt", "gpra"]:
        if col in raw.columns:
            out[col] = pd.to_numeric(raw[col], errors="coerce")
        else:
            out[col] = np.nan

    for c_col in KEY_COUNTRY_GPR_COLS:
        if c_col in raw.columns:
            out[c_col] = pd.to_numeric(raw[c_col], errors="coerce")

    out = out.dropna(subset=["date", "gpr"]).drop_duplicates(subset=["date"])
    return out.sort_values("date").reset_index(drop=True)


def parse_yahoo_ohlc_json(path: Path, symbol: str) -> pd.DataFrame:
    """Parse Yahoo Finance v8 chart JSON into daily OHLCV DataFrame with MA20/MA50."""
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    result = payload["chart"]["result"][0]
    timestamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(None).normalize(),
            "symbol": symbol,
            "open": pd.to_numeric(quote.get("open"), errors="coerce"),
            "high": pd.to_numeric(quote.get("high"), errors="coerce"),
            "low": pd.to_numeric(quote.get("low"), errors="coerce"),
            "close": pd.to_numeric(quote.get("close"), errors="coerce"),
            "volume": pd.to_numeric(quote.get("volume"), errors="coerce"),
        }
    )
    df = df.dropna(subset=["date", "open", "high", "low", "close"])
    df["negative_price_flag"] = (df["open"] <= 0) | (df["low"] <= 0) | (df["close"] <= 0)
    # Enforce OHLC consistency in case of minor feed glitches
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df["volume"] = df["volume"].fillna(0).clip(lower=0)
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    df["ma20"] = df["close"].rolling(20, min_periods=5).mean()
    df["ma50"] = df["close"].rolling(50, min_periods=10).mean()
    return df


def compute_safe_returns(prices: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Compute percentage returns while flagging and guarding non-positive prices (e.g., WTI Apr 20, 2020)."""
    neg_flag = prices <= 0
    safe_prices = prices.where(prices > 0, np.nan)
    prev_prices = safe_prices.shift(1)
    returns = (safe_prices - prev_prices) / prev_prices
    returns = returns.where((safe_prices > 0) & (prev_prices > 0), np.nan)
    return returns, neg_flag


def assign_volatility_regime(vol: pd.Series) -> pd.Series:
    """Classify annualized volatility into Normal (<75th), Elevated (75th-90th), Oil Shock (>90th)."""
    valid = vol.dropna()
    q75 = float(valid.quantile(0.75))
    q90 = float(valid.quantile(0.90))

    def _label(v: float) -> Any:
        if pd.isna(v):
            return np.nan
        if v >= q90:
            return "Oil Shock"
        if v >= q75:
            return "Elevated"
        return "Normal"

    return vol.map(_label)


def build_processed_datasets(raw_dir: Path, out_dir: Path) -> dict[str, Path]:
    """Clean, merge, engineer features, and save all processed CSVs into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_files = download_raw_data(raw_dir, force=False)

    brent_df = parse_eia_spot_xls(raw_files["eia_brent"], "brent_price")
    wti_df = parse_eia_spot_xls(raw_files["eia_wti"], "wti_price")
    gpr_d = parse_gpr_daily_xls(raw_files["gpr_daily"])
    gpr_m = parse_gpr_monthly_xls(raw_files["gpr_monthly"])

    # Merge Brent & WTI on EIA trading dates (inner join where both benchmarks trade, starting 1987-05-20)
    daily = pd.merge(brent_df, wti_df, on="date", how="inner").sort_values("date").reset_index(drop=True)
    daily["brent_wti_spread"] = daily["brent_price"] - daily["wti_price"]
    daily["brent_return"], _ = compute_safe_returns(daily["brent_price"])
    daily["wti_return"], daily["wti_negative_flag"] = compute_safe_returns(daily["wti_price"])
    daily["brent_vol_30d"] = daily["brent_return"].rolling(30, min_periods=15).std() * np.sqrt(252) * 100.0
    daily["volatility_regime"] = assign_volatility_regime(daily["brent_vol_30d"])

    # Align daily GPR using merge_asof (backward up to 3 days for weekend/holiday alignment)
    daily = pd.merge_asof(
        daily.sort_values("date"),
        gpr_d.sort_values("date"),
        on="date",
        direction="backward",
        tolerance=pd.Timedelta(days=3),
    )

    # Compute monthly realized Brent volatility from full Brent series (avoids sparse WTI overlap e.g. July 1999)
    brent_full = brent_df.sort_values("date").copy()
    brent_full["brent_ret_full"], _ = compute_safe_returns(brent_full["brent_price"])
    brent_full["month"] = brent_full["date"].dt.to_period("M").dt.to_timestamp()
    brent_vol_monthly = (
        brent_full.groupby("month", as_index=False)
        .agg(brent_vol_m=("brent_ret_full", lambda s: s.dropna().std() * np.sqrt(252) * 100.0 if s.dropna().size >= 2 else np.nan))
        .rename(columns={"month": "date"})
    )

    # Monthly OHLC + mean from daily trading series
    daily_m = daily.copy()
    daily_m["month"] = daily_m["date"].dt.to_period("M").dt.to_timestamp()
    monthly_oil = (
        daily_m.groupby("month", as_index=False)
        .agg(
            brent_open=("brent_price", "first"),
            brent_high=("brent_price", "max"),
            brent_low=("brent_price", "min"),
            brent_close=("brent_price", "last"),
            brent_mean=("brent_price", "mean"),
            wti_open=("wti_price", "first"),
            wti_high=("wti_price", "max"),
            wti_low=("wti_price", "min"),
            wti_close=("wti_price", "last"),
            wti_mean=("wti_price", "mean"),
            brent_wti_spread=("brent_wti_spread", "mean"),
        )
        .rename(columns={"month": "date"})
    )
    monthly_oil = pd.merge(monthly_oil, brent_vol_monthly, on="date", how="left")
    monthly_oil["brent_return_m"] = monthly_oil["brent_mean"].pct_change() * 100.0
    monthly_oil["brent_ma12"] = monthly_oil["brent_mean"].rolling(12, min_periods=3).mean()
    monthly_oil["volatility_regime"] = assign_volatility_regime(monthly_oil["brent_vol_m"])

    monthly = pd.merge(monthly_oil, gpr_m, on="date", how="inner").sort_values("date").reset_index(drop=True)

    # Daily OHLCV futures for candlestick charts
    ohlc_brent = parse_yahoo_ohlc_json(raw_files["yahoo_brent_ohlc"], "Brent")
    ohlc_wti = parse_yahoo_ohlc_json(raw_files["yahoo_wti_ohlc"], "WTI")
    ohlc_daily = pd.concat([ohlc_brent, ohlc_wti], ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)

    events_df = pd.DataFrame(WAR_EVENTS)

    paths = {
        "daily": out_dir / "oil_gpr_daily.csv",
        "monthly": out_dir / "oil_gpr_monthly.csv",
        "ohlc_daily": out_dir / "oil_ohlc_daily.csv",
        "events": out_dir / "war_events.csv",
    }
    daily.to_csv(paths["daily"], index=False)
    monthly.to_csv(paths["monthly"], index=False)
    ohlc_daily.to_csv(paths["ohlc_daily"], index=False)
    events_df.to_csv(paths["events"], index=False)
    return paths


if __name__ == "__main__":
    result = build_processed_datasets(Path("data/raw"), Path("data/processed"))
    for k, p in result.items():
        df = pd.read_csv(p)
        print(f"{k}: {p} ({len(df):,} rows, {len(df.columns)} cols)")
