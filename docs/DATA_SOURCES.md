# Data Sources & Provenance Documentation

**Project:** Mini Project 1 — Global Oil Market & War Volatility Monitor  
**Download & Snapshot Date:** 2026-12-15  
**Pipeline Script:** [`src/prepare_data.py`](../src/prepare_data.py)

---

## 1. Primary Authoritative Data Sources

| # | Dataset | Owner / Publisher | Source URL | Coverage in Processed Snapshot |
|---|---|---|---|---|
| 1 | **Europe Brent Spot Price FOB (Daily)** | U.S. Energy Information Administration (EIA) | `https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls` | 1987-05-20 to 2026-12-08 |
| 2 | **Cushing, OK WTI Spot Price FOB (Daily)** | U.S. Energy Information Administration (EIA) | `https://www.eia.gov/dnav/pet/hist_xls/RWTCd.xls` | 1987-05-20 to 2026-12-08 (aligned with Brent) |
| 3 | **Geopolitical Risk Index — Daily (`GPRD`)** | Dario Caldara & Matteo Iacoviello (Federal Reserve Board) | `https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls` | 1987-05-20 to 2026-12-08 (8,454 trading days) |
| 4 | **Geopolitical Risk Index — Monthly & Country (`GPR`, `GPRC_*`)** | Dario Caldara & Matteo Iacoviello (Federal Reserve Board) | `https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls` | 1987-05 to 2026-11 (475 months) |
| 5 | **Crude Oil Futures Daily OHLCV (`BZ=F`, `CL=F`)** | Yahoo Finance / ICE & NYMEX Futures Feed | `https://query1.finance.yahoo.com/v8/finance/chart/BZ=F?range=10y&interval=1d` & `CL=F` | 2016-12-15 to 2026-12-15 (5,031 rows) |

### Academic Citation (GPR Index)
> Caldara, Dario, and Matteo Iacoviello (2022). *"Measuring Geopolitical Risk."* **American Economic Review**, 112(4), 1194–1225.

---

## 2. Data Collection & Cleaning Methodology

1. **Non-standard Excel Header Parsing:** EIA `.xls` workbooks store prices on sheet `Data 1` below 2 metadata rows; GPR `.xls` files include footer/note rows. All date columns are parsed with coercion (`errors='coerce'`) and invalid metadata rows or duplicate dates are removed.
2. **Trading-Day Alignment:** Daily Brent and WTI spot prices are inner-joined on shared EIA trading dates (`8,454` days) so no artificial interpolated prices are introduced on weekends or holidays. Daily GPR is merged via backward `merge_asof` (max 3-day tolerance) to align weekend news onto the matching trading session.
3. **Anomaly Handling (COVID-19 Negative WTI Price):** On **2020-04-20**, WTI Spot Price hit **`-$36.98/bbl`** (and WTI Futures touched **`-$40.32/bbl`** intraday on `2020-04-20` and opened at `-$14.00/bbl` on `2020-04-21`). Rather than silently deleting this genuine market shock, `prepare_data.py` preserves those rows in both `oil_gpr_daily.csv` (`wti_negative_flag = True`) and `oil_ohlc_daily.csv` (`negative_price_flag = True`), while guarding `wti_return` on and immediately after non-positive prices (`NaN`) to prevent infinite or sign-inverted return distortions.
4. **OHLC & Contiguous Monthly Volatility:** Monthly OHLC (`brent_open`, `brent_high`, `brent_low`, `brent_close`) is aggregated directly from daily EIA spot prices across 475 months; realized monthly Brent volatility (`brent_vol_m`) is computed on the full Brent daily series so zero monthly gaps occur (preserving a strictly contiguous monthly series for ARIMA/SARIMAX). Daily Futures OHLCV enforces `low <= min(open, close)` and `high >= max(open, close)` and computes `MA20` / `MA50` moving averages.

---

## 3. Processed Dataset Dictionary (`data/processed/`)

### `oil_gpr_daily.csv` (8,454 rows × 12 columns)
- `date`: Trading date (`YYYY-MM-DD`)
- `brent_price`, `wti_price`: Daily spot crude oil price (USD/barrel)
- `brent_wti_spread`: `brent_price - wti_price` (USD/barrel)
- `brent_return`, `wti_return`: Daily percentage return (guarded for non-positive prices)
- `wti_negative_flag`: Boolean indicator flagging non-positive WTI price (`2020-04-20`)
- `brent_vol_30d`: 30-trading-day rolling annualized volatility (`std * sqrt(252) * 100`, %)
- `volatility_regime`: Historical quantile regime (`Normal` < 75th pct, `Elevated` 75th–90th pct, `Oil Shock` >= 90th pct)
- `gprd`, `gprd_threat`, `gprd_act`: Daily Geopolitical Risk Index (Overall, Threats sub-index, Realized Acts sub-index)

### `oil_gpr_monthly.csv` (475 rows × 29 columns)
- `date`: Month start date (`1987-05-01` to `2026-11-01`)
- `brent_open`, `brent_high`, `brent_low`, `brent_close`, `brent_mean`: Monthly Brent OHLC & average (USD/bbl)
- `wti_open`, `wti_high`, `wti_low`, `wti_close`, `wti_mean`: Monthly WTI OHLC & average (USD/bbl)
- `brent_wti_spread`: Monthly mean Brent–WTI spread (USD/bbl)
- `brent_vol_m`: Realized annualized monthly volatility from daily returns (%)
- `brent_return_m`: Month-over-month Brent average return (%)
- `brent_ma12`: 12-month moving average of Brent price (USD/bbl)
- `volatility_regime`: Monthly volatility regime (`Normal`, `Elevated`, `Oil Shock`)
- `gpr`, `gprt`, `gpra`: Monthly Global Geopolitical Risk Index (Overall, Threats, Acts)
- `gprc_usa`, `gprc_rus`, `gprc_ukr`, `gprc_isr`, `gprc_sau`, `gprc_chn`, `gprc_gbr`, `gprc_deu`, `gprc_fra`, `gprc_jpn`: Country-specific monthly Geopolitical Risk indices

### `oil_ohlc_daily.csv` (5,031 rows × 10 columns)
- `date`, `symbol` (`Brent` / `WTI`), `open`, `high`, `low`, `close`, `volume`, `negative_price_flag`, `ma20`, `ma50`

### `war_events.csv` (6 rows × 7 columns)
- Curated reference metadata for 6 major geopolitical/war shocks (1990 Gulf War, 2001 9/11 & Afghanistan, 2003 Iraq War, 2011 Arab Spring & Libya, 2022 Russia–Ukraine War, 2023 Israel–Hamas & Red Sea Escalation).
