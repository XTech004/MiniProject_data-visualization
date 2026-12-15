# Global Oil Market & War Volatility Monitor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the complete Mini Project 1 package—real EIA + Federal Reserve GPR + Yahoo Finance OHLCV datasets, time-series forecasting pipeline, 10 high-resolution charts (including Line Charts, Comparative Correlation Heatmaps, Pair Plot, and Candlestick Charts), Google Colab notebook, interactive Streamlit dashboard, PowerPoint slides, poster content guide, and 10-minute video script—in `d:\Mini_project` linked to `https://github.com/XTech004/MiniProject_data-visualization.git`.

**Architecture:** A modular Python analytics pipeline (`src/prepare_data.py` → `src/train_forecast.py` → `src/generate_charts.py`) writes deterministic, versioned CSV/JSON/joblib artifacts into `data/processed/` and 300-DPI light-editorial PNGs into `assets/charts/`. Every downstream consumer—the executed Colab notebook (`notebooks/`), the interactive Streamlit dashboard (`app.py` + `src/dashboard_helpers.py`), and the PowerPoint generator (`src/build_slides.py`)—reads from those exact processed artifacts to guarantee 100% numerical parity across all deliverables.

**Tech Stack:** Python 3.14 (`.venv`), `pandas`, `numpy`, `xlrd`, `openpyxl`, `requests`, `statsmodels`, `scikit-learn`, `joblib`, `matplotlib`, `seaborn`, `plotly`, `mplfinance`, `streamlit`, `nbformat`, `nbclient`, `ipykernel`, `python-pptx`, `pytest`.

**Spec:** [2026-12-15-oil-war-volatility-monitor-design.md](file:///d:/Mini_project/docs/superpowers/specs/2026-12-15-oil-war-volatility-monitor-design.md)

## Global Constraints

- Repository `https://github.com/XTech004/MiniProject_data-visualization.git` is public; Colab notebook loads frozen `data/processed/*.csv` from `https://raw.githubusercontent.com/XTech004/MiniProject_data-visualization/main/data/processed/` with automatic local `data/processed/` fallback.
- Authentic open data only: U.S. EIA daily spot (`RBRTEd.xls`, `RWTCd.xls`), Caldara & Iacoviello Fed GPR (`data_gpr_daily_recent.xls`, `data_gpr_export.xls`), and Yahoo Finance Futures daily OHLCV (`BZ=F`, `CL=F`). Zero fabricated prices.
- Mandatory user-requested visualizations across Notebook, Dashboard, and Slides: **Line Charts (Data Trends)**, **Comparative Correlation Heatmaps** (Normal vs. War/High-GPR + Country GPR), **Pair Plot**, and **Candlestick Charts (OHLC)**.
- Language split: Thai prose for Notebook narrative, Slide body copy, Poster content, Video script, and Dashboard Thai context insights; English labels/titles/ticks on charts and technical KPIs to avoid missing-glyph boxes (`□□□`) across Windows, Colab Linux, and Streamlit Cloud Linux.
- Visual theme: Unified clean light financial-editorial palette (crisp off-white/white canvas `#F8FAFC` / `#FFFFFF`, deep slate `#0F172A`, amber-gold `#D97706` for Brent, steel-teal `#0284C7` for WTI, crimson `#DC2626` for War/GPR alerts). Exported PNGs at 300 DPI.
- Strict chronological train/test split (80% / 20%) with lagged features only—zero temporal data leakage.
- All deliverables (Notebook, Dashboard, Slides, Poster brief, Video script) must report identical dataset ranges and model metrics sourced from `data/processed/model_metrics.csv`.

## Review Focus

1. **April 20, 2020 negative WTI price (`-36.98 USD/bbl`):** Naive `pct_change()` or log-return formulas produce infinite or sign-inverted returns around zero/negative prices; `prepare_data.py` must flag `wti_negative_flag` and guard `wti_return` against division-by-zero/sign-flip distortion (pinned in Task 1).
2. **EIA / GPR `.xls` non-standard header rows and trailing blank/note rows:** Both `RBRTEd.xls` (`Data 1` sheet, 2 header skip rows) and `data_gpr_export.xls` contain non-date metadata rows; parsers must coerce dates safely and drop unparseable rows without crashing (pinned in Task 1).
3. **Temporal leakage in lag features and exogenous GPR regressors:** Lagging features after splitting vs. before splitting or using contemporaneous `GPR_t` to predict `Brent_t` inflates accuracy unfairly; only `t-1` and older features may predict `t`, and `train_max_date < test_min_date` must hold (pinned in Task 2).
4. **Empty or single-row filtered slices in Streamlit Dashboard:** When a user drags the date slider to a narrow 1-day range or selects a war event outside the current date filter, KPI deltas and Event Study indexing (`Price_t / Price_0`) must degrade gracefully with informative messages instead of raising `IndexError` or `ZeroDivisionError` (pinned in Task 5).
5. **Cross-deliverable metric drift:** Hardcoding numbers in slides or notebook markdown risks contradicting `model_metrics.csv`; slides and notebook must read metrics dynamically from `data/processed/model_metrics.csv` and tests must verify exact parity (pinned in Tasks 4 & 6).

---

## File Structure Overview

- `requirements.txt` & `.gitignore` & `.streamlit/config.toml` — Reproducible dependencies and Streamlit light-editorial theme.
- `src/prepare_data.py` — Downloads EIA, GPR, and Yahoo Finance OHLCV; cleans, validates, engineers features, exports `data/processed/*.csv`.
- `src/train_forecast.py` — Runs ADF/decomposition/ACF-PACF diagnostics; trains & evaluates 4 chronological models (`Naive`, `ARIMA`, `SARIMAX+GPR`, `GradientBoosting+GPR`); saves metrics, predictions, feature importance, and fitted model.
- `src/generate_charts.py` — Exports 10 publication-grade 300-DPI PNG charts to `assets/charts/`.
- `src/build_notebook.py` — Builds and executes `notebooks/MiniProject1_Oil_War_Analytics.ipynb` via `nbformat` + `nbclient`.
- `src/dashboard_helpers.py` — Pure data-loading, KPI, event-study slicing, correlation-regime splitting, and scenario-prediction helpers for `app.py`.
- `app.py` — Interactive Streamlit + Plotly Dashboard (4 KPIs, 4 sidebar controls, 4 navigation tabs).
- `src/build_slides.py` — Generates `deliverables/MiniProject1_Presentation.pptx` covering all 8 required headings with embedded charts and live metrics.
- `docs/DATA_SOURCES.md`, `deliverables/POSTER_CONTENT.md`, `deliverables/VIDEO_SCRIPT_10MIN.md`, `README.md` — Documentation and submission guides.
- `tests/test_*.py` — Unit and integration test suites for each task.

---

### Task 1: Workspace Setup, Git Init & Data Ingestion/Cleaning Pipeline

**Files:**
- Create: `.gitignore`, `requirements.txt`, `src/__init__.py`, `src/prepare_data.py`, `docs/DATA_SOURCES.md`
- Output: `data/raw/*`, `data/processed/oil_gpr_daily.csv`, `data/processed/oil_gpr_monthly.csv`, `data/processed/oil_ohlc_daily.csv`, `data/processed/war_events.csv`
- Test: `tests/test_prepare_data.py`

**Interfaces:**
- Consumes: Live public HTTP endpoints (`RBRTEd.xls`, `RWTCd.xls`, `data_gpr_daily_recent.xls`, `data_gpr_export.xls`, Yahoo Finance `BZ=F` & `CL=F` v8 chart JSON).
- Produces:
  - `download_raw_data(raw_dir: Path, force: bool = False) -> dict[str, Path]`
  - `parse_eia_spot_xls(path: Path, value_col: str) -> pd.DataFrame` returning columns `["date", value_col]`
  - `parse_gpr_daily_xls(path: Path) -> pd.DataFrame` returning columns `["date", "gprd", "gprd_act", "gprd_threat"]`
  - `parse_gpr_monthly_xls(path: Path) -> pd.DataFrame` returning `["date", "gpr", "gprt", "gpra", ...GPRC_*]`
  - `parse_yahoo_ohlc_json(path: Path, symbol: str) -> pd.DataFrame` returning `["date", "symbol", "open", "high", "low", "close", "volume"]`
  - `build_processed_datasets(raw_dir: Path, out_dir: Path) -> dict[str, Path]` writing:
    - `oil_gpr_daily.csv`: `date, brent_price, wti_price, brent_wti_spread, brent_return, wti_return, wti_negative_flag, brent_vol_30d, volatility_regime, gprd, gprd_threat, gprd_act`
    - `oil_gpr_monthly.csv`: `date, brent_open, brent_high, brent_low, brent_close, brent_mean, wti_open, wti_high, wti_low, wti_close, wti_mean, brent_wti_spread, brent_return_m, brent_vol_m, gpr, gprt, gpra, volatility_regime, gprc_usa, gprc_rus, gprc_ukr, gprc_isr, gprc_sau, gprc_chn, gprc_gbr, gprc_deu` (using whichever `GPRC_*` codes exist in the official XLS, normalized to lowercase)
    - `oil_ohlc_daily.csv`: `date, symbol, open, high, low, close, volume, ma20, ma50`
    - `war_events.csv`: `event_id, event_name, start_date, end_date, region, category, description`

- [ ] **Step 1: Initialize git repo, `.gitignore`, `requirements.txt`, and Python `.venv`**
  - Initialize git (`git init -b main`), add remote `origin https://github.com/XTech004/MiniProject_data-visualization.git`.
  - Create `.gitignore` ignoring `.venv/`, `__pycache__/`, `.pytest_cache/`, `.ipynb_checkpoints/`, `*.pyc`.
  - Create `requirements.txt` with compatible unpinned/min-pinned versions (`pandas`, `numpy`, `xlrd`, `openpyxl`, `requests`, `statsmodels`, `scikit-learn`, `joblib`, `matplotlib`, `seaborn`, `plotly`, `mplfinance`, `streamlit`, `nbformat`, `nbclient`, `ipykernel`, `python-pptx`, `pytest`).
  - Create `.venv` and install `requirements.txt`. Verify `.\.venv\Scripts\python.exe -m pytest --version`.

- [ ] **Step 2: Write failing tests in `tests/test_prepare_data.py`**

```python
from pathlib import Path
import pandas as pd
import numpy as np
from src.prepare_data import (
    build_processed_datasets,
    compute_safe_returns,
    assign_volatility_regime,
    WAR_EVENTS,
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
    assert all({"event_id", "event_name", "start_date", "region"} <= set(e.keys()) for e in WAR_EVENTS)

def test_processed_datasets_schema_and_invariants():
    out = build_processed_datasets(Path("data/raw"), Path("data/processed"))
    daily = pd.read_csv(out["daily"], parse_dates=["date"])
    monthly = pd.read_csv(out["monthly"], parse_dates=["date"])
    ohlc = pd.read_csv(out["ohlc_daily"], parse_dates=["date"])
    assert daily["date"].is_monotonic_increasing
    assert len(daily) > 8000
    assert {"brent_price", "wti_price", "brent_wti_spread", "brent_vol_30d", "volatility_regime", "gprd", "gprd_threat", "gprd_act"} <= set(daily.columns)
    assert daily["wti_negative_flag"].sum() >= 1
    assert len(monthly) > 400
    assert (monthly["brent_low"] <= monthly["brent_high"]).all()
    assert (ohlc["low"] <= ohlc["high"]).all()
    assert set(ohlc["symbol"].unique()) == {"Brent", "WTI"}
```

- [ ] **Step 3: Run tests to verify they fail**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_prepare_data.py -v`
  - Expected: FAIL (`ModuleNotFoundError: No module named 'src.prepare_data'`).

- [ ] **Step 4: Implement `src/prepare_data.py` and run data download + processing**
  - Implement all parser helpers with resilient `.xls` sheet/header inspection (scanning for date column cleanly and coercing unparseable header/footer rows to NaT then dropping), `compute_safe_returns(series: pd.Series) -> tuple[pd.Series, pd.Series]`, `assign_volatility_regime(vol: pd.Series) -> pd.Series` (75th / 90th percentile thresholds), Yahoo Finance `BZ=F` & `CL=F` daily OHLCV (`range=10y&interval=1d`) + `MA20`/`MA50`, and `WAR_EVENTS` metadata table.
  - Run `.\.venv\Scripts\python.exe -m src.prepare_data` to download raw files into `data/raw/` and build `data/processed/*.csv`.

- [ ] **Step 5: Run tests and write `docs/DATA_SOURCES.md`**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_prepare_data.py -v`
  - Expected: All 4 tests PASS.
  - Write `docs/DATA_SOURCES.md` recording exact download date, official citations (EIA, Caldara & Iacoviello 2022 AER, Yahoo Finance), actual row counts, date ranges, missing-value & COVID-19 negative WTI handling notes, and column data dictionaries.

- [ ] **Step 6: Commit Task 1**
  - `git add .gitignore requirements.txt src/__init__.py src/prepare_data.py tests/test_prepare_data.py docs/DATA_SOURCES.md docs/superpowers/ data/raw/ data/processed/`
  - `git commit -m "feat: add EIA, Fed GPR, and OHLCV data ingestion and cleaning pipeline"`

---

### Task 2: Time-Series Diagnostics & Chronological Forecasting Pipeline

**Files:**
- Create: `src/train_forecast.py`
- Output: `data/processed/diagnostics.json`, `data/processed/model_metrics.csv`, `data/processed/forecast_results.csv`, `data/processed/feature_importance.csv`, `data/processed/gb_brent_model.joblib`
- Test: `tests/test_train_forecast.py`

**Interfaces:**
- Consumes: `data/processed/oil_gpr_monthly.csv` from Task 1.
- Produces:
  - `run_diagnostics(monthly_df: pd.DataFrame) -> dict` returning `adf_level`, `adf_diff1`, `acf_lags`, `pacf_lags`, `decomposition_summary`
  - `build_supervised_features(monthly_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]` using strictly lagged predictors (`t-1`, `t-2`, `t-3` of `brent_mean`, `brent_wti_spread`, `brent_vol_m`, `gpr`, `gprt`, `gpra`, plus rolling 3M/6M GPR mean & change)
  - `evaluate_predictions(y_true: pd.Series, y_pred: pd.Series, y_prev: pd.Series) -> dict[str, float]` returning `mae`, `rmse`, `mape`, `directional_accuracy`
  - `train_and_evaluate(monthly_csv: Path, out_dir: Path) -> dict[str, Path]` writing `diagnostics.json`, `model_metrics.csv`, `forecast_results.csv`, `feature_importance.csv`, and `gb_brent_model.joblib` (with metadata dict `{"model": ..., "feature_cols": ..., "latest_row": ...}` for Dashboard Scenario Explorer).

- [ ] **Step 1: Write failing tests in `tests/test_train_forecast.py`**

```python
from pathlib import Path
import json
import joblib
import pandas as pd
from src.train_forecast import build_supervised_features, evaluate_predictions, train_and_evaluate

def test_supervised_features_have_no_contemporaneous_leakage():
    df = pd.read_csv("data/processed/oil_gpr_monthly.csv", parse_dates=["date"])
    feat_df, feature_cols = build_supervised_features(df)
    forbidden = {"brent_mean", "brent_close", "wti_mean", "gpr", "gprt", "gpra"}
    assert forbidden.isdisjoint(set(feature_cols))
    assert all("_lag" in c or "_roll" in c for c in feature_cols)
    assert feat_df["date"].is_monotonic_increasing

def test_evaluate_predictions_metrics_range():
    y_prev = pd.Series([70.0, 75.0, 72.0, 80.0])
    y_true = pd.Series([75.0, 72.0, 80.0, 85.0])
    y_pred = pd.Series([74.0, 73.0, 79.0, 82.0])
    m = evaluate_predictions(y_true, y_pred, y_prev)
    assert m["mae"] > 0 and m["rmse"] >= m["mae"] and m["mape"] > 0
    assert m["directional_accuracy"] == 100.0

def test_train_and_evaluate_outputs_four_models_and_artifacts():
    paths = train_and_evaluate(Path("data/processed/oil_gpr_monthly.csv"), Path("data/processed"))
    metrics = pd.read_csv(paths["metrics"])
    preds = pd.read_csv(paths["predictions"], parse_dates=["date"])
    fi = pd.read_csv(paths["feature_importance"])
    diag = json.loads(paths["diagnostics"].read_text(encoding="utf-8"))
    bundle = joblib.load(paths["model_bundle"])
    assert len(metrics) == 4
    assert {"Naive (Last Month)", "ARIMA", "SARIMAX + GPR", "Gradient Boosting + GPR"} == set(metrics["model"])
    assert (metrics["mae"] > 0).all() and (metrics["mape"] < 50).all()
    assert preds["date"].is_monotonic_increasing and len(preds) >= 60
    assert len(fi) == len(bundle["feature_cols"])
    assert "adf_level" in diag and "adf_diff1" in diag
```

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_train_forecast.py -v`
  - Expected: FAIL (`ModuleNotFoundError: No module named 'src.train_forecast'`).

- [ ] **Step 3: Implement `src/train_forecast.py` and run modeling**
  - Implement strict chronological 80% / 20% train/test split; fit `Naive`, rolling/one-step-ahead `ARIMA(1,1,1)`, `SARIMAX(1,1,1)` with lagged standardized `gpr_lag1`, `gprt_lag1`, `gpra_lag1`, and `GradientBoostingRegressor(random_state=42)` with lagged oil + GPR features (predicting `brent_delta = brent_t - brent_{t-1}` then reconstructing `brent_hat_t = brent_{t-1} + delta_hat` so tree models extrapolate cleanly to high war price levels!).
  - Run `.\.venv\Scripts\python.exe -m src.train_forecast`.

- [ ] **Step 4: Run tests to verify they pass**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_train_forecast.py -v`
  - Expected: All 3 tests PASS.

- [ ] **Step 5: Commit Task 2**
  - `git add src/train_forecast.py tests/test_train_forecast.py data/processed/`
  - `git commit -m "feat: add time-series diagnostics and chronological oil price forecasting models"`

---

### Task 3: Publication-Grade 300-DPI Chart Export Suite

**Files:**
- Create: `src/generate_charts.py`
- Output: 10 PNGs in `assets/charts/`:
  - `01_trend_oil_gpr_timeline.png` (Line Chart: Brent, WTI, 12M MA vs. GPR + shaded wars)
  - `02_war_event_study_line.png` (Line Chart: Indexed `T-30` to `T+90` Brent trajectories across wars)
  - `03_threats_vs_acts.png` (GPR Threats vs. Acts comparison + lag correlation bars)
  - `04_spread_volatility_trend.png` (Line Chart: Brent–WTI Spread & 30-Day Annualized Volatility + Regime thresholds)
  - `05a_correlation_heatmap_regime.png` (Side-by-side Comparative Correlation Heatmap: Normal vs. High-GPR/War)
  - `05b_correlation_heatmap_country.png` (Country-Level GPR `GPRC_*` Correlation Heatmap vs. Oil metrics)
  - `06_regime_distribution.png` (Boxplot/Violin of Oil Returns & Volatility by Regime)
  - `07_pair_plot.png` (`seaborn.pairplot` with KDE diagonals colored by Volatility Regime)
  - `08_candlestick_war_ohlc.png` (Candlestick Chart: Daily Brent Futures OHLCV + MA20/MA50 + Volume for recent war window & Monthly Historical OHLC panel)
  - `09_forecast_comparison.png` (Actual vs. Predicted Line Chart across models + Feature Importance panel)
- Test: `tests/test_generate_charts.py`

**Interfaces:**
- Consumes: `data/processed/*.csv` from Tasks 1–2.
- Produces: `generate_all_charts(data_dir: Path, out_dir: Path) -> dict[str, Path]` returning a dict mapping chart keys to saved PNG paths.

- [ ] **Step 1: Write failing tests in `tests/test_generate_charts.py`**

```python
from pathlib import Path
from src.generate_charts import generate_all_charts, EXPECTED_CHARTS

def test_generate_all_charts_creates_ten_valid_pngs():
    out = generate_all_charts(Path("data/processed"), Path("assets/charts"))
    assert set(out.keys()) == set(EXPECTED_CHARTS)
    for key, path in out.items():
        assert path.exists(), f"Missing {key}"
        raw = path.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Not valid PNG: {path}"
        assert len(raw) > 20_000, f"Chart unexpectedly small: {path}"
```

- [ ] **Step 2: Run test to verify it fails**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_generate_charts.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/generate_charts.py` with unified light financial-editorial palette**
  - Use `#FFFFFF` / `#F8FAFC` background, `#0F172A` text, `#D97706` Brent, `#0284C7` WTI, `#DC2626` War/GPR, `#16A34A` / `#DC2626` candlestick up/down bodies, crisp 300 DPI, clean gridlines, and English chart labels/titles so zero font glyph issues occur.
  - Run `.\.venv\Scripts\python.exe -m src.generate_charts`.

- [ ] **Step 4: Run test and visually inspect key charts via `read_file`**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_generate_charts.py -v`
  - Expected: PASS.
  - Visually verify `01_trend_oil_gpr_timeline.png`, `05a_correlation_heatmap_regime.png`, `07_pair_plot.png`, and `08_candlestick_war_ohlc.png` using `read_file` to ensure zero clipped labels or overlaps.

- [ ] **Step 5: Commit Task 3**
  - `git add src/generate_charts.py tests/test_generate_charts.py assets/charts/`
  - `git commit -m "feat: add 300-DPI chart export suite including heatmaps, pair plot, and candlestick"`

---

### Task 4: Google Colab-Ready Project Notebook

**Files:**
- Create: `src/build_notebook.py`, `notebooks/MiniProject1_Oil_War_Analytics.ipynb`
- Test: `tests/test_notebook.py`

**Interfaces:**
- Consumes: `data/processed/*.csv` (via local fallback or `https://raw.githubusercontent.com/XTech004/MiniProject_data-visualization/main/data/processed/`), `data/processed/model_metrics.csv`.
- Produces: Executed `notebooks/MiniProject1_Oil_War_Analytics.ipynb` containing sections 1, 2.1, 2.2, 2.3 (all 8+ chart types including Line Charts, Comparative Correlation Heatmaps, Pair Plot, Candlestick Chart), 2.4 Thai Data Storytelling, 2.5 Time-Series Diagnostics + Forecasting + Evaluation + Interpretation, 2.6 Interactive Dashboard overview.

- [ ] **Step 1: Write failing tests in `tests/test_notebook.py`**

```python
from pathlib import Path
import nbformat
import pandas as pd

NB_PATH = Path("notebooks/MiniProject1_Oil_War_Analytics.ipynb")

def test_notebook_exists_and_has_no_execution_errors():
    assert NB_PATH.exists()
    nb = nbformat.read(NB_PATH, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 12
    for idx, cell in enumerate(code_cells):
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", f"Cell {idx} error: {out.get('evalue')}"

def test_notebook_covers_all_required_rubric_sections_and_charts():
    nb = nbformat.read(NB_PATH, as_version=4)
    full_text = "\n".join(c.source for c in nb.cells)
    for required in ["2.1", "2.2", "2.3", "2.4", "2.5", "2.6", "Heatmap", "Pair Plot", "Candlestick", "Line Chart", "raw.githubusercontent.com"]:
        assert required in full_text, f"Missing section/keyword: {required}"

def test_notebook_metrics_match_processed_csv():
    metrics = pd.read_csv("data/processed/model_metrics.csv")
    nb = nbformat.read(NB_PATH, as_version=4)
    outputs_text = "\n".join(
        str(out) for c in nb.cells if c.cell_type == "code" for out in c.get("outputs", [])
    )
    for model_name in metrics["model"]:
        assert model_name in outputs_text
```

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_notebook.py -v`
  - Expected: FAIL (`AssertionError`).

- [ ] **Step 3: Implement `src/build_notebook.py`, generate and execute the notebook**
  - Programmatically construct `notebooks/MiniProject1_Oil_War_Analytics.ipynb` using `nbformat`, with self-contained Colab data loader (reads from GitHub raw URL if local `data/processed/` is absent), complete Thai narrative explanations, clean visual code cells (Matplotlib, Seaborn, Plotly), ADF/Decomposition/ACF-PACF diagnostics, and exact 4-model forecasting pipeline matching `src/train_forecast.py`.
  - Execute the notebook cleanly via `nbclient` (`timeout=300`) so every output table and figure is embedded inside `.ipynb`.

- [ ] **Step 4: Run tests to verify they pass**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_notebook.py -v`
  - Expected: All 3 tests PASS.

- [ ] **Step 5: Commit Task 4**
  - `git add src/build_notebook.py notebooks/MiniProject1_Oil_War_Analytics.ipynb tests/test_notebook.py`
  - `git commit -m "feat: create and execute Google Colab-ready analytics notebook"`

---

### Task 5: Interactive Streamlit Dashboard

**Files:**
- Create: `.streamlit/config.toml`, `src/dashboard_helpers.py`, `app.py`
- Test: `tests/test_dashboard.py`

**Interfaces:**
- Consumes: `data/processed/*.csv`, `data/processed/gb_brent_model.joblib`.
- Produces:
  - `load_dashboard_data(data_dir: Path) -> dict`
  - `filter_by_date_range(df: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.DataFrame`
  - `compute_kpis(daily_df: pd.DataFrame) -> dict` (gracefully handles empty or 1-row DataFrames without raising)
  - `compute_event_study(daily_df: pd.DataFrame, events_df: pd.DataFrame, selected_ids: list[str], pre_days: int = 30, post_days: int = 90) -> tuple[pd.DataFrame, pd.DataFrame]`
  - `compute_regime_correlations(monthly_df: pd.DataFrame, high_gpr_quantile: float = 0.75) -> tuple[pd.DataFrame, pd.DataFrame]`
  - `predict_scenario_brent(bundle: dict, gpr_shock_multiplier: float) -> dict[str, float]`
  - `app.py` Streamlit application with 4 KPI cards, sidebar controls, and 4 tabs:
    1. Market Overview, Candlestick & War Timeline (Line Chart + OHLC Candlestick toggle Monthly/Daily + Volatility/Spread)
    2. War Event Study (Multi-war `T-30..T+90` Line Chart + KPI comparison table)
    3. Correlation Heatmaps, Pair Plot & Country Risk (Comparative Normal vs. High-GPR Correlation Heatmaps + Interactive Pair Plot / Scatter Matrix + Country GPR Heatmap + Threats vs. Acts)
    4. Oil Price Forecasting & Scenario Explorer (Actual vs. Predicted Line Chart + Metrics table + Feature Importance + GPR Shock slider).

- [ ] **Step 1: Write failing tests in `tests/test_dashboard.py`**

```python
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest
from src.dashboard_helpers import (
    load_dashboard_data,
    compute_kpis,
    compute_event_study,
    compute_regime_correlations,
    predict_scenario_brent,
)

def test_compute_kpis_handles_empty_and_single_row():
    data = load_dashboard_data(Path("data/processed"))
    empty_kpi = compute_kpis(data["daily"].iloc[0:0])
    assert empty_kpi["has_data"] is False
    one_row_kpi = compute_kpis(data["daily"].iloc[-1:])
    assert one_row_kpi["has_data"] is True
    assert one_row_kpi["brent_delta"] == 0.0

def test_event_study_and_regime_correlations():
    data = load_dashboard_data(Path("data/processed"))
    traj, summary = compute_event_study(data["daily"], data["events"], data["events"]["event_id"].tolist()[:2])
    assert not traj.empty and {"event_name", "rel_day", "indexed_brent"} <= set(traj.columns)
    assert len(summary) == 2
    corr_norm, corr_war = compute_regime_correlations(data["monthly"])
    assert corr_norm.shape == corr_war.shape and corr_norm.shape[0] >= 6

def test_scenario_prediction_responds_to_gpr_multiplier():
    data = load_dashboard_data(Path("data/processed"))
    base = predict_scenario_brent(data["model_bundle"], 1.0)
    shock = predict_scenario_brent(data["model_bundle"], 2.5)
    assert base["predicted_brent"] > 0 and shock["predicted_brent"] > 0

def test_streamlit_app_renders_without_exceptions():
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception
```

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_dashboard.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `.streamlit/config.toml`, `src/dashboard_helpers.py`, and `app.py`**
  - Apply clean light financial-editorial visual design (high-contrast typography, generous spacing, refined KPI card borders, synchronized Plotly palette, Thai contextual subtitle & insights with crisp English chart labels).

- [ ] **Step 4: Run tests and live browser visual check**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_dashboard.py -v`
  - Expected: All 4 tests PASS (including `AppTest` smoke test with zero exceptions).

- [ ] **Step 5: Commit Task 5**
  - `git add .streamlit/config.toml src/dashboard_helpers.py app.py tests/test_dashboard.py`
  - `git commit -m "feat: build interactive Streamlit dashboard with candlestick, heatmaps, pair plot, and forecasting"`

---

### Task 6: Presentation Slides, Poster Brief, 10-Min Video Script & Deployment README

**Files:**
- Create: `src/build_slides.py`, `deliverables/MiniProject1_Presentation.pptx`, `deliverables/POSTER_CONTENT.md`, `deliverables/VIDEO_SCRIPT_10MIN.md`, `README.md`
- Test: `tests/test_deliverables.py`

**Interfaces:**
- Consumes: `assets/charts/*.png`, `data/processed/model_metrics.csv`, `data/processed/oil_gpr_daily.csv`, `data/processed/oil_gpr_monthly.csv`, `data/processed/war_events.csv`.
- Produces:
  - `build_presentation(data_dir: Path, charts_dir: Path, out_path: Path) -> Path` generating a 13-slide widescreen (16:9) PowerPoint deck covering all 8 mandatory rubric headings in Thai + English headers with embedded real charts and live metrics.
  - `deliverables/POSTER_CONTENT.md` structured into the 4 required poster sections with exact verified metrics & chart filenames ready for the Classroom poster template.
  - `deliverables/VIDEO_SCRIPT_10MIN.md` timestamped 0:00–10:00 Thai presentation script + live dashboard demo cues.
  - `README.md` with project overview, Colab open link, local run steps, and Streamlit Community Cloud deployment steps.

- [ ] **Step 1: Write failing tests in `tests/test_deliverables.py`**

```python
from pathlib import Path
import pandas as pd
from pptx import Presentation

def test_pptx_contains_all_eight_required_sections_and_real_metrics():
    pptx_path = Path("deliverables/MiniProject1_Presentation.pptx")
    assert pptx_path.exists()
    prs = Presentation(pptx_path)
    assert len(prs.slides) >= 10
    all_text = "\n".join(
        shape.text for slide in prs.slides for shape in slide.shapes if shape.has_text_frame
    )
    for heading in [
        "Objectives", "Methodology", "Data Analysis", "Visualization",
        "Storytelling", "Forecasting", "Interactive Dashboard", "Summary"
    ]:
        assert heading in all_text, f"Missing required slide section: {heading}"
    metrics = pd.read_csv("data/processed/model_metrics.csv")
    best_mae = f"{metrics['mae'].min():.2f}"
    assert best_mae in all_text
    pic_count = sum(1 for slide in prs.slides for shape in slide.shapes if shape.shape_type == 13)
    assert pic_count >= 6

def test_poster_script_and_readme_exist_with_valid_chart_refs():
    for p in ["deliverables/POSTER_CONTENT.md", "deliverables/VIDEO_SCRIPT_10MIN.md", "README.md"]:
        content = Path(p).read_text(encoding="utf-8")
        assert len(content) > 500
    poster = Path("deliverables/POSTER_CONTENT.md").read_text(encoding="utf-8")
    for chart in ["01_trend_oil_gpr_timeline.png", "05a_correlation_heatmap_regime.png", "07_pair_plot.png", "08_candlestick_war_ohlc.png"]:
        assert chart in poster
```

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_deliverables.py -v`
  - Expected: FAIL (`AssertionError`).

- [ ] **Step 3: Implement `src/build_slides.py` and author `POSTER_CONTENT.md`, `VIDEO_SCRIPT_10MIN.md`, `README.md`**
  - Generate `deliverables/MiniProject1_Presentation.pptx` dynamically reading exact metrics & date ranges from `data/processed/` and embedding charts from `assets/charts/` on clean light financial-editorial slides (generous margins, readable typography, zero text overflow).
  - Author `deliverables/POSTER_CONTENT.md`, `deliverables/VIDEO_SCRIPT_10MIN.md`, and `README.md` with exact verified numbers from `model_metrics.csv` and `oil_gpr_daily.csv`.

- [ ] **Step 4: Run full test suite across the entire repository**
  - Run: `.\.venv\Scripts\python.exe -m pytest -v`
  - Expected: 100% PASS across all test files.

- [ ] **Step 5: Commit Task 6**
  - `git add src/build_slides.py deliverables/ README.md tests/test_deliverables.py`
  - `git commit -m "feat: generate presentation slides, poster brief, 10-min video script, and README"`
