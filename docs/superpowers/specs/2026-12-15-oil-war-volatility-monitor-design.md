# Design Spec: Global Oil Market & War Volatility Monitor

**Project:** Mini Project 1 — Data Visualization and Analytics (Semester 2/2569)  
**Repository:** `https://github.com/XTech004/MiniProject_data-visualization.git` (`d:\Mini_project`)  
**Date:** 2026-12-15  
**Language of deliverables:** Thai prose with standard English technical/financial terms (matching the course instructions).

---

## 1. Intent & Why

Energy investors and commodity analysts frequently react to war headlines, yet it is hard to quantify at a glance **how much**, **how fast**, and **for how long** geopolitical conflicts actually move global crude oil prices and market volatility.

This project fulfills **Mini Project 1: Data Visualization and Analytics (50% course weight)** by building a cohesive, end-to-end analytics pipeline, forecasting model, interactive web dashboard, and presentation package around one sharp question:

> *"How do war threats and realized military conflicts drive global crude oil prices (Brent & WTI) and market volatility—and can Geopolitical Risk signals improve short-horizon oil price forecasting?"*

**Target Users (Stakeholders):** Energy-sector investors, portfolio risk managers, and commodity market analysts who monitor geopolitical risk and crude oil volatility to time hedging, risk exposure, and market analysis.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Full rubric coverage (50%):** Deliver tightly aligned artifacts across all 6 required deliverables:
  1. Cleaned Dataset (`.csv`) + Data Source & Provenance document (`DATA_SOURCES.md`).
  2. Google Colab-compatible Jupyter Notebook (`.ipynb`) covering Data Collection, Preparation, Visualization, Storytelling, Forecasting, and Dashboard preparation.
  3. Interactive Dashboard (`app.py`, Streamlit + Plotly) ready to run locally and deploy free on Streamlit Community Cloud for a live submission URL.
  4. Presentation Slides (`.pptx`, exportable to `.pdf`) covering all 8 required course headings.
  5. Poster Content & Layout Guide (`POSTER_CONTENT.md` — structured to paste directly into the Classroom poster template, since the student has the official template in Classroom).
  6. 10-minute Presentation Video Script & Demo Walkthrough (`VIDEO_SCRIPT_10MIN.md`).
- **Authentic, verifiable open data:** Pull real historical data directly from authoritative public institutions (U.S. EIA + Caldara & Iacoviello Federal Reserve GPR Index)—zero fabricated or synthetic prices.
- **Clarity for a 10-minute presentation:** Every chart, metric, and dashboard view tells a clear, easy-to-explain story without unnecessary academic clutter.

### Non-Goals
- Real-time intraday trading signals, brokerage execution, or financial investment advice.
- Domestic Thai retail pump-price modeling or USD/THB logistics cost simulation (explicitly deferred when choosing Approach 2 over Approach 1).
- Designing the final Classroom Poster `.pptx`/Canva file from scratch without the instructor's Classroom template (we provide structured poster copy, KPI highlights, and high-res exported charts ready to drop into the template).
- Recording the 10-minute student video (the student records themselves in uniform per course rules).

### Anti-Goals (Failure Modes to Avoid)
- **Data leakage in forecasting:** Never shuffle time-series rows or use future values when training/evaluating models; strictly use chronological train/test splits and properly lagged exogenous features.
- **Disconnected deliverables:** The Notebook charts, model metrics, Dashboard numbers, Slides, and Video Script must all report the **exact same dataset version and metrics**—never conflicting numbers.
- **Broken Colab / Deployment:** The `.ipynb` must run cleanly in Google Colab without relying on local Windows paths (loads cleanly from GitHub raw URLs or included `data/` fallback), and `app.py` must deploy cleanly on Streamlit Community Cloud with pinned `requirements.txt`.
- **Chart junk or unreadable visuals:** Avoid cluttered multi-axis plots, tiny text, or unannotated war timelines.

---

## 3. Constraints

- **Course Rubric Weights:**
  - Data pipeline, Visualization, Storytelling, Forecasting, Dashboard: **30%** (highest priority)
  - Completeness & on-time submission: **5%**
  - Alignment with course concepts & theory: **5%**
  - Practical value to target users: **5%**
  - Visual design, aesthetics, and usability: **5%**
- **Submission Formats:** `.csv` + source reference, `.ipynb` (+ Colab URL), `.py` (+ live Dashboard URL), `.pptx`/`.pdf`, Poster content (+ exported visuals for Classroom template), Video script (10 min).
- **Environment:** Workspace is `d:\Mini_project` (currently empty; to be initialized and linked to `https://github.com/XTech004/MiniProject_data-visualization.git`, verified **public** via GitHub API). Local Python is 3.14.2; a dedicated virtual environment (`.venv`) should be used so package versions stay reproducible and compatible with Streamlit Community Cloud (Python 3.11/3.12 runtime) and Google Colab.
- **Data Parity & Public Repo Distribution:** Because the repository is **public**, the Google Colab notebook loads the frozen `data/processed/*.csv` snapshots directly from `https://raw.githubusercontent.com/XTech004/MiniProject_data-visualization/main/data/processed/...` (with local `data/processed/` fallback). This guarantees that Notebook, Dashboard, Slides, Poster, and Video Script report 100% identical numbers even if upstream EIA/GPR endpoints update later.
- **Public Data Endpoint Constraint (verified live):**
  - `fred.stlouisfed.org` timed out during recon; therefore we use **U.S. EIA direct `.xls` endpoints** (`RBRTEd.xls`, `RWTCd.xls` — verified HTTP 200), **Matteo Iacoviello's official GPR `.xls` endpoints** (`data_gpr_export.xls`, `data_gpr_daily_recent.xls` — verified HTTP 200), and **Yahoo Finance Futures OHLCV endpoints** (`BZ=F`, `CL=F` — verified HTTP 200, supplying true daily Open/High/Low/Close/Volume for recent-war Candlestick charts), all committed as raw + cleaned CSV snapshots in `data/` so Colab and Streamlit never break if an upstream site has temporary downtime.
- **Language & Typography Split `[Agent call]`:**
  - **Thai prose** for all Notebook explanations/storytelling, Slide body text, Poster content, Video script, and Dashboard Thai context subtitles/insights.
  - **English chart labels, axis ticks, and Dashboard technical KPI/control labels** so charts render cleanly with zero missing-glyph boxes (`□□□`) across Windows, Google Colab Linux, and Streamlit Community Cloud Linux without fragile cross-OS font hacks.
- **Visual Theme `[Agent call]`:** Unified **clean light financial-editorial palette** (crisp white/off-white canvas, deep slate text, amber-gold for Brent, steel-teal for WTI, crimson for War/GPR alerts) across Streamlit Dashboard, Notebook charts, Slides, and 300-DPI exported PNGs (`assets/charts/`), so exported charts drop seamlessly into slides and any Classroom poster template without dark-box mismatch.

---

## 4. Approaches Considered

| Approach | Summary | Tradeoffs | Decision |
|---|---|---|---|
| **1. Geopolitical Oil Shock & Thai Logistics Cost Radar** | EIA Brent/WTI + Fed GPR + USD/THB converted to Thai Baht/liter with a logistics What-if Cost Simulator for Thai fleet operators. | Strong local Thai utility, but requires merging 3 heterogeneous sources and adding FX assumptions that complicate the core story. | Not chosen |
| **2. Global Oil Market & War Volatility Monitor** | EIA Brent & WTI + Fed GPR Index (Global, Threats, Acts, Country-level) for energy investors & commodity analysts; focuses on price impact, rolling volatility, Brent–WTI spread, and GPR-augmented Brent forecasting. | Clean 2-source pipeline, intuitive financial narrative, strong historical depth (~40 years), easy to explain in 10 minutes; less tied to domestic Thai retail fuel prices. | **Selected by user** |
| **3. Early Warning Oil Shock Classifier** | Pure classification predicting whether next month experiences a >10% oil price spike from GPR Threats. | Sharp classification framing, but severe class imbalance (rare shocks) makes evaluation noisier and limits exploratory dashboard storytelling. | Not chosen |

**Why Approach 2 was selected:** The user chose Approach 2 because it is **clean, intuitive, and easy to understand and present** while still delivering institutional-grade data, compelling war event-study storytelling, solid time-series forecasting, and an interactive investor dashboard.

---

## 5. Detailed Design

*(Items agreed with user are marked **[User decision]**; concrete technical/product defaults filled in by the agent are marked **[Agent call]**.)*

### 5.1 Data Architecture & Sources
- **[User decision]** Two authoritative global datasets:
  1. **U.S. Energy Information Administration (EIA) — Spot Crude Oil Prices:**
     - Brent Europe Daily Spot FOB (`RBRTEd.xls`, 1987–present)
     - WTI Cushing Daily Spot (`RWTCd.xls`, 1986–present)
  2. **Geopolitical Risk (GPR) Index — Dario Caldara & Matteo Iacoviello (Federal Reserve Board):**
     - Daily GPR (`data_gpr_daily_recent.xls`: `GPRD`, `GPRD_THREAT`, `GPRD_ACT`)
     - Monthly GPR & Country-specific GPR (`data_gpr_export.xls`: `GPR`, `GPRT`, `GPRA`, `GPRC_*` for major economies/conflict regions such as USA, Russia, Ukraine, Israel, Saudi Arabia, China, UK, Germany, etc.)
  3. **[Agent call for Candlestick Chart] Yahoo Finance Crude Oil Futures Daily OHLCV (`BZ=F` Brent Futures & `CL=F` WTI Futures):**
     - Supplies authentic daily `Open`, `High`, `Low`, `Close`, `Volume` for daily Candlestick charts around recent conflicts (2020–present), complementing **Monthly OHLC** aggregated from EIA daily spot prices (1987–present) for multi-decade Candlestick analysis.
- **[Agent call] Data Pipeline & Saved Snapshots:**
  - A reproducible ingestion & cleaning script `src/prepare_data.py` downloads raw files, parses dates cleanly, handles missing trading days (forward-fill alignment on calendar vs. trading days documented transparently—primary analytical table uses **EIA trading days** merged with exact/forward-filled daily GPR so no artificial price rows are invented), removes/flags anomalies (specifically noting the historic April 20, 2020 negative WTI price `-36.98 USD/bbl` during COVID-19 rather than silently deleting it—documenting it in Data Cleaning!), and outputs clean CSVs into `data/processed/`:
    - `oil_gpr_daily.csv` — Daily trading-day master table (Brent, WTI, Brent–WTI Spread, Daily Returns, 30-day Annualized Rolling Volatility, GPRD, GPRD_THREAT, GPRD_ACT, Volatility Regime label).
    - `oil_gpr_monthly.csv` — Monthly master table (Monthly avg/max/OHLC Brent & WTI, monthly return, realized monthly volatility, GPR, GPRT, GPRA, and key Country GPR columns `GPRC_*`).
    - `oil_ohlc_daily.csv` — Daily OHLCV futures data (`BZ=F`, `CL=F`) for detailed daily Candlestick charts + volume bars.
    - `war_events.csv` — Curated metadata table of major geopolitical/war events (event name, start date, region, category, brief description) used consistently across the Notebook, Dashboard, and Slides.
  - **[Agent call] Curated Major War Events (for Event Study):**
    1. Gulf War / Iraq Invasion of Kuwait (`1990-08-02`)
    2. 9/11 Attacks & Afghanistan War (`2001-09-11`)
    3. Iraq War Invasion (`2003-03-20`)
    4. Arab Spring / Libyan Civil War (`2011-02-15`)
    5. Russia–Ukraine Full-Scale Invasion (`2022-02-24`)
    6. Israel–Hamas / Middle East Escalation (`2023-10-07`)
    *(Plus any major 2024–2026 Middle East escalation peak visible in the latest downloaded EIA/GPR data.)*

### 5.2 Feature Engineering & Analytical Definitions **[Agent call]**
- `brent_wti_spread = brent_price - wti_price`
- `brent_return = pct_change(brent_price)` (and same for WTI)
- `brent_vol_30d = rolling_std(brent_return, 30) * sqrt(252) * 100` (annualized 30-day volatility %)
- **Volatility Regime (for visual storytelling & dashboard risk badge):** Quantile-based regimes computed on historical `brent_vol_30d`:
  - `Normal` (< 75th percentile)
  - `Elevated Risk` (75th–90th percentile)
  - `Oil Shock / High Volatility` (> 90th percentile)
- **Event Study Indexing:** For each curated war event `t = 0`, extract trading days `[-30, +90]` and normalize `Indexed Price = (Price_t / Price_0) * 100` so events from different decades/price levels can be compared directly on one chart.

### 5.3 Project Notebook (`notebooks/MiniProject1_Oil_War_Analytics.ipynb`)
- **[User decision]** Jupyter Notebook compatible with Google Colab covering all required sections in Thai + English technical labels.
- **[Agent call] Exact Section Structure (mapped 1:1 to rubric Section 2.1–2.6):**
  1. **Project Overview, Target Users & Objectives** (Markdown)
  2. **2.1 Data Collection** — Source provenance table (EIA & Fed GPR), download/load from GitHub raw URL (with local fallback), dataset dimensions & date range.
  3. **2.2 Data Preparation** — Schema inspection, missing value audit (market holidays vs. GPR daily coverage), duplicate check, outlier audit (explicitly analyzing COVID-19 negative WTI anomaly), feature engineering, saving/verifying clean dataset.
  4. **2.3 Data Visualization (EDA)** — At least 6 clear, publication-grade visualizations (Plotly/Matplotlib, also exported as 300-DPI light-background PNGs to `assets/charts/` for Slides & Poster):
     - Chart 1 **[User decision — Mandatory Highlight]: Data Trend Line Chart** — Multi-decade Historical Trend Line Chart of Brent & WTI Crude Oil Prices (with 12-month Moving Average trendline) overlaid with the GPR Index and shaded major war periods.
     - Chart 2 **[User decision — Trend Line Chart]: War Event Study Line Chart** — Indexed Brent Price Trend Trajectory (`T-30` to `T+90` days) across major wars + summary KPI table (Peak % gain, days to peak).
     - Chart 3: **Threats vs. Acts** — Trend & lag correlation comparison showing whether `GPRD_THREAT` or `GPRD_ACT` drives sharper immediate volatility/price spikes.
     - Chart 4: Brent–WTI Spread & 30-Day Annualized Volatility Trend Line Chart across Volatility Regimes (Normal / Elevated / Oil Shock).
     - Chart 5 **[User decision — Mandatory Highlight]: Comparative Correlation Heatmaps** — (a) Full-sample vs. War/High-GPR period side-by-side Correlation Heatmap of core market & risk variables (`Brent`, `WTI`, `Spread`, `Monthly Return`, `Volatility`, `GPR`, `GPR Threats`, `GPR Acts`), and (b) Country-Level Geopolitical Risk (`GPRC_*`) Correlation Heatmap with Brent/WTI returns & volatility.
     - Chart 6: Regime Distribution Boxplot/Violin of Oil Returns & Volatility during High-GPR vs. Normal-GPR periods.
     - Chart 7 **[User decision — Mandatory Highlight]: Pair Plot** — Multivariate Pair Plot (`seaborn.pairplot` with KDE diagonals, color-coded by Market/War Regime: `Normal` vs. `Elevated` vs. `Oil Shock`) across key variables (`Brent Price`, `WTI Price`, `Brent–WTI Spread`, `30-Day Volatility`, `GPR Index`, `GPR Threats`, `GPR Acts`) to reveal pairwise distributions, clusters, and non-linear relationships.
     - Chart 8 **[User decision — Mandatory Highlight]: Candlestick Chart (OHLC)** — Financial Candlestick Chart with Moving Average overlays (`MA20` / `MA50`), volume subplot (for daily Futures `BZ=F` / `CL=F` during major recent wars like Russia–Ukraine 2022 & Middle East escalations), and Monthly OHLC Candlestick view across the full historical timeline, highlighting intra-period price swings and war shock wicks.
  5. **2.4 Data Storytelling** — Structured narrative synthesizing 3–4 key investor takeaways backed directly by the charts (including what changes in correlation structure during war regimes), plus actionable guidance for energy investors.
  6. **2.5 Data Forecasting** —
     - **[Agent call] Theory & Diagnostic Rigor (5% rubric alignment):** Include standard time-series diagnostic checks before modeling — **ADF (Augmented Dickey-Fuller) Stationarity Test**, **Time-Series Decomposition (Trend / Seasonal / Residual)**, and **ACF / PACF plots** — so course theory is clearly demonstrated.
     - **[Agent call] Forecasting Target & Design:** Predict **monthly average Brent crude oil price** (`t+1` one-step-ahead forecasting) on the full ~460+ month series from 1987–present, using a strict chronological 80% Train / 20% Test split covering the recent war-heavy period (including Russia–Ukraine & Middle East escalations) as the out-of-sample test set.
     - Why monthly? Monthly aligns cleanly with both Global GPR (`GPR`, `GPRT`, `GPRA`) and Country GPR (`GPRC_*`), avoids weekend/holiday noise, gives a clean ~8-year recent test period including Russia–Ukraine & Middle East escalations, and produces clean interpretable Actual vs. Predicted charts for investors.
     - **Models Compared (all strictly chronological, no leakage):**
       1. *Naive Baseline* (Last month's price: `y_hat_t = y_{t-1}`)
       2. *ARIMA* (Price-only time series baseline)
       3. *SARIMAX / ARIMAX with GPR* (Adding lagged `GPR`, `GPRT`, `GPRA` as exogenous regressors)
       4. *Gradient Boosting / XGBoost (or Random Forest) Regressor* with lagged Brent prices, Brent–WTI spread, lagged volatility, and lagged GPR features + Feature Importance plot.
     - **Evaluation Metrics:** `MAE`, `RMSE`, `MAPE (%)`, and `Directional Accuracy (%)` (did the model correctly predict Up vs. Down month-over-month—crucial for investors!).
     - Save model evaluation summary (`data/processed/model_metrics.csv`) and test-set predictions (`data/processed/forecast_results.csv`) so the Dashboard displays the exact same numbers as the Notebook.
  7. **2.6 Interactive Dashboard Summary** — Overview of the Streamlit app architecture, KPIs, interactive controls, and live link placeholder.

### 5.4 Interactive Dashboard (`app.py`)
- **[User decision]** Built with Python **Streamlit + Plotly**, deployable to Streamlit Community Cloud for a live public URL.
- **[Agent call] Information Architecture & Controls:**
  - **Visual Aesthetic:** Clean, refined **light financial-editorial** theme (crisp white/off-white background, deep slate typography, amber-gold for Brent, steel-teal for WTI, crimson for War/GPR alerts; custom CSS polish, clear hierarchy, zero clutter — matching exported charts, slides, and poster).
  - **Sidebar Global Controls:**
    - Date Range Slider (1987–latest)
    - Oil Benchmark Toggle (Brent / WTI / Both)
    - Major War Event Quick-Jump Selector
    - GPR Component Selector (`GPR Overall`, `Threats`, `Acts`)
  - **Top KPI Strip (4 KPI Cards):**
    - Latest Brent Price (`$/bbl` + MoM/YoY delta)
    - Latest WTI Price & Brent–WTI Spread (`$/bbl`)
    - Current 30-Day Annualized Volatility (`%`) + **Volatility Regime Badge** (`Normal` / `Elevated` / `Oil Shock`)
    - Latest GPR Index Level (with historical percentile)
  - **4 Organized Navigation Tabs:**
    1. **Market Overview, Candlestick & War Timeline `[User decision highlight]`:** Interactive dual-axis Brent/WTI Trend Line Chart vs. GPR with annotated war zones, an interactive **OHLC Candlestick Chart** (toggle between Monthly Historical OHLC 1987–present and Daily Futures OHLCV with Moving Averages & Volume), plus Volatility & Brent–WTI Spread panel.
    2. **War Event Study:** Select 1 or more historical wars to overlay normalized `T-30` to `T+90` price trajectories + comparison metrics table (Peak % surge, Max Volatility, Days to Peak).
    3. **Correlation Heatmaps, Pair Plot & Country Risk `[User decision highlight]`:** Side-by-side **Comparative Correlation Heatmap** (Normal vs. High-GPR/War periods across Brent, WTI, Spread, Volatility, GPR, Threats, Acts), an interactive **Pair Plot / Scatter Matrix** colored by Volatility Regime, plus **Country-Level GPR (`GPRC_*`) Correlation Heatmap** & Threats vs. Acts breakdown.
    4. **Oil Price Forecasting:** Interactive Actual vs. Predicted chart across all 4 models, model comparison metric cards/table (MAE, RMSE, MAPE, Directional Accuracy), Feature Importance bar chart, and an interactive **Scenario Explorer** (adjusting GPR shock level to inspect the ML model's sensitivity on next-month predicted Brent price).

### 5.5 Presentation & Submission Package
- **[User decision]** Prepare full supporting materials alongside Notebook & Dashboard:
  1. **Data Sources Document (`docs/DATA_SOURCES.md`):** Formal citation of EIA and Caldara & Iacoviello (2022, *American Economic Review*) GPR Index, URLs, download date, schema dictionary.
  2. **Presentation Slides (`deliverables/MiniProject1_Presentation.pptx`):** Visually cohesive, presentation-ready PowerPoint deck generated via `python-pptx` embedding the exact exported high-res charts, covering all **8 mandatory course headings**:
     1. Project Objectives & Target Users
     2. Methodology
     3. Data Analysis & Preparation
     4. Data Visualization Results
     5. Data Storytelling
     6. Forecasting Results
     7. Interactive Dashboard Development
     8. Summary & Investor Recommendations
  3. **Project Poster Brief (`deliverables/POSTER_CONTENT.md` + `assets/charts/`):** Concise Thai/English text blocks for all 4 poster sections (Objectives, Methodology, Key Findings, Outcomes & Contributions) + high-res chart PNGs ready to paste into the instructor's Classroom poster template.
  4. **10-Minute Video Script (`deliverables/VIDEO_SCRIPT_10MIN.md`):** Timestamped Thai speaking script + exact slide cues + live dashboard click-by-click demo checklist timed to 10 minutes.
  5. **Repository & Deployment Docs (`README.md`):** Setup instructions, Colab open badge/guide, and step-by-step Streamlit Community Cloud deployment guide so the student can publish the live Dashboard URL in 2 minutes.

---

## 6. Repository Layout **[Agent call]**

```text
d:\Mini_project\
├── README.md
├── requirements.txt
├── app.py                                      # Interactive Streamlit Dashboard
├── src/
│   ├── prepare_data.py                         # Download, clean, engineer features -> data/processed/
│   ├── train_forecast.py                       # Train & evaluate forecasting models -> metrics & predictions
│   └── build_slides.py                         # Generate presentation .pptx with real charts & metrics
├── data/
│   ├── raw/                                    # Raw downloaded EIA & GPR files
│   └── processed/                              # Cleaned CSVs, war_events.csv, model_metrics.csv, forecast_results.csv
├── notebooks/
│   └── MiniProject1_Oil_War_Analytics.ipynb    # Google Colab-ready Project Notebook
├── assets/
│   └── charts/                                 # High-res PNG charts exported for Slides & Poster
├── deliverables/
│   ├── MiniProject1_Presentation.pptx          # 8-section presentation slides
│   ├── POSTER_CONTENT.md                       # Poster copy & chart mapping for Classroom template
│   └── VIDEO_SCRIPT_10MIN.md                   # 10-minute presentation script & live demo guide
└── docs/
    ├── DATA_SOURCES.md                         # Formal dataset provenance & data dictionary
    └── superpowers/specs/
        └── 2026-12-15-oil-war-volatility-monitor-design.md
```

---

## 7. Left to the Builder

- Exact hyperparameter choices (ARIMA `(p,d,q)` selection via AIC, GradientBoosting/XGBoost tree depth & learning rate) as long as evaluation uses strict chronological splitting with zero leakage.
- Exact CSS styling, Plotly color palette, font choices, and responsive layout refinements in `app.py` and `build_slides.py` (following clean financial-editorial visual design principles).
- Graceful handling of minor column-name variations when parsing the live EIA and GPR `.xls` files (inspecting actual sheet/column headers at runtime in `prepare_data.py`).
- Choice between `xgboost` vs. `scikit-learn`'s `HistGradientBoostingRegressor` / `GradientBoostingRegressor` if Python 3.14 wheel compatibility requires a pure-sklearn alternative (must still document the exact algorithm used across Notebook, Dashboard, and Slides).
