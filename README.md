# Global Oil Market & War Volatility Monitor

**Mini Project 1: Data Visualization and Analytics (Semester 2/2569)**  
An end-to-end data analytics, time-series forecasting, and interactive dashboard project examining how war threats and military conflicts (**Federal Reserve Geopolitical Risk Index**) impact global crude oil prices (**U.S. EIA Brent & WTI**) and market volatility across nearly 40 years (**1987–2026**).

---

## Quick Links
- **Open Project Notebook in Google Colab:**  
  `https://colab.research.google.com/github/XTech004/MiniProject_data-visualization/blob/main/notebooks/MiniProject1_Oil_War_Analytics.ipynb`
- **Interactive Dashboard Entrypoint:** `app.py` (Streamlit + Plotly — see deployment steps below for live URL)
- **Data Provenance & Dictionary:** [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md)

---

## Key Empirical Highlights (1987–2026)
- **Regime Shift in Comparative Correlation Heatmap:** Under normal geopolitical conditions (`GPR < 114.5`), GPR–Volatility correlation is **`r = -0.18`**, but during High-GPR / War regimes (`GPR >= 114.5`) it surges to **`r = +0.57`** (`GPR Threats: +0.53`, `GPR Acts: +0.48`).
- **War Event Study (`T-30` to `T+90` trading days):**
  - *Gulf War (1990):* Peak Brent surge **`+86.3%`** in 39 trading days (Max 30d Volatility `93.2%`).
  - *Russia–Ukraine War (2022):* Peak Brent surge **`+31.5%`** in just **8 trading days** (Max 30d Volatility `81.4%`).
  - *9/11 & Afghanistan (2001):* Aviation demand shock pulled Brent `-10.9%` at `T+90` while volatility spiked to **`95.7%`**.
- **Chronological Forecasting (20% Out-of-Sample Test: 2019–2026, 94 Months, Zero Leakage):**
  - **ARIMA(1,1,1):** Lowest point error (**MAE `$6.14`**, **RMSE `$8.54`**, **MAPE `8.57%`**).
  - **Gradient Boosting + GPR & SARIMAX + GPR:** Tied highest Up/Down **Directional Accuracy (`58.51%`)**, with Gradient Boosting + GPR ranking #2 in RMSE (**`$8.63`** vs. Naive `$8.73`) and powering the live **GPR Shock Scenario Explorer** on the dashboard.

---

## Project Structure

```text
├── app.py                                      # Interactive Streamlit + Plotly Dashboard
├── requirements.txt                            # Python dependencies
├── .streamlit/config.toml                      # Unified light financial-editorial theme
├── src/
│   ├── prepare_data.py                         # Download & clean EIA, Fed GPR, Yahoo OHLCV
│   ├── train_forecast.py                       # ADF/ACF diagnostics & 4 chronological models
│   ├── generate_charts.py                      # Export 10 high-res 300-DPI PNG charts
│   ├── build_notebook.py                       # Build & execute Colab-ready .ipynb
│   ├── dashboard_helpers.py                    # Pure data/KPI/event-study/scenario helpers
│   └── build_slides.py                         # Generate 12-slide presentation .pptx
├── data/
│   ├── raw/                                    # Raw official EIA, Fed GPR & Yahoo files
│   └── processed/                              # Clean CSVs, model metrics, forecasts & joblib
├── notebooks/
│   └── MiniProject1_Oil_War_Analytics.ipynb    # Executed Google Colab Notebook
├── assets/charts/                              # 10 exported 300-DPI charts (Line, Candlestick, Heatmaps, Pair Plot)
├── deliverables/
│   ├── MiniProject1_Presentation.pptx          # 8-section presentation slides
│   ├── POSTER_CONTENT.md                       # Poster copy & chart guide for Classroom template
│   └── VIDEO_SCRIPT_10MIN.md                   # 10-minute presentation script & demo guide
├── docs/DATA_SOURCES.md                        # Formal dataset citations & data dictionary
└── tests/                                      # Automated pytest verification suite
```

---

## Local Setup & Execution

```powershell
# 1. Create virtual environment & install packages
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. (Optional) Re-run full analytics pipeline
.\.venv\Scripts\python.exe -m src.prepare_data
.\.venv\Scripts\python.exe -m src.train_forecast
.\.venv\Scripts\python.exe -m src.generate_charts

# 3. Launch Interactive Dashboard locally
.\.venv\Scripts\streamlit.exe run app.py

# 4. Run full automated test suite
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Deploy Interactive Dashboard Free (Streamlit Community Cloud)

1. Push this repository to GitHub (`https://github.com/XTech004/MiniProject_data-visualization.git`, `main` branch).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with your GitHub account.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Select:
   - **Repository:** `XTech004/MiniProject_data-visualization`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Click **Deploy!** Within ~2 minutes you will receive a permanent public URL (`https://...streamlit.app`) ready for submission.
