"""Build and execute the Google Colab-ready Mini Project 1 Jupyter Notebook."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

RAW_GITHUB_BASE = (
    "https://raw.githubusercontent.com/XTech004/MiniProject_data-visualization/main/data/processed"
)


def create_notebook() -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["colab"] = {"name": "MiniProject1_Oil_War_Analytics.ipynb", "provenance": []}

    cells = [
        new_markdown_cell(
            """# Mini Project 1: Global Oil Market & War Volatility Monitor
## การวิเคราะห์ผลกระทบความเสี่ยงสงครามและภูมิรัฐศาสตร์ (GPR) ต่อตลาดน้ำมันดิบโลก (Brent & WTI)

**รายวิชา:** Data Visualization and Analytics (ภาคการศึกษาที่ 2/2569)  
**GitHub Repository:** `https://github.com/XTech004/MiniProject_data-visualization`

---

### 1. การเลือกชุดข้อมูลและกลุ่มผู้ใช้งานเป้าหมาย (Dataset Selection & Target Users)
- **กลุ่มผู้ใช้งานเป้าหมาย (Target Users / Stakeholders):** นักลงทุนในกองทุนพลังงาน, ผู้บริหารความเสี่ยงพอร์ตลงทุน (Portfolio Risk Managers) และนักวิเคราะห์ตลาดสินค้าโภคภัณฑ์ (Commodity Analysts)
- **คำถามหลักของโครงงาน:** เมื่อเกิดความตึงเครียดทางภูมิรัฐศาสตร์หรือสงคราม ราคาน้ำมันดิบโลก (Brent & WTI) และความผันผวนของตลาดตอบสนองแรงแค่ไหน นานเพียงใด และสัญญาณดัชนีสงคราม (GPR) ช่วยพยากรณ์ทิศทางราคาน้ำมันได้ดีขึ้นหรือไม่?
- **วัตถุประสงค์และประโยชน์ที่คาดว่าจะได้รับ:**
  1. วิเคราะห์เปรียบเทียบรูปแบบการพุ่งตัวของราคาและความผันผวนในสงครามใหญ่ย้อนหลังเกือบ 40 ปี (1987–2026)
  2. เปรียบเทียบโครงสร้างความสัมพันธ์ของตลาดน้ำมันในช่วงปกติ vs. ช่วงสงคราม (Correlation Heatmap & Pair Plot) และพฤติกรรมราคาแบบแท่งเทียน (Candlestick)
  3. พัฒนาและประเมินแบบจำลองพยากรณ์ราคาน้ำมันดิบ Brent แบบไม่ให้ข้อมูลรั่วไหล (Chronological Forecasting) โดยผนวกดัชนี Geopolitical Risk
  4. พัฒนาแดชบอร์ดเชิงโต้ตอบ (`app.py` ด้วย Streamlit + Plotly) เพื่อให้ผู้ใช้งานสำรวจเหตุการณ์และจำลองผลกระทบจากระดับความเสี่ยงสงครามได้จริง"""
        ),
        new_markdown_cell(
            """---
## 2.1 การรวบรวมข้อมูล (Data Collection)

ชุดข้อมูลทั้งหมดมาจากแหล่งข้อมูลเปิดระดับสถาบันที่มีความน่าเชื่อถือสูง 3 แหล่ง (รายละเอียดและเอกสารอ้างอิงเต็มอยู่ใน `docs/DATA_SOURCES.md`):

| แหล่งข้อมูล | เจ้าของข้อมูล | ขอบเขตข้อมูล | วิธีการรวบรวม |
|---|---|---|---|
| **Europe Brent & WTI Spot Prices** | U.S. Energy Information Administration (EIA) | 1987-05-20 ถึง 2026-12-08 (8,454 วันทำการ) | ดาวน์โหลดไฟล์ทางการ `RBRTEd.xls`, `RWTCd.xls` |
| **Geopolitical Risk Index (GPR Daily & Monthly/Country)** | Dario Caldara & Matteo Iacoviello (Federal Reserve Board, *AER 2022*) | รายวัน 1987–2026 และรายเดือน 475 เดือน (รวม 10 ประเทศสำคัญ) | ดาวน์โหลดไฟล์ทางการ `data_gpr_daily_recent.xls`, `data_gpr_export.xls` |
| **Crude Oil Futures Daily OHLCV (`BZ=F`, `CL=F`)** | Yahoo Finance / ICE & NYMEX Futures Feed | 2016-12-15 ถึง 2026-12-15 (5,031 แถว) | ดึงข้อมูลราคา Open/High/Low/Close/Volume สำหรับกราฟแท่งเทียน |

โค้ดด้านล่างรองรับทั้งการรันในเครื่อง (Local) และบน **Google Colab** โดยจะโหลดชุดข้อมูลที่ผ่านการรวบรวมจาก GitHub Raw URL อัตโนมัติหากไม่พบไฟล์ในเครื่อง"""
        ),
        new_code_cell(
            f"""import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, pacf

warnings.filterwarnings("ignore")

RAW_GITHUB_BASE = "{RAW_GITHUB_BASE}"
LOCAL_DATA_DIRS = [Path("data/processed"), Path("../data/processed")]

def load_csv(filename: str, parse_dates: list[str] | None = None) -> pd.DataFrame:
    for d in LOCAL_DATA_DIRS:
        p = d / filename
        if p.exists():
            return pd.read_csv(p, parse_dates=parse_dates)
    return pd.read_csv(f"{{RAW_GITHUB_BASE}}/{{filename}}", parse_dates=parse_dates)

daily = load_csv("oil_gpr_daily.csv", parse_dates=["date"])
monthly = load_csv("oil_gpr_monthly.csv", parse_dates=["date"])
ohlc_daily = load_csv("oil_ohlc_daily.csv", parse_dates=["date"])
events = load_csv("war_events.csv")

PALETTE = {{
    "bg": "#FFFFFF", "ink": "#0F172A", "muted": "#475569", "grid": "#E2E8F0",
    "brent": "#D97706", "wti": "#0284C7", "war": "#DC2626",
    "up": "#16A34A", "down": "#DC2626", "ma20": "#2563EB", "ma50": "#7C3AED",
    "normal": "#0284C7", "elevated": "#D97706", "shock": "#DC2626",
}}
plt.rcParams.update({{
    "figure.facecolor": PALETTE["bg"], "axes.facecolor": PALETTE["bg"],
    "axes.edgecolor": "#CBD5E1", "axes.labelcolor": PALETTE["ink"],
    "axes.titlecolor": PALETTE["ink"], "axes.titleweight": "bold",
    "grid.color": PALETTE["grid"], "grid.linestyle": "--", "grid.linewidth": 0.7,
}})

print(f"Daily Dataset  : {{len(daily):,}} rows x {{daily.shape[1]}} cols ({{daily['date'].min().date()}} to {{daily['date'].max().date()}})")
print(f"Monthly Dataset: {{len(monthly):,}} rows x {{monthly.shape[1]}} cols ({{monthly['date'].min().date()}} to {{monthly['date'].max().date()}})")
print(f"Daily OHLCV    : {{len(ohlc_daily):,}} rows x {{ohlc_daily.shape[1]}} cols ({{ohlc_daily['date'].min().date()}} to {{ohlc_daily['date'].max().date()}})")
print(f"War Events     : {{len(events)}} curated conflicts")
daily.head()"""
        ),
        new_markdown_cell(
            """---
## 2.2 การเตรียมข้อมูลและทำความสะอาดข้อมูล (Data Preparation & Cleaning)

ในขั้นตอนนี้เราตรวจสอบโครงสร้างชุดข้อมูล, ค่าที่สูญหาย (Missing Values), ข้อมูลซ้ำ (Duplicates), และค่าผิดปกติที่สำคัญในประวัติศาสตร์ตลาดน้ำมัน:
1. **การจัดการวันหยุดตลาด (Trading-Day Alignment):** ข้อมูลราคาน้ำมันดิบมีเฉพาะวันทำการ ขณะที่ดัชนีข่าวสงคราม GPR มีทุกวันปฏิทิน เราจึงใช้ `merge_asof` (backward tolerance 3 วัน) เพื่อให้ข่าวสงครามช่วงสุดสัปดาห์เชื่อมเข้ากับวันเปิดตลาดอย่างถูกต้องโดยไม่สร้างราคาปลอม
2. **การจัดการค่าผิดปกติ (Outlier / Negative WTI Anomaly):** วันที่ **20 เมษายน 2020** ราคา WTI Spot ติดลบเป็นประวัติการณ์ (`-$36.98/bbl`) จากวิกฤต COVID-19 เรา**ไม่ลบทิ้งแบบเงียบๆ** แต่สร้างคอลัมน์ `wti_negative_flag` และป้องกันไม่ให้ค่าติดลบทำให้สูตรคำนวณผลตอบแทน (`wti_return`) เพี้ยนหรือเป็น Infinity
3. **Feature Engineering:** สร้าง `brent_wti_spread`, `brent_return`, `brent_vol_30d` (ความผันผวนรายปี 30 วันทำการ), `brent_ma12` (ค่าเฉลี่ยเคลื่อนที่ 12 เดือน), Monthly OHLC และ `volatility_regime` (`Normal` < P75, `Elevated` P75–P90, `Oil Shock` >= P90)"""
        ),
        new_code_cell(
            """print("=== Data Quality Audit (Daily Dataset) ===")
audit = pd.DataFrame({
    "dtype": daily.dtypes.astype(str),
    "missing_count": daily.isna().sum(),
    "missing_pct": (daily.isna().mean() * 100).round(3),
})
display(audit)
print("Duplicate dates in daily  :", daily["date"].duplicated().sum())
print("Duplicate dates in monthly:", monthly["date"].duplicated().sum())

print("\\n=== Historic Negative WTI Anomaly (Flagged & Guarded) ===")
display(daily[daily["wti_negative_flag"]][["date", "brent_price", "wti_price", "brent_wti_spread", "wti_return", "wti_negative_flag"]])

print("\\n=== Volatility Regime Distribution (Monthly) ===")
display(monthly["volatility_regime"].value_counts().to_frame("months"))

print("\\n=== Summary Statistics (Core Monthly Variables) ===")
display(monthly[["brent_mean", "wti_mean", "brent_wti_spread", "brent_vol_m", "gpr", "gprt", "gpra"]].describe().round(2))"""
        ),
        new_markdown_cell(
            """---
## 2.3 การนำเสนอข้อมูลด้วยภาพ (Data Visualization & Exploratory Data Analysis)

เราเลือกเทคนิคการแสดงผลข้อมูลที่เหมาะสมกับโจทย์ตลาดพลังงานและการลงทุน ครอบคลุมกราฟหลักทุกประเภท:
1. **Line Chart แนวโน้มข้อมูลระยะยาว** (Brent, WTI, 12M Moving Average คู่กับ GPR Index และช่วงสงคราม)
2. **Candlestick Chart (กราฟแท่งเทียน)** แสดงราคา Open-High-Low-Close และ Volume ช่วงสงครามใหญ่
3. **War Event Study Line Chart** เปรียบเทียบจังหวะก่อน–หลังเกิดสงคราม 6 เหตุการณ์ (`T-30` ถึง `T+90` วันทำการ)
4. **Spread & Volatility Trend Line Chart** แสดงสภาวะความผันผวนและส่วนต่างราคา Brent–WTI
5. **Comparative Correlation Heatmap** เทียบความสัมพันธ์ในช่วงปกติ vs. ช่วงสงคราม และ **Country-Level GPR Heatmap**
6. **Pair Plot** แสดงการกระจายตัวและความสัมพันธ์หลายตัวแปรแยกตามสภาวะตลาด (`Normal / Elevated / Oil Shock`)
7. **Threats vs. Acts & Regime Distribution** เปรียบเทียบผลกระทบระหว่าง *คำขู่สงคราม* กับ *การปะทะจริง*"""
        ),
        new_code_cell(
            """# Chart 1: Line Chart — Historical Oil Price Trends vs. GPR Index (1987-2026)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.55, 1.0]})
fig.subplots_adjust(hspace=0.14)

ax1.plot(monthly["date"], monthly["brent_mean"], color=PALETTE["brent"], lw=2.0, label="Brent Crude (Monthly Avg)")
ax1.plot(monthly["date"], monthly["wti_mean"], color=PALETTE["wti"], lw=1.4, alpha=0.85, label="WTI Crude (Monthly Avg)")
ax1.plot(monthly["date"], monthly["brent_ma12"], color=PALETTE["ink"], lw=1.3, ls="--", alpha=0.8, label="Brent 12M Moving Average")

y_top = monthly["brent_mean"].max() * 1.24
ax1.set_ylim(0, y_top)
short_labels = {
    "gulf_war_1990": ("Gulf War\\n(1990)", 0.94, 0),
    "sep11_afghanistan_2001": ("9/11\\n(2001)", 0.78, 0),
    "iraq_war_2003": ("Iraq War\\n(2003)", 0.94, 0),
    "arab_spring_libya_2011": ("Arab Spring\\n(2011)", 0.96, 0),
    "russia_ukraine_2022": ("Russia-Ukraine\\n(2022)", 0.96, -420),
    "middle_east_2023": ("Middle East\\n(2023-24)", 0.96, 420),
}
for _, ev in events.iterrows():
    s, e = pd.to_datetime(ev["start_date"]), pd.to_datetime(ev["end_date"])
    ax1.axvspan(s, e, color=PALETTE["war"], alpha=0.11)
    ax2.axvspan(s, e, color=PALETTE["war"], alpha=0.11)
    txt, y_frac, dx_days = short_labels.get(ev["event_id"], (ev["event_name"], 0.92, 0))
    ax1.text(s + pd.Timedelta(days=dx_days), y_top * y_frac, txt, fontsize=8, color="#991B1B", fontweight="bold", ha="center", va="top")

ax1.set_title("Chart 1 (Line Chart): Historical Crude Oil Trends (Brent & WTI) vs. GPR Index (1987-2026)", pad=26, loc="left")
ax1.set_ylabel("Price (USD / Barrel)")
ax1.grid(True, alpha=0.7)
ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False)
ax1.spines[["top", "right"]].set_visible(False)

ax2.fill_between(monthly["date"], 0, monthly["gpr"], color=PALETTE["war"], alpha=0.20)
ax2.plot(monthly["date"], monthly["gpr"], color=PALETTE["war"], lw=1.5, label="Geopolitical Risk Index (GPR)")
q75, q90 = monthly["gpr"].quantile(0.75), monthly["gpr"].quantile(0.90)
ax2.axhline(q75, color=PALETTE["brent"], ls=":", lw=1.2, label=f"75th Pct ({q75:.0f})")
ax2.axhline(q90, color="#991B1B", ls="--", lw=1.2, label=f"90th Pct Shock ({q90:.0f})")
ax2.set_ylabel("GPR Index")
ax2.set_xlabel("Year")
ax2.grid(True, alpha=0.7)
ax2.legend(loc="upper right", ncol=3)
ax2.spines[["top", "right"]].set_visible(False)
plt.show()"""
        ),
        new_code_cell(
            """# Chart 2: Candlestick Chart (OHLCV Daily Futures During Recent Wars + Monthly Historical OHLC)
def draw_candlesticks(ax, dates, opens, highs, lows, closes, width):
    x = mdates.date2num(dates)
    for xi, o, h, l, c in zip(x, opens, highs, lows, closes):
        color = PALETTE["up"] if c >= o else PALETTE["down"]
        ax.plot([xi, xi], [l, h], color=color, lw=0.9, zorder=2)
        ax.add_patch(Rectangle((xi - width / 2, min(o, c)), width, max(abs(c - o), 0.15), facecolor=color, edgecolor=color, lw=0.6, alpha=0.9, zorder=3))

fig = plt.figure(figsize=(13.5, 8.0))
gs = fig.add_gridspec(3, 1, height_ratios=[2.1, 0.75, 1.5], hspace=0.28)
ax_candle = fig.add_subplot(gs[0])
ax_vol = fig.add_subplot(gs[1], sharex=ax_candle)
ax_monthly = fig.add_subplot(gs[2])

brent_d = ohlc_daily[(ohlc_daily["symbol"] == "Brent") & (ohlc_daily["date"] >= "2021-10-01") & (ohlc_daily["date"] <= "2024-06-30")].copy()
draw_candlesticks(ax_candle, brent_d["date"], brent_d["open"], brent_d["high"], brent_d["low"], brent_d["close"], width=1.1)
ax_candle.plot(brent_d["date"], brent_d["ma20"], color=PALETTE["ma20"], lw=1.3)
ax_candle.plot(brent_d["date"], brent_d["ma50"], color=PALETTE["ma50"], lw=1.3)
ax_candle.set_ylim(brent_d["low"].min() * 0.94, brent_d["high"].max() * 1.12)

for dt_str, lbl in [("2022-02-24", "Russia-Ukraine War\\n(Feb 24, 2022)"), ("2023-10-07", "Israel-Hamas War\\n(Oct 7, 2023)")]:
    dt = pd.to_datetime(dt_str)
    ax_candle.axvline(dt, color=PALETTE["war"], ls="--", lw=1.2)
    ax_candle.text(dt + pd.Timedelta(days=10), brent_d["high"].max() * 1.09, lbl, fontsize=8.5, fontweight="bold", color="#991B1B", va="top", bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FECACA"})

ax_candle.set_title("Chart 2 (Candlestick Chart): Daily Brent Futures OHLCV During War Shocks (2021-2024)", loc="left", pad=24)
ax_candle.set_ylabel("Price (USD / bbl)")
ax_candle.grid(True, alpha=0.65)
ax_candle.legend(handles=[
    Patch(facecolor=PALETTE["up"], label="Bullish Day"),
    Patch(facecolor=PALETTE["down"], label="Bearish Day"),
    plt.Line2D([0], [0], color=PALETTE["ma20"], lw=1.5, label="MA20"),
    plt.Line2D([0], [0], color=PALETTE["ma50"], lw=1.5, label="MA50"),
], loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=4, frameon=False)
ax_candle.spines[["top", "right"]].set_visible(False)
plt.setp(ax_candle.get_xticklabels(), visible=False)

ax_vol.bar(brent_d["date"], brent_d["volume"] / 1000.0, color=np.where(brent_d["close"] >= brent_d["open"], PALETTE["up"], PALETTE["down"]), alpha=0.65, width=1.1)
ax_vol.set_ylabel("Volume (k)")
ax_vol.grid(True, alpha=0.65)
ax_vol.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax_vol.spines[["top", "right"]].set_visible(False)

m_sub = monthly[monthly["date"] >= "2016-01-01"].copy()
draw_candlesticks(ax_monthly, m_sub["date"], m_sub["brent_open"], m_sub["brent_high"], m_sub["brent_low"], m_sub["brent_close"], width=18.0)
ax_monthly.plot(m_sub["date"], m_sub["brent_ma12"], color=PALETTE["ink"], lw=1.4, ls="--", label="12M Moving Average")
ax_monthly.set_title("Monthly Brent Spot Candlestick (2016-2026) — Macro Swings & War Wicks", loc="left", pad=8)
ax_monthly.set_ylabel("Price (USD / bbl)")
ax_monthly.set_xlabel("Date")
ax_monthly.grid(True, alpha=0.65)
ax_monthly.legend(loc="upper left")
ax_monthly.spines[["top", "right"]].set_visible(False)
plt.show()"""
        ),
        new_code_cell(
            """# Chart 3: War Event Study Line Chart (T-30 to T+90 Trading Days) + Impact Table
fig, ax = plt.subplots(figsize=(12, 5.8))
colors = ["#DC2626", "#64748B", "#7C3AED", "#0284C7", "#D97706", "#059669"]
d_sorted = daily.sort_values("date").reset_index(drop=True)

event_stats = []
for idx, ev in events.iterrows():
    t0 = pd.to_datetime(ev["start_date"])
    pos = int(d_sorted["date"].searchsorted(t0))
    if pos >= len(d_sorted):
        continue
    sub = d_sorted.iloc[max(0, pos - 30) : min(len(d_sorted), pos + 91)].copy()
    base = float(d_sorted.iloc[pos]["brent_price"])
    sub["rel_day"] = np.arange(max(0, pos - 30) - pos, min(len(d_sorted), pos + 91) - pos)
    sub["indexed"] = (sub["brent_price"] / base) * 100.0
    post = sub[sub["rel_day"] >= 0]
    peak_idx = post["indexed"].idxmax()
    peak_gain = float(post.loc[peak_idx, "indexed"] - 100.0)
    days_to_peak = int(post.loc[peak_idx, "rel_day"])
    end_chg = float(post["indexed"].iloc[-1] - 100.0)
    max_vol = float(post["brent_vol_30d"].max())
    event_stats.append({
        "Conflict": ev["event_name"], "Start Date": ev["start_date"],
        "Brent at T0 ($)": round(base, 2), "Peak Gain (+90d %)": round(peak_gain, 1),
        "Days to Peak": days_to_peak, "Net Change at T+90 (%)": round(end_chg, 1),
        "Max 30d Volatility (%)": round(max_vol, 1),
    })
    ax.plot(sub["rel_day"], sub["indexed"], lw=2.1, color=colors[idx % len(colors)], label=f"{ev['event_name']} (Peak: {peak_gain:+.1f}%)")

ax.axvline(0, color=PALETTE["ink"], ls="--", lw=1.4)
ax.axhline(100, color="#94A3B8", ls=":", lw=1.1)
ax.set_title("Chart 3 (Line Chart): War Event Study — Indexed Brent Price Trajectory (T0 = 100)", loc="left", pad=10)
ax.set_xlabel("Trading Days Relative to Conflict Onset (T = 0)")
ax.set_ylabel("Indexed Brent Price (T0 = 100)")
ax.grid(True, alpha=0.7)
ax.legend(loc="upper left", ncol=2, fontsize=8.8)
ax.spines[["top", "right"]].set_visible(False)
plt.show()

event_summary_df = pd.DataFrame(event_stats).sort_values("Peak Gain (+90d %)", ascending=False)
display(event_summary_df)"""
        ),
        new_code_cell(
            """# Chart 4: Comparative Correlation Heatmap (Normal vs. High-GPR / War Regime)
cols = ["brent_mean", "wti_mean", "brent_wti_spread", "brent_return_m", "brent_vol_m", "gpr", "gprt", "gpra"]
labels = ["Brent", "WTI", "Spread", "Return %", "Vol %", "GPR", "Threats", "Acts"]
m_clean = monthly.dropna(subset=cols).copy()
gpr_q75 = float(m_clean["gpr"].quantile(0.75))

norm_corr = m_clean[m_clean["gpr"] < gpr_q75][cols].corr()
war_corr = m_clean[m_clean["gpr"] >= gpr_q75][cols].corr()
norm_corr.index = norm_corr.columns = labels
war_corr.index = war_corr.columns = labels

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))
sns.heatmap(norm_corr, ax=ax1, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0, square=True, cbar=False)
ax1.set_title(f"Normal Regime (GPR < {gpr_q75:.1f}, n={len(m_clean[m_clean['gpr'] < gpr_q75])})")
sns.heatmap(war_corr, ax=ax2, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0, square=True, cbar_kws={"shrink": 0.82, "label": "Pearson r"})
ax2.set_title(f"High-GPR / War Regime (GPR >= {gpr_q75:.1f}, n={len(m_clean[m_clean['gpr'] >= gpr_q75])})", color="#991B1B")
fig.suptitle("Chart 4 (Comparative Correlation Heatmap): Normal vs. High-GPR / War Regime", fontsize=13.5, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()"""
        ),
        new_code_cell(
            """# Chart 5: Country-Level Geopolitical Risk (GPRC) Correlation Heatmap
country_cols = [c for c in monthly.columns if c.startswith("gprc_")]
oil_cols = ["brent_mean", "wti_mean", "brent_wti_spread", "brent_vol_m", "brent_return_m"]
oil_labels = ["Brent Price", "WTI Price", "Spread", "Volatility %", "Return %"]
mat = pd.DataFrame(
    [[monthly[c].corr(monthly[o]) for o in oil_cols] for c in country_cols],
    index=[c.replace("gprc_", "").upper() for c in country_cols],
    columns=oil_labels,
)
fig, ax = plt.subplots(figsize=(10, 5.4))
sns.heatmap(mat, ax=ax, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-0.6, vmax=0.6, center=0, linewidths=0.5, cbar_kws={"label": "Pearson r"})
ax.set_title("Chart 5 (Country Correlation Heatmap): Country-Level GPR vs. Oil Market Metrics", loc="left", pad=10)
plt.tight_layout()
plt.show()"""
        ),
        new_code_cell(
            """# Chart 6: Pair Plot — Multivariate Oil Market & GPR Relationships Colored by Volatility Regime
pair_cols = ["brent_mean", "wti_mean", "brent_wti_spread", "brent_vol_m", "gpr"]
rename_map = {
    "brent_mean": "Brent ($)", "wti_mean": "WTI ($)",
    "brent_wti_spread": "Spread ($)", "brent_vol_m": "Volatility (%)",
    "gpr": "GPR Index", "volatility_regime": "Regime",
}
pair_df = monthly.dropna(subset=pair_cols + ["volatility_regime"])[pair_cols + ["volatility_regime"]].rename(columns=rename_map)
g = sns.pairplot(
    pair_df, hue="Regime", hue_order=["Normal", "Elevated", "Oil Shock"],
    palette={"Normal": PALETTE["normal"], "Elevated": PALETTE["elevated"], "Oil Shock": PALETTE["shock"]},
    diag_kind="kde", plot_kws={"alpha": 0.62, "s": 24, "edgecolor": "none"},
    diag_kws={"fill": True, "alpha": 0.35}, height=2.1,
)
g.fig.suptitle("Chart 6 (Pair Plot): Crude Oil Prices, Volatility & GPR by Market Regime", y=1.02, fontsize=13.5, fontweight="bold")
plt.show()"""
        ),
        new_code_cell(
            """# Chart 7 & 8: Spread/Volatility Trend Line Chart + Threats vs. Acts Lag Correlation
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

# Left: Volatility Trend with Regime Thresholds
d_vol = daily.dropna(subset=["brent_vol_30d"])
q75_v, q90_v = d_vol["brent_vol_30d"].quantile(0.75), d_vol["brent_vol_30d"].quantile(0.90)
ax1.plot(d_vol["date"], d_vol["brent_vol_30d"], color=PALETTE["ink"], lw=0.9, alpha=0.85, label="30-Day Volatility (%)")
ax1.axhline(q75_v, color=PALETTE["elevated"], ls="--", lw=1.2, label=f"Elevated ({q75_v:.1f}%)")
ax1.axhline(q90_v, color=PALETTE["shock"], ls="--", lw=1.2, label=f"Oil Shock ({q90_v:.1f}%)")
ax1.set_ylim(0, 160)
ax1.set_title("Chart 7: Brent 30-Day Annualized Volatility Regimes", loc="left")
ax1.set_ylabel("Volatility (%)")
ax1.grid(True, alpha=0.7)
ax1.legend(loc="upper left")
ax1.spines[["top", "right"]].set_visible(False)

# Right: Threats vs Acts Lag Correlation with Brent Volatility
m_ta = monthly.dropna(subset=["gprt", "gpra", "brent_vol_m"])
lags = list(range(0, 7))
x = np.arange(len(lags))
w = 0.36
ax2.bar(x - w / 2, [m_ta["brent_vol_m"].corr(m_ta["gprt"].shift(k)) for k in lags], width=w, color=PALETTE["brent"], label="GPR Threats")
ax2.bar(x + w / 2, [m_ta["brent_vol_m"].corr(m_ta["gpra"].shift(k)) for k in lags], width=w, color=PALETTE["war"], label="GPR Acts")
ax2.axhline(0, color=PALETTE["ink"], lw=0.8)
ax2.set_xticks(x)
ax2.set_xticklabels([f"Lag {k}M" for k in lags])
ax2.set_title("Chart 8: Threats vs. Acts Lag Correlation with Brent Volatility", loc="left")
ax2.set_ylabel("Pearson Correlation (r)")
ax2.grid(True, axis="y", alpha=0.7)
ax2.legend(loc="upper right")
ax2.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()"""
        ),
        new_markdown_cell(
            """---
## 2.4 การเล่าเรื่องด้วยข้อมูล (Data Storytelling)

จากหลักฐานเชิงประจักษ์ตลอด 39 ปี (1987–2026) เราสรุป **4 ข้อค้นพบสำคัญ (Key Investor Takeaways)** ได้ดังนี้:

1. **ตลาดน้ำมันเปลี่ยนพฤติกรรมแบบก้าวกระโดดเมื่อเข้าสู่ "ภาวะสงคราม" (Regime Shift — ยืนยันจาก Comparative Correlation Heatmap):**
   - ในช่วงปกติ (`GPR < 114.5`) ความสัมพันธ์ระหว่างดัชนี GPR กับความผันผวนของน้ำมันแทบไม่มีนัยสำคัญ (`r = -0.18`)
   - แต่เมื่อเข้าสู่ช่วงความเสี่ยงภูมิรัฐศาสตร์สูง (`GPR >= 114.5`) ความสัมพันธ์ระหว่าง **GPR กับความผันผวน (Volatility)** พุ่งขึ้นอย่างชัดเจนเป็น **`r = +0.57`** (โดย `GPR Threats` มี `r = +0.53` และ `GPR Acts` มี `r = +0.48`)
2. **ไม่ใช่ทุกสงครามที่ดันราคาน้ำมันพุ่งเท่ากัน (Event Study & Candlestick):**
   - สงครามที่กระทบแหล่งผลิตหรือเส้นทางขนส่งน้ำมันโดยตรง เช่น **สงครามอ่าวเปอร์เซีย (1990)** และ **รัสเซีย–ยูเครน (2022)** ทำให้ Brent พุ่งแรงภายในไม่กี่สัปดาห์ และทิ้งไส้เทียน (Upper Wicks) ยาวผิดปกติบนกราฟแท่งเทียน
   - ตรงข้ามกับเหตุการณ์ที่กระทบอุปสงค์การเดินทาง (เช่น 9/11 ปี 2001) หรือเหตุการณ์ที่ตลาดรับรู้ข่าวล่วงหน้าไปแล้ว (สงครามอิรัก 2003) ราคามักปรับฐานลงหลังเหตุการณ์เริ่มขึ้นจริง ("Buy the rumor, sell the news")
3. **คำขู่ (Threats) ดันผลตอบแทนระยะสั้น ขณะที่การปะทะจริง (Acts) กดดันความผันผวนต่อเนื่อง:**
   - ในภาวะตึงเครียด `GPR Threats` มีสหสัมพันธ์เชิงบวกกับผลตอบแทนรายเดือน (`r = +0.23`) ชัดกว่า `GPR Acts` ขณะที่ทั้งสองตัวส่งผลให้ความผันผวนค้างอยู่ในระดับสูงหลายเดือน
4. **ข้อเสนอแนะสำหรับนักลงทุน (Actionable Investor Strategy):**
   - เมื่อดัชนี GPR ทะลุระดับ **Percentile ที่ 75 (`GPR >= 115`)** นักลงทุนควรเปลี่ยนจากการเทรดตามแนวโน้มราคาอย่างเดียว มาให้ความสำคัญกับการบริหารความเสี่ยงความผันผวน (Volatility Hedging / Position Sizing) และติดตามส่วนต่าง Brent–WTI Spread ที่มักถ่างกว้างเมื่อเกิดวิกฤตอุปทานนอกสหรัฐฯ"""
        ),
        new_markdown_cell(
            """---
## 2.5 การพยากรณ์ข้อมูล (Data Forecasting)

### ขั้นตอนการตรวจสอบทางทฤษฎีอนุกรมเวลา (Time-Series Diagnostics)
ก่อนสร้างแบบจำลองพยากรณ์ราคาน้ำมันดิบ Brent รายเดือน เราดำเนินการตรวจสอบ 3 ขั้นตอนตามหลักเศรษฐมิติและอนุกรมเวลา:
1. **ADF Stationarity Test:** ทดสอบว่าอนุกรมราคาน้ำมันมีลักษณะนิ่ง (Stationary) หรือไม่ เพื่อกำหนดค่า Differencing (`d`) ใน ARIMA/SARIMAX
2. **Seasonal Decomposition:** แยกองค์ประกอบ Trend, Seasonal และ Residual ของราคาน้ำมัน
3. **ACF / PACF:** ตรวจสอบความสัมพันธ์ในอดีต (Autocorrelation) ของผลต่างราคารายเดือน"""
        ),
        new_code_cell(
            """# Time-Series Diagnostics: ADF Test, Seasonal Decomposition, ACF & PACF
brent_series = monthly.sort_values("date").set_index("date")["brent_mean"].dropna()
brent_diff1 = brent_series.diff().dropna()

adf_lvl = adfuller(brent_series, autolag="AIC", result_object=False)
adf_d1 = adfuller(brent_diff1, autolag="AIC", result_object=False)
print(f"ADF Test (Price Level)     : stat = {adf_lvl[0]:.4f}, p-value = {adf_lvl[1]:.4f} -> {'Stationary' if adf_lvl[1] < 0.05 else 'Non-Stationary (Needs d=1)'}")
print(f"ADF Test (1st Difference)  : stat = {adf_d1[0]:.4f}, p-value = {adf_d1[1]:.6f} -> {'Stationary (Confirmed d=1)' if adf_d1[1] < 0.05 else 'Non-Stationary'}")

decomp = seasonal_decompose(brent_series, model="additive", period=12, extrapolate_trend="period")
fig, axes = plt.subplots(2, 2, figsize=(13, 6.2))
axes[0, 0].plot(brent_series.index, decomp.trend, color=PALETTE["brent"], lw=1.8)
axes[0, 0].set_title("Seasonal Decomposition: Long-Term Trend")
axes[0, 0].grid(True, alpha=0.6)

axes[0, 1].plot(brent_series.index[-60:], decomp.seasonal.iloc[-60:], color=PALETTE["wti"], lw=1.5)
axes[0, 1].set_title("Seasonal Component (Last 5 Years)")
axes[0, 1].grid(True, alpha=0.6)

lags = np.arange(1, 13)
acf_v = acf(brent_diff1, nlags=12, fft=True)[1:]
pacf_v = pacf(brent_diff1, nlags=12, method="ywm")[1:]
conf = 1.96 / np.sqrt(len(brent_diff1))

axes[1, 0].bar(lags, acf_v, color=PALETTE["wti"], width=0.5)
axes[1, 0].axhline(conf, color=PALETTE["war"], ls="--", lw=1); axes[1, 0].axhline(-conf, color=PALETTE["war"], ls="--", lw=1)
axes[1, 0].set_title("ACF of 1st-Differenced Brent Price")
axes[1, 0].grid(True, axis="y", alpha=0.6)

axes[1, 1].bar(lags, pacf_v, color=PALETTE["brent"], width=0.5)
axes[1, 1].axhline(conf, color=PALETTE["war"], ls="--", lw=1); axes[1, 1].axhline(-conf, color=PALETTE["war"], ls="--", lw=1)
axes[1, 1].set_title("PACF of 1st-Differenced Brent Price")
axes[1, 1].grid(True, axis="y", alpha=0.6)

for ax in axes.flat:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()"""
        ),
        new_markdown_cell(
            """### การพัฒนาและเปรียบเทียบ 4 แบบจำลองพยากรณ์ (Chronological 80% Train / 20% Test Split)
เพื่อป้องกันการรั่วไหลของข้อมูลในอนาคต (Zero Temporal Leakage) เราแบ่งข้อมูลตามลำดับเวลาอย่างเคร่งครัด (**Train: 1987–2019**, **Test: 2019–2026 จำนวน 94 เดือน** ซึ่งครอบคลุมทั้งวิกฤต COVID-19, สงครามรัสเซีย–ยูเครน และตะวันออกกลาง) และใช้เฉพาะตัวแปรย้อนหลัง (`t-1` ลงไป) ในการพยากรณ์เดือน `t`:
1. **Naive (Last Month):** ใช้ราคาเดือนก่อนหน้าเป็นค่าพยากรณ์ (Random Walk Benchmark)
2. **ARIMA(1,1,1):** แบบจำลองอนุกรมเวลาที่ใช้เฉพาะข้อมูลราคาในอดีต
3. **SARIMAX(1,1,1) + GPR:** เพิ่มตัวแปรภายนอก (Exogenous) จากดัชนีสงครามย้อนหลัง (`gpr_lag1`, `gprt_lag1`, `gpra_lag1`)
4. **Gradient Boosting + GPR:** โมเดล Machine Learning แบบไม่เชิงเส้นที่พยากรณ์การเปลี่ยนแปลงราคารายเดือน (`brent_delta`) จากตัวแปรราคาย้อนหลัง ความผันผวน ส่วนต่าง Brent–WTI และสัญญาณสงคราม GPR"""
        ),
        new_code_cell(
            """# Chronological Forecasting Pipeline & Evaluation (Exact Parity with src/train_forecast.py)
df_m = monthly.sort_values("date").copy().reset_index(drop=True)
df_m["brent_lag1"] = df_m["brent_mean"].shift(1)
df_m["brent_lag2"] = df_m["brent_mean"].shift(2)
df_m["brent_lag3"] = df_m["brent_mean"].shift(3)
df_m["brent_mom_lag1"] = df_m["brent_mean"].shift(1) - df_m["brent_mean"].shift(2)
df_m["brent_mom_lag2"] = df_m["brent_mean"].shift(2) - df_m["brent_mean"].shift(3)
df_m["brent_roll3_lag1"] = df_m["brent_mean"].shift(1).rolling(3).mean()
df_m["brent_roll6_lag1"] = df_m["brent_mean"].shift(1).rolling(6).mean()
df_m["spread_lag1"] = df_m["brent_wti_spread"].shift(1)
df_m["vol_lag1"] = df_m["brent_vol_m"].shift(1)
df_m["vol_roll3_lag1"] = df_m["brent_vol_m"].shift(1).rolling(3).mean()
df_m["gpr_lag1"] = df_m["gpr"].shift(1)
df_m["gpr_lag2"] = df_m["gpr"].shift(2)
df_m["gprt_lag1"] = df_m["gprt"].shift(1)
df_m["gpra_lag1"] = df_m["gpra"].shift(1)
df_m["gpr_roll3_lag1"] = df_m["gpr"].shift(1).rolling(3).mean()
df_m["gpr_roll6_lag1"] = df_m["gpr"].shift(1).rolling(6).mean()
df_m["gpr_change_lag1"] = df_m["gpr"].shift(1) - df_m["gpr"].shift(2)
df_m["gpr_shock_ratio_lag1"] = df_m["gpr_lag1"] / df_m["gpr_roll6_lag1"].replace(0, np.nan)
df_m["target_brent"] = df_m["brent_mean"]
df_m["target_delta"] = df_m["brent_mean"] - df_m["brent_lag1"]

feature_cols = [
    "brent_lag1", "brent_lag2", "brent_lag3", "brent_mom_lag1", "brent_mom_lag2",
    "brent_roll3_lag1", "brent_roll6_lag1", "spread_lag1", "vol_lag1", "vol_roll3_lag1",
    "gpr_lag1", "gpr_lag2", "gprt_lag1", "gpra_lag1", "gpr_roll3_lag1", "gpr_roll6_lag1",
    "gpr_change_lag1", "gpr_shock_ratio_lag1",
]
feat_df = df_m.dropna(subset=feature_cols + ["target_brent", "target_delta"]).reset_index(drop=True)
split_idx = int(len(feat_df) * 0.80)
train_df, test_df = feat_df.iloc[:split_idx].copy(), feat_df.iloc[split_idx:].copy()

def eval_metrics(y_true, y_pred, y_prev):
    yt, yp, y0 = np.asarray(y_true), np.asarray(y_pred), np.asarray(y_prev)
    return {
        "MAE ($)": round(float(mean_absolute_error(yt, yp)), 3),
        "RMSE ($)": round(float(root_mean_squared_error(yt, yp)), 3),
        "MAPE (%)": round(float(np.mean(np.abs((yt - yp) / yt)) * 100), 2),
        "Directional Accuracy (%)": round(float(np.mean(np.sign(yt - y0) == np.sign(yp - y0)) * 100), 2),
    }

def one_step_sarimax(tr_y, te_y, tr_x=None, te_x=None):
    fitted = SARIMAX(tr_y, exog=tr_x, order=(1, 1, 1), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    full_y = np.concatenate([tr_y, te_y])
    full_x = np.vstack([tr_x, te_x]) if tr_x is not None else None
    filt = SARIMAX(full_y, exog=full_x, order=(1, 1, 1), enforce_stationarity=False, enforce_invertibility=False).filter(fitted.params)
    return np.asarray(filt.predict(start=len(tr_y), end=len(full_y) - 1, dynamic=False))

y_true = test_df["target_brent"].values
y_prev = test_df["brent_lag1"].values

pred_naive = y_prev.copy()
pred_arima = one_step_sarimax(train_df["target_brent"].values, y_true)

exog_cols = ["gpr_lag1", "gprt_lag1", "gpra_lag1"]
mu, sd = train_df[exog_cols].mean(), train_df[exog_cols].std().replace(0, 1.0)
pred_sarimax = one_step_sarimax(
    train_df["target_brent"].values, y_true,
    ((train_df[exog_cols] - mu) / sd).values,
    ((test_df[exog_cols] - mu) / sd).values,
)

gb = GradientBoostingRegressor(n_estimators=180, learning_rate=0.03, max_depth=3, subsample=0.85, min_samples_leaf=8, random_state=42)
gb.fit(train_df[feature_cols], train_df["target_delta"])
pred_gb = y_prev + gb.predict(test_df[feature_cols])

results_table = pd.DataFrame([
    {"Model": "Naive (Last Month)", **eval_metrics(y_true, pred_naive, y_prev)},
    {"Model": "ARIMA", **eval_metrics(y_true, pred_arima, y_prev)},
    {"Model": "SARIMAX + GPR", **eval_metrics(y_true, pred_sarimax, y_prev)},
    {"Model": "Gradient Boosting + GPR", **eval_metrics(y_true, pred_gb, y_prev)},
]).sort_values("RMSE ($)").reset_index(drop=True)

print(f"Train Period: {train_df['date'].min().date()} to {train_df['date'].max().date()} ({len(train_df)} months)")
print(f"Test Period : {test_df['date'].min().date()} to {test_df['date'].max().date()} ({len(test_df)} months)")
display(results_table)"""
        ),
        new_code_cell(
            """# Chart 9: Actual vs. Forecasted Price Line Chart + Feature Importance
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.6), gridspec_kw={"height_ratios": [1.45, 1.0]})
fig.subplots_adjust(hspace=0.34)

ax1.plot(test_df["date"], y_true, color=PALETTE["ink"], lw=2.3, label="Actual Brent Price")
ax1.plot(test_df["date"], pred_arima, color=PALETTE["wti"], lw=1.6, ls="--", label="ARIMA")
ax1.plot(test_df["date"], pred_sarimax, color=PALETTE["war"], lw=1.7, alpha=0.9, label="SARIMAX + GPR")
ax1.plot(test_df["date"], pred_gb, color=PALETTE["brent"], lw=1.6, ls="-.", label="Gradient Boosting + GPR")
ax1.set_title("Chart 9: Out-of-Sample Brent Price Forecasting Comparison (2019-2026)", loc="left", pad=10)
ax1.set_ylabel("Brent Price (USD / bbl)")
ax1.grid(True, alpha=0.7)
ax1.legend(loc="upper left", ncol=4)
ax1.spines[["top", "right"]].set_visible(False)

fi_df = pd.DataFrame({"feature": feature_cols, "importance": gb.feature_importances_}).sort_values("importance", ascending=False).head(10).iloc[::-1]
ax2.barh(fi_df["feature"], fi_df["importance"], color=[PALETTE["war"] if "gpr" in f else PALETTE["wti"] for f in fi_df["feature"]], alpha=0.88)
ax2.set_title("Top 10 Feature Importances in Gradient Boosting + GPR (Crimson = GPR Features)", loc="left")
ax2.set_xlabel("Relative Feature Importance")
ax2.grid(True, axis="x", alpha=0.7)
ax2.spines[["top", "right"]].set_visible(False)
plt.show()"""
        ),
        new_markdown_cell(
            """### การวิเคราะห์และตีความผลแบบจำลอง (Model Interpretation)
- โมเดลทางสถิติและ Machine Learning ทั้ง 3 ตัวสามารถทำค่า **RMSE ต่ำกว่า Naive Baseline (`$8.73`)** ได้ทั้งหมด แม้ช่วงทดสอบ (`2019–2026`) จะเต็มไปด้วยเหตุการณ์ช็อกขนาดใหญ่ทั้ง COVID-19, สงครามรัสเซีย–ยูเครน และความตึงเครียดตะวันออกกลาง
- **ARIMA(1,1,1)** ทำค่าความคลาดเคลื่อนด้านระดับราคาต่ำที่สุด (**MAE `$6.14`**, **RMSE `$8.54`**, **MAPE `8.57%`**)
- **Gradient Boosting + GPR** และ **SARIMAX + GPR** ทำค่าความแม่นยำในการทำนาย**ทิศทางขึ้น/ลง (Directional Accuracy) สูงที่สุดร่วมกันที่ `58.51%`** (เหนือกว่า ARIMA ที่ `57.45%`) โดย Gradient Boosting + GPR ทำ RMSE ได้อันดับ 2 (`$8.63`) ชี้ให้เห็นว่าดัชนีความเสี่ยงสงคราม GPR ช่วยเพิ่มสัญญาณเตือนทิศทางตลาดแก่นักลงทุนได้จริง
- **Gradient Boosting + GPR** แสดงให้เห็นว่าตัวแปรกลุ่ม GPR (เช่น `gpr_shock_ratio_lag1`, `gprt_lag1`, `gpra_lag1`) มีน้ำหนักสำคัญในการปรับขนาดการเปลี่ยนแปลงราคา ซึ่งถูกนำไปใช้ต่อในฟีเจอร์ **GPR Shock Scenario Explorer** บนแดชบอร์ดเชิงโต้ตอบ

---
## 2.6 การพัฒนาแดชบอร์ดเชิงโต้ตอบ (Interactive Dashboard Development)

แดชบอร์ดเชิงโต้ตอบพัฒนาด้วย **Python (Streamlit + Plotly)** ในไฟล์ `app.py` (สามารถรันด้วย `streamlit run app.py` และ Deploy ฟรีบน Streamlit Community Cloud เพื่อรับ URL ใช้งานจริง) โดยประกอบด้วย:
- **Sidebar Filters:** ตัวเลือกช่วงเวลา (1987–2026), เลือก Benchmark (Brent / WTI / Both), ปุ่มกระโดดไปยังช่วงสงครามใหญ่, และตัวเลือกองค์ประกอบ GPR (`Overall / Threats / Acts`)
- **4 KPI Cards ด้านบน:** ราคาน้ำมัน Brent ล่าสุดพร้อม % เปลี่ยนแปลง, ราคา WTI & Brent–WTI Spread, ความผันผวนรายปี 30 วันพร้อม **Volatility Regime Badge**, และระดับ GPR Index ล่าสุดพร้อม Percentile
- **4 แท็บวิเคราะห์เชิงโต้ตอบ:**
  1. **Market Overview, Candlestick & War Timeline:** กราฟเส้นแนวโน้มราคาคู่กับ GPR + **กราฟแท่งเทียน (Candlestick)** สลับดูได้ทั้งรายวัน (Futures OHLCV + Volume + MA20/MA50) และรายเดือนย้อนหลัง + กราฟ Spread & Volatility
  2. **War Event Study:** เลือกเทียบหลายสงครามพร้อมกันบนกราฟ `T-30` ถึง `T+90` วัน พร้อมตารางสรุป Peak Surge และ Days to Peak
  3. **Correlation Heatmaps, Pair Plot & Country Risk:** **Comparative Correlation Heatmap** (Normal vs. High-GPR) + **Interactive Pair Plot / Scatter Matrix** แยกสีตามสภาวะตลาด + **Country GPR Heatmap** + Threats vs. Acts
  4. **Oil Price Forecasting & Scenario Explorer:** กราฟเทียบค่าจริงกับ 4 โมเดล + ตาราง Metrics + Feature Importance + ตัวเลื่อน **GPR Shock Multiplier** ให้ผู้ใช้งานจำลองผลกระทบของระดับความเสี่ยงสงครามต่อการพยากรณ์ราคาน้ำมันเดือนถัดไป"""
        ),
    ]
    nb.cells = cells
    return nb


def build_and_execute_notebook(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = create_notebook()
    client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(out_path.parent.resolve())}})
    client.execute()
    nbformat.write(nb, out_path)
    return out_path


if __name__ == "__main__":
    p = build_and_execute_notebook(Path("notebooks/MiniProject1_Oil_War_Analytics.ipynb"))
    print(f"Executed and saved notebook: {p} ({p.stat().st_size / 1024:.1f} KB)")
