"""Export 10 publication-grade 300-DPI charts in a unified light financial-editorial style."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
import seaborn as sns

PALETTE = {
    "bg": "#FFFFFF",
    "panel": "#F8FAFC",
    "ink": "#0F172A",
    "muted": "#475569",
    "grid": "#E2E8F0",
    "brent": "#D97706",
    "wti": "#0284C7",
    "war": "#DC2626",
    "up": "#16A34A",
    "down": "#DC2626",
    "ma20": "#2563EB",
    "ma50": "#7C3AED",
    "normal": "#0284C7",
    "elevated": "#D97706",
    "shock": "#DC2626",
}

EXPECTED_CHARTS: list[str] = [
    "01_trend_oil_gpr_timeline",
    "02_war_event_study_line",
    "03_threats_vs_acts",
    "04_spread_volatility_trend",
    "05a_correlation_heatmap_regime",
    "05b_correlation_heatmap_country",
    "06_regime_distribution",
    "07_pair_plot",
    "08_candlestick_war_ohlc",
    "09_forecast_comparison",
]


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": PALETTE["ink"],
            "axes.titlecolor": PALETTE["ink"],
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 9,
        }
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    return path


def _chart_01_timeline(monthly: pd.DataFrame, events: pd.DataFrame, out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.55, 1.0]}
    )
    fig.subplots_adjust(hspace=0.14)

    ax1.plot(monthly["date"], monthly["brent_mean"], color=PALETTE["brent"], lw=2.0, label="Brent Crude (Monthly Avg)")
    ax1.plot(monthly["date"], monthly["wti_mean"], color=PALETTE["wti"], lw=1.4, alpha=0.85, label="WTI Crude (Monthly Avg)")
    ax1.plot(monthly["date"], monthly["brent_ma12"], color=PALETTE["ink"], lw=1.3, ls="--", alpha=0.8, label="Brent 12M Moving Average")

    y_top = monthly["brent_mean"].max() * 1.24
    ax1.set_ylim(0, y_top)
    short_labels = {
        "gulf_war_1990": ("Gulf War\n(1990)", 0.94, 0),
        "sep11_afghanistan_2001": ("9/11\n(2001)", 0.78, 0),
        "iraq_war_2003": ("Iraq War\n(2003)", 0.94, 0),
        "arab_spring_libya_2011": ("Arab Spring\n(2011)", 0.96, 0),
        "russia_ukraine_2022": ("Russia-Ukraine\n(2022)", 0.96, -420),
        "middle_east_2023": ("Middle East\n(2023-24)", 0.96, 420),
    }
    for _, ev in events.iterrows():
        s = pd.to_datetime(ev["start_date"])
        e = pd.to_datetime(ev["end_date"])
        ax1.axvspan(s, e, color=PALETTE["war"], alpha=0.11)
        ax2.axvspan(s, e, color=PALETTE["war"], alpha=0.11)
        txt, y_frac, dx_days = short_labels.get(ev["event_id"], (ev["event_name"], 0.92, 0))
        ax1.text(s + pd.Timedelta(days=dx_days), y_top * y_frac, txt, fontsize=8, color="#991B1B", fontweight="bold", ha="center", va="top")

    ax1.set_title("Historical Crude Oil Price Trends (Brent & WTI) vs. Geopolitical Risk (1987-2026)", pad=28, loc="left")
    ax1.set_ylabel("Price (USD / Barrel)")
    ax1.grid(True, alpha=0.7)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.fill_between(monthly["date"], 0, monthly["gpr"], color=PALETTE["war"], alpha=0.20)
    ax2.plot(monthly["date"], monthly["gpr"], color=PALETTE["war"], lw=1.5, label="Geopolitical Risk Index (GPR)")
    q75 = monthly["gpr"].quantile(0.75)
    q90 = monthly["gpr"].quantile(0.90)
    ax2.axhline(q75, color=PALETTE["brent"], ls=":", lw=1.2, label=f"75th Pct ({q75:.0f})")
    ax2.axhline(q90, color="#991B1B", ls="--", lw=1.2, label=f"90th Pct Shock ({q90:.0f})")
    ax2.set_ylabel("GPR Index")
    ax2.set_xlabel("Year")
    ax2.grid(True, alpha=0.7)
    ax2.legend(loc="upper right", ncol=3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    return _save(fig, out_dir / "01_trend_oil_gpr_timeline.png")


def _chart_02_event_study(daily: pd.DataFrame, events: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(12, 6.2))
    colors = ["#DC2626", "#64748B", "#7C3AED", "#0284C7", "#D97706", "#059669"]

    d = daily.sort_values("date").reset_index(drop=True)
    for idx, ev in events.iterrows():
        t0 = pd.to_datetime(ev["start_date"])
        pos = int(d["date"].searchsorted(t0))
        if pos >= len(d):
            continue
        start_i = max(0, pos - 30)
        end_i = min(len(d) - 1, pos + 90)
        sub = d.iloc[start_i : end_i + 1].copy()
        base = float(d.iloc[pos]["brent_price"])
        sub["rel_day"] = np.arange(start_i - pos, end_i - pos + 1)
        sub["indexed"] = (sub["brent_price"] / base) * 100.0
        peak_val = float(sub[sub["rel_day"] >= 0]["indexed"].max())
        c = colors[idx % len(colors)]
        lw = 2.4 if ev["event_id"] in {"gulf_war_1990", "russia_ukraine_2022", "middle_east_2023"} else 1.7
        ax.plot(sub["rel_day"], sub["indexed"], lw=lw, color=c, label=f"{ev['event_name']} (Peak: {peak_val - 100:+.1f}%)")

    ax.axvline(0, color=PALETTE["ink"], ls="--", lw=1.4)
    ax.axhline(100, color="#94A3B8", ls=":", lw=1.1)
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min, y_max * 1.04)
    ax.text(2.0, y_max * 0.99, "War Onset (T = 0)", fontsize=9.5, fontweight="bold", color=PALETTE["ink"], va="top", bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"})
    ax.set_title("War Event Study: Normalized Brent Price Trajectory (T-30 to T+90 Trading Days)", loc="left", pad=64)
    ax.set_xlabel("Trading Days Relative to Conflict Onset (T = 0)")
    ax.set_ylabel("Indexed Brent Price (T0 = 100)")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.8, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, out_dir / "02_war_event_study_line.png")


def _chart_03_threats_vs_acts(monthly: pd.DataFrame, out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.4, 1.0]})

    m = monthly.dropna(subset=["gprt", "gpra", "brent_vol_m"]).copy()
    ax1.plot(m["date"], m["gprt"].rolling(6).mean(), color=PALETTE["brent"], lw=2.0, label="GPR Threats (6M Avg)")
    ax1.plot(m["date"], m["gpra"].rolling(6).mean(), color=PALETTE["war"], lw=2.0, alpha=0.9, label="GPR Acts (6M Avg)")
    ax1.set_title("Geopolitical Threats vs. Realized Acts Over Time", loc="left")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("GPR Sub-Index (6-Month Rolling Mean)")
    ax1.grid(True, alpha=0.7)
    ax1.legend(loc="upper left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    lags = list(range(0, 7))
    corr_threats = [m["brent_vol_m"].corr(m["gprt"].shift(k)) for k in lags]
    corr_acts = [m["brent_vol_m"].corr(m["gpra"].shift(k)) for k in lags]
    x = np.arange(len(lags))
    w = 0.36
    ax2.bar(x - w / 2, corr_threats, width=w, color=PALETTE["brent"], label="GPR Threats vs. Volatility")
    ax2.bar(x + w / 2, corr_acts, width=w, color=PALETTE["war"], label="GPR Acts vs. Volatility")
    ax2.axhline(0, color=PALETTE["ink"], lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Lag {k}M" for k in lags])
    ax2.set_title("Lag Correlation with Brent Volatility", loc="left")
    ax2.set_ylabel("Pearson Correlation (r)")
    ax2.grid(True, axis="y", alpha=0.7)
    ax2.legend(loc="upper right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    return _save(fig, out_dir / "03_threats_vs_acts.png")


def _chart_04_spread_volatility(daily: pd.DataFrame, out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 6.8), sharex=True)
    fig.subplots_adjust(hspace=0.18)

    d = daily.dropna(subset=["brent_vol_30d"]).copy()
    q75 = float(d["brent_vol_30d"].quantile(0.75))
    q90 = float(d["brent_vol_30d"].quantile(0.90))

    ax1.plot(d["date"], d["brent_vol_30d"], color=PALETTE["ink"], lw=1.0, alpha=0.85, label="30-Day Annualized Volatility (%)")
    ax1.fill_between(d["date"], q90, d["brent_vol_30d"].clip(lower=q90), color=PALETTE["shock"], alpha=0.30, label=f"Oil Shock Zone (>= {q90:.1f}%)")
    ax1.axhline(q75, color=PALETTE["elevated"], ls="--", lw=1.2, label=f"Elevated Risk ({q75:.1f}%)")
    ax1.axhline(q90, color=PALETTE["shock"], ls="--", lw=1.2)
    ax1.set_title("Brent 30-Day Annualized Volatility Regimes & Brent-WTI Spread", loc="left", pad=10)
    ax1.set_ylabel("Annualized Volatility (%)")
    ax1.set_ylim(0, min(180, d["brent_vol_30d"].max() * 1.05))
    ax1.grid(True, alpha=0.7)
    ax1.legend(loc="upper left", ncol=3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Clip extreme 1-day Apr 2020 spread spike visually with annotation so long-term structure is clear
    spread_clipped = d["brent_wti_spread"].clip(-15, 30)
    ax2.fill_between(d["date"], 0, spread_clipped, where=spread_clipped >= 0, color=PALETTE["brent"], alpha=0.35, label="Brent Premium (>0)")
    ax2.fill_between(d["date"], 0, spread_clipped, where=spread_clipped < 0, color=PALETTE["wti"], alpha=0.35, label="WTI Premium (<0)")
    ax2.plot(d["date"], spread_clipped, color=PALETTE["muted"], lw=0.7, alpha=0.8)
    ax2.axhline(0, color=PALETTE["ink"], lw=0.9)
    ax2.set_ylabel("Brent - WTI Spread ($/bbl)")
    ax2.set_xlabel("Year (Note: Apr 20, 2020 negative WTI anomaly clipped at +$30 for readability)")
    ax2.grid(True, alpha=0.7)
    ax2.legend(loc="upper left", ncol=2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    return _save(fig, out_dir / "04_spread_volatility_trend.png")


def _chart_05a_corr_regime(monthly: pd.DataFrame, out_dir: Path) -> Path:
    cols = ["brent_mean", "wti_mean", "brent_wti_spread", "brent_return_m", "brent_vol_m", "gpr", "gprt", "gpra"]
    labels = ["Brent", "WTI", "Spread", "Return %", "Vol %", "GPR", "Threats", "Acts"]
    m = monthly.dropna(subset=cols).copy()
    thresh = float(m["gpr"].quantile(0.75))
    norm_corr = m[m["gpr"] < thresh][cols].corr()
    war_corr = m[m["gpr"] >= thresh][cols].corr()
    norm_corr.index = norm_corr.columns = labels
    war_corr.index = war_corr.columns = labels

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8))
    sns.heatmap(norm_corr, ax=ax1, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0, square=True, cbar=False, annot_kws={"size": 8.5})
    ax1.set_title(f"Normal Geopolitical Regime (GPR < {thresh:.1f}, n={len(m[m['gpr'] < thresh])})", fontsize=11.5)

    sns.heatmap(war_corr, ax=ax2, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0, square=True, cbar=True, cbar_kws={"shrink": 0.82, "label": "Pearson r"}, annot_kws={"size": 8.5})
    ax2.set_title(f"High-GPR / War Regime (GPR >= {thresh:.1f}, n={len(m[m['gpr'] >= thresh])})", fontsize=11.5, color="#991B1B")

    fig.suptitle("Comparative Correlation Heatmap: Oil Market & Geopolitical Risk (Normal vs. War Regime)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save(fig, out_dir / "05a_correlation_heatmap_regime.png")


def _chart_05b_corr_country(monthly: pd.DataFrame, out_dir: Path) -> Path:
    country_cols = [c for c in monthly.columns if c.startswith("gprc_")]
    oil_cols = ["brent_mean", "wti_mean", "brent_wti_spread", "brent_vol_m", "brent_return_m"]
    oil_labels = ["Brent Price", "WTI Price", "Brent-WTI Spread", "Brent Volatility", "Monthly Return %"]
    country_labels = [c.replace("gprc_", "").upper() for c in country_cols]

    m = monthly.dropna(subset=oil_cols + country_cols)
    mat = pd.DataFrame(index=country_labels, columns=oil_labels, dtype=float)
    for c_col, c_lbl in zip(country_cols, country_labels):
        for o_col, o_lbl in zip(oil_cols, oil_labels):
            mat.loc[c_lbl, o_lbl] = m[c_col].corr(m[o_col])

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    sns.heatmap(mat, ax=ax, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-0.6, vmax=0.6, center=0, linewidths=0.5, cbar_kws={"label": "Pearson Correlation (r)"}, annot_kws={"size": 9.5})
    ax.set_title("Country-Level Geopolitical Risk (GPRC) vs. Global Oil Market Metrics", loc="left", pad=12)
    ax.set_ylabel("Country Geopolitical Risk Index")
    fig.tight_layout()
    return _save(fig, out_dir / "05b_correlation_heatmap_country.png")


def _chart_06_regime_distribution(monthly: pd.DataFrame, out_dir: Path) -> Path:
    order = ["Normal", "Elevated", "Oil Shock"]
    pal = {"Normal": PALETTE["normal"], "Elevated": PALETTE["elevated"], "Oil Shock": PALETTE["shock"]}
    m = monthly.dropna(subset=["volatility_regime", "brent_return_m", "gpr"]).copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    sns.boxplot(data=m, x="volatility_regime", y="brent_return_m", hue="volatility_regime", order=order, palette=pal, legend=False, ax=ax1, width=0.52)
    ax1.axhline(0, color=PALETTE["ink"], ls="--", lw=1.0)
    ax1.set_title("Monthly Brent Return (%) by Volatility Regime", loc="left")
    ax1.set_xlabel("Market Volatility Regime")
    ax1.set_ylabel("Monthly Return (%)")
    ax1.grid(True, axis="y", alpha=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    sns.violinplot(data=m, x="volatility_regime", y="gpr", hue="volatility_regime", order=order, palette=pal, legend=False, ax=ax2, inner="quartile", cut=0)
    ax2.set_title("Geopolitical Risk (GPR) Distribution by Volatility Regime", loc="left")
    ax2.set_xlabel("Market Volatility Regime")
    ax2.set_ylabel("GPR Index")
    ax2.grid(True, axis="y", alpha=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    return _save(fig, out_dir / "06_regime_distribution.png")


def _chart_07_pair_plot(monthly: pd.DataFrame, out_dir: Path) -> Path:
    cols = ["brent_mean", "wti_mean", "brent_wti_spread", "brent_vol_m", "gpr"]
    rename = {
        "brent_mean": "Brent ($)",
        "wti_mean": "WTI ($)",
        "brent_wti_spread": "Spread ($)",
        "brent_vol_m": "Volatility (%)",
        "gpr": "GPR Index",
        "volatility_regime": "Regime",
    }
    sub = monthly.dropna(subset=cols + ["volatility_regime"])[cols + ["volatility_regime"]].rename(columns=rename)
    pal = {"Normal": PALETTE["normal"], "Elevated": PALETTE["elevated"], "Oil Shock": PALETTE["shock"]}

    g = sns.pairplot(
        sub,
        hue="Regime",
        hue_order=["Normal", "Elevated", "Oil Shock"],
        palette=pal,
        diag_kind="kde",
        plot_kws={"alpha": 0.62, "s": 24, "edgecolor": "none"},
        diag_kws={"fill": True, "alpha": 0.35},
        height=2.25,
    )
    g.fig.suptitle("Multivariate Pair Plot: Crude Oil Prices, Volatility & GPR by Market Regime", y=1.02, fontsize=13.5, fontweight="bold")
    return _save(g.fig, out_dir / "07_pair_plot.png")


def _draw_candlesticks(ax: plt.Axes, dates: pd.Series, opens: pd.Series, highs: pd.Series, lows: pd.Series, closes: pd.Series, width: float) -> None:
    x = mdates.date2num(dates)
    for xi, o, h, l, c in zip(x, opens, highs, lows, closes):
        color = PALETTE["up"] if c >= o else PALETTE["down"]
        ax.plot([xi, xi], [l, h], color=color, lw=0.9, zorder=2)
        body_bottom = min(o, c)
        body_height = max(abs(c - o), 0.15)
        ax.add_patch(Rectangle((xi - width / 2, body_bottom), width, body_height, facecolor=color, edgecolor=color, lw=0.6, alpha=0.9, zorder=3))


def _chart_08_candlestick(ohlc_daily: pd.DataFrame, monthly: pd.DataFrame, out_dir: Path) -> Path:
    fig = plt.figure(figsize=(13.5, 8.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.1, 0.75, 1.5], hspace=0.28)
    ax_candle = fig.add_subplot(gs[0])
    ax_vol = fig.add_subplot(gs[1], sharex=ax_candle)
    ax_monthly = fig.add_subplot(gs[2])

    # Top: Daily Brent Futures OHLCV during 2021-10 to 2024-06 (Russia-Ukraine + Middle East Escalation)
    brent_d = ohlc_daily[(ohlc_daily["symbol"] == "Brent") & (ohlc_daily["date"] >= "2021-10-01") & (ohlc_daily["date"] <= "2024-06-30")].copy()
    _draw_candlesticks(ax_candle, brent_d["date"], brent_d["open"], brent_d["high"], brent_d["low"], brent_d["close"], width=1.1)
    ax_candle.plot(brent_d["date"], brent_d["ma20"], color=PALETTE["ma20"], lw=1.3, label="MA 20")
    ax_candle.plot(brent_d["date"], brent_d["ma50"], color=PALETTE["ma50"], lw=1.3, label="MA 50")

    ax_candle.set_ylim(brent_d["low"].min() * 0.94, brent_d["high"].max() * 1.12)
    for dt_str, lbl in [("2022-02-24", "Russia-Ukraine War\n(Feb 24, 2022)"), ("2023-10-07", "Israel-Hamas War\n(Oct 7, 2023)")]:
        dt = pd.to_datetime(dt_str)
        ax_candle.axvline(dt, color=PALETTE["war"], ls="--", lw=1.2)
        ax_candle.text(dt + pd.Timedelta(days=10), brent_d["high"].max() * 1.09, lbl, fontsize=8.5, fontweight="bold", color="#991B1B", va="top", bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FECACA", "alpha": 0.92})

    ax_candle.set_title("Daily Brent Futures Candlestick Chart (OHLCV) During Recent War Shocks (2021-2024)", loc="left", pad=24)
    ax_candle.set_ylabel("Price (USD / bbl)")
    ax_candle.grid(True, alpha=0.65)
    legend_handles = [
        Patch(facecolor=PALETTE["up"], label="Bullish Day (Close >= Open)"),
        Patch(facecolor=PALETTE["down"], label="Bearish Day (Close < Open)"),
        plt.Line2D([0], [0], color=PALETTE["ma20"], lw=1.5, label="MA20"),
        plt.Line2D([0], [0], color=PALETTE["ma50"], lw=1.5, label="MA50"),
    ]
    ax_candle.legend(handles=legend_handles, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=4, fontsize=8.5, frameon=False)
    ax_candle.spines["top"].set_visible(False)
    ax_candle.spines["right"].set_visible(False)
    plt.setp(ax_candle.get_xticklabels(), visible=False)

    bar_colors = np.where(brent_d["close"] >= brent_d["open"], PALETTE["up"], PALETTE["down"])
    ax_vol.bar(brent_d["date"], brent_d["volume"] / 1000.0, color=bar_colors, alpha=0.65, width=1.1)
    ax_vol.set_ylabel("Volume (k)")
    ax_vol.grid(True, alpha=0.65)
    ax_vol.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_vol.spines["top"].set_visible(False)
    ax_vol.spines["right"].set_visible(False)

    # Bottom: Monthly Spot Brent OHLC Candlestick (2016-2026)
    m_sub = monthly[monthly["date"] >= "2016-01-01"].copy()
    _draw_candlesticks(ax_monthly, m_sub["date"], m_sub["brent_open"], m_sub["brent_high"], m_sub["brent_low"], m_sub["brent_close"], width=18.0)
    ax_monthly.plot(m_sub["date"], m_sub["brent_ma12"], color=PALETTE["ink"], lw=1.4, ls="--", label="12M Moving Average")
    ax_monthly.set_title("Monthly Brent Spot Candlestick Chart (2016-2026) — Macro Swings & War Wicks", loc="left", pad=8)
    ax_monthly.set_ylabel("Price (USD / bbl)")
    ax_monthly.set_xlabel("Date")
    ax_monthly.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_monthly.grid(True, alpha=0.65)
    ax_monthly.legend(loc="upper left")
    ax_monthly.spines["top"].set_visible(False)
    ax_monthly.spines["right"].set_visible(False)

    return _save(fig, out_dir / "08_candlestick_war_ohlc.png")


def _chart_09_forecast(preds: pd.DataFrame, metrics: pd.DataFrame, fi: pd.DataFrame, out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.8), gridspec_kw={"height_ratios": [1.45, 1.0]})
    fig.subplots_adjust(hspace=0.34)

    ax1.plot(preds["date"], preds["actual_brent"], color=PALETTE["ink"], lw=2.3, label="Actual Brent Price")
    ax1.plot(preds["date"], preds["pred_arima"], color=PALETTE["wti"], lw=1.6, ls="--", label="ARIMA")
    ax1.plot(preds["date"], preds["pred_sarimax_gpr"], color=PALETTE["war"], lw=1.7, alpha=0.9, label="SARIMAX + GPR")
    ax1.plot(preds["date"], preds["pred_gb_gpr"], color=PALETTE["brent"], lw=1.6, ls="-.", label="Gradient Boosting + GPR")

    summary_lines = [
        f"{r['model']}: MAE={r['mae']:.2f} USD | RMSE={r['rmse']:.2f} USD | MAPE={r['mape']:.1f}% | Dir={r['directional_accuracy']:.1f}%"
        for _, r in metrics.iterrows()
    ]
    ax1.set_ylim(0, max(preds["actual_brent"].max(), preds["pred_arima"].max()) * 1.30)
    ax1.text(
        0.015,
        0.96,
        "\n".join(summary_lines),
        transform=ax1.transAxes,
        fontsize=8.0,
        va="top",
        bbox={"boxstyle": "round,pad=0.42", "facecolor": "#FFFFFF", "edgecolor": "#CBD5E1", "alpha": 0.95},
        family="monospace",
    )
    ax1.set_title("Out-of-Sample Brent Price Forecasting Comparison (Chronological 20% Test Split: 2019-2026)", loc="left", pad=26)
    ax1.set_ylabel("Brent Price (USD / bbl)")
    ax1.grid(True, alpha=0.7)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=4, frameon=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    top_fi = fi.head(10).iloc[::-1]
    bar_colors = [PALETTE["war"] if "gpr" in f else PALETTE["wti"] for f in top_fi["feature"]]
    ax2.barh(top_fi["feature"], top_fi["importance"], color=bar_colors, alpha=0.88)
    ax2.set_title("Top 10 Predictive Features in Gradient Boosting + GPR (Crimson = Geopolitical Risk Features)", loc="left", pad=8)
    ax2.set_xlabel("Relative Feature Importance")
    ax2.grid(True, axis="x", alpha=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    return _save(fig, out_dir / "09_forecast_comparison.png")


def generate_all_charts(data_dir: Path, out_dir: Path) -> dict[str, Path]:
    """Generate and save all 10 high-resolution PNG charts."""
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    daily = pd.read_csv(data_dir / "oil_gpr_daily.csv", parse_dates=["date"])
    monthly = pd.read_csv(data_dir / "oil_gpr_monthly.csv", parse_dates=["date"])
    ohlc_daily = pd.read_csv(data_dir / "oil_ohlc_daily.csv", parse_dates=["date"])
    events = pd.read_csv(data_dir / "war_events.csv")
    preds = pd.read_csv(data_dir / "forecast_results.csv", parse_dates=["date"])
    metrics = pd.read_csv(data_dir / "model_metrics.csv")
    fi = pd.read_csv(data_dir / "feature_importance.csv")

    return {
        "01_trend_oil_gpr_timeline": _chart_01_timeline(monthly, events, out_dir),
        "02_war_event_study_line": _chart_02_event_study(daily, events, out_dir),
        "03_threats_vs_acts": _chart_03_threats_vs_acts(monthly, out_dir),
        "04_spread_volatility_trend": _chart_04_spread_volatility(daily, out_dir),
        "05a_correlation_heatmap_regime": _chart_05a_corr_regime(monthly, out_dir),
        "05b_correlation_heatmap_country": _chart_05b_corr_country(monthly, out_dir),
        "06_regime_distribution": _chart_06_regime_distribution(monthly, out_dir),
        "07_pair_plot": _chart_07_pair_plot(monthly, out_dir),
        "08_candlestick_war_ohlc": _chart_08_candlestick(ohlc_daily, monthly, out_dir),
        "09_forecast_comparison": _chart_09_forecast(preds, metrics, fi, out_dir),
    }


if __name__ == "__main__":
    charts = generate_all_charts(Path("data/processed"), Path("assets/charts"))
    for k, p in charts.items():
        print(f"{k}: {p} ({p.stat().st_size / 1024:.1f} KB)")
