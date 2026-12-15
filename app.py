"""Interactive Streamlit Dashboard: Global Oil Market & War Volatility Monitor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.dashboard_helpers import (
    compute_country_correlations,
    compute_event_study,
    compute_kpis,
    compute_regime_correlations,
    filter_by_date_range,
    load_dashboard_data,
    predict_scenario_brent,
)

st.set_page_config(
    page_title="Global Oil Market & War Volatility Monitor",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean Light Financial-Editorial CSS
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1400px; }
    .hero-banner {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #D97706;
        border-radius: 10px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1rem;
    }
    .hero-title { font-size: 1.65rem; font-weight: 800; color: #0F172A; margin: 0; }
    .hero-sub { font-size: 0.95rem; color: #475569; margin-top: 0.35rem; margin-bottom: 0; }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        height: 100%;
    }
    .kpi-label { font-size: 0.78rem; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-value { font-size: 1.65rem; font-weight: 800; color: #0F172A; margin: 0.25rem 0; }
    .kpi-sub { font-size: 0.82rem; color: #475569; }
    .badge-normal { background: #E0F2FE; color: #0369A1; padding: 2px 9px; border-radius: 999px; font-weight: 700; font-size: 0.76rem; }
    .badge-elevated { background: #FEF3C7; color: #B45309; padding: 2px 9px; border-radius: 999px; font-weight: 700; font-size: 0.76rem; }
    .badge-shock { background: #FEE2E2; color: #B91C1C; padding: 2px 9px; border-radius: 999px; font-weight: 700; font-size: 0.76rem; }
    .insight-box {
        background: #FFFBEB;
        border-left: 4px solid #D97706;
        padding: 0.85rem 1rem;
        border-radius: 6px;
        color: #1E293B;
        font-size: 0.92rem;
        margin-top: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PALETTE = {
    "brent": "#D97706",
    "wti": "#0284C7",
    "war": "#DC2626",
    "ink": "#0F172A",
    "up": "#16A34A",
    "down": "#DC2626",
    "ma20": "#2563EB",
    "ma50": "#7C3AED",
}


@st.cache_data(show_spinner=False)
def get_data() -> dict:
    return load_dashboard_data(Path("data/processed"))


data = get_data()
daily_all: pd.DataFrame = data["daily"]
monthly_all: pd.DataFrame = data["monthly"]
ohlc_daily_all: pd.DataFrame = data["ohlc_daily"]
events_df: pd.DataFrame = data["events"]
metrics_df: pd.DataFrame = data["metrics"]
forecasts_df: pd.DataFrame = data["forecasts"]
fi_df: pd.DataFrame = data["feature_importance"]
bundle: dict = data["model_bundle"]

# Header
st.markdown(
    """
    <div class="hero-banner">
      <p class="hero-title">Global Oil Market &amp; War Volatility Monitor</p>
      <p class="hero-sub">ศูนย์เฝ้าระวังผลกระทบความเสี่ยงสงคราม (Geopolitical Risk Index) ต่อตลาดน้ำมันดิบโลก Brent &amp; WTI (1987–2026) สำหรับนักลงทุนและนักวิเคราะห์พลังงาน</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Controls
st.sidebar.header("Filter & Control Panel")
preset_options = ["Full History (1987–2026)", "Recent War Era (2018–2026)"] + events_df["event_name"].tolist()
selected_preset = st.sidebar.selectbox("Quick War / Period Jump", preset_options, index=0)

min_dt = daily_all["date"].min().date()
max_dt = daily_all["date"].max().date()

if selected_preset == "Full History (1987–2026)":
    default_start, default_end = min_dt, max_dt
elif selected_preset == "Recent War Era (2018–2026)":
    default_start, default_end = pd.Timestamp("2018-01-01").date(), max_dt
else:
    ev_row = events_df[events_df["event_name"] == selected_preset].iloc[0]
    default_start = max(min_dt, (pd.to_datetime(ev_row["start_date"]) - pd.Timedelta(days=180)).date())
    default_end = min(max_dt, (pd.to_datetime(ev_row["end_date"]) + pd.Timedelta(days=270)).date())

date_range = st.sidebar.slider(
    "Date Range",
    min_value=min_dt,
    max_value=max_dt,
    value=(default_start, default_end),
    format="YYYY-MM",
)

benchmark_choice = st.sidebar.radio(
    "Oil Benchmark",
    ["Both (Brent & WTI)", "Brent Only", "WTI Only"],
    index=0,
)

gpr_component_label = st.sidebar.selectbox(
    "GPR Index Component",
    ["GPR Overall", "GPR Threats", "GPR Acts"],
    index=0,
)
gpr_daily_col = {"GPR Overall": "gprd", "GPR Threats": "gprd_threat", "GPR Acts": "gprd_act"}[gpr_component_label]
gpr_monthly_col = {"GPR Overall": "gpr", "GPR Threats": "gprt", "GPR Acts": "gpra"}[gpr_component_label]

st.sidebar.markdown("---")
st.sidebar.caption("Sources: U.S. EIA Spot Crude Oil, Caldara & Iacoviello Federal Reserve GPR Index, Yahoo Finance Futures OHLCV.")

# Filter Data
daily_f = filter_by_date_range(daily_all, pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]))
monthly_f = filter_by_date_range(monthly_all, pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]))

# Top KPI Strip
kpis = compute_kpis(daily_f, reference_gpr=daily_all["gprd"])
if not kpis["has_data"]:
    st.warning("ไม่พบข้อมูลในช่วงวันที่ที่เลือก กรุณาขยายช่วงเวลาบนแถบด้านซ้าย")
    st.stop()

regime_badge_cls = {
    "Normal": "badge-normal",
    "Elevated": "badge-elevated",
    "Oil Shock": "badge-shock",
}.get(kpis["regime"], "badge-normal")

c1, c2, c3, c4 = st.columns(4)
with c1:
    delta_sign = "+" if kpis["brent_delta"] >= 0 else ""
    delta_color = "#16A34A" if kpis["brent_delta"] >= 0 else "#DC2626"
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Brent Spot ({kpis['latest_date']})</div>
            <div class="kpi-value">${kpis['brent_latest']:.2f}</div>
            <div class="kpi-sub" style="color:{delta_color}; font-weight:600;">{delta_sign}${kpis['brent_delta']:.2f} ({delta_sign}{kpis['brent_pct']:.2f}%) vs prev day</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">WTI Spot &amp; Brent-WTI Spread</div>
            <div class="kpi-value">${kpis['wti_latest']:.2f}</div>
            <div class="kpi-sub">Spread: <b>{kpis['spread_latest']:+.2f} $/bbl</b></div>
        </div>""",
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">30-Day Annualized Volatility</div>
            <div class="kpi-value">{kpis['vol_latest']:.1f}%</div>
            <div class="kpi-sub">Regime: <span class="{regime_badge_cls}">{kpis['regime']}</span></div>
        </div>""",
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Geopolitical Risk (GPR Daily)</div>
            <div class="kpi-value">{kpis['gpr_latest']:.1f}</div>
            <div class="kpi-sub">Historical Percentile: <b>{kpis['gpr_percentile']:.1f}th</b></div>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

# 4 Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Market Overview, Candlestick & Timeline",
        "2. War Event Study",
        "3. Correlation Heatmaps, Pair Plot & Country Risk",
        "4. Oil Price Forecasting & Scenario Explorer",
    ]
)

# ------------------------------------------------------------------
# TAB 1: Market Overview, Line Chart Trends & Candlestick Chart
# ------------------------------------------------------------------
with tab1:
    st.subheader("Data Trend Line Chart: Crude Oil Prices vs. Geopolitical Risk")
    fig_line = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.64, 0.36]
    )
    if benchmark_choice in ("Both (Brent & WTI)", "Brent Only"):
        fig_line.add_trace(
            go.Scatter(x=daily_f["date"], y=daily_f["brent_price"], name="Brent Spot", line=dict(color=PALETTE["brent"], width=2)),
            row=1, col=1,
        )
    if benchmark_choice in ("Both (Brent & WTI)", "WTI Only"):
        fig_line.add_trace(
            go.Scatter(x=daily_f["date"], y=daily_f["wti_price"], name="WTI Spot", line=dict(color=PALETTE["wti"], width=1.6)),
            row=1, col=1,
        )
    if not monthly_f.empty and benchmark_choice != "WTI Only":
        fig_line.add_trace(
            go.Scatter(x=monthly_f["date"], y=monthly_f["brent_ma12"], name="Brent 12M MA", line=dict(color=PALETTE["ink"], width=1.4, dash="dash")),
            row=1, col=1,
        )

    fig_line.add_trace(
        go.Scatter(
            x=daily_f["date"], y=daily_f[gpr_daily_col], name=gpr_component_label,
            line=dict(color=PALETTE["war"], width=1.3), fill="tozeroy", fillcolor="rgba(220,38,38,0.14)",
        ),
        row=2, col=1,
    )
    for _, ev in events_df.iterrows():
        s, e = pd.to_datetime(ev["start_date"]), pd.to_datetime(ev["end_date"])
        if e >= daily_f["date"].min() and s <= daily_f["date"].max():
            fig_line.add_vrect(x0=s, x1=e, fillcolor="rgba(220,38,38,0.10)", line_width=0, row="all", col=1)

    fig_line.update_layout(
        height=520, template="plotly_white", hovermode="x unified",
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig_line.update_yaxes(title_text="Price (USD/bbl)", row=1, col=1)
    fig_line.update_yaxes(title_text=gpr_component_label, row=2, col=1)
    st.plotly_chart(fig_line, width="stretch")

    st.markdown("---")
    st.subheader("Candlestick Chart (OHLC) — กราฟแท่งเทียนราคาน้ำมันดิบ")
    cc1, cc2 = st.columns([1.4, 1.0])
    with cc1:
        candle_mode = st.radio(
            "Candlestick Granularity",
            ["Daily Futures OHLCV (2016–2026 + Volume)", "Monthly Historical Spot OHLC (1987–2026)"],
            horizontal=True,
        )
    with cc2:
        candle_symbol = st.radio("Candlestick Benchmark", ["Brent", "WTI"], horizontal=True)

    if candle_mode.startswith("Daily"):
        ohlc_sub = ohlc_daily_all[ohlc_daily_all["symbol"] == candle_symbol].copy()
        ohlc_sub = filter_by_date_range(ohlc_sub, max(ohlc_sub["date"].min(), pd.Timestamp(date_range[0])), pd.Timestamp(date_range[1]))
        if ohlc_sub.empty:
            st.info("ข้อมูล Daily Futures OHLCV เริ่มตั้งแต่ปี 2016 — กรุณาเลือกช่วงเวลาตั้งแต่ปี 2016 ขึ้นไป หรือสลับเป็นโหมด Monthly Historical OHLC")
        else:
            fig_c = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.74, 0.26])
            fig_c.add_trace(
                go.Candlestick(
                    x=ohlc_sub["date"], open=ohlc_sub["open"], high=ohlc_sub["high"],
                    low=ohlc_sub["low"], close=ohlc_sub["close"], name=f"{candle_symbol} OHLC",
                    increasing_line_color=PALETTE["up"], decreasing_line_color=PALETTE["down"],
                ),
                row=1, col=1,
            )
            fig_c.add_trace(go.Scatter(x=ohlc_sub["date"], y=ohlc_sub["ma20"], name="MA20", line=dict(color=PALETTE["ma20"], width=1.4)), row=1, col=1)
            fig_c.add_trace(go.Scatter(x=ohlc_sub["date"], y=ohlc_sub["ma50"], name="MA50", line=dict(color=PALETTE["ma50"], width=1.4)), row=1, col=1)
            vol_colors = np.where(ohlc_sub["close"] >= ohlc_sub["open"], "rgba(22,163,74,0.55)", "rgba(220,38,38,0.55)")
            fig_c.add_trace(go.Bar(x=ohlc_sub["date"], y=ohlc_sub["volume"], name="Volume", marker_color=vol_colors), row=2, col=1)
            fig_c.update_layout(
                height=520, template="plotly_white", xaxis_rangeslider_visible=False,
                margin=dict(l=20, r=20, t=25, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            fig_c.update_yaxes(title_text=f"{candle_symbol} (USD/bbl)", row=1, col=1)
            fig_c.update_yaxes(title_text="Volume", row=2, col=1)
            st.plotly_chart(fig_c, width="stretch")
    else:
        p = "brent" if candle_symbol == "Brent" else "wti"
        if monthly_f.empty:
            st.info("ไม่พบข้อมูลรายเดือนในช่วงวันที่ที่เลือก")
        else:
            fig_cm = go.Figure(
                data=[
                    go.Candlestick(
                        x=monthly_f["date"], open=monthly_f[f"{p}_open"], high=monthly_f[f"{p}_high"],
                        low=monthly_f[f"{p}_low"], close=monthly_f[f"{p}_close"], name=f"{candle_symbol} Monthly OHLC",
                        increasing_line_color=PALETTE["up"], decreasing_line_color=PALETTE["down"],
                    )
                ]
            )
            if candle_symbol == "Brent":
                fig_cm.add_trace(go.Scatter(x=monthly_f["date"], y=monthly_f["brent_ma12"], name="12M Moving Avg", line=dict(color=PALETTE["ink"], width=1.4, dash="dash")))
            fig_cm.update_layout(
                height=460, template="plotly_white", xaxis_rangeslider_visible=False,
                yaxis_title=f"{candle_symbol} Monthly Spot (USD/bbl)", margin=dict(l=20, r=20, t=25, b=20),
            )
            st.plotly_chart(fig_cm, width="stretch")

    st.markdown("---")
    st.subheader("Volatility Regimes & Brent–WTI Spread Trend")
    v1, v2 = st.columns(2)
    with v1:
        fig_vol = go.Figure()
        fig_vol.add_trace(go.Scatter(x=daily_f["date"], y=daily_f["brent_vol_30d"], name="30D Volatility (%)", line=dict(color=PALETTE["ink"], width=1.5)))
        q75_v = float(daily_all["brent_vol_30d"].quantile(0.75))
        q90_v = float(daily_all["brent_vol_30d"].quantile(0.90))
        fig_vol.add_hline(y=q75_v, line_dash="dash", line_color=PALETTE["brent"], annotation_text=f"Elevated ({q75_v:.1f}%)")
        fig_vol.add_hline(y=q90_v, line_dash="dash", line_color=PALETTE["war"], annotation_text=f"Oil Shock ({q90_v:.1f}%)")
        fig_vol.update_layout(height=340, template="plotly_white", yaxis_title="Annualized Volatility (%)", margin=dict(l=15, r=15, t=20, b=20))
        st.plotly_chart(fig_vol, width="stretch")
    with v2:
        fig_sp = go.Figure()
        fig_sp.add_trace(go.Scatter(x=daily_f["date"], y=daily_f["brent_wti_spread"].clip(-15, 30), name="Brent-WTI Spread", line=dict(color=PALETTE["brent"], width=1.5), fill="tozeroy", fillcolor="rgba(217,119,6,0.16)"))
        fig_sp.add_hline(y=0, line_color=PALETTE["ink"], line_width=1)
        fig_sp.update_layout(height=340, template="plotly_white", yaxis_title="Spread ($/bbl, clipped at +$30)", margin=dict(l=15, r=15, t=20, b=20))
        st.plotly_chart(fig_sp, width="stretch")


# ------------------------------------------------------------------
# TAB 2: War Event Study
# ------------------------------------------------------------------
with tab2:
    st.subheader("War Event Study: Normalized Brent Price Trajectory (T0 = 100)")
    ec1, ec2 = st.columns([2.2, 1.0])
    with ec1:
        selected_names = st.multiselect(
            "Select Conflicts to Compare",
            options=events_df["event_name"].tolist(),
            default=events_df["event_name"].tolist(),
        )
    with ec2:
        post_window = st.slider("Post-War Trading Days (T+)", min_value=30, max_value=150, value=90, step=15)

    sel_ids = events_df[events_df["event_name"].isin(selected_names)]["event_id"].tolist()
    traj_df, sum_df = compute_event_study(daily_all, events_df, sel_ids, pre_days=30, post_days=post_window)

    if traj_df.empty:
        st.info("กรุณาเลือกเหตุการณ์สงครามอย่างน้อย 1 เหตุการณ์เพื่อเปรียบเทียบ")
    else:
        fig_ev = px.line(
            traj_df, x="rel_day", y="indexed_brent", color="event_name",
            labels={"rel_day": "Trading Days Relative to Conflict Onset (T=0)", "indexed_brent": "Indexed Brent Price (T0 = 100)", "event_name": "Conflict"},
            template="plotly_white", height=460,
        )
        fig_ev.add_vline(x=0, line_dash="dash", line_color=PALETTE["ink"], annotation_text="War Onset (T=0)")
        fig_ev.add_hline(y=100, line_dash="dot", line_color="#94A3B8")
        fig_ev.update_layout(hovermode="x unified", margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_ev, width="stretch")

        st.markdown("#### Event Impact Comparison Table")
        st.dataframe(sum_df.sort_values("Peak Surge (%)", ascending=False), width="stretch", hide_index=True)
        st.markdown(
            """<div class="insight-box">
            <b>ข้อค้นพบสำหรับนักลงทุน:</b> สงครามที่กระทบเส้นทางขนส่งหรือแหล่งผลิตโดยตรง (เช่น สงครามอ่าวเปอร์เซีย 1990 และรัสเซีย–ยูเครน 2022) ดันราคา Brent พุ่งแรงทันทีภายใน 1–2 สัปดาห์แรก ขณะที่เหตุการณ์ที่กระทบอุปสงค์การเดินทาง (9/11) หรือถูกตลาดรับรู้ล่วงหน้า (อิรัก 2003) ราคามักอ่อนตัวลงหลังเริ่มปะทะ
            </div>""",
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------
# TAB 3: Comparative Correlation Heatmaps, Pair Plot & Country Risk
# ------------------------------------------------------------------
with tab3:
    st.subheader("Comparative Correlation Heatmaps: Normal vs. High-GPR / War Regime")
    gpr_q = st.slider("High-GPR / War Regime Threshold (Percentile)", min_value=50, max_value=90, value=75, step=5)
    corr_norm, corr_war = compute_regime_correlations(monthly_all, high_gpr_quantile=gpr_q / 100.0)
    gpr_thresh_val = float(monthly_all["gpr"].quantile(gpr_q / 100.0))

    h1, h2 = st.columns(2)
    with h1:
        fig_hn = px.imshow(
            corr_norm, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            aspect="auto", title=f"Normal Regime (GPR < {gpr_thresh_val:.1f})",
        )
        fig_hn.update_layout(height=430, margin=dict(l=10, r=10, t=40, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig_hn, width="stretch")
    with h2:
        fig_hw = px.imshow(
            corr_war, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            aspect="auto", title=f"High-GPR / War Regime (GPR >= {gpr_thresh_val:.1f})",
        )
        fig_hw.update_layout(height=430, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_hw, width="stretch")

    st.markdown(
        f"""<div class="insight-box">
        <b>Regime Shift Insight:</b> เมื่อเทียบ Heatmap สองฝั่งจะเห็นชัดว่า ในภาวะปกติความสัมพันธ์ระหว่าง GPR กับความผันผวน (Vol %) อยู่ที่ <b>{corr_norm.loc['GPR', 'Vol %']:+.2f}</b> แต่เมื่อเข้าสู่ภาวะความเสี่ยงสงครามสูง (GPR ≥ {gpr_thresh_val:.1f}) สหสัมพันธ์พุ่งเป็น <b>{corr_war.loc['GPR', 'Vol %']:+.2f}</b>!
        </div>""",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.subheader("Interactive Pair Plot (Scatter Matrix by Volatility Regime)")
    pair_df = monthly_all.dropna(subset=["brent_mean", "wti_mean", "brent_wti_spread", "brent_vol_m", "gpr", "volatility_regime"]).copy()
    fig_pair = px.scatter_matrix(
        pair_df,
        dimensions=["brent_mean", "wti_mean", "brent_wti_spread", "brent_vol_m", "gpr"],
        color="volatility_regime",
        category_orders={"volatility_regime": ["Normal", "Elevated", "Oil Shock"]},
        color_discrete_map={"Normal": "#0284C7", "Elevated": "#D97706", "Oil Shock": "#DC2626"},
        labels={
            "brent_mean": "Brent ($)", "wti_mean": "WTI ($)",
            "brent_wti_spread": "Spread ($)", "brent_vol_m": "Volatility (%)",
            "gpr": "GPR Index", "volatility_regime": "Regime",
        },
        opacity=0.65,
        height=640,
        template="plotly_white",
    )
    fig_pair.update_traces(diagonal_visible=True, marker=dict(size=4.5))
    fig_pair.update_layout(margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_pair, width="stretch")

    st.markdown("---")
    st.subheader("Country-Level GPR Correlation Heatmap & Threats vs. Acts")
    cr1, cr2 = st.columns([1.25, 1.0])
    with cr1:
        cmat = compute_country_correlations(monthly_all)
        fig_cm_heat = px.imshow(
            cmat, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-0.6, zmax=0.6,
            aspect="auto", title="Country Geopolitical Risk (GPRC) vs. Oil Market Metrics",
        )
        fig_cm_heat.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_cm_heat, width="stretch")
    with cr2:
        m_ta = monthly_all.dropna(subset=["gprt", "gpra", "brent_vol_m"])
        lags = list(range(0, 7))
        lag_df = pd.DataFrame(
            {
                "Lag": [f"Lag {k}M" for k in lags],
                "GPR Threats": [m_ta["brent_vol_m"].corr(m_ta["gprt"].shift(k)) for k in lags],
                "GPR Acts": [m_ta["brent_vol_m"].corr(m_ta["gpra"].shift(k)) for k in lags],
            }
        )
        fig_ta = go.Figure()
        fig_ta.add_trace(go.Bar(x=lag_df["Lag"], y=lag_df["GPR Threats"], name="GPR Threats", marker_color=PALETTE["brent"]))
        fig_ta.add_trace(go.Bar(x=lag_df["Lag"], y=lag_df["GPR Acts"], name="GPR Acts", marker_color=PALETTE["war"]))
        fig_ta.update_layout(
            barmode="group", height=420, template="plotly_white",
            title="Lag Correlation: Threats vs. Acts with Brent Volatility",
            yaxis_title="Pearson r", margin=dict(l=15, r=15, t=40, b=20),
        )
        st.plotly_chart(fig_ta, width="stretch")


# ------------------------------------------------------------------
# TAB 4: Forecasting & GPR Shock Scenario Explorer
# ------------------------------------------------------------------
with tab4:
    st.subheader("Out-of-Sample Brent Price Forecasting (Chronological 20% Test Split: 2019–2026)")

    best_rmse_row = metrics_df.sort_values("rmse").iloc[0]
    best_dir_row = metrics_df.sort_values("directional_accuracy", ascending=False).iloc[0]
    fm1, fm2, fm3 = st.columns(3)
    fm1.metric("Lowest RMSE Model", best_rmse_row["model"], f"RMSE ${best_rmse_row['rmse']:.2f} | MAPE {best_rmse_row['mape']:.2f}%")
    fm2.metric("Highest Directional Accuracy", best_dir_row["model"], f"{best_dir_row['directional_accuracy']:.2f}% Up/Down Correct")
    fm3.metric("Test Horizon (Zero Leakage)", f"{int(best_rmse_row['n_test'])} Months", f"{best_rmse_row['test_start']} → {best_rmse_row['test_end']}")

    show_models = st.multiselect(
        "Models to Display",
        ["ARIMA", "SARIMAX + GPR", "Gradient Boosting + GPR", "Naive (Last Month)"],
        default=["ARIMA", "SARIMAX + GPR", "Gradient Boosting + GPR"],
    )

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=forecasts_df["date"], y=forecasts_df["actual_brent"], name="Actual Brent", line=dict(color=PALETTE["ink"], width=2.6)))
    model_trace_cfg = {
        "ARIMA": ("pred_arima", PALETTE["wti"], "dash"),
        "SARIMAX + GPR": ("pred_sarimax_gpr", PALETTE["war"], "solid"),
        "Gradient Boosting + GPR": ("pred_gb_gpr", PALETTE["brent"], "dashdot"),
        "Naive (Last Month)": ("pred_naive", "#94A3B8", "dot"),
    }
    for m_name in show_models:
        col, clr, dash = model_trace_cfg[m_name]
        fig_fc.add_trace(go.Scatter(x=forecasts_df["date"], y=forecasts_df[col], name=m_name, line=dict(color=clr, width=1.8, dash=dash)))

    fig_fc.update_layout(
        height=430, template="plotly_white", hovermode="x unified",
        yaxis_title="Brent Monthly Average (USD/bbl)", margin=dict(l=20, r=20, t=25, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_fc, width="stretch")

    fcol1, fcol2 = st.columns([1.15, 1.0])
    with fcol1:
        st.markdown("#### Model Evaluation Metrics")
        st.dataframe(
            metrics_df[["model", "mae", "rmse", "mape", "directional_accuracy"]].rename(
                columns={"model": "Model", "mae": "MAE ($)", "rmse": "RMSE ($)", "mape": "MAPE (%)", "directional_accuracy": "Directional Acc (%)"}
            ),
            width="stretch",
            hide_index=True,
        )
        st.markdown("#### GPR Shock Scenario Explorer (Next-Month What-If)")
        st.caption(f"จำลองระดับดัชนีสงคราม GPR จากค่าล่าสุด ({bundle['latest_date']}) ด้วยโมเดล Gradient Boosting + GPR")
        shock_mult = st.slider("Geopolitical Risk Shock Multiplier", min_value=0.5, max_value=3.0, value=1.0, step=0.1, format="%.1fx")
        sim = predict_scenario_brent(bundle, shock_mult)
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Simulated GPR", f"{sim['simulated_gpr']:.1f}", f"{shock_mult:.1f}x baseline")
        sc2.metric("Latest Brent", f"${sim['latest_brent']:.2f}")
        sc3.metric("Predicted Next Month", f"${sim['predicted_brent']:.2f}", f"{sim['predicted_delta']:+.2f} ({sim['pct_change']:+.2f}%)")

    with fcol2:
        st.markdown("#### Top 10 Feature Importances (Gradient Boosting + GPR)")
        top_fi = fi_df.head(10).iloc[::-1].copy()
        top_fi["Group"] = np.where(top_fi["feature"].str.contains("gpr"), "Geopolitical Risk (GPR)", "Oil Market History")
        fig_fi = px.bar(
            top_fi, x="importance", y="feature", color="Group", orientation="h",
            color_discrete_map={"Geopolitical Risk (GPR)": PALETTE["war"], "Oil Market History": PALETTE["wti"]},
            template="plotly_white", height=390,
        )
        fig_fi.update_layout(margin=dict(l=15, r=15, t=20, b=20), yaxis_title="", xaxis_title="Relative Importance", legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig_fi, width="stretch")
