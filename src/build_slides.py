"""Generate a 12-slide widescreen PowerPoint deck covering all 8 mandatory Mini Project 1 sections."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

# Unified Light Financial-Editorial Palette
C_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_NAVY = RGBColor(0x0F, 0x17, 0x2A)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_TEAL = RGBColor(0x02, 0x84, 0xC7)
C_CRIMSON = RGBColor(0xDC, 0x26, 0x26)
C_BORDER = RGBColor(0xE2, 0xE8, 0xF0)
C_SOFT_AMBER = RGBColor(0xFF, 0xFB, 0xEB)

FONT_MAIN = "Segoe UI"


def _set_slide_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, section_tag: str, title: str, page_num: int) -> None:
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.1))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_AMBER
    bar.line.fill.background()

    # Section kicker
    tb_tag = slide.shapes.add_textbox(Inches(0.6), Inches(0.24), Inches(9.5), Inches(0.32))
    p_tag = tb_tag.text_frame.paragraphs[0]
    p_tag.text = section_tag
    p_tag.font.name = FONT_MAIN
    p_tag.font.size = Pt(11)
    p_tag.font.bold = True
    p_tag.font.color.rgb = C_AMBER

    # Main title
    tb_title = slide.shapes.add_textbox(Inches(0.6), Inches(0.5), Inches(11.8), Inches(0.55))
    p_t = tb_title.text_frame.paragraphs[0]
    p_t.text = title
    p_t.font.name = FONT_MAIN
    p_t.font.size = Pt(24)
    p_t.font.bold = True
    p_t.font.color.rgb = C_NAVY

    # Divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.12), Inches(12.133), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = C_BORDER
    line.line.fill.background()

    # Footer
    tb_f = slide.shapes.add_textbox(Inches(0.6), Inches(7.12), Inches(10.5), Inches(0.3))
    pf = tb_f.text_frame.paragraphs[0]
    pf.text = "Mini Project 1: Global Oil Market & War Volatility Monitor (2/2569)"
    pf.font.name = FONT_MAIN
    pf.font.size = Pt(9.5)
    pf.font.color.rgb = C_MUTED

    tb_p = slide.shapes.add_textbox(Inches(11.8), Inches(7.12), Inches(0.93), Inches(0.3))
    pp = tb_p.text_frame.paragraphs[0]
    pp.text = f"{page_num}"
    pp.alignment = PP_ALIGN.RIGHT
    pp.font.name = FONT_MAIN
    pp.font.size = Pt(9.5)
    pp.font.bold = True
    pp.font.color.rgb = C_MUTED


def _add_card(slide, left: float, top: float, width: float, height: float, fill_color: RGBColor = C_WHITE, accent_color: RGBColor | None = None):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    card.line.color.rgb = C_BORDER
    card.line.width = Pt(1)
    if accent_color is not None:
        strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.09), Inches(height))
        strip.fill.solid()
        strip.fill.fore_color.rgb = accent_color
        strip.line.fill.background()
    return card


def _add_bullets(slide, left: float, top: float, width: float, height: float, items: list[tuple[str, str]], font_size: int = 13) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        r1 = p.add_run()
        r1.text = f"• {lead}: " if lead else "• "
        r1.font.name = FONT_MAIN
        r1.font.size = Pt(font_size)
        r1.font.bold = True
        r1.font.color.rgb = C_NAVY

        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_MAIN
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = C_MUTED


def _add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    from PIL import Image

    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def build_presentation(data_dir: Path, charts_dir: Path, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(data_dir / "model_metrics.csv")
    daily = pd.read_csv(data_dir / "oil_gpr_daily.csv", parse_dates=["date"])
    monthly = pd.read_csv(data_dir / "oil_gpr_monthly.csv", parse_dates=["date"])
    diag = json.loads((data_dir / "diagnostics.json").read_text(encoding="utf-8"))

    best_rmse = metrics.sort_values("rmse").iloc[0]
    best_dir = metrics.sort_values("directional_accuracy", ascending=False).iloc[0]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ----------------------------------------------------------
    # SLIDE 1: Cover
    # ----------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    _set_slide_bg(s1, C_NAVY)
    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    accent.fill.solid()
    accent.fill.fore_color.rgb = C_AMBER
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.95), Inches(1.5), Inches(11.4), Inches(0.5))
    p = tb.text_frame.paragraphs[0]
    p.text = "MINI PROJECT 1: DATA VISUALIZATION AND ANALYTICS (2/2569)"
    p.font.name = FONT_MAIN; p.font.size = Pt(14); p.font.bold = True; p.font.color.rgb = C_AMBER

    tb2 = s1.shapes.add_textbox(Inches(0.95), Inches(2.15), Inches(11.4), Inches(1.8))
    tf2 = tb2.text_frame; tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    p2.text = "Global Oil Market & War Volatility Monitor"
    p2.font.name = FONT_MAIN; p2.font.size = Pt(42); p2.font.bold = True; p2.font.color.rgb = C_WHITE

    p3 = tf2.add_paragraph()
    p3.space_before = Pt(12)
    p3.text = "การวิเคราะห์และพยากรณ์ผลกระทบของความเสี่ยงสงคราม (Geopolitical Risk Index) ต่อตลาดน้ำมันดิบโลก Brent & WTI (1987–2026)"
    p3.font.name = FONT_MAIN; p3.font.size = Pt(20); p3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # Bottom stat pills on cover
    stats = [
        (f"{len(daily):,}", "Trading Days (1987–2026)"),
        ("6 Major Wars", "Event Study Benchmarks"),
        ("4 Models", f"Best Dir Acc: {best_dir['directional_accuracy']:.1f}%"),
        ("Streamlit App", "Live Interactive Dashboard"),
    ]
    for i, (val, lbl) in enumerate(stats):
        x = 0.95 + i * 2.95
        box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(5.35), Inches(2.7), Inches(1.2))
        box.adjustments[0] = 0.08
        box.fill.solid(); box.fill.fore_color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        box.line.color.rgb = RGBColor(0x33, 0x41, 0x55)
        t = s1.shapes.add_textbox(Inches(x + 0.18), Inches(5.5), Inches(2.34), Inches(0.9))
        tf = t.text_frame
        pa = tf.paragraphs[0]; pa.text = val; pa.font.name = FONT_MAIN; pa.font.size = Pt(22); pa.font.bold = True; pa.font.color.rgb = C_AMBER
        pb = tf.add_paragraph(); pb.text = lbl; pb.font.name = FONT_MAIN; pb.font.size = Pt(11); pb.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # ----------------------------------------------------------
    # SLIDE 2: 1. Project Objectives & Target Users
    # ----------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    _set_slide_bg(s2, C_BG)
    _add_header(s2, "1. Project Objectives", "วัตถุประสงค์ของโครงงานและกลุ่มผู้ใช้งานเป้าหมาย", 2)

    _add_card(s2, 0.6, 1.4, 5.9, 5.4, C_WHITE, C_AMBER)
    tb = s2.shapes.add_textbox(Inches(0.9), Inches(1.6), Inches(5.3), Inches(0.45))
    p = tb.text_frame.paragraphs[0]; p.text = "กลุ่มผู้ใช้งานเป้าหมาย (Target Users)"; p.font.name = FONT_MAIN; p.font.size = Pt(17); p.font.bold = True; p.font.color.rgb = C_NAVY
    _add_bullets(s2, 0.9, 2.2, 5.3, 4.3, [
        ("นักลงทุนกองทุนพลังงาน", "ใช้ประเมินความเสี่ยงความผันผวนของราคา Brent & WTI เมื่อมีข่าวตึงเครียดทางภูมิรัฐศาสตร์"),
        ("นักวิเคราะห์สินค้าโภคภัณฑ์", "เปรียบเทียบรูปแบบการพุ่งของราคาในอดีตจากสงคราม 6 เหตุการณ์สำคัญ"),
        ("ผู้บริหารความเสี่ยง (Risk Managers)", "ใช้ระดับ Volatility Regime และสัญญาณ GPR ตัดสินใจบริหาร Hedging และขนาดพอร์ต"),
    ], font_size=13.5)

    _add_card(s2, 6.83, 1.4, 5.9, 5.4, C_WHITE, C_TEAL)
    tb = s2.shapes.add_textbox(Inches(7.13), Inches(1.6), Inches(5.3), Inches(0.45))
    p = tb.text_frame.paragraphs[0]; p.text = "วัตถุประสงค์หลัก (Project Objectives)"; p.font.name = FONT_MAIN; p.font.size = Pt(17); p.font.bold = True; p.font.color.rgb = C_NAVY
    _add_bullets(s2, 7.13, 2.2, 5.3, 4.3, [
        ("รวบรวมและเชื่อมโยงข้อมูลมาตรฐานโลก", "ผสาน EIA Brent/WTI Spot, Fed Geopolitical Risk Index (GPR) และ Futures OHLCV"),
        ("เปิดเผยรูปแบบผลกระทบด้วยภาพ", "ใช้ Line Chart, Candlestick, Comparative Correlation Heatmap และ Pair Plot"),
        ("พยากรณ์ราคาน้ำมันโดยใช้สัญญาณสงคราม", "เปรียบเทียบ 4 โมเดลแบบเรียงเวลา (Zero Leakage) เพื่อวัดคุณค่าของดัชนี GPR"),
        ("สร้างแดชบอร์ดเชิงโต้ตอบใช้งานได้จริง", "พัฒนา Streamlit Dashboard ให้กรองช่วงสงครามและจำลอง GPR Shock ได้ทันที"),
    ], font_size=13.5)

    # ----------------------------------------------------------
    # SLIDE 3: 2. Methodology
    # ----------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    _set_slide_bg(s3, C_BG)
    _add_header(s3, "2. Methodology", "วิธีดำเนินงานแบบครบวงจร (End-to-End Analytics Pipeline)", 3)

    steps = [
        ("01", "Data Collection", "EIA Spot (Brent/WTI)\nFed GPR Daily & Monthly\nYahoo Futures OHLCV", C_AMBER),
        ("02", "Data Preparation", "Trading-day merge_asof\nCOVID -WTI Guard Flag\nVolatility & OHLC Features", C_TEAL),
        ("03", "Visualization", "Line, Candlestick,\nComparative Heatmaps,\nPair Plot & Event Study", C_NAVY),
        ("04", "Storytelling", "Regime Shift (-0.18→+0.57)\nSupply vs Demand Wars\nThreats vs Acts Impact", C_CRIMSON),
        ("05", "Forecasting", "ADF / ACF-PACF Check\nNaive, ARIMA, SARIMAX+GPR\nGradient Boosting + GPR", C_TEAL),
        ("06", "Dashboard", "Streamlit + Plotly Web App\n4 KPIs, 4 Interactive Tabs\nGPR Shock Simulator", C_AMBER),
    ]
    for i, (num, title, desc, clr) in enumerate(steps):
        row = i // 3
        col = i % 3
        x = 0.6 + col * 4.15
        y = 1.5 + row * 2.75
        _add_card(s3, x, y, 3.85, 2.4, C_WHITE, clr)
        t = s3.shapes.add_textbox(Inches(x + 0.25), Inches(y + 0.18), Inches(3.4), Inches(2.05))
        tf = t.text_frame; tf.word_wrap = True
        p0 = tf.paragraphs[0]; p0.text = f"STEP {num}"; p0.font.name = FONT_MAIN; p0.font.size = Pt(11); p0.font.bold = True; p0.font.color.rgb = clr
        p1 = tf.add_paragraph(); p1.text = title; p1.space_before = Pt(3); p1.font.name = FONT_MAIN; p1.font.size = Pt(16.5); p1.font.bold = True; p1.font.color.rgb = C_NAVY
        p2 = tf.add_paragraph(); p2.text = desc; p2.space_before = Pt(8); p2.font.name = FONT_MAIN; p2.font.size = Pt(12.5); p2.font.color.rgb = C_MUTED

    # ----------------------------------------------------------
    # SLIDE 4: 3. Data Analysis & Preparation
    # ----------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    _set_slide_bg(s4, C_BG)
    _add_header(s4, "3. Data Analysis", "การเตรียมข้อมูล ทำความสะอาด และสร้างตัวแปรสำคัญ", 4)

    _add_card(s4, 0.6, 1.4, 6.0, 5.4, C_WHITE, C_TEAL)
    tb = s4.shapes.add_textbox(Inches(0.88), Inches(1.58), Inches(5.5), Inches(0.4))
    p = tb.text_frame.paragraphs[0]; p.text = "แหล่งข้อมูลและขนาดชุดข้อมูล (1987–2026)"; p.font.name = FONT_MAIN; p.font.size = Pt(16.5); p.font.bold = True; p.font.color.rgb = C_NAVY
    _add_bullets(s4, 0.88, 2.1, 5.5, 4.5, [
        ("EIA Spot Prices (Daily)", f"{len(daily):,} วันทำการ (1987-05-20 ถึง {daily['date'].max().date()}) ทั้ง Brent และ WTI"),
        ("Federal Reserve GPR Index", f"{len(monthly)} เดือน ครอบคลุม Global GPR, Threats, Acts และ 10 ประเทศสำคัญ (USA, RUS, UKR, ISR, SAU ฯลฯ)"),
        ("Yahoo Finance Futures OHLCV", "5,031 แถว (2016–2026) สำหรับกราฟแท่งเทียนรายวันพร้อม Volume, MA20/MA50 และติดธงวันที่ WTI ติดลบ"),
        ("ความสมบูรณ์ของข้อมูล", "0 Duplicate dates และเชื่อมข่าว GPR รายวันครบ 100% ด้วย merge_asof (tolerance 3 วัน)"),
    ], font_size=13)

    _add_card(s4, 6.88, 1.4, 5.85, 5.4, C_WHITE, C_CRIMSON)
    tb = s4.shapes.add_textbox(Inches(7.16), Inches(1.58), Inches(5.3), Inches(0.4))
    p = tb.text_frame.paragraphs[0]; p.text = "การจัดการค่าผิดปกติ & Feature Engineering"; p.font.name = FONT_MAIN; p.font.size = Pt(16.5); p.font.bold = True; p.font.color.rgb = C_NAVY
    _add_bullets(s4, 7.16, 2.1, 5.3, 4.5, [
        ("COVID-19 Negative WTI Guard", "วันที่ 20 เม.ย. 2020 ราคา WTI ติดลบ -$36.98/bbl — ติดธง wti_negative_flag และป้องกัน return เพี้ยนแทนการลบทิ้ง"),
        ("30-Day Annualized Volatility", "คำนวณ std(return, 30) × √252 × 100 และแบ่ง 3 สภาวะตลาด (Normal < P75, Elevated P75–P90, Oil Shock ≥ P90)"),
        ("Brent–WTI Spread & 12M MA", "จับส่วนต่างความเสี่ยงอุปทานโลก (Brent) เทียบตลาดสหรัฐฯ (WTI)"),
        ("Strictly Lagged ML Features", "ใช้เฉพาะข้อมูล t-1 ลงไป (brent_lag, spread_lag, gpr_shock_ratio) เพื่อป้องกัน Data Leakage 100%"),
    ], font_size=13)

    # ----------------------------------------------------------
    # SLIDE 5: 4. Visualization — Line Chart Trends
    # ----------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    _set_slide_bg(s5, C_BG)
    _add_header(s5, "4. Data Visualization Results — Line Chart", "แนวโน้มราคาน้ำมันดิบ (Brent & WTI) เทียบดัชนีความเสี่ยงสงคราม GPR", 5)
    _add_card(s5, 0.55, 1.32, 12.23, 4.95, C_WHITE)
    _add_picture_fit(s5, charts_dir / "01_trend_oil_gpr_timeline.png", 0.65, 1.4, 12.03, 4.78)
    _add_card(s5, 0.55, 6.38, 12.23, 0.62, C_SOFT_AMBER, C_AMBER)
    tb = s5.shapes.add_textbox(Inches(0.82), Inches(6.46), Inches(11.8), Inches(0.45))
    p = tb.text_frame.paragraphs[0]; p.text = "Key Pattern: ยอดแหลมของดัชนี GPR ทะลุ 90th Percentile (>148) ตรงกับวิกฤตสงครามใหญ่ทุกครั้ง พร้อมกระตุ้นให้ Brent ดีดตัวเหนือเส้น 12M Moving Average"; p.font.name = FONT_MAIN; p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = C_NAVY

    # ----------------------------------------------------------
    # SLIDE 6: 4. Visualization — Candlestick Chart
    # ----------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    _set_slide_bg(s6, C_BG)
    _add_header(s6, "4. Data Visualization Results — Candlestick Chart", "กราฟแท่งเทียน (OHLCV) สะท้อนแรงเหวี่ยงราคาและไส้เทียนช่วงสงคราม", 6)
    _add_card(s6, 0.55, 1.32, 12.23, 4.95, C_WHITE)
    _add_picture_fit(s6, charts_dir / "08_candlestick_war_ohlc.png", 0.65, 1.4, 12.03, 4.78)
    _add_card(s6, 0.55, 6.38, 12.23, 0.62, C_SOFT_AMBER, C_CRIMSON)
    tb = s6.shapes.add_textbox(Inches(0.82), Inches(6.46), Inches(11.8), Inches(0.45))
    p = tb.text_frame.paragraphs[0]; p.text = "Key Pattern: ช่วงสงครามรัสเซีย–ยูเครน (ก.พ. 2022) แท่งเทียนรายวันมีไส้เทียนบนยาวและ Volume พุ่งสูงชัดเจน ขณะที่ช่วงปลายปี 2023 เหวี่ยงตัวสั้นกว่า"; p.font.name = FONT_MAIN; p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = C_NAVY

    # ----------------------------------------------------------
    # SLIDE 7: 4. Visualization — Comparative Correlation Heatmap
    # ----------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    _set_slide_bg(s7, C_BG)
    _add_header(s7, "4. Data Visualization Results — Comparative Correlation Heatmap", "เปรียบเทียบ Correlation Heatmap: สภาวะปกติ vs. สภาวะสงคราม", 7)
    _add_card(s7, 0.55, 1.32, 12.23, 4.82, C_WHITE)
    _add_picture_fit(s7, charts_dir / "05a_correlation_heatmap_regime.png", 0.65, 1.4, 12.03, 4.65)
    _add_card(s7, 0.55, 6.26, 12.23, 0.74, C_SOFT_AMBER, C_CRIMSON)
    tb = s7.shapes.add_textbox(Inches(0.82), Inches(6.34), Inches(11.8), Inches(0.58))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = "Major Finding (Regime Shift): ในตลาดปกติ GPR แทบไม่สัมพันธ์กับความผันผวน (r = -0.18) แต่เมื่อเข้าสู่ภาวะสงคราม (GPR ≥ 114.5) สหสัมพันธ์ระหว่าง GPR กับความผันผวนพุ่งสูงเป็น r = +0.57 (Threats +0.53, Acts +0.48)!"; p.font.name = FONT_MAIN; p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = C_NAVY

    # ----------------------------------------------------------
    # SLIDE 8: 4. Visualization — Pair Plot & Country Risk Heatmap
    # ----------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    _set_slide_bg(s8, C_BG)
    _add_header(s8, "4. Data Visualization Results — Pair Plot & Country GPR", "ความสัมพันธ์หลายตัวแปร (Pair Plot) และความเสี่ยงรายประเทศ (GPRC)", 8)
    _add_card(s8, 0.55, 1.32, 6.3, 5.55, C_WHITE)
    _add_picture_fit(s8, charts_dir / "07_pair_plot.png", 0.63, 1.4, 6.14, 5.38)
    _add_card(s8, 7.05, 1.32, 5.73, 5.55, C_WHITE)
    _add_picture_fit(s8, charts_dir / "05b_correlation_heatmap_country.png", 7.13, 1.45, 5.57, 4.25)
    tb = s8.shapes.add_textbox(Inches(7.2), Inches(5.8), Inches(5.45), Inches(0.95))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = "Pair Plot ชี้ชัดว่ากลุ่มสีแดง (Oil Shock) เกาะตัวอยู่ที่หางขวาของแกน Volatility และ GPR สูง ขณะที่ Brent–WTI เคลื่อนไหวเป็นเส้นตรงเดียวกัน (r ≈ 0.99)"; p.font.name = FONT_MAIN; p.font.size = Pt(11.5); p.font.color.rgb = C_NAVY

    # ----------------------------------------------------------
    # SLIDE 9: 5. Data Storytelling — War Event Study
    # ----------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    _set_slide_bg(s9, C_BG)
    _add_header(s9, "5. Data Storytelling", "การเล่าเรื่องด้วยข้อมูล: บทเรียนจากสงคราม 6 ครั้งใหญ่ (T-30 ถึง T+90 วัน)", 9)
    _add_card(s9, 0.55, 1.32, 7.65, 5.55, C_WHITE)
    _add_picture_fit(s9, charts_dir / "02_war_event_study_line.png", 0.65, 1.42, 7.45, 5.35)

    _add_card(s9, 8.4, 1.32, 4.38, 5.55, C_WHITE, C_AMBER)
    tb = s9.shapes.add_textbox(Inches(8.66), Inches(1.5), Inches(3.95), Inches(0.4))
    p = tb.text_frame.paragraphs[0]; p.text = "3 เรื่องเล่าหลักจากข้อมูล"; p.font.name = FONT_MAIN; p.font.size = Pt(16); p.font.bold = True; p.font.color.rgb = C_NAVY
    _add_bullets(s9, 8.66, 2.02, 3.95, 4.7, [
        ("Supply Shock พุ่งแรงสุด", "สงครามอ่าวเปอร์เซีย 1990 (+86.3% ใน 39 วัน) และรัสเซีย–ยูเครน 2022 (+31.5% ใน 8 วัน)"),
        ("Demand Shock ดึงราคาลงแต่ผันผวนสุด", "เหตุการณ์ 9/11 ราคาลด -10.9% ใน 90 วัน แต่ Volatility พุ่งถึง 95.7%"),
        ("Threats vs. Acts", "คำขู่สงคราม (Threats) สัมพันธ์กับผลตอบแทนระยะสั้น (+0.23) ส่วนการปะทะจริง (Acts) เลี้ยงความผันผวนให้ค้างสูง"),
    ], font_size=12.5)

    # ----------------------------------------------------------
    # SLIDE 10: 6. Forecasting Results
    # ----------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    _set_slide_bg(s10, C_BG)
    _add_header(s10, "6. Forecasting Results", "ผลการพยากรณ์ราคาน้ำมันดิบ Brent และประสิทธิภาพ 4 แบบจำลอง", 10)
    _add_card(s10, 0.55, 1.32, 7.85, 5.55, C_WHITE)
    _add_picture_fit(s10, charts_dir / "09_forecast_comparison.png", 0.65, 1.4, 7.65, 5.38)

    _add_card(s10, 8.58, 1.32, 4.2, 5.55, C_WHITE, C_TEAL)
    tb = s10.shapes.add_textbox(Inches(8.82), Inches(1.48), Inches(3.8), Inches(0.4))
    p = tb.text_frame.paragraphs[0]; p.text = "สรุปผลประเมิน (Test: 94 เดือน)"; p.font.name = FONT_MAIN; p.font.size = Pt(15.5); p.font.bold = True; p.font.color.rgb = C_NAVY

    metric_bullets = [
        ("ADF Stationarity", f"Level p={diag['adf_level']['p_value']:.2f} (Non-stationary) → Diff1 p={diag['adf_diff1']['p_value']:.4f} (Stationary, d=1)"),
    ]
    for _, row in metrics.iterrows():
        metric_bullets.append(
            (row["model"], f"MAE ${row['mae']:.2f} | RMSE ${row['rmse']:.2f} | MAPE {row['mape']:.2f}% | Dir {row['directional_accuracy']:.1f}%")
        )
    metric_bullets.append(
        ("บทสรุปโมเดล", f"ARIMA ทำ RMSE ต่ำสุด (${best_rmse['rmse']:.2f}) ส่วน SARIMAX + GPR ทำความแม่นยำทิศทางสูงสุด ({best_dir['directional_accuracy']:.2f}%)")
    )
    _add_bullets(s10, 8.82, 1.98, 3.82, 4.75, metric_bullets, font_size=11.5)

    # ----------------------------------------------------------
    # SLIDE 11: 7. Interactive Dashboard Development
    # ----------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    _set_slide_bg(s11, C_BG)
    _add_header(s11, "7. Interactive Dashboard Development", "การพัฒนาแดชบอร์ดเชิงโต้ตอบด้วย Python (Streamlit + Plotly)", 11)

    dash_cards = [
        ("Sidebar Controls & KPIs", "กรองช่วงเวลา 1987–2026, ปุ่ม Quick-Jump สงคราม 6 เหตุการณ์, สลับ Brent/WTI และ GPR Overall/Threats/Acts พร้อม 4 KPI Cards และ Volatility Regime Badge", C_AMBER),
        ("Tab 1: Market Overview & Candlestick", "กราฟเส้นแนวโน้มราคาคู่กับ GPR + กราฟแท่งเทียน (Candlestick) สลับดูได้ทั้ง Daily Futures OHLCV + Volume และ Monthly Historical OHLC", C_TEAL),
        ("Tab 2 & 3: Event Study, Heatmaps & Pair Plot", "เปรียบเทียบสงครามหลายเหตุการณ์แบบ T-30..T+90, Comparative Correlation Heatmap ปรับ Percentile ได้สด, Interactive Pair Plot และ Country GPR Heatmap", C_CRIMSON),
        ("Tab 4: Forecasting & GPR Shock Simulator", "กราฟ Actual vs. Predicted 4 โมเดล + Feature Importance + ตัวเลื่อน GPR Shock Multiplier (0.5x–3.0x) จำลองผลกระทบต่อราคา Brent เดือนถัดไป", C_NAVY),
    ]
    for i, (t_head, t_body, clr) in enumerate(dash_cards):
        row = i // 2
        col = i % 2
        x = 0.6 + col * 6.2
        y = 1.45 + row * 2.72
        _add_card(s11, x, y, 5.93, 2.45, C_WHITE, clr)
        tb = s11.shapes.add_textbox(Inches(x + 0.28), Inches(y + 0.22), Inches(5.4), Inches(2.05))
        tf = tb.text_frame; tf.word_wrap = True
        p1 = tf.paragraphs[0]; p1.text = t_head; p1.font.name = FONT_MAIN; p1.font.size = Pt(16.5); p1.font.bold = True; p1.font.color.rgb = clr
        p2 = tf.add_paragraph(); p2.text = t_body; p2.space_before = Pt(10); p2.font.name = FONT_MAIN; p2.font.size = Pt(13); p2.font.color.rgb = C_MUTED

    # ----------------------------------------------------------
    # SLIDE 12: 8. Summary & Recommendations
    # ----------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    _set_slide_bg(s12, C_BG)
    _add_header(s12, "8. Summary", "สรุปผลการดำเนินงานและข้อเสนอแนะสำหรับนักลงทุน", 12)

    _add_card(s12, 0.6, 1.45, 12.13, 3.45, C_WHITE, C_AMBER)
    tb = s12.shapes.add_textbox(Inches(0.9), Inches(1.65), Inches(11.5), Inches(0.4))
    p = tb.text_frame.paragraphs[0]; p.text = "ข้อค้นพบและแนวทางปฏิบัติสำหรับนักลงทุนพลังงาน (Key Takeaways)"; p.font.name = FONT_MAIN; p.font.size = Pt(17); p.font.bold = True; p.font.color.rgb = C_NAVY
    _add_bullets(s12, 0.9, 2.18, 11.5, 2.55, [
        ("1. จับสัญญาณ Regime Shift ที่ GPR ≥ 115 (P75)", "เมื่อความเสี่ยงสงครามทะลุ P75 ความสัมพันธ์ GPR–Volatility พุ่งจาก -0.18 เป็น +0.57 ควรปรับลด Leverage และทำ Volatility Hedging ทันที"),
        ("2. แยกแยะ Supply Shock vs. Demand Shock", "สงครามที่กระทบแหล่งผลิต/เส้นทางขนส่งดัน Brent พุ่งแรงและถ่าง Spread กว้าง ต่างจากวิกฤตอุปสงค์ที่ราคาลงแต่ความผันผวนสูง"),
        ("3. ใช้สัญญาณ GPR เสริมการจับทิศทางตลาด", f"ทั้ง Gradient Boosting + GPR และ SARIMAX + GPR ทำความแม่นยำทิศทางสูงสุดร่วมกันที่ {best_dir['directional_accuracy']:.2f}% ขณะที่ ARIMA คุมความคลาดเคลื่อนระดับราคาได้ดีที่สุด (MAE ${best_rmse['mae']:.2f})"),
    ], font_size=13.5)

    _add_card(s12, 0.6, 5.18, 12.13, 1.72, C_NAVY)
    tb = s12.shapes.add_textbox(Inches(0.9), Inches(5.38), Inches(11.5), Inches(1.3))
    tf = tb.text_frame; tf.word_wrap = True
    p1 = tf.paragraphs[0]; p1.text = "Project Deliverables Ready for Submission — Thank You & Q&A"; p1.font.name = FONT_MAIN; p1.font.size = Pt(18); p1.font.bold = True; p1.font.color.rgb = C_AMBER
    p2 = tf.add_paragraph(); p2.space_before = Pt(8); p2.text = "GitHub: https://github.com/XTech004/MiniProject_data-visualization  |  Colab Notebook (.ipynb)  |  Live Streamlit Dashboard (app.py)"; p2.font.name = FONT_MAIN; p2.font.size = Pt(13); p2.font.color.rgb = C_WHITE

    prs.save(out_path)
    return out_path


if __name__ == "__main__":
    p = build_presentation(
        Path("data/processed"),
        Path("assets/charts"),
        Path("deliverables/MiniProject1_Presentation.pptx"),
    )
    print(f"Saved presentation: {p} ({p.stat().st_size / 1024:.1f} KB)")
