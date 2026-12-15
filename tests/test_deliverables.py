from pathlib import Path
import pandas as pd
from pptx import Presentation


def test_pptx_contains_all_eight_required_sections_and_real_metrics():
    pptx_path = Path("deliverables/MiniProject1_Presentation.pptx")
    assert pptx_path.exists()
    prs = Presentation(pptx_path)
    assert len(prs.slides) >= 10
    all_text = "\n".join(
        shape.text
        for slide in prs.slides
        for shape in slide.shapes
        if shape.has_text_frame
    )
    for heading in [
        "Objectives",
        "Methodology",
        "Data Analysis",
        "Visualization",
        "Storytelling",
        "Forecasting",
        "Interactive Dashboard",
        "Summary",
    ]:
        assert heading in all_text, f"Missing required slide section: {heading}"
    metrics = pd.read_csv("data/processed/model_metrics.csv")
    best_mae = f"{metrics['mae'].min():.2f}"
    assert best_mae in all_text
    pic_count = sum(
        1 for slide in prs.slides for shape in slide.shapes if shape.shape_type == 13
    )
    assert pic_count >= 6


def test_poster_script_and_readme_exist_with_valid_chart_refs():
    for p in [
        "deliverables/POSTER_CONTENT.md",
        "deliverables/VIDEO_SCRIPT_10MIN.md",
        "README.md",
    ]:
        content = Path(p).read_text(encoding="utf-8")
        assert len(content) > 500
    poster = Path("deliverables/POSTER_CONTENT.md").read_text(encoding="utf-8")
    for chart in [
        "01_trend_oil_gpr_timeline.png",
        "05a_correlation_heatmap_regime.png",
        "07_pair_plot.png",
        "08_candlestick_war_ohlc.png",
    ]:
        assert chart in poster
