from pathlib import Path
from src.generate_charts import EXPECTED_CHARTS, generate_all_charts


def test_generate_all_charts_creates_ten_valid_pngs(tmp_path):
    out = generate_all_charts(Path("data/processed"), tmp_path)
    assert set(out.keys()) == set(EXPECTED_CHARTS)
    for key, path in out.items():
        assert path.exists(), f"Missing {key}"
        raw = path.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Not valid PNG: {path}"
        assert len(raw) > 20_000, f"Chart unexpectedly small: {path}"


def test_forecast_chart_does_not_trigger_matplotlib_latex_dollar_math():
    src = Path("src/generate_charts.py").read_text(encoding="utf-8")
    # Paired '$' in summary_lines causes Matplotlib mathtext rendering glitches
    assert "MAE=${r['mae']" not in src and "RMSE=${r['rmse']" not in src
