from pathlib import Path
from src.generate_charts import EXPECTED_CHARTS, generate_all_charts


def test_generate_all_charts_creates_ten_valid_pngs():
    out = generate_all_charts(Path("data/processed"), Path("assets/charts"))
    assert set(out.keys()) == set(EXPECTED_CHARTS)
    for key, path in out.items():
        assert path.exists(), f"Missing {key}"
        raw = path.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Not valid PNG: {path}"
        assert len(raw) > 20_000, f"Chart unexpectedly small: {path}"
