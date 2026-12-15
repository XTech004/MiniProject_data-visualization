from pathlib import Path
import re
import shutil
from streamlit.testing.v1 import AppTest

from src.dashboard_helpers import (
    compute_event_study,
    compute_kpis,
    compute_regime_correlations,
    load_dashboard_data,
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
    traj, summary = compute_event_study(
        data["daily"], data["events"], data["events"]["event_id"].tolist()[:2]
    )
    assert not traj.empty and {"event_name", "rel_day", "indexed_brent"} <= set(traj.columns)
    assert len(summary) == 2
    corr_norm, corr_war = compute_regime_correlations(data["monthly"])
    assert corr_norm.shape == corr_war.shape and corr_norm.shape[0] >= 6


def test_scenario_prediction_responds_to_gpr_multiplier():
    data = load_dashboard_data(Path("data/processed"))
    base = predict_scenario_brent(data["model_bundle"], 1.0)
    shock = predict_scenario_brent(data["model_bundle"], 2.5)
    assert base["predicted_brent"] > 0 and shock["predicted_brent"] > 0


def test_load_dashboard_data_survives_incompatible_pickle(tmp_path):
    # Review Finding #1: Cross-version sklearn/numpy pickle mismatch must fall back cleanly
    src_dir = Path("data/processed")
    for p in src_dir.iterdir():
        if p.is_file():
            shutil.copy2(p, tmp_path / p.name)
    (tmp_path / "gb_brent_model.joblib").write_bytes(b"corrupt-incompatible-pickle")
    data = load_dashboard_data(tmp_path)
    sim = predict_scenario_brent(data["model_bundle"], 1.5)
    assert sim["predicted_brent"] > 0


def test_requirements_streamlit_floor_supports_width_stretch():
    # Review Finding #5: width="stretch" requires Streamlit >= 1.51
    req = Path("requirements.txt").read_text(encoding="utf-8")
    m = re.search(r"streamlit>=(\d+)\.(\d+)", req)
    assert m is not None
    major, minor = int(m.group(1)), int(m.group(2))
    assert (major, minor) >= (1, 51)


def test_streamlit_app_renders_without_exceptions():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception
