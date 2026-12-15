from pathlib import Path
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


def test_streamlit_app_renders_without_exceptions():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception
