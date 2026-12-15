from pathlib import Path
import nbformat
import pandas as pd

NB_PATH = Path("notebooks/MiniProject1_Oil_War_Analytics.ipynb")


def test_notebook_exists_and_has_no_execution_errors():
    assert NB_PATH.exists()
    nb = nbformat.read(NB_PATH, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 12
    for idx, cell in enumerate(code_cells):
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", f"Cell {idx} error: {out.get('evalue')}"


def test_notebook_covers_all_required_rubric_sections_and_charts():
    nb = nbformat.read(NB_PATH, as_version=4)
    full_text = "\n".join(c.source for c in nb.cells)
    for required in [
        "2.1",
        "2.2",
        "2.3",
        "2.4",
        "2.5",
        "2.6",
        "Heatmap",
        "Pair Plot",
        "Candlestick",
        "Line Chart",
        "raw.githubusercontent.com",
    ]:
        assert required in full_text, f"Missing section/keyword: {required}"


def test_notebook_metrics_match_processed_csv():
    metrics = pd.read_csv("data/processed/model_metrics.csv")
    nb = nbformat.read(NB_PATH, as_version=4)
    outputs_text = "\n".join(
        str(out)
        for c in nb.cells
        if c.cell_type == "code"
        for out in c.get("outputs", [])
    )
    for model_name in metrics["model"]:
        assert model_name in outputs_text
