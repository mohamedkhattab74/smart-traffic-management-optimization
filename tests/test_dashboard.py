import xml.etree.ElementTree as ET
from pathlib import Path
from streamlit.testing.v1 import AppTest

from traffic.viz import trace_svg


def test_svg_is_well_formed_and_includes_time_and_queue_counts():
    svg = trace_svg({"t": 23, "phase": 1, "state": "GREEN", "queue_2": 3, "queue_3": 2})
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "23" in svg
    assert "5 queued" in svg


def test_dashboard_renders_all_six_tabs_and_missing_results_guidance(monkeypatch):
    monkeypatch.setenv("TRAFFIC_RESULTS_DIR", ".app-test-no-results")
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception
    assert len(at.tabs) == 6
    assert any("run_experiments.py --stage all --quick" in alert.value for alert in at.info)


def test_dashboard_labels_quick_results_as_non_final(monkeypatch):
    project = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("TRAFFIC_RESULTS_DIR", str(project / "results"))
    app_path = project / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception
    assert any("not final research results" in alert.value for alert in at.warning)
