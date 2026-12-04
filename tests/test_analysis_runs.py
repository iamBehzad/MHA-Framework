import json
from pathlib import Path

import pytest

from mha.analysis_runs import AnalysisRunRunner


CAMPAIGN = {
    "campaign_id": "campaign_test",
    "experiments": [],
    "summary": {
        "experiment_count": 0,
        "complete_experiments": 0,
        "incomplete_experiments": 0,
        "loaded_trials": 0,
        "load_errors": 0,
        "discovery_errors": 0,
    },
}

CONVERGENCE = {
    "campaign_id": "campaign_test",
    "records": [],
    "exclusions": [],
    "summary": {
        "group_count": 0,
        "included_trial_count": 0,
        "excluded_record_count": 0,
    },
}


class FakeEngine:
    def __init__(self, campaign=None, error=None):
        self.campaign = campaign if campaign is not None else CAMPAIGN
        self.error = error
        self.calls = []

    def load_campaign(self, campaign_id):
        self.calls.append(campaign_id)
        if self.error is not None:
            raise self.error
        return self.campaign


def test_analysis_run_persists_manifest_and_convergence_json(
    tmp_path,
    monkeypatch,
):
    engine = FakeEngine()
    def fake_plot_campaign(
        convergence,
        output_dir,
        *,
        formats,
        show_std,
        dpi,
        y_scale,
    ):
        assert convergence == CONVERGENCE
        assert Path(output_dir).name == "plots"
        assert formats == ("svg", "png")
        assert show_std is True
        assert dpi == 300
        assert y_scale == "linear"
        plot_dir = Path(output_dir)
        plot_dir.mkdir(parents=True, exist_ok=True)
        svg_path = plot_dir / "convergence.svg"
        png_path = plot_dir / "convergence.png"
        svg_path.write_text("<svg/>", encoding="utf-8")
        png_path.write_bytes(b"png")
        return {
            "files": [
                {"path": str(svg_path), "format": "svg"},
                {"path": str(png_path), "format": "png"},
            ],
            "skipped_groups": [],
            "summary": {"plot_group_count": 1, "file_count": 2},
        }

    monkeypatch.setattr(
        "mha.analysis_runs.ConvergenceAnalyzer.analyze_campaign",
        lambda campaign: CONVERGENCE,
    )
    monkeypatch.setattr(
        "mha.analysis_runs.ConvergencePlotter.plot_campaign",
        fake_plot_campaign,
    )

    runner = AnalysisRunRunner(
        root_dir=tmp_path / "results",
        analysis_root_dir=tmp_path / "analysis_runs",
        engine=engine,
    )
    result = runner.run_campaign(
        "campaign_test",
        run_id="run_001",
        include_average_rank=False,
    )

    assert engine.calls == ["campaign_test"]
    assert result["manifest"]["status"] == "completed"
    assert result["manifest"]["warnings"] == []
    assert result["manifest"]["configuration"]["y_scale"] == "linear"
    assert result["manifest"]["configuration"]["show_standard_deviation"] is True
    assert result["manifest"]["artifacts"]["convergence_data"] == "convergence.json"
    assert [
        item["path"]
        for item in result["manifest"]["artifacts"]["convergence_plots"]
    ] == ["plots/convergence.svg", "plots/convergence.png"]

    manifest_path = Path(result["manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    convergence = json.loads(
        (manifest_path.parent / "convergence.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "completed"
    assert convergence == CONVERGENCE


def test_analysis_run_passes_log_scale_to_plotter_and_manifest(tmp_path, monkeypatch):
    captured = {}

    monkeypatch.setattr(
        "mha.analysis_runs.ConvergenceAnalyzer.analyze_campaign",
        lambda campaign: CONVERGENCE,
    )

    def fake_plot_campaign(convergence, output_dir, *, formats, show_std, dpi, y_scale):
        captured["y_scale"] = y_scale
        captured["show_std"] = show_std
        return {
            "files": [],
            "skipped_groups": [],
            "warnings": [],
            "summary": {"plot_group_count": 0, "file_count": 0},
        }

    monkeypatch.setattr(
        "mha.analysis_runs.ConvergencePlotter.plot_campaign",
        fake_plot_campaign,
    )

    result = AnalysisRunRunner(
        analysis_root_dir=tmp_path / "analysis_runs",
        engine=FakeEngine(),
    ).run_campaign(
        "campaign_test",
        run_id="run_log",
        y_scale="log",
        show_std=False,
        include_average_rank=False,
    )

    assert captured["y_scale"] == "log"
    assert captured["show_std"] is False
    assert result["manifest"]["configuration"]["y_scale"] == "log"
    assert result["manifest"]["configuration"]["show_standard_deviation"] is False


def test_analysis_run_records_warning_for_excluded_trials(
    tmp_path,
    monkeypatch,
):
    engine = FakeEngine()
    convergence = {
        **CONVERGENCE,
        "exclusions": [{"trial_id": "trial_1", "reason": "invalid curve"}],
    }
    monkeypatch.setattr(
        "mha.analysis_runs.ConvergenceAnalyzer.analyze_campaign",
        lambda campaign: convergence,
    )
    monkeypatch.setattr(
        "mha.analysis_runs.ConvergencePlotter.plot_campaign",
        lambda *args, **kwargs: {
            "files": [],
            "skipped_groups": [],
            "summary": {"plot_group_count": 0, "file_count": 0},
        },
    )

    result = AnalysisRunRunner(
        analysis_root_dir=tmp_path / "analysis_runs",
        engine=engine,
    ).run_campaign("campaign_test", run_id="run_warning")

    assert result["manifest"]["status"] == "completed_with_warnings"
    warning_types = [item["type"] for item in result["manifest"]["warnings"]]
    assert "convergence_exclusions" in warning_types
    assert "convergence_plot_not_available" in warning_types


def test_analysis_run_persists_failure_manifest_and_reraises(tmp_path):
    runner = AnalysisRunRunner(
        analysis_root_dir=tmp_path / "analysis_runs",
        engine=FakeEngine(error=RuntimeError("source unavailable")),
    )

    with pytest.raises(RuntimeError, match="source unavailable"):
        runner.run_campaign("campaign_test", run_id="run_failed")

    manifest_path = tmp_path / "analysis_runs" / "run_failed" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["errors"] == [
        {"type": "RuntimeError", "message": "source unavailable"}
    ]


def test_analysis_run_does_not_overwrite_existing_run(tmp_path):
    runner = AnalysisRunRunner(
        analysis_root_dir=tmp_path / "analysis_runs",
        engine=FakeEngine(),
    )
    runner.analysis_root_dir.mkdir(parents=True)
    existing = runner.analysis_root_dir / "run_existing"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        runner.run_campaign("campaign_test", run_id="run_existing")

    assert marker.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize(
    "run_id",
    ["", "../escape", "bad/name", "CON", ".hidden"],
)
def test_analysis_run_rejects_unsafe_run_ids(tmp_path, run_id):
    runner = AnalysisRunRunner(
        analysis_root_dir=tmp_path / "analysis_runs",
        engine=FakeEngine(),
    )

    with pytest.raises(ValueError):
        runner.run_campaign("campaign_test", run_id=run_id)
