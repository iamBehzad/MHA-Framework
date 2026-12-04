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



TRIAL_FITNESS = {
    "campaign_id": "campaign_test",
    "records": [
        {
            "algorithm_id": "a",
            "algorithm": {"name": "Algorithm A"},
            "problem_id": "p1",
            "problem": {"name": "Problem One", "objective": "Sphere", "dimension": 2, "minmax": "min"},
            "trial_count": 2,
            "values": [1.0, 2.0],
            "trials": [],
        },
        {
            "algorithm_id": "b",
            "algorithm": {"name": "Algorithm B"},
            "problem_id": "p1",
            "problem": {"name": "Problem One", "objective": "Sphere", "dimension": 2, "minmax": "min"},
            "trial_count": 2,
            "values": [2.0, 3.0],
            "trials": [],
        },
    ],
    "exclusions": [],
    "summary": {
        "group_count": 2,
        "algorithm_count": 2,
        "problem_count": 1,
        "included_trial_count": 4,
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
        assert Path(output_dir).as_posix().endswith("plots/convergence/overview")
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
    ] == ["plots/convergence/overview/convergence.svg", "plots/convergence/overview/convergence.png"]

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



def test_analysis_run_persists_average_rank_artifacts(
    tmp_path,
    monkeypatch,
):
    prepared = {
        "campaign_id": "campaign_test",
        "statistic": "mean_fitness",
        "algorithm_ids": ["a", "b"],
        "problem_ids": ["p1", "p2"],
        "algorithms": {
            "a": {"name": "Algorithm A"},
            "b": {"name": "Algorithm B"},
        },
        "rank_matrix": [[1.0, 2.0], [2.0, 1.0]],
    }
    comparison = {
        "summary": {
            "algorithm_count": 2,
            "complete_problem_count": 2,
        }
    }
    average_rank_result = {
        "campaign_id": "campaign_test",
        "statistic": "mean_fitness",
        "average_ranks": [
            {
                "algorithm_id": "a",
                "algorithm_name": "Algorithm A",
                "average_rank": 1.5,
            },
            {
                "algorithm_id": "b",
                "algorithm_name": "Algorithm B",
                "average_rank": 1.5,
            },
        ],
        "problem_ids": ["p1", "p2"],
        "files": [],
        "summary": {
            "algorithm_count": 2,
            "complete_problem_count": 2,
            "file_count": 0,
        },
        "interpretation": "Descriptive ranking only.",
    }

    monkeypatch.setattr(
        "mha.analysis_runs.ConvergenceAnalyzer.analyze_campaign",
        lambda campaign: CONVERGENCE,
    )
    monkeypatch.setattr(
        "mha.analysis_runs.ConvergencePlotter.plot_campaign",
        lambda *args, **kwargs: {
            "files": [],
            "skipped_groups": [],
            "warnings": [],
            "summary": {"plot_group_count": 0, "file_count": 0},
        },
    )
    monkeypatch.setattr(
        "mha.analysis_runs.ResultAggregator.aggregate_campaign",
        lambda campaign: {"campaign_id": "campaign_test"},
    )
    monkeypatch.setattr(
        "mha.analysis_runs.TrialFitnessAnalyzer.analyze_campaign",
        lambda campaign: TRIAL_FITNESS,
    )
    monkeypatch.setattr(
        "mha.analysis_runs.ComparisonBuilder.build",
        lambda aggregation, statistic: comparison,
    )
    monkeypatch.setattr(
        "mha.analysis_runs.StatisticalAnalyzer.prepare",
        lambda value: prepared,
    )

    def fake_average_rank_plot(value, output_dir, *, formats, dpi):
        assert value == prepared
        assert formats == ("svg", "png")
        assert dpi == 300
        output = Path(output_dir)
        assert output.as_posix().endswith("plots/average_rank/overview")
        output.mkdir(parents=True, exist_ok=True)
        svg_path = output / "average_rank.svg"
        svg_path.write_text("<svg/>", encoding="utf-8")
        return {
            **average_rank_result,
            "files": [{"path": str(svg_path), "format": "svg"}],
        }

    monkeypatch.setattr(
        "mha.analysis_runs.AverageRankPlotter.plot",
        fake_average_rank_plot,
    )

    def fake_rank_comparison_plot(value, output_dir, *, formats, dpi):
        assert value == prepared
        assert formats == ("svg", "png")
        output = Path(output_dir)
        assert output.as_posix().endswith("plots/rank_comparison/overview")
        output.mkdir(parents=True, exist_ok=True)
        svg_path = output / "rank_comparison.svg"
        svg_path.write_text("<svg/>", encoding="utf-8")
        return {
            "files": [{"path": str(svg_path), "format": "svg"}],
            "summary": {
                "algorithm_count": 2,
                "complete_problem_count": 2,
                "file_count": 1,
            },
        }

    monkeypatch.setattr(
        "mha.analysis_runs.RankComparisonPlotter.plot",
        fake_rank_comparison_plot,
    )
    def fake_box_plot(value, output_dir, *, formats, dpi):
        assert value == TRIAL_FITNESS
        assert formats == ("svg", "png")
        output = Path(output_dir)
        assert output.as_posix().endswith("plots/box_plot")
        overview = output / "overview"
        individual = output / "individual"
        report = output / "report"
        overview.mkdir(parents=True, exist_ok=True)
        individual.mkdir(parents=True, exist_ok=True)
        report.mkdir(parents=True, exist_ok=True)
        svg_path = overview / "box_plot.svg"
        svg_path.write_text("<svg/>", encoding="utf-8")
        individual_path = individual / "box_plot_problem_001.svg"
        individual_path.write_text("<svg/>", encoding="utf-8")
        pdf_path = report / "box_plot.pdf"
        pdf_path.write_bytes(b"%PDF")
        return {
            "files": [{"path": str(svg_path), "format": "svg"}],
            "individual_files": [
                {"path": str(individual_path), "format": "svg", "problem_id": "p1"}
            ],
            "pdf_file": {"path": str(pdf_path), "format": "pdf", "page_count": 1},
            "summary": {
                "algorithm_count": 2,
                "problem_count": 1,
                "group_count": 2,
                "successful_trial_count": 4,
                "file_count": 3,
            },
        }

    monkeypatch.setattr(
        "mha.analysis_runs.BoxPlotter.plot",
        fake_box_plot,
    )

    def fake_violin_plot(value, output_dir, *, formats, dpi):
        assert value == TRIAL_FITNESS
        assert formats == ("svg", "png")
        output = Path(output_dir)
        assert output.as_posix().endswith("plots/violin_plot")
        overview = output / "overview"
        individual = output / "individual"
        report = output / "report"
        overview.mkdir(parents=True, exist_ok=True)
        individual.mkdir(parents=True, exist_ok=True)
        report.mkdir(parents=True, exist_ok=True)
        svg_path = overview / "violin_plot.svg"
        svg_path.write_text("<svg/>", encoding="utf-8")
        individual_path = individual / "violin_plot_problem_001.svg"
        individual_path.write_text("<svg/>", encoding="utf-8")
        pdf_path = report / "violin_plot.pdf"
        pdf_path.write_bytes(b"%PDF")
        return {
            "files": [{"path": str(svg_path), "format": "svg"}],
            "individual_files": [
                {"path": str(individual_path), "format": "svg", "problem_id": "p1"}
            ],
            "pdf_file": {"path": str(pdf_path), "format": "pdf", "page_count": 1},
            "summary": {
                "algorithm_count": 2,
                "problem_count": 1,
                "group_count": 2,
                "successful_trial_count": 4,
                "page_count": 1,
                "page_file_count": 1,
                "individual_plot_count": 1,
                "pdf_page_count": 1,
                "file_count": 3,
                "degenerate_group_count": 0,
            },
        }

    monkeypatch.setattr(
        "mha.analysis_runs.ViolinPlotter.plot",
        fake_violin_plot,
    )
    statistical_result = {
        "friedman": {"status": "available", "significant": True, "p_value": 0.04},
        "wilcoxon": {
            "status": "available",
            "alpha": 0.05,
            "comparison_count": 1,
            "comparisons": {
                "a__vs__b": {
                    "algorithm_a": "a",
                    "algorithm_b": "b",
                    "p_value": 0.04,
                    "holm_adjusted_p_value": 0.04,
                    "significant_holm": True,
                }
            },
        },
        "pairwise_win_tie_loss": {
            "status": "available",
            "unit": "problem",
            "comparison_count": 1,
            "comparisons": {
                "a__vs__b": {
                    "algorithm_a": "a",
                    "algorithm_b": "b",
                    "algorithm_a_wins": 1,
                    "ties": 0,
                    "algorithm_b_wins": 1,
                    "problem_count": 2,
                }
            },
        },
        "nemenyi": {"status": "available"},
        "critical_difference_diagram": {"status": "available", "reason": None},
    }
    monkeypatch.setattr(
        "mha.analysis_runs.StatisticalAnalyzer.analyze",
        lambda value: statistical_result,
    )

    def fake_cd_plot(value, cd_data, output_dir, *, formats, dpi):
        assert value == prepared
        assert cd_data == statistical_result["critical_difference_diagram"]
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        svg_path = output / "critical_difference.svg"
        svg_path.write_text("<svg/>", encoding="utf-8")
        return {
            "files": [{"path": str(svg_path), "format": "svg"}],
            "summary": {
                "algorithm_count": 2,
                "complete_problem_count": 2,
                "group_count": 1,
                "file_count": 1,
            },
            "critical_difference": 1.5,
        }

    monkeypatch.setattr(
        "mha.analysis_runs.CriticalDifferencePlotter.plot",
        fake_cd_plot,
    )

    def fake_pairwise_plot(value, analysis, output_dir, *, formats, dpi):
        assert value == prepared
        assert analysis == statistical_result
        assert formats == ("svg", "png")
        output = Path(output_dir)
        assert output.as_posix().endswith(
            "plots/pairwise_statistical_comparison/overview"
        )
        output.mkdir(parents=True, exist_ok=True)
        svg_path = output / "pairwise_statistical_comparison.svg"
        svg_path.write_text("<svg/>", encoding="utf-8")
        return {
            "files": [{"path": str(svg_path), "format": "svg"}],
            "summary": {
                "algorithm_count": 2,
                "complete_problem_count": 2,
                "pairwise_comparison_count": 1,
                "holm_significant_pair_count": 1,
                "file_count": 1,
                "status": "available",
            },
        }

    monkeypatch.setattr(
        "mha.analysis_runs.PairwiseStatisticalComparisonPlotter.plot",
        fake_pairwise_plot,
    )

    result = AnalysisRunRunner(
        analysis_root_dir=tmp_path / "analysis_runs",
        engine=FakeEngine(),
    ).run_campaign("campaign_test", run_id="run_average_rank")

    manifest = result["manifest"]
    assert manifest["configuration"]["analyses"] == [
        "convergence", "average_rank", "rank_comparison", "critical_difference", "box_plot", "violin_plot", "pairwise_statistical_comparison", "runtime_comparison"
    ]
    assert manifest["configuration"]["comparison_statistic"] == "mean_fitness"
    assert manifest["summary"]["average_rank"]["status"] == "available"
    assert manifest["artifacts"]["comparison_data"] == "comparison.json"
    assert manifest["artifacts"]["statistical_prepared_data"] == (
        "statistical_prepared.json"
    )
    assert manifest["artifacts"]["average_rank_data"] == "average_rank.json"
    assert manifest["artifacts"]["average_rank_plots"][0]["path"] == (
        "plots/average_rank/overview/average_rank.svg"
    )
    assert manifest["summary"]["rank_comparison"]["status"] == "available"
    assert manifest["artifacts"]["rank_comparison_data"] == "rank_comparison.json"
    assert manifest["artifacts"]["rank_comparison_plots"][0]["path"] == (
        "plots/rank_comparison/overview/rank_comparison.svg"
    )
    assert manifest["summary"]["box_plot"]["status"] == "available"
    assert manifest["artifacts"]["trial_fitness_data"] == "trial_fitness.json"
    assert manifest["artifacts"]["box_plot_data"] == "box_plot.json"
    assert manifest["artifacts"]["box_plot_plots"][0]["path"] == (
        "plots/box_plot/overview/box_plot.svg"
    )
    assert manifest["artifacts"]["box_plot_individual_plots"][0]["path"] == (
        "plots/box_plot/individual/box_plot_problem_001.svg"
    )
    assert manifest["artifacts"]["box_plot_pdf"]["path"] == "plots/box_plot/report/box_plot.pdf"
    assert manifest["configuration"]["box_plot"]["problems_per_page"] == 6
    assert manifest["configuration"]["violin_plot"]["problems_per_page"] == 6
    assert manifest["summary"]["violin_plot"]["status"] == "available"
    assert manifest["artifacts"]["violin_plot_data"] == "violin_plot.json"
    assert manifest["artifacts"]["violin_plot_plots"][0]["path"] == (
        "plots/violin_plot/overview/violin_plot.svg"
    )
    assert manifest["artifacts"]["violin_plot_individual_plots"][0]["path"] == (
        "plots/violin_plot/individual/violin_plot_problem_001.svg"
    )
    assert manifest["artifacts"]["violin_plot_pdf"]["path"] == (
        "plots/violin_plot/report/violin_plot.pdf"
    )
    assert manifest["summary"]["pairwise_statistical_comparison"]["status"] == "available"
    assert manifest["artifacts"]["pairwise_statistical_comparison_data"] == (
        "pairwise_statistical_comparison.json"
    )
    assert manifest["artifacts"]["pairwise_statistical_comparison_plots"][0]["path"] == (
        "plots/pairwise_statistical_comparison/overview/"
        "pairwise_statistical_comparison.svg"
    )
    assert manifest["summary"]["critical_difference"]["status"] == "available"
    assert manifest["artifacts"]["statistical_analysis_data"] == (
        "statistical_analysis.json"
    )
    assert manifest["artifacts"]["critical_difference_data"] == (
        "critical_difference_diagram.json"
    )
    assert manifest["artifacts"]["critical_difference_plots"][0]["path"] == (
        "plots/critical_difference/overview/critical_difference.svg"
    )
    assert manifest["summary"]["runtime_comparison"]["status"] == "not_available"
    assert manifest["artifacts"]["runtime_comparison_data"] == (
        "runtime_comparison_data.json"
    )
    assert manifest["artifacts"]["runtime_comparison_plot_data"] == (
        "runtime_comparison.json"
    )

    run_dir = Path(result["run_dir"])
    assert (run_dir / "comparison.json").is_file()
    assert (run_dir / "statistical_prepared.json").is_file()
    assert (run_dir / "average_rank.json").is_file()
    assert (run_dir / "rank_comparison.json").is_file()
    assert (run_dir / "trial_fitness.json").is_file()
    assert (run_dir / "box_plot.json").is_file()
    assert (run_dir / "violin_plot.json").is_file()
    assert (run_dir / "statistical_analysis.json").is_file()
    assert (run_dir / "critical_difference_diagram.json").is_file()
    assert (run_dir / "pairwise_statistical_comparison.json").is_file()
    assert (run_dir / "runtime_comparison_data.json").is_file()
    assert (run_dir / "runtime_comparison.json").is_file()


def test_analysis_run_warns_when_average_rank_is_not_available(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "mha.analysis_runs.ConvergenceAnalyzer.analyze_campaign",
        lambda campaign: CONVERGENCE,
    )
    monkeypatch.setattr(
        "mha.analysis_runs.ConvergencePlotter.plot_campaign",
        lambda *args, **kwargs: {
            "files": [],
            "skipped_groups": [],
            "warnings": [],
            "summary": {"plot_group_count": 0, "file_count": 0},
        },
    )
    monkeypatch.setattr(
        "mha.analysis_runs.ResultAggregator.aggregate_campaign",
        lambda campaign: {"campaign_id": "campaign_test"},
    )
    monkeypatch.setattr(
        "mha.analysis_runs.ComparisonBuilder.build",
        lambda aggregation, statistic: {
            "summary": {
                "algorithm_count": 1,
                "complete_problem_count": 0,
            }
        },
    )

    result = AnalysisRunRunner(
        analysis_root_dir=tmp_path / "analysis_runs",
        engine=FakeEngine(),
    ).run_campaign("campaign_test", run_id="run_no_average_rank")

    assert result["manifest"]["summary"]["average_rank"]["status"] == (
        "not_available"
    )
    assert any(
        item["type"] == "average_rank_not_available"
        for item in result["manifest"]["warnings"]
    )
    assert result["manifest"]["status"] == "completed_with_warnings"


def test_analysis_run_can_generate_optional_diagnostic_plots(tmp_path, monkeypatch):
    captured = {}

    monkeypatch.setattr(
        "mha.analysis_runs.ConvergenceAnalyzer.analyze_campaign",
        lambda campaign: CONVERGENCE,
    )
    monkeypatch.setattr(
        "mha.analysis_runs.ConvergencePlotter.plot_campaign",
        lambda *args, **kwargs: {
            "files": [],
            "skipped_groups": [],
            "summary": {"plot_group_count": 0, "file_count": 0},
        },
    )

    def fake_diagnostic_plot_campaign(
        campaign,
        convergence,
        output_dir,
        *,
        diagnostic_algorithm,
        formats,
        dpi,
    ):
        captured["diagnostic_algorithm"] = diagnostic_algorithm
        captured["campaign"] = campaign
        captured["convergence"] = convergence
        captured["output_dir"] = Path(output_dir)
        captured["formats"] = formats
        captured["dpi"] = dpi
        return {
            "output_dir": str(output_dir),
            "trial_diagnostics": [],
            "single_algorithm_convergence": [],
            "skipped_trials": [],
            "skipped_convergence": [],
            "summary": {
                "trial_count_with_diagnostics": 0,
                "single_convergence_plot_count": 0,
                "trial_plot_file_count": 0,
                "convergence_plot_file_count": 0,
                "total_plot_file_count": 0,
            },
        }

    monkeypatch.setattr(
        "mha.analysis_runs.DiagnosticPlotter.plot_campaign",
        fake_diagnostic_plot_campaign,
    )

    engine = FakeEngine()
    result = AnalysisRunRunner(
        analysis_root_dir=tmp_path / "analysis_runs",
        engine=engine,
    ).run_campaign(
        "campaign_test",
        run_id="run_diagnostics",
        include_average_rank=False,
        include_diagnostic_plots=True,
    )

    assert captured["diagnostic_algorithm"] is None
    assert captured["campaign"] is engine.campaign
    assert captured["convergence"] == CONVERGENCE
    assert captured["output_dir"].as_posix().endswith("plots/diagnostics")
    assert captured["formats"] == ("svg", "png")
    assert captured["dpi"] == 300
    assert result["manifest"]["configuration"]["include_diagnostic_plots"] is True
    assert result["manifest"]["configuration"]["diagnostic_algorithm"] is None
    assert "diagnostic_plots" in result["manifest"]["configuration"]["analyses"]
    assert result["manifest"]["artifacts"]["diagnostic_plot_data"] == (
        "diagnostic_plotting.json"
    )
    assert result["manifest"]["summary"]["diagnostic_plots"][
        "total_plot_file_count"
    ] == 0
    assert "diagnostic_plots_not_available" in [
        item["type"] for item in result["manifest"]["warnings"]
    ]

