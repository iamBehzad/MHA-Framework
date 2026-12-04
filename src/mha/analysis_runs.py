"""Persistent, read-only Analysis Run orchestration."""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from mha.analysis import AnalysisEngine
from mha.aggregation import ResultAggregator
from mha.comparison import ComparisonBuilder
from mha.diagnostic_plotting import DiagnosticPlotter
from mha.plotting import ConvergencePlotter
from mha.reporting import ConvergenceAnalyzer, TrialFitnessAnalyzer
from mha.runtime import RuntimeAnalyzer
from mha.runtime_plotting import RuntimeComparisonPlotter
from mha.statistics import StatisticalAnalyzer
from mha.statistical_plotting import (
    AverageRankPlotter,
    CriticalDifferencePlotter,
    RankComparisonPlotter,
    BoxPlotter,
    ViolinPlotter,
    PairwiseStatisticalComparisonPlotter,
)


class AnalysisRunRunner:
    """Run campaign analysis and persist outputs separately from raw data."""

    RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")

    def __init__(
        self,
        root_dir: str | Path = "results",
        *,
        analysis_root_dir: str | Path | None = None,
        engine: AnalysisEngine | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.engine = engine or AnalysisEngine(root_dir=self.root_dir)
        self.analysis_root_dir = Path(
            analysis_root_dir
            if analysis_root_dir is not None
            else self.root_dir / "analysis_runs"
        )

    @classmethod
    def _validate_run_id(cls, run_id: Any) -> str:
        if not isinstance(run_id, str) or not cls.RUN_ID_PATTERN.fullmatch(run_id):
            raise ValueError(
                "run_id must contain only letters, numbers, underscores, "
                "hyphens, and dots, and must start with a letter or number."
            )
        if run_id.split(".")[0].upper() in {
            "CON", "PRN", "AUX", "NUL",
            *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10)),
        }:
            raise ValueError("run_id is a reserved filesystem name.")
        return run_id

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                json.dump(
                    payload,
                    stream,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    @staticmethod
    def _relative(path: str | Path, root: Path) -> str:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()

    def run_campaign(
        self,
        campaign_id: str,
        *,
        run_id: str | None = None,
        formats: Iterable[str] = ("svg", "png"),
        show_std: bool = True,
        dpi: int = 300,
        y_scale: str = "linear",
        include_average_rank: bool = True,
        include_diagnostic_plots: bool = False,
        diagnostic_algorithm: str | None = None,
        statistic: str = "mean_fitness",
    ) -> dict[str, Any]:
        """Analyze a Campaign, render plots, and persist a manifest."""
        if not isinstance(campaign_id, str) or not campaign_id.strip():
            raise ValueError("campaign_id must be a non-empty string.")
        if not isinstance(include_average_rank, bool):
            raise TypeError("include_average_rank must be a boolean.")
        if not isinstance(include_diagnostic_plots, bool):
            raise TypeError("include_diagnostic_plots must be a boolean.")
        if diagnostic_algorithm is not None and (
            not isinstance(diagnostic_algorithm, str)
            or not diagnostic_algorithm.strip()
        ):
            raise ValueError("diagnostic_algorithm must be a non-empty string or None.")
        if statistic not in ("mean_fitness", "median_fitness"):
            raise ValueError("statistic must be 'mean_fitness' or 'median_fitness'.")
        if isinstance(formats, str):
            raise TypeError("formats must be an iterable of format names.")
        try:
            output_formats = tuple(formats)
        except TypeError as exc:
            raise TypeError("formats must be an iterable of format names.") from exc

        if run_id is None:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            run_id = f"analysis_{timestamp}_{uuid.uuid4().hex[:8]}"
        run_id = self._validate_run_id(run_id)

        self.analysis_root_dir.mkdir(parents=True, exist_ok=True)
        if self.analysis_root_dir.is_symlink():
            raise ValueError("analysis_root_dir must not be a symbolic link.")

        run_dir = self.analysis_root_dir / run_id
        run_dir.mkdir(parents=False, exist_ok=False)

        created_at = datetime.now(timezone.utc).isoformat()
        manifest: dict[str, Any] = {
            "schema_version": "1.0",
            "run_id": run_id,
            "campaign_id": campaign_id,
            "created_at": created_at,
            "completed_at": None,
            "status": "running",
            "configuration": {
                "analyses": (
                    (
                        ["convergence", "average_rank", "rank_comparison", "critical_difference", "box_plot", "violin_plot", "pairwise_statistical_comparison", "runtime_comparison"]
                        if include_average_rank else ["convergence"]
                    )
                    + (["diagnostic_plots"] if include_diagnostic_plots else [])
                ),
                "comparison_statistic": statistic if include_average_rank else None,
                "include_diagnostic_plots": include_diagnostic_plots,
                "diagnostic_algorithm": diagnostic_algorithm,
                "plot_formats": list(output_formats),
                "show_standard_deviation": show_std,
                "plot_dpi": dpi,
                "y_scale": y_scale,
                "box_plot": {
                    "problems_per_page": BoxPlotter.DEFAULT_PROBLEMS_PER_PAGE,
                    "individual_plots": True,
                    "multipage_pdf": True,
                },
                "violin_plot": {
                    "problems_per_page": ViolinPlotter.DEFAULT_PROBLEMS_PER_PAGE,
                    "individual_plots": True,
                    "multipage_pdf": True,
                },
                "runtime_comparison": {
                    "statistic": "median",
                    "interval": "interquartile_range",
                    "layout": "standalone_and_aggregate",
                    "per_benchmark": True,
                    "grouped_benchmarks": True,
                    "overall_mean": "equal_weight_mean_of_problem_means",
                    "per_algorithm": True,
                },
            },
            "artifacts": {},
            "summary": {},
            "warnings": [],
            "errors": [],
        }
        manifest_path = run_dir / "manifest.json"
        self._write_json(manifest_path, manifest)

        try:
            campaign = self.engine.load_campaign(campaign_id)
            convergence = ConvergenceAnalyzer.analyze_campaign(campaign)

            convergence_path = run_dir / "convergence.json"
            self._write_json(convergence_path, convergence)

            plotting = ConvergencePlotter.plot_campaign(
                convergence,
                run_dir / "plots" / "convergence" / "overview",
                formats=output_formats,
                show_std=show_std,
                dpi=dpi,
                y_scale=y_scale,
            )

            manifest["artifacts"] = {
                "convergence_data": self._relative(convergence_path, run_dir),
                "convergence_plots": [
                    {
                        **item,
                        "path": self._relative(item["path"], run_dir),
                    }
                    for item in plotting["files"]
                ],
            }
            manifest["summary"] = {
                "campaign": campaign.get("summary", {}),
                "convergence": convergence.get("summary", {}),
                "plotting": plotting.get("summary", {}),
            }

            if include_diagnostic_plots:
                diagnostic_plotting = DiagnosticPlotter.plot_campaign(
                    campaign,
                    convergence,
                    run_dir / "plots" / "diagnostics",
                    diagnostic_algorithm=diagnostic_algorithm,
                    formats=output_formats,
                    dpi=dpi,
                )
                diagnostic_plotting["output_dir"] = self._relative(
                    diagnostic_plotting["output_dir"], run_dir
                )
                for trial_output in diagnostic_plotting.get(
                    "trial_diagnostics", []
                ):
                    for plot in trial_output.get("files", []):
                        plot["paths"] = [
                            self._relative(path, run_dir) for path in plot["paths"]
                        ]
                for plot in diagnostic_plotting.get(
                    "single_algorithm_convergence", []
                ):
                    plot["paths"] = [
                        self._relative(path, run_dir) for path in plot["paths"]
                    ]
                diagnostic_plot_path = run_dir / "diagnostic_plotting.json"
                self._write_json(diagnostic_plot_path, diagnostic_plotting)
                manifest["artifacts"].update({
                    "diagnostic_plot_data": self._relative(
                        diagnostic_plot_path, run_dir
                    ),
                    "diagnostic_plots": diagnostic_plotting,
                })
                manifest["summary"]["diagnostic_plots"] = (
                    diagnostic_plotting.get("summary", {})
                )
                if not diagnostic_plotting.get("summary", {}).get(
                    "total_plot_file_count", 0
                ):
                    manifest["warnings"].append({
                        "type": "diagnostic_plots_not_available",
                        "message": (
                            "No diagnostic plot files were generated. Check "
                            "Trial diagnostic availability and convergence records."
                        ),
                    })

            if include_average_rank:
                aggregation = ResultAggregator.aggregate_campaign(campaign)
                comparison = ComparisonBuilder.build(
                    aggregation,
                    statistic=statistic,
                )
                comparison_path = run_dir / "comparison.json"
                self._write_json(comparison_path, comparison)
                manifest["artifacts"]["comparison_data"] = self._relative(
                    comparison_path, run_dir
                )

                comparison_summary = comparison.get("summary", {})
                algorithm_count = comparison_summary.get("algorithm_count", 0)
                problem_count = comparison_summary.get("problem_count", 0)
                complete_problem_count = comparison_summary.get(
                    "complete_problem_count", 0
                )
                incomplete_problem_count = comparison_summary.get(
                    "incomplete_problem_count", 0
                )
                manifest["summary"]["comparison"] = {
                    "algorithm_count": algorithm_count,
                    "problem_count": problem_count,
                    "complete_problem_count": complete_problem_count,
                    "incomplete_problem_count": incomplete_problem_count,
                }
                if incomplete_problem_count:
                    manifest["warnings"].append({
                        "type": "incomplete_comparison_blocks",
                        "count": incomplete_problem_count,
                        "message": (
                            "Incomplete problem blocks were excluded from "
                            "average-rank calculation; see comparison.json "
                            "for per-problem eligibility reasons."
                        ),
                    })
                trial_fitness = TrialFitnessAnalyzer.analyze_campaign(campaign)
                trial_fitness_path = run_dir / "trial_fitness.json"
                self._write_json(trial_fitness_path, trial_fitness)
                manifest["artifacts"]["trial_fitness_data"] = self._relative(
                    trial_fitness_path, run_dir
                )
                trial_fitness_summary = trial_fitness.get("summary", {})
                trial_algorithm_count = trial_fitness_summary.get("algorithm_count", 0)
                trial_problem_count = trial_fitness_summary.get("problem_count", 0)

                runtime_data = RuntimeAnalyzer.analyze_campaign(campaign)
                runtime_data_path = run_dir / "runtime_comparison_data.json"
                self._write_json(runtime_data_path, runtime_data)
                manifest["artifacts"]["runtime_comparison_data"] = self._relative(
                    runtime_data_path, run_dir
                )

                runtime_plot = RuntimeComparisonPlotter.plot_suite(
                    runtime_data,
                    run_dir / "plots" / "runtime_comparison" / "overview",
                    formats=output_formats,
                    dpi=dpi,
                )
                runtime_plot_path = run_dir / "runtime_comparison.json"
                self._write_json(runtime_plot_path, runtime_plot)
                manifest["artifacts"].update({
                    "runtime_comparison_plot_data": self._relative(
                        runtime_plot_path, run_dir
                    ),
                    "runtime_comparison_plots": [
                        {
                            **item,
                            "path": self._relative(item["path"], run_dir),
                        }
                        for item in runtime_plot["files"]
                    ],
                })
                manifest["summary"]["runtime_comparison"] = {
                    **runtime_plot["summary"],
                    "status": (
                        "available"
                        if runtime_plot["summary"]["panel_count"] > 0
                        else "not_available"
                    ),
                }

                if runtime_data.get("exclusions"):
                    manifest["warnings"].append({
                        "type": "runtime_comparison_exclusions",
                        "count": len(runtime_data["exclusions"]),
                        "message": (
                            "Some Trial records were excluded from runtime "
                            "analysis; see runtime_comparison_data.json."
                        ),
                    })

                if runtime_plot["summary"]["panel_count"] == 0:
                    manifest["warnings"].append({
                        "type": "runtime_comparison_not_available",
                        "message": (
                            "Runtime comparison requires at least two "
                            "algorithms sharing the same problem, experiment "
                            "protocol, and execution mode."
                        ),
                    })
                if runtime_plot.get("skipped_panels"):
                    manifest["warnings"].append({
                        "type": "runtime_comparison_panels_skipped",
                        "count": len(runtime_plot["skipped_panels"]),
                        "message": (
                            "Some runtime panels had fewer than two comparable "
                            "algorithms; see runtime_comparison.json."
                        ),
                    })

                if trial_algorithm_count >= 2 and trial_problem_count >= 1:
                    box_plot = BoxPlotter.plot(
                        trial_fitness,
                        run_dir / "plots" / "box_plot",
                        formats=output_formats,
                        dpi=dpi,
                    )
                    box_plot_path = run_dir / "box_plot.json"
                    self._write_json(box_plot_path, box_plot)
                    manifest["artifacts"].update({
                        "box_plot_data": self._relative(box_plot_path, run_dir),
                        "box_plot_plots": [
                            {
                                **item,
                                "path": self._relative(item["path"], run_dir),
                            }
                            for item in box_plot["files"]
                        ],
                        "box_plot_individual_plots": [
                            {
                                **item,
                                "path": self._relative(item["path"], run_dir),
                            }
                            for item in box_plot.get("individual_files", [])
                        ],
                    })
                    if box_plot.get("pdf_file"):
                        manifest["artifacts"]["box_plot_pdf"] = {
                            **box_plot["pdf_file"],
                            "path": self._relative(box_plot["pdf_file"]["path"], run_dir),
                        }
                    manifest["summary"]["box_plot"] = {
                        **box_plot["summary"],
                        "status": "available",
                    }
                else:
                    manifest["summary"]["box_plot"] = {
                        "status": "not_available",
                        "algorithm_count": trial_algorithm_count,
                        "problem_count": trial_problem_count,
                    }
                    manifest["warnings"].append({
                        "type": "box_plot_not_available",
                        "message": (
                            "Box plotting requires successful Trial fitness "
                            "data from at least two algorithms and one problem."
                        ),
                    })

                if trial_algorithm_count >= 2 and trial_problem_count >= 1:
                    violin_plot = ViolinPlotter.plot(
                        trial_fitness,
                        run_dir / "plots" / "violin_plot",
                        formats=output_formats,
                        dpi=dpi,
                    )
                    violin_plot_path = run_dir / "violin_plot.json"
                    self._write_json(violin_plot_path, violin_plot)
                    manifest["artifacts"].update({
                        "violin_plot_data": self._relative(violin_plot_path, run_dir),
                        "violin_plot_plots": [
                            {
                                **item,
                                "path": self._relative(item["path"], run_dir),
                            }
                            for item in violin_plot["files"]
                        ],
                        "violin_plot_individual_plots": [
                            {
                                **item,
                                "path": self._relative(item["path"], run_dir),
                            }
                            for item in violin_plot.get("individual_files", [])
                        ],
                    })
                    if violin_plot.get("pdf_file"):
                        manifest["artifacts"]["violin_plot_pdf"] = {
                            **violin_plot["pdf_file"],
                            "path": self._relative(violin_plot["pdf_file"]["path"], run_dir),
                        }
                    manifest["summary"]["violin_plot"] = {
                        **violin_plot["summary"],
                        "status": "available",
                    }
                else:
                    manifest["summary"]["violin_plot"] = {
                        "status": "not_available",
                        "algorithm_count": trial_algorithm_count,
                        "problem_count": trial_problem_count,
                    }
                    manifest["warnings"].append({
                        "type": "violin_plot_not_available",
                        "message": (
                            "Violin plotting requires successful Trial fitness "
                            "data from at least two algorithms and one problem."
                        ),
                    })

                if trial_fitness.get("exclusions"):
                    manifest["warnings"].append({
                        "type": "trial_fitness_exclusions",
                        "count": len(trial_fitness["exclusions"]),
                        "message": (
                            "Some Trial records were excluded from the fitness "
                            "distribution analysis; see trial_fitness.json."
                        ),
                    })

                if algorithm_count < 2 or complete_problem_count < 1:
                    manifest["warnings"].append({
                        "type": "average_rank_not_available",
                        "algorithm_count": algorithm_count,
                        "complete_problem_count": complete_problem_count,
                        "message": (
                            "Average-rank plotting requires at least two "
                            "selected algorithms and one complete problem."
                        ),
                    })
                    manifest["summary"]["average_rank"] = {
                        "status": "not_available",
                        "algorithm_count": algorithm_count,
                        "complete_problem_count": complete_problem_count,
                    }
                else:
                    prepared = StatisticalAnalyzer.prepare(comparison)
                    prepared_path = run_dir / "statistical_prepared.json"
                    self._write_json(prepared_path, prepared)
                    average_rank = AverageRankPlotter.plot(
                        prepared,
                        run_dir / "plots" / "average_rank" / "overview",
                        formats=output_formats,
                        dpi=dpi,
                    )
                    average_rank_path = run_dir / "average_rank.json"
                    self._write_json(average_rank_path, average_rank)
                    manifest["artifacts"].update({
                        "statistical_prepared_data": self._relative(
                            prepared_path, run_dir
                        ),
                        "average_rank_data": self._relative(
                            average_rank_path, run_dir
                        ),
                        "average_rank_plots": [
                            {
                                **item,
                                "path": self._relative(item["path"], run_dir),
                            }
                            for item in average_rank["files"]
                        ],
                    })
                    manifest["summary"]["average_rank"] = {
                        **average_rank["summary"],
                        "statistic": statistic,
                        "status": "available",
                    }

                    rank_comparison = RankComparisonPlotter.plot(
                        prepared,
                        run_dir / "plots" / "rank_comparison" / "overview",
                        formats=output_formats,
                        dpi=dpi,
                    )
                    rank_comparison_path = run_dir / "rank_comparison.json"
                    self._write_json(rank_comparison_path, rank_comparison)
                    manifest["artifacts"].update({
                        "rank_comparison_data": self._relative(
                            rank_comparison_path, run_dir
                        ),
                        "rank_comparison_plots": [
                            {
                                **item,
                                "path": self._relative(item["path"], run_dir),
                            }
                            for item in rank_comparison["files"]
                        ],
                    })
                    manifest["summary"]["rank_comparison"] = {
                        **rank_comparison["summary"],
                        "status": "available",
                    }

                    statistical_analysis = StatisticalAnalyzer.analyze(prepared)
                    statistical_path = run_dir / "statistical_analysis.json"
                    self._write_json(statistical_path, statistical_analysis)
                    manifest["artifacts"]["statistical_analysis_data"] = (
                        self._relative(statistical_path, run_dir)
                    )
                    pairwise_wtl = statistical_analysis.get("pairwise_win_tie_loss")
                    if (
                        isinstance(pairwise_wtl, dict)
                        and pairwise_wtl.get("status") == "available"
                    ):
                        pairwise_plot = PairwiseStatisticalComparisonPlotter.plot(
                            prepared,
                            statistical_analysis,
                            run_dir / "plots" / "pairwise_statistical_comparison" / "overview",
                            formats=output_formats,
                            dpi=dpi,
                        )
                        pairwise_path = run_dir / "pairwise_statistical_comparison.json"
                        self._write_json(pairwise_path, pairwise_plot)
                        manifest["artifacts"].update({
                            "pairwise_statistical_comparison_data": self._relative(
                                pairwise_path, run_dir
                            ),
                            "pairwise_statistical_comparison_plots": [
                                {
                                    **item,
                                    "path": self._relative(item["path"], run_dir),
                                }
                                for item in pairwise_plot["files"]
                            ],
                        })
                        manifest["summary"]["pairwise_statistical_comparison"] = (
                            pairwise_plot["summary"]
                        )
                        if pairwise_plot.get("mode") == "descriptive":
                            pairwise_summary = pairwise_plot.get("summary", {})
                            manifest["warnings"].append({
                                "type": "pairwise_inference_suppressed",
                                "complete_problem_count": pairwise_summary.get(
                                    "complete_problem_count"
                                ),
                                "minimum_inferential_problem_count": pairwise_summary.get(
                                    "minimum_inferential_problem_count"
                                ),
                                "message": (
                                    "Pairwise output is descriptive only because "
                                    "the number of complete benchmark problems is "
                                    "below the theoretical minimum screening floor; "
                                    "no pairwise p-values are reported."
                                ),
                            })
                    else:
                        reason = (
                            pairwise_wtl.get("reason", "Pairwise win/tie/loss results are unavailable.")
                            if isinstance(pairwise_wtl, dict)
                            else "Pairwise win/tie/loss results are missing."
                        )
                        manifest["summary"]["pairwise_statistical_comparison"] = {
                            "status": "not_available",
                            "reason": reason,
                        }
                        manifest["warnings"].append({
                            "type": "pairwise_statistical_comparison_not_available",
                            "message": reason,
                        })

                    friedman = statistical_analysis["friedman"]
                    nemenyi = statistical_analysis["nemenyi"]
                    cd_data = statistical_analysis["critical_difference_diagram"]
                    manifest["summary"]["statistical_analysis"] = {
                        "friedman_status": friedman.get("status"),
                        "friedman_significant": friedman.get("significant"),
                        "friedman_p_value": friedman.get("p_value"),
                        "nemenyi_status": (
                            nemenyi.get("status") if isinstance(nemenyi, dict) else "not_run"
                        ),
                        "critical_difference_status": (
                            cd_data.get("status") if isinstance(cd_data, dict) else "not_run"
                        ),
                    }

                    if isinstance(cd_data, dict) and cd_data.get("status") == "available":
                        cd_plot = CriticalDifferencePlotter.plot(
                            prepared,
                            cd_data,
                            run_dir / "plots" / "critical_difference" / "overview",
                            formats=output_formats,
                            dpi=dpi,
                        )
                        cd_plot_path = run_dir / "critical_difference_diagram.json"
                        self._write_json(cd_plot_path, cd_plot)
                        manifest["artifacts"].update({
                            "critical_difference_data": self._relative(
                                cd_plot_path, run_dir
                            ),
                            "critical_difference_plots": [
                                {
                                    **item,
                                    "path": self._relative(item["path"], run_dir),
                                }
                                for item in cd_plot["files"]
                            ],
                        })
                        manifest["summary"]["critical_difference"] = {
                            **cd_plot["summary"],
                            "status": "available",
                            "critical_difference": cd_plot["critical_difference"],
                        }
                    else:
                        reason = (
                            cd_data.get("reason", "Critical Difference data unavailable.")
                            if isinstance(cd_data, dict)
                            else "Critical Difference analysis was not run."
                        )
                        manifest["summary"]["critical_difference"] = {
                            "status": "not_available",
                            "reason": reason,
                        }
                        manifest["warnings"].append({
                            "type": "critical_difference_not_available",
                            "message": reason,
                        })

            if convergence.get("exclusions"):
                manifest["warnings"].append({
                    "type": "convergence_exclusions",
                    "count": len(convergence["exclusions"]),
                    "message": "Some Trial records were excluded from convergence analysis.",
                })
            if plotting.get("warnings"):
                manifest["warnings"].extend(plotting["warnings"])
            if plotting.get("skipped_groups"):
                manifest["warnings"].append({
                    "type": "plot_groups_skipped",
                    "count": len(plotting["skipped_groups"]),
                    "message": "Some problem/protocol groups were not eligible for comparative plots.",
                })
            if plotting.get("summary", {}).get("plot_group_count", 0) == 0:
                manifest["warnings"].append({
                    "type": "convergence_plot_not_available",
                    "count": 0,
                    "message": "No eligible multi-algorithm problem/protocol group was available for comparative convergence plotting.",
                })

            manifest["status"] = (
                "completed_with_warnings"
                if manifest["warnings"]
                else "completed"
            )
            manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
            self._write_json(manifest_path, manifest)

            return {
                "run_id": run_id,
                "run_dir": str(run_dir),
                "manifest_path": str(manifest_path),
                "manifest": manifest,
            }

        except Exception as exc:
            manifest["status"] = "failed"
            manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
            manifest["errors"].append({
                "type": type(exc).__name__,
                "message": str(exc),
            })
            self._write_json(manifest_path, manifest)
            raise
