"""Export audited campaign analysis results to a multi-sheet Excel workbook."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


class ExcelExporter:
    """Write existing campaign analysis outputs to an Excel workbook.

    The exporter does not calculate statistics. It only reshapes outputs
    produced by AnalysisEngine, ResultAggregator, ComparisonBuilder,
    StatisticalAnalyzer, and ConvergenceAnalyzer.
    """

    @staticmethod
    def _json(value: Any) -> str | None:
        if value is None:
            return None
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )

    @classmethod
    def _cell_value(cls, value: Any) -> Any:
        if isinstance(value, (dict, list, tuple, set)):
            value = cls._json(value)
        if isinstance(value, Path):
            value = str(value)
        if isinstance(value, str) and len(value) > 32767:
            return value[:32764] + "..."
        return value

    @staticmethod
    def _write_sheet(
        workbook: Workbook,
        title: str,
        headers: list[str],
        rows: list[list[Any]],
    ) -> None:
        sheet = workbook.create_sheet(title=title)
        sheet.append(headers)

        for row in rows:
            sheet.append([ExcelExporter._cell_value(value) for value in row])

        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.sheet_view.showGridLines = False

        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")
            cell.alignment = Alignment(
                horizontal="center",
                vertical="center",
                wrap_text=True,
            )

        sheet.row_dimensions[1].height = 30

        for column_cells in sheet.columns:
            column_index = column_cells[0].column
            values = [
                len(str(cell.value))
                for cell in column_cells
                if cell.value is not None
            ]
            width = min(max(max(values, default=10) + 2, 12), 42)
            sheet.column_dimensions[get_column_letter(column_index)].width = width

        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=False)

    @staticmethod
    def _experiment_rows(campaign: dict) -> list[list[Any]]:
        rows = []
        for experiment in campaign.get("experiments", []):
            metadata = experiment.get("metadata") or {}
            result = experiment.get("experiment_result") or {}
            audit = experiment.get("audit") or {}
            algorithm = metadata.get("algorithm") or {}
            problem = metadata.get("problem") or {}
            budget = metadata.get("budget") or {}
            trials = metadata.get("trials") or {}
            rows.append([
                experiment.get("campaign_id"),
                experiment.get("experiment_id"),
                algorithm.get("name"),
                algorithm.get("class"),
                algorithm.get("module"),
                ExcelExporter._json(algorithm.get("parameters")),
                problem.get("name"),
                problem.get("category"),
                problem.get("objective"),
                problem.get("minmax"),
                problem.get("dimension"),
                ExcelExporter._json(problem.get("bounds")),
                budget.get("type"),
                budget.get("max_fe"),
                budget.get("termination_policy"),
                ExcelExporter._json(trials.get("seeds")),
                result.get("status"),
                (result.get("execution_summary") or {}).get("successful_trials"),
                audit.get("is_complete"),
                ExcelExporter._json(audit.get("warnings")),
                ExcelExporter._json(experiment.get("load_errors")),
            ])
        return rows

    @staticmethod
    def _trial_rows(campaign: dict) -> list[list[Any]]:
        rows = []
        for experiment in campaign.get("experiments", []):
            metadata = experiment.get("metadata") or {}
            algorithm = (metadata.get("algorithm") or {}).get("name")
            problem = (metadata.get("problem") or {}).get("name")

            for trial in experiment.get("trials", []):
                identity = trial.get("identity") or {}
                execution = trial.get("execution") or {}
                optimization = trial.get("optimization") or {}
                budget = trial.get("budget") or {}
                diagnostics = trial.get("diagnostics") or {}
                rows.append([
                    experiment.get("campaign_id"),
                    experiment.get("experiment_id"),
                    algorithm,
                    problem,
                    identity.get("trial_id"),
                    identity.get("seed"),
                    execution.get("status"),
                    execution.get("runtime_seconds"),
                    optimization.get("best_fitness"),
                    ExcelExporter._json(optimization.get("best_solution")),
                    budget.get("requested_fe"),
                    budget.get("actual_fe"),
                    budget.get("internal_fe"),
                    diagnostics.get("tracker_best_fitness"),
                    diagnostics.get("tracker_fe_count"),
                    trial.get("error"),
                ])
        return rows

    @staticmethod
    def _descriptive_rows(aggregation: dict | None) -> list[list[Any]]:
        if not aggregation:
            return []
        rows = []
        for record in aggregation.get("records", []):
            algorithm = record.get("algorithm") or {}
            problem = record.get("problem") or {}
            counts = record.get("trial_counts") or {}
            rows.append([
                algorithm.get("name"),
                problem.get("name"),
                problem.get("objective"),
                problem.get("minmax"),
                problem.get("dimension"),
                record.get("expected_trial_count"),
                record.get("loaded_trial_count"),
                record.get("successful_trial_count"),
                counts.get("failed"),
                counts.get("cancelled"),
                counts.get("interrupted"),
                record.get("mean_fitness"),
                record.get("standard_deviation_fitness"),
                record.get("median_fitness"),
                record.get("minimum_fitness"),
                record.get("maximum_fitness"),
                record.get("iqr_fitness"),
                record.get("best_fitness"),
                record.get("worst_fitness"),
                ExcelExporter._json(record.get("seeds")),
                record.get("complete_experiment_count"),
                record.get("incomplete_experiment_count"),
            ])
        return rows

    @staticmethod
    def _comparison_rows(comparison: dict | None) -> tuple[list[str], list[list[Any]], list[list[Any]]]:
        if not comparison:
            return [], [], []

        algorithms = comparison.get("algorithms") or {}
        problems = comparison.get("problems") or {}
        algorithm_ids = sorted(algorithms)
        headers = ["Problem", "Objective", "Direction"] + [
            (algorithms[item] or {}).get("name", item)
            for item in algorithm_ids
        ]
        matrix_rows = []
        for problem_id, values in sorted((comparison.get("fitness_matrix") or {}).items()):
            problem = problems.get(problem_id) or {}
            matrix_rows.append([
                problem.get("name", problem_id),
                problem.get("objective"),
                problem.get("minmax"),
                *[values.get(algorithm_id) for algorithm_id in algorithm_ids],
            ])

        eligibility_rows = []
        for item in comparison.get("problem_eligibility", []):
            problem = problems.get(item.get("problem_id")) or {}
            eligibility_rows.append([
                problem.get("name", item.get("problem_id")),
                item.get("is_complete"),
                ExcelExporter._json(item.get("missing_algorithms")),
                ExcelExporter._json(item.get("algorithms_without_success")),
                ExcelExporter._json(item.get("audit_incomplete_algorithms")),
                item.get("protocol_mismatch"),
                item.get("seed_mismatch"),
                ExcelExporter._json(item.get("reasons")),
            ])
        return headers, matrix_rows, eligibility_rows

    @staticmethod
    def _statistics_rows(statistics: dict | None) -> dict[str, tuple[list[str], list[list[Any]]]]:
        if not statistics:
            return {}

        output: dict[str, tuple[list[str], list[list[Any]]]] = {}

        friedman = statistics.get("friedman") or {}
        output["Friedman"] = (
            ["Test", "Status", "Problems", "Algorithms", "Statistic", "P-value",
             "Degrees of Freedom", "Kendall W", "Significant", "Reason"],
            [[
                friedman.get("test"), friedman.get("status"),
                friedman.get("problem_count"), friedman.get("algorithm_count"),
                friedman.get("statistic"), friedman.get("p_value"),
                friedman.get("degrees_of_freedom"), friedman.get("kendall_w"),
                friedman.get("significant"), friedman.get("reason"),
            ]],
        )

        wilcoxon = statistics.get("wilcoxon") or {}
        wilcoxon_rows = []
        for comparison_id, item in (wilcoxon.get("comparisons") or {}).items():
            holm = (wilcoxon.get("holm") or {}).get("comparisons", {}).get(comparison_id, {})
            wilcoxon_rows.append([
                comparison_id, item.get("algorithm_a"), item.get("algorithm_b"),
                item.get("status"), item.get("statistic"), item.get("p_value"),
                item.get("holm_adjusted_p_value"),
                item.get("significant_uncorrected"), item.get("significant_holm"),
                item.get("median_rank_difference_a_minus_b"),
                holm.get("holm_order"),
            ])
        output["Wilcoxon Holm"] = (
            ["Comparison", "Algorithm A", "Algorithm B", "Status", "Statistic",
             "Raw P-value", "Holm Adjusted P-value", "Significant (raw)",
             "Significant (Holm)", "Median Rank Difference", "Holm Order"],
            wilcoxon_rows,
        )

        nemenyi = statistics.get("nemenyi") or {}
        nemenyi_rows = []
        for comparison_id, item in (nemenyi.get("comparisons") or {}).items():
            nemenyi_rows.append([
                comparison_id, item.get("algorithm_a"), item.get("algorithm_b"),
                item.get("average_rank_difference"), item.get("p_value"),
                item.get("significant"), item.get("status"),
            ])
        output["Nemenyi"] = (
            ["Comparison", "Algorithm A", "Algorithm B", "Rank Difference",
             "P-value", "Significant", "Status"],
            nemenyi_rows,
        )

        cd = statistics.get("critical_difference_diagram") or {}
        cd_rows = [
            ["Status", cd.get("status")],
            ["Critical Difference", cd.get("critical_difference")],
            ["Reason", cd.get("reason")],
        ]
        for item in cd.get("average_ranks", []):
            cd_rows.append([
                "Average Rank: " + str(item.get("algorithm_id")),
                item.get("average_rank"),
            ])
        for index, group in enumerate(cd.get("groups", []), start=1):
            cd_rows.append(["CD Group " + str(index), ExcelExporter._json(group)])
        output["CD Summary"] = (["Metric", "Value"], cd_rows)

        wtl = statistics.get("pairwise_win_tie_loss") or {}
        wtl_rows = []
        for comparison_id, item in (wtl.get("comparisons") or {}).items():
            wtl_rows.append([
                comparison_id, item.get("algorithm_a"),
                item.get("algorithm_a_wins"), item.get("ties"),
                item.get("algorithm_b_wins"), item.get("problem_count"),
            ])
        output["Win Tie Loss"] = (
            ["Comparison", "Algorithm A", "A Wins", "Ties", "B Wins", "Problems"],
            wtl_rows,
        )
        return output

    @staticmethod
    def _convergence_rows(convergence: dict | None) -> tuple[list[list[Any]], list[list[Any]]]:
        summary_rows = []
        trial_rows = []
        if not convergence:
            return summary_rows, trial_rows

        for record in convergence.get("records", []):
            algorithm = (record.get("algorithm") or {}).get("name")
            problem = (record.get("problem") or {}).get("name")
            for point in record.get("summary", []):
                summary_rows.append([
                    algorithm, problem, record.get("trial_count"),
                    point.get("fe"), point.get("mean"), point.get("median"),
                    point.get("standard_deviation"), point.get("minimum"),
                    point.get("maximum"), point.get("q1"), point.get("q3"),
                    point.get("iqr"),
                ])
            for trial in record.get("trials", []):
                for point in trial.get("curve", []):
                    trial_rows.append([
                        algorithm, problem, trial.get("trial_id"),
                        trial.get("seed"), point.get("fe"),
                        point.get("best_fitness"),
                    ])
        return summary_rows, trial_rows

    @classmethod
    def export(
        cls,
        output_path: str | Path,
        campaign: dict,
        aggregation: dict,
        mean_comparison: dict | None = None,
        median_comparison: dict | None = None,
        mean_statistics: dict | None = None,
        median_statistics: dict | None = None,
        convergence: dict | None = None,
    ) -> Path:
        """Create an Excel workbook and return its resolved path."""

        if not isinstance(campaign, dict):
            raise TypeError("campaign must be a dictionary.")
        if not isinstance(aggregation, dict):
            raise TypeError("aggregation must be a dictionary.")

        campaign_summary = campaign.get("summary") or {}
        aggregation_summary = aggregation.get("summary") or {}
        summary_rows = [
            ["Campaign ID", campaign.get("campaign_id")],
            ["Discovered Experiments", campaign_summary.get("experiment_count")],
            ["Complete Experiments", campaign_summary.get("complete_experiments")],
            ["Incomplete Experiments", campaign_summary.get("incomplete_experiments")],
            ["Loaded Trials", campaign_summary.get("loaded_trials")],
            ["Campaign Load Errors", campaign_summary.get("load_errors")],
            ["Discovery Errors", campaign_summary.get("discovery_errors")],
            ["Aggregation Groups", aggregation_summary.get("group_count")],
            ["Successful Trials", aggregation_summary.get("successful_trials")],
            ["Rejected Experiments", aggregation_summary.get("rejected_experiments")],
            ["Aggregation Errors", cls._json(aggregation.get("aggregation_errors"))],
        ]

        workbook = Workbook()
        workbook.remove(workbook.active)

        cls._write_sheet(workbook, "Campaign Summary", ["Metric", "Value"], summary_rows)

        cls._write_sheet(
            workbook, "Experiment Metadata",
            ["Campaign", "Experiment", "Algorithm", "Algorithm Class",
             "Algorithm Module", "Parameters", "Problem", "Category",
             "Objective", "Direction", "Dimension", "Bounds", "Budget Type",
             "Max FE", "Termination Policy", "Seeds", "Experiment Status",
             "Successful Trials", "Audit Complete", "Audit Warnings", "Load Errors"],
            cls._experiment_rows(campaign),
        )

        cls._write_sheet(
            workbook, "Trial Results",
            ["Campaign", "Experiment", "Algorithm", "Problem", "Trial ID",
             "Seed", "Status", "Runtime (s)", "Best Fitness", "Best Solution",
             "Requested FE", "Actual FE", "Internal FE",
             "Tracker Best Fitness", "Tracker FE Count", "Error"],
            cls._trial_rows(campaign),
        )

        cls._write_sheet(
            workbook, "Descriptive Stats",
            ["Algorithm", "Problem", "Objective", "Direction", "Dimension",
             "Expected Trials", "Loaded Trials", "Successful Trials", "Failed",
             "Cancelled", "Interrupted", "Mean", "Std", "Median", "Minimum",
             "Maximum", "IQR", "Best", "Worst", "Seeds",
             "Complete Experiments", "Incomplete Experiments"],
            cls._descriptive_rows(aggregation),
        )

        for label, comparison in (
            ("Mean", mean_comparison),
            ("Median", median_comparison),
        ):
            if comparison is None:
                continue
            headers, matrix_rows, eligibility_rows = cls._comparison_rows(comparison)
            cls._write_sheet(
                workbook, label + " Comparison", headers, matrix_rows
            )
            cls._write_sheet(
                workbook, label + " Eligibility",
                ["Problem", "Complete", "Missing Algorithms",
                 "Algorithms Without Success", "Audit-Incomplete Algorithms",
                 "Protocol Mismatch", "Seed Mismatch", "Reasons"],
                eligibility_rows,
            )

        for label, statistics in (
            ("Mean", mean_statistics),
            ("Median", median_statistics),
        ):
            for sheet_name, (headers, rows) in cls._statistics_rows(statistics).items():
                cls._write_sheet(
                    workbook, (label + " " + sheet_name)[:31], headers, rows
                )

        convergence_summary, convergence_trials = cls._convergence_rows(convergence)
        if convergence is not None:
            cls._write_sheet(
                workbook, "Convergence Summary",
                ["Algorithm", "Problem", "Trials", "FE", "Mean", "Median",
                 "Std", "Minimum", "Maximum", "Q1", "Q3", "IQR"],
                convergence_summary,
            )
            cls._write_sheet(
                workbook, "Convergence Trials",
                ["Algorithm", "Problem", "Trial ID", "Seed", "FE", "Best Fitness"],
                convergence_trials,
            )

        destination = Path(output_path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.suffix.lower() != ".xlsx":
            destination = destination.with_suffix(".xlsx")

        workbook.save(destination)
        return destination.resolve()
