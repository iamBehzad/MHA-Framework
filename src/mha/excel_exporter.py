"""Export audited campaign analysis results to a multi-sheet Excel workbook."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


class ExcelExporter:
    """Export outputs from the existing MHA analysis pipeline.

    This class only formats and writes data. It does not recalculate
    descriptive statistics, comparison matrices, or statistical tests.
    """

    @staticmethod
    def _json(value: Any) -> str | None:
        if value is None:
            return None
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)

    @classmethod
    def _cell_value(cls, value: Any) -> Any:
        if isinstance(value, (dict, list, tuple, set)):
            value = cls._json(value)
        if isinstance(value, Path):
            value = str(value)
        if isinstance(value, str) and len(value) > 32767:
            value = value[:32764] + "..."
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
        sheet.row_dimensions[1].height = 30

        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        for column_cells in sheet.columns:
            index = column_cells[0].column
            lengths = [len(str(cell.value)) for cell in column_cells if cell.value is not None]
            sheet.column_dimensions[get_column_letter(index)].width = min(
                max(max(lengths, default=10) + 2, 12), 42
            )

        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(vertical="top")

    @classmethod
    def _experiment_rows(cls, campaign: dict) -> list[list[Any]]:
        rows = []
        for experiment in campaign.get("experiments", []):
            metadata = experiment.get("metadata") or {}
            result = experiment.get("experiment_result") or {}
            audit = experiment.get("audit") or {}
            algorithm = metadata.get("algorithm") or {}
            problem = metadata.get("problem") or {}
            package = algorithm.get("package") or {}
            budget = metadata.get("budget") or {}
            trials = metadata.get("trials") or {}
            execution_summary = result.get("execution_summary") or {}

            rows.append([
                experiment.get("campaign_id"),
                experiment.get("experiment_id"),
                algorithm.get("name"),
                algorithm.get("class"),
                algorithm.get("module"),
                cls._json(algorithm.get("parameters")),
                package.get("name"),
                package.get("version"),
                problem.get("name"),
                problem.get("category"),
                problem.get("objective"),
                problem.get("minmax"),
                problem.get("dimension"),
                cls._json(problem.get("bounds")),
                budget.get("type"),
                budget.get("max_fe"),
                budget.get("termination_policy"),
                cls._json(trials.get("seeds")),
                result.get("status"),
                execution_summary.get("successful_trials"),
                audit.get("is_complete"),
                cls._json(audit.get("warnings")),
                cls._json(experiment.get("load_errors")),
            ])
        return rows

    @classmethod
    def _trial_rows(cls, campaign: dict) -> list[list[Any]]:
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
                    cls._json(optimization.get("best_solution")),
                    budget.get("requested_fe"),
                    budget.get("actual_fe"),
                    budget.get("internal_fe"),
                    diagnostics.get("tracker_best_fitness"),
                    diagnostics.get("tracker_fe_count"),
                    trial.get("error"),
                ])
        return rows

    @classmethod
    def _descriptive_rows(cls, aggregation: dict) -> list[list[Any]]:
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
                cls._json(record.get("seeds")),
                record.get("complete_experiment_count"),
                record.get("incomplete_experiment_count"),
                record.get("unknown_audit_experiment_count"),
            ])
        return rows

    @classmethod
    def _comparison_data(
        cls, comparison: dict
    ) -> tuple[list[str], list[list[Any]], list[list[Any]]]:
        algorithms = comparison.get("algorithms") or {}
        problems = comparison.get("problems") or {}
        algorithm_ids = sorted(algorithms)
        headers = ["Problem", "Objective", "Direction"] + [
            (algorithms[algorithm_id] or {}).get("name", algorithm_id)
            for algorithm_id in algorithm_ids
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
                cls._json(item.get("missing_algorithms")),
                cls._json(item.get("algorithms_without_success")),
                cls._json(item.get("audit_incomplete_algorithms")),
                item.get("protocol_mismatch"),
                item.get("seed_mismatch"),
                cls._json(item.get("reasons")),
            ])
        return headers, matrix_rows, eligibility_rows

    @classmethod
    def _statistics_sheets(cls, statistics: dict) -> dict[str, tuple[list[str], list[list[Any]]]]:
        sheets = {}

        friedman = statistics.get("friedman") or {}
        sheets["Friedman"] = (
            ["Test", "Status", "Problems", "Algorithms", "Statistic", "P-value",
             "Degrees of Freedom", "Kendall W", "Significant", "Reason"],
            [[friedman.get(key) for key in (
                "test", "status", "problem_count", "algorithm_count",
                "statistic", "p_value", "degrees_of_freedom", "kendall_w",
                "significant", "reason"
            )]],
        )

        wilcoxon = statistics.get("wilcoxon") or {}
        wilcoxon_rows = []
        holm_comparisons = ((wilcoxon.get("holm") or {}).get("comparisons") or {})
        for comparison_id, item in (wilcoxon.get("comparisons") or {}).items():
            holm = holm_comparisons.get(comparison_id) or {}
            wilcoxon_rows.append([
                comparison_id, item.get("algorithm_a"), item.get("algorithm_b"),
                item.get("status"), item.get("statistic"), item.get("p_value"),
                item.get("holm_adjusted_p_value"), item.get("significant_uncorrected"),
                item.get("significant_holm"), item.get("median_rank_difference_a_minus_b"),
                holm.get("holm_order"),
            ])
        sheets["Wilcoxon Holm"] = (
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
                item.get("average_rank_difference"), item.get("q_statistic"),
                item.get("p_value"), item.get("significant"), item.get("status"),
            ])
        sheets["Nemenyi"] = (
            ["Comparison", "Algorithm A", "Algorithm B", "Average Rank Difference",
             "Q Statistic", "P-value", "Significant", "Status"],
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
            cd_rows.append(["CD Group " + str(index), cls._json(group)])
        sheets["CD Summary"] = (["Metric", "Value"], cd_rows)

        wtl = statistics.get("pairwise_win_tie_loss") or {}
        wtl_rows = []
        for comparison_id, item in (wtl.get("comparisons") or {}).items():
            wtl_rows.append([
                comparison_id, item.get("algorithm_a"), item.get("algorithm_a_wins"),
                item.get("ties"), item.get("algorithm_b_wins"), item.get("problem_count"),
            ])
        sheets["Win Tie Loss"] = (
            ["Comparison", "Algorithm A", "A Wins", "Ties", "B Wins", "Problems"],
            wtl_rows,
        )
        return sheets

    @classmethod
    def _convergence_data(
        cls, convergence: dict
    ) -> tuple[list[list[Any]], list[list[Any]]]:
        summary_rows, trial_rows = [], []
        for record in convergence.get("records", []):
            algorithm = (record.get("algorithm") or {}).get("name")
            problem = (record.get("problem") or {}).get("name")
            for point in record.get("summary", []):
                summary_rows.append([
                    algorithm, problem, record.get("trial_count"), point.get("fe"),
                    point.get("mean"), point.get("median"), point.get("standard_deviation"),
                    point.get("minimum"), point.get("maximum"), point.get("q1"),
                    point.get("q3"), point.get("iqr"),
                ])
            for trial in record.get("trials", []):
                for point in trial.get("curve", []):
                    trial_rows.append([
                        algorithm, problem, trial.get("trial_id"), trial.get("seed"),
                        point.get("fe"), point.get("best_fitness"),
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
        """Create an .xlsx workbook and return its absolute path."""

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
            ["Load Errors", campaign_summary.get("load_errors")],
            ["Discovery Errors", campaign_summary.get("discovery_errors")],
            ["Aggregation Groups", aggregation_summary.get("group_count")],
            ["Expected Trials", aggregation_summary.get("expected_trials")],
            ["Loaded Trials (Aggregation)", aggregation_summary.get("loaded_trials")],
            ["Successful Trials", aggregation_summary.get("successful_trials")],
            ["Rejected Experiments", aggregation_summary.get("rejected_experiments")],
            ["Aggregation Errors", cls._json(aggregation.get("aggregation_errors"))],
        ]

        workbook = Workbook()
        workbook.remove(workbook.active)
        cls._write_sheet(workbook, "Campaign Summary", ["Metric", "Value"], summary_rows)

        cls._write_sheet(
            workbook, "Experiment Metadata",
            ["Campaign", "Experiment", "Algorithm", "Algorithm Class", "Algorithm Module",
             "Parameters", "Package", "Package Version", "Problem", "Category",
             "Objective", "Direction", "Dimension", "Bounds", "Budget Type", "Max FE",
             "Termination Policy", "Seeds", "Experiment Status", "Successful Trials",
             "Audit Complete", "Audit Warnings", "Load Errors"],
            cls._experiment_rows(campaign),
        )
        cls._write_sheet(
            workbook, "Trial Results",
            ["Campaign", "Experiment", "Algorithm", "Problem", "Trial ID", "Seed",
             "Status", "Runtime (s)", "Best Fitness", "Best Solution", "Requested FE",
             "Actual FE", "Internal FE", "Tracker Best Fitness", "Tracker FE Count", "Error"],
            cls._trial_rows(campaign),
        )
        cls._write_sheet(
            workbook, "Descriptive Stats",
            ["Algorithm", "Problem", "Objective", "Direction", "Dimension",
             "Expected Trials", "Loaded Trials", "Successful Trials", "Failed",
             "Cancelled", "Interrupted", "Mean", "Std", "Median", "Minimum",
             "Maximum", "IQR", "Best", "Worst", "Seeds", "Complete Experiments",
             "Incomplete Experiments", "Unknown Audit Experiments"],
            cls._descriptive_rows(aggregation),
        )

        for label, comparison in (("Mean", mean_comparison), ("Median", median_comparison)):
            if comparison is None:
                continue
            headers, matrix_rows, eligibility_rows = cls._comparison_data(comparison)
            cls._write_sheet(workbook, label + " Comparison", headers, matrix_rows)
            cls._write_sheet(
                workbook, label + " Eligibility",
                ["Problem", "Complete", "Missing Algorithms", "Algorithms Without Success",
                 "Audit-Incomplete Algorithms", "Protocol Mismatch", "Seed Mismatch", "Reasons"],
                eligibility_rows,
            )

        for label, statistics in (("Mean", mean_statistics), ("Median", median_statistics)):
            if statistics is None:
                continue
            for name, (headers, rows) in cls._statistics_sheets(statistics).items():
                cls._write_sheet(workbook, (label + " " + name)[:31], headers, rows)

        if convergence is not None:
            summary_rows, trial_rows = cls._convergence_data(convergence)
            cls._write_sheet(
                workbook, "Convergence Summary",
                ["Algorithm", "Problem", "Trials", "FE", "Mean", "Median", "Std",
                 "Minimum", "Maximum", "Q1", "Q3", "IQR"],
                summary_rows,
            )
            cls._write_sheet(
                workbook, "Convergence Trials",
                ["Algorithm", "Problem", "Trial ID", "Seed", "FE", "Best Fitness"],
                trial_rows,
            )

        destination = Path(output_path).expanduser()
        if destination.suffix.lower() != ".xlsx":
            destination = destination.with_suffix(".xlsx")
        destination.parent.mkdir(parents=True, exist_ok=True)
        workbook.save(destination)
        return destination.resolve()
