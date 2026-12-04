"""Export concise, paper-friendly campaign reports to Excel."""

from __future__ import annotations

import json
import math
from statistics import median
from copy import copy
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy.stats import wilcoxon as scipy_wilcoxon


class ExcelExporter:
    """Format existing analysis outputs without recalculating statistics."""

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
        bold_cells: set[tuple[int, int]] | None = None,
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
            cell.alignment = Alignment(
                horizontal="center", vertical="center", wrap_text=True
            )

        for column_cells in sheet.columns:
            index = column_cells[0].column
            lengths = [
                len(str(cell.value))
                for cell in column_cells
                if cell.value is not None
            ]
            sheet.column_dimensions[get_column_letter(index)].width = min(
                max(max(lengths, default=10) + 2, 12), 32
            )

        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(vertical="top")

        for row_index, column_index in bold_cells or set():
            if (
                2 <= row_index <= sheet.max_row
                and 1 <= column_index <= sheet.max_column
            ):
                font = copy(sheet.cell(row_index, column_index).font)
                font.bold = True
                sheet.cell(row_index, column_index).font = font

    @staticmethod
    def _short_name(algorithm_id: str, algorithms: dict) -> str:
        metadata = algorithms.get(algorithm_id) or {}
        return str(metadata.get("name") or algorithm_id)

    @classmethod
    def _experiment_rows(cls, campaign: dict) -> list[list[Any]]:
        rows = []
        for experiment in campaign.get("experiments", []):
            metadata = experiment.get("metadata") or {}
            result = experiment.get("experiment_result") or {}
            audit = experiment.get("audit") or {}
            algorithm = metadata.get("algorithm") or {}
            problem = metadata.get("problem") or {}
            budget = metadata.get("budget") or {}
            trials = metadata.get("trials") or {}
            execution_summary = result.get("execution_summary") or {}

            rows.append([
                algorithm.get("name"),
                problem.get("name"),
                problem.get("dimension"),
                problem.get("objective"),
                problem.get("minmax"),
                cls._json(algorithm.get("parameters")),
                budget.get("max_fe"),
                len(trials.get("seeds") or []),
                execution_summary.get("successful_trials"),
                result.get("status"),
                audit.get("is_complete"),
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
                rows.append([
                    algorithm,
                    problem,
                    identity.get("trial_id"),
                    identity.get("seed"),
                    execution.get("status"),
                    execution.get("runtime_seconds"),
                    optimization.get("best_fitness"),
                    budget.get("actual_fe"),
                ])
        return rows

    @classmethod
    def _descriptive_rows(cls, aggregation: dict) -> list[list[Any]]:
        rows = []
        for record in aggregation.get("records", []):
            algorithm = record.get("algorithm") or {}
            problem = record.get("problem") or {}
            rows.append([
                algorithm.get("name"),
                problem.get("name"),
                record.get("successful_trial_count"),
                record.get("mean_fitness"),
                record.get("standard_deviation_fitness"),
                record.get("median_fitness"),
                record.get("minimum_fitness"),
                record.get("maximum_fitness"),
                record.get("iqr_fitness"),
            ])
        return rows

    @staticmethod
    def _best_value_cells(
        rows: list[list[Any]],
        algorithm_start_column: int,
        direction_column: int,
    ) -> set[tuple[int, int]]:
        """Return worksheet coordinates for best values in each problem row."""
        bold = set()
        for row_index, row in enumerate(rows, start=2):
            direction = str(row[direction_column - 1] or "min").lower()
            values = [
                (column_index, row[column_index - 1])
                for column_index in range(
                    algorithm_start_column, len(row) + 1
                )
                if isinstance(row[column_index - 1], (int, float))
                and not isinstance(row[column_index - 1], bool)
            ]
            if not values:
                continue
            best = (
                max(value for _, value in values)
                if direction == "max"
                else min(value for _, value in values)
            )
            for column_index, value in values:
                if value == best:
                    bold.add((row_index, column_index))
        return bold

    @classmethod
    def _descriptive_best_cells(
        cls, aggregation: dict
    ) -> set[tuple[int, int]]:
        groups: dict[str, list[tuple[int, dict]]] = {}
        for row_index, record in enumerate(
            aggregation.get("records", []), start=2
        ):
            problem = record.get("problem") or {}
            groups.setdefault(str(problem.get("name")), []).append(
                (row_index, record)
            )

        bold = set()
        for records in groups.values():
            direction = str(
                (records[0][1].get("problem") or {}).get("minmax") or "min"
            ).lower()
            for field, column in (
                ("mean_fitness", 4),
                ("median_fitness", 6),
            ):
                available = [
                    (row_index, record.get(field))
                    for row_index, record in records
                    if isinstance(record.get(field), (int, float))
                    and not isinstance(record.get(field), bool)
                ]
                if not available:
                    continue
                best = (
                    max(value for _, value in available)
                    if direction == "max"
                    else min(value for _, value in available)
                )
                bold.update(
                    (row_index, column)
                    for row_index, value in available
                    if value == best
                )
        return bold

    @classmethod
    def _comparison_data(
        cls, comparison: dict
    ) -> tuple[list[str], list[list[Any]], list[list[Any]]]:
        algorithms = comparison.get("algorithms") or {}
        problems = comparison.get("problems") or {}
        algorithm_ids = sorted(algorithms)
        headers = ["Problem", "Direction"] + [
            cls._short_name(algorithm_id, algorithms)
            for algorithm_id in algorithm_ids
        ]

        matrix_rows = []
        for problem_id, values in sorted(
            (comparison.get("fitness_matrix") or {}).items()
        ):
            problem = problems.get(problem_id) or {}
            matrix_rows.append([
                problem.get("name", problem_id),
                problem.get("minmax", "min"),
                *[values.get(algorithm_id) for algorithm_id in algorithm_ids],
            ])

        eligibility_rows = []
        for item in comparison.get("problem_eligibility", []):
            problem = problems.get(item.get("problem_id")) or {}
            issues = []
            for key, label in (
                ("missing_algorithms", "missing"),
                ("algorithms_without_success", "no successful trials"),
                ("audit_incomplete_algorithms", "audit incomplete"),
            ):
                names = item.get(key) or []
                if names:
                    issues.append(
                        label + ": " + ", ".join(
                            cls._short_name(name, algorithms) for name in names
                        )
                    )
            if item.get("protocol_mismatch"):
                issues.append("protocol mismatch")
            if item.get("seed_mismatch"):
                issues.append("seed mismatch")
            reasons = item.get("reasons") or []
            eligibility_rows.append([
                problem.get("name", item.get("problem_id")),
                item.get("is_complete"),
                "; ".join(issues) or "—",
                "; ".join(str(reason) for reason in reasons) or "—",
            ])
        return headers, matrix_rows, eligibility_rows

    @classmethod
    def _statistics_sheets(
        cls, statistics: dict, comparison: dict | None = None
    ) -> dict[str, tuple[list[str], list[list[Any]]]]:
        sheets = {}
        algorithms = (comparison or {}).get("algorithms") or {}

        friedman = statistics.get("friedman") or {}
        sheets["Friedman"] = (
            ["Status", "Problems", "Algorithms", "Chi-square", "df", "p-value", "Kendall W"],
            [[
                friedman.get("status"),
                friedman.get("problem_count"),
                friedman.get("algorithm_count"),
                friedman.get("statistic"),
                friedman.get("degrees_of_freedom"),
                friedman.get("p_value"),
                friedman.get("kendall_w"),
            ]],
        )

        wilcoxon = statistics.get("wilcoxon") or {}
        wilcoxon_rows = []
        holm_comparisons = (
            (wilcoxon.get("holm") or {}).get("comparisons") or {}
        )
        for comparison_id, item in (
            wilcoxon.get("comparisons") or {}
        ).items():
            holm = holm_comparisons.get(comparison_id) or {}
            algorithm_a = item.get("algorithm_a")
            algorithm_b = item.get("algorithm_b")
            wilcoxon_rows.append([
                f"{cls._short_name(algorithm_a, algorithms)} vs "
                f"{cls._short_name(algorithm_b, algorithms)}",
                item.get("statistic"),
                item.get("p_value"),
                item.get("holm_adjusted_p_value"),
                item.get("significant_holm"),
            ])
        sheets["Wilcoxon Holm"] = (
            ["Comparison", "W", "p-value", "Holm p-value", "Significant"],
            wilcoxon_rows,
        )

        nemenyi = statistics.get("nemenyi") or {}
        nemenyi_rows = []
        for item in (nemenyi.get("comparisons") or {}).values():
            algorithm_a = item.get("algorithm_a")
            algorithm_b = item.get("algorithm_b")
            nemenyi_rows.append([
                f"{cls._short_name(algorithm_a, algorithms)} vs "
                f"{cls._short_name(algorithm_b, algorithms)}",
                item.get("average_rank_difference"),
                item.get("q_statistic"),
                item.get("p_value"),
                item.get("significant"),
            ])
        if not nemenyi_rows:
            nemenyi_rows.append([
                "—", None, None, None, None,
                nemenyi.get("status", "not_available"),
                nemenyi.get("reason"),
            ])
        else:
            # Keep the availability state visible without repeating it on every row.
            nemenyi_rows = [
                [*row, "available", None] for row in nemenyi_rows
            ]
        sheets["Nemenyi"] = (
            ["Comparison", "Rank Difference", "Q", "p-value",
             "Significant", "Status", "Reason"],
            nemenyi_rows,
        )

        cd = statistics.get("critical_difference_diagram") or {}
        cd_rows = [
            ["Status", cd.get("status")],
            ["Critical Difference", cd.get("critical_difference")],
        ]
        for item in cd.get("average_ranks", []):
            algorithm_id = item.get("algorithm_id")
            cd_rows.append([
                "Average Rank: " + cls._short_name(algorithm_id, algorithms),
                item.get("average_rank"),
            ])
        for index, group in enumerate(cd.get("groups", []), start=1):
            names = [
                cls._short_name(algorithm_id, algorithms)
                for algorithm_id in group.get("algorithms", [])
            ]
            rank_range = (
                f" ({group.get('start_rank'):.2f}–{group.get('end_rank'):.2f})"
                if isinstance(group.get("start_rank"), (int, float))
                and isinstance(group.get("end_rank"), (int, float))
                else ""
            )
            cd_rows.append([
                "CD Group " + str(index),
                ", ".join(names) + rank_range,
            ])
        if cd.get("reason"):
            cd_rows.append(["Reason", cd.get("reason")])
        sheets["CD Summary"] = (["Metric", "Value"], cd_rows)

        wtl = statistics.get("pairwise_win_tie_loss") or {}
        wtl_rows = []
        for item in (wtl.get("comparisons") or {}).values():
            algorithm_a = item.get("algorithm_a")
            algorithm_b = item.get("algorithm_b")
            wtl_rows.append([
                f"{cls._short_name(algorithm_a, algorithms)} vs "
                f"{cls._short_name(algorithm_b, algorithms)}",
                item.get("algorithm_a_wins"),
                item.get("ties"),
                item.get("algorithm_b_wins"),
                item.get("problem_count"),
            ])
        sheets["Win Tie Loss"] = (
            ["Comparison", "A Wins", "Ties", "B Wins", "Problems"],
            wtl_rows,
        )
        return sheets

    @staticmethod
    def _publication_descriptive_data(
        aggregation: dict,
    ) -> tuple[list[str], list[list[Any]], set[tuple[int, int]]]:
        """Build a compact Best/Mean/Std table for direct paper use."""
        records = aggregation.get("records", [])
        algorithm_names = sorted({
            str((record.get("algorithm") or {}).get("name"))
            for record in records
            if (record.get("algorithm") or {}).get("name")
        })
        grouped: dict[str, list[dict]] = {}
        for record in records:
            problem = record.get("problem") or {}
            name = problem.get("name")
            if name:
                grouped.setdefault(str(name), []).append(record)

        headers = ["Problem", "Statistic", *algorithm_names]
        rows: list[list[Any]] = []
        bold: set[tuple[int, int]] = set()
        for problem_name in sorted(grouped):
            group = grouped[problem_name]
            direction = str(
                (group[0].get("problem") or {}).get("minmax") or "min"
            ).lower()
            by_algorithm = {
                str((item.get("algorithm") or {}).get("name")): item
                for item in group
            }
            metrics = (
                ("Best", "best_fitness"),
                ("Mean", "mean_fitness"),
                ("Std", "standard_deviation_fitness"),
            )
            for label, field in metrics:
                row_index = len(rows) + 2
                values = [by_algorithm.get(name, {}).get(field) for name in algorithm_names]
                rows.append([problem_name, label, *values])
                if label in ("Best", "Mean"):
                    numeric = [
                        (index + 3, value)
                        for index, value in enumerate(values)
                        if isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(float(value))
                    ]
                    if numeric:
                        best = (
                            max(value for _, value in numeric)
                            if direction == "max"
                            else min(value for _, value in numeric)
                        )
                        bold.update(
                            (row_index, column)
                            for column, value in numeric
                            if value == best
                        )
        return headers, rows, bold

    @classmethod
    def _pairwise_wilcoxon_rows(
        cls, campaign: dict, alpha: float = 0.05
    ) -> list[list[Any]]:
        """Paired raw-trial Wilcoxon tests against ARDE, corrected per problem."""
        experiments = campaign.get("experiments", [])
        grouped: dict[str, dict[str, dict[int, float]]] = {}
        expected_seeds: dict[tuple[str, str], set[int]] = {}
        directions: dict[str, str] = {}
        algorithm_names: set[str] = set()

        for experiment in experiments:
            metadata = experiment.get("metadata") or {}
            algorithm = (metadata.get("algorithm") or {}).get("name")
            problem_meta = metadata.get("problem") or {}
            problem = problem_meta.get("name")
            if not algorithm or not problem:
                continue
            algorithm, problem = str(algorithm), str(problem)
            algorithm_names.add(algorithm)
            directions[problem] = str(problem_meta.get("minmax") or "min").lower()
            bucket = grouped.setdefault(problem, {}).setdefault(algorithm, {})
            protocol = metadata.get("trials") or {}
            expected_seeds.setdefault((problem, algorithm), set()).update(
                protocol.get("seeds") or []
            )
            for trial in experiment.get("trials", []):
                identity = trial.get("identity") or {}
                execution = trial.get("execution") or {}
                optimization = trial.get("optimization") or {}
                seed = identity.get("seed")
                value = optimization.get("best_fitness")
                if (
                    execution.get("status") != "success"
                    or isinstance(seed, bool)
                    or not isinstance(seed, int)
                    or isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    continue
                if seed in bucket:
                    # Duplicate seed makes the pairing ambiguous.
                    bucket[seed] = float("nan")
                else:
                    bucket[seed] = float(value)

        if not algorithm_names:
            return [["—", "—", 0, None, None, None, "—", "no trial data"]]

        reference = "ARDE" if "ARDE" in algorithm_names else sorted(algorithm_names)[0]
        rows: list[list[Any]] = []
        for problem in sorted(grouped):
            candidates = sorted(name for name in grouped[problem] if name != reference)
            pending: list[dict[str, Any]] = []
            for other in candidates:
                left = grouped[problem].get(reference, {})
                right = grouped[problem].get(other, {})
                left_seeds, right_seeds = set(left), set(right)
                common = sorted(left_seeds & right_seeds)
                status = "available"
                reason = ""
                if reference not in grouped[problem] or other not in grouped[problem]:
                    status, reason = "not_available", "algorithm trial data missing"
                elif left_seeds != right_seeds:
                    status, reason = "not_available", "successful seed sets do not match"
                elif (
                    left_seeds != expected_seeds.get((problem, reference), set())
                    or right_seeds != expected_seeds.get((problem, other), set())
                ):
                    status, reason = "not_available", "one or more expected trials are missing or unsuccessful"
                elif (
                    expected_seeds.get((problem, reference), set())
                    != expected_seeds.get((problem, other), set())
                ):
                    status, reason = "not_available", "configured seed sets do not match"
                elif len(common) < 2:
                    status, reason = "not_available", "fewer than two paired successful trials"
                elif any(
                    not math.isfinite(left[seed]) or not math.isfinite(right[seed])
                    for seed in common
                ):
                    status, reason = "not_available", "duplicate seed detected"

                statistic = raw_p = None
                if status == "available":
                    direction = directions.get(problem, "min")
                    sign = 1.0 if direction == "min" else -1.0
                    differences = [
                        sign * (left[seed] - right[seed]) for seed in common
                    ]
                    if all(value == 0 for value in differences):
                        statistic, raw_p = 0.0, 1.0
                    else:
                        try:
                            result = scipy_wilcoxon(
                                differences,
                                alternative="two-sided",
                                zero_method="wilcox",
                                method="auto",
                            )
                            statistic, raw_p = float(result.statistic), float(result.pvalue)
                        except (ValueError, RuntimeError) as exc:
                            status, reason = "not_available", str(exc)

                pending.append({
                    "problem": problem,
                    "comparison": f"{reference} vs {other}",
                    "n": len(common) if status == "available" else 0,
                    "statistic": statistic,
                    "p": raw_p,
                    "status": status,
                    "reason": reason,
                    "direction": directions.get(problem, "min"),
                    "differences": differences if status == "available" else [],
                })

            # Holm correction is applied within each problem's family of comparisons.
            available = sorted(
                (item for item in pending if item["p"] is not None),
                key=lambda item: item["p"],
            )
            running = 0.0
            count = len(available)
            adjusted_by_id = {}
            for index, item in enumerate(available):
                adjusted = min(1.0, (count - index) * item["p"])
                running = max(running, adjusted)
                adjusted_by_id[item["comparison"]] = running

            for item in pending:
                adjusted = adjusted_by_id.get(item["comparison"])
                significant = adjusted is not None and adjusted <= alpha
                winner = "="
                if significant:
                    median_diff = median(item["differences"])
                    winner = "+" if median_diff < 0 else "-"
                rows.append([
                    item["problem"],
                    item["comparison"],
                    item["n"],
                    item["p"],
                    adjusted,
                    int(significant) if adjusted is not None else None,
                    winner if adjusted is not None else "—",
                    item["status"] + (f": {item['reason']}" if item["reason"] else ""),
                ])

        # Compact cross-problem win/tie/loss totals for each baseline.
        comparisons = sorted({
            row[1] for row in rows
        })
        for comparison in comparisons:
            selected = [
                row for row in rows
                if row[1] == comparison and row[6] in ("+", "=", "-")
            ]
            wins = sum(row[6] == "+" for row in selected)
            ties = sum(row[6] == "=" for row in selected)
            losses = sum(row[6] == "-" for row in selected)
            rows.append([
                "TOTAL (problems)",
                comparison,
                f"+{wins} / ={ties} / -{losses}",
                None,
                None,
                None,
                None,
                f"Valid comparisons: {len(selected)}",
            ])
        return rows

    @classmethod
    def _average_rank_rows(
        cls, statistics: dict | None, comparison: dict | None
    ) -> list[list[Any]]:
        cd = (statistics or {}).get("critical_difference_diagram") or {}
        rank_items = cd.get("average_ranks") or []
        if not rank_items and comparison:
            # Fallback: derive average ranks from the same complete comparison matrix.
            from scipy.stats import rankdata

            algorithms = comparison.get("algorithms") or {}
            problem_meta = comparison.get("problems") or {}
            matrix = comparison.get("complete_matrix") or {}
            accum = {key: [] for key in algorithms}
            for problem_id, values in matrix.items():
                direction = (problem_meta.get(problem_id) or {}).get("minmax", "min")
                algorithm_ids = sorted(algorithms)
                ordered = [
                    -values[key] if direction == "max" else values[key]
                    for key in algorithm_ids
                ]
                ranks = rankdata(ordered, method="average")
                for key, rank in zip(algorithm_ids, ranks):
                    accum[key].append(float(rank))
            rank_items = [
                {"algorithm_id": key, "average_rank": sum(values) / len(values)}
                for key, values in accum.items() if values
            ]
        rows = []
        for item in rank_items:
            algorithm_id = item.get("algorithm_id")
            rows.append([
                cls._short_name(algorithm_id, (comparison or {}).get("algorithms") or {}),
                item.get("average_rank"),
                None,
            ])
        rows.sort(key=lambda row: (
            row[1] if isinstance(row[1], (int, float)) else float("inf"),
            str(row[0]),
        ))
        for index, row in enumerate(rows, start=1):
            row[2] = index
        return rows or [["—", None, None]]

    @classmethod
    def _performance_summary_rows(
        cls, campaign: dict, aggregation: dict
    ) -> list[list[Any]]:
        fe_by_group: dict[tuple[str, str], int] = {}
        for experiment in campaign.get("experiments", []):
            metadata = experiment.get("metadata") or {}
            algorithm = (metadata.get("algorithm") or {}).get("name")
            problem = (metadata.get("problem") or {}).get("name")
            if not algorithm or not problem:
                continue
            total = 0
            for trial in experiment.get("trials", []):
                execution = trial.get("execution") or {}
                budget = trial.get("budget") or {}
                actual_fe = budget.get("actual_fe")
                if execution.get("status") == "success" and isinstance(actual_fe, (int, float)):
                    total += int(actual_fe)
            key = (str(problem), str(algorithm))
            fe_by_group[key] = fe_by_group.get(key, 0) + total

        rows = []
        for record in sorted(
            aggregation.get("records", []),
            key=lambda item: (
                str((item.get("problem") or {}).get("name")),
                str((item.get("algorithm") or {}).get("name")),
            ),
        ):
            problem = (record.get("problem") or {}).get("name")
            algorithm = (record.get("algorithm") or {}).get("name")
            rows.append([
                problem,
                algorithm,
                record.get("minimum_fitness"),
                record.get("mean_fitness"),
                record.get("maximum_fitness"),
                record.get("standard_deviation_fitness"),
                fe_by_group.get((str(problem), str(algorithm)), 0),
                record.get("successful_trial_count"),
            ])
        return rows

    @classmethod
    def _performance_best_cells(cls, aggregation: dict) -> set[tuple[int, int]]:
        """Bold the best Min/Mean/Max values for each problem and direction."""
        records = sorted(
            aggregation.get("records", []),
            key=lambda item: (
                str((item.get("problem") or {}).get("name")),
                str((item.get("algorithm") or {}).get("name")),
            ),
        )
        grouped: dict[str, list[dict]] = {}
        for record in records:
            problem = (record.get("problem") or {}).get("name")
            if problem is not None:
                grouped.setdefault(str(problem), []).append(record)

        best_by_problem: dict[str, dict[str, float]] = {}
        for problem, group in grouped.items():
            direction = str(
                (group[0].get("problem") or {}).get("minmax") or "min"
            ).lower()
            best_by_problem[problem] = {}
            for field in (
                "minimum_fitness",
                "mean_fitness",
                "maximum_fitness",
            ):
                values = [
                    record.get(field)
                    for record in group
                    if isinstance(record.get(field), (int, float))
                    and not isinstance(record.get(field), bool)
                    and math.isfinite(float(record.get(field)))
                ]
                if values:
                    best_by_problem[problem][field] = (
                        max(values) if direction == "max" else min(values)
                    )

        columns = {
            "minimum_fitness": 3,
            "mean_fitness": 4,
            "maximum_fitness": 5,
        }
        bold: set[tuple[int, int]] = set()
        for row_index, record in enumerate(records, start=2):
            problem = str((record.get("problem") or {}).get("name"))
            for field, column in columns.items():
                value = record.get(field)
                best = best_by_problem.get(problem, {}).get(field)
                if (
                    best is not None
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                    and value == best
                ):
                    bold.add((row_index, column))
        return bold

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
                    algorithm, problem, point.get("fe"), record.get("trial_count"),
                    point.get("mean"), point.get("median"),
                    point.get("standard_deviation"), point.get("iqr"),
                ])
            for trial in record.get("trials", []):
                for point in trial.get("curve", []):
                    trial_rows.append([
                        algorithm, problem, trial.get("trial_id"),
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
        # Publication-ready tables derived from the audited campaign outputs.
        publication_headers, publication_rows, publication_bold = (
            cls._publication_descriptive_data(aggregation)
        )
        cls._write_sheet(
            workbook, "Publication Descriptive",
            publication_headers, publication_rows, bold_cells=publication_bold,
        )
        cls._write_sheet(
            workbook, "Pairwise Wilcoxon",
            ["Problem", "Comparison", "Paired N", "p-value", "Holm p-value",
             "H", "Winner (+ reference / - comparator / = NS)", "Status / Reason"],
            cls._pairwise_wilcoxon_rows(campaign),
        )
        cls._write_sheet(
            workbook, "Friedman Ranks",
            ["Algorithm", "Friedman Average Rank", "Friedman Rank"],
            cls._average_rank_rows(mean_statistics, mean_comparison),
        )
        cls._write_sheet(
            workbook, "Performance Summary",
            ["Problem", "Algorithm", "Min", "Mean", "Max", "Std",
             "Total FE", "Successful Trials"],
            cls._performance_summary_rows(campaign, aggregation),
            bold_cells=cls._performance_best_cells(aggregation),
        )

        cls._write_sheet(
            workbook, "Campaign Summary", ["Metric", "Value"], summary_rows
        )
        cls._write_sheet(
            workbook,
            "Experiment Metadata",
            ["Algorithm", "Problem", "Dimension", "Objective", "Direction",
             "Parameters", "Max FE", "Expected Trials", "Successful Trials",
             "Status", "Audit Complete"],
            cls._experiment_rows(campaign),
        )
        cls._write_sheet(
            workbook,
            "Trial Results",
            ["Algorithm", "Problem", "Trial", "Seed", "Status",
             "Runtime (s)", "Best Fitness", "Actual FE"],
            cls._trial_rows(campaign),
        )
        cls._write_sheet(
            workbook,
            "Descriptive Stats",
            ["Algorithm", "Problem", "N", "Mean", "Std", "Median",
             "Minimum", "Maximum", "IQR"],
            cls._descriptive_rows(aggregation),
            bold_cells=cls._descriptive_best_cells(aggregation),
        )

        for label, comparison in (
            ("Mean", mean_comparison),
            ("Median", median_comparison),
        ):
            if comparison is None:
                continue
            headers, matrix_rows, eligibility_rows = cls._comparison_data(comparison)
            cls._write_sheet(
                workbook, label + " Comparison", headers, matrix_rows,
                bold_cells=cls._best_value_cells(
                    matrix_rows, algorithm_start_column=3, direction_column=2
                ),
            )
            cls._write_sheet(
                workbook, label + " Eligibility",
                ["Problem", "Complete", "Issues", "Reason"],
                eligibility_rows,
            )

        for label, statistics in (
            ("Mean", mean_statistics),
            ("Median", median_statistics),
        ):
            if statistics is None:
                continue
            comparison = (
                mean_comparison if label == "Mean" else median_comparison
            )
            for name, (headers, rows) in cls._statistics_sheets(
                statistics, comparison
            ).items():
                cls._write_sheet(
                    workbook, (label + " " + name)[:31], headers, rows
                )

        if convergence is not None:
            summary_rows, trial_rows = cls._convergence_data(convergence)
            cls._write_sheet(
                workbook, "Convergence Summary",
                ["Algorithm", "Problem", "FE", "N", "Mean", "Median", "Std", "IQR"],
                summary_rows,
            )
            cls._write_sheet(
                workbook, "Convergence Trials",
                ["Algorithm", "Problem", "Trial", "FE", "Best Fitness"],
                trial_rows,
            )

        destination = Path(output_path).expanduser()
        if destination.suffix.lower() != ".xlsx":
            destination = destination.with_suffix(".xlsx")
        destination.parent.mkdir(parents=True, exist_ok=True)
        workbook.save(destination)
        return destination.resolve()
