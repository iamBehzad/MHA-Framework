"""Statistical visualization components."""

from __future__ import annotations

import hashlib
import math
from numbers import Real
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.stats import rankdata
from matplotlib.figure import Figure

from mha.statistics import StatisticalAnalyzer


class AverageRankPlotter:
    """Render a descriptive average-rank bar chart from prepared ranks."""

    SUPPORTED_FORMATS = frozenset({"png", "svg"})

    @classmethod
    def plot(
        cls,
        prepared: dict[str, Any],
        output_dir: str | Path,
        *,
        formats: Iterable[str] = ("svg", "png"),
        dpi: int = 300,
    ) -> dict[str, Any]:
        if isinstance(formats, str):
            raise TypeError("formats must be an iterable of format names.")
        try:
            output_formats = tuple(formats)
        except TypeError as exc:
            raise TypeError("formats must be an iterable of format names.") from exc
        if not output_formats or any(
            not isinstance(item, str) or item.lower() not in cls.SUPPORTED_FORMATS
            for item in output_formats
        ):
            raise ValueError("formats must contain only 'svg' and/or 'png'.")
        output_formats = tuple(item.lower() for item in output_formats)
        if len(set(output_formats)) != len(output_formats):
            raise ValueError("formats must not contain duplicates.")
        if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 1:
            raise ValueError("dpi must be a positive integer.")

        algorithm_ids, problem_ids, ranks = StatisticalAnalyzer._validate_prepared(
            prepared,
            require_two_algorithms=True,
            require_one_problem=True,
        )
        names = {}
        metadata = prepared.get("algorithms", {})
        for algorithm_id in algorithm_ids:
            item = metadata.get(algorithm_id, {}) if isinstance(metadata, dict) else {}
            name = item.get("name", algorithm_id) if isinstance(item, dict) else algorithm_id
            if not isinstance(name, str) or not name.strip():
                name = algorithm_id
            names[algorithm_id] = name

        average_ranks = {
            algorithm_id: float(sum(row[index] for row in ranks) / len(problem_ids))
            for index, algorithm_id in enumerate(algorithm_ids)
        }
        ordered = sorted(
            average_ranks.items(),
            key=lambda item: (item[1], names[item[0]].casefold(), item[0]),
        )
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)

        figure = Figure(figsize=(9.0, 5.2), constrained_layout=True)
        axis = figure.subplots()
        labels = [names[algorithm_id] for algorithm_id, _ in ordered]
        values = [value for _, value in ordered]
        positions = list(range(len(ordered)))
        palette = (
            "#4C78A8", "#F58518", "#54A24B", "#E45756",
            "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D",
            "#BAB0AC", "#EECA3B",
        )
        colors = [palette[index % len(palette)] for index in positions]
        bar_width = 0.48

        bars = axis.bar(
            positions,
            values,
            width=bar_width,
            color=colors,
            edgecolor="white",
            linewidth=0.7,
        )
        axis.set_xticks(positions, labels=labels)
        axis.set_xlabel("Algorithm")
        axis.set_ylabel("Average rank (lower is better)")
        axis.set_title(
            f"Average Rank Comparison\n"
            f"{len(problem_ids)} complete problems · {prepared.get('statistic', 'fitness statistic')}"
        )
        axis.set_ylim(0, max(len(algorithm_ids), max(values)) + 0.65)
        axis.set_yticks(
            [tick * 0.5 for tick in range(0, 2 * len(algorithm_ids) + 1)]
        )
        axis.grid(axis="y", alpha=0.25, linestyle="--")
        axis.set_axisbelow(True)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.045,
                f"{value:.3f}",
                va="bottom",
                ha="center",
            )

        files = []
        campaign_id = prepared.get("campaign_id", "campaign")
        safe_campaign = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in str(campaign_id)
        ).strip("_") or "campaign"
        try:
            for output_format in output_formats:
                path = destination / f"average_rank_{safe_campaign}.{output_format}"
                figure.savefig(
                    path,
                    format=output_format,
                    dpi=dpi,
                    bbox_inches="tight",
                )
                files.append({
                    "format": output_format,
                    "path": str(path),
                    "algorithm_count": len(algorithm_ids),
                    "problem_count": len(problem_ids),
                })
        finally:
            figure.clear()

        return {
            "campaign_id": campaign_id,
            "statistic": prepared.get("statistic"),
            "average_ranks": [
                {
                    "algorithm_id": algorithm_id,
                    "algorithm_name": names[algorithm_id],
                    "average_rank": average_ranks[algorithm_id],
                }
                for algorithm_id, _ in ordered
            ],
            "problem_ids": problem_ids,
            "files": files,
            "summary": {
                "algorithm_count": len(algorithm_ids),
                "complete_problem_count": len(problem_ids),
                "file_count": len(files),
            },
            "interpretation": (
                "Descriptive ranking only; this chart does not establish "
                "statistical significance."
            ),
        }



class CriticalDifferencePlotter:
    """Render a Nemenyi Critical Difference Diagram."""

    SUPPORTED_FORMATS = frozenset({"png", "svg"})
    PALETTE = (
        "#4C78A8", "#F58518", "#54A24B", "#E45756",
        "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D",
        "#BAB0AC", "#EECA3B",
    )

    @classmethod
    def plot(
        cls,
        prepared: dict[str, Any],
        cd_data: dict[str, Any],
        output_dir: str | Path,
        *,
        formats: Iterable[str] = ("svg", "png"),
        dpi: int = 300,
    ) -> dict[str, Any]:
        if isinstance(formats, str):
            raise TypeError("formats must be an iterable of format names.")
        try:
            output_formats = tuple(formats)
        except TypeError as exc:
            raise TypeError("formats must be an iterable of format names.") from exc
        if not output_formats or any(
            not isinstance(item, str) or item.lower() not in cls.SUPPORTED_FORMATS
            for item in output_formats
        ):
            raise ValueError("formats must contain only 'svg' and/or 'png'.")
        output_formats = tuple(item.lower() for item in output_formats)
        if len(set(output_formats)) != len(output_formats):
            raise ValueError("formats must not contain duplicates.")
        if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 1:
            raise ValueError("dpi must be a positive integer.")

        algorithm_ids, problem_ids, _ = StatisticalAnalyzer._validate_prepared(
            prepared,
            require_two_algorithms=True,
            require_one_problem=True,
        )
        if not isinstance(cd_data, dict) or cd_data.get("status") != "available":
            raise ValueError("A valid available Critical Difference result is required.")

        cd = cd_data.get("critical_difference")
        if isinstance(cd, bool) or not isinstance(cd, (int, float)):
            raise ValueError("critical_difference must be a finite positive number.")
        if not float("-inf") < float(cd) < float("inf") or cd <= 0:
            raise ValueError("critical_difference must be a finite positive number.")
        if cd_data.get("problem_count") != len(problem_ids):
            raise ValueError("Critical Difference problem_count does not match prepared data.")

        ranks_data = cd_data.get("average_ranks")
        groups = cd_data.get("groups")
        if not isinstance(ranks_data, list) or not isinstance(groups, list):
            raise ValueError("Critical Difference average_ranks and groups must be lists.")
        rank_by_id = {}
        for item in ranks_data:
            if not isinstance(item, dict):
                raise ValueError("Each average-rank item must be a dictionary.")
            algorithm_id = item.get("algorithm_id")
            value = item.get("average_rank")
            if algorithm_id not in algorithm_ids or algorithm_id in rank_by_id:
                raise ValueError("Critical Difference result contains unknown or duplicate algorithms.")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Average ranks must be finite numbers.")
            if not 0 < float(value) < float("inf"):
                raise ValueError("Average ranks must be finite positive numbers.")
            rank_by_id[algorithm_id] = float(value)
        if set(rank_by_id) != set(algorithm_ids):
            raise ValueError("Critical Difference ranks do not match prepared algorithms.")

        metadata = prepared.get("algorithms", {})
        names = {}
        for algorithm_id in algorithm_ids:
            item = metadata.get(algorithm_id, {}) if isinstance(metadata, dict) else {}
            name = item.get("name", algorithm_id) if isinstance(item, dict) else algorithm_id
            names[algorithm_id] = name if isinstance(name, str) and name.strip() else algorithm_id

        ordered_ids = sorted(algorithm_ids, key=lambda item: (rank_by_id[item], names[item].casefold(), item))
        positions = {algorithm_id: rank_by_id[algorithm_id] for algorithm_id in ordered_ids}

        normalized_groups = []
        for group in groups:
            if not isinstance(group, dict) or not isinstance(group.get("algorithms"), list):
                raise ValueError("Each non-significant group must contain an algorithms list.")
            members = group["algorithms"]
            if len(members) < 2 or any(item not in positions for item in members):
                raise ValueError("Non-significant groups must contain at least two known algorithms.")
            normalized_groups.append((min(positions[item] for item in members), max(positions[item] for item in members)))
        normalized_groups.sort()

        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        group_gap = 0.34
        group_base = 0.58
        group_top = group_base + max(0, len(normalized_groups) - 1) * group_gap
        cd_y = group_top + 0.62
        figure_height = max(4.2, 3.4 + 0.22 * len(normalized_groups))
        figure = Figure(figsize=(10.0, figure_height), constrained_layout=True)
        axis = figure.subplots()
        axis.set_xlim(0.7, float(len(algorithm_ids)) + 0.3)
        axis.set_ylim(-0.95, cd_y + 0.48)
        axis.axis("off")

        # Rank axis and algorithm markers.
        axis.plot([1, len(algorithm_ids)], [0, 0], color="#333333", linewidth=1.35, zorder=1)
        for index, algorithm_id in enumerate(ordered_ids):
            x = positions[algorithm_id]
            color = cls.PALETTE[index % len(cls.PALETTE)]
            axis.plot([x, x], [-0.08, 0.08], color="#333333", linewidth=1.0, zorder=2)
            axis.scatter([x], [0], s=62, color=color, edgecolor="white", linewidth=0.8, zorder=3)
            axis.text(x, -0.22, f"{x:.3f}", ha="center", va="top", fontsize=9, color="#555555")
            axis.text(x, -0.53, names[algorithm_id], ha="center", va="top", fontsize=10, fontweight="medium")

        # Maximal non-significant groups; overlapping intervals are stacked.
        for index, (start, end) in enumerate(normalized_groups):
            y = group_base + index * group_gap
            axis.plot([start, end], [y, y], color="#333333", linewidth=4.2,
                      solid_capstyle="round", zorder=2)
            axis.plot([start, start], [y - 0.07, y + 0.07], color="#333333", linewidth=1.0)
            axis.plot([end, end], [y - 0.07, y + 0.07], color="#333333", linewidth=1.0)

        # A separate reference bar shows the Nemenyi critical-difference length.
        cd_start = 1.0
        cd_end = min(float(len(algorithm_ids)), cd_start + float(cd))
        axis.plot([cd_start, cd_end], [cd_y, cd_y], color="#4C78A8", linewidth=3.0,
                  solid_capstyle="butt")
        axis.plot([cd_start, cd_start], [cd_y - 0.09, cd_y + 0.09], color="#4C78A8", linewidth=1.2)
        axis.plot([cd_end, cd_end], [cd_y - 0.09, cd_y + 0.09], color="#4C78A8", linewidth=1.2)
        axis.text((cd_start + cd_end) / 2, cd_y + 0.13,
                  f"Critical Difference = {float(cd):.3f} (α = {cd_data.get('alpha', 0.05):.2f})",
                  ha="center", va="bottom", fontsize=9, color="#345A7C")

        axis.set_title(
            f"Critical Difference Diagram\n"
            f"Nemenyi post-hoc · {len(problem_ids)} complete problems",
            fontsize=13,
            pad=12,
        )
        axis.text(
            0.5, 0.015,
            "Lower average rank is better · Connected algorithms are not significantly different",
            transform=axis.transAxes, ha="center", va="bottom", fontsize=8.5, color="#555555",
        )

        files = []
        campaign_id = prepared.get("campaign_id", "campaign")
        safe_campaign = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in str(campaign_id)
        ).strip("_") or "campaign"
        try:
            for output_format in output_formats:
                path = destination / f"critical_difference_{safe_campaign}.{output_format}"
                figure.savefig(path, format=output_format, dpi=dpi, bbox_inches="tight")
                files.append({
                    "format": output_format,
                    "path": str(path),
                    "algorithm_count": len(algorithm_ids),
                    "problem_count": len(problem_ids),
                })
        finally:
            figure.clear()

        return {
            "campaign_id": campaign_id,
            "alpha": cd_data.get("alpha", 0.05),
            "critical_difference": float(cd),
            "average_ranks": [
                {"algorithm_id": item, "algorithm_name": names[item], "average_rank": rank_by_id[item]}
                for item in ordered_ids
            ],
            "groups": [
                {"algorithms": [names[item] for item in group["algorithms"]],
                 "start_rank": group["start_rank"], "end_rank": group["end_rank"]}
                for group in groups
            ],
            "files": files,
            "summary": {
                "algorithm_count": len(algorithm_ids),
                "complete_problem_count": len(problem_ids),
                "group_count": len(groups),
                "file_count": len(files),
            },
            "interpretation": cd_data.get("note"),
        }


class RankComparisonPlotter:
    """Render a per-problem algorithm-rank comparison heatmap."""

    SUPPORTED_FORMATS = frozenset({"png", "svg"})

    @classmethod
    def plot(
        cls,
        prepared: dict[str, Any],
        output_dir: str | Path,
        *,
        formats: Iterable[str] = ("svg", "png"),
        dpi: int = 300,
    ) -> dict[str, Any]:
        if isinstance(formats, str):
            raise TypeError("formats must be an iterable of format names.")
        try:
            output_formats = tuple(formats)
        except TypeError as exc:
            raise TypeError("formats must be an iterable of format names.") from exc
        if not output_formats or any(
            not isinstance(item, str) or item.lower() not in cls.SUPPORTED_FORMATS
            for item in output_formats
        ):
            raise ValueError("formats must contain only 'svg' and/or 'png'.")
        output_formats = tuple(item.lower() for item in output_formats)
        if len(set(output_formats)) != len(output_formats):
            raise ValueError("formats must not contain duplicates.")
        if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 1:
            raise ValueError("dpi must be a positive integer.")

        algorithm_ids, problem_ids, ranks = StatisticalAnalyzer._validate_prepared(
            prepared,
            require_two_algorithms=True,
            require_one_problem=True,
        )
        metadata = prepared.get("algorithms", {})
        names = {}
        average_ranks = {}
        for index, algorithm_id in enumerate(algorithm_ids):
            item = metadata.get(algorithm_id, {}) if isinstance(metadata, dict) else {}
            name = item.get("name", algorithm_id) if isinstance(item, dict) else algorithm_id
            names[algorithm_id] = (
                name if isinstance(name, str) and name.strip() else algorithm_id
            )
            average_ranks[algorithm_id] = float(ranks[:, index].mean())

        ordered_ids = sorted(
            algorithm_ids,
            key=lambda item: (average_ranks[item], names[item].casefold(), item),
        )
        algorithm_indices = [algorithm_ids.index(item) for item in ordered_ids]
        ordered_matrix = ranks[:, algorithm_indices].T

        problem_metadata = prepared.get("problems", {})
        problem_labels = []
        for problem_id in problem_ids:
            item = (
                problem_metadata.get(problem_id, {})
                if isinstance(problem_metadata, dict) else {}
            )
            if not isinstance(item, dict):
                item = {}
            objective = item.get("objective")
            dimension = item.get("dimension")
            if isinstance(objective, str) and objective.strip():
                label = (
                    f"{objective} ({dimension}D)"
                    if isinstance(dimension, int) and not isinstance(dimension, bool)
                    else objective
                )
            else:
                label = item.get("name", problem_id)
                if not isinstance(label, str) or not label.strip():
                    label = problem_id
            problem_labels.append(label)

        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        figure_width = max(7.5, 2.1 * len(problem_ids) + 3.0)
        figure_height = max(4.5, 0.85 * len(ordered_ids) + 2.3)
        figure = Figure(
            figsize=(figure_width, figure_height),
            constrained_layout=True,
        )
        axis = figure.subplots()
        image = axis.imshow(
            ordered_matrix,
            cmap="RdYlGn_r",
            vmin=1.0,
            vmax=float(len(algorithm_ids)),
            aspect="auto",
        )
        axis.set_xticks(range(len(problem_ids)), labels=problem_labels)
        axis.set_yticks(
            range(len(ordered_ids)),
            labels=[names[item] for item in ordered_ids],
        )
        axis.set_xlabel("Benchmark problem")
        axis.set_ylabel("Algorithm (ordered by average rank)")
        axis.set_title(
            "Rank Comparison Across Problems\n"
            f"{len(problem_ids)} complete problems · "
            f"{prepared.get('statistic', 'fitness statistic')}"
        )
        axis.tick_params(axis="x", labelrotation=20)
        axis.set_xticks(
            [index - 0.5 for index in range(1, len(problem_ids))],
            minor=True,
        )
        axis.set_yticks(
            [index - 0.5 for index in range(1, len(ordered_ids))],
            minor=True,
        )
        axis.grid(which="minor", color="white", linewidth=2.0)
        axis.tick_params(which="minor", bottom=False, left=False)

        for row_index in range(ordered_matrix.shape[0]):
            for column_index in range(ordered_matrix.shape[1]):
                value = float(ordered_matrix[row_index, column_index])
                axis.text(
                    column_index,
                    row_index,
                    f"{value:g}",
                    ha="center",
                    va="center",
                    color="#222222",
                    fontsize=10,
                    fontweight="medium",
                )

        colorbar = figure.colorbar(image, ax=axis, shrink=0.82)
        colorbar.set_label("Rank (1 = best)")
        colorbar.set_ticks(range(1, len(algorithm_ids) + 1))

        files = []
        campaign_id = prepared.get("campaign_id", "campaign")
        safe_campaign = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in str(campaign_id)
        ).strip("_") or "campaign"
        try:
            for output_format in output_formats:
                path = destination / f"rank_comparison_{safe_campaign}.{output_format}"
                figure.savefig(
                    path,
                    format=output_format,
                    dpi=dpi,
                    bbox_inches="tight",
                )
                files.append({
                    "format": output_format,
                    "path": str(path),
                    "algorithm_count": len(ordered_ids),
                    "problem_count": len(problem_ids),
                })
        finally:
            figure.clear()

        return {
            "campaign_id": campaign_id,
            "statistic": prepared.get("statistic"),
            "algorithm_order": [
                {
                    "algorithm_id": algorithm_id,
                    "algorithm_name": names[algorithm_id],
                    "average_rank": average_ranks[algorithm_id],
                }
                for algorithm_id in ordered_ids
            ],
            "problem_labels": [
                {"problem_id": problem_id, "label": label}
                for problem_id, label in zip(problem_ids, problem_labels)
            ],
            "rank_matrix": [
                {
                    "algorithm_id": algorithm_id,
                    "algorithm_name": names[algorithm_id],
                    "ranks": [
                        float(ordered_matrix[row_index, column_index])
                        for column_index in range(len(problem_ids))
                    ],
                }
                for row_index, algorithm_id in enumerate(ordered_ids)
            ],
            "files": files,
            "summary": {
                "algorithm_count": len(ordered_ids),
                "complete_problem_count": len(problem_ids),
                "file_count": len(files),
            },
            "interpretation": (
                "Descriptive per-problem ranks; lower values are better. "
                "The heatmap does not establish statistical significance."
            ),
        }



class BoxPlotter:
    """Render paginated and per-problem box plots from raw Trial fitness values."""

    SUPPORTED_FORMATS = frozenset({"png", "svg"})
    PALETTE = (
        "#4C78A8", "#F58518", "#54A24B", "#E45756",
        "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D",
        "#BAB0AC", "#EECA3B",
    )
    DEFAULT_PROBLEMS_PER_PAGE = 6

    @classmethod
    def _render_problem(
        cls,
        axis: Any,
        problem_id: str,
        *,
        algorithms: dict[str, dict[str, Any]],
        problems: dict[str, dict[str, Any]],
        groups: dict[tuple[str, str], list[float]],
        algorithm_ids: list[str],
        algorithm_names: dict[str, str],
    ) -> list[dict[str, Any]]:
        available_ids = [
            algorithm_id for algorithm_id in algorithm_ids
            if (algorithm_id, problem_id) in groups
        ]
        if not available_ids:
            axis.set_visible(False)
            return []

        data = [groups[(algorithm_id, problem_id)] for algorithm_id in available_ids]
        labels = [
            f"{algorithm_names[algorithm_id]}\n(n={len(groups[(algorithm_id, problem_id)])})"
            for algorithm_id in available_ids
        ]
        box = axis.boxplot(
            data,
            tick_labels=labels,
            patch_artist=True,
            showfliers=True,
            showmeans=True,
            meanprops={
                "marker": "D", "markerfacecolor": "#222222",
                "markeredgecolor": "white", "markersize": 4.5,
            },
            medianprops={"color": "#222222", "linewidth": 1.5},
            whiskerprops={"color": "#555555", "linewidth": 1.0},
            capprops={"color": "#555555", "linewidth": 1.0},
            flierprops={
                "marker": "o", "markerfacecolor": "#777777",
                "markeredgecolor": "none", "markersize": 4, "alpha": 0.7,
            },
        )
        for box_index, patch in enumerate(box["boxes"]):
            algorithm_id = available_ids[box_index]
            patch.set_facecolor(
                cls.PALETTE[algorithm_ids.index(algorithm_id) % len(cls.PALETTE)]
            )
            patch.set_alpha(0.82)
            patch.set_edgecolor("#444444")
            patch.set_linewidth(0.8)

        problem = problems[problem_id]
        objective = problem.get("objective")
        dimension = problem.get("dimension")
        problem_label = (
            f"{objective} ({dimension}D)"
            if isinstance(objective, str) and objective.strip()
            and isinstance(dimension, int) and not isinstance(dimension, bool)
            else str(problem.get("name", problem_id))
        )
        direction = (
            "lower is better" if problem["minmax"] == "min"
            else "higher is better"
        )
        axis.set_title(problem_label)
        axis.set_ylabel(f"Best fitness ({direction})")
        axis.set_xlabel("Algorithm")
        axis.grid(axis="y", alpha=0.25, linestyle="--")
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", labelrotation=15)

        summaries = []
        for algorithm_id in available_ids:
            values = np.asarray(groups[(algorithm_id, problem_id)], dtype=float)
            q1, median, q3 = np.percentile(values, [25, 50, 75], method="linear")
            summaries.append({
                "algorithm_id": algorithm_id,
                "algorithm_name": algorithm_names[algorithm_id],
                "problem_id": problem_id,
                "problem_name": problem.get("name", problem_id),
                "trial_count": int(values.size),
                "minimum": float(values.min()),
                "q1": float(q1),
                "median": float(median),
                "q3": float(q3),
                "maximum": float(values.max()),
                "mean": float(values.mean()),
            })
        return summaries

    @classmethod
    def _make_figure(
        cls,
        problem_ids: list[str],
        *,
        page_number: int,
        page_count: int,
        campaign_id: str,
        algorithms: dict[str, dict[str, Any]],
        problems: dict[str, dict[str, Any]],
        groups: dict[tuple[str, str], list[float]],
        algorithm_ids: list[str],
        algorithm_names: dict[str, str],
        total_trial_count: int,
        single_problem: bool = False,
    ) -> tuple[Figure, list[dict[str, Any]]]:
        if single_problem:
            ncols, nrows = 1, 1
            figure_size = (7.0, 5.2)
        else:
            ncols = min(3, len(problem_ids))
            nrows = int(math.ceil(len(problem_ids) / ncols))
            figure_size = (5.2 * ncols, 4.7 * nrows)

        figure = Figure(figsize=figure_size, constrained_layout=True)
        axes = figure.subplots(nrows, ncols, squeeze=False)
        summaries = []
        for problem_index, problem_id in enumerate(problem_ids):
            axis = axes[problem_index // ncols][problem_index % ncols]
            summaries.extend(cls._render_problem(
                axis,
                problem_id,
                algorithms=algorithms,
                problems=problems,
                groups=groups,
                algorithm_ids=algorithm_ids,
                algorithm_names=algorithm_names,
            ))

        for unused_index in range(len(problem_ids), nrows * ncols):
            axes[unused_index // ncols][unused_index % ncols].set_visible(False)

        page_label = (
            f"Page {page_number} of {page_count}"
            if page_count > 1 and not single_problem else None
        )
        title_lines = [
            "Final Fitness Distribution Across Trials",
            f"{len(problem_ids)} benchmark problem(s) · {total_trial_count} successful Trials",
            "Box: IQR · center: median · diamond: mean · whiskers: 1.5×IQR · dots: outliers",
        ]
        if page_label:
            title_lines.insert(1, page_label)
        if single_problem:
            title_lines.insert(1, f"Benchmark: {problems[problem_ids[0]].get('name', problem_ids[0])}")
        figure.suptitle("\n".join(title_lines), fontsize=12)
        return figure, summaries

    @classmethod
    def plot(
        cls,
        fitness_data: dict[str, Any],
        output_dir: str | Path,
        *,
        formats: Iterable[str] = ("svg", "png"),
        dpi: int = 300,
        problems_per_page: int = DEFAULT_PROBLEMS_PER_PAGE,
        include_individual: bool = True,
        include_pdf: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(fitness_data, dict):
            raise TypeError("fitness_data must be a dictionary.")
        if isinstance(formats, str):
            raise TypeError("formats must be an iterable of format names.")
        try:
            output_formats = tuple(formats)
        except TypeError as exc:
            raise TypeError("formats must be an iterable of format names.") from exc
        if not output_formats or any(
            not isinstance(item, str) or item.lower() not in cls.SUPPORTED_FORMATS
            for item in output_formats
        ):
            raise ValueError("formats must contain only 'svg' and/or 'png'.")
        output_formats = tuple(item.lower() for item in output_formats)
        if len(set(output_formats)) != len(output_formats):
            raise ValueError("formats must not contain duplicates.")
        if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 1:
            raise ValueError("dpi must be a positive integer.")
        if (
            isinstance(problems_per_page, bool)
            or not isinstance(problems_per_page, int)
            or problems_per_page < 1
        ):
            raise ValueError("problems_per_page must be a positive integer.")
        if not isinstance(include_individual, bool) or not isinstance(include_pdf, bool):
            raise TypeError("include_individual and include_pdf must be booleans.")

        campaign_id = fitness_data.get("campaign_id")
        if not isinstance(campaign_id, str) or not campaign_id.strip():
            raise ValueError("fitness_data.campaign_id must be a non-empty string.")
        records = fitness_data.get("records")
        if not isinstance(records, list) or not records:
            raise ValueError("At least one Trial fitness group is required.")

        algorithms: dict[str, dict[str, Any]] = {}
        problems: dict[str, dict[str, Any]] = {}
        groups: dict[tuple[str, str], list[float]] = {}
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"fitness_data.records[{index}] must be a dictionary.")
            algorithm_id = record.get("algorithm_id")
            problem_id = record.get("problem_id")
            algorithm = record.get("algorithm")
            problem = record.get("problem")
            values = record.get("values")
            if not isinstance(algorithm_id, str) or not algorithm_id.strip():
                raise ValueError(f"Record {index} has an invalid algorithm_id.")
            if not isinstance(problem_id, str) or not problem_id.strip():
                raise ValueError(f"Record {index} has an invalid problem_id.")
            if not isinstance(algorithm, dict) or not isinstance(problem, dict):
                raise ValueError(f"Record {index} must include algorithm and problem metadata.")
            if not isinstance(values, list) or not values:
                raise ValueError(f"Record {index} must contain at least one fitness value.")
            if problem.get("minmax") not in ("min", "max"):
                raise ValueError(f"Record {index} has an invalid problem minmax direction.")
            normalized_values = []
            for value in values:
                if (
                    isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(float(value))
                ):
                    raise ValueError(f"Record {index} contains a non-finite fitness value.")
                normalized_values.append(float(value))
            if algorithm_id in algorithms and algorithms[algorithm_id] != algorithm:
                raise ValueError(f"Inconsistent algorithm metadata for {algorithm_id!r}.")
            if problem_id in problems and problems[problem_id] != problem:
                raise ValueError(f"Inconsistent problem metadata for {problem_id!r}.")
            key = (algorithm_id, problem_id)
            if key in groups:
                raise ValueError(
                    "Duplicate Trial fitness group for "
                    f"algorithm_id={algorithm_id!r}, problem_id={problem_id!r}."
                )
            algorithms[algorithm_id] = algorithm
            problems[problem_id] = problem
            groups[key] = normalized_values

        if len(algorithms) < 2:
            raise ValueError("At least two algorithms are required for a comparison box plot.")

        algorithm_ids = sorted(
            algorithms,
            key=lambda item: (str(algorithms[item].get("name", item)).casefold(), item),
        )
        problem_ids = list(dict.fromkeys(record["problem_id"] for record in records))
        algorithm_names = {
            item: (
                algorithms[item].get("name")
                if isinstance(algorithms[item].get("name"), str)
                and algorithms[item].get("name").strip()
                else item
            )
            for item in algorithm_ids
        }
        total_trials = sum(len(values) for values in groups.values())
        page_problem_ids = [
            problem_ids[index:index + problems_per_page]
            for index in range(0, len(problem_ids), problems_per_page)
        ]

        destination = Path(output_dir)
        overview_dir = destination / "overview"
        individual_dir = destination / "individual"
        report_dir = destination / "report"
        overview_dir.mkdir(parents=True, exist_ok=True)
        if include_individual:
            individual_dir.mkdir(parents=True, exist_ok=True)
        if include_pdf:
            report_dir.mkdir(parents=True, exist_ok=True)
        safe_campaign = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in campaign_id
        ).strip("_") or "campaign"
        page_files = []
        individual_files = []
        group_summaries = []
        pdf_path = report_dir / f"box_plot_{safe_campaign}.pdf" if include_pdf else None

        from matplotlib.backends.backend_pdf import PdfPages

        pdf_context = PdfPages(pdf_path) if pdf_path is not None else None
        try:
            for page_index, page_ids in enumerate(page_problem_ids, start=1):
                figure, page_summaries = cls._make_figure(
                    page_ids,
                    page_number=page_index,
                    page_count=len(page_problem_ids),
                    campaign_id=campaign_id,
                    algorithms=algorithms,
                    problems=problems,
                    groups=groups,
                    algorithm_ids=algorithm_ids,
                    algorithm_names=algorithm_names,
                    total_trial_count=total_trials,
                )
                group_summaries.extend(page_summaries)
                try:
                    if pdf_context is not None:
                        pdf_context.savefig(figure, dpi=dpi, bbox_inches="tight")
                    for output_format in output_formats:
                        suffix = f"_page_{page_index:02d}" if len(page_problem_ids) > 1 else ""
                        path = overview_dir / f"box_plot_{safe_campaign}{suffix}.{output_format}"
                        figure.savefig(path, format=output_format, dpi=dpi, bbox_inches="tight")
                        page_files.append({
                            "format": output_format,
                            "path": str(path),
                            "page": page_index,
                            "problem_ids": page_ids,
                            "algorithm_count": len(algorithms),
                            "problem_count": len(page_ids),
                        })
                finally:
                    figure.clear()

            if include_individual:
                for problem_index, problem_id in enumerate(problem_ids, start=1):
                    figure, _ = cls._make_figure(
                        [problem_id],
                        page_number=problem_index,
                        page_count=len(problem_ids),
                        campaign_id=campaign_id,
                        algorithms=algorithms,
                        problems=problems,
                        groups=groups,
                        algorithm_ids=algorithm_ids,
                        algorithm_names=algorithm_names,
                        total_trial_count=sum(
                            len(values) for (algorithm_id, current_problem), values in groups.items()
                            if current_problem == problem_id
                        ),
                        single_problem=True,
                    )
                    # Problem IDs may contain serialized benchmark metadata and
                    # exceed Windows' per-component filename limit. Keep a short,
                    # deterministic slug plus a digest to avoid collisions.
                    problem_slug = "".join(
                        char if char.isalnum() or char in "-_" else "_"
                        for char in str(problem_id)
                    ).strip("_")
                    problem_digest = hashlib.sha256(
                        str(problem_id).encode("utf-8")
                    ).hexdigest()[:10]
                    safe_problem = (
                        f"{problem_slug[:48]}_{problem_digest}"
                        if problem_slug else f"problem_{problem_index:02d}_{problem_digest}"
                    )
                    try:
                        for output_format in output_formats:
                            path = individual_dir / (
                                f"box_plot_{safe_campaign}_problem_{problem_index:03d}_"
                                f"{safe_problem}.{output_format}"
                            )
                            figure.savefig(path, format=output_format, dpi=dpi, bbox_inches="tight")
                            individual_files.append({
                                "format": output_format,
                                "path": str(path),
                                "problem_id": problem_id,
                                "problem_count": 1,
                                "algorithm_count": len(algorithms),
                            })
                    finally:
                        figure.clear()
        finally:
            if pdf_context is not None:
                pdf_context.close()

        all_files = page_files + individual_files
        if pdf_path is not None:
            all_files.append({
                "format": "pdf",
                "path": str(pdf_path),
                "page_count": len(page_problem_ids),
            })

        return {
            "campaign_id": campaign_id,
            "algorithm_order": [
                {"algorithm_id": item, "algorithm_name": algorithm_names[item]}
                for item in algorithm_ids
            ],
            "problem_order": [
                {
                    "problem_id": item,
                    "problem_name": problems[item].get("name", item),
                    "objective": problems[item].get("objective"),
                    "dimension": problems[item].get("dimension"),
                    "minmax": problems[item]["minmax"],
                }
                for item in problem_ids
            ],
            "group_summaries": group_summaries,
            "files": page_files,
            "individual_files": individual_files,
            "pdf_file": (
                {"format": "pdf", "path": str(pdf_path), "page_count": len(page_problem_ids)}
                if pdf_path is not None else None
            ),
            "pagination": {
                "problems_per_page": problems_per_page,
                "page_count": len(page_problem_ids),
                "page_problem_ids": page_problem_ids,
            },
            "summary": {
                "algorithm_count": len(algorithms),
                "problem_count": len(problem_ids),
                "group_count": len(group_summaries),
                "successful_trial_count": total_trials,
                "page_count": len(page_problem_ids),
                "page_file_count": len(page_files),
                "individual_plot_count": len(individual_files),
                "pdf_page_count": len(page_problem_ids) if pdf_path is not None else 0,
                "file_count": len(all_files),
            },
            "interpretation": (
                "Boxes show the interquartile range and median; whiskers use "
                "the 1.5×IQR rule, points beyond whiskers are plotted as outliers, "
                "and diamond markers show the mean. Only successful, audit-approved "
                "Trial best_fitness values are included. Each benchmark problem has "
                "its own y-axis; pages are split to preserve readability. Distributions "
                "are descriptive and do not establish statistical significance."
            ),
        }



class ViolinPlotter(BoxPlotter):
    """Render paginated and per-problem violin plots from raw Trial fitness values.

    Non-degenerate groups use a Gaussian KDE. Constant or single-observation
    groups are rendered as compact horizontal marks because a KDE is undefined
    for zero-variance samples.
    """

    @classmethod
    def _render_problem(
        cls,
        axis: Any,
        problem_id: str,
        *,
        algorithms: dict[str, dict[str, Any]],
        problems: dict[str, dict[str, Any]],
        groups: dict[tuple[str, str], list[float]],
        algorithm_ids: list[str],
        algorithm_names: dict[str, str],
    ) -> list[dict[str, Any]]:
        available_ids = [
            algorithm_id for algorithm_id in algorithm_ids
            if (algorithm_id, problem_id) in groups
        ]
        if not available_ids:
            axis.set_visible(False)
            return []

        positions = list(range(1, len(available_ids) + 1))
        variable_positions = []
        variable_data = []
        degenerate = []
        for position, algorithm_id in zip(positions, available_ids):
            values = np.asarray(groups[(algorithm_id, problem_id)], dtype=float)
            if values.size >= 2 and float(np.ptp(values)) > (
                np.finfo(float).eps * max(1.0, float(np.max(np.abs(values))))
            ):
                variable_positions.append(position)
                variable_data.append(values)
            else:
                degenerate.append((position, float(values[0])))

        if variable_data:
            quantiles = [[0.25, 0.75] for _ in variable_data]
            violin = axis.violinplot(
                variable_data,
                positions=variable_positions,
                widths=0.72,
                showmeans=False,
                showmedians=True,
                showextrema=True,
                quantiles=quantiles,
            )
            variable_algorithm_ids = [
                algorithm_id for algorithm_id in available_ids
                if (algorithm_id, problem_id) in groups
                and len(groups[(algorithm_id, problem_id)]) >= 2
                and float(np.ptp(groups[(algorithm_id, problem_id)])) > (
                    np.finfo(float).eps
                    * max(1.0, float(np.max(np.abs(groups[(algorithm_id, problem_id)]))))
                )
            ]
            for body, algorithm_id in zip(violin["bodies"], variable_algorithm_ids):
                body.set_facecolor(
                    cls.PALETTE[algorithm_ids.index(algorithm_id) % len(cls.PALETTE)]
                )
                body.set_edgecolor("#444444")
                body.set_alpha(0.72)
                body.set_linewidth(0.8)
            for key in ("cmedians", "cmins", "cmaxes", "cbars", "cquantiles"):
                artist = violin.get(key)
                if artist is not None:
                    artist.set_color("#333333")
                    artist.set_linewidth(1.0)
            axis.scatter(
                variable_positions,
                [float(np.mean(values)) for values in variable_data],
                marker="D",
                s=24,
                color="#222222",
                edgecolor="white",
                linewidth=0.5,
                zorder=5,
            )

        for position, value in degenerate:
            axis.plot(
                [position - 0.13, position + 0.13],
                [value, value],
                color="#333333",
                linewidth=5.0,
                solid_capstyle="round",
                zorder=4,
            )
            axis.scatter(
                [position],
                [value],
                marker="D",
                s=24,
                color="#222222",
                edgecolor="white",
                linewidth=0.5,
                zorder=5,
            )

        labels = [
            f"{algorithm_names[algorithm_id]}\n(n={len(groups[(algorithm_id, problem_id)])})"
            for algorithm_id in available_ids
        ]
        axis.set_xticks(positions, labels=labels)
        problem = problems[problem_id]
        objective = problem.get("objective")
        dimension = problem.get("dimension")
        problem_label = (
            f"{objective} ({dimension}D)"
            if isinstance(objective, str) and objective.strip()
            and isinstance(dimension, int) and not isinstance(dimension, bool)
            else str(problem.get("name", problem_id))
        )
        direction = (
            "lower is better" if problem["minmax"] == "min"
            else "higher is better"
        )
        axis.set_title(problem_label)
        axis.set_ylabel(f"Best fitness ({direction})")
        axis.set_xlabel("Algorithm")
        axis.grid(axis="y", alpha=0.25, linestyle="--")
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", labelrotation=15)

        summaries = []
        for algorithm_id in available_ids:
            values = np.asarray(groups[(algorithm_id, problem_id)], dtype=float)
            q1, median, q3 = np.percentile(values, [25, 50, 75], method="linear")
            summaries.append({
                "algorithm_id": algorithm_id,
                "algorithm_name": algorithm_names[algorithm_id],
                "problem_id": problem_id,
                "problem_name": problem.get("name", problem_id),
                "trial_count": int(values.size),
                "minimum": float(values.min()),
                "q1": float(q1),
                "median": float(median),
                "q3": float(q3),
                "maximum": float(values.max()),
                "mean": float(values.mean()),
                "standard_deviation": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "density_status": (
                    "available"
                    if values.size >= 2 and float(np.ptp(values)) > (
                        np.finfo(float).eps * max(1.0, float(np.max(np.abs(values))))
                    )
                    else "degenerate"
                ),
            })
        return summaries

    @classmethod
    def _make_figure(
        cls,
        problem_ids: list[str],
        *,
        page_number: int,
        page_count: int,
        campaign_id: str,
        algorithms: dict[str, dict[str, Any]],
        problems: dict[str, dict[str, Any]],
        groups: dict[tuple[str, str], list[float]],
        algorithm_ids: list[str],
        algorithm_names: dict[str, str],
        total_trial_count: int,
        single_problem: bool = False,
    ) -> tuple[Figure, list[dict[str, Any]]]:
        if single_problem:
            ncols, nrows = 1, 1
            figure_size = (7.0, 5.2)
        else:
            ncols = min(3, len(problem_ids))
            nrows = int(math.ceil(len(problem_ids) / ncols))
            figure_size = (5.2 * ncols, 4.7 * nrows)

        figure = Figure(figsize=figure_size, constrained_layout=True)
        axes = figure.subplots(nrows, ncols, squeeze=False)
        summaries = []
        for problem_index, problem_id in enumerate(problem_ids):
            axis = axes[problem_index // ncols][problem_index % ncols]
            summaries.extend(cls._render_problem(
                axis,
                problem_id,
                algorithms=algorithms,
                problems=problems,
                groups=groups,
                algorithm_ids=algorithm_ids,
                algorithm_names=algorithm_names,
            ))

        for unused_index in range(len(problem_ids), nrows * ncols):
            axes[unused_index // ncols][unused_index % ncols].set_visible(False)

        title_lines = [
            "Final Fitness Distribution Across Trials",
            f"{len(problem_ids)} benchmark problem(s) · {total_trial_count} successful Trials",
            "Violin: KDE density · inner lines: quartiles · center: median · diamond: mean",
            "Constant/single-value groups are shown as compact marks",
        ]
        if page_count > 1 and not single_problem:
            title_lines.insert(1, f"Page {page_number} of {page_count}")
        if single_problem:
            title_lines.insert(
                1,
                f"Benchmark: {problems[problem_ids[0]].get('name', problem_ids[0])}",
            )
        figure.suptitle("\n".join(title_lines), fontsize=12)
        return figure, summaries

    @classmethod
    def plot(
        cls,
        fitness_data: dict[str, Any],
        output_dir: str | Path,
        *,
        formats: Iterable[str] = ("svg", "png"),
        dpi: int = 300,
        problems_per_page: int = BoxPlotter.DEFAULT_PROBLEMS_PER_PAGE,
        include_individual: bool = True,
        include_pdf: bool = True,
    ) -> dict[str, Any]:
        # Reuse BoxPlotter's strict input contract and grouping semantics, while
        # rendering a separate violin representation into its own directories.
        if not isinstance(fitness_data, dict):
            raise TypeError("fitness_data must be a dictionary.")
        if isinstance(formats, str):
            raise TypeError("formats must be an iterable of format names.")
        try:
            output_formats = tuple(formats)
        except TypeError as exc:
            raise TypeError("formats must be an iterable of format names.") from exc
        if not output_formats or any(
            not isinstance(item, str) or item.lower() not in cls.SUPPORTED_FORMATS
            for item in output_formats
        ):
            raise ValueError("formats must contain only 'svg' and/or 'png'.")
        output_formats = tuple(item.lower() for item in output_formats)
        if len(set(output_formats)) != len(output_formats):
            raise ValueError("formats must not contain duplicates.")
        if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 1:
            raise ValueError("dpi must be a positive integer.")
        if (
            isinstance(problems_per_page, bool)
            or not isinstance(problems_per_page, int)
            or problems_per_page < 1
        ):
            raise ValueError("problems_per_page must be a positive integer.")
        if not isinstance(include_individual, bool) or not isinstance(include_pdf, bool):
            raise TypeError("include_individual and include_pdf must be booleans.")

        campaign_id = fitness_data.get("campaign_id")
        if not isinstance(campaign_id, str) or not campaign_id.strip():
            raise ValueError("fitness_data.campaign_id must be a non-empty string.")
        records = fitness_data.get("records")
        if not isinstance(records, list) or not records:
            raise ValueError("At least one Trial fitness group is required.")

        algorithms: dict[str, dict[str, Any]] = {}
        problems: dict[str, dict[str, Any]] = {}
        groups: dict[tuple[str, str], list[float]] = {}
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"fitness_data.records[{index}] must be a dictionary.")
            algorithm_id = record.get("algorithm_id")
            problem_id = record.get("problem_id")
            algorithm = record.get("algorithm")
            problem = record.get("problem")
            values = record.get("values")
            if not isinstance(algorithm_id, str) or not algorithm_id.strip():
                raise ValueError(f"Record {index} has an invalid algorithm_id.")
            if not isinstance(problem_id, str) or not problem_id.strip():
                raise ValueError(f"Record {index} has an invalid problem_id.")
            if not isinstance(algorithm, dict) or not isinstance(problem, dict):
                raise ValueError(f"Record {index} must include algorithm and problem metadata.")
            if not isinstance(values, list) or not values:
                raise ValueError(f"Record {index} must contain at least one fitness value.")
            if problem.get("minmax") not in ("min", "max"):
                raise ValueError(f"Record {index} has an invalid problem minmax direction.")
            normalized_values = []
            for value in values:
                if (
                    isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(float(value))
                ):
                    raise ValueError(f"Record {index} contains a non-finite fitness value.")
                normalized_values.append(float(value))
            if algorithm_id in algorithms and algorithms[algorithm_id] != algorithm:
                raise ValueError(f"Inconsistent algorithm metadata for {algorithm_id!r}.")
            if problem_id in problems and problems[problem_id] != problem:
                raise ValueError(f"Inconsistent problem metadata for {problem_id!r}.")
            key = (algorithm_id, problem_id)
            if key in groups:
                raise ValueError(
                    "Duplicate Trial fitness group for "
                    f"algorithm_id={algorithm_id!r}, problem_id={problem_id!r}."
                )
            algorithms[algorithm_id] = algorithm
            problems[problem_id] = problem
            groups[key] = normalized_values

        if len(algorithms) < 2:
            raise ValueError("At least two algorithms are required for a comparison violin plot.")

        algorithm_ids = sorted(
            algorithms,
            key=lambda item: (str(algorithms[item].get("name", item)).casefold(), item),
        )
        problem_ids = list(dict.fromkeys(record["problem_id"] for record in records))
        algorithm_names = {
            item: (
                algorithms[item].get("name")
                if isinstance(algorithms[item].get("name"), str)
                and algorithms[item].get("name").strip()
                else item
            )
            for item in algorithm_ids
        }
        total_trials = sum(len(values) for values in groups.values())
        page_problem_ids = [
            problem_ids[index:index + problems_per_page]
            for index in range(0, len(problem_ids), problems_per_page)
        ]

        destination = Path(output_dir)
        overview_dir = destination / "overview"
        individual_dir = destination / "individual"
        report_dir = destination / "report"
        overview_dir.mkdir(parents=True, exist_ok=True)
        if include_individual:
            individual_dir.mkdir(parents=True, exist_ok=True)
        if include_pdf:
            report_dir.mkdir(parents=True, exist_ok=True)

        safe_campaign = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in campaign_id
        ).strip("_") or "campaign"
        page_files = []
        individual_files = []
        group_summaries = []
        pdf_path = report_dir / f"violin_plot_{safe_campaign}.pdf" if include_pdf else None

        from matplotlib.backends.backend_pdf import PdfPages

        pdf_context = PdfPages(pdf_path) if pdf_path is not None else None
        try:
            for page_index, page_ids in enumerate(page_problem_ids, start=1):
                figure, page_summaries = cls._make_figure(
                    page_ids,
                    page_number=page_index,
                    page_count=len(page_problem_ids),
                    campaign_id=campaign_id,
                    algorithms=algorithms,
                    problems=problems,
                    groups=groups,
                    algorithm_ids=algorithm_ids,
                    algorithm_names=algorithm_names,
                    total_trial_count=total_trials,
                )
                group_summaries.extend(page_summaries)
                try:
                    if pdf_context is not None:
                        pdf_context.savefig(figure, dpi=dpi, bbox_inches="tight")
                    for output_format in output_formats:
                        suffix = f"_page_{page_index:02d}" if len(page_problem_ids) > 1 else ""
                        path = overview_dir / f"violin_plot_{safe_campaign}{suffix}.{output_format}"
                        figure.savefig(path, format=output_format, dpi=dpi, bbox_inches="tight")
                        page_files.append({
                            "format": output_format,
                            "path": str(path),
                            "page": page_index,
                            "problem_ids": page_ids,
                            "algorithm_count": len(algorithms),
                            "problem_count": len(page_ids),
                        })
                finally:
                    figure.clear()

            if include_individual:
                for problem_index, problem_id in enumerate(problem_ids, start=1):
                    figure, _ = cls._make_figure(
                        [problem_id],
                        page_number=problem_index,
                        page_count=len(problem_ids),
                        campaign_id=campaign_id,
                        algorithms=algorithms,
                        problems=problems,
                        groups=groups,
                        algorithm_ids=algorithm_ids,
                        algorithm_names=algorithm_names,
                        total_trial_count=sum(
                            len(values) for (algorithm_id, current_problem), values in groups.items()
                            if current_problem == problem_id
                        ),
                        single_problem=True,
                    )
                    problem_slug = "".join(
                        char if char.isalnum() or char in "-_" else "_"
                        for char in str(problem_id)
                    ).strip("_")
                    problem_digest = hashlib.sha256(
                        str(problem_id).encode("utf-8")
                    ).hexdigest()[:10]
                    safe_problem = (
                        f"{problem_slug[:48]}_{problem_digest}"
                        if problem_slug else f"problem_{problem_index:02d}_{problem_digest}"
                    )
                    try:
                        for output_format in output_formats:
                            path = individual_dir / (
                                f"violin_plot_{safe_campaign}_problem_{problem_index:03d}_"
                                f"{safe_problem}.{output_format}"
                            )
                            figure.savefig(path, format=output_format, dpi=dpi, bbox_inches="tight")
                            individual_files.append({
                                "format": output_format,
                                "path": str(path),
                                "problem_id": problem_id,
                                "problem_count": 1,
                                "algorithm_count": len(algorithms),
                            })
                    finally:
                        figure.clear()
        finally:
            if pdf_context is not None:
                pdf_context.close()

        all_files = page_files + individual_files
        if pdf_path is not None:
            all_files.append({
                "format": "pdf",
                "path": str(pdf_path),
                "page_count": len(page_problem_ids),
            })

        return {
            "campaign_id": campaign_id,
            "algorithm_order": [
                {"algorithm_id": item, "algorithm_name": algorithm_names[item]}
                for item in algorithm_ids
            ],
            "problem_order": [
                {
                    "problem_id": item,
                    "problem_name": problems[item].get("name", item),
                    "objective": problems[item].get("objective"),
                    "dimension": problems[item].get("dimension"),
                    "minmax": problems[item]["minmax"],
                }
                for item in problem_ids
            ],
            "group_summaries": group_summaries,
            "files": page_files,
            "individual_files": individual_files,
            "pdf_file": (
                {"format": "pdf", "path": str(pdf_path), "page_count": len(page_problem_ids)}
                if pdf_path is not None else None
            ),
            "pagination": {
                "problems_per_page": problems_per_page,
                "page_count": len(page_problem_ids),
                "page_problem_ids": page_problem_ids,
            },
            "summary": {
                "algorithm_count": len(algorithms),
                "problem_count": len(problem_ids),
                "group_count": len(group_summaries),
                "successful_trial_count": total_trials,
                "page_count": len(page_problem_ids),
                "page_file_count": len(page_files),
                "individual_plot_count": len(individual_files),
                "pdf_page_count": len(page_problem_ids) if pdf_path is not None else 0,
                "file_count": len(all_files),
                "degenerate_group_count": sum(
                    item["density_status"] == "degenerate" for item in group_summaries
                ),
            },
            "interpretation": (
                "Violin width represents estimated kernel density; inner lines show "
                "the first and third quartiles, the central line shows the median, "
                "and the diamond shows the mean. Constant or single-observation groups "
                "are rendered as compact marks because a density estimate is not "
                "defined for them. Only successful, audit-approved Trial best_fitness "
                "values are included. Distributions are descriptive and do not "
                "establish statistical significance."
            ),
        }


class PairwiseStatisticalComparisonPlotter:
    """Render descriptive or inferential pairwise algorithm comparisons."""

    SUPPORTED_FORMATS = frozenset({"png", "svg"})
    PALETTE = (
        "#4C78A8", "#F58518", "#54A24B", "#E45756",
        "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D",
        "#BAB0AC", "#EECA3B",
    )

    @classmethod
    def _minimum_inferential_blocks(cls, algorithm_count: int, alpha: float) -> int:
        """Return a theoretical lower bound for a two-sided exact signed-rank test.

        This is only a screening floor (best-case no-tie bound), not a claim
        that this many benchmark problems are sufficient for adequate power.
        """
        pair_count = algorithm_count * (algorithm_count - 1) // 2
        return math.ceil(math.log2((2.0 * pair_count) / alpha))

    @classmethod
    def _plot_descriptive(
        cls,
        prepared: dict[str, Any],
        win_tie_loss: dict[str, Any],
        output_dir: str | Path,
        *,
        formats: tuple[str, ...],
        dpi: int,
        algorithm_ids: list[str],
        problem_ids: list[str],
        ranks: np.ndarray,
        alpha: float,
    ) -> dict[str, Any]:
        """Render a descriptive matrix without inferential p-values."""
        metadata = prepared.get("algorithms", {})
        names = {}
        average_ranks = {}
        for index, algorithm_id in enumerate(algorithm_ids):
            item = metadata.get(algorithm_id, {}) if isinstance(metadata, dict) else {}
            name = item.get("name", algorithm_id) if isinstance(item, dict) else algorithm_id
            names[algorithm_id] = name if isinstance(name, str) and name.strip() else algorithm_id
            average_ranks[algorithm_id] = float(ranks[:, index].mean())

        ordered_ids = sorted(
            algorithm_ids,
            key=lambda item: (average_ranks[item], names[item].casefold(), item),
        )
        wtl_items = win_tie_loss.get("comparisons")
        if not isinstance(wtl_items, dict):
            raise ValueError("Descriptive pairwise results must contain comparisons.")
        if win_tie_loss.get("unit") != "problem":
            raise ValueError("Descriptive win/tie/loss results must use problem as the unit.")
        expected_pairs = {
            f"{left}__vs__{right}"
            for index, left in enumerate(algorithm_ids)
            for right in algorithm_ids[index + 1:]
        }
        if set(wtl_items) != expected_pairs:
            raise ValueError("Descriptive pairwise results do not match the prepared algorithm pairs.")
        if win_tie_loss.get("comparison_count") != len(expected_pairs):
            raise ValueError("Descriptive comparison_count does not match the prepared algorithms.")

        pair_data = {}
        for left_index, left_id in enumerate(algorithm_ids):
            for right_id in algorithm_ids[left_index + 1:]:
                pair_id = f"{left_id}__vs__{right_id}"
                item = wtl_items.get(pair_id)
                if not isinstance(item, dict):
                    raise ValueError(f"Missing win/tie/loss data for {pair_id!r}.")
                counts = [item.get(key) for key in (
                    "algorithm_a_wins", "ties", "algorithm_b_wins"
                )]
                if any(
                    isinstance(value, bool) or not isinstance(value, int) or value < 0
                    for value in counts
                ):
                    raise ValueError(
                        f"Invalid win/tie/loss counts for {pair_id!r}; "
                        "counts must be non-negative integers."
                    )
                if sum(counts) != len(problem_ids):
                    raise ValueError(
                        f"Win/tie/loss counts do not match complete problems "
                        f"for {pair_id!r}."
                    )
                pair_data[pair_id] = {
                    "algorithm_a": left_id,
                    "algorithm_b": right_id,
                    "algorithm_a_wins": counts[0],
                    "ties": counts[1],
                    "algorithm_b_wins": counts[2],
                }

        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        count = len(ordered_ids)
        figure = Figure(
            figsize=(max(8.5, 1.75 * count + 3.0), max(6.5, 1.45 * count + 3.7)),
            constrained_layout=False,
        )
        axis = figure.subplots()
        axis.set_position([0.19, 0.19, 0.72, 0.62])
        axis.set_xlim(-0.5, count - 0.5)
        axis.set_ylim(count - 0.5, -0.5)
        axis.set_aspect("equal")
        axis.tick_params(axis="both", length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)

        from matplotlib import colormaps
        from matplotlib.patches import Patch, Rectangle

        cmap = colormaps["RdYlGn"]
        index_by_id = {algorithm_id: algorithm_ids.index(algorithm_id)
                       for algorithm_id in algorithm_ids}
        matrix = []
        for row_index, row_id in enumerate(ordered_ids):
            row_cells = []
            for column_index, column_id in enumerate(ordered_ids):
                if row_id == column_id:
                    cell = {
                        "row_algorithm_id": row_id,
                        "column_algorithm_id": column_id,
                        "kind": "diagonal",
                        "text": "—",
                    }
                    facecolor = "#E9ECEF"
                    text_color = "#495057"
                else:
                    first_id, second_id = (
                        (row_id, column_id)
                        if index_by_id[row_id] < index_by_id[column_id]
                        else (column_id, row_id)
                    )
                    pair_id = f"{first_id}__vs__{second_id}"
                    pair = pair_data[pair_id]
                    if row_id == pair["algorithm_a"]:
                        wins, ties, losses = (
                            pair["algorithm_a_wins"], pair["ties"],
                            pair["algorithm_b_wins"],
                        )
                    else:
                        wins, ties, losses = (
                            pair["algorithm_b_wins"], pair["ties"],
                            pair["algorithm_a_wins"],
                        )
                    score = (wins - losses) / max(1, len(problem_ids))
                    facecolor = cmap(0.5 + 0.5 * score)
                    text_color = "#202124"
                    if row_index < column_index:
                        row_values = ranks[:, index_by_id[row_id]]
                        column_values = ranks[:, index_by_id[column_id]]
                        median_difference = float(np.median(row_values - column_values))
                        cell = {
                            "row_algorithm_id": row_id,
                            "column_algorithm_id": column_id,
                            "kind": "median_rank_difference",
                            "median_rank_difference": median_difference,
                            "wins": wins,
                            "ties": ties,
                            "losses": losses,
                            "text": f"Median Δrank\n{median_difference:+.2f}",
                        }
                    else:
                        cell = {
                            "row_algorithm_id": row_id,
                            "column_algorithm_id": column_id,
                            "kind": "win_tie_loss",
                            "wins": wins,
                            "ties": ties,
                            "losses": losses,
                            "text": f"W–T–L\n{wins}–{ties}–{losses}",
                        }
                axis.add_patch(Rectangle(
                    (column_index - 0.47, row_index - 0.47),
                    0.94, 0.94, facecolor=facecolor,
                    edgecolor="white", linewidth=1.8,
                ))
                axis.text(
                    column_index, row_index, cell["text"],
                    ha="center", va="center", fontsize=9.5,
                    color=text_color, fontweight="normal",
                )
                row_cells.append(cell)
            matrix.append(row_cells)

        labels = [names[item] for item in ordered_ids]
        axis.set_xticks(range(count), labels=labels)
        axis.set_yticks(range(count), labels=labels)
        axis.xaxis.tick_top()
        axis.tick_params(axis="both", labelsize=10, pad=10)
        axis.set_title(
            "Descriptive Pairwise Algorithm Comparison",
            fontsize=14, fontweight="semibold", pad=28,
        )
        figure.legend(
            handles=[
                Patch(facecolor=cmap(0.12), label="Row loses more"),
                Patch(facecolor=cmap(0.50), label="Balanced"),
                Patch(facecolor=cmap(0.88), label="Row wins more"),
            ],
            loc="lower center", bbox_to_anchor=(0.5, 0.135),
            ncol=3, frameon=False, fontsize=8.5,
        )
        figure.text(
            0.5, 0.085,
            f"Upper: median rank difference (row − column)  ·  "
            f"Lower: row W–T–L against column  ·  "
            f"{len(problem_ids)} complete problems",
            ha="center", va="center", fontsize=8.8, color="#495057",
        )
        figure.text(
            0.5, 0.045,
            "Lower rank is better · Descriptive only; no significance test",
            ha="center", va="center", fontsize=8.5, color="#495057",
        )

        campaign_id = prepared.get("campaign_id", "campaign")
        safe_campaign = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in str(campaign_id)
        ).strip("_") or "campaign"
        files = []
        try:
            for output_format in formats:
                path = destination / f"pairwise_descriptive_{safe_campaign}.{output_format}"
                figure.savefig(path, format=output_format, dpi=dpi, bbox_inches="tight")
                files.append({
                    "format": output_format,
                    "path": str(path),
                    "algorithm_count": count,
                    "problem_count": len(problem_ids),
                })
        finally:
            figure.clear()

        return {
            "campaign_id": campaign_id,
            "mode": "descriptive",
            "statistical_unit": "problem",
            "algorithm_order": [
                {"algorithm_id": item, "algorithm_name": names[item],
                 "average_rank": average_ranks[item]}
                for item in ordered_ids
            ],
            "comparisons": list(pair_data.values()),
            "matrix": matrix,
            "files": files,
            "summary": {
                "algorithm_count": count,
                "complete_problem_count": len(problem_ids),
                "pairwise_comparison_count": len(pair_data),
                "file_count": len(files),
                "status": "available",
                "mode": "descriptive",
                "inferential_status": "suppressed_low_problem_count",
                "minimum_inferential_problem_count": cls._minimum_inferential_blocks(
                    count, alpha
                ),
            },
            "interpretation": (
                "Descriptive comparison only. The upper triangle reports the "
                "median per-problem rank difference (row minus column); the "
                "lower triangle reports row wins, ties, and losses. Cell color "
                "encodes the direction and balance of per-problem wins. No "
                "p-values or inferential claims are reported."
            ),
        }

    @classmethod
    def plot(
        cls,
        prepared: dict[str, Any],
        statistical_analysis: dict[str, Any],
        output_dir: str | Path,
        *,
        formats: Iterable[str] = ("svg", "png"),
        dpi: int = 300,
    ) -> dict[str, Any]:
        if isinstance(formats, str):
            raise TypeError("formats must be an iterable of format names.")
        try:
            output_formats = tuple(formats)
        except TypeError as exc:
            raise TypeError("formats must be an iterable of format names.") from exc
        if not output_formats or any(
            not isinstance(item, str) or item.lower() not in cls.SUPPORTED_FORMATS
            for item in output_formats
        ):
            raise ValueError("formats must contain only 'svg' and/or 'png'.")
        output_formats = tuple(item.lower() for item in output_formats)
        if len(set(output_formats)) != len(output_formats):
            raise ValueError("formats must not contain duplicates.")
        if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 1:
            raise ValueError("dpi must be a positive integer.")
        if not isinstance(statistical_analysis, dict):
            raise ValueError("statistical_analysis must be a dictionary.")

        algorithm_ids, problem_ids, ranks = StatisticalAnalyzer._validate_prepared(
            prepared,
            require_two_algorithms=True,
            require_one_problem=True,
        )
        win_tie_loss = statistical_analysis.get("pairwise_win_tie_loss")
        if not isinstance(win_tie_loss, dict) or win_tie_loss.get("status") != "available":
            raise ValueError("Available pairwise win/tie/loss results are required.")
        alpha_for_floor = statistical_analysis.get("alpha", 0.05)
        if (
            isinstance(alpha_for_floor, bool)
            or not isinstance(alpha_for_floor, Real)
            or not math.isfinite(float(alpha_for_floor))
            or not 0.0 < float(alpha_for_floor) < 1.0
        ):
            raise ValueError("Statistical-analysis alpha must be between 0 and 1.")
        alpha_for_floor = float(alpha_for_floor)
        minimum_blocks = cls._minimum_inferential_blocks(
            len(algorithm_ids), alpha_for_floor
        )
        if len(problem_ids) < minimum_blocks:
            return cls._plot_descriptive(
                prepared, win_tie_loss, output_dir,
                formats=output_formats, dpi=dpi,
                algorithm_ids=algorithm_ids,
                problem_ids=problem_ids,
                ranks=ranks,
                alpha=alpha_for_floor,
            )
        wilcoxon = statistical_analysis.get("wilcoxon")
        win_tie_loss = statistical_analysis.get("pairwise_win_tie_loss")
        if not isinstance(wilcoxon, dict) or wilcoxon.get("status") != "available":
            reason = (
                wilcoxon.get("reason", "Wilcoxon pairwise results are unavailable.")
                if isinstance(wilcoxon, dict)
                else "Wilcoxon pairwise results are missing."
            )
            raise ValueError(reason)
        if wilcoxon.get("test") != "wilcoxon_signed_rank":
            raise ValueError("Pairwise inference must use the Wilcoxon signed-rank test.")
        holm = wilcoxon.get("holm")
        if not isinstance(holm, dict) or holm.get("method") != "holm":
            raise ValueError("Wilcoxon results must include Holm correction metadata.")
        if not isinstance(win_tie_loss, dict) or win_tie_loss.get("status") != "available":
            raise ValueError("Available pairwise win/tie/loss results are required.")
        if wilcoxon.get("comparison_count") != len(algorithm_ids) * (len(algorithm_ids) - 1) // 2:
            raise ValueError("Wilcoxon comparison_count does not match the prepared algorithms.")
        if win_tie_loss.get("unit") != "problem":
            raise ValueError("Win/tie/loss results must use problem as the statistical unit.")
        if win_tie_loss.get("comparison_count") != wilcoxon.get("comparison_count"):
            raise ValueError("Wilcoxon and win/tie/loss comparison counts do not match.")

        alpha = wilcoxon.get("alpha")
        if (
            isinstance(alpha, bool) or not isinstance(alpha, Real)
            or not math.isfinite(float(alpha)) or not 0.0 < float(alpha) < 1.0
        ):
            raise ValueError("Wilcoxon alpha must be a finite number between 0 and 1.")
        alpha = float(alpha)

        p_comparisons = wilcoxon.get("comparisons")
        wtl_comparisons = win_tie_loss.get("comparisons")
        if not isinstance(p_comparisons, dict) or not isinstance(wtl_comparisons, dict):
            raise ValueError("Pairwise comparison results must be dictionaries.")

        expected_pair_ids = {
            f"{left}__vs__{right}"
            for index, left in enumerate(algorithm_ids)
            for right in algorithm_ids[index + 1:]
        }
        if set(p_comparisons) != expected_pair_ids or set(wtl_comparisons) != expected_pair_ids:
            raise ValueError("Pairwise results do not match the prepared algorithm pairs.")

        normalized = {}
        for pair_id in sorted(expected_pair_ids):
            p_item = p_comparisons[pair_id]
            w_item = wtl_comparisons[pair_id]
            if not isinstance(p_item, dict) or not isinstance(w_item, dict):
                raise ValueError(f"Invalid pairwise result for {pair_id!r}.")
            algorithm_a = p_item.get("algorithm_a")
            algorithm_b = p_item.get("algorithm_b")
            if (
                algorithm_a not in algorithm_ids or algorithm_b not in algorithm_ids
                or algorithm_a == algorithm_b
                or pair_id != f"{algorithm_a}__vs__{algorithm_b}"
                or w_item.get("algorithm_a") != algorithm_a
                or w_item.get("algorithm_b") != algorithm_b
            ):
                raise ValueError(f"Algorithm provenance mismatch for {pair_id!r}.")

            raw_p = p_item.get("p_value")
            if (
                isinstance(raw_p, bool) or not isinstance(raw_p, Real)
                or not math.isfinite(float(raw_p))
                or not 0.0 <= float(raw_p) <= 1.0
            ):
                raise ValueError(f"Invalid raw p-value for {pair_id!r}.")
            adjusted_p = p_item.get("holm_adjusted_p_value")
            if (
                isinstance(adjusted_p, bool) or not isinstance(adjusted_p, Real)
                or not math.isfinite(float(adjusted_p))
                or not 0.0 <= float(adjusted_p) <= 1.0
            ):
                raise ValueError(f"Invalid Holm-adjusted p-value for {pair_id!r}.")
            significant = p_item.get("significant_holm")
            if not isinstance(significant, bool):
                raise ValueError(f"Missing Holm significance decision for {pair_id!r}.")
            if significant != (float(adjusted_p) <= alpha):
                raise ValueError(f"Holm significance decision is inconsistent for {pair_id!r}.")

            counts = []
            for field in ("algorithm_a_wins", "ties", "algorithm_b_wins"):
                value = w_item.get(field)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"{field} must be a non-negative integer for {pair_id!r}.")
                counts.append(value)
            if w_item.get("problem_count") != len(problem_ids) or sum(counts) != len(problem_ids):
                raise ValueError(f"Win/tie/loss counts do not match complete problems for {pair_id!r}.")

            differences = (
                ranks[:, algorithm_ids.index(algorithm_a)]
                - ranks[:, algorithm_ids.index(algorithm_b)]
            )
            nonzero = np.abs(differences) > 1e-12
            if np.any(nonzero):
                signed_ranks = rankdata(np.abs(differences[nonzero]), method="average")
                nonzero_differences = differences[nonzero]
                a_rank_sum = float(signed_ranks[nonzero_differences < 0].sum())
                b_rank_sum = float(signed_ranks[nonzero_differences > 0].sum())
                rank_biserial = (
                    (a_rank_sum - b_rank_sum) / (a_rank_sum + b_rank_sum)
                    if a_rank_sum + b_rank_sum > 0 else 0.0
                )
            else:
                rank_biserial = 0.0

            normalized[pair_id] = {
                "algorithm_a": algorithm_a,
                "algorithm_b": algorithm_b,
                "raw_p_value": float(raw_p),
                "holm_adjusted_p_value": float(adjusted_p),
                "significant_holm": significant,
                "rank_biserial_effect": float(rank_biserial),
                "algorithm_a_wins": counts[0],
                "ties": counts[1],
                "algorithm_b_wins": counts[2],
                "problem_count": len(problem_ids),
            }

        metadata = prepared.get("algorithms", {})
        names = {}
        average_ranks = {}
        for index, algorithm_id in enumerate(algorithm_ids):
            item = metadata.get(algorithm_id, {}) if isinstance(metadata, dict) else {}
            name = item.get("name", algorithm_id) if isinstance(item, dict) else algorithm_id
            names[algorithm_id] = name if isinstance(name, str) and name.strip() else algorithm_id
            average_ranks[algorithm_id] = float(ranks[:, index].mean())
        ordered_ids = sorted(
            algorithm_ids,
            key=lambda item: (average_ranks[item], names[item].casefold(), item),
        )

        matrix = []
        for row_index, row_id in enumerate(ordered_ids):
            row_cells = []
            for column_index, column_id in enumerate(ordered_ids):
                if row_index == column_index:
                    row_cells.append({
                        "row_algorithm_id": row_id,
                        "column_algorithm_id": column_id,
                        "kind": "diagonal",
                        "text": "—",
                    })
                else:
                    pair_id = (
                        f"{row_id}__vs__{column_id}"
                        if algorithm_ids.index(row_id) < algorithm_ids.index(column_id)
                        else f"{column_id}__vs__{row_id}"
                    )
                    pair = normalized[pair_id]
                    row_effect = (
                        pair["rank_biserial_effect"]
                        if row_id == pair["algorithm_a"]
                        else -pair["rank_biserial_effect"]
                    )
                    if row_index < column_index:
                        row_cells.append({
                            "row_algorithm_id": row_id,
                            "column_algorithm_id": column_id,
                            "kind": "wilcoxon_holm",
                            "adjusted_p_value": pair["holm_adjusted_p_value"],
                            "rank_biserial_effect": row_effect,
                            "significant": pair["significant_holm"],
                            "text": (
                                f"p_adj = {pair['holm_adjusted_p_value']:.3f}\n"
                                f"r_rb = {row_effect:+.2f} · "
                                f"{'*' if pair['significant_holm'] else 'ns'}"
                            ),
                        })
                    else:
                        if row_id == pair["algorithm_a"]:
                            wins, ties, losses = (
                                pair["algorithm_a_wins"], pair["ties"],
                                pair["algorithm_b_wins"],
                            )
                        else:
                            wins, ties, losses = (
                                pair["algorithm_b_wins"], pair["ties"],
                                pair["algorithm_a_wins"],
                            )
                        row_cells.append({
                            "row_algorithm_id": row_id,
                            "column_algorithm_id": column_id,
                            "kind": "win_tie_loss",
                            "wins": wins,
                            "ties": ties,
                            "losses": losses,
                            "rank_biserial_effect": row_effect,
                            "text": f"W–T–L\n{wins}–{ties}–{losses}",
                        })
            matrix.append(row_cells)

        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        figure_size = (max(9.0, 1.9 * len(ordered_ids) + 3.2),
                       max(7.0, 1.5 * len(ordered_ids) + 3.8))
        figure = Figure(figsize=figure_size, constrained_layout=False)
        axis = figure.subplots()
        axis.set_position([0.19, 0.23, 0.72, 0.57])
        axis.set_xlim(-0.5, len(ordered_ids) - 0.5)
        axis.set_ylim(len(ordered_ids) - 0.5, -0.5)
        axis.set_aspect("equal")
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.tick_params(axis="both", length=0)

        from matplotlib import colormaps
        from matplotlib.patches import Patch, Rectangle

        effect_cmap = colormaps["RdYlGn"]
        for row_index, row in enumerate(matrix):
            for column_index, cell in enumerate(row):
                if cell["kind"] == "diagonal":
                    facecolor = "#E9ECEF"
                    text_color = "#495057"
                else:
                    effect = max(-1.0, min(1.0, cell["rank_biserial_effect"]))
                    facecolor = effect_cmap(0.5 + 0.5 * effect)
                    text_color = "#202124"
                axis.add_patch(Rectangle(
                    (column_index - 0.47, row_index - 0.47),
                    0.94, 0.94,
                    facecolor=facecolor,
                    edgecolor="white",
                    linewidth=1.5,
                ))
                axis.text(
                    column_index, row_index, cell["text"],
                    ha="center", va="center", fontsize=9.5,
                    color=text_color, fontweight="normal",
                )

        axis.set_xticks(
            range(len(ordered_ids)),
            labels=[names[item] for item in ordered_ids],
        )
        axis.set_yticks(
            range(len(ordered_ids)),
            labels=[names[item] for item in ordered_ids],
        )
        axis.xaxis.tick_top()
        axis.tick_params(axis="both", length=0, pad=10, labelsize=9)
        axis.set_title(
            "Inferential Pairwise Algorithm Comparison",
            fontsize=14,
            fontweight="semibold",
            pad=28,
        )
        figure.legend(
            handles=[
                Patch(facecolor=effect_cmap(0.12), label="Column advantage"),
                Patch(facecolor=effect_cmap(0.50), label="No directional effect"),
                Patch(facecolor=effect_cmap(0.88), label="Row advantage"),
            ],
            loc="lower center", bbox_to_anchor=(0.5, 0.18),
            ncol=3, frameon=False, fontsize=8.5,
        )
        figure.text(
            0.5, 0.135,
            f"Wilcoxon signed-rank on per-problem ranks · Holm correction · "
            f"{len(problem_ids)} complete problems · α = {alpha:.2f}",
            ha="center", va="center", fontsize=9, color="#495057",
        )
        figure.text(
            0.5, 0.085,
            "Upper triangle: Holm-adjusted p-value and paired rank-biserial effect size (r_rb)",
            ha="center", va="center", fontsize=8.5, color="#495057",
        )
        figure.text(
            0.5, 0.045,
            "Lower triangle: row W–T–L against column · Green = row advantage, red = column advantage · "
            "W–T–L is descriptive, not a significance test",
            ha="center", va="center", fontsize=8.2, color="#495057",
        )

        campaign_id = prepared.get("campaign_id", "campaign")
        safe_campaign = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in str(campaign_id)
        ).strip("_") or "campaign"
        files = []
        try:
            for output_format in output_formats:
                path = destination / f"pairwise_statistical_comparison_{safe_campaign}.{output_format}"
                figure.savefig(path, format=output_format, dpi=dpi, bbox_inches="tight")
                files.append({
                    "format": output_format,
                    "path": str(path),
                    "algorithm_count": len(ordered_ids),
                    "problem_count": len(problem_ids),
                })
        finally:
            figure.clear()

        return {
            "campaign_id": campaign_id,
            "mode": "inferential",
            "alpha": alpha,
            "test": "wilcoxon_signed_rank",
            "multiple_comparison_correction": "holm",
            "statistical_unit": "problem",
            "algorithm_order": [
                {
                    "algorithm_id": item,
                    "algorithm_name": names[item],
                    "average_rank": average_ranks[item],
                }
                for item in ordered_ids
            ],
            "comparisons": list(normalized.values()),
            "matrix": matrix,
            "files": files,
            "summary": {
                "algorithm_count": len(ordered_ids),
                "complete_problem_count": len(problem_ids),
                "pairwise_comparison_count": len(normalized),
                "mode": "inferential",
                "effect_size": "paired_rank_biserial",
                "minimum_inferential_problem_count": cls._minimum_inferential_blocks(
                    len(ordered_ids), alpha
                ),
                "holm_significant_pair_count": sum(
                    item["significant_holm"] for item in normalized.values()
                ),
                "file_count": len(files),
                "status": "available",
            },
            "interpretation": (
                "The upper triangle reports Holm-adjusted p-values and paired "
                "rank-biserial effect sizes computed from per-problem rank differences. "
                "Positive r_rb favors the row algorithm; negative r_rb favors the "
                "column algorithm. Cell color encodes effect direction and magnitude. "
                "The lower triangle reports descriptive wins, ties, and losses; "
                "W/T/L counts do not establish statistical significance."
            ),
        }
