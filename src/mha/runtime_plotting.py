"""Runtime comparison plots for optimization campaigns."""

from __future__ import annotations

import hashlib
import math
from numbers import Real
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from matplotlib.figure import Figure


class RuntimeComparisonPlotter:
    """Render per-problem runtime comparisons using median and IQR."""

    SUPPORTED_FORMATS = frozenset({"png", "svg"})
    PALETTE = (
        "#4C78A8", "#F58518", "#54A24B", "#E45756",
        "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D",
        "#BAB0AC", "#EECA3B",
    )
    DEFAULT_PROBLEMS_PER_PAGE = 6

    @staticmethod
    def _safe_campaign_name(campaign_id: str) -> str:
        readable = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in campaign_id
        ).strip("_") or "campaign"
        digest = hashlib.sha256(
            campaign_id.encode("utf-8")
        ).hexdigest()[:8]
        return f"{readable[:48]}_{digest}"

    @staticmethod
    def _require_non_empty_string(value: Any, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string.")
        return value

    @classmethod
    def _prepare_panels(
        cls,
        runtime_data: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
        records = runtime_data.get("records")
        if not isinstance(records, list):
            raise ValueError("runtime_data.records must be a list.")

        panels: dict[tuple[str, str, str], dict[str, Any]] = {}
        algorithm_names: dict[str, str] = {}

        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(
                    f"Runtime record at index {index} must be a dictionary."
                )

            algorithm_id = cls._require_non_empty_string(
                record.get("algorithm_id"),
                f"records[{index}].algorithm_id",
            )
            problem_id = cls._require_non_empty_string(
                record.get("problem_id"),
                f"records[{index}].problem_id",
            )
            protocol_id = cls._require_non_empty_string(
                record.get("protocol_id"),
                f"records[{index}].protocol_id",
            )
            execution_mode = cls._require_non_empty_string(
                record.get("execution_mode"),
                f"records[{index}].execution_mode",
            )

            algorithm = record.get("algorithm")
            problem = record.get("problem")
            if not isinstance(algorithm, dict) or not isinstance(problem, dict):
                raise ValueError(
                    f"Runtime record at index {index} has invalid metadata."
                )

            algorithm_name = algorithm.get("name", algorithm_id)
            if not isinstance(algorithm_name, str) or not algorithm_name.strip():
                algorithm_name = algorithm_id
            previous_name = algorithm_names.get(algorithm_id)
            if previous_name is not None and previous_name != algorithm_name:
                raise ValueError(
                    "An algorithm_id cannot map to multiple display names."
                )
            algorithm_names[algorithm_id] = algorithm_name

            values = record.get("values")
            if not isinstance(values, list) or not values:
                raise ValueError(
                    f"Runtime record at index {index} must contain values."
                )

            normalized_values = []
            for value_index, value in enumerate(values):
                if (
                    isinstance(value, bool)
                    or not isinstance(value, Real)
                    or not math.isfinite(float(value))
                    or float(value) < 0.0
                ):
                    raise ValueError(
                        f"Runtime value {value_index} in record {index} "
                        "must be finite and non-negative."
                    )
                normalized_values.append(float(value))

            key = (problem_id, protocol_id, execution_mode)
            panel = panels.get(key)
            if panel is None:
                panel = {
                    "problem_id": problem_id,
                    "problem": problem,
                    "protocol_id": protocol_id,
                    "execution_mode": execution_mode,
                    "groups": {},
                }
                panels[key] = panel

            if algorithm_id in panel["groups"]:
                raise ValueError(
                    "Duplicate algorithm/problem/protocol/mode runtime group."
                )

            panel["groups"][algorithm_id] = normalized_values

        eligible_panels = []
        skipped_panels = []
        for panel in panels.values():
            if len(panel["groups"]) < 2:
                skipped_panels.append({
                    "problem_id": panel["problem_id"],
                    "problem_name": panel["problem"].get(
                        "name", panel["problem_id"]
                    ),
                    "execution_mode": panel["execution_mode"],
                    "algorithm_count": len(panel["groups"]),
                    "reason": (
                        "At least two algorithms with matching problem, "
                        "protocol, and execution mode are required."
                    ),
                })
                continue
            eligible_panels.append(panel)

        eligible_panels.sort(
            key=lambda item: (
                str(item["problem"].get("name", item["problem_id"])).casefold(),
                item["execution_mode"],
                item["protocol_id"],
            )
        )
        return eligible_panels, skipped_panels, algorithm_names

    @classmethod
    def _render_panel(
        cls,
        axis: Any,
        panel: dict[str, Any],
        *,
        algorithm_names: dict[str, str],
        global_algorithm_ids: list[str],
    ) -> list[dict[str, Any]]:
        groups = panel["groups"]
        algorithm_ids = [
            item for item in global_algorithm_ids if item in groups
        ]
        positions = np.arange(len(algorithm_ids), dtype=float)

        medians = []
        lower_errors = []
        upper_errors = []
        summaries = []

        for algorithm_id in algorithm_ids:
            values = np.asarray(groups[algorithm_id], dtype=float)
            q1, median, q3 = np.percentile(
                values, [25, 50, 75], method="linear"
            )
            medians.append(float(median))
            lower_errors.append(float(median - q1))
            upper_errors.append(float(q3 - median))
            summaries.append({
                "algorithm_id": algorithm_id,
                "algorithm_name": algorithm_names[algorithm_id],
                "problem_id": panel["problem_id"],
                "problem_name": panel["problem"].get(
                    "name", panel["problem_id"]
                ),
                "protocol_id": panel["protocol_id"],
                "execution_mode": panel["execution_mode"],
                "trial_count": int(values.size),
                "minimum": float(values.min()),
                "q1": float(q1),
                "median": float(median),
                "q3": float(q3),
                "maximum": float(values.max()),
                "mean": float(values.mean()),
                "iqr": float(q3 - q1),
            })

        colors = [
            cls.PALETTE[global_algorithm_ids.index(item) % len(cls.PALETTE)]
            for item in algorithm_ids
        ]
        bars = axis.bar(
            positions,
            medians,
            width=0.58,
            color=colors,
            edgecolor="white",
            linewidth=0.7,
            yerr=np.asarray([lower_errors, upper_errors]),
            capsize=4,
            error_kw={"elinewidth": 1.2, "capthick": 1.2},
        )

        labels = [
            f"{algorithm_names[item]}\n(n={len(groups[item])})"
            for item in algorithm_ids
        ]
        axis.set_xticks(positions, labels=labels)
        axis.set_xlabel("Algorithm")
        axis.set_ylabel("Trial runtime (seconds)")
        problem = panel["problem"]
        objective = problem.get("objective")
        dimension = problem.get("dimension")
        problem_label = (
            f"{objective} ({dimension}D)"
            if isinstance(objective, str) and objective.strip()
            and isinstance(dimension, int) and not isinstance(dimension, bool)
            else str(problem.get("name", panel["problem_id"]))
        )
        axis.set_title(
            f"{problem_label}\nExecution mode: {panel['execution_mode']}"
        )
        axis.grid(axis="y", alpha=0.25, linestyle="--")
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", labelrotation=12)

        maximum = max(
            (item["q3"] for item in summaries),
            default=0.0,
        )
        axis.set_ylim(
            0.0,
            maximum * 1.28 if maximum > 0.0 else 1.0,
        )

        for bar, value in zip(bars, medians):
            axis.annotate(
                f"{value:.3g}",
                (bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        return summaries

    @classmethod
    def plot(
        cls,
        runtime_data: dict[str, Any],
        output_dir: str | Path,
        *,
        formats: Iterable[str] = ("svg", "png"),
        dpi: int = 300,
        problems_per_page: int = DEFAULT_PROBLEMS_PER_PAGE,
    ) -> dict[str, Any]:
        if not isinstance(runtime_data, dict):
            raise TypeError("runtime_data must be a dictionary.")

        campaign_id = runtime_data.get("campaign_id")
        if not isinstance(campaign_id, str) or not campaign_id.strip():
            raise ValueError(
                "runtime_data.campaign_id must be a non-empty string."
            )

        if isinstance(formats, str):
            raise TypeError("formats must be an iterable of format names.")
        try:
            output_formats = tuple(formats)
        except TypeError as exc:
            raise TypeError(
                "formats must be an iterable of format names."
            ) from exc
        if not output_formats or any(
            not isinstance(item, str)
            or item.lower() not in cls.SUPPORTED_FORMATS
            for item in output_formats
        ):
            raise ValueError(
                "formats must contain only 'svg' and/or 'png'."
            )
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
            raise ValueError(
                "problems_per_page must be a positive integer."
            )

        panels, skipped_panels, algorithm_names = cls._prepare_panels(
            runtime_data
        )
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)

        algorithm_ids = sorted(
            algorithm_names,
            key=lambda item: (algorithm_names[item].casefold(), item),
        )
        safe_campaign = cls._safe_campaign_name(campaign_id)
        files = []
        panel_summaries = []
        page_count = (
            math.ceil(len(panels) / problems_per_page) if panels else 0
        )

        for page_index in range(page_count):
            page_panels = panels[
                page_index * problems_per_page:
                (page_index + 1) * problems_per_page
            ]
            ncols = min(3, len(page_panels))
            nrows = int(math.ceil(len(page_panels) / ncols))
            figure = Figure(
                figsize=(5.4 * ncols, 4.8 * nrows),
                constrained_layout=True,
            )
            axes = figure.subplots(nrows, ncols, squeeze=False)
            try:
                for panel_index, panel in enumerate(page_panels):
                    axis = axes[panel_index // ncols][panel_index % ncols]
                    panel_summaries.extend(cls._render_panel(
                        axis,
                        panel,
                        algorithm_names=algorithm_names,
                        global_algorithm_ids=algorithm_ids,
                    ))

                for unused_index in range(
                    len(page_panels), nrows * ncols
                ):
                    axes[unused_index // ncols][unused_index % ncols].set_visible(
                        False
                    )

                page_label = (
                    f"Page {page_index + 1} of {page_count}\n"
                    if page_count > 1 else ""
                )
                figure.suptitle(
                    f"Runtime Comparison Across Algorithms\n"
                    f"{page_label}"
                    f"Median runtime with interquartile range (IQR) · "
                    f"successful Trials only",
                    fontsize=12,
                )

                suffix = (
                    f"_page_{page_index + 1:02d}"
                    if page_count > 1 else ""
                )
                for output_format in output_formats:
                    path = destination / (
                        f"runtime_comparison_{safe_campaign}"
                        f"{suffix}.{output_format}"
                    )
                    figure.savefig(
                        path,
                        format=output_format,
                        dpi=dpi,
                        bbox_inches="tight",
                    )
                    files.append({
                        "format": output_format,
                        "path": str(path),
                        "page": page_index + 1,
                        "panel_count": len(page_panels),
                    })
            finally:
                figure.clear()

        return {
            "campaign_id": campaign_id,
            "files": files,
            "panel_summaries": panel_summaries,
            "skipped_panels": skipped_panels,
            "summary": {
                "algorithm_count": len(algorithm_ids),
                "problem_count": len({
                    item["problem_id"] for item in panels
                }),
                "panel_count": len(panels),
                "page_count": page_count,
                "included_trial_count": sum(
                    item["trial_count"] for item in panel_summaries
                ),
                "skipped_panel_count": len(skipped_panels),
                "file_count": len(files),
            },
            "interpretation": (
                "Descriptive runtime comparison. Bars show median Trial "
                "runtime and error bars show the first-to-third quartile "
                "range. Runtime comparisons are restricted to matching "
                "problem, experiment protocol, and execution mode."
            ),
        }


    @classmethod
    def _save_figure(
        cls, figure: Figure, destination: Path, stem: str,
        formats: tuple[str, ...], dpi: int, files: list[dict[str, Any]],
        chart_type: str, metadata: dict[str, Any],
    ) -> None:
        destination.mkdir(parents=True, exist_ok=True)
        for output_format in formats:
            path = destination / f"{stem}.{output_format}"
            figure.savefig(path, format=output_format, dpi=dpi, bbox_inches="tight")
            files.append({
                "type": chart_type, "format": output_format,
                "path": str(path), **metadata,
            })

    @classmethod
    def _bar_chart(
        cls, *, title: str, labels: list[str], values: list[float],
        lower: list[float], upper: list[float], colors: list[str],
        ylabel: str = "Trial runtime (seconds)",
    ) -> Figure:
        figure = Figure(figsize=(max(8.0, len(labels) * 1.15), 5.2),
                        constrained_layout=True)
        axis = figure.subplots()
        positions = np.arange(len(labels), dtype=float)
        bars = axis.bar(
            positions, values, color=colors, width=0.62,
            edgecolor="white", linewidth=0.7,
            yerr=np.asarray([lower, upper]), capsize=4,
            error_kw={"elinewidth": 1.2, "capthick": 1.2},
        )
        axis.set_xticks(positions, labels=labels)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25, linestyle="--")
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", labelrotation=12)
        top = max((v + e for v, e in zip(values, upper)), default=0.0)
        axis.set_ylim(0.0, top * 1.25 if top > 0 else 1.0)
        for bar, value in zip(bars, values):
            axis.annotate(
                f"{value:.3g}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 5), textcoords="offset points",
                ha="center", va="bottom", fontsize=8,
            )
        return figure

    @classmethod
    def plot_suite(
        cls, runtime_data: dict[str, Any], output_dir: str | Path, *,
        formats: Iterable[str] = ("svg", "png"), dpi: int = 300,
    ) -> dict[str, Any]:
        """Create per-problem, pooled-benchmark, grouped, and per-algorithm charts."""
        if not isinstance(runtime_data, dict):
            raise TypeError("runtime_data must be a dictionary.")
        campaign_id = runtime_data.get("campaign_id")
        if not isinstance(campaign_id, str) or not campaign_id.strip():
            raise ValueError("runtime_data.campaign_id must be a non-empty string.")
        if isinstance(formats, str):
            raise TypeError("formats must be an iterable of format names.")
        output_formats = tuple(formats)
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

        panels, skipped, names = cls._prepare_panels(runtime_data)
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        safe = cls._safe_campaign_name(campaign_id)
        algorithm_ids = sorted(names, key=lambda x: (names[x].casefold(), x))
        colors = {
            algorithm_id: cls.PALETTE[index % len(cls.PALETTE)]
            for index, algorithm_id in enumerate(algorithm_ids)
        }
        files: list[dict[str, Any]] = []
        panel_summaries: list[dict[str, Any]] = []
        aggregate_summaries: list[dict[str, Any]] = []
        algorithm_chart_count = 0

        # One standalone chart per eligible benchmark/protocol/mode panel.
        for panel in panels:
            summaries = []
            ids = [a for a in algorithm_ids if a in panel["groups"]]
            for aid in ids:
                vals = np.asarray(panel["groups"][aid], dtype=float)
                q1, med, q3 = np.percentile(vals, [25, 50, 75], method="linear")
                summaries.append({
                    "algorithm_id": aid, "algorithm_name": names[aid],
                    "problem_id": panel["problem_id"],
                    "problem_name": panel["problem"].get("name", panel["problem_id"]),
                    "protocol_id": panel["protocol_id"],
                    "execution_mode": panel["execution_mode"],
                    "trial_count": int(vals.size), "minimum": float(vals.min()),
                    "q1": float(q1), "median": float(med), "q3": float(q3),
                    "maximum": float(vals.max()), "mean": float(vals.mean()),
                    "iqr": float(q3 - q1),
                })
            panel_summaries.extend(summaries)
            problem_name = str(panel["problem"].get("name", panel["problem_id"]))
            fig = cls._bar_chart(
                title=f"{problem_name} — Runtime by Algorithm\n"
                      f"Median and IQR · {panel['execution_mode']}",
                labels=[f"{names[a]} (n={len(panel['groups'][a])})" for a in ids],
                values=[s["median"] for s in summaries],
                lower=[s["median"] - s["q1"] for s in summaries],
                upper=[s["q3"] - s["median"] for s in summaries],
                colors=[colors[a] for a in ids],
            )
            stem = f"runtime_by_benchmark_{safe}_{hashlib.sha256(panel['problem_id'].encode()).hexdigest()[:8]}"
            try:
                cls._save_figure(fig, destination / "by_benchmark", stem,
                                 output_formats, dpi, files, "by_benchmark",
                                 {"problem_id": panel["problem_id"],
                                  "protocol_id": panel["protocol_id"],
                                  "execution_mode": panel["execution_mode"]})
            finally:
                fig.clear()

        # Keep distinct protocols and execution modes in separate aggregates.
        strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for panel in panels:
            strata.setdefault((panel["protocol_id"], panel["execution_mode"]), []).append(panel)

        for (protocol_id, mode), stratum in strata.items():
            # Grouped bars: benchmarks on x-axis, algorithms adjacent per benchmark.
            stratum_problems = sorted(
                stratum, key=lambda p: str(p["problem"].get("name", p["problem_id"])).casefold()
            )
            present_ids = [a for a in algorithm_ids if any(a in p["groups"] for p in stratum_problems)]
            fig = Figure(figsize=(max(9.0, len(stratum_problems) * 2.4), 5.6),
                         constrained_layout=True)
            axis = fig.subplots()
            x = np.arange(len(stratum_problems), dtype=float)
            width = 0.8 / max(1, len(present_ids))
            for ai, aid in enumerate(present_ids):
                positions = x - 0.4 + width * (ai + 0.5)
                vals, lows, highs = [], [], []
                for panel in stratum_problems:
                    if aid in panel["groups"]:
                        arr = np.asarray(panel["groups"][aid], dtype=float)
                        q1, med, q3 = np.percentile(arr, [25, 50, 75], method="linear")
                        vals.append(float(med)); lows.append(float(med-q1)); highs.append(float(q3-med))
                    else:
                        vals.append(float("nan")); lows.append(float("nan")); highs.append(float("nan"))
                axis.bar(positions, vals, width=width, color=colors[aid],
                         label=names[aid], yerr=np.asarray([lows, highs]),
                         capsize=3, edgecolor="white", linewidth=0.5)
            axis.set_xticks(x, labels=[
                str(p["problem"].get("name", p["problem_id"])) for p in stratum_problems
            ])
            axis.set_ylabel("Median Trial runtime (seconds)")
            axis.set_title(f"Runtime by Benchmark and Algorithm\nMedian and IQR · {mode}")
            axis.grid(axis="y", alpha=0.25, linestyle="--"); axis.set_axisbelow(True)
            axis.legend(title="Algorithm", frameon=False)
            try:
                cls._save_figure(fig, destination / "all_algorithms_by_benchmark",
                                 f"runtime_grouped_benchmarks_{safe}_{hashlib.sha256((protocol_id+mode).encode()).hexdigest()[:8]}",
                                 output_formats, dpi, files, "grouped_benchmarks",
                                 {"protocol_id": protocol_id, "execution_mode": mode})
            finally:
                fig.clear()

            # Overall mean: equal weight per benchmark, restricted to common complete set.
            if stratum_problems:
                common = set.intersection(*(set(p["groups"]) for p in stratum_problems))
            else:
                common = set()
            common_ids = [a for a in algorithm_ids if a in common]
            if len(common_ids) >= 2 and len(stratum_problems) >= 1:
                mean_values, std_values = [], []
                for aid in common_ids:
                    per_problem_means = [
                        float(np.mean(p["groups"][aid])) for p in stratum_problems
                    ]
                    mean_values.append(float(np.mean(per_problem_means)))
                    std_values.append(float(np.std(per_problem_means, ddof=1))
                                      if len(per_problem_means) > 1 else 0.0)
                    aggregate_summaries.append({
                        "algorithm_id": aid, "algorithm_name": names[aid],
                        "protocol_id": protocol_id, "execution_mode": mode,
                        "benchmark_count": len(stratum_problems),
                        "benchmark_ids": [p["problem_id"] for p in stratum_problems],
                        "equal_weight_mean_runtime_seconds": mean_values[-1],
                        "between_benchmark_std_seconds": std_values[-1],
                    })
                fig = cls._bar_chart(
                    title=f"Mean Runtime Across Benchmarks\n"
                          f"Equal-weight mean of benchmark means · {mode}",
                    labels=[names[a] for a in common_ids],
                    values=mean_values,
                    lower=[min(std, mean) for mean, std in zip(mean_values, std_values)],
                    upper=std_values,
                    colors=[colors[a] for a in common_ids],
                    ylabel="Mean runtime (seconds)",
                )
                try:
                    cls._save_figure(fig, destination / "overall_mean",
                                     f"runtime_overall_mean_{safe}_{hashlib.sha256((protocol_id+mode).encode()).hexdigest()[:8]}",
                                     output_formats, dpi, files, "overall_mean",
                                     {"protocol_id": protocol_id, "execution_mode": mode,
                                      "benchmark_count": len(stratum_problems),
                                      "aggregation": "equal_weight_mean_of_problem_means"})
                finally:
                    fig.clear()

            # One standalone benchmark profile per algorithm.
            for aid in present_ids:
                available = [p for p in stratum_problems if aid in p["groups"]]
                if not available:
                    continue
                medians, lows, highs, labels = [], [], [], []
                for panel in available:
                    arr = np.asarray(panel["groups"][aid], dtype=float)
                    q1, med, q3 = np.percentile(arr, [25, 50, 75], method="linear")
                    medians.append(float(med)); lows.append(float(med-q1)); highs.append(float(q3-med))
                    labels.append(str(panel["problem"].get("name", panel["problem_id"])))
                fig = cls._bar_chart(
                    title=f"{names[aid]} — Runtime Across Benchmarks\nMedian and IQR · {mode}",
                    labels=labels, values=medians, lower=lows, upper=highs,
                    colors=[colors[aid]] * len(labels),
                )
                try:
                    cls._save_figure(fig, destination / "by_algorithm",
                                     f"runtime_by_algorithm_{safe}_{hashlib.sha256(aid.encode()).hexdigest()[:8]}_{hashlib.sha256((protocol_id+mode).encode()).hexdigest()[:6]}",
                                     output_formats, dpi, files, "by_algorithm",
                                     {"algorithm_id": aid, "protocol_id": protocol_id,
                                      "execution_mode": mode, "benchmark_count": len(available)})
                    algorithm_chart_count += 1
                finally:
                    fig.clear()

        counts = {kind: sum(item["type"] == kind for item in files) // len(output_formats)
                  for kind in {item["type"] for item in files}}
        return {
            "campaign_id": campaign_id, "files": files,
            "panel_summaries": panel_summaries,
            "aggregate_summaries": aggregate_summaries,
            "skipped_panels": skipped,
            "summary": {
                "algorithm_count": len(algorithm_ids),
                "problem_count": len({p["problem_id"] for p in panels}),
                "panel_count": len(panels),
                "page_count": len(panels),
                "by_benchmark_chart_count": counts.get("by_benchmark", 0),
                "grouped_benchmark_chart_count": counts.get("grouped_benchmarks", 0),
                "overall_mean_chart_count": counts.get("overall_mean", 0),
                "by_algorithm_chart_count": algorithm_chart_count,
                "chart_count": sum(counts.values()),
                "included_trial_count": sum(x["trial_count"] for x in panel_summaries),
                "skipped_panel_count": len(skipped), "file_count": len(files),
            },
            "interpretation": (
                "Standalone per-benchmark charts show median and IQR. Grouped benchmark "
                "charts show median and IQR. Overall means are equal-weight averages "
                "of per-benchmark arithmetic means over the common complete benchmark "
                "set; error bars show between-benchmark standard deviation. Protocols "
                "and execution modes are never pooled."
            ),
        }
