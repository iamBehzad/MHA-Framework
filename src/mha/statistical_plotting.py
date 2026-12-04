"""Statistical visualization components."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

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
