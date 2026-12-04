"""Matplotlib visualization for FE-based convergence analysis."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

from matplotlib.figure import Figure


class ConvergencePlotter:
    """Render algorithm-comparison convergence plots from analyzer output.

    This class is a presentation layer. It does not reload raw Trials,
    recompute convergence statistics, or extend curves beyond common FE
    support established by :class:`ConvergenceAnalyzer`.
    """

    SUPPORTED_FORMATS = frozenset({"png", "svg"})

    @staticmethod
    def _canonical(value: Any) -> str:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    @staticmethod
    def _slug(value: str) -> str:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
        slug = slug.strip("._-")
        return slug[:64] or "unnamed"

    @classmethod
    def _validate_formats(cls, formats: Iterable[str]) -> tuple[str, ...]:
        if isinstance(formats, str):
            raise TypeError("formats must be an iterable of format names, not a string.")

        try:
            normalized = tuple(formats)
        except TypeError as exc:
            raise TypeError("formats must be an iterable of format names.") from exc

        if not normalized:
            raise ValueError("At least one output format must be requested.")

        if any(not isinstance(item, str) for item in normalized):
            raise TypeError("Every output format must be a string.")

        normalized = tuple(item.lower().lstrip(".") for item in normalized)

        if len(set(normalized)) != len(normalized):
            raise ValueError("Output formats must not contain duplicates.")

        unsupported = set(normalized) - cls.SUPPORTED_FORMATS
        if unsupported:
            raise ValueError(
                f"Unsupported output formats: {sorted(unsupported)}. "
                f"Supported formats: {sorted(cls.SUPPORTED_FORMATS)}."
            )

        return normalized

    @classmethod
    def _comparison_groups(
        cls,
        convergence: dict[str, Any],
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        if not isinstance(convergence, dict):
            raise TypeError("convergence must be a dictionary.")

        campaign_id = convergence.get("campaign_id")
        if not isinstance(campaign_id, str) or not campaign_id.strip():
            raise ValueError("convergence.campaign_id must be a non-empty string.")

        records = convergence.get("records")
        if not isinstance(records, list):
            raise ValueError("convergence.records must be a list.")

        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"Convergence record {index} must be a dictionary.")

            problem_id = record.get("problem_id")
            problem = record.get("problem")
            protocol = record.get("protocol")
            algorithm = record.get("algorithm")
            if not isinstance(problem_id, str) or not problem_id:
                raise ValueError(f"Convergence record {index} has no problem_id.")
            if not isinstance(problem, dict) or not isinstance(problem.get("name"), str):
                raise ValueError(f"Convergence record {index} has invalid problem metadata.")
            if not isinstance(protocol, dict):
                raise ValueError(f"Convergence record {index} has invalid protocol.")
            if not isinstance(algorithm, dict) or not isinstance(algorithm.get("name"), str):
                raise ValueError(f"Convergence record {index} has invalid algorithm metadata.")

            key = (problem_id, cls._canonical(protocol))
            grouped.setdefault(key, []).append(record)

        eligible: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []

        for (problem_id, protocol_id), group_records in grouped.items():
            names = [record["algorithm"]["name"] for record in group_records]
            if len(group_records) < 2:
                skipped.append({
                    "problem_id": problem_id,
                    "problem": group_records[0]["problem"]["name"],
                    "reason": "Fewer than two algorithms share the same problem and protocol.",
                })
                continue

            if len(set(names)) != len(names):
                skipped.append({
                    "problem_id": problem_id,
                    "problem": group_records[0]["problem"]["name"],
                    "reason": "Duplicate algorithm records prevent an unambiguous comparison.",
                })
                continue

            directions = {record.get("minmax") for record in group_records}
            if len(directions) != 1 or next(iter(directions)) not in {"min", "max"}:
                skipped.append({
                    "problem_id": problem_id,
                    "problem": group_records[0]["problem"]["name"],
                    "reason": "Optimization directions do not match.",
                })
                continue

            eligible.append({
                "problem_id": problem_id,
                "protocol_id": protocol_id,
                "problem": group_records[0]["problem"],
                "minmax": next(iter(directions)),
                "records": sorted(group_records, key=lambda item: item["algorithm"]["name"]),
            })

        eligible.sort(key=lambda item: (item["problem_id"], item["protocol_id"]))
        return campaign_id, eligible, skipped

    @staticmethod
    def _validated_series(record: dict[str, Any], common_max_fe: int):
        summary = record.get("summary")
        if not isinstance(summary, list) or not summary:
            raise ValueError("Convergence record has no summary points.")

        by_fe: dict[int, dict[str, Any]] = {}
        for point in summary:
            if not isinstance(point, dict):
                raise ValueError("Convergence summary points must be dictionaries.")
            fe = point.get("fe")
            mean = point.get("mean")
            if isinstance(fe, bool) or not isinstance(fe, int) or fe < 1:
                raise ValueError("Convergence summary FE values must be positive integers.")
            if (
                isinstance(mean, bool)
                or not isinstance(mean, (int, float))
                or not math.isfinite(float(mean))
            ):
                raise ValueError("Convergence means must be finite numbers.")
            if fe in by_fe:
                raise ValueError(f"Duplicate convergence summary FE value: {fe}.")
            by_fe[fe] = point

        required_fes = range(1, common_max_fe + 1)
        if any(fe not in by_fe for fe in required_fes):
            raise ValueError("Convergence summary does not cover the common FE range.")

        x_values = list(required_fes)
        means = [float(by_fe[fe]["mean"]) for fe in x_values]
        deviations: list[float | None] = []

        for fe in x_values:
            std = by_fe[fe].get("standard_deviation")
            if std is None:
                deviations.append(None)
            elif (
                isinstance(std, bool)
                or not isinstance(std, (int, float))
                or not math.isfinite(float(std))
                or float(std) < 0
            ):
                raise ValueError("Standard deviations must be finite non-negative numbers or None.")
            else:
                deviations.append(float(std))

        return x_values, means, deviations

    @classmethod
    def plot_campaign(
        cls,
        convergence: dict[str, Any],
        output_dir: str | Path,
        *,
        formats: Iterable[str] = ("svg", "png"),
        show_std: bool = True,
        dpi: int = 300,
        y_scale: str = "linear",
    ) -> dict[str, Any]:
        """Create one comparative plot per compatible problem/protocol group.

        The shaded region, when available, is mean ± sample standard deviation
        across Trials. It is not a confidence interval.
        """
        if not isinstance(show_std, bool):
            raise TypeError("show_std must be a boolean.")
        if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 1:
            raise ValueError("dpi must be a positive integer.")
        if y_scale not in {"linear", "log"}:
            raise ValueError("y_scale must be either 'linear' or 'log'.")

        output_formats = cls._validate_formats(formats)
        campaign_id, groups, skipped = cls._comparison_groups(convergence)
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)

        files: list[dict[str, Any]] = []
        plot_warnings: list[dict[str, Any]] = []
        rendered_group_count = 0
        for group in groups:
            records = group["records"]
            common_max_fe = min(
                record.get("common_max_fe", 0)
                for record in records
            )
            if (
                isinstance(common_max_fe, bool)
                or not isinstance(common_max_fe, int)
                or common_max_fe < 1
            ):
                skipped.append({
                    "problem_id": group["problem_id"],
                    "problem": group["problem"]["name"],
                    "reason": "No valid common FE range is available.",
                })
                continue

            series_by_algorithm = []
            invalid_log_series = []
            for record in records:
                x_values, means, deviations = cls._validated_series(
                    record,
                    common_max_fe,
                )
                name = record["algorithm"]["name"]
                if y_scale == "log" and any(value <= 0 for value in means):
                    invalid_log_series.append(name)
                series_by_algorithm.append((record, x_values, means, deviations))

            if invalid_log_series:
                skipped.append({
                    "problem_id": group["problem_id"],
                    "problem": group["problem"]["name"],
                    "reason": (
                        "Logarithmic y-axis requires strictly positive mean fitness; "
                        f"non-positive values found for: {', '.join(invalid_log_series)}."
                    ),
                })
                continue

            figure = Figure(figsize=(9.0, 5.6), constrained_layout=True)
            axis = figure.subplots()

            group_band_warnings: list[dict[str, Any]] = []
            try:
                for record, x_values, means, deviations in series_by_algorithm:
                    name = record["algorithm"]["name"]
                    line, = axis.plot(
                        x_values,
                        means,
                        linewidth=1.8,
                        label=name,
                    )

                    if show_std and all(value is not None for value in deviations):
                        lower = [mean - std for mean, std in zip(means, deviations)]
                        upper = [mean + std for mean, std in zip(means, deviations)]
                        if y_scale == "log" and any(value <= 0 for value in lower):
                            warning = {
                                "type": "standard_deviation_band_omitted",
                                "problem": group["problem"]["name"],
                                "algorithm": name,
                                "reason": (
                                    "Mean minus standard deviation contains non-positive "
                                    "values and cannot be represented on a logarithmic axis."
                                ),
                            }
                            plot_warnings.append(warning)
                            group_band_warnings.append(warning)
                        else:
                            axis.fill_between(
                                x_values,
                                lower,
                                upper,
                                color=line.get_color(),
                                alpha=0.16,
                                linewidth=0,
                            )

                if y_scale == "log":
                    axis.set_yscale("log")

                problem_name = group["problem"]["name"]
                direction_label = "minimize" if group["minmax"] == "min" else "maximize"
                title = f"Convergence Comparison — {problem_name}"
                if group_band_warnings:
                    omitted_algorithms = ", ".join(
                        warning["algorithm"] for warning in group_band_warnings
                    )
                    title += (
                        "\\nStandard-deviation band omitted for "
                        f"{omitted_algorithms}: mean − std ≤ 0"
                    )
                axis.set_title(title)
                axis.set_xlabel("Function Evaluations (FE)")
                scale_label = "log scale" if y_scale == "log" else "linear scale"
                axis.set_ylabel(f"Best-so-far fitness ({direction_label}, {scale_label})")
                axis.set_xlim(1, common_max_fe)
                axis.grid(True, alpha=0.25, linestyle="--")
                axis.legend(loc="best", frameon=False)

                digest = hashlib.sha256(
                    f"{group['problem_id']}|{group['protocol_id']}".encode("utf-8")
                ).hexdigest()[:10]
                stem = (
                    f"convergence_{cls._slug(problem_name)}_{digest}_{y_scale}"
                )

                rendered_group_count += 1
                for output_format in output_formats:
                    path = destination / f"{stem}.{output_format}"
                    figure.savefig(
                        path,
                        format=output_format,
                        dpi=dpi,
                        bbox_inches="tight",
                    )
                    files.append({
                        "problem": problem_name,
                        "problem_id": group["problem_id"],
                        "protocol_id": group["protocol_id"],
                        "format": output_format,
                        "path": str(path),
                        "algorithm_names": [
                            record["algorithm"]["name"] for record in records
                        ],
                        "common_max_fe": common_max_fe,
                        "y_scale": y_scale,
                    })
            finally:
                figure.clear()

        return {
            "campaign_id": campaign_id,
            "output_dir": str(destination),
            "files": files,
            "skipped_groups": skipped,
            "warnings": plot_warnings,
            "y_scale": y_scale,
            "summary": {
                "plot_group_count": rendered_group_count,
                "file_count": len(files),
                "skipped_group_count": len(skipped),
            },
        }
