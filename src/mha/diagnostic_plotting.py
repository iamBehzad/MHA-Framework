"""Diagnostic plots for individual metaheuristic runs and objective surfaces.

The plotting layer consumes already-recorded trial data. It never evaluates
objective functions except in the explicitly separate 2D objective-surface
renderer, whose grid evaluations are not part of an optimization FE budget.
"""

from __future__ import annotations

import math
import re
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D as _Axes3D  # noqa: F401


class DiagnosticPlotter:
    """Render the four single-algorithm diagnostic plot types."""

    SUPPORTED_FORMATS = frozenset({"png", "svg"})

    @staticmethod
    def _slug(value: Any) -> str:
        text = str(value).strip()
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
        return slug[:72] or "diagnostic"

    @classmethod
    def _formats(cls, formats: Iterable[str]) -> tuple[str, ...]:
        if isinstance(formats, str):
            raise TypeError("formats must be an iterable of format names, not a string.")
        try:
            values = tuple(formats)
        except TypeError as exc:
            raise TypeError("formats must be an iterable of format names.") from exc
        if not values:
            raise ValueError("At least one output format must be requested.")
        if any(not isinstance(value, str) for value in values):
            raise TypeError("Every output format must be a string.")
        values = tuple(value.lower().lstrip(".") for value in values)
        if len(set(values)) != len(values):
            raise ValueError("Output formats must not contain duplicates.")
        unsupported = set(values) - cls.SUPPORTED_FORMATS
        if unsupported:
            raise ValueError(f"Unsupported output formats: {sorted(unsupported)}.")
        return values

    @staticmethod
    def _dpi(dpi: int) -> int:
        if isinstance(dpi, bool) or not isinstance(dpi, Integral) or dpi < 1:
            raise ValueError("dpi must be a positive integer.")
        return int(dpi)

    @staticmethod
    def _finite(value: Any, field: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{field} must be a real number.")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{field} must be finite.")
        return number

    @staticmethod
    def _save(
        figure: Figure,
        output_dir: str | Path,
        stem: str,
        formats: tuple[str, ...],
        dpi: int,
    ) -> list[str]:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        paths = []
        try:
            for output_format in formats:
                path = destination / f"{stem}.{output_format}"
                figure.savefig(
                    path,
                    format=output_format,
                    dpi=dpi,
                    bbox_inches="tight",
                )
                paths.append(str(path))
        finally:
            figure.clear()
        return paths

    @staticmethod
    def _diagnostics(trial: Mapping[str, Any]) -> Mapping[str, Any]:
        if not isinstance(trial, Mapping):
            raise TypeError("trial must be a mapping.")
        diagnostics = trial.get("diagnostics")
        if not isinstance(diagnostics, Mapping):
            raise ValueError("trial.diagnostics is unavailable.")
        payload = diagnostics.get("optimization_diagnostics")
        if not isinstance(payload, Mapping):
            raise ValueError("trial has no optimization_diagnostics payload.")
        return payload

    @classmethod
    def plot_objective_surface(
        cls,
        objective_function: Callable[[np.ndarray], Real],
        bounds: Sequence[Sequence[Real]],
        output_dir: str | Path,
        *,
        name: str = "objective_surface",
        resolution: int = 80,
        formats: Iterable[str] = ("svg", "png"),
        dpi: int = 300,
    ) -> dict[str, Any]:
        """Plot a true 3D objective surface for exactly two decision variables.

        Grid evaluations are visualization work and are deliberately separate
        from EvaluationTracker, so they do not consume the experiment FE budget.
        """
        if not callable(objective_function):
            raise TypeError("objective_function must be callable.")
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError("bounds must contain exactly two (lower, upper) pairs.")
        normalized_bounds = []
        for index, pair in enumerate(bounds):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"bounds[{index}] must contain (lower, upper).")
            lower = cls._finite(pair[0], f"bounds[{index}][0]")
            upper = cls._finite(pair[1], f"bounds[{index}][1]")
            if lower >= upper:
                raise ValueError(f"bounds[{index}] lower must be less than upper.")
            normalized_bounds.append((lower, upper))
        if (
            isinstance(resolution, bool)
            or not isinstance(resolution, Integral)
            or not 10 <= resolution <= 300
        ):
            raise ValueError("resolution must be an integer between 10 and 300.")

        output_formats = cls._formats(formats)
        output_dpi = cls._dpi(dpi)
        x_values = np.linspace(*normalized_bounds[0], int(resolution))
        y_values = np.linspace(*normalized_bounds[1], int(resolution))
        x_grid, y_grid = np.meshgrid(x_values, y_values)
        z_grid = np.empty_like(x_grid, dtype=float)

        for row in range(int(resolution)):
            for column in range(int(resolution)):
                point = np.asarray(
                    [x_grid[row, column], y_grid[row, column]],
                    dtype=float,
                )
                value = objective_function(point.copy())
                z_grid[row, column] = cls._finite(
                    value, f"objective_function({point.tolist()})"
                )

        figure = Figure(figsize=(9.0, 6.8), constrained_layout=True)
        axis = figure.add_subplot(111, projection="3d")
        surface = axis.plot_surface(
            x_grid,
            y_grid,
            z_grid,
            cmap="viridis",
            linewidth=0,
            antialiased=True,
            alpha=0.95,
        )
        axis.set_title(f"Objective Function Surface — {name}")
        axis.set_xlabel("Decision variable 1")
        axis.set_ylabel("Decision variable 2")
        axis.set_zlabel("Objective value")
        figure.colorbar(surface, ax=axis, shrink=0.68, pad=0.1, label="Objective value")

        paths = cls._save(
            figure,
            output_dir,
            cls._slug(name),
            output_formats,
            output_dpi,
        )
        return {
            "plot_type": "3d_objective_surface",
            "paths": paths,
            "resolution": int(resolution),
            "grid_evaluations": int(resolution) ** 2,
            "decision_dimension": 2,
            "fe_budget_impact": 0,
        }

    @classmethod
    def plot_search_history(
        cls,
        trial: Mapping[str, Any],
        output_dir: str | Path,
        *,
        dimensions: Sequence[int] = (0, 1),
        color_by: str = "fe",
        formats: Iterable[str] = ("svg", "png"),
        dpi: int = 300,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Plot evaluated positions in a selected two-dimensional projection."""
        if not isinstance(dimensions, (list, tuple)) or len(dimensions) != 2:
            raise ValueError("dimensions must contain exactly two variable indices.")
        normalized_dimensions = []
        for index in dimensions:
            if isinstance(index, bool) or not isinstance(index, Integral) or index < 0:
                raise ValueError("dimension indices must be non-negative integers.")
            normalized_dimensions.append(int(index))
        if normalized_dimensions[0] == normalized_dimensions[1]:
            raise ValueError("dimensions must refer to two different variables.")
        if color_by not in {"fe", "fitness"}:
            raise ValueError("color_by must be either 'fe' or 'fitness'.")

        payload = cls._diagnostics(trial)
        history = payload.get("search_history")
        if not isinstance(history, list) or not history:
            raise ValueError("No search_history records are available.")
        x_values, y_values, colors = [], [], []
        dimension = None
        previous_fe = 0
        for index, record in enumerate(history):
            if not isinstance(record, Mapping):
                raise ValueError(f"search_history[{index}] must be a mapping.")
            position = record.get("position")
            if not isinstance(position, (list, tuple)) or not position:
                raise ValueError(f"search_history[{index}].position is invalid.")
            if dimension is None:
                dimension = len(position)
                if max(normalized_dimensions) >= dimension:
                    raise ValueError("A selected dimension is outside the solution vector.")
            elif len(position) != dimension:
                raise ValueError("Search-history positions have inconsistent dimensions.")
            fe = record.get("fe")
            if isinstance(fe, bool) or not isinstance(fe, Integral) or fe <= previous_fe:
                raise ValueError("Search-history FE values must be strictly increasing.")
            previous_fe = int(fe)
            x_values.append(cls._finite(position[normalized_dimensions[0]], "position"))
            y_values.append(cls._finite(position[normalized_dimensions[1]], "position"))
            if color_by == "fe":
                colors.append(float(fe))
            else:
                fitness = record.get("fitness")
                if fitness is None:
                    raise ValueError(
                        "color_by='fitness' cannot be used when failed evaluations are present."
                    )
                colors.append(cls._finite(fitness, "fitness"))

        output_formats = cls._formats(formats)
        output_dpi = cls._dpi(dpi)
        figure = Figure(figsize=(8.4, 6.2), constrained_layout=True)
        axis = figure.subplots()
        points = axis.scatter(
            x_values,
            y_values,
            c=colors,
            cmap="viridis",
            s=22,
            alpha=0.82,
            edgecolors="none",
        )
        color_label = "Function Evaluations (FE)" if color_by == "fe" else "Fitness"
        figure.colorbar(points, ax=axis, label=color_label)
        axis.set_xlabel(f"Decision variable {normalized_dimensions[0] + 1}")
        axis.set_ylabel(f"Decision variable {normalized_dimensions[1] + 1}")
        label = name or "Search History"
        if dimension and dimension > 2:
            label += f" — 2D projection of {dimension}D search space"
        axis.set_title(label)
        axis.grid(True, alpha=0.25, linestyle="--")
        stem = cls._slug(name or "search_history")
        paths = cls._save(figure, output_dir, stem, output_formats, output_dpi)
        return {
            "plot_type": "search_history",
            "paths": paths,
            "record_count": len(history),
            "decision_dimension": dimension,
            "projected_dimensions": normalized_dimensions,
            "color_by": color_by,
        }

    @classmethod
    def plot_average_population_fitness(
        cls,
        trial: Mapping[str, Any],
        output_dir: str | Path,
        *,
        show_std: bool = True,
        formats: Iterable[str] = ("svg", "png"),
        dpi: int = 300,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Plot mean population fitness by optimizer iteration.

        The shaded band is mean plus/minus within-population standard deviation;
        it is not uncertainty across independent optimization runs.
        """
        if not isinstance(show_std, bool):
            raise TypeError("show_std must be a boolean.")
        payload = cls._diagnostics(trial)
        records = payload.get("population_fitness")
        if not isinstance(records, list) or not records:
            raise ValueError("No population_fitness records are available.")

        iterations, means, deviations = [], [], []
        previous_iteration = -1
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise ValueError(f"population_fitness[{index}] must be a mapping.")
            iteration = record.get("iteration")
            if (
                isinstance(iteration, bool)
                or not isinstance(iteration, Integral)
                or iteration <= previous_iteration
            ):
                raise ValueError("Population iterations must be strictly increasing.")
            previous_iteration = int(iteration)
            count = record.get("count")
            if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
                raise ValueError("Population count must be a positive integer.")
            mean = cls._finite(record.get("mean"), "population mean")
            std = cls._finite(record.get("std"), "population std")
            if std < 0:
                raise ValueError("Population std must be non-negative.")
            iterations.append(int(iteration))
            means.append(mean)
            deviations.append(std)

        output_formats = cls._formats(formats)
        output_dpi = cls._dpi(dpi)
        figure = Figure(figsize=(8.4, 5.6), constrained_layout=True)
        axis = figure.subplots()
        line, = axis.plot(iterations, means, linewidth=1.9, label="Mean population fitness")
        if show_std:
            lower = [mean - std for mean, std in zip(means, deviations)]
            upper = [mean + std for mean, std in zip(means, deviations)]
            axis.fill_between(
                iterations,
                lower,
                upper,
                color=line.get_color(),
                alpha=0.18,
                linewidth=0,
                label="Mean ± population standard deviation",
            )
        axis.set_title(name or "Average Fitness of All Agents")
        axis.set_xlabel("Optimizer iteration")
        axis.set_ylabel("Mean population fitness")
        axis.grid(True, alpha=0.25, linestyle="--")
        if show_std:
            axis.legend(loc="best", frameon=False)
        paths = cls._save(
            figure,
            output_dir,
            cls._slug(name or "average_population_fitness"),
            output_formats,
            output_dpi,
        )
        return {
            "plot_type": "average_population_fitness",
            "paths": paths,
            "snapshot_count": len(records),
            "show_population_std": show_std,
        }

    @classmethod
    def plot_single_algorithm_convergence(
        cls,
        convergence_record: Mapping[str, Any],
        output_dir: str | Path,
        *,
        statistic: str = "mean",
        show_std: bool = True,
        formats: Iterable[str] = ("svg", "png"),
        dpi: int = 300,
    ) -> dict[str, Any]:
        """Plot one algorithm's mean best-so-far curve across independent trials."""
        if not isinstance(convergence_record, Mapping):
            raise TypeError("convergence_record must be a mapping.")
        if statistic not in {"mean", "median"}:
            raise ValueError("statistic must be either 'mean' or 'median'.")
        if not isinstance(show_std, bool):
            raise TypeError("show_std must be a boolean.")
        summary = convergence_record.get("summary")
        if not isinstance(summary, list) or not summary:
            raise ValueError("convergence_record.summary must be a non-empty list.")
        algorithm = convergence_record.get("algorithm", {})
        problem = convergence_record.get("problem", {})
        algorithm_name = algorithm.get("name", "algorithm") if isinstance(algorithm, Mapping) else "algorithm"
        problem_name = problem.get("name", "problem") if isinstance(problem, Mapping) else "problem"
        minmax = convergence_record.get("minmax")
        if minmax not in {"min", "max"}:
            raise ValueError("convergence_record.minmax must be 'min' or 'max'.")

        fes, values, deviations = [], [], []
        previous_fe = 0
        for index, point in enumerate(summary):
            if not isinstance(point, Mapping):
                raise ValueError(f"summary[{index}] must be a mapping.")
            fe = point.get("fe")
            if isinstance(fe, bool) or not isinstance(fe, Integral) or fe != previous_fe + 1:
                raise ValueError("Convergence FE values must be contiguous from FE=1.")
            previous_fe = int(fe)
            value = cls._finite(point.get(statistic), f"summary[{index}].{statistic}")
            std_value = point.get("standard_deviation")
            if std_value is None:
                deviation = None
            else:
                deviation = cls._finite(std_value, "standard_deviation")
                if deviation < 0:
                    raise ValueError("standard_deviation must be non-negative.")
            fes.append(int(fe))
            values.append(value)
            deviations.append(deviation)

        output_formats = cls._formats(formats)
        output_dpi = cls._dpi(dpi)
        figure = Figure(figsize=(8.8, 5.6), constrained_layout=True)
        axis = figure.subplots()
        line, = axis.plot(fes, values, linewidth=1.9, label=f"{statistic.title()} best-so-far")
        band_available = show_std and all(value is not None for value in deviations)
        if band_available:
            lower = [value - std for value, std in zip(values, deviations)]
            upper = [value + std for value, std in zip(values, deviations)]
            axis.fill_between(
                fes,
                lower,
                upper,
                color=line.get_color(),
                alpha=0.18,
                linewidth=0,
                label=f"{statistic.title()} ± standard deviation across trials",
            )
        direction = "minimization" if minmax == "min" else "maximization"
        axis.set_title(f"Single-Algorithm Convergence — {algorithm_name} on {problem_name}")
        axis.set_xlabel("Function Evaluations (FE)")
        axis.set_ylabel(f"{statistic.title()} best-so-far fitness ({direction})")
        axis.grid(True, alpha=0.25, linestyle="--")
        if band_available:
            axis.legend(loc="best", frameon=False)
        stem = cls._slug(f"single_convergence_{algorithm_name}_{problem_name}")
        paths = cls._save(figure, output_dir, stem, output_formats, output_dpi)
        return {
            "plot_type": "single_algorithm_convergence",
            "paths": paths,
            "algorithm": algorithm_name,
            "problem": problem_name,
            "trial_count": convergence_record.get("trial_count"),
            "common_max_fe": fes[-1],
            "statistic": statistic,
            "show_std": bool(band_available),
        }

    @classmethod
    def plot_trial(
        cls,
        trial: Mapping[str, Any],
        output_dir: str | Path,
        *,
        dimensions: Sequence[int] = (0, 1),
        color_by: str = "fe",
        show_population_std: bool = True,
        formats: Iterable[str] = ("svg", "png"),
        dpi: int = 300,
    ) -> dict[str, Any]:
        """Create available search-history and population-fitness plots for one Trial."""
        if not isinstance(trial, Mapping):
            raise TypeError("trial must be a mapping.")
        identity = trial.get("identity", {})
        configuration = trial.get("configuration", {})
        identity = identity if isinstance(identity, Mapping) else {}
        configuration = configuration if isinstance(configuration, Mapping) else {}
        # Keep the unique trial identity near the beginning of the filename.
        # Long problem names are truncated by _slug; placing the seed first
        # prevents different trials from colliding after truncation.
        name = cls._slug(
            "_".join(
                str(value)
                for value in (
                    f"seed_{identity.get('seed', 'unknown')}",
                    configuration.get("algorithm_name", "algorithm"),
                    configuration.get("problem_name", "problem"),
                )
            )
        )
        payload = cls._diagnostics(trial)
        available = payload.get("available", {})
        if not isinstance(available, Mapping):
            raise ValueError("optimization_diagnostics.available must be a mapping.")
        files = []
        skipped = []
        if available.get("search_history"):
            files.append(cls.plot_search_history(
                trial,
                output_dir,
                dimensions=dimensions,
                color_by=color_by,
                formats=formats,
                dpi=dpi,
                name=f"search_history_{name}",
            ))
        else:
            skipped.append("search_history")
        if available.get("population_fitness"):
            files.append(cls.plot_average_population_fitness(
                trial,
                output_dir,
                show_std=show_population_std,
                formats=formats,
                dpi=dpi,
                name=f"average_population_fitness_{name}",
            ))
        else:
            skipped.append("population_fitness")
        return {
            "trial_id": identity.get("trial_id"),
            "seed": identity.get("seed"),
            "files": files,
            "skipped": skipped,
            "summary": {
                "plot_count": len(files),
                "file_count": sum(len(item["paths"]) for item in files),
            },
        }

    @classmethod
    def plot_campaign(
        cls,
        campaign: Mapping[str, Any],
        convergence_data: Mapping[str, Any],
        output_dir: str | Path,
        *,
        diagnostic_algorithm: str | None = None,
        dimensions: Sequence[int] = (0, 1),
        color_by: str = "fe",
        show_population_std: bool = True,
        show_convergence_std: bool = True,
        formats: Iterable[str] = ("svg", "png"),
        dpi: int = 300,
    ) -> dict[str, Any]:
        """Render diagnostics only for the proposed algorithm.

        Search-history and population-fitness plots are generated per Trial.
        Single-algorithm convergence plots use the common-FE aggregate across
        successful independent Trials. If multiple algorithms have diagnostic
        streams, the proposed algorithm must be selected explicitly.
        """
        if not isinstance(campaign, Mapping):
            raise TypeError("campaign must be a mapping.")
        if not isinstance(convergence_data, Mapping):
            raise TypeError("convergence_data must be a mapping.")
        if diagnostic_algorithm is not None and (
            not isinstance(diagnostic_algorithm, str)
            or not diagnostic_algorithm.strip()
        ):
            raise ValueError("diagnostic_algorithm must be a non-empty string or None.")

        experiments = campaign.get("experiments")
        if not isinstance(experiments, list):
            raise ValueError("campaign.experiments must be a list.")
        convergence_records = convergence_data.get("records")
        if not isinstance(convergence_records, list):
            raise ValueError("convergence_data.records must be a list.")

        # Infer the proposed algorithm only when the campaign is unambiguous.
        diagnostic_candidates: set[str] = set()
        convergence_candidates: set[str] = set()
        for experiment in experiments:
            if not isinstance(experiment, Mapping):
                continue
            trials = experiment.get("trials")
            if not isinstance(trials, list):
                continue
            for trial in trials:
                if not isinstance(trial, Mapping):
                    continue
                configuration = trial.get("configuration")
                if not isinstance(configuration, Mapping):
                    continue
                algorithm_name = configuration.get("algorithm_name")
                if not isinstance(algorithm_name, str) or not algorithm_name.strip():
                    continue
                try:
                    diagnostic_payload = cls._diagnostics(trial)
                except (TypeError, ValueError):
                    continue
                available = diagnostic_payload.get("available", {})
                if isinstance(available, Mapping) and (
                    available.get("search_history")
                    or available.get("population_fitness")
                ):
                    diagnostic_candidates.add(algorithm_name)

        for record in convergence_records:
            if not isinstance(record, Mapping):
                continue
            algorithm = record.get("algorithm")
            if isinstance(algorithm, Mapping):
                algorithm_name = algorithm.get("name")
                if isinstance(algorithm_name, str) and algorithm_name.strip():
                    convergence_candidates.add(algorithm_name)

        if diagnostic_algorithm is None:
            candidates = diagnostic_candidates or convergence_candidates
            if len(candidates) > 1:
                raise ValueError(
                    "Multiple algorithms are present. Set diagnostic_algorithm "
                    "to the proposed algorithm name to avoid plotting baselines."
                )
            selected_algorithm = next(iter(candidates)) if candidates else None
        else:
            selected_algorithm = diagnostic_algorithm.strip()

        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        trial_outputs = []
        skipped_trials = []
        for experiment_index, experiment in enumerate(experiments):
            if not isinstance(experiment, Mapping):
                skipped_trials.append({
                    "experiment_index": experiment_index,
                    "reason": "Experiment record is invalid.",
                })
                continue
            experiment_id = cls._slug(
                experiment.get("experiment_id", f"experiment_{experiment_index}")
            )
            trials = experiment.get("trials")
            if not isinstance(trials, list):
                skipped_trials.append({
                    "experiment_id": experiment_id,
                    "reason": "Experiment trials are unavailable.",
                })
                continue
            for trial_index, trial in enumerate(trials):
                if not isinstance(trial, Mapping):
                    skipped_trials.append({
                        "experiment_id": experiment_id,
                        "trial_index": trial_index,
                        "reason": "Trial record is invalid.",
                    })
                    continue
                configuration = trial.get("configuration")
                algorithm_name = (
                    configuration.get("algorithm_name")
                    if isinstance(configuration, Mapping) else None
                )
                if selected_algorithm is None or algorithm_name != selected_algorithm:
                    continue
                try:
                    output = cls.plot_trial(
                        trial,
                        destination / "trials" / experiment_id,
                        dimensions=dimensions,
                        color_by=color_by,
                        show_population_std=show_population_std,
                        formats=formats,
                        dpi=dpi,
                    )
                except (TypeError, ValueError) as exc:
                    identity = trial.get("identity")
                    skipped_trials.append({
                        "experiment_id": experiment_id,
                        "trial_id": (
                            identity.get("trial_id")
                            if isinstance(identity, Mapping) else None
                        ),
                        "reason": str(exc),
                    })
                    continue
                if output["summary"]["plot_count"]:
                    trial_outputs.append(output)

        convergence_outputs = []
        skipped_convergence = []
        for index, record in enumerate(convergence_records):
            algorithm = record.get("algorithm") if isinstance(record, Mapping) else None
            algorithm_name = (
                algorithm.get("name") if isinstance(algorithm, Mapping) else None
            )
            if selected_algorithm is None or algorithm_name != selected_algorithm:
                continue
            try:
                output = cls.plot_single_algorithm_convergence(
                    record,
                    destination / "single_algorithm_convergence",
                    show_std=show_convergence_std,
                    formats=formats,
                    dpi=dpi,
                )
                convergence_outputs.append(output)
            except (TypeError, ValueError) as exc:
                skipped_convergence.append({
                    "record_index": index,
                    "reason": str(exc),
                })

        trial_file_count = sum(
            item["summary"]["file_count"] for item in trial_outputs
        )
        convergence_file_count = sum(
            len(item["paths"]) for item in convergence_outputs
        )
        return {
            "output_dir": str(destination),
            "diagnostic_algorithm": selected_algorithm,
            "trial_diagnostics": trial_outputs,
            "single_algorithm_convergence": convergence_outputs,
            "skipped_trials": skipped_trials,
            "skipped_convergence": skipped_convergence,
            "summary": {
                "trial_count_with_diagnostics": len(trial_outputs),
                "single_convergence_plot_count": len(convergence_outputs),
                "trial_plot_file_count": trial_file_count,
                "convergence_plot_file_count": convergence_file_count,
                "total_plot_file_count": trial_file_count + convergence_file_count,
            },
        }
