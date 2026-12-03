
"""
ENOPPY benchmark adapter.

Integrates ENOPPY engineering optimization problems
with MHA Framework.

ENOPPY is an optional dependency and is imported lazily.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from numbers import Integral, Real
from typing import Any

import numpy as np

from mha.core import (
    EvaluationTracker,
    OptimizationProblem,
    validate_bounds,
)


_REQUIRED_METADATA_FIELDS = {
    "provider",
    "provider_version",
    "module",
    "problem_class",
}


def _validate_non_empty_string(
    value: Any,
    field_name: str,
) -> str:
    """Validate and normalize a non-empty string."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{field_name} must be a non-empty string."
        )

    return value.strip()


def _validate_dimension(value: Any) -> int:
    """Validate the requested optimization dimension."""

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value < 1
    ):
        raise ValueError(
            "configuration.dimension must be a positive integer."
        )

    return int(value)


def _load_enoppy():
    """
    Import ENOPPY lazily.

    This keeps ENOPPY optional for users who do not use
    the ENOPPY benchmark adapter.
    """

    try:
        from enoppy.engineer import Engineer

    except ModuleNotFoundError as exc:
        if exc.name == "enoppy":
            raise ImportError(
                "ENOPPY is required for this benchmark adapter. "
                'Install it with: python -m pip install -e ".[benchmarks]"'
            ) from exc

        raise

    return Engineer


def _get_installed_enoppy_version() -> str:
    """Return the installed ENOPPY distribution version."""

    try:
        return version("enoppy")

    except PackageNotFoundError as exc:
        raise RuntimeError(
            "ENOPPY is importable but its installed distribution "
            "version could not be determined."
        ) from exc


def _validate_context(
    trial_context: dict[str, Any],
    tracker: EvaluationTracker,
):
    """Validate the fields required by this adapter."""

    if not isinstance(trial_context, dict):
        raise TypeError(
            "trial_context must be a dictionary."
        )

    if not isinstance(tracker, EvaluationTracker):
        raise TypeError(
            "tracker must be an EvaluationTracker instance."
        )

    try:
        identity = trial_context["identity"]
        configuration = trial_context["configuration"]
        problem_data = trial_context["problem_data"]

    except KeyError as exc:
        raise ValueError(
            f"trial_context is missing required section: "
            f"{exc.args[0]!r}."
        ) from exc

    if not isinstance(identity, dict):
        raise TypeError(
            "trial_context.identity must be a dictionary."
        )

    if not isinstance(configuration, dict):
        raise TypeError(
            "trial_context.configuration must be a dictionary."
        )

    if not isinstance(problem_data, dict):
        raise TypeError(
            "trial_context.problem_data must be a dictionary."
        )

    dimension = _validate_dimension(
        configuration.get("dimension")
    )

    minmax = configuration.get("minmax")

    if minmax not in ("min", "max"):
        raise ValueError(
            "configuration.minmax must be either 'min' or 'max'."
        )

    if tracker.minmax != minmax:
        raise ValueError(
            "tracker.minmax must match configuration.minmax."
        )

    problem_name = _validate_non_empty_string(
        identity.get("problem"),
        "identity.problem",
    )

    problem_metadata = problem_data.get("metadata")

    if not isinstance(problem_metadata, dict):
        raise TypeError(
            "problem_data.metadata must be a dictionary."
        )

    missing = (
        _REQUIRED_METADATA_FIELDS
        - problem_metadata.keys()
    )

    if missing:
        raise ValueError(
            "ENOPPY metadata is missing required fields: "
            f"{sorted(missing)}."
        )

    provider = _validate_non_empty_string(
        problem_metadata["provider"],
        "problem_data.metadata.provider",
    )

    if provider.lower() != "enoppy":
        raise ValueError(
            "problem_data.metadata.provider must be 'enoppy'."
        )

    provider_version = _validate_non_empty_string(
        problem_metadata["provider_version"],
        "problem_data.metadata.provider_version",
    )

    module_name = _validate_non_empty_string(
        problem_metadata["module"],
        "problem_data.metadata.module",
    )

    problem_class_name = _validate_non_empty_string(
        problem_metadata["problem_class"],
        "problem_data.metadata.problem_class",
    )

    penalty_policy = problem_metadata.get(
        "penalty_policy",
        "default",
    )

    if penalty_policy != "default":
        raise ValueError(
            "Only ENOPPY's default penalty policy is supported "
            "by this adapter version."
        )

    if "bounds" not in problem_data:
        raise ValueError(
            "problem_data must contain bounds."
        )

    requested_bounds = problem_data["bounds"]

    if (
        not isinstance(requested_bounds, (tuple, list))
        or len(requested_bounds) != 2
    ):
        raise ValueError(
            "problem_data.bounds must contain exactly "
            "(lower, upper)."
        )

    return {
        "dimension": dimension,
        "minmax": minmax,
        "problem_name": problem_name,
        "provider_version": provider_version,
        "module": module_name,
        "problem_class": problem_class_name,
        "penalty_policy": penalty_policy,
        "requested_bounds": requested_bounds,
        "problem_metadata": problem_metadata,
    }


class _ENOPPYObjective:
    """
    Pickle-safe objective wrapper for an ENOPPY instance.

    ENOPPY returns NumPy arrays for its objective values.
    MHA Framework requires a scalar objective value.

    The wrapper preserves ENOPPY's evaluate() behavior,
    including its constraint penalty and internal FE counter.
    """

    def __init__(self, benchmark):
        self.benchmark = benchmark

    def __call__(self, solution) -> float:
        result = self.benchmark.evaluate(solution)

        values = np.asarray(result)

        if values.size != 1:
            raise ValueError(
                "ENOPPY single-objective evaluation must return "
                "exactly one value."
            )

        value = values.reshape(-1)[0]

        if isinstance(value, (bool, np.bool_)):
            raise TypeError(
                "ENOPPY evaluation result must contain "
                "one numeric value, not a boolean."
            )

        if not isinstance(
            value,
            (Real, np.integer, np.floating),
        ):
            raise TypeError(
                "ENOPPY evaluation result must contain "
                "one numeric value."
            )

        objective_value = float(value)

        if not np.isfinite(objective_value):
            raise ValueError(
                "ENOPPY evaluation returned a non-finite "
                "objective value."
            )

        return objective_value


def enoppy_problem_factory(
    trial_context: dict[str, Any],
    tracker: EvaluationTracker,
) -> OptimizationProblem:
    """
    Build one independent ENOPPY-backed OptimizationProblem.

    The factory is defined at module level to support
    multiprocessing with the Windows spawn process-start method.

    Expected problem metadata:

        {
            "provider": "enoppy",
            "provider_version": "0.1.1",
            "module": "enoppy.paper_based.ihaoavoa_2022",
            "problem_class": "TensionCompressionSpringProblem",
            "penalty_policy": "default"
        }

    ENOPPY's default penalty is used for constrained problems.
    The EvaluationTracker remains the single source of truth
    for framework FE counting and convergence recording.
    """

    context = _validate_context(
        trial_context,
        tracker,
    )

    dimension = context["dimension"]
    minmax = context["minmax"]
    problem_name = context["problem_name"]

    # ---------------------------------------------------------
    # Load and verify optional dependency
    # ---------------------------------------------------------

    Engineer = _load_enoppy()

    installed_version = _get_installed_enoppy_version()

    expected_version = context["provider_version"]

    if installed_version != expected_version:
        raise ValueError(
            "ENOPPY version mismatch: "
            f"metadata={expected_version!r}, "
            f"installed={installed_version!r}."
        )

    # ---------------------------------------------------------
    # Resolve requested engineering problem class
    # ---------------------------------------------------------

    try:
        module = import_module(context["module"])

    except ImportError as exc:
        raise ImportError(
            "Could not import ENOPPY problem module "
            f"{context['module']!r}."
        ) from exc

    benchmark_class = getattr(
        module,
        context["problem_class"],
        None,
    )

    if not isinstance(benchmark_class, type):
        raise TypeError(
            "Requested ENOPPY problem must resolve to a class."
        )

    if not issubclass(benchmark_class, Engineer):
        raise TypeError(
            "Requested ENOPPY problem class must inherit "
            "from enoppy.engineer.Engineer."
        )

    # ---------------------------------------------------------
    # Instantiate independent engineering problem
    # ---------------------------------------------------------

    try:
        benchmark = benchmark_class()

    except Exception as exc:
        raise RuntimeError(
            "Could not initialize ENOPPY problem "
            f"{context['problem_class']!r}."
        ) from exc

    # ---------------------------------------------------------
    # Validate problem dimensions and objective count
    # ---------------------------------------------------------

    actual_dimension = getattr(
        benchmark,
        "n_dims",
        None,
    )

    if (
        isinstance(actual_dimension, (bool, np.bool_))
        or not isinstance(actual_dimension, Integral)
        or int(actual_dimension) != dimension
    ):
        raise ValueError(
            "ENOPPY problem dimension does not match "
            "the requested dimension."
        )

    n_objectives = getattr(
        benchmark,
        "n_objs",
        None,
    )

    if (
        isinstance(n_objectives, (bool, np.bool_))
        or not isinstance(n_objectives, Integral)
        or int(n_objectives) != 1
    ):
        raise ValueError(
            "Only single-objective ENOPPY problems are supported."
        )

    n_constraints = getattr(
        benchmark,
        "n_cons",
        None,
    )

    if (
        isinstance(n_constraints, (bool, np.bool_))
        or not isinstance(n_constraints, Integral)
        or n_constraints < 0
    ):
        raise ValueError(
            "ENOPPY problem must expose a valid non-negative "
            "n_cons value."
        )

    if n_constraints > 0 and minmax != "min":
        raise ValueError(
            "ENOPPY default penalty is designed for minimization. "
            "Constrained ENOPPY problems require minmax='min'."
        )

    # ---------------------------------------------------------
    # Validate evaluation and penalty functions
    # ---------------------------------------------------------

    if not callable(getattr(benchmark, "evaluate", None)):
        raise TypeError(
            "ENOPPY problem must expose a callable evaluate() method."
        )

    penalty_function = getattr(
        benchmark,
        "f_penalty",
        None,
    )

    if not callable(penalty_function):
        raise TypeError(
            "ENOPPY problem must expose a callable penalty function."
        )

    penalty_weight = getattr(
        benchmark,
        "w",
        None,
    )

    if (
        isinstance(penalty_weight, (bool, np.bool_))
        or not isinstance(
            penalty_weight,
            (Real, np.integer, np.floating),
        )
        or not np.isfinite(penalty_weight)
        or penalty_weight < 0
    ):
        raise ValueError(
            "ENOPPY penalty weight must be a finite "
            "non-negative number."
        )

    # ---------------------------------------------------------
    # Validate actual benchmark bounds
    # ---------------------------------------------------------

    if not hasattr(benchmark, "bounds"):
        raise TypeError(
            "ENOPPY problem must expose bounds."
        )

    actual_bounds = np.asarray(
        benchmark.bounds,
        dtype=object,
    )

    if actual_bounds.shape != (dimension, 2):
        raise ValueError(
            "ENOPPY bounds must have shape "
            f"({dimension}, 2)."
        )

    actual_lower, actual_upper = validate_bounds(
        actual_bounds[:, 0].tolist(),
        actual_bounds[:, 1].tolist(),
        dimension,
    )

    expected_lower, expected_upper = validate_bounds(
        context["requested_bounds"][0],
        context["requested_bounds"][1],
        dimension,
    )

    if (
        not np.array_equal(actual_lower, expected_lower)
        or not np.array_equal(actual_upper, expected_upper)
    ):
        raise ValueError(
            "ENOPPY problem bounds do not match "
            "the bounds declared in Experiment Metadata."
        )

    # ---------------------------------------------------------
    # Build pickle-safe objective wrapper
    # ---------------------------------------------------------

    objective_function = _ENOPPYObjective(
        benchmark
    )

    tracker.bind_objective_function(
        objective_function
    )

    # ---------------------------------------------------------
    # Build framework-native optimization problem
    # ---------------------------------------------------------

    return OptimizationProblem(
        name=problem_name,
        bounds=(
            actual_lower,
            actual_upper,
        ),
        dimension=dimension,
        minmax=minmax,
        tracker=tracker,
        metadata={
            **context["problem_metadata"],
            "provider": "enoppy",
            "provider_version": installed_version,
            "benchmark_name": str(
                getattr(benchmark, "name", problem_name)
            ),
            "n_objectives": int(n_objectives),
            "n_constraints": int(n_constraints),
            "constraint_handling": {
                "method": "enoppy_default_penalty",
                "penalty_weight": float(penalty_weight),
                "feasibility_rule": "g_i(x) <= 0",
            },
        },
    )
