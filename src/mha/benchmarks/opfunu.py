
"""
OPFUNU benchmark adapter.

Integrates OPFUNU benchmark functions with MHA Framework.

OPFUNU is an optional dependency and is imported lazily.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from numbers import Integral
from typing import Any

from mha.core import (
    EvaluationTracker,
    OptimizationProblem,
    validate_bounds,
)


_REQUIRED_METADATA_FIELDS = {
    "provider",
    "provider_version",
    "suite",
    "function_class",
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
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value < 1
    ):
        raise ValueError(
            "configuration.dimension must be a positive integer."
        )

    return int(value)


def _load_opfunu():
    """
    Import OPFUNU lazily.

    This keeps OPFUNU optional for users who do not use
    the OPFUNU benchmark adapter.
    """

    try:
        import opfunu

    except ModuleNotFoundError as exc:
        if exc.name == "opfunu":
            raise ImportError(
                "OPFUNU is required for this benchmark adapter. "
                'Install it with: python -m pip install -e ".[benchmarks]"'
            ) from exc

        raise

    return opfunu


def _get_installed_opfunu_version() -> str:
    """Return the installed OPFUNU distribution version."""

    try:
        return version("opfunu")

    except PackageNotFoundError as exc:
        raise RuntimeError(
            "OPFUNU is importable but its installed distribution "
            "version could not be determined."
        ) from exc


def _validate_context(
    trial_context: dict[str, Any],
    tracker: EvaluationTracker,
) -> tuple[
    int,
    str,
    str,
    dict[str, Any],
    tuple,
    dict[str, Any],
]:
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
            f"trial_context is missing required section: {exc.args[0]!r}."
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

    # Tracker and Problem must use the same optimization direction.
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
            "OPFUNU metadata is missing required fields: "
            f"{sorted(missing)}."
        )

    provider = _validate_non_empty_string(
        problem_metadata["provider"],
        "problem_data.metadata.provider",
    )

    if provider.lower() != "opfunu":
        raise ValueError(
            "problem_data.metadata.provider must be 'opfunu'."
        )

    provider_version = _validate_non_empty_string(
        problem_metadata["provider_version"],
        "problem_data.metadata.provider_version",
    )

    suite = _validate_non_empty_string(
        problem_metadata["suite"],
        "problem_data.metadata.suite",
    )

    function_class = _validate_non_empty_string(
        problem_metadata["function_class"],
        "problem_data.metadata.function_class",
    )

    if "bounds" not in problem_data:
        raise ValueError(
            "problem_data must contain bounds."
        )

    bounds = problem_data["bounds"]

    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError(
            "problem_data.bounds must contain exactly "
            "(lower, upper)."
        )

    provider_metadata = {
        "provider": "opfunu",
        "provider_version": provider_version,
        "suite": suite,
        "function_class": function_class,
    }

    return (
        dimension,
        minmax,
        problem_name,
        provider_metadata,
        bounds,
        problem_metadata,
    )


def _resolve_function_class(
    opfunu,
    suite: str,
    function_class: str,
):
    """
    Resolve an exact function class within the requested suite.
    """

    classes = opfunu.get_functions_based_classname(suite)

    if not isinstance(classes, (list, tuple)):
        raise TypeError(
            "OPFUNU get_functions_based_classname() "
            "must return a list or tuple of classes."
        )

    matches = [
        candidate
        for candidate in classes
        if (
            isinstance(candidate, type)
            and candidate.__name__ == function_class
        )
    ]

    if not matches:
        raise ValueError(
            f"OPFUNU function class {function_class!r} "
            f"was not found in suite {suite!r}."
        )

    if len(matches) > 1:
        raise ValueError(
            f"OPFUNU function class {function_class!r} "
            f"is ambiguous in suite {suite!r}."
        )

    return matches[0]


def opfunu_problem_factory(
    trial_context: dict[str, Any],
    tracker: EvaluationTracker,
) -> OptimizationProblem:
    """
    Build one independent OPFUNU-backed OptimizationProblem.

    The factory is defined at module level to support
    multiprocessing with the Windows spawn process-start method.

    Expected problem metadata:

        {
            "provider": "opfunu",
            "provider_version": "1.0.4",
            "suite": "2017",
            "function_class": "F12017"
        }

    The objective function is bound to the supplied tracker.
    The tracker is the single source of truth for FE counting
    and convergence recording.
    """

    (
        dimension,
        minmax,
        problem_name,
        provider_metadata,
        requested_bounds,
        problem_metadata,
    ) = _validate_context(
        trial_context,
        tracker,
    )

    # -------------------------------------------------------------
    # Load and verify the optional provider
    # -------------------------------------------------------------

    opfunu = _load_opfunu()

    installed_version = _get_installed_opfunu_version()

    expected_version = provider_metadata["provider_version"]

    if installed_version != expected_version:
        raise ValueError(
            "OPFUNU version mismatch: "
            f"metadata={expected_version!r}, "
            f"installed={installed_version!r}."
        )

    # -------------------------------------------------------------
    # Resolve the requested benchmark function
    # -------------------------------------------------------------

    benchmark_class = _resolve_function_class(
        opfunu,
        provider_metadata["suite"],
        provider_metadata["function_class"],
    )

    try:
        benchmark = benchmark_class(ndim=dimension)

    except Exception as exc:
        raise RuntimeError(
            "Could not initialize OPFUNU benchmark "
            f"{provider_metadata['function_class']!r} "
            f"with dimension {dimension}."
        ) from exc

    # -------------------------------------------------------------
    # Validate the instantiated benchmark
    # -------------------------------------------------------------

    actual_dimension = getattr(
        benchmark,
        "ndim",
        None,
    )

    if (
        isinstance(actual_dimension, bool)
        or not isinstance(actual_dimension, Integral)
        or int(actual_dimension) != dimension
    ):
        raise ValueError(
            "OPFUNU benchmark dimension does not match "
            "the requested dimension."
        )

    objective_function = getattr(
        benchmark,
        "evaluate",
        None,
    )

    if not callable(objective_function):
        raise TypeError(
            "OPFUNU benchmark must expose a callable evaluate() method."
        )

    if not hasattr(benchmark, "lb") or not hasattr(benchmark, "ub"):
        raise TypeError(
            "OPFUNU benchmark must expose lb and ub bounds."
        )

    actual_lower, actual_upper = validate_bounds(
        benchmark.lb,
        benchmark.ub,
        dimension,
    )

    expected_lower, expected_upper = validate_bounds(
        requested_bounds[0],
        requested_bounds[1],
        dimension,
    )

    if (
        actual_lower != expected_lower
        or actual_upper != expected_upper
    ):
        raise ValueError(
            "OPFUNU benchmark bounds do not match "
            "the bounds declared in Experiment Metadata."
        )

    # -------------------------------------------------------------
    # Bind the objective to the shared EvaluationTracker
    # -------------------------------------------------------------

    tracker.bind_objective_function(
        objective_function
    )

    # -------------------------------------------------------------
    # Build the framework-native optimization problem
    # -------------------------------------------------------------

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
            **problem_metadata,
            **provider_metadata,
            "benchmark_name": str(
                getattr(benchmark, "name", problem_name)
            ),
        },
    )
