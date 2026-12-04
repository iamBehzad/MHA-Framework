
import math
from dataclasses import asdict, dataclass, field
from numbers import Real
from typing import Any

import numpy as np
from mealpy import FloatVar, Problem

from mha.diagnostics import DiagnosticConfig, DiagnosticRecorder


def _validate_dimension(dimension: int) -> int:
    """Validate and normalize the optimization dimension."""

    if isinstance(dimension, (bool, np.bool_)):
        raise TypeError("dimension must be a positive integer.")

    if not isinstance(dimension, (int, np.integer)):
        raise TypeError("dimension must be a positive integer.")

    if dimension < 1:
        raise ValueError("dimension must be greater than zero.")

    return int(dimension)


def _normalize_bound(value, name: str):
    """Validate and normalize a scalar or one-dimensional bound."""

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must not be boolean.")

    if isinstance(value, Real):
        values = (value,)

    elif isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise ValueError(
                f"{name} must be a one-dimensional array."
            )
        values = tuple(value.tolist())

    elif isinstance(value, (list, tuple)):
        values = tuple(value)

    else:
        raise TypeError(
            f"{name} must be a real scalar, list, tuple, "
            "or 1D NumPy array."
        )

    if not values:
        raise ValueError(f"{name} must not be empty.")

    normalized = []

    for index, item in enumerate(values):
        if isinstance(item, (bool, np.bool_)):
            raise TypeError(
                f"{name}[{index}] must not be boolean."
            )

        if not isinstance(item, Real):
            raise TypeError(
                f"{name}[{index}] must be a real number."
            )

        number = float(item)

        if not math.isfinite(number):
            raise ValueError(
                f"{name}[{index}] must be finite."
            )

        normalized.append(number)

    return (
        tuple(normalized),
        len(values) == 1 and isinstance(value, Real),
    )


def validate_bounds(lower, upper, dimension: int):
    """
    Validate optimization bounds.

    Returns:
        tuple[tuple[float, ...], tuple[float, ...]]:
            Normalized lower and upper bounds.
    """

    dimension = _validate_dimension(dimension)

    lower_values, lower_is_scalar = _normalize_bound(
        lower,
        "lower",
    )

    upper_values, upper_is_scalar = _normalize_bound(
        upper,
        "upper",
    )

    if lower_is_scalar != upper_is_scalar:
        raise TypeError(
            "lower and upper must both be scalars or both be vectors."
        )

    if lower_is_scalar:
        lower_values = lower_values * dimension
        upper_values = upper_values * dimension

    else:
        if len(lower_values) != dimension:
            raise ValueError(
                f"lower length ({len(lower_values)}) "
                f"does not match dimension ({dimension})."
            )

        if len(upper_values) != dimension:
            raise ValueError(
                f"upper length ({len(upper_values)}) "
                f"does not match dimension ({dimension})."
            )

    for index, (lb, ub) in enumerate(
        zip(lower_values, upper_values)
    ):
        if lb >= ub:
            raise ValueError(
                f"Invalid bounds at dimension {index}: "
                f"lower ({lb}) must be less than upper ({ub})."
            )

    return lower_values, upper_values



class EvaluationTracker:
    """
    Tracks objective function evaluations and the best solution.

    FE policy:
        The evaluation counter is incremented before calling
        the objective function. Failed evaluations still count.
    """

    def __init__(
        self,
        objective_function=None,
        minmax: str = "min",
        diagnostic_recorder: DiagnosticRecorder | None = None,
    ):
        if (
            objective_function is not None
            and not callable(objective_function)
        ):
            raise TypeError(
                "objective_function must be callable or None."
            )

        if minmax not in ("min", "max"):
            raise ValueError(
                "minmax must be either 'min' or 'max'."
            )

        if diagnostic_recorder is not None and not isinstance(
            diagnostic_recorder, DiagnosticRecorder
        ):
            raise TypeError(
                "diagnostic_recorder must be a DiagnosticRecorder or None."
            )

        self.objective_function = objective_function
        self.minmax = minmax
        self.diagnostic_recorder = diagnostic_recorder
        self.diagnostics_error = None

        self.fe_count = 0
        self.best_fitness = None
        self.best_solution = None
        self.convergence = []


    def _record_diagnostic_evaluation(
        self,
        *,
        fe: int,
        candidate: np.ndarray,
        fitness: float | None,
        status: str,
    ) -> None:
        """Record diagnostics without allowing instrumentation to affect optimization."""
        if self.diagnostic_recorder is None:
            return

        try:
            self.diagnostic_recorder.record_evaluation(
                fe=fe,
                position=candidate.tolist(),
                fitness=fitness,
                status=status,
            )
        except Exception as exc:
            # Diagnostics are observational only; a recording failure must
            # never change objective evaluation or optimizer behavior.
            if self.diagnostics_error is None:
                self.diagnostics_error = (
                    f"{type(exc).__name__}: {exc}"
                )

    def bind_objective_function(
        self,
        objective_function,
    ) -> None:
        """
        Bind an objective function before the first evaluation.

        An objective function can only be bound once.
        Replacing an existing objective function is not allowed.
        """

        if not callable(objective_function):
            raise TypeError(
                "objective_function must be callable."
            )

        if self.fe_count > 0:
            raise RuntimeError(
                "Cannot bind objective_function after evaluations have started."
            )

        if self.objective_function is not None:
            raise RuntimeError(
                "An objective_function is already bound."
            )

        self.objective_function = objective_function

    def _is_better(self, fitness: float) -> bool:
        """Check whether a fitness improves the current best."""

        if self.best_fitness is None:
            return True

        if self.minmax == "min":
            return fitness < self.best_fitness

        return fitness > self.best_fitness

    @staticmethod
    def _validate_fitness(value) -> float:
        """Validate and normalize a scalar objective value."""

        if isinstance(value, (bool, np.bool_)):
            raise TypeError(
                "Objective function must return a numeric scalar."
            )

        if not isinstance(value, Real):
            raise TypeError(
                "Objective function must return a numeric scalar."
            )

        fitness = float(value)

        if not math.isfinite(fitness):
            raise ValueError(
                "Objective function returned a non-finite value."
            )

        return fitness

    def evaluate(self, solution) -> float:
        """
        Evaluate one solution and update tracking information.

        Failed evaluations increment FE but do not modify
        the best solution or convergence history.
        """

        if self.objective_function is None:
            raise RuntimeError(
                "No objective_function has been bound to the tracker."
            )

        candidate = np.asarray(solution).copy()

        self.fe_count += 1
        fe = self.fe_count

        try:
            raw_fitness = self.objective_function(candidate.copy())
            fitness = self._validate_fitness(raw_fitness)
        except Exception:
            self._record_diagnostic_evaluation(
                fe=fe,
                candidate=candidate,
                fitness=None,
                status="failed",
            )
            raise

        self._record_diagnostic_evaluation(
            fe=fe,
            candidate=candidate,
            fitness=fitness,
            status="success",
        )

        if self._is_better(fitness):
            self.best_fitness = fitness
            self.best_solution = candidate.copy()

        self.convergence.append(
            {
                "fe": self.fe_count,
                "best_fitness": self.best_fitness,
            }
        )

        return fitness

class OptimizationProblem(Problem):
    """
    Single-objective continuous optimization problem
    integrated with Mealpy and EvaluationTracker.
    """

    def __init__(
        self,
        *,
        name: str,
        bounds,
        dimension: int,
        minmax: str,
        tracker: EvaluationTracker,
        metadata=None,
    ):
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "name must be a non-empty string."
            )

        if not isinstance(tracker, EvaluationTracker):
            raise TypeError(
                "tracker must be an EvaluationTracker instance."
            )

        if minmax not in ("min", "max"):
            raise ValueError(
                "minmax must be either 'min' or 'max'."
            )

        if tracker.minmax != minmax:
            raise ValueError(
                "Problem minmax must match the tracker's minmax."
            )

        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise TypeError(
                "bounds must contain exactly two elements: "
                "(lower, upper)."
            )

        dimension = _validate_dimension(dimension)

        lower, upper = validate_bounds(
            bounds[0],
            bounds[1],
            dimension,
        )

        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError(
                "metadata must be a dictionary or None."
            )

        self.objective_function = tracker.objective_function
        self.tracker = tracker
        self.metadata = (
            dict(metadata) if metadata is not None else {}
        )

        self.dimension = dimension
        self.name = name.strip()

        mealpy_bounds = FloatVar(
            lb=lower,
            ub=upper,
            name="decision_variables",
        )

        super().__init__(
            bounds=mealpy_bounds,
            minmax=minmax,
            name=self.name,
        )

        # Avoid Mealpy's automatic objective-function probe.
        self._n_objs = 1
        self.obj_weights = np.array([1.0])

    def obj_func(self, solution: np.ndarray) -> float:
        """Evaluate a solution through the shared tracker."""

        return self.tracker.evaluate(solution)


@dataclass
class TrialResult:
    """
    Stores the complete result of one optimization trial.

    The top-level structure follows FROZEN v1.0.
    The top-level structure follows TrialResult schema v1.1.
    Detailed nested validation and strict unknown-key checking
    are handled by ResultValidator.
    """

    identity: dict[str, Any]
    configuration: dict[str, Any]
    execution: dict[str, Any]
    optimization: dict[str, Any]
    budget: dict[str, Any]
    convergence: list[dict[str, Any]]
    environment: dict[str, Any]

    error: dict[str, Any] | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    schema_version: str = "1.1"

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the result into a plain Python dictionary.

        The schema_version field is always serialized.
        The error field is always serialized, including when None.
        Diagnostics is serialized as an empty dictionary by default.
        """

        return asdict(self)


@dataclass
class ExperimentResult:
    """
    Stores the execution summary and trial references
    of one experiment.

    The structure follows FROZEN v1.0.
    """

    experiment_id: str
    status: str
    execution_summary: dict[str, Any]
    timing: dict[str, Any]
    trial_results: list[dict[str, Any]]

    artifacts: dict[str, Any] = field(default_factory=dict)

    schema_version: str = "1.0"

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the result into a plain Python dictionary.

        The serialized structure contains experiment_id directly
        at the top level, not inside an identity dictionary.
        """

        return asdict(self)
