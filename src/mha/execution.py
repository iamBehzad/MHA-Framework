
from __future__ import annotations

import json
import pickle
import platform
import re
import time
import traceback

from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    wait,
)

from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from numbers import Integral, Real
from typing import Any, Callable

import numpy as np
from mealpy import Optimizer

from mha.algorithms import AlgorithmRegistry
from mha.diagnostics import (
    DiagnosticConfig,
    DiagnosticRecorder,
    MealpyDiagnosticAdapter,
)
from mha.core import (
    EvaluationTracker,
    ExperimentResult,
    OptimizationProblem,
    TrialResult,
    validate_bounds,
)
from mha.storage import ResultStore
from mha.validation import ResultValidator
import signal


# ---------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------

def _utc_now() -> str:
    """Return an offset-aware UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def _package_version(package_name: str) -> str:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "unknown"


def _environment_snapshot() -> dict[str, Any]:
    """Collect the environment of the process executing the Trial."""
    return {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "packages": {
            "mealpy": _package_version("mealpy"),
            "numpy": _package_version("numpy"),
            "scipy": _package_version("scipy"),
        },
        "system": {
            "os": platform.system(),
            "platform": platform.platform(),
            "architecture": platform.machine() or "unknown",
        },
    }


def _error_payload(
    exc: BaseException,
    stage: str,
) -> dict[str, str]:
    return {
        "type": type(exc).__name__,
        "message": str(exc) or type(exc).__name__,
        "traceback": traceback.format_exc(),
        "stage": stage,
    }


def _is_integer(value: Any, minimum: int = 0) -> bool:
    return (
        isinstance(value, Integral)
        and not isinstance(value, (bool, np.bool_))
        and value >= minimum
    )


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, (bool, np.bool_))
        and np.isfinite(float(value))
    )


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _check_exact_keys(
    data: dict,
    expected: set[str],
    section: str,
) -> None:
    if not isinstance(data, dict):
        raise TypeError(f"{section} must be a dictionary.")

    missing = expected - data.keys()
    unknown = data.keys() - expected

    if missing:
        raise ValueError(
            f"{section} is missing required fields: {sorted(missing)}"
        )

    if unknown:
        raise ValueError(
            f"{section} contains unknown fields: {sorted(unknown)}"
        )


def _validate_safe_id(value: Any, field: str) -> str:
    if not _is_non_empty_string(value):
        raise ValueError(f"{field} must be a non-empty string.")

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"{field} contains unsafe path characters.")

    reserved = {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }

    if value.split(".")[0].upper() in reserved:
        raise ValueError(f"{field} is a reserved filesystem name.")

    return value


def _validate_timestamp(value: Any, field: str) -> None:
    if not _is_non_empty_string(value):
        raise ValueError(f"{field} must be an ISO-8601 timestamp.")

    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"{field} must be an ISO-8601 timestamp."
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            f"{field} must include an explicit UTC offset."
        )


def _metadata_fingerprint(metadata: dict) -> str:
    """Canonical JSON representation used for resume compatibility."""
    try:
        return json.dumps(
            metadata,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Metadata must contain only JSON-compatible values."
        ) from exc


# ---------------------------------------------------------------------
# Process worker
# ---------------------------------------------------------------------

def _ignore_worker_sigint() -> None:
    """
    Prevent worker processes from receiving Ctrl+C.

    The main process exclusively handles KeyboardInterrupt
    and coordinates graceful shutdown.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)

def _execute_trial_worker(
    trial_runner: TrialRunner,
    trial_context: dict[str, Any],
) -> dict[str, Any]:
    """
    Top-level worker required by multiprocessing spawn.

    Workers never access ResultStore.

    Expected Trial-level exceptions are handled by TrialRunner.
    Unexpected exceptions are allowed to propagate to Future.result()
    and are treated as infrastructure/orchestration failures.
    """
    result = trial_runner.run(trial_context)

    return {
        "success": True,
        "result": result.to_dict(),
    }

# ---------------------------------------------------------------------
# TrialRunner
# ---------------------------------------------------------------------

class TrialRunner:
    """Executes one independent optimization Trial."""

    def __init__(
        self,
        algorithm_registry: AlgorithmRegistry,
        problem_factory: Callable[
            [dict[str, Any], EvaluationTracker],
            OptimizationProblem,
        ],
        validator: ResultValidator | None = None,
        diagnostic_config: DiagnosticConfig | None = None,
    ) -> None:

        if not isinstance(algorithm_registry, AlgorithmRegistry):
            raise TypeError(
                "algorithm_registry must be an AlgorithmRegistry instance."
            )

        if not callable(problem_factory):
            raise TypeError("problem_factory must be callable.")

        if validator is not None and not isinstance(
            validator, ResultValidator
        ):
            raise TypeError(
                "validator must be a ResultValidator instance."
            )

        if diagnostic_config is not None and not isinstance(
            diagnostic_config, DiagnosticConfig
        ):
            raise TypeError(
                "diagnostic_config must be a DiagnosticConfig or None."
            )

        self.algorithm_registry = algorithm_registry
        self.problem_factory = problem_factory
        self.validator = validator or ResultValidator()
        self.diagnostic_config = diagnostic_config

    @staticmethod
    def _validate_problem_contract(
        problem: OptimizationProblem,
        context: dict[str, Any],
        tracker: EvaluationTracker,
    ) -> None:
        """
        Validate the actual Problem against its Trial configuration.

        This validation is performed both during Experiment preflight
        and before every individual Trial optimization.
        """

        if not isinstance(problem, OptimizationProblem):
            raise TypeError(
                "Problem Factory must return an OptimizationProblem."
            )

        if problem.tracker is not tracker:
            raise ValueError(
                "The Problem must use the Tracker supplied by TrialRunner."
            )

        if not callable(tracker.objective_function):
            raise ValueError(
                "Problem Factory must bind an objective_function "
                "to the supplied Tracker."
            )

        if problem.objective_function is not tracker.objective_function:
            raise ValueError(
                "Problem objective_function must reference the objective "
                "bound to the supplied Tracker. Bind the objective before "
                "constructing OptimizationProblem."
            )


        configuration = context["configuration"]
        identity = context["identity"]

        dimension = int(configuration["dimension"])
        minmax = configuration["minmax"]
        expected_name = identity["problem"]

        if problem.dimension != dimension:
            raise ValueError(
                "Problem dimension does not match trial configuration."
            )

        if problem.minmax != minmax:
            raise ValueError(
                "Problem minmax does not match trial configuration."
            )

        if problem.name != expected_name:
            raise ValueError(
                "Problem name does not match trial configuration."
            )

        # Normalize the expected bounds.
        expected_bounds = context["problem_data"]["bounds"]

        if (
            not isinstance(expected_bounds, (tuple, list))
            or len(expected_bounds) != 2
        ):
            raise ValueError(
                "Trial configuration bounds must contain "
                "exactly lower and upper values."
            )

        expected_lower, expected_upper = validate_bounds(
            expected_bounds[0],
            expected_bounds[1],
            dimension,
        )

        # Extract the actual normalized bounds from Mealpy Problem.
        actual_lower, actual_upper = validate_bounds(
            problem.lb,
            problem.ub,
            dimension,
        )

        # Exact comparison after canonical normalization.
        if (
            actual_lower != expected_lower
            or actual_upper != expected_upper
        ):
            raise ValueError(
                "Problem bounds do not match trial configuration."
            )

    # -----------------------------------------------------------------
    # Context validation
    # -----------------------------------------------------------------

    @staticmethod
    def _validate_context(
        trial_context: dict[str, Any],
    ) -> dict[str, Any]:

        if not isinstance(trial_context, dict):
            raise TypeError("trial_context must be a dictionary.")

        required = {
            "identity",
            "configuration",
            "budget",
            "objective_function",
            "problem_data",
        }

        missing = required - trial_context.keys()

        if missing:
            raise ValueError(
                f"trial_context is missing fields: {sorted(missing)}"
            )

        identity = trial_context["identity"]
        configuration = trial_context["configuration"]
        budget = trial_context["budget"]
        problem_data = trial_context["problem_data"]

        if not isinstance(identity, dict):
            raise TypeError("identity must be a dictionary.")

        required_identity = {
            "experiment_id",
            "trial_id",
            "algorithm",
            "problem",
            "seed",
        }

        _check_exact_keys(
            identity,
            required_identity,
            "trial_context.identity",
        )

        for field in (
            "experiment_id",
            "trial_id",
            "algorithm",
            "problem",
        ):
            if not _is_non_empty_string(identity[field]):
                raise ValueError(
                    f"identity['{field}'] must be a non-empty string."
                )

        if not _is_integer(identity["seed"]):
            raise ValueError(
                "identity['seed'] must be a non-negative integer."
            )

        if not isinstance(configuration, dict):
            raise TypeError("configuration must be a dictionary.")

        if not {
            "dimension",
            "minmax",
            "algorithm_params",
        }.issubset(configuration):
            raise ValueError(
                "configuration must contain dimension, minmax "
                "and algorithm_params."
            )

        dimension = configuration["dimension"]

        if not _is_integer(dimension, minimum=1):
            raise ValueError(
                "configuration.dimension must be a positive integer."
            )

        if configuration["minmax"] not in ("min", "max"):
            raise ValueError(
                "configuration.minmax must be 'min' or 'max'."
            )

        if not isinstance(configuration["algorithm_params"], dict):
            raise TypeError("algorithm_params must be a dictionary.")

        if not isinstance(budget, dict) or "max_fe" not in budget:
            raise ValueError("budget must contain max_fe.")

        if not _is_integer(budget["max_fe"], minimum=1):
            raise ValueError("budget.max_fe must be a positive integer.")

        objective_function = trial_context["objective_function"]

        if (
            objective_function is not None
            and not callable(objective_function)
        ):
            raise TypeError(
                "objective_function must be callable or None."
            )

        if not isinstance(problem_data, dict):
            raise TypeError("problem_data must be a dictionary.")

        if "bounds" not in problem_data:
            raise ValueError("problem_data must contain bounds.")

        return trial_context

    # -----------------------------------------------------------------
    # Result helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _extract_internal_fe(
        optimizer: Optimizer | None,
    ) -> tuple[int, bool]:

        if optimizer is None:
            return 0, False

        candidates = [
            getattr(optimizer, "nfe", None),
            getattr(
                getattr(optimizer, "problem", None),
                "nfe",
                None,
            ),
        ]

        for value in candidates:
            if _is_integer(value):
                return int(value), True

        return 0, False

    @staticmethod
    def _build_result(
        context: dict[str, Any],
        tracker: EvaluationTracker,
        *,
        status: str,
        start_timestamp: str,
        end_timestamp: str,
        runtime: float,
        internal_fe: int,
        internal_fe_available: bool,
        error: dict[str, Any] | None,
        extra_diagnostics: dict[str, Any] | None = None,
    ) -> TrialResult:

        identity = context["identity"]
        configuration = context["configuration"]
        max_fe = int(context["budget"]["max_fe"])

        best_solution = (
            tracker.best_solution.tolist()
            if tracker.best_solution is not None
            else None
        )

        diagnostics = {
            "tracker_best_fitness": tracker.best_fitness,
            "tracker_fe_count": tracker.fe_count,
            "mealpy_internal_fe_available": internal_fe_available,
        }

        if tracker.diagnostic_recorder is not None:
            diagnostics.update(tracker.diagnostic_recorder.to_dict())
            if tracker.diagnostics_error is not None:
                diagnostics["optimization_diagnostics"]["metadata"][
                    "recording_error"
                ] = tracker.diagnostics_error

        if extra_diagnostics:
            diagnostics.update(extra_diagnostics)

        return TrialResult(
            identity={
                "experiment_id": identity["experiment_id"],
                "trial_id": identity["trial_id"],
                "seed": int(identity["seed"]),
            },
            configuration={
                "algorithm_name": identity["algorithm"],
                "problem_name": identity["problem"],
                "minmax": configuration["minmax"],
            },
            execution={
                "status": status,
                "start_timestamp": start_timestamp,
                "end_timestamp": end_timestamp,
                "runtime": float(runtime),
            },
            optimization={
                "best_fitness": tracker.best_fitness,
                "best_solution": best_solution,
            },
            budget={
                "requested_fe": max_fe,
                "actual_fe": int(tracker.fe_count),
                "internal_fe": int(internal_fe),
            },
            convergence=list(tracker.convergence),
            environment=_environment_snapshot(),
            error=error,
            diagnostics=diagnostics,
        )

    def make_worker_failure(
        self,
        context: dict[str, Any],
        error: dict[str, Any],
    ) -> dict[str, Any]:
        """Create a schema-compliant failed result for worker failures."""

        context = self._validate_context(context)

        tracker = EvaluationTracker(
            objective_function=context["objective_function"],
            minmax=context["configuration"]["minmax"],
        )

        start_timestamp = _utc_now()
        start_clock = time.perf_counter()

        result = self._build_result(
            context,
            tracker,
            status="failed",
            start_timestamp=start_timestamp,
            end_timestamp=_utc_now(),
            runtime=time.perf_counter() - start_clock,
            internal_fe=0,
            internal_fe_available=False,
            error={
                "type": error.get("type", "WorkerError"),
                "message": error.get("message", "Worker execution failed."),
                "traceback": error.get("traceback", ""),
                "stage": "initialization",
            },
            extra_diagnostics={"worker_failure": True},
        )

        self.validator.validate_trial(result)
        return result.to_dict()

    # -----------------------------------------------------------------
    # Trial execution
    # -----------------------------------------------------------------

    def run(self, trial_context: dict[str, Any]) -> TrialResult:

        context = self._validate_context(trial_context)

        identity = context["identity"]
        configuration = context["configuration"]

        algorithm_name = identity["algorithm"]
        seed = int(identity["seed"])
        minmax = configuration["minmax"]

        diagnostic_recorder = (
            DiagnosticRecorder(
                self.diagnostic_config,
                dimension=int(configuration["dimension"]),
                minmax=minmax,
            )
            if self.diagnostic_config is not None
            else None
        )

        tracker = EvaluationTracker(
            objective_function=context["objective_function"],
            minmax=minmax,
            diagnostic_recorder=diagnostic_recorder,
        )

        optimizer: Optimizer | None = None
        diagnostic_adapter: MealpyDiagnosticAdapter | None = None
        error_info = None
        status = "success"
        stage = "initialization"

        start_timestamp = _utc_now()
        start_clock = time.perf_counter()

        try:
            # Problem initialization
            problem = self.problem_factory(context, tracker)

            self._validate_problem_contract(
                problem,
                context,
                tracker,
            )

            # Optimizer initialization
            optimizer = self.algorithm_registry.create(
                algorithm_name,
                **configuration["algorithm_params"],
            )

            # Attach population diagnostics to this Trial's optimizer instance.
            if (
                diagnostic_recorder is not None
                and (
                    self.diagnostic_config.population_fitness
                    or self.diagnostic_config.agent_trajectory
                )
            ):
                diagnostic_adapter = MealpyDiagnosticAdapter(
                    diagnostic_recorder
                ).attach(optimizer)

            # Optimization
            stage = "optimization"

            optimizer.solve(
                problem,
                termination={
                    "max_fe": int(context["budget"]["max_fe"])
                },
                mode="single",
                seed=seed,
            )

            if tracker.best_fitness is None or tracker.best_solution is None:
                raise RuntimeError(
                    "Optimization finished without a valid objective evaluation."
                )

        except KeyboardInterrupt as exc:
            status = "interrupted"
            error_info = _error_payload(exc, stage)

        except Exception as exc:
            status = "failed"
            error_info = _error_payload(exc, stage)

        # Preserve adapter failures as diagnostics metadata only.
        if (
            diagnostic_adapter is not None
            and diagnostic_adapter.recording_error is not None
            and tracker.diagnostics_error is None
        ):
            tracker.diagnostics_error = diagnostic_adapter.recording_error

        # Finalization
        try:
            stage = "finalization"

            internal_fe, internal_fe_available = (
                self._extract_internal_fe(optimizer)
            )

            runtime = time.perf_counter() - start_clock
            end_timestamp = _utc_now()

            result = self._build_result(
                context,
                tracker,
                status=status,
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
                runtime=runtime,
                internal_fe=internal_fe,
                internal_fe_available=internal_fe_available,
                error=error_info,
            )

            self.validator.validate_trial(result)

        except Exception as exc:
            # Do not silently return an invalid TrialResult.
            if status == "success":
                error_info = _error_payload(exc, "finalization")
                status = "failed"

                internal_fe, internal_fe_available = (
                    self._extract_internal_fe(optimizer)
                )

                result = self._build_result(
                    context,
                    tracker,
                    status=status,
                    start_timestamp=start_timestamp,
                    end_timestamp=_utc_now(),
                    runtime=time.perf_counter() - start_clock,
                    internal_fe=internal_fe,
                    internal_fe_available=internal_fe_available,
                    error=error_info,
                )

                self.validator.validate_trial(result)
            else:
                raise

        return result


# ---------------------------------------------------------------------
# ExperimentRunner
# ---------------------------------------------------------------------

class ExperimentRunner:
    """
    Manages one Experiment.

    Storage is accessed only through the public ResultStore API.
    """

    METADATA_KEYS = {
        "schema_version",
        "experiment",
        "algorithm",
        "problem",
        "budget",
        "trials",
        "execution",
        "reproducibility",
        "environment",
    }

    def __init__(
        self,
        trial_runner: TrialRunner,
        result_store: ResultStore,
    ) -> None:

        if not isinstance(trial_runner, TrialRunner):
            raise TypeError("trial_runner must be a TrialRunner instance.")

        if not isinstance(result_store, ResultStore):
            raise TypeError("result_store must be a ResultStore instance.")

        self.trial_runner = trial_runner
        self.result_store = result_store
        self.validator = ResultValidator()

    # -----------------------------------------------------------------
    # Strict Metadata validation
    # -----------------------------------------------------------------

    @classmethod
    def _validate_metadata(
        cls,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:

        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary.")

        _check_exact_keys(
            metadata,
            cls.METADATA_KEYS,
            "metadata",
        )

        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary.")
        
        if metadata["schema_version"] != "1.0":
            raise ValueError("Unsupported metadata schema_version.")

        experiment = metadata["experiment"]
        algorithm = metadata["algorithm"]
        problem = metadata["problem"]
        budget = metadata["budget"]
        trials = metadata["trials"]
        execution = metadata["execution"]
        reproducibility = metadata["reproducibility"]
        environment = metadata["environment"]

        _check_exact_keys(
            experiment,
            {"id", "name", "description", "campaign_id", "created_at"},
            "metadata.experiment",
        )

        _validate_safe_id(experiment["id"], "experiment.id")
        _validate_safe_id(experiment["campaign_id"], "experiment.campaign_id")

        if not _is_non_empty_string(experiment["name"]):
            raise ValueError("experiment.name must be a non-empty string.")

        if not isinstance(experiment["description"], str):
            raise TypeError("experiment.description must be a string.")

        _validate_timestamp(
            experiment["created_at"],
            "experiment.created_at",
        )

        _check_exact_keys(
            algorithm,
            {
                "name",
                "module",
                "class",
                "package",
                "parameters",
                "source",
            },
            "metadata.algorithm",
        )

        for field in ("name", "module", "class"):
            if not _is_non_empty_string(algorithm[field]):
                raise ValueError(
                    f"algorithm.{field} must be a non-empty string."
                )

        _check_exact_keys(
            algorithm["package"],
            {"name", "version"},
            "metadata.algorithm.package",
        )

        for field in ("name", "version"):
            if not _is_non_empty_string(algorithm["package"][field]):
                raise ValueError(
                    f"algorithm.package.{field} must be a non-empty string."
                )

        if not isinstance(algorithm["parameters"], dict):
            raise TypeError("algorithm.parameters must be a dictionary.")

        source = algorithm["source"]

        if source is not None:
            if not isinstance(source, dict):
                raise TypeError("algorithm.source must be a dictionary or None.")

            allowed_source_keys = {
                "type",
                "repository",
                "commit",
                "version",
            }

            unknown = source.keys() - allowed_source_keys

            if unknown:
                raise ValueError(
                    f"algorithm.source contains unknown fields: {sorted(unknown)}"
                )

            for key, value in source.items():
                if value is not None and not _is_non_empty_string(value):
                    raise ValueError(
                        f"algorithm.source.{key} must be a non-empty string or None."
                    )

        _check_exact_keys(
            problem,
            {
                "name",
                "category",
                "objective",
                "minmax",
                "dimension",
                "bounds",
                "metadata",
            },
            "metadata.problem",
        )

        for field in ("name", "category", "objective"):
            if not _is_non_empty_string(problem[field]):
                raise ValueError(
                    f"problem.{field} must be a non-empty string."
                )

        if problem["minmax"] not in ("min", "max"):
            raise ValueError("problem.minmax must be 'min' or 'max'.")

        if not _is_integer(problem["dimension"], minimum=1):
            raise ValueError("problem.dimension must be a positive integer.")

        _check_exact_keys(
            problem["bounds"],
            {"lower", "upper"},
            "metadata.problem.bounds",
        )

        validate_bounds(
            problem["bounds"]["lower"],
            problem["bounds"]["upper"],
            int(problem["dimension"]),
        )

        if not isinstance(problem["metadata"], dict):
            raise TypeError("problem.metadata must be a dictionary.")

        _check_exact_keys(
            budget,
            {"type", "max_fe", "termination_policy"},
            "metadata.budget",
        )

        if budget["type"] != "function_evaluations":
            raise ValueError(
                "budget.type must be 'function_evaluations'."
            )

        if not _is_integer(budget["max_fe"], minimum=1):
            raise ValueError("budget.max_fe must be a positive integer.")

        if budget["termination_policy"] != "mealpy_native":
            raise ValueError(
                "budget.termination_policy must be 'mealpy_native'."
            )

        _check_exact_keys(
            trials,
            {"seeds"},
            "metadata.trials",
        )

        seeds = trials["seeds"]

        if not isinstance(seeds, list) or not seeds:
            raise ValueError("trials.seeds must be a non-empty list.")

        normalized_seeds = []

        for seed in seeds:
            if not _is_integer(seed):
                raise ValueError(
                    "Every trial seed must be a non-negative integer."
                )
            normalized_seeds.append(int(seed))

        if len(normalized_seeds) != len(set(normalized_seeds)):
            raise ValueError("Trial seeds must be unique.")

        _check_exact_keys(
            execution,
            {"mode", "n_jobs", "optimizer_mode"},
            "metadata.execution",
        )

        if execution["mode"] not in ("sequential", "parallel"):
            raise ValueError(
                "execution.mode must be 'sequential' or 'parallel'."
            )

        if not _is_integer(execution["n_jobs"], minimum=1):
            raise ValueError("execution.n_jobs must be a positive integer.")

        if execution["mode"] == "sequential" and execution["n_jobs"] != 1:
            raise ValueError("Sequential execution requires n_jobs=1.")

        if execution["mode"] == "parallel" and execution["n_jobs"] < 2:
            raise ValueError("Parallel execution requires n_jobs>=2.")

        if execution["optimizer_mode"] != "single":
            raise ValueError("execution.optimizer_mode must be 'single'.")

        _check_exact_keys(
            reproducibility,
            {
                "seed_policy",
                "seed_control",
                "rng_policy",
                "verification",
            },
            "metadata.reproducibility",
        )

        expected_reproducibility = {
            "seed_policy": "per_trial",
            "seed_control": "mealpy_optimizer",
            "rng_policy": "algorithm_dependent",
        }

        for key, expected in expected_reproducibility.items():
            if reproducibility[key] != expected:
                raise ValueError(
                    f"reproducibility.{key} must be {expected!r}."
                )

        if reproducibility["verification"] not in (
            "not_verified",
            "verified",
        ):
            raise ValueError(
                "reproducibility.verification must be "
                "'not_verified' or 'verified'."
            )

        _check_exact_keys(
            environment,
            {"python", "packages", "system"},
            "metadata.environment",
        )

        _check_exact_keys(
            environment["python"],
            {"version", "implementation"},
            "metadata.environment.python",
        )

        _check_exact_keys(
            environment["system"],
            {"os", "platform", "architecture"},
            "metadata.environment.system",
        )

        for section_name in ("python", "system"):
            for key, value in environment[section_name].items():
                if not _is_non_empty_string(value):
                    raise ValueError(
                        f"environment.{section_name}.{key} "
                        "must be a non-empty string."
                    )

        packages = environment["packages"]

        if not isinstance(packages, dict) or not packages:
            raise ValueError(
                "environment.packages must be a non-empty dictionary."
            )

        for package_name, package_version in packages.items():
            if not _is_non_empty_string(package_name):
                raise ValueError(
                    "environment package names must be non-empty strings."
                )

            if not _is_non_empty_string(package_version):
                raise ValueError(
                    f"environment.packages[{package_name!r}] "
                    "must be a non-empty version string."
                )

        # Validate JSON compatibility without modifying the input.
        _metadata_fingerprint(metadata)

        normalized = deepcopy(metadata)
        normalized["trials"]["seeds"] = normalized_seeds

        return normalized

    # -----------------------------------------------------------------
    # Trial context
    # -----------------------------------------------------------------

    @staticmethod
    def _build_trial_context(
        metadata: dict[str, Any],
        seed: int,
        objective_function: Callable | None,
    ) -> dict[str, Any]:

        experiment = metadata["experiment"]
        algorithm = metadata["algorithm"]
        problem = metadata["problem"]
        bounds = problem["bounds"]

        return {
            "identity": {
                "experiment_id": experiment["id"],
                "trial_id": f"trial_{seed}",
                "algorithm": algorithm["name"],
                "problem": problem["name"],
                "seed": int(seed),
            },
            "configuration": {
                "dimension": int(problem["dimension"]),
                "minmax": problem["minmax"],
                "algorithm_params": deepcopy(
                    algorithm["parameters"]
                ),
            },
            "budget": {
                "max_fe": int(metadata["budget"]["max_fe"]),
            },
            "objective_function": objective_function,
            "problem_data": {
                "bounds": (
                    bounds["lower"],
                    bounds["upper"],
                ),
                "metadata": deepcopy(problem["metadata"]),
            },
        }

    # -----------------------------------------------------------------
    # Preflight
    # -----------------------------------------------------------------

    def _preflight(
        self,
        metadata: dict[str, Any],
        objective_function: Callable | None,
    ) -> None:

        algorithm_config = metadata["algorithm"]
        algorithm_name = algorithm_config["name"]

        algorithm_class = self.trial_runner.algorithm_registry.get(
            algorithm_name
        )

        if algorithm_class.__module__ != algorithm_config["module"]:
            raise ValueError(
                "Registered algorithm module does not match metadata."
            )

        if algorithm_class.__name__ != algorithm_config["class"]:
            raise ValueError(
                "Registered algorithm class does not match metadata."
            )

        package_name = algorithm_config["package"]["name"]
        expected_version = algorithm_config["package"]["version"]

        installed_version = _package_version(package_name)

        if installed_version == "unknown":
            raise ValueError(
                f"Required algorithm package {package_name!r} is not installed."
            )

        if installed_version != expected_version:
            raise ValueError(
                f"Package version mismatch for {package_name!r}: "
                f"metadata={expected_version!r}, "
                f"installed={installed_version!r}."
            )

        # Constructor validation and a disposable Optimizer instance.
        self.trial_runner.algorithm_registry.preflight(
            algorithm_name,
            algorithm_config["parameters"],
        )

        # Validate Problem Factory without evaluating the objective.
        first_seed = metadata["trials"]["seeds"][0]

        context = self._build_trial_context(
            metadata,
            first_seed,
            objective_function,
        )

        tracker = EvaluationTracker(
            objective_function=objective_function,
            minmax=metadata["problem"]["minmax"],
        )

        problem = self.trial_runner.problem_factory(
            context,
            tracker,
        )

        self.trial_runner._validate_problem_contract(
            problem,
            context,
            tracker,
        )

        if metadata["execution"]["mode"] == "parallel":
            try:
                pickle.dumps(
                    (self.trial_runner, objective_function)
                )
            except Exception as exc:
                raise TypeError(
                    "Parallel execution requires a picklable "
                    "TrialRunner and objective_function. "
                    "Define functions at module level."
                ) from exc

    # -----------------------------------------------------------------
    # ExperimentResult creation
    # -----------------------------------------------------------------

    @staticmethod
    def _build_summary(
        results: list[dict[str, Any]],
        total_trials: int,
    ) -> dict[str, int]:

        counts = {
            "total_trials": int(total_trials),
            "finished_trials": len(results),
            "successful_trials": 0,
            "failed_trials": 0,
            "cancelled_trials": 0,
            "interrupted_trials": 0,
        }

        for result in results:
            status = result["execution"]["status"]

            field = {
                "success": "successful_trials",
                "failed": "failed_trials",
                "cancelled": "cancelled_trials",
                "interrupted": "interrupted_trials",
            }.get(status)

            if field is None:
                raise ValueError(
                    f"Unsupported Trial status: {status!r}."
                )

            counts[field] += 1

        return counts

    @staticmethod
    def _build_trial_references(
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        ordered = sorted(
            results,
            key=lambda item: int(item["identity"]["seed"]),
        )

        return [
            {
                "trial_id": item["identity"]["trial_id"],
                "seed": int(item["identity"]["seed"]),
                "status": item["execution"]["status"],
                "result_file": (
                    f"trials/trial_{item['identity']['seed']}.json"
                ),
            }
            for item in ordered
        ]

    def _make_experiment_result(
        self,
        metadata: dict[str, Any],
        status: str,
        results: list[dict[str, Any]],
        start_timestamp: str,
        start_clock: float,
    ) -> ExperimentResult:

        return ExperimentResult(
            experiment_id=metadata["experiment"]["id"],
            status=status,
            execution_summary=self._build_summary(
                results,
                len(metadata["trials"]["seeds"]),
            ),
            timing={
                "start_timestamp": start_timestamp,
                "end_timestamp": _utc_now(),
                "runtime": float(time.perf_counter() - start_clock),
            },
            trial_results=self._build_trial_references(results),
            artifacts={
                "trial_directory": "trials",
            },
        )

    # -----------------------------------------------------------------
    # Existing Trial compatibility
    # -----------------------------------------------------------------

    def _check_existing_trial(
        self,
        result: dict[str, Any],
        metadata: dict[str, Any],
        seed: int,
    ) -> None:

        self.result_store.validator.validate_trial_compatibility(
            trial=result,
            metadata=metadata,
            expected_seed=seed,
        )


    # -----------------------------------------------------------------
    # Sequential / Parallel unified execution
    # -----------------------------------------------------------------


    def _iter_results(
        self,
        contexts: list[dict[str, Any]],
        mode: str,
        n_jobs: int,
    ):
        """
        Yield Trial dictionaries from sequential or parallel execution.

        Parallel execution uses bounded submission:
        at most n_jobs Futures are active at any time.

        On KeyboardInterrupt:
        - no new Trials are submitted;
        - pending Futures are cancelled;
        - running Workers are allowed to finish;
        - completed Worker results are collected before interruption
          is propagated to ExperimentRunner.
        """

        if mode == "sequential":
            for context in contexts:
                result = self.trial_runner.run(context)
                yield result.to_dict()

            return

        executor = ProcessPoolExecutor(
            max_workers=n_jobs,
            initializer=_ignore_worker_sigint,
        )
        future_to_context = {}
        next_context_index = 0
        interrupted = False

        def submit_next() -> bool:
            nonlocal next_context_index

            if next_context_index >= len(contexts):
                return False

            context = contexts[next_context_index]

            future = executor.submit(
                _execute_trial_worker,
                self.trial_runner,
                context,
            )

            future_to_context[future] = context
            next_context_index += 1

            return True

        def collect_result(future) -> dict[str, Any]:
            response = future.result()

            if not isinstance(response, dict):
                raise TypeError(
                    "Worker must return a dictionary response."
                )

            if response.get("success") is not True:
                raise RuntimeError(
                    "Worker returned an unsuccessful execution response."
                )

            trial_result = response.get("result")

            self.validator.validate_trial(trial_result)

            return trial_result

        try:
            # Initially submit no more than n_jobs Trials.
            for _ in range(min(n_jobs, len(contexts))):
                submit_next()

            while future_to_context:

                try:
                    completed, _ = wait(
                        tuple(future_to_context),
                        return_when=FIRST_COMPLETED,
                    )

                except KeyboardInterrupt:
                    interrupted = True
                    break

                for future in completed:
                    future_to_context.pop(future)

                    trial_result = collect_result(future)

                    yield trial_result

                    # Submit replacement work only after a result
                    # has been yielded to the main process.
                    submit_next()

        except KeyboardInterrupt:
            interrupted = True

        finally:
            # Cancel Futures that have not started.
            for future in future_to_context:
                if not future.done():
                    future.cancel()

            # Running Workers are allowed to finish.
            executor.shutdown(
                wait=True,
                cancel_futures=True,
            )

        if interrupted:
            # Collect results from Workers that were already running
            # when the interruption occurred.
            for future in list(future_to_context):
                if future.cancelled():
                    continue

                trial_result = collect_result(future)

                yield trial_result

            # Let ExperimentRunner persist the interrupted state.
            raise KeyboardInterrupt

    # -----------------------------------------------------------------
    # Persistence helpers
    # -----------------------------------------------------------------

    def _save_experiment_snapshot(
        self,
        metadata: dict[str, Any],
        status: str,
        results: list[dict[str, Any]],
        start_timestamp: str,
        start_clock: float,
    ) -> ExperimentResult:

        result = self._make_experiment_result(
            metadata=metadata,
            status=status,
            results=results,
            start_timestamp=start_timestamp,
            start_clock=start_clock,
        )

        self.validator.validate_experiment(result)

        self.result_store.save_experiment_result(
            result,
            campaign_id=metadata["experiment"]["campaign_id"],
            overwrite=True,
        )

        return result

    def _load_existing_trials(
        self,
        metadata: dict[str, Any],
    ) -> tuple[dict[int, dict[str, Any]], set[int]]:

        campaign_id = metadata["experiment"]["campaign_id"]
        experiment_id = metadata["experiment"]["id"]
        expected_seeds = set(metadata["trials"]["seeds"])

        inspection = self.result_store.inspect_experiment(
            campaign_id,
            experiment_id,
        )

        if inspection["extra_trial_files"]:
            raise ValueError(
                "Unexpected files found in trials directory: "
                f"{inspection['extra_trial_files']}"
            )

        if inspection["temporary_files"]:
            raise ValueError(
                "Temporary files found in trials directory: "
                f"{inspection['temporary_files']}"
            )

        loaded: dict[int, dict[str, Any]] = {}

        for trial in self.result_store.load_trials(
            campaign_id,
            experiment_id,
        ):
            seed = int(trial["identity"]["seed"])

            if seed not in expected_seeds:
                raise ValueError(
                    f"Unexpected existing Trial seed: {seed}."
                )

            self._check_existing_trial(
                trial,
                metadata,
                seed,
            )

            if seed in loaded:
                raise ValueError(
                    f"Duplicate existing Trial for seed {seed}."
                )

            loaded[seed] = trial

        return loaded, set(loaded)

    # -----------------------------------------------------------------
    # Main Experiment lifecycle
    # -----------------------------------------------------------------

    def run(
        self,
        metadata: dict[str, Any],
        objective_function: Callable | None = None,
        *,
        resume: bool = False,
        retry_failed: bool = False,
    ) -> ExperimentResult:

        metadata = self._validate_metadata(metadata)

        if (
            objective_function is not None
            and not callable(objective_function)
        ):
            raise TypeError(
                "objective_function must be callable or None."
            )

        if not isinstance(resume, bool):
            raise TypeError("resume must be a boolean.")

        if not isinstance(retry_failed, bool):
            raise TypeError("retry_failed must be a boolean.")

        experiment = metadata["experiment"]
        campaign_id = experiment["campaign_id"]
        experiment_id = experiment["id"]

        # All configuration and runtime preflight checks happen
        # before creating Experiment artifacts.
        self._preflight(metadata, objective_function)

        inspection = self.result_store.inspect_experiment(
            campaign_id,
            experiment_id,
        )

        metadata_exists = inspection["metadata_exists"]
        has_other_artifacts = (
            inspection["experiment_result_exists"]
            or inspection["trial_directory_exists"]
            and bool(
                inspection["trial_files"]
                or inspection["extra_trial_files"]
                or inspection["temporary_files"]
            )
        )

        if metadata_exists:
            if not resume:
                raise FileExistsError(
                    "Experiment already exists. Use resume=True "
                    "to continue it."
                )

            stored_metadata = self.result_store.load_metadata(
                campaign_id,
                experiment_id,
            )

            if (
                _metadata_fingerprint(stored_metadata)
                != _metadata_fingerprint(metadata)
            ):
                raise ValueError(
                    "Cannot resume: supplied Metadata differs from "
                    "the immutable stored Experiment configuration."
                )

        else:
            if has_other_artifacts:
                raise ValueError(
                    "Experiment artifacts exist without experiment.json. "
                    "Manual inspection or recovery is required."
                )

            self.result_store.save_metadata(
                metadata,
                overwrite=False,
            )

        existing_results: dict[int, dict[str, Any]] = {}
        existing_seeds: set[int] = set()

        if resume:
            existing_results, existing_seeds = (
                self._load_existing_trials(metadata)
            )

        results_by_seed = dict(existing_results)

        pending_contexts = []

        for seed in metadata["trials"]["seeds"]:
            existing = existing_results.get(seed)

            if existing is not None:
                old_status = existing["execution"]["status"]

                should_retry = (
                    old_status != "success"
                    and retry_failed
                )

                if not should_retry:
                    continue

            pending_contexts.append(
                self._build_trial_context(
                    metadata,
                    seed,
                    objective_function,
                )
            )

        start_timestamp = _utc_now()
        start_clock = time.perf_counter()

        # Persist the initial running state before starting any Trial.
        self._save_experiment_snapshot(
            metadata,
            "running",
            list(results_by_seed.values()),
            start_timestamp,
            start_clock,
        )

        mode = metadata["execution"]["mode"]
        n_jobs = int(metadata["execution"]["n_jobs"])

        final_status = "completed"

        try:
            for trial_result in self._iter_results(
                pending_contexts,
                mode,
                n_jobs,
            ):
                self.validator.validate_trial(trial_result)

                seed = int(trial_result["identity"]["seed"])

                self.result_store.save_trial(
                    trial_result,
                    campaign_id=campaign_id,
                    overwrite=seed in existing_seeds,
                )

                results_by_seed[seed] = trial_result

                existing_seeds.add(seed)

                if trial_result["execution"]["status"] == "interrupted":
                    final_status = "interrupted"

                snapshot_status = (
                    "interrupted"
                    if final_status == "interrupted"
                    else "running"
                )

                self._save_experiment_snapshot(
                    metadata,
                    snapshot_status,
                    list(results_by_seed.values()),
                    start_timestamp,
                    start_clock,
                )

                if final_status == "interrupted":
                    break

        except KeyboardInterrupt:
            final_status = "interrupted"

        except Exception:
            final_status = "failed"

            # Preserve the latest known state before propagating
            # an orchestration or storage exception.
            try:
                self._save_experiment_snapshot(
                    metadata,
                    final_status,
                    list(results_by_seed.values()),
                    start_timestamp,
                    start_clock,
                )
            except Exception:
                pass

            raise

        # A completed Experiment must account for every configured Trial.
        if final_status == "completed":
            if len(results_by_seed) != len(metadata["trials"]["seeds"]):
                final_status = "interrupted"

        final_result = self._save_experiment_snapshot(
            metadata,
            final_status,
            list(results_by_seed.values()),
            start_timestamp,
            start_clock,
        )

        return final_result
