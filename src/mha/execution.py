
from __future__ import annotations

import pickle
import platform
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import PackageNotFoundError, version
from numbers import Integral
from typing import Any, Callable

import numpy as np
from mealpy import Optimizer

from mha.algorithms import AlgorithmRegistry
from mha.core import (
    EvaluationTracker,
    ExperimentResult,
    OptimizationProblem,
    TrialResult,
)
from mha.storage import ResultStore
from mha.validation import ResultValidator


# ---------------------------------------------------------------------
# Process worker
# ---------------------------------------------------------------------

def _execute_trial_worker(
    trial_runner: TrialRunner,
    trial_context: dict[str, Any],
) -> dict[str, Any]:
    """
    Top-level worker function required by multiprocessing spawn.

    The worker executes one trial and returns only serializable data.
    It never accesses ResultStore.
    """
    try:
        result = trial_runner.run(trial_context)
        return {
            "success": True,
            "result": result.to_dict(),
        }
    except Exception as exc:
        return {
            "success": False,
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
        }


# ---------------------------------------------------------------------
# TrialRunner
# ---------------------------------------------------------------------

class TrialRunner:
    """Executes one independent optimization trial."""

    def __init__(
        self,
        algorithm_registry: AlgorithmRegistry,
        problem_factory: Callable[
            [dict[str, Any], EvaluationTracker], OptimizationProblem
        ],
        validator: ResultValidator | None = None,
    ) -> None:
        if not isinstance(algorithm_registry, AlgorithmRegistry):
            raise TypeError(
                "algorithm_registry must be an AlgorithmRegistry instance."
            )

        if not callable(problem_factory):
            raise TypeError("problem_factory must be callable.")

        if validator is not None and not isinstance(validator, ResultValidator):
            raise TypeError("validator must be a ResultValidator instance.")

        self.algorithm_registry = algorithm_registry
        self.problem_factory = problem_factory
        self.validator = validator or ResultValidator()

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
        missing = required.difference(trial_context)

        if missing:
            raise ValueError(
                f"trial_context is missing required fields: {sorted(missing)}"
            )

        identity = trial_context["identity"]
        configuration = trial_context["configuration"]
        budget = trial_context["budget"]

        if not isinstance(identity, dict):
            raise TypeError("identity must be a dictionary.")

        required_identity = {
            "experiment_id",
            "trial_id",
            "algorithm",
            "problem",
            "seed",
        }
        missing_identity = required_identity.difference(identity)

        if missing_identity:
            raise ValueError(
                f"identity is missing required fields: {sorted(missing_identity)}"
            )

        for field in ("experiment_id", "trial_id", "algorithm", "problem"):
            value = identity[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"identity['{field}'] must be a non-empty string."
                )

        seed = identity["seed"]
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("identity['seed'] must be a non-negative integer.")

        if not isinstance(configuration, dict):
            raise TypeError("configuration must be a dictionary.")

        if "dimension" not in configuration or "minmax" not in configuration:
            raise ValueError(
                "configuration must contain 'dimension' and 'minmax'."
            )

        dimension = configuration["dimension"]
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, Integral)
            or dimension < 1
        ):
            raise ValueError("configuration['dimension'] must be positive.")

        if configuration["minmax"] not in ("min", "max"):
            raise ValueError("configuration['minmax'] must be 'min' or 'max'.")

        if not isinstance(budget, dict) or "max_fe" not in budget:
            raise ValueError("budget must contain 'max_fe'.")

        max_fe = budget["max_fe"]
        if (
            isinstance(max_fe, bool)
            or not isinstance(max_fe, Integral)
            or max_fe < 1
        ):
            raise ValueError("budget['max_fe'] must be a positive integer.")

        if not callable(trial_context["objective_function"]):
            raise TypeError("objective_function must be callable.")

        if not isinstance(trial_context["problem_data"], dict):
            raise TypeError("problem_data must be a dictionary.")

        return trial_context

    @staticmethod
    def _get_mealpy_version() -> str:
        try:
            return version("mealpy")
        except PackageNotFoundError:
            return "unknown"

    @staticmethod
    def _extract_internal_fe(
        optimizer: Optimizer | None,
    ) -> tuple[int, bool]:
        if optimizer is None:
            return 0, False

        candidates = [
            getattr(optimizer, "nfe", None),
            getattr(getattr(optimizer, "problem", None), "nfe", None),
        ]

        for value in candidates:
            if (
                isinstance(value, Integral)
                and not isinstance(value, bool)
                and value >= 0
            ):
                return int(value), True

        return 0, False

    def run(self, trial_context: dict[str, Any]) -> TrialResult:
        context = self._validate_context(trial_context)

        identity = dict(context["identity"])
        configuration = dict(context["configuration"])
        budget = dict(context["budget"])

        algorithm_name = identity["algorithm"]
        seed = int(identity["seed"])
        max_fe = int(budget["max_fe"])
        minmax = configuration["minmax"]

        algorithm_params = configuration.get("algorithm_params", {})
        if not isinstance(algorithm_params, dict):
            raise TypeError("algorithm_params must be a dictionary.")

        tracker = EvaluationTracker(
            objective_function=context["objective_function"],
            minmax=minmax,
        )

        optimizer: Optimizer | None = None
        start_time = time.perf_counter()
        error_info: dict[str, str] | None = None

        try:
            problem = self.problem_factory(context, tracker)

            if not isinstance(problem, OptimizationProblem):
                raise TypeError(
                    "problem_factory must return an OptimizationProblem."
                )

            if problem.tracker is not tracker:
                raise ValueError(
                    "The problem returned by problem_factory must use "
                    "the tracker provided by TrialRunner."
                )

            optimizer = self.algorithm_registry.create(
                algorithm_name,
                **algorithm_params,
            )

            optimizer.solve(
                problem,
                termination={"max_fe": max_fe},
                mode="single",
                seed=seed,
            )

        except Exception as exc:
            error_info = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }

        runtime_seconds = time.perf_counter() - start_time
        internal_fe, internal_fe_available = self._extract_internal_fe(optimizer)

        best_solution = (
            tracker.best_solution.tolist()
            if tracker.best_solution is not None
            else None
        )

        result = TrialResult(
            identity=identity,
            configuration=configuration,
            execution={
                "status": "failed" if error_info else "success",
                "runtime_seconds": float(runtime_seconds),
            },
            optimization={
                "best_fitness": tracker.best_fitness,
                "best_solution": best_solution,
            },
            budget={
                "requested_fe": max_fe,
                "actual_fe": tracker.fe_count,
                "internal_fe": internal_fe,
            },
            convergence=list(tracker.convergence),
            environment={
                "python_version": platform.python_version(),
                "python_implementation": platform.python_implementation(),
                "platform": platform.platform(),
                "mealpy_version": self._get_mealpy_version(),
            },
            error=error_info,
            diagnostics={
                "mealpy_internal_fe_available": internal_fe_available,
                "tracker_best_fitness": tracker.best_fitness,
                "tracker_fe_count": tracker.fe_count,
            },
        )

        self.validator.validate_trial(result)
        return result


# ---------------------------------------------------------------------
# ExperimentRunner
# ---------------------------------------------------------------------

class ExperimentRunner:
    """Manages sequential or process-based execution of one experiment."""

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

    @staticmethod
    def _validate_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary.")

        required_sections = {
            "experiment",
            "algorithm",
            "problem",
            "budget",
            "trials",
            "execution",
        }
        missing = required_sections.difference(metadata)

        if missing:
            raise ValueError(
                f"metadata is missing sections: {sorted(missing)}"
            )

        experiment = metadata["experiment"]
        algorithm = metadata["algorithm"]
        problem = metadata["problem"]
        budget = metadata["budget"]
        trials = metadata["trials"]
        execution = metadata["execution"]

        for name, section in (
            ("experiment", experiment),
            ("algorithm", algorithm),
            ("problem", problem),
            ("budget", budget),
            ("trials", trials),
            ("execution", execution),
        ):
            if not isinstance(section, dict):
                raise TypeError(f"metadata['{name}'] must be a dictionary.")

        for field in ("id", "name"):
            value = experiment.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"experiment['{field}'] must be a non-empty string."
                )

        ResultStore._validate_experiment_id(experiment["id"])

        if "campaign_id" in experiment:
            campaign_id = experiment["campaign_id"]
            if campaign_id is not None and (
                not isinstance(campaign_id, str) or not campaign_id.strip()
            ):
                raise ValueError(
                    "experiment['campaign_id'] must be a non-empty string or None."
                )

        algorithm_name = algorithm.get("name")
        if not isinstance(algorithm_name, str) or not algorithm_name.strip():
            raise ValueError("algorithm['name'] must be a non-empty string.")

        algorithm_params = algorithm.get("parameters", {})
        if not isinstance(algorithm_params, dict):
            raise TypeError("algorithm['parameters'] must be a dictionary.")

        problem_name = problem.get("name")
        if not isinstance(problem_name, str) or not problem_name.strip():
            raise ValueError("problem['name'] must be a non-empty string.")

        dimension = problem.get("dimension")
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, Integral)
            or dimension < 1
        ):
            raise ValueError("problem['dimension'] must be a positive integer.")

        if problem.get("minmax") not in ("min", "max"):
            raise ValueError("problem['minmax'] must be 'min' or 'max'.")

        if "bounds" not in problem:
            raise ValueError("problem must contain 'bounds'.")

        bounds = problem["bounds"]
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError("problem['bounds'] must contain lower and upper bounds.")

        if not isinstance(problem.get("metadata", {}), dict):
            raise TypeError("problem['metadata'] must be a dictionary.")

        max_fe = budget.get("max_fe")
        if (
            isinstance(max_fe, bool)
            or not isinstance(max_fe, Integral)
            or max_fe < 1
        ):
            raise ValueError("budget['max_fe'] must be a positive integer.")

        seeds = trials.get("seeds")
        if not isinstance(seeds, (list, tuple)) or not seeds:
            raise ValueError("trials['seeds'] must be a non-empty list.")

        normalized_seeds = []
        for seed in seeds:
            if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
                raise ValueError("Every trial seed must be a non-negative integer.")
            normalized_seeds.append(int(seed))

        if len(set(normalized_seeds)) != len(normalized_seeds):
            raise ValueError("Trial seeds must be unique.")

        mode = execution.get("mode")
        n_jobs = execution.get("n_jobs")

        if mode not in ("sequential", "parallel"):
            raise ValueError("execution['mode'] must be sequential or parallel.")

        if (
            isinstance(n_jobs, bool)
            or not isinstance(n_jobs, Integral)
            or n_jobs < 1
        ):
            raise ValueError("execution['n_jobs'] must be a positive integer.")

        if mode == "sequential" and n_jobs != 1:
            raise ValueError("Sequential execution requires n_jobs=1.")

        if mode == "parallel" and n_jobs < 2:
            raise ValueError("Parallel execution requires n_jobs>=2.")

        if execution.get("optimizer_mode") != "single":
            raise ValueError("optimizer_mode must be 'single'.")

        return metadata

    @staticmethod
    def _build_trial_context(
        metadata: dict[str, Any],
        seed: int,
        objective_function: Callable,
    ) -> dict[str, Any]:
        experiment = metadata["experiment"]
        algorithm = metadata["algorithm"]
        problem = metadata["problem"]

        return {
            "identity": {
                "experiment_id": experiment["id"],
                "trial_id": f"trial_{seed}",
                "algorithm": algorithm["name"],
                "problem": problem["name"],
                "seed": seed,
            },
            "configuration": {
                "dimension": int(problem["dimension"]),
                "minmax": problem["minmax"],
                "algorithm_params": dict(algorithm.get("parameters", {})),
            },
            "budget": {
                "max_fe": int(metadata["budget"]["max_fe"]),
            },
            "objective_function": objective_function,
            "problem_data": {
                "bounds": problem["bounds"],
                "metadata": dict(problem.get("metadata", {})),
            },
        }

    @staticmethod
    def _trial_status(result: dict[str, Any]) -> str:
        return result["execution"]["status"]

    @staticmethod
    def _build_counts(
        results: list[dict[str, Any]],
        total: int,
    ) -> dict[str, int]:
        counts = {
            "total": total,
            "success": 0,
            "failed": 0,
            "cancelled": 0,
            "interrupted": 0,
        }

        for result in results:
            status = ExperimentRunner._trial_status(result)
            if status not in counts or status == "total":
                raise ValueError(f"Unsupported trial status: {status}")
            counts[status] += 1

        return counts

    def _make_experiment_result(
        self,
        experiment_id: str,
        algorithm_name: str,
        status: str,
        results: list[dict[str, Any]],
        total_trials: int,
        start_time: float,
    ) -> ExperimentResult:
        ordered_results = sorted(
            results,
            key=lambda item: int(item["identity"]["seed"]),
        )

        trial_files = [
            f"trials/trial_{item['identity']['seed']}.json"
            for item in ordered_results
        ]

        return ExperimentResult(
            identity={
                "experiment_id": experiment_id,
                "algorithm": algorithm_name,
            },
            status=status,
            counts=self._build_counts(ordered_results, total_trials),
            timing={
                "runtime_seconds": float(time.perf_counter() - start_time),
            },
            trial_files=trial_files,
        )

    @staticmethod
    def _check_existing_trial(
        result: dict[str, Any],
        metadata: dict[str, Any],
        seed: int,
    ) -> None:
        identity = result["identity"]
        experiment = metadata["experiment"]
        algorithm = metadata["algorithm"]
        problem = metadata["problem"]

        expected = {
            "experiment_id": experiment["id"],
            "seed": seed,
            "algorithm": algorithm["name"],
            "problem": problem["name"],
        }

        for key, expected_value in expected.items():
            if identity.get(key) != expected_value:
                raise ValueError(
                    f"Existing trial has incompatible identity field '{key}'."
                )

        configuration = result["configuration"]

        if configuration.get("dimension") != problem["dimension"]:
            raise ValueError("Existing trial has an incompatible dimension.")

        if configuration.get("minmax") != problem["minmax"]:
            raise ValueError("Existing trial has an incompatible minmax setting.")

        if configuration.get("algorithm_params", {}) != algorithm.get(
            "parameters", {}
        ):
            raise ValueError("Existing trial has incompatible algorithm parameters.")

        if result["budget"]["requested_fe"] != metadata["budget"]["max_fe"]:
            raise ValueError("Existing trial has an incompatible FE budget.")

    def _make_worker_failure(
        self,
        context: dict[str, Any],
        error: dict[str, str],
    ) -> dict[str, Any]:
        """
        Convert a process/worker-level failure into a valid failed TrialResult.
        """
        identity = dict(context["identity"])
        configuration = dict(context["configuration"])
        max_fe = int(context["budget"]["max_fe"])

        result = TrialResult(
            identity=identity,
            configuration=configuration,
            execution={
                "status": "failed",
                "runtime_seconds": 0.0,
            },
            optimization={
                "best_fitness": None,
                "best_solution": None,
            },
            budget={
                "requested_fe": max_fe,
                "actual_fe": 0,
                "internal_fe": 0,
            },
            convergence=[],
            environment={
                "python_version": platform.python_version(),
                "python_implementation": platform.python_implementation(),
                "platform": platform.platform(),
                "mealpy_version": TrialRunner._get_mealpy_version(),
            },
            error=error,
            diagnostics={
                "worker_failure": True,
                "mealpy_internal_fe_available": False,
                "tracker_best_fitness": None,
                "tracker_fe_count": 0,
            },
        )

        self.validator.validate_trial(result)
        return result.to_dict()

    def _run_sequential(
        self,
        contexts: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        results = []

        for context in contexts:
            result = self.trial_runner.run(context)
            results.append(result.to_dict())

        return results

    def _run_parallel(
        self,
        contexts: list[dict[str, Any]],
        n_jobs: int,
    ) -> list[dict[str, Any]]:
        results_by_seed: dict[int, dict[str, Any]] = {}

        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            future_to_context = {
                executor.submit(
                    _execute_trial_worker,
                    self.trial_runner,
                    context,
                ): context
                for context in contexts
            }

            for future in as_completed(future_to_context):
                context = future_to_context[future]
                seed = int(context["identity"]["seed"])

                try:
                    worker_response = future.result()

                    if worker_response.get("success") is True:
                        trial_result = worker_response["result"]
                        self.validator.validate_trial(trial_result)
                    else:
                        trial_result = self._make_worker_failure(
                            context,
                            worker_response["error"],
                        )

                except Exception as exc:
                    trial_result = self._make_worker_failure(
                        context,
                        {
                            "type": type(exc).__name__,
                            "message": str(exc),
                            "traceback": traceback.format_exc(),
                        },
                    )

                results_by_seed[seed] = trial_result

        return [
            results_by_seed[seed]
            for seed in sorted(results_by_seed)
        ]

    def run(
        self,
        metadata: dict[str, Any],
        objective_function: Callable,
        *,
        resume: bool = False,
        retry_failed: bool = False,
    ) -> ExperimentResult:
        metadata = self._validate_metadata(metadata)

        if not callable(objective_function):
            raise TypeError("objective_function must be callable.")

        if not isinstance(resume, bool):
            raise TypeError("resume must be a boolean.")

        if not isinstance(retry_failed, bool):
            raise TypeError("retry_failed must be a boolean.")

        experiment_id = metadata["experiment"]["id"]
        algorithm_name = metadata["algorithm"]["name"]
        seeds = [int(seed) for seed in metadata["trials"]["seeds"]]

        execution = metadata["execution"]
        mode = execution["mode"]
        n_jobs = int(execution["n_jobs"])

        # Validate spawn/pickle compatibility before creating experiment files.
        if mode == "parallel":
            try:
                pickle.dumps((self.trial_runner, objective_function))
            except Exception as exc:
                raise TypeError(
                    "Parallel execution requires a picklable TrialRunner "
                    "and objective_function. Define functions at module level."
                ) from exc

        start_time = time.perf_counter()
        results_by_seed: dict[int, dict[str, Any]] = {}

        existing_seeds: set[int] = set()

        if resume:
            existing_files = self.result_store.list_trial_files(experiment_id)
            existing_seeds = {
                int(path.stem.removeprefix("trial_"))
                for path in existing_files
            }

        initial_result = self._make_experiment_result(
            experiment_id=experiment_id,
            algorithm_name=algorithm_name,
            status="running",
            results=[],
            total_trials=len(seeds),
            start_time=start_time,
        )
        self.result_store.save_experiment(
            initial_result,
            overwrite=resume,
        )

        pending_contexts = []

        # Reuse completed trials and prepare only trials that need execution.
        for seed in seeds:
            if resume and seed in existing_seeds:
                existing = self.result_store.load_trial(experiment_id, seed)
                self._check_existing_trial(existing, metadata, seed)

                old_status = self._trial_status(existing)
                should_retry = old_status != "success" and retry_failed

                if not should_retry:
                    results_by_seed[seed] = existing
                    continue

            pending_contexts.append(
                self._build_trial_context(
                    metadata=metadata,
                    seed=seed,
                    objective_function=objective_function,
                )
            )

        def persist_result(trial_result: dict[str, Any]) -> None:
            seed = int(trial_result["identity"]["seed"])

            self.result_store.save_trial(
                trial_result,
                overwrite=resume and seed in existing_seeds,
            )

            results_by_seed[seed] = trial_result

            current = self._make_experiment_result(
                experiment_id=experiment_id,
                algorithm_name=algorithm_name,
                status="running",
                results=list(results_by_seed.values()),
                total_trials=len(seeds),
                start_time=start_time,
            )
            self.result_store.save_experiment(current, overwrite=True)

        if mode == "sequential":
            for context in pending_contexts:
                result = self.trial_runner.run(context)
                persist_result(result.to_dict())

        else:
            # Results are returned in seed order, but persisted as each
            # completed future is received to avoid holding all results.
            with ProcessPoolExecutor(max_workers=n_jobs) as executor:
                future_to_context = {
                    executor.submit(
                        _execute_trial_worker,
                        self.trial_runner,
                        context,
                    ): context
                    for context in pending_contexts
                }

                for future in as_completed(future_to_context):
                    context = future_to_context[future]

                    try:
                        response = future.result()

                        if response.get("success") is True:
                            trial_result = response["result"]
                            self.validator.validate_trial(trial_result)
                        else:
                            trial_result = self._make_worker_failure(
                                context,
                                response["error"],
                            )

                    except Exception as exc:
                        trial_result = self._make_worker_failure(
                            context,
                            {
                                "type": type(exc).__name__,
                                "message": str(exc),
                                "traceback": traceback.format_exc(),
                            },
                        )

                    persist_result(trial_result)

        final_result = self._make_experiment_result(
            experiment_id=experiment_id,
            algorithm_name=algorithm_name,
            status="completed",
            results=list(results_by_seed.values()),
            total_trials=len(seeds),
            start_time=start_time,
        )

        self.validator.validate_experiment(final_result)
        self.result_store.save_experiment(final_result, overwrite=True)

        return final_result
