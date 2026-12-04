
import platform
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import pytest

from mealpy import DE

from mha.algorithms import AlgorithmRegistry
from mha.diagnostics import DiagnosticConfig
from mha.core import EvaluationTracker, OptimizationProblem
from mha.execution import ExperimentRunner, TrialRunner
from mha.storage import ResultStore
from mha.validation import ResultValidator

from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool

import mha.execution as execution_module

import json

# ---------------------------------------------------------------------
# Module-level functions
# Required for Windows multiprocessing spawn
# ---------------------------------------------------------------------
class RegistryIntegrationDE(DE.OriginalDE):
    """Custom optimizer for Registry-TrialRunner integration testing."""

    def __init__(
        self,
        epoch: int = 10,
        pop_size: int = 10,
        research_parameter: int = 17,
    ):
        if research_parameter != 17:
            raise ValueError(
                "Invalid research_parameter."
            )

        self.research_parameter = research_parameter

        super().__init__(
            epoch=epoch,
            pop_size=pop_size,
        )


def sphere_function(solution):
    return float(np.sum(np.asarray(solution) ** 2))


def failing_sphere_function(solution):
    raise RuntimeError("Intentional objective failure.")


def make_problem(trial_context, tracker):
    return OptimizationProblem(
        name=trial_context["identity"]["problem"],
        bounds=trial_context["problem_data"]["bounds"],
        dimension=trial_context["configuration"]["dimension"],
        minmax=trial_context["configuration"]["minmax"],
        tracker=tracker,
        metadata=trial_context["problem_data"].get("metadata", {}),
    )


def failing_problem_factory(trial_context, tracker):
    raise RuntimeError("Intentional Problem Factory failure.")


def wrong_tracker_factory(trial_context, tracker):
    another_tracker = EvaluationTracker(
        objective_function=trial_context["objective_function"],
        minmax=trial_context["configuration"]["minmax"],
    )

    return make_problem(trial_context, another_tracker)


def wrong_bounds_factory(trial_context, tracker):
    return OptimizationProblem(
        name=trial_context["identity"]["problem"],
        bounds=(-100, 100),
        dimension=trial_context["configuration"]["dimension"],
        minmax=trial_context["configuration"]["minmax"],
        tracker=tracker,
    )


def seed_dependent_bounds_factory(trial_context, tracker):
    seed = trial_context["identity"]["seed"]

    bounds = (
        (-10, 10)
        if seed == 42
        else (-100, 100)
    )

    return OptimizationProblem(
        name=trial_context["identity"]["problem"],
        bounds=bounds,
        dimension=trial_context["configuration"]["dimension"],
        minmax=trial_context["configuration"]["minmax"],
        tracker=tracker,
    )


def factory_driven_problem(trial_context, tracker):
    benchmark = SphereBenchmark()

    tracker.bind_objective_function(
        benchmark.evaluate
    )

    return OptimizationProblem(
        name=trial_context["identity"]["problem"],
        bounds=trial_context["problem_data"]["bounds"],
        dimension=trial_context["configuration"]["dimension"],
        minmax=trial_context["configuration"]["minmax"],
        tracker=tracker,
        metadata=trial_context["problem_data"].get("metadata", {}),
    )


class SphereBenchmark:
    def __init__(self):
        self.n_fe = 0

    def evaluate(self, solution):
        self.n_fe += 1
        return float(np.sum(np.asarray(solution) ** 2))
    
    
    
def test_factory_driven_objective_execution(store):
    registry = AlgorithmRegistry()
    registry.register("DE", DE.OriginalDE)

    custom_trial_runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=factory_driven_problem,
    )

    runner = ExperimentRunner(
        trial_runner=custom_trial_runner,
        result_store=store,
    )

    metadata = make_metadata(
        seeds=(42,),
        max_fe=40,
    )

    result = runner.run(metadata)

    assert result.status == "completed"
    assert result.execution_summary["successful_trials"] == 1

    saved_trials = store.load_trials(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    assert len(saved_trials) == 1

    trial = saved_trials[0]

    assert trial["execution"]["status"] == "success"
    assert trial["optimization"]["best_fitness"] is not None
    assert trial["optimization"]["best_solution"] is not None

    assert (
        trial["budget"]["actual_fe"]
        == len(trial["convergence"])
    )

    assert trial["budget"]["actual_fe"] >= 40

    assert ResultValidator().validate_trial(trial)    
    
    
def test_factory_must_bind_objective_before_problem_creation(
    store,
):
    registry = AlgorithmRegistry()
    registry.register("DE", DE.OriginalDE)

    runner = ExperimentRunner(
        trial_runner=TrialRunner(
            algorithm_registry=registry,
            problem_factory=make_problem,
        ),
        result_store=store,
    )

    metadata = make_metadata(seeds=(42,))

    with pytest.raises(
        ValueError,
        match="Problem Factory must bind an objective_function",
    ):
        runner.run(metadata)
        
        
# ---------------------------------------------------------------------
# Metadata builder
# ---------------------------------------------------------------------

def make_environment():
    return {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "packages": {
            "mealpy": version("mealpy"),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
        },
        "system": {
            "os": platform.system(),
            "platform": platform.platform(),
            "architecture": platform.machine() or "unknown",
        },
    }


def make_metadata(
    seeds=(42, 43),
    max_fe=40,
    mode="sequential",
    n_jobs=1,
):
    algorithm_class = DE.OriginalDE

    return {
        "schema_version": "1.0",

        "experiment": {
            "id": "sphere_de_experiment",
            "name": "Sphere optimization using DE",
            "description": "ExperimentRunner integration test",
            "campaign_id": "sphere_campaign",
            "created_at": "2026-11-28T10:00:00+00:00",
        },

        "algorithm": {
            "name": "DE",
            "module": algorithm_class.__module__,
            "class": algorithm_class.__name__,
            "package": {
                "name": "mealpy",
                "version": version("mealpy"),
            },
            "parameters": {
                "epoch": 10,
                "pop_size": 10,
            },
            "source": None,
        },

        "problem": {
            "name": "Sphere",
            "category": "benchmark",
            "objective": "Sphere",
            "minmax": "min",
            "dimension": 10,
            "bounds": {
                "lower": -10,
                "upper": 10,
            },
            "metadata": {},
        },

        "budget": {
            "type": "function_evaluations",
            "max_fe": max_fe,
            "termination_policy": "mealpy_native",
        },

        "trials": {
            "seeds": list(seeds),
        },

        "execution": {
            "mode": mode,
            "n_jobs": n_jobs,
            "optimizer_mode": "single",
        },

        "reproducibility": {
            "seed_policy": "per_trial",
            "seed_control": "mealpy_optimizer",
            "rng_policy": "algorithm_dependent",
            "verification": "not_verified",
        },

        "environment": make_environment(),
    }


# ---------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def registry():
    result = AlgorithmRegistry()
    result.register("DE", DE.OriginalDE)
    return result


@pytest.fixture
def trial_runner(registry):
    return TrialRunner(
        algorithm_registry=registry,
        problem_factory=make_problem,
    )


@pytest.fixture
def store(tmp_path):
    return ResultStore(root_dir=tmp_path / "results")


@pytest.fixture
def experiment_runner(trial_runner, store):
    return ExperimentRunner(
        trial_runner=trial_runner,
        result_store=store,
    )


def make_context(
    objective_function=sphere_function,
    max_fe=40,
    seed=42,
):
    return {
        "identity": {
            "experiment_id": "sphere_de_experiment",
            "trial_id": f"trial_{seed}",
            "algorithm": "DE",
            "problem": "Sphere",
            "seed": seed,
        },
        "configuration": {
            "dimension": 10,
            "minmax": "min",
            "algorithm_params": {
                "epoch": 10,
                "pop_size": 10,
            },
        },
        "budget": {
            "max_fe": max_fe,
        },
        "objective_function": objective_function,
        "problem_data": {
            "bounds": (-10, 10),
            "metadata": {},
        },
    }


# ---------------------------------------------------------------------
# TrialRunner: successful execution
# ---------------------------------------------------------------------

def test_trial_runner_executes_real_mealpy_algorithm(trial_runner):
    result = trial_runner.run(make_context())

    assert result.execution["status"] == "success"

    assert result.identity == {
        "experiment_id": "sphere_de_experiment",
        "trial_id": "trial_42",
        "seed": 42,
    }

    assert result.configuration == {
        "algorithm_name": "DE",
        "problem_name": "Sphere",
        "minmax": "min",
    }

    assert result.optimization["best_fitness"] is not None
    assert len(result.optimization["best_solution"]) == 10

    assert np.isfinite(result.optimization["best_fitness"])
    assert np.all(
        np.isfinite(result.optimization["best_solution"])
    )

    assert result.budget["actual_fe"] >= result.budget["requested_fe"]
    assert result.budget["actual_fe"] == len(result.convergence)

    assert result.execution["runtime"] >= 0

    start = datetime.fromisoformat(
        result.execution["start_timestamp"]
    )
    end = datetime.fromisoformat(
        result.execution["end_timestamp"]
    )

    assert start.tzinfo is not None
    assert end.tzinfo is not None
    assert end >= start


def test_trial_result_passes_validator(trial_runner):
    result = trial_runner.run(make_context())

    assert ResultValidator().validate_trial(result) is True


def test_trial_environment_uses_nested_schema(trial_runner):
    result = trial_runner.run(make_context())

    assert set(result.environment) == {
        "python",
        "packages",
        "system",
    }

    assert "version" in result.environment["python"]
    assert "mealpy" in result.environment["packages"]
    assert "architecture" in result.environment["system"]


def test_tracker_counts_all_successful_objective_calls(trial_runner):
    calls = {"count": 0}

    def counted_sphere(solution):
        calls["count"] += 1
        return sphere_function(solution)

    result = trial_runner.run(
        make_context(objective_function=counted_sphere)
    )

    assert result.execution["status"] == "success"
    assert calls["count"] == result.budget["actual_fe"]
    assert result.budget["actual_fe"] == len(result.convergence)


def test_trial_runner_executes_custom_registered_optimizer():
    registry = AlgorithmRegistry()

    registry.register(
        "CustomDE",
        RegistryIntegrationDE,
    )

    runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=make_problem,
    )

    context = make_context()

    context["identity"]["algorithm"] = "CustomDE"

    context["configuration"]["algorithm_params"] = {
        "epoch": 10,
        "pop_size": 10,
        "research_parameter": 17,
    }

    result = runner.run(context)

    assert result.execution["status"] == "success"

    assert result.configuration["algorithm_name"] == "CustomDE"

    assert result.optimization["best_fitness"] is not None
    assert result.optimization["best_solution"] is not None

    assert result.budget["actual_fe"] >= result.budget["requested_fe"]

    assert len(result.convergence) == result.budget["actual_fe"]

    assert ResultValidator().validate_trial(result)

# ---------------------------------------------------------------------
# TrialRunner: failures
# ---------------------------------------------------------------------

def test_failed_objective_produces_failed_trial(trial_runner):
    result = trial_runner.run(
        make_context(objective_function=failing_sphere_function)
    )

    assert result.execution["status"] == "failed"
    assert result.error["type"] == "RuntimeError"
    assert result.error["stage"] == "optimization"

    assert result.budget["actual_fe"] == 1
    assert result.convergence == []
    assert result.optimization["best_fitness"] is None
    assert result.optimization["best_solution"] is None

    assert ResultValidator().validate_trial(result)


def test_problem_factory_failure_produces_failed_trial(registry):
    runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=failing_problem_factory,
    )

    result = runner.run(make_context())

    assert result.execution["status"] == "failed"
    assert result.error["type"] == "RuntimeError"
    assert result.error["stage"] == "initialization"
    assert result.budget["actual_fe"] == 0

    assert ResultValidator().validate_trial(result)


def test_problem_factory_must_use_supplied_tracker(registry):
    runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=wrong_tracker_factory,
    )

    result = runner.run(make_context())

    assert result.execution["status"] == "failed"
    assert result.error["type"] == "ValueError"
    assert result.error["stage"] == "initialization"


def test_unknown_algorithm_produces_failed_trial(registry):
    runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=make_problem,
    )

    context = make_context()
    context["identity"]["algorithm"] = "UNKNOWN"

    result = runner.run(context)

    assert result.execution["status"] == "failed"
    assert result.error["type"] == "KeyError"
    assert result.error["stage"] == "initialization"
    assert result.budget["actual_fe"] == 0



def test_failed_objective_preserves_previous_best(trial_runner):
    calls = {"count": 0}

    def partially_failing_sphere(solution):
        calls["count"] += 1

        if calls["count"] == 4:
            raise RuntimeError("Intentional failure after valid evaluations.")

        # Return controlled values to verify best preservation.
        return float(calls["count"] * 10)

    result = trial_runner.run(
        make_context(
            objective_function=partially_failing_sphere,
            max_fe=40,
        )
    )

    assert result.execution["status"] == "failed"
    assert result.error["type"] == "RuntimeError"
    assert result.error["stage"] == "optimization"

    # All objective calls, including the failed one, count as FE.
    assert result.budget["actual_fe"] == 4

    # Only successful evaluations produce convergence records.
    assert len(result.convergence) == 3
    assert [item["fe"] for item in result.convergence] == [1, 2, 3]

    # The best result from the successful evaluations must survive.
    assert result.optimization["best_fitness"] == 10.0
    assert result.optimization["best_solution"] is not None

    assert result.convergence[-1]["best_fitness"] == 10.0

    assert ResultValidator().validate_trial(result)



def test_trial_runner_handles_keyboard_interrupt(trial_runner):
    calls = {"count": 0}

    def interrupting_sphere(solution):
        calls["count"] += 1

        if calls["count"] == 4:
            raise KeyboardInterrupt

        return float(calls["count"] * 10)

    result = trial_runner.run(
        make_context(
            objective_function=interrupting_sphere,
            max_fe=40,
        )
    )

    assert result.execution["status"] == "interrupted"
    assert result.error["type"] == "KeyboardInterrupt"
    assert result.error["stage"] == "optimization"

    # The interrupted objective call must still count.
    assert result.budget["actual_fe"] == 4

    # Only the three completed evaluations appear in convergence.
    assert len(result.convergence) == 3
    assert [item["fe"] for item in result.convergence] == [1, 2, 3]

    # The best result must be preserved.
    assert result.optimization["best_fitness"] == 10.0
    assert result.optimization["best_solution"] is not None

    assert result.convergence[-1]["best_fitness"] == 10.0

    assert ResultValidator().validate_trial(result)


# ---------------------------------------------------------------------
# TrialRunner: context validation
# ---------------------------------------------------------------------

def test_invalid_context_is_rejected(trial_runner):
    context = make_context()
    del context["identity"]["seed"]

    with pytest.raises(ValueError, match="seed"):
        trial_runner.run(context)


def test_invalid_max_fe_is_rejected(trial_runner):
    with pytest.raises(ValueError, match="max_fe"):
        trial_runner.run(make_context(max_fe=0))


def test_invalid_objective_function_is_rejected(trial_runner):
    with pytest.raises(TypeError, match="objective_function"):
        trial_runner.run(
            make_context(objective_function=123)
        )


# ---------------------------------------------------------------------
# Metadata validation
# ---------------------------------------------------------------------

def test_metadata_accepts_frozen_v1_schema(experiment_runner):
    metadata = make_metadata()

    validated = experiment_runner._validate_metadata(metadata)

    assert validated["schema_version"] == "1.0"
    assert validated["trials"]["seeds"] == [42, 43]


def test_metadata_rejects_unknown_top_level_key(experiment_runner):
    metadata = make_metadata()
    metadata["unknown"] = True

    with pytest.raises(ValueError, match="unknown"):
        experiment_runner._validate_metadata(metadata)


def test_metadata_rejects_unknown_nested_key(experiment_runner):
    metadata = make_metadata()
    metadata["problem"]["unknown"] = True

    with pytest.raises(ValueError, match="unknown"):
        experiment_runner._validate_metadata(metadata)


def test_metadata_rejects_duplicate_seeds(experiment_runner):
    metadata = make_metadata(seeds=(42, 42))

    with pytest.raises(ValueError, match="unique"):
        experiment_runner._validate_metadata(metadata)


def test_metadata_rejects_invalid_bounds_dimension(experiment_runner):
    metadata = make_metadata()
    metadata["problem"]["bounds"] = {
        "lower": [-10, -10],
        "upper": [10, 10],
    }

    with pytest.raises(ValueError, match="length"):
        experiment_runner._validate_metadata(metadata)


def test_metadata_rejects_boolean_bounds(experiment_runner):
    metadata = make_metadata()
    metadata["problem"]["bounds"] = {
        "lower": False,
        "upper": 10,
    }

    with pytest.raises(TypeError, match="boolean"):
        experiment_runner._validate_metadata(metadata)


def test_metadata_rejects_invalid_optimizer_mode(experiment_runner):
    metadata = make_metadata()
    metadata["execution"]["optimizer_mode"] = "thread"

    with pytest.raises(ValueError, match="optimizer_mode"):
        experiment_runner._validate_metadata(metadata)


def test_metadata_rejects_invalid_execution_mode(experiment_runner):
    metadata = make_metadata()
    metadata["execution"]["mode"] = "thread"

    with pytest.raises(ValueError, match="execution.mode"):
        experiment_runner._validate_metadata(metadata)


# ---------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------

def test_preflight_rejects_unknown_algorithm_before_artifacts(
    experiment_runner,
    store,
):
    metadata = make_metadata()
    metadata["algorithm"]["name"] = "UNKNOWN"

    with pytest.raises(KeyError):
        experiment_runner.run(metadata, sphere_function)

    inspection = store.inspect_experiment(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    assert inspection["metadata_exists"] is False
    assert inspection["experiment_result_exists"] is False



def test_preflight_rejects_package_version_mismatch(
    experiment_runner,
    store,
):
    metadata = make_metadata()
    metadata["algorithm"]["package"]["version"] = "0.0.0"

    with pytest.raises(ValueError, match="Package version mismatch"):
        experiment_runner.run(metadata, sphere_function)

    inspection = store.inspect_experiment(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    assert inspection["metadata_exists"] is False
    assert inspection["experiment_result_exists"] is False



def test_preflight_rejects_problem_factory_failure_before_artifacts(
    registry,
    store,
):
    runner = ExperimentRunner(
        TrialRunner(registry, failing_problem_factory),
        store,
    )

    with pytest.raises(RuntimeError, match="Problem Factory"):
        runner.run(make_metadata(), sphere_function)

    inspection = store.inspect_experiment(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    assert inspection["metadata_exists"] is False
    assert inspection["experiment_result_exists"] is False

def test_preflight_rejects_problem_bounds_mismatch_before_artifacts(
    registry,
    store,
):
    runner = ExperimentRunner(
        TrialRunner(registry, wrong_bounds_factory),
        store,
    )

    with pytest.raises(
        ValueError,
        match="Problem bounds do not match",
    ):
        runner.run(
            make_metadata(),
            sphere_function,
        )

    inspection = store.inspect_experiment(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    assert inspection["metadata_exists"] is False
    assert inspection["experiment_result_exists"] is False

# ---------------------------------------------------------------------
# Sequential ExperimentRunner
# ---------------------------------------------------------------------

def test_experiment_runner_executes_all_trials(
    experiment_runner,
):
    result = experiment_runner.run(
        make_metadata(seeds=(42, 43)),
        sphere_function,
    )

    assert result.status == "completed"

    assert result.execution_summary == {
        "total_trials": 2,
        "finished_trials": 2,
        "successful_trials": 2,
        "failed_trials": 0,
        "cancelled_trials": 0,
        "interrupted_trials": 0,
    }

    assert len(result.trial_results) == 2

    assert [
        item["seed"] for item in result.trial_results
    ] == [42, 43]


def test_experiment_runner_saves_metadata_trials_and_result(
    experiment_runner,
    store,
):
    experiment_runner.run(
        make_metadata(seeds=(42, 43)),
        sphere_function,
    )

    saved_metadata = store.load_metadata(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    saved_trials = store.load_trials(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    saved_result = store.load_experiment_result(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    assert saved_metadata["schema_version"] == "1.0"
    assert len(saved_trials) == 2
    assert saved_result["status"] == "completed"
    assert saved_result["execution_summary"]["successful_trials"] == 2


def test_experiment_runner_isolates_trial_failures(
    experiment_runner,
):
    result = experiment_runner.run(
        make_metadata(seeds=(42, 43)),
        failing_sphere_function,
    )

    assert result.status == "completed"
    assert result.execution_summary["failed_trials"] == 2
    assert result.execution_summary["successful_trials"] == 0


def test_failed_trial_does_not_fail_experiment(
    experiment_runner,
):
    result = experiment_runner.run(
        make_metadata(seeds=(42, 43)),
        sphere_function,
    )

    assert result.status == "completed"
    assert result.execution_summary["finished_trials"] == 2


def test_experiment_result_timing_is_valid(
    experiment_runner,
):
    result = experiment_runner.run(
        make_metadata(seeds=(42,)),
        sphere_function,
    )

    timing = result.timing

    assert timing["runtime"] >= 0

    start = datetime.fromisoformat(timing["start_timestamp"])
    end = datetime.fromisoformat(timing["end_timestamp"])

    assert start.tzinfo is not None
    assert end.tzinfo is not None
    assert end >= start

def test_sequential_orchestration_failure_fails_experiment(
    experiment_runner,
    store,
    monkeypatch,
):
    def unexpected_failure(trial_context):
        raise RuntimeError("Unexpected orchestration failure.")

    monkeypatch.setattr(
        experiment_runner.trial_runner,
        "run",
        unexpected_failure,
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected orchestration failure",
    ):
        experiment_runner.run(
            make_metadata(seeds=(42, 43)),
            sphere_function,
        )

    saved_result = store.load_experiment_result(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    saved_trials = store.load_trials(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    assert saved_result["status"] == "failed"
    assert saved_result["execution_summary"]["finished_trials"] == 0
    assert saved_trials == []


def set_stored_trial_status(
    store,
    campaign_id,
    experiment_id,
    seed,
    status,
):
    """Change the status of an existing stored Trial."""

    trial = store.load_trial(
        campaign_id,
        experiment_id,
        seed,
    )

    trial["execution"]["status"] = status

    trial_path = store._trial_path(
        campaign_id,
        experiment_id,
        seed,
    )

    trial_path.write_text(
        json.dumps(
            trial,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )



# ---------------------------------------------------------------------
# Resume and Retry
# ---------------------------------------------------------------------

def test_experiment_runner_reuses_successful_trials_on_resume(
    experiment_runner,
):
    metadata = make_metadata(seeds=(42, 43))

    experiment_runner.run(metadata, sphere_function)

    resumed = experiment_runner.run(
        metadata,
        failing_sphere_function,
        resume=True,
    )

    assert resumed.status == "completed"
    assert resumed.execution_summary["successful_trials"] == 2
    assert resumed.execution_summary["failed_trials"] == 0


def test_experiment_runner_can_retry_failed_trials(
    experiment_runner,
):
    metadata = make_metadata(seeds=(42,))

    experiment_runner.run(
        metadata,
        failing_sphere_function,
    )

    result = experiment_runner.run(
        metadata,
        sphere_function,
        resume=True,
        retry_failed=True,
    )

    assert result.execution_summary["successful_trials"] == 1
    assert result.execution_summary["failed_trials"] == 0


def test_experiment_runner_preserves_failed_trials_without_retry(
    experiment_runner,
):
    metadata = make_metadata(seeds=(42,))

    experiment_runner.run(
        metadata,
        failing_sphere_function,
    )

    result = experiment_runner.run(
        metadata,
        sphere_function,
        resume=True,
    )

    assert result.execution_summary["failed_trials"] == 1
    assert result.execution_summary["successful_trials"] == 0


def test_resume_rejects_changed_metadata(
    experiment_runner,
):
    metadata = make_metadata(seeds=(42,))

    experiment_runner.run(metadata, sphere_function)

    changed = make_metadata(seeds=(42,))
    changed["problem"]["dimension"] = 5

    with pytest.raises(ValueError, match="Metadata differs"):
        experiment_runner.run(
            changed,
            sphere_function,
            resume=True,
        )


def test_experiment_runner_rejects_existing_results_without_resume(
    experiment_runner,
):
    metadata = make_metadata(seeds=(42,))

    experiment_runner.run(metadata, sphere_function)

    with pytest.raises(FileExistsError):
        experiment_runner.run(metadata, sphere_function)


def test_resume_rejects_trial_incompatible_with_metadata(
    experiment_runner,
):
    metadata = make_metadata(seeds=(42,))

    experiment_runner.run(
        metadata,
        sphere_function,
    )

    result_store = experiment_runner.result_store

    trial = result_store.load_trial(
        metadata["experiment"]["campaign_id"],
        metadata["experiment"]["id"],
        42,
    )

    trial["configuration"]["algorithm_name"] = "AnotherAlgorithm"

    trial_path = result_store._trial_path(
        metadata["experiment"]["campaign_id"],
        metadata["experiment"]["id"],
        42,
    )

    trial_path.write_text(
        json.dumps(
            trial,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="incompatible algorithm",
    ):
        experiment_runner.run(
            metadata,
            sphere_function,
            resume=True,
        )        
        

def test_experiment_runner_can_retry_interrupted_trials(
    experiment_runner,
    store,
):
    metadata = make_metadata(seeds=(42,))

    # First, create a valid successful Trial.
    experiment_runner.run(
        metadata,
        sphere_function,
    )

    # Simulate an interrupted Trial in persistent storage.
    set_stored_trial_status(
        store,
        campaign_id="sphere_campaign",
        experiment_id="sphere_de_experiment",
        seed=42,
        status="interrupted",
    )

    calls = {"count": 0}

    def counted_sphere(solution):
        calls["count"] += 1
        return sphere_function(solution)

    # Resume and retry the interrupted Trial.
    result = experiment_runner.run(
        metadata,
        counted_sphere,
        resume=True,
        retry_failed=True,
    )

    saved_trial = store.load_trial(
        "sphere_campaign",
        "sphere_de_experiment",
        42,
    )

    assert calls["count"] > 0

    assert saved_trial["execution"]["status"] == "success"

    assert result.status == "completed"
    assert result.execution_summary["successful_trials"] == 1
    assert result.execution_summary["interrupted_trials"] == 0
    assert result.execution_summary["failed_trials"] == 0



def test_experiment_runner_can_retry_cancelled_trials(
    experiment_runner,
    store,
):
    metadata = make_metadata(seeds=(42,))

    # First, create a valid successful Trial.
    experiment_runner.run(
        metadata,
        sphere_function,
    )

    # Simulate a cancelled Trial in persistent storage.
    set_stored_trial_status(
        store,
        campaign_id="sphere_campaign",
        experiment_id="sphere_de_experiment",
        seed=42,
        status="cancelled",
    )

    calls = {"count": 0}

    def counted_sphere(solution):
        calls["count"] += 1
        return sphere_function(solution)

    # Resume and retry the cancelled Trial.
    result = experiment_runner.run(
        metadata,
        counted_sphere,
        resume=True,
        retry_failed=True,
    )

    saved_trial = store.load_trial(
        "sphere_campaign",
        "sphere_de_experiment",
        42,
    )

    assert calls["count"] > 0

    assert saved_trial["execution"]["status"] == "success"

    assert result.status == "completed"
    assert result.execution_summary["successful_trials"] == 1
    assert result.execution_summary["cancelled_trials"] == 0
    assert result.execution_summary["failed_trials"] == 0



# ---------------------------------------------------------------------
# Parallel ExperimentRunner
# ---------------------------------------------------------------------

def test_parallel_experiment_executes_all_trials(
    experiment_runner,
):
    metadata = make_metadata(
        seeds=(42, 43, 44, 45),
        mode="parallel",
        n_jobs=2,
    )

    result = experiment_runner.run(metadata, sphere_function)

    assert result.status == "completed"
    assert result.execution_summary["total_trials"] == 4
    assert result.execution_summary["successful_trials"] == 4
    assert result.execution_summary["failed_trials"] == 0

    assert [
        item["result_file"] for item in result.trial_results
    ] == [
        "trials/trial_42.json",
        "trials/trial_43.json",
        "trials/trial_44.json",
        "trials/trial_45.json",
    ]


def test_parallel_results_are_saved_by_main_process(
    experiment_runner,
    store,
):
    metadata = make_metadata(
        seeds=(42, 43),
        mode="parallel",
        n_jobs=2,
    )

    experiment_runner.run(metadata, sphere_function)

    saved_trials = store.load_trials(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    saved_result = store.load_experiment_result(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    assert len(saved_trials) == 2
    assert saved_result["status"] == "completed"


def test_parallel_execution_isolates_objective_failures(
    experiment_runner,
):
    metadata = make_metadata(
        seeds=(42, 43),
        mode="parallel",
        n_jobs=2,
    )

    result = experiment_runner.run(
        metadata,
        failing_sphere_function,
    )

    assert result.status == "completed"
    assert result.execution_summary["failed_trials"] == 2
    assert result.execution_summary["successful_trials"] == 0


def test_parallel_execution_rejects_unpicklable_objective(
    experiment_runner,
    store,
):
    metadata = make_metadata(
        seeds=(42, 43),
        mode="parallel",
        n_jobs=2,
    )

    unpicklable_objective = lambda solution: sphere_function(solution)

    with pytest.raises(TypeError, match="picklable"):
        experiment_runner.run(
            metadata,
            unpicklable_objective,
        )

    inspection = store.inspect_experiment(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    assert inspection["metadata_exists"] is False


def test_parallel_execution_can_resume_successful_trials(
    experiment_runner,
):
    metadata = make_metadata(
        seeds=(42, 43),
        mode="parallel",
        n_jobs=2,
    )

    experiment_runner.run(metadata, sphere_function)

    resumed = experiment_runner.run(
        metadata,
        failing_sphere_function,
        resume=True,
    )

    assert resumed.execution_summary["successful_trials"] == 2
    assert resumed.execution_summary["failed_trials"] == 0


def test_parallel_execution_retries_failed_trials(
    experiment_runner,
):
    metadata = make_metadata(
        seeds=(42, 43),
        mode="parallel",
        n_jobs=2,
    )

    experiment_runner.run(metadata, failing_sphere_function)

    retried = experiment_runner.run(
        metadata,
        sphere_function,
        resume=True,
        retry_failed=True,
    )

    assert retried.execution_summary["successful_trials"] == 2
    assert retried.execution_summary["failed_trials"] == 0


def test_parallel_execution_requires_at_least_two_workers(
    experiment_runner,
):
    metadata = make_metadata(
        mode="parallel",
        n_jobs=1,
    )

    with pytest.raises(ValueError, match="n_jobs"):
        experiment_runner.run(metadata, sphere_function)

def test_parallel_worker_infrastructure_failure_fails_experiment(
    experiment_runner,
    store,
    monkeypatch,
):
    class FakeProcessPoolExecutor:

        instances = []

        def __init__(
            self,
            max_workers,
            initializer=None,
            initargs=(),
        ):
            self.max_workers = max_workers
            self.initializer = initializer
            self.initargs = initargs
            self.max_workers = max_workers
            self.futures = []
            self.shutdown_calls = []

            self.__class__.instances.append(self)

        def submit(self, function, *args, **kwargs):
            future = Future()

            if not self.futures:
                future.set_exception(
                    BrokenProcessPool(
                        "Simulated worker process failure."
                    )
                )

            self.futures.append(future)

            return future

        def shutdown(
            self,
            wait=True,
            *,
            cancel_futures=False,
        ):
            self.shutdown_calls.append(
                {
                    "wait": wait,
                    "cancel_futures": cancel_futures,
                }
            )

            if cancel_futures:
                for future in self.futures:
                    future.cancel()

    monkeypatch.setattr(
        execution_module,
        "ProcessPoolExecutor",
        FakeProcessPoolExecutor,
    )

    metadata = make_metadata(
        seeds=(42, 43),
        mode="parallel",
        n_jobs=2,
    )

    with pytest.raises(
        BrokenProcessPool,
        match="Simulated worker process failure",
    ):
        experiment_runner.run(
            metadata,
            sphere_function,
        )

    saved_result = store.load_experiment_result(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    saved_trials = store.load_trials(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    executor = FakeProcessPoolExecutor.instances[-1]

    assert saved_result["status"] == "failed"
    assert saved_result["execution_summary"]["finished_trials"] == 0
    assert saved_trials == []

    assert len(executor.futures) == 2

    assert executor.futures[1].cancelled()

    assert executor.shutdown_calls == [
        {
            "wait": True,
            "cancel_futures": True,
        }
    ]
    
    
def test_parallel_keyboard_interrupt_drains_running_workers(
    experiment_runner,
    store,
    monkeypatch,
):
    class FakeProcessPoolExecutor:

        instance = None
        
        def __init__(
            self,
            max_workers,
            initializer=None,
            initargs=(),
        ):
            self.max_workers = max_workers
            self.initializer = initializer
            self.initargs = initargs
            self.futures = []
            self.delayed_results = {}
            self.shutdown_calls = []

            FakeProcessPoolExecutor.instance = self

        def submit(self, function, *args, **kwargs):
            future = Future()
            index = len(self.futures)

            if index == 0:
                # First Worker completes immediately.
                future.set_result(function(*args, **kwargs))

            elif index == 1:
                # Second Worker is already running but its result
                # becomes available only during shutdown.
                future.set_running_or_notify_cancel()

                self.delayed_results[future] = function(
                    *args,
                    **kwargs,
                )

            # Later Futures remain pending and can be cancelled.
            self.futures.append(future)

            return future

        def shutdown(
            self,
            wait=True,
            *,
            cancel_futures=False,
        ):
            self.shutdown_calls.append(
                {
                    "wait": wait,
                    "cancel_futures": cancel_futures,
                }
            )

            # Simulate completion of already-running Workers.
            for future, result in self.delayed_results.items():
                if not future.done():
                    future.set_result(result)

    monkeypatch.setattr(
        execution_module,
        "ProcessPoolExecutor",
        FakeProcessPoolExecutor,
    )

    wait_calls = 0

    def interrupting_wait(futures, return_when):
        nonlocal wait_calls

        wait_calls += 1

        if wait_calls == 1:
            # Let the first Trial complete normally.
            first_future = next(iter(futures))

            return {first_future}, set(futures) - {first_future}

        # Simulate Ctrl+C while waiting for the next completion.
        raise KeyboardInterrupt

    monkeypatch.setattr(
        execution_module,
        "wait",
        interrupting_wait,
    )

    metadata = make_metadata(
        seeds=(42, 43, 44, 45),
        mode="parallel",
        n_jobs=2,
    )

    result = experiment_runner.run(
        metadata,
        sphere_function,
    )

    executor = FakeProcessPoolExecutor.instance

    assert result.status == "interrupted"

    assert result.execution_summary["total_trials"] == 4
    assert result.execution_summary["finished_trials"] == 2
    assert result.execution_summary["successful_trials"] == 2

    assert [
        item["seed"] for item in result.trial_results
    ] == [42, 43]

    saved_trials = store.load_trials(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    assert len(saved_trials) == 2

    # Only three Trials were submitted:
    # two initially and one replacement after the first completion.
    assert len(executor.futures) == 3

    # The running Worker completed; the queued Worker was cancelled.
    assert executor.futures[1].done()
    assert executor.futures[2].cancelled()

    assert executor.shutdown_calls == [
        {
            "wait": True,
            "cancel_futures": True,
        }
    ]


def test_parallel_experiment_executes_custom_registered_optimizer(
    store,
):
    registry = AlgorithmRegistry()

    registry.register(
        "CustomDE",
        RegistryIntegrationDE,
    )

    custom_trial_runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=make_problem,
    )

    custom_experiment_runner = ExperimentRunner(
        trial_runner=custom_trial_runner,
        result_store=store,
    )

    metadata = make_metadata(
        seeds=(42, 43),
        mode="parallel",
        n_jobs=2,
    )

    # Update algorithm metadata to match the custom optimizer.
    metadata["algorithm"].update({
        "name": "CustomDE",
        "module": RegistryIntegrationDE.__module__,
        "class": RegistryIntegrationDE.__name__,
        "package": {
            "name": "mealpy",
            "version": version("mealpy"),
        },
        "parameters": {
            "epoch": 10,
            "pop_size": 10,
            "research_parameter": 17,
        },
    })

    result = custom_experiment_runner.run(
        metadata,
        sphere_function,
    )

    # Experiment-level assertions.
    assert result.status == "completed"

    assert result.execution_summary["total_trials"] == 2
    assert result.execution_summary["successful_trials"] == 2
    assert result.execution_summary["failed_trials"] == 0

    # Trial references must be complete and ordered.
    assert [
        item["seed"] for item in result.trial_results
    ] == [42, 43]

    # Verify persisted Trial artifacts.
    saved_trials = store.load_trials(
        "sphere_campaign",
        "sphere_de_experiment",
    )

    assert len(saved_trials) == 2

    for trial in saved_trials:
        assert trial["execution"]["status"] == "success"

        assert (
            trial["configuration"]["algorithm_name"]
            == "CustomDE"
        )

        assert trial["optimization"]["best_fitness"] is not None

        assert (
            trial["budget"]["actual_fe"]
            == len(trial["convergence"])
        )

        assert ResultValidator().validate_trial(trial)
        
        

# ---------------------------------------------------------------------
# Search-history diagnostics integration
# ---------------------------------------------------------------------

def test_search_history_is_recorded_for_every_objective_evaluation(registry):
    runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=make_problem,
        diagnostic_config=DiagnosticConfig(
            search_history=True,
            population_fitness=False,
            agent_trajectory=False,
        ),
    )

    result = runner.run(make_context(max_fe=40))

    payload = result.diagnostics["optimization_diagnostics"]

    assert result.execution["status"] == "success"
    assert payload["available"]["search_history"] is True
    assert len(payload["search_history"]) == result.budget["actual_fe"]
    assert [
        item["fe"] for item in payload["search_history"]
    ] == list(range(1, result.budget["actual_fe"] + 1))
    assert all(
        item["status"] == "success" and item["fitness"] is not None
        for item in payload["search_history"]
    )
    assert payload["metadata"]["counts"]["evaluation_events_seen"] == (
        result.budget["actual_fe"]
    )
    assert ResultValidator().validate_trial(result)


def test_search_history_records_failed_objective_evaluation(registry):
    runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=make_problem,
        diagnostic_config=DiagnosticConfig(
            search_history=True,
            population_fitness=False,
            agent_trajectory=False,
        ),
    )

    result = runner.run(
        make_context(objective_function=failing_sphere_function)
    )

    payload = result.diagnostics["optimization_diagnostics"]

    assert result.execution["status"] == "failed"
    assert result.budget["actual_fe"] == 1
    assert payload["search_history"] == [
        {
            "fe": 1,
            "position": payload["search_history"][0]["position"],
            "fitness": None,
            "status": "failed",
        }
    ]
    assert len(payload["search_history"][0]["position"]) == 10
    assert ResultValidator().validate_trial(result)


def test_enabling_search_history_does_not_change_optimization(registry):
    baseline_runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=make_problem,
    )
    diagnostic_runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=make_problem,
        diagnostic_config=DiagnosticConfig(
            search_history=True,
            population_fitness=False,
            agent_trajectory=False,
        ),
    )

    baseline = baseline_runner.run(make_context(seed=123))
    observed = diagnostic_runner.run(make_context(seed=123))

    assert baseline.execution["status"] == observed.execution["status"]
    assert baseline.budget["actual_fe"] == observed.budget["actual_fe"]
    assert baseline.optimization["best_fitness"] == (
        observed.optimization["best_fitness"]
    )
    assert baseline.optimization["best_solution"] == (
        observed.optimization["best_solution"]
    )
    assert baseline.convergence == observed.convergence


def test_parallel_trials_keep_search_histories_independent(store):
    runner = TrialRunner(
        algorithm_registry=AlgorithmRegistry(),
        problem_factory=make_problem,
        diagnostic_config=DiagnosticConfig(
            search_history=True,
            population_fitness=False,
            agent_trajectory=False,
        ),
    )
    runner.algorithm_registry.register("DE", DE.OriginalDE)
    experiment = ExperimentRunner(
        trial_runner=runner,
        result_store=store,
    )

    metadata = make_metadata(
        seeds=(42, 43),
        mode="parallel",
        n_jobs=2,
    )
    result = experiment.run(metadata, sphere_function)

    assert result.status == "completed"
    trials = store.load_trials(
        "sphere_campaign",
        "sphere_de_experiment",
    )
    assert len(trials) == 2

    histories = [
        trial["diagnostics"]["optimization_diagnostics"]["search_history"]
        for trial in trials
    ]
    assert all(history for history in histories)
    assert all(
        [event["fe"] for event in history]
        == list(range(1, len(history) + 1))
        for history in histories
    )
    assert histories[0] is not histories[1]
    assert all(
        len(history) == trial["budget"]["actual_fe"]
        for history, trial in zip(histories, trials)
    )



def test_population_fitness_diagnostics_capture_real_mealpy_populations():
    registry = AlgorithmRegistry()
    registry.register("DE", DE.OriginalDE)

    calls = {"count": 0}

    def counted_sphere(solution):
        calls["count"] += 1
        return sphere_function(solution)

    runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=make_problem,
        diagnostic_config=DiagnosticConfig(
            search_history=False,
            population_fitness=True,
        ),
    )
    result = runner.run(
        make_context(
            objective_function=counted_sphere,
            max_fe=40,
            seed=42,
        )
    )

    assert result.execution["status"] == "success"
    assert calls["count"] == result.budget["actual_fe"]

    diagnostics = result.diagnostics["optimization_diagnostics"]
    assert diagnostics["available"]["population_fitness"] is True

    snapshots = diagnostics["population_fitness"]
    assert snapshots[0]["iteration"] == 0
    assert snapshots[0]["count"] == 10
    assert snapshots[0]["mean"] is not None
    assert snapshots[-1]["iteration"] >= 1
    assert all(item["count"] == 10 for item in snapshots)
    assert len(snapshots) >= 2


def test_population_diagnostics_do_not_change_seeded_optimization():
    registry = AlgorithmRegistry()
    registry.register("DE", DE.OriginalDE)

    plain_runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=make_problem,
    )
    diagnostic_runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=make_problem,
        diagnostic_config=DiagnosticConfig(
            search_history=False,
            population_fitness=True,
        ),
    )

    plain = plain_runner.run(make_context(max_fe=40, seed=123))
    observed = diagnostic_runner.run(
        make_context(max_fe=40, seed=123)
    )

    assert plain.execution["status"] == "success"
    assert observed.execution["status"] == "success"
    assert plain.budget["actual_fe"] == observed.budget["actual_fe"]
    assert plain.optimization["best_fitness"] == observed.optimization["best_fitness"]
    assert plain.optimization["best_solution"] == observed.optimization["best_solution"]
