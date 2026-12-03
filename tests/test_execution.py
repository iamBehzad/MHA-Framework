
import numpy as np
import pytest

from mealpy import DE

from mha.algorithms import AlgorithmRegistry
from mha.core import EvaluationTracker, OptimizationProblem
from mha.execution import ExperimentRunner, TrialRunner
from mha.storage import ResultStore
from mha.validation import ResultValidator


# ---------------------------------------------------------------------
# Module-level functions: required for Windows multiprocessing spawn
# ---------------------------------------------------------------------

def sphere_function(solution):
    return float(np.sum(np.asarray(solution) ** 2))


def failing_sphere_function(solution):
    raise RuntimeError("Intentional parallel objective failure.")


def make_problem(trial_context, tracker):
    return OptimizationProblem(
        name=trial_context["identity"]["problem"],
        bounds=trial_context["problem_data"]["bounds"],
        dimension=trial_context["configuration"]["dimension"],
        minmax=trial_context["configuration"]["minmax"],
        tracker=tracker,
        metadata=trial_context["problem_data"].get("metadata", {}),
    )


# ---------------------------------------------------------------------
# Fixtures and context builders
# ---------------------------------------------------------------------

def make_context(
    objective_function=sphere_function,
    max_fe=40,
    seed=42,
):
    return {
        "identity": {
            "experiment_id": "sphere_de_test",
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
        "budget": {"max_fe": max_fe},
        "objective_function": objective_function,
        "problem_data": {"bounds": (-10, 10)},
    }


def make_metadata(
    seeds=(42, 43),
    max_fe=40,
    mode="sequential",
    n_jobs=1,
):
    return {
        "experiment": {
            "id": "sphere_de_experiment",
            "name": "Sphere optimization using DE",
            "description": "ExperimentRunner integration test",
            "campaign_id": "sphere_campaign",
        },
        "algorithm": {
            "name": "DE",
            "parameters": {
                "epoch": 10,
                "pop_size": 10,
            },
        },
        "problem": {
            "name": "Sphere",
            "dimension": 10,
            "minmax": "min",
            "bounds": (-10, 10),
            "metadata": {},
        },
        "budget": {
            "type": "max_fe",
            "max_fe": max_fe,
        },
        "trials": {
            "seeds": list(seeds),
        },
        "execution": {
            "mode": mode,
            "n_jobs": n_jobs,
            "optimizer_mode": "single",
        },
    }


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


# ---------------------------------------------------------------------
# TrialRunner tests
# ---------------------------------------------------------------------

def test_trial_runner_executes_real_mealpy_algorithm(trial_runner):
    result = trial_runner.run(make_context())

    assert result.execution["status"] == "success"
    assert result.identity["algorithm"] == "DE"
    assert result.identity["problem"] == "Sphere"

    assert result.budget["actual_fe"] >= result.budget["requested_fe"]
    assert result.budget["actual_fe"] == len(result.convergence)

    assert result.optimization["best_fitness"] is not None
    assert len(result.optimization["best_solution"]) == 10

    assert np.isfinite(result.optimization["best_fitness"])
    assert np.all(np.isfinite(result.optimization["best_solution"]))
    assert result.execution["runtime_seconds"] >= 0


def test_trial_result_passes_validator(trial_runner):
    result = trial_runner.run(make_context())
    ResultValidator().validate_trial(result)


def test_tracker_counts_all_objective_calls(trial_runner):
    calls = {"count": 0}

    def counted_sphere(solution):
        calls["count"] += 1
        return sphere_function(solution)

    result = trial_runner.run(
        make_context(objective_function=counted_sphere)
    )

    assert result.execution["status"] == "success"
    assert calls["count"] == result.budget["actual_fe"]


def test_failed_objective_produces_failed_trial(trial_runner):
    def failing_objective(solution):
        raise RuntimeError("Intentional objective failure.")

    result = trial_runner.run(
        make_context(objective_function=failing_objective)
    )

    assert result.execution["status"] == "failed"
    assert result.error["type"] == "RuntimeError"
    assert result.budget["actual_fe"] == 1
    assert result.convergence == []
    assert result.optimization["best_fitness"] is None


def test_problem_factory_failure_produces_failed_trial(registry):
    def failing_factory(trial_context, tracker):
        raise RuntimeError("Intentional problem factory failure.")

    runner = TrialRunner(registry, failing_factory)
    result = runner.run(make_context())

    assert result.execution["status"] == "failed"
    assert result.error["type"] == "RuntimeError"
    assert result.budget["actual_fe"] == 0


def test_problem_factory_must_use_supplied_tracker(registry):
    def wrong_tracker_factory(trial_context, tracker):
        another_tracker = EvaluationTracker(
            objective_function=trial_context["objective_function"],
            minmax=trial_context["configuration"]["minmax"],
        )
        return make_problem(trial_context, another_tracker)

    runner = TrialRunner(registry, wrong_tracker_factory)
    result = runner.run(make_context())

    assert result.execution["status"] == "failed"
    assert result.error["type"] == "ValueError"


def test_invalid_context_is_rejected_before_execution(trial_runner):
    context = make_context()
    del context["identity"]["seed"]

    with pytest.raises(ValueError, match="seed"):
        trial_runner.run(context)


def test_invalid_max_fe_is_rejected(trial_runner):
    with pytest.raises(ValueError, match="max_fe"):
        trial_runner.run(make_context(max_fe=0))


def test_invalid_objective_function_is_rejected(trial_runner):
    with pytest.raises(TypeError, match="objective_function"):
        trial_runner.run(make_context(objective_function=None))


def test_unknown_algorithm_produces_failed_trial(registry):
    runner = TrialRunner(registry, make_problem)
    context = make_context()
    context["identity"]["algorithm"] = "UNKNOWN"

    result = runner.run(context)

    assert result.execution["status"] == "failed"
    assert result.error["type"] == "KeyError"
    assert result.budget["actual_fe"] == 0


# ---------------------------------------------------------------------
# Sequential ExperimentRunner tests
# ---------------------------------------------------------------------

def test_experiment_runner_executes_all_trials(experiment_runner):
    result = experiment_runner.run(
        make_metadata(seeds=(42, 43)),
        sphere_function,
    )

    assert result.status == "completed"
    assert result.counts == {
        "total": 2,
        "success": 2,
        "failed": 0,
        "cancelled": 0,
        "interrupted": 0,
    }


def test_experiment_runner_saves_trials_and_experiment(
    experiment_runner,
    store,
):
    experiment_runner.run(
        make_metadata(seeds=(42, 43)),
        sphere_function,
    )

    saved_trials = store.load_trials("sphere_de_experiment")
    saved_experiment = store.load_experiment("sphere_de_experiment")

    assert len(saved_trials) == 2
    assert saved_experiment["status"] == "completed"


def test_experiment_runner_isolates_trial_failures(experiment_runner):
    result = experiment_runner.run(
        make_metadata(seeds=(42, 43)),
        failing_sphere_function,
    )

    assert result.status == "completed"
    assert result.counts["failed"] == 2
    assert result.counts["success"] == 0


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

    assert resumed.counts["success"] == 2
    assert resumed.counts["failed"] == 0


def test_experiment_runner_can_retry_failed_trials(experiment_runner):
    metadata = make_metadata(seeds=(42,))

    experiment_runner.run(metadata, failing_sphere_function)

    result = experiment_runner.run(
        metadata,
        sphere_function,
        resume=True,
        retry_failed=True,
    )

    assert result.counts["success"] == 1
    assert result.counts["failed"] == 0


def test_experiment_runner_preserves_failed_trials_without_retry(
    experiment_runner,
):
    metadata = make_metadata(seeds=(42,))
    experiment_runner.run(metadata, failing_sphere_function)

    result = experiment_runner.run(
        metadata,
        sphere_function,
        resume=True,
    )

    assert result.counts["failed"] == 1
    assert result.counts["success"] == 0


def test_experiment_runner_rejects_duplicate_seeds(experiment_runner):
    with pytest.raises(ValueError, match="unique"):
        experiment_runner.run(
            make_metadata(seeds=(42, 42)),
            sphere_function,
        )


def test_experiment_runner_rejects_invalid_optimizer_mode(
    experiment_runner,
):
    metadata = make_metadata()
    metadata["execution"]["optimizer_mode"] = "thread"

    with pytest.raises(ValueError, match="optimizer_mode"):
        experiment_runner.run(metadata, sphere_function)


def test_experiment_runner_rejects_existing_results_without_resume(
    experiment_runner,
):
    metadata = make_metadata(seeds=(42,))
    experiment_runner.run(metadata, sphere_function)

    with pytest.raises(FileExistsError):
        experiment_runner.run(metadata, sphere_function)


def test_experiment_runner_rejects_incompatible_existing_trial(
    experiment_runner,
):
    metadata = make_metadata(seeds=(42,))
    experiment_runner.run(metadata, sphere_function)

    changed = make_metadata(seeds=(42,))
    changed["problem"]["dimension"] = 5

    with pytest.raises(ValueError, match="incompatible dimension"):
        experiment_runner.run(
            changed,
            sphere_function,
            resume=True,
        )


# ---------------------------------------------------------------------
# Parallel ExperimentRunner tests
# ---------------------------------------------------------------------

def test_parallel_experiment_executes_all_trials(experiment_runner):
    metadata = make_metadata(
        seeds=(42, 43, 44, 45),
        mode="parallel",
        n_jobs=2,
    )

    result = experiment_runner.run(metadata, sphere_function)

    assert result.status == "completed"
    assert result.counts["total"] == 4
    assert result.counts["success"] == 4
    assert result.counts["failed"] == 0

    assert result.trial_files == [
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

    saved_trials = store.load_trials("sphere_de_experiment")
    saved_experiment = store.load_experiment("sphere_de_experiment")

    assert len(saved_trials) == 2
    assert saved_experiment["status"] == "completed"


def test_parallel_execution_isolates_objective_failures(experiment_runner):
    metadata = make_metadata(
        seeds=(42, 43),
        mode="parallel",
        n_jobs=2,
    )

    result = experiment_runner.run(metadata, failing_sphere_function)

    assert result.status == "completed"
    assert result.counts["failed"] == 2
    assert result.counts["success"] == 0


def test_parallel_execution_rejects_unpicklable_objective(
    experiment_runner,
):
    metadata = make_metadata(
        seeds=(42, 43),
        mode="parallel",
        n_jobs=2,
    )

    unpicklable_objective = lambda solution: sphere_function(solution)

    with pytest.raises(TypeError, match="picklable"):
        experiment_runner.run(metadata, unpicklable_objective)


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

    assert resumed.counts["success"] == 2
    assert resumed.counts["failed"] == 0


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

    assert retried.counts["success"] == 2
    assert retried.counts["failed"] == 0


def test_parallel_execution_requires_at_least_two_workers(
    experiment_runner,
):
    metadata = make_metadata(
        mode="parallel",
        n_jobs=1,
    )

    with pytest.raises(ValueError, match="n_jobs"):
        experiment_runner.run(metadata, sphere_function)
