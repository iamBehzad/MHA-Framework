
import numpy as np
import pytest

from mha.core import (
    EvaluationTracker,
    OptimizationProblem,
    validate_bounds,
    TrialResult,
    ExperimentResult,
)

from mha.core import EvaluationTracker


# ---------------------------------------------------------------------
# Bounds validation
# ---------------------------------------------------------------------

def test_scalar_bounds_are_expanded():
    lower, upper = validate_bounds(-5, 5, 3)

    assert lower == (-5.0, -5.0, -5.0)
    assert upper == (5.0, 5.0, 5.0)


def test_vector_bounds_are_preserved():
    lower, upper = validate_bounds(
        [-1, -2, -3],
        [1, 2, 3],
        3,
    )

    assert lower == (-1.0, -2.0, -3.0)
    assert upper == (1.0, 2.0, 3.0)


def test_numpy_bounds_are_supported():
    lower, upper = validate_bounds(
        np.array([-1, -2]),
        np.array([1, 2]),
        2,
    )

    assert lower == (-1.0, -2.0)
    assert upper == (1.0, 2.0)


@pytest.mark.parametrize(
    "dimension",
    [0, -1, 1.5, True, "3", None],
)
def test_invalid_dimension(dimension):
    with pytest.raises((TypeError, ValueError)):
        validate_bounds(-5, 5, dimension)


@pytest.mark.parametrize(
    "lower, upper, dimension",
    [
        (-5, [5, 5], 2),
        ([-1, -2], [1], 2),
        ([-1, -2], [1, 2], 3),
        ([], [], 0),
    ],
)
def test_invalid_bound_shapes(lower, upper, dimension):
    with pytest.raises((TypeError, ValueError)):
        validate_bounds(lower, upper, dimension)


@pytest.mark.parametrize(
    "lower, upper",
    [
        (True, 5),
        (False, 5),
        ([1, True], [2, 3]),
        ([-np.inf, -1], [1, 2]),
        ([np.nan, -1], [1, 2]),
        ([1, 2], [1, 3]),
        ([3, 2], [1, 3]),
    ],
)
def test_invalid_bound_values(lower, upper):
    with pytest.raises((TypeError, ValueError)):
        validate_bounds(lower, upper, 2)


def test_integer_bounds_are_normalized_to_float():
    lower, upper = validate_bounds(
        [-10, -20],
        [10, 20],
        2,
    )

    assert all(isinstance(value, float) for value in lower)
    assert all(isinstance(value, float) for value in upper)


# ---------------------------------------------------------------------
# Evaluation tracking
# ---------------------------------------------------------------------

def test_tracker_counts_evaluations():
    tracker = EvaluationTracker(lambda x: np.sum(x ** 2))

    tracker.evaluate(np.array([1.0, 2.0]))
    tracker.evaluate(np.array([2.0, 3.0]))

    assert tracker.fe_count == 2


def test_tracker_updates_best_for_minimization():
    tracker = EvaluationTracker(lambda x: np.sum(x ** 2), "min")

    tracker.evaluate(np.array([3.0, 4.0]))
    tracker.evaluate(np.array([1.0, 2.0]))

    assert tracker.best_fitness == 5.0
    np.testing.assert_array_equal(
        tracker.best_solution,
        np.array([1.0, 2.0]),
    )


def test_tracker_updates_best_for_maximization():
    tracker = EvaluationTracker(lambda x: np.sum(x), "max")

    tracker.evaluate(np.array([1.0, 2.0]))
    tracker.evaluate(np.array([3.0, 4.0]))

    assert tracker.best_fitness == 7.0
    np.testing.assert_array_equal(
        tracker.best_solution,
        np.array([3.0, 4.0]),
    )


def test_tracker_records_convergence():
    tracker = EvaluationTracker(lambda x: np.sum(x ** 2))

    tracker.evaluate(np.array([3.0, 4.0]))
    tracker.evaluate(np.array([1.0, 2.0]))
    tracker.evaluate(np.array([2.0, 2.0]))

    assert tracker.convergence == [
        {"fe": 1, "best_fitness": 25.0},
        {"fe": 2, "best_fitness": 5.0},
        {"fe": 3, "best_fitness": 5.0},
    ]


def test_tracker_counts_failed_evaluation():
    def objective(x):
        raise RuntimeError("Evaluation failed.")

    tracker = EvaluationTracker(objective)

    with pytest.raises(RuntimeError):
        tracker.evaluate(np.array([1.0, 2.0]))

    assert tracker.fe_count == 1
    assert tracker.best_fitness is None
    assert tracker.best_solution is None
    assert tracker.convergence == []


def test_tracker_preserves_best_after_failed_evaluation():
    def objective(x):
        if x[0] < 0:
            raise RuntimeError("Evaluation failed.")

        return float(np.sum(x ** 2))

    tracker = EvaluationTracker(objective)

    tracker.evaluate(np.array([1.0, 2.0]))

    with pytest.raises(RuntimeError):
        tracker.evaluate(np.array([-1.0, 2.0]))

    assert tracker.fe_count == 2
    assert tracker.best_fitness == 5.0

    np.testing.assert_array_equal(
        tracker.best_solution,
        np.array([1.0, 2.0]),
    )

    assert len(tracker.convergence) == 1


@pytest.mark.parametrize(
    "invalid_result",
    [
        True,
        False,
        "10",
        [10.0],
        np.array([10.0]),
        None,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_tracker_rejects_invalid_objective_results(invalid_result):
    tracker = EvaluationTracker(lambda x: invalid_result)

    with pytest.raises((TypeError, ValueError)):
        tracker.evaluate(np.array([1.0, 2.0]))

    assert tracker.fe_count == 1
    assert tracker.best_fitness is None
    assert tracker.convergence == []


def test_tracker_rejects_invalid_minmax():
    with pytest.raises(ValueError):
        EvaluationTracker(lambda x: 0.0, "invalid")


def test_tracker_rejects_non_callable_objective():
    with pytest.raises(TypeError):
        EvaluationTracker(None)


def test_tracker_does_not_allow_objective_to_modify_best_solution():
    def objective(x):
        x[:] = 999.0
        return float(np.sum(x ** 2))

    tracker = EvaluationTracker(objective)

    tracker.evaluate(np.array([1.0, 2.0]))

    np.testing.assert_array_equal(
        tracker.best_solution,
        np.array([1.0, 2.0]),
    )


def test_tracker_calls_objective_once_per_evaluation():
    calls = []

    def objective(x):
        calls.append(x.copy())
        return float(np.sum(x ** 2))

    tracker = EvaluationTracker(objective)

    tracker.evaluate(np.array([1.0, 2.0]))

    assert len(calls) == 1
    assert tracker.fe_count == 1


# ---------------------------------------------------------------------
# Mealpy problem adapter
# ---------------------------------------------------------------------

def test_optimization_problem_initialization():
    tracker = EvaluationTracker(lambda x: np.sum(x ** 2))

    problem = OptimizationProblem(
        name="Sphere",
        bounds=(-10, 10),
        dimension=3,
        minmax="min",
        tracker=tracker,
    )

    assert problem.name == "Sphere"
    assert problem.dimension == 3
    assert problem.n_dims == 3
    assert problem.n_objs == 1
    assert problem.minmax == "min"
    assert problem.tracker is tracker
    assert problem.objective_function is tracker.objective_function

    np.testing.assert_array_equal(
        problem.obj_weights,
        np.array([1.0]),
    )


def test_optimization_problem_bounds():
    tracker = EvaluationTracker(lambda x: np.sum(x ** 2))

    problem = OptimizationProblem(
        name="Sphere",
        bounds=([-5, -10], [5, 10]),
        dimension=2,
        minmax="min",
        tracker=tracker,
    )

    np.testing.assert_array_equal(
        problem.lb,
        np.array([-5.0, -10.0]),
    )

    np.testing.assert_array_equal(
        problem.ub,
        np.array([5.0, 10.0]),
    )


def test_problem_objective_uses_tracker():
    tracker = EvaluationTracker(lambda x: np.sum(x ** 2))

    problem = OptimizationProblem(
        name="Sphere",
        bounds=(-10, 10),
        dimension=2,
        minmax="min",
        tracker=tracker,
    )

    fitness = problem.obj_func(np.array([3.0, 4.0]))

    assert fitness == 25.0
    assert tracker.fe_count == 1
    assert tracker.best_fitness == 25.0


def test_problem_n_objs_does_not_evaluate_objective():
    calls = []

    def objective(x):
        calls.append(x.copy())
        return float(np.sum(x ** 2))

    tracker = EvaluationTracker(objective)

    problem = OptimizationProblem(
        name="Sphere",
        bounds=(-10, 10),
        dimension=2,
        minmax="min",
        tracker=tracker,
    )

    assert problem.n_objs == 1
    assert tracker.fe_count == 0
    assert len(calls) == 0


def test_problem_metadata():
    tracker = EvaluationTracker(lambda x: np.sum(x ** 2))

    problem = OptimizationProblem(
        name="Sphere",
        bounds=(-10, 10),
        dimension=2,
        minmax="min",
        tracker=tracker,
        metadata={"source": "test", "category": "benchmark"},
    )

    assert problem.metadata == {
        "source": "test",
        "category": "benchmark",
    }


def test_problem_rejects_mismatched_minmax():
    tracker = EvaluationTracker(
        lambda x: np.sum(x ** 2),
        minmax="min",
    )

    with pytest.raises(ValueError):
        OptimizationProblem(
            name="Sphere",
            bounds=(-10, 10),
            dimension=2,
            minmax="max",
            tracker=tracker,
        )


def test_problem_rejects_invalid_tracker():
    with pytest.raises(TypeError):
        OptimizationProblem(
            name="Sphere",
            bounds=(-10, 10),
            dimension=2,
            minmax="min",
            tracker=None,
        )


def test_problem_rejects_invalid_bounds():
    tracker = EvaluationTracker(lambda x: np.sum(x ** 2))

    with pytest.raises((TypeError, ValueError)):
        OptimizationProblem(
            name="Sphere",
            bounds=([-10, -5], [10, 5]),
            dimension=3,
            minmax="min",
            tracker=tracker,
        )


def test_mealpy_de_integration():
    from mealpy import DE

    dimension = 10
    requested_fe = 50
    objective_calls = []

    def sphere(solution):
        objective_calls.append(1)
        return float(np.sum(np.asarray(solution) ** 2))

    tracker = EvaluationTracker(
        objective_function=sphere,
        minmax="min",
    )

    problem = OptimizationProblem(
        name="Sphere",
        bounds=([-10.0] * dimension, [10.0] * dimension),
        dimension=dimension,
        minmax="min",
        tracker=tracker,
    )

    model = DE.OriginalDE(
        epoch=20,
        pop_size=10,
        wf=0.7,
        cr=0.9,
    )

    best_agent = model.solve(
        problem,
        mode="single",
        seed=42,
        termination={"max_fe": requested_fe},
    )

    assert len(objective_calls) == tracker.fe_count
    assert len(tracker.convergence) == tracker.fe_count
    assert tracker.fe_count >= requested_fe

    assert np.isclose(
        tracker.best_fitness,
        best_agent.target.fitness,
    )

    assert np.allclose(
        tracker.best_solution,
        best_agent.solution,
    )

    assert tracker.best_solution.shape == (dimension,)
    assert np.all(np.isfinite(tracker.best_solution))

    print("\n========== MEALPY INTEGRATION TEST ==========")
    print(f"Requested FE : {requested_fe}")
    print(f"Actual FE    : {tracker.fe_count}")
    print(f"Objective calls: {len(objective_calls)}")
    print(f"Convergence records: {len(tracker.convergence)}")
    print(f"Best fitness : {tracker.best_fitness:.12f}")
    print(f"Best solution: {tracker.best_solution}")
    print("=============================================")


# ---------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------

def test_trial_result_to_dict():
    result = TrialResult(
        identity={
            "experiment_id": "exp_001",
            "trial_id": "trial_42",
            "seed": 42,
        },
        configuration={
            "algorithm_name": "OriginalDE",
            "problem_name": "Sphere",
            "minmax": "min",
        },
        execution={
            "status": "success",
            "start_timestamp": "2026-12-03T10:00:00+00:00",
            "end_timestamp": "2026-12-03T10:00:01+00:00",
            "runtime": 1.0,
        },
        optimization={
            "best_fitness": 0.001,
            "best_solution": [0.01, -0.02],
        },
        budget={
            "requested_fe": 100,
            "actual_fe": 100,
            "internal_fe": 100,
        },
        convergence=[
            {"fe": 1, "best_fitness": 5.0},
            {"fe": 2, "best_fitness": 2.0},
        ],
        environment={
            "python": {
                "version": "3.11.0",
                "implementation": "CPython",
            },
            "packages": {
                "mealpy": "3.0.3",
                "numpy": "1.26.0",
                "scipy": "1.16.3",
            },
            "system": {
                "os": "Windows",
                "platform": "Windows-10-10.0.19045-SP0",
                "architecture": "AMD64",
            },
        },
    )

    data = result.to_dict()

    assert isinstance(data, dict)
    assert data["schema_version"] == "1.1"

    assert data["identity"] == {
        "experiment_id": "exp_001",
        "trial_id": "trial_42",
        "seed": 42,
    }

    assert data["configuration"] == {
        "algorithm_name": "OriginalDE",
        "problem_name": "Sphere",
        "minmax": "min",
    }

    assert data["execution"]["runtime"] == 1.0
    assert "runtime_seconds" not in data["execution"]

    assert data["optimization"]["best_fitness"] == 0.001
    assert data["budget"]["requested_fe"] == 100
    assert len(data["convergence"]) == 2

    assert data["error"] is None
    assert data["diagnostics"] == {}


def test_trial_result_default_fields_are_independent():
    first = TrialResult(
        identity={},
        configuration={},
        execution={},
        optimization={},
        budget={},
        convergence=[],
        environment={},
    )

    second = TrialResult(
        identity={},
        configuration={},
        execution={},
        optimization={},
        budget={},
        convergence=[],
        environment={},
    )

    first.diagnostics["test"] = True

    assert second.diagnostics == {}


def test_experiment_result_to_dict():
    result = ExperimentResult(
        experiment_id="exp_001",
        status="completed",
        execution_summary={
            "total_trials": 10,
            "finished_trials": 10,
            "successful_trials": 9,
            "failed_trials": 1,
            "cancelled_trials": 0,
            "interrupted_trials": 0,
        },
        timing={
            "start_timestamp": "2026-12-03T10:00:00+00:00",
            "end_timestamp": "2026-12-03T10:02:00+00:00",
            "runtime": 120.0,
        },
        trial_results=[
            {
                "trial_id": "trial_42",
                "seed": 42,
                "status": "success",
                "result_file": "trials/trial_42.json",
            },
            {
                "trial_id": "trial_43",
                "seed": 43,
                "status": "failed",
                "result_file": "trials/trial_43.json",
            },
        ],
        artifacts={
            "trial_directory": "trials",
        },
    )

    data = result.to_dict()

    assert isinstance(data, dict)
    assert data["schema_version"] == "1.0"
    assert data["experiment_id"] == "exp_001"
    assert "identity" not in data

    assert data["status"] == "completed"

    assert data["execution_summary"]["total_trials"] == 10
    assert data["execution_summary"]["successful_trials"] == 9
    assert data["execution_summary"]["failed_trials"] == 1

    assert data["timing"]["runtime"] == 120.0
    assert "runtime_seconds" not in data["timing"]

    assert len(data["trial_results"]) == 2
    assert data["trial_results"][0]["seed"] == 42

    assert data["artifacts"]["trial_directory"] == "trials"


def test_experiment_result_default_fields():
    result = ExperimentResult(
        experiment_id="exp_002",
        status="created",
        execution_summary={
            "total_trials": 0,
            "finished_trials": 0,
            "successful_trials": 0,
            "failed_trials": 0,
            "cancelled_trials": 0,
            "interrupted_trials": 0,
        },
        timing={
            "start_timestamp": "2026-12-03T10:00:00+00:00",
            "end_timestamp": None,
            "runtime": 0.0,
        },
        trial_results=[],
    )

    data = result.to_dict()

    assert data["schema_version"] == "1.0"
    assert data["experiment_id"] == "exp_002"
    assert data["status"] == "created"
    assert data["trial_results"] == []
    assert data["artifacts"] == {}

def test_tracker_can_bind_objective_function():
    tracker = EvaluationTracker()

    tracker.bind_objective_function(
        lambda x: float(np.sum(x ** 2))
    )

    fitness = tracker.evaluate(
        np.array([1.0, 2.0])
    )

    assert fitness == 5.0
    assert tracker.fe_count == 1
    assert tracker.best_fitness == 5.0


def test_tracker_rejects_non_callable_objective():
    tracker = EvaluationTracker()

    with pytest.raises(TypeError):
        tracker.bind_objective_function(123)


def test_tracker_rejects_second_objective_binding():
    tracker = EvaluationTracker(
        objective_function=lambda x: float(np.sum(x ** 2))
    )

    with pytest.raises(RuntimeError):
        tracker.bind_objective_function(
            lambda x: float(np.sum(x))
        )


def test_tracker_rejects_binding_after_evaluation():
    tracker = EvaluationTracker(
        objective_function=lambda x: float(np.sum(x ** 2))
    )

    tracker.evaluate(np.array([1.0, 2.0]))

    with pytest.raises(RuntimeError):
        tracker.bind_objective_function(
            lambda x: float(np.sum(x))
        )


def test_tracker_rejects_evaluation_without_objective():
    tracker = EvaluationTracker()

    with pytest.raises(RuntimeError):
        tracker.evaluate(np.array([1.0, 2.0]))

    assert tracker.fe_count == 0
    assert tracker.best_fitness is None
    assert tracker.best_solution is None
    assert tracker.convergence == []