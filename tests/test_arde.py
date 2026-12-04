import numpy as np
import pytest

from mha.core import EvaluationTracker, OptimizationProblem
from mha.optimizers.arde import ARDE


def make_problem(objective, minmax="min", dimension=5):
    tracker = EvaluationTracker(objective, minmax=minmax)
    problem = OptimizationProblem(
        name="test_problem",
        bounds=([-5.0] * dimension, [5.0] * dimension),
        dimension=dimension,
        minmax=minmax,
        tracker=tracker,
    )
    return problem, tracker


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epoch": 0},
        {"pop_size": 5},
        {"memory_size": 0},
        {"archive_rate": 0},
        {"archive_rate": 1.1},
        {"epsilon": -0.1},
        {"epsilon": 1.1},
    ],
)
def test_invalid_constructor_parameters_are_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        ARDE(**kwargs)


def test_constructor_exposes_simple_bandit_parameters_only():
    optimizer = ARDE(epoch=2, pop_size=6, memory_size=4, epsilon=0.2)

    assert optimizer.get_parameters() == {
        "epoch": 2,
        "pop_size": 6,
        "memory_size": 4,
        "archive_rate": 0.1,
        "epsilon": 0.2,
    }
    assert not hasattr(optimizer, "learning_rate")


def test_minimization_run_uses_tracker_and_mealpy_lifecycle():
    problem, tracker = make_problem(
        lambda x: float(np.sum(x**2)),
        minmax="min",
    )
    optimizer = ARDE(epoch=3, pop_size=6)

    best = optimizer.solve(problem, mode="single", seed=17)

    assert np.isfinite(best.target.fitness)
    assert tracker.fe_count == 6 * (3 + 1)
    assert len(optimizer.strategy_memory) == len(ARDE.STRATEGIES)
    assert all(
        len(memory) <= optimizer.memory_size
        for memory in optimizer.strategy_memory.values()
    )


def test_maximization_run_uses_correct_fitness_direction():
    problem, tracker = make_problem(
        lambda x: float(-np.sum(x**2)),
        minmax="max",
    )
    optimizer = ARDE(epoch=2, pop_size=6)

    best = optimizer.solve(problem, mode="single", seed=19)

    assert np.isfinite(best.target.fitness)
    assert tracker.fe_count == 6 * (2 + 1)
    assert all(
        agent.target.fitness <= best.target.fitness
        for agent in optimizer.pop
    )


def test_same_seed_produces_same_result():
    results = []

    for _ in range(2):
        problem, _ = make_problem(lambda x: float(np.sum(x**2)))
        optimizer = ARDE(epoch=4, pop_size=8)
        best = optimizer.solve(problem, mode="single", seed=123)
        results.append((best.target.fitness, best.solution.copy()))

    assert results[0][0] == results[1][0]
    np.testing.assert_array_equal(results[0][1], results[1][1])


def test_bandit_value_uses_mean_recent_reward_and_original_smoothing():
    optimizer = ARDE(memory_size=3)
    optimizer.initialize_variables()

    optimizer._record_reward("rand_1", 10.0)
    assert optimizer.strategy_values["rand_1"] == pytest.approx(1.0)

    optimizer._record_reward("rand_1", 0.0)
    assert optimizer.strategy_values["rand_1"] == pytest.approx(0.95)


def test_reward_respects_minimization_and_maximization():
    optimizer = ARDE()
    optimizer.problem = type("ProblemStub", (), {"minmax": "min"})()
    assert optimizer._reward(10.0, 7.0) == 3.0
    assert optimizer._reward(7.0, 10.0) == 0.0

    optimizer.problem.minmax = "max"
    assert optimizer._reward(7.0, 10.0) == 3.0
    assert optimizer._reward(10.0, 7.0) == 0.0


def test_best_2_mutation_uses_four_difference_donors():
    optimizer = ARDE()
    vectors = [
        np.array([float(i), float(i + 1)])
        for i in range(6)
    ]
    optimizer.pop = [
        type("AgentStub", (), {"solution": vector})()
        for vector in vectors
    ]
    optimizer.g_best = type(
        "AgentStub",
        (),
        {"solution": np.array([20.0, 21.0])},
    )()

    donors = [
        np.array([1.0, 2.0]),
        np.array([3.0, 4.0]),
        np.array([5.0, 6.0]),
        np.array([7.0, 8.0]),
    ]
    optimizer._sample_donors = lambda target_index, count: donors

    actual = optimizer._mutate("best_2", 0, 0.5)
    expected = (
        optimizer.g_best.solution
        + 0.5 * (donors[0] - donors[1])
        + 0.5 * (donors[2] - donors[3])
    )

    np.testing.assert_array_equal(actual, expected)


def test_equal_fitness_is_not_a_success_for_maximization():
    optimizer = ARDE()
    optimizer.problem = type("ProblemStub", (), {"minmax": "max"})()

    assert not optimizer._is_strictly_better(5.0, 5.0)
    assert optimizer._is_strictly_better(6.0, 5.0)
