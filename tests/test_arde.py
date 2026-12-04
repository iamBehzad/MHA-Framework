import numpy as np
import pytest
from mealpy import FloatVar

from mha.optimizers.arde import ARDE


def sphere(solution):
    return float(np.sum(np.asarray(solution, dtype=float) ** 2))


def make_problem(objective=sphere, minmax="min"):
    return {
        "bounds": FloatVar(lb=(-5.0,) * 5, ub=(5.0,) * 5, name="x"),
        "minmax": minmax,
        "obj_func": objective,
    }


def test_arde_runs_with_mealpy_and_respects_bounds():
    model = ARDE(epoch=8, pop_size=10)
    best = model.solve(make_problem(), seed=17)

    assert np.isfinite(best.target.fitness)
    assert best.solution.shape == (5,)
    assert np.all(best.solution >= -5.0)
    assert np.all(best.solution <= 5.0)
    assert len(model.pop) == 10


def test_arde_is_reproducible_for_same_seed():
    first = ARDE(epoch=8, pop_size=10).solve(make_problem(), seed=123)
    second = ARDE(epoch=8, pop_size=10).solve(make_problem(), seed=123)

    assert first.target.fitness == pytest.approx(second.target.fitness)
    np.testing.assert_allclose(first.solution, second.solution)


def test_arde_supports_maximization():
    def maximize_objective(solution):
        return -sphere(solution)

    best = ARDE(epoch=8, pop_size=10).solve(
        make_problem(maximize_objective, minmax="max"),
        seed=23,
    )

    assert np.isfinite(best.target.fitness)
    assert best.target.fitness >= -125.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pop_size": 5},
        {"memory_size": 0},
        {"archive_rate": 0.0},
        {"archive_rate": 1.1},
        {"epsilon": -0.1},
        {"epsilon": 1.1},
        {"learning_rate": 0.0},
        {"learning_rate": 1.1},
    ],
)
def test_arde_rejects_invalid_parameters(kwargs):
    with pytest.raises((TypeError, ValueError)):
        ARDE(**kwargs)


def test_arde_records_adaptive_rewards_and_archive():
    model = ARDE(epoch=5, pop_size=10, archive_rate=0.2)
    model.solve(make_problem(), seed=31)

    assert set(model.strategy_values) == set(model.STRATEGIES)
    assert all(
        len(memory) <= model.memory_size
        for memory in model.strategy_memory.values()
    )
    assert len(model.archive) <= 2
