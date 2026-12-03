
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from mha.core import EvaluationTracker
from mha.benchmarks import opfunu_problem_factory
from mha.benchmarks import opfunu as opfunu_adapter


# ---------------------------------------------------------------------
# Fake OPFUNU benchmark
# ---------------------------------------------------------------------

class F12017:
    
    instances = []

    def __init__(self, ndim):
        self.ndim = ndim
        self.lb = np.full(ndim, -100.0)
        self.ub = np.full(ndim, 100.0)
        self.name = "Fake CEC 2017 F1"
        self.n_fe = 0

        self.__class__.instances.append(self)

    def evaluate(self, solution):
        self.n_fe += 1
        return float(np.sum(np.asarray(solution) ** 2))


def make_context(
    *,
    dimension=3,
    lower=-100.0,
    upper=100.0,
    suite="2017",
    function_class="F12017",
    provider="opfunu",
    provider_version="1.0.4",
    minmax="min",
):
    return {
        "identity": {
            "experiment_id": "test_experiment",
            "trial_id": "trial_42",
            "algorithm": "TestAlgorithm",
            "problem": "CEC2017_F1_3D",
            "seed": 42,
        },
        "configuration": {
            "dimension": dimension,
            "minmax": minmax,
            "algorithm_params": {},
        },
        "budget": {
            "max_fe": 100,
        },
        "objective_function": None,
        "problem_data": {
            "bounds": (lower, upper),
            "metadata": {
                "provider": provider,
                "provider_version": provider_version,
                "suite": suite,
                "function_class": function_class,
            },
        },
    }


@pytest.fixture
def fake_opfunu(monkeypatch):
    """Provide a fake OPFUNU module and version."""

    F12017.instances.clear()

    module = SimpleNamespace(
        get_functions_based_classname=lambda suite: (
            [F12017] if suite == "2017" else []
        )
    )

    monkeypatch.setattr(
        opfunu_adapter,
        "_load_opfunu",
        lambda: module,
    )

    monkeypatch.setattr(
        opfunu_adapter,
        "_get_installed_opfunu_version",
        lambda: "1.0.4",
    )

    return module


# ---------------------------------------------------------------------
# Factory integration
# ---------------------------------------------------------------------

def test_opfunu_factory_builds_optimization_problem(fake_opfunu):
    tracker = EvaluationTracker(
        objective_function=None,
        minmax="min",
    )

    problem = opfunu_problem_factory(
        make_context(),
        tracker,
    )

    assert problem.name == "CEC2017_F1_3D"
    assert problem.dimension == 3
    assert problem.minmax == "min"

    assert problem.tracker is tracker
    assert callable(tracker.objective_function)

    assert (
        problem.objective_function
        is tracker.objective_function
    )

    assert problem.metadata["provider"] == "opfunu"
    assert problem.metadata["provider_version"] == "1.0.4"
    assert problem.metadata["suite"] == "2017"
    assert problem.metadata["function_class"] == "F12017"

    np.testing.assert_array_equal(
        problem.lb,
        np.array([-100.0, -100.0, -100.0]),
    )

    np.testing.assert_array_equal(
        problem.ub,
        np.array([100.0, 100.0, 100.0]),
    )

    # Factory initialization must not evaluate the objective.
    assert tracker.fe_count == 0
    assert len(tracker.convergence) == 0

    assert F12017.instances[0].n_fe == 0


def test_opfunu_factory_uses_tracker_for_evaluations(fake_opfunu):
    tracker = EvaluationTracker(
        objective_function=None,
        minmax="min",
    )

    problem = opfunu_problem_factory(
        make_context(),
        tracker,
    )

    solution = np.array([1.0, 2.0, 3.0])

    fitness = problem.obj_func(solution)

    assert fitness == 14.0

    assert tracker.fe_count == 1
    assert tracker.best_fitness == 14.0

    np.testing.assert_array_equal(
        tracker.best_solution,
        solution,
    )

    assert tracker.convergence == [
        {
            "fe": 1,
            "best_fitness": 14.0,
        }
    ]

    # OPFUNU's internal counter is diagnostic only.
    assert F12017.instances[0].n_fe == 1


def test_opfunu_factory_creates_independent_instances(fake_opfunu):
    first_tracker = EvaluationTracker(
        objective_function=None,
        minmax="min",
    )

    second_tracker = EvaluationTracker(
        objective_function=None,
        minmax="min",
    )

    first_problem = opfunu_problem_factory(
        make_context(),
        first_tracker,
    )

    second_problem = opfunu_problem_factory(
        make_context(),
        second_tracker,
    )

    assert len(F12017.instances) == 2

    first_benchmark = F12017.instances[0]
    second_benchmark = F12017.instances[1]

    assert first_benchmark is not second_benchmark

    assert (
        first_problem.objective_function
        is not second_problem.objective_function
    )

    first_problem.obj_func(
        np.array([1.0, 1.0, 1.0])
    )

    assert first_tracker.fe_count == 1
    assert second_tracker.fe_count == 0

    assert first_benchmark.n_fe == 1
    assert second_benchmark.n_fe == 0


# ---------------------------------------------------------------------
# Metadata and provider validation
# ---------------------------------------------------------------------

def test_opfunu_factory_rejects_invalid_provider(fake_opfunu):
    tracker = EvaluationTracker(None, "min")

    context = make_context(provider="another_provider")

    with pytest.raises(
        ValueError,
        match="provider must be 'opfunu'",
    ):
        opfunu_problem_factory(context, tracker)


def test_opfunu_factory_rejects_missing_metadata_field(fake_opfunu):
    tracker = EvaluationTracker(None, "min")

    context = make_context()
    del context["problem_data"]["metadata"]["suite"]

    with pytest.raises(
        ValueError,
        match="missing required fields",
    ):
        opfunu_problem_factory(context, tracker)


def test_opfunu_factory_rejects_version_mismatch(
    fake_opfunu,
    monkeypatch,
):
    tracker = EvaluationTracker(None, "min")

    monkeypatch.setattr(
        opfunu_adapter,
        "_get_installed_opfunu_version",
        lambda: "1.0.5",
    )

    with pytest.raises(
        ValueError,
        match="version mismatch",
    ):
        opfunu_problem_factory(
            make_context(),
            tracker,
        )


def test_opfunu_factory_rejects_unknown_function_class(fake_opfunu):
    tracker = EvaluationTracker(None, "min")

    context = make_context(
        function_class="F9992017",
    )

    with pytest.raises(
        ValueError,
        match="was not found",
    ):
        opfunu_problem_factory(context, tracker)


def test_opfunu_factory_rejects_unknown_suite(fake_opfunu):
    tracker = EvaluationTracker(None, "min")

    context = make_context(
        suite="2099",
    )

    with pytest.raises(
        ValueError,
        match="was not found",
    ):
        opfunu_problem_factory(context, tracker)


# ---------------------------------------------------------------------
# Dimension and bounds validation
# ---------------------------------------------------------------------

def test_opfunu_factory_rejects_bounds_mismatch(fake_opfunu):
    tracker = EvaluationTracker(None, "min")

    context = make_context(
        lower=-50.0,
        upper=50.0,
    )

    with pytest.raises(
        ValueError,
        match="bounds do not match",
    ):
        opfunu_problem_factory(context, tracker)


def test_opfunu_factory_supports_vector_bounds(fake_opfunu):
    class FakeVectorBounds:

        def __init__(self, ndim):
            self.ndim = ndim
            self.lb = np.array([-1.0, -2.0, -3.0])
            self.ub = np.array([1.0, 2.0, 3.0])
            self.name = "Fake Vector Bounds"
            self.n_fe = 0

        def evaluate(self, solution):
            self.n_fe += 1
            return float(np.sum(np.asarray(solution) ** 2))

    fake_opfunu.get_functions_based_classname = (
        lambda suite: [FakeVectorBounds]
    )

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        lower=[-1.0, -2.0, -3.0],
        upper=[1.0, 2.0, 3.0],
    )
    
    context["problem_data"]["metadata"]["function_class"] = (
        "FakeVectorBounds"
    )

    problem = opfunu_problem_factory(
        context,
        tracker,
    )

    np.testing.assert_array_equal(
        problem.lb,
        np.array([-1.0, -2.0, -3.0]),
    )

    np.testing.assert_array_equal(
        problem.ub,
        np.array([1.0, 2.0, 3.0]),
    )


def test_opfunu_factory_rejects_tracker_minmax_mismatch(fake_opfunu):
    tracker = EvaluationTracker(None, "max")

    context = make_context(minmax="min")

    with pytest.raises(
        ValueError,
        match="tracker.minmax",
    ):
        opfunu_problem_factory(context, tracker)


# ---------------------------------------------------------------------
# Multiprocessing compatibility
# ---------------------------------------------------------------------

def test_opfunu_factory_is_picklable():
    serialized = pickle.dumps(
        opfunu_problem_factory
    )

    restored = pickle.loads(serialized)

    assert restored is opfunu_problem_factory
