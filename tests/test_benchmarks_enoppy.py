
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from mha.core import EvaluationTracker
from mha.benchmarks import enoppy_problem_factory
from mha.benchmarks import enoppy as enoppy_adapter


# ---------------------------------------------------------------------
# Fake ENOPPY base class
# ---------------------------------------------------------------------

class FakeEngineer:

    def default_penalty(self, list_objs, list_cons):
        result = np.zeros_like(list_objs)

        for idx, value in enumerate(list_objs):
            penalty = self.w * sum(
                max(0.0, constraint)
                for constraint in list_cons
            )
            result[idx] = value + penalty

        return result



# ---------------------------------------------------------------------
# Fake ENOPPY engineering problems
# ---------------------------------------------------------------------

class FakeSpringProblem(FakeEngineer):

    instances = []

    def __init__(self):
        self.name = "Fake Spring Problem"
        self.n_dims = 3
        self.n_objs = 1
        self.n_cons = 2

        self.bounds = [
            (0.05, 2.0),
            (0.25, 1.3),
            (2.0, 15.0),
        ]

        self.lb = np.array([0.05, 0.25, 2.0])
        self.ub = np.array([2.0, 1.3, 15.0])

        self.n_fe = 0
        self.w = 1e8

        self.f_penalty = self.default_penalty

        self.__class__.instances.append(self)

    def get_objs(self, solution):
        return np.array([
            float(np.sum(np.asarray(solution) ** 2))
        ])

    def get_cons(self, solution):
        return np.array([0.5, -1.0])

    def evaluate(self, solution):
        self.n_fe += 1

        if len(solution) != self.n_dims:
            raise ValueError("Invalid solution dimension.")

        return self.f_penalty(
            self.get_objs(solution),
            self.get_cons(solution),
        )


class FakeMultiObjectiveProblem(FakeSpringProblem):

    def __init__(self):
        super().__init__()
        self.n_objs = 2


class FakeUnconstrainedProblem(FakeSpringProblem):

    def __init__(self):
        super().__init__()
        self.n_cons = 0

    def get_cons(self, solution):
        return np.array([])


class FakeInvalidOutputProblem(FakeSpringProblem):

    def evaluate(self, solution):
        self.n_fe += 1
        return np.array([1.0, 2.0])


class FakeNonFiniteProblem(FakeSpringProblem):

    def evaluate(self, solution):
        self.n_fe += 1
        return np.array([np.inf])



class FakeBooleanOutputProblem(FakeSpringProblem):

    def evaluate(self, solution):
        self.n_fe += 1
        return np.array([True])
    
    
    

class FakeStringOutputProblem(FakeSpringProblem):

    def evaluate(self, solution):
        self.n_fe += 1
        return np.array(["12.5"])


class FakeNumpyFloatPenaltyProblem(FakeSpringProblem):

    def __init__(self):
        super().__init__()
        self.w = np.float64(1e8)


class FakeBooleanPenaltyProblem(FakeSpringProblem):

    def __init__(self):
        super().__init__()
        self.w = np.bool_(True)


class FakeBooleanBoundsProblem(FakeSpringProblem):

    def __init__(self):
        super().__init__()
        self.bounds = [
            (False, 2.0),
            (0.25, 1.3),
            (2.0, 15.0),
        ]


class FakeStringBoundsProblem(FakeSpringProblem):

    def __init__(self):
        super().__init__()
        self.bounds = [
            ("0.05", 2.0),
            (0.25, 1.3),
            (2.0, 15.0),
        ]


# ---------------------------------------------------------------------
# Test context
# ---------------------------------------------------------------------

def make_context(
    *,
    dimension=3,
    lower=(0.05, 0.25, 2.0),
    upper=(2.0, 1.3, 15.0),
    provider="enoppy",
    provider_version="0.1.1",
    module="fake_enoppy",
    problem_class="FakeSpringProblem",
    minmax="min",
    penalty_policy="default",
):
    return {
        "identity": {
            "experiment_id": "test_experiment",
            "trial_id": "trial_42",
            "algorithm": "TestAlgorithm",
            "problem": "TensionCompressionSpring",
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
                "module": module,
                "problem_class": problem_class,
                "penalty_policy": penalty_policy,
            },
        },
    }


# ---------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def fake_enoppy(monkeypatch):

    FakeSpringProblem.instances.clear()

    module = SimpleNamespace(
        FakeSpringProblem=FakeSpringProblem,
        FakeMultiObjectiveProblem=FakeMultiObjectiveProblem,
        FakeUnconstrainedProblem=FakeUnconstrainedProblem,
        FakeInvalidOutputProblem=FakeInvalidOutputProblem,
        FakeNonFiniteProblem=FakeNonFiniteProblem,
        FakeBooleanOutputProblem=FakeBooleanOutputProblem,
        FakeStringOutputProblem=FakeStringOutputProblem,
        FakeNumpyFloatPenaltyProblem=FakeNumpyFloatPenaltyProblem,
        FakeBooleanPenaltyProblem=FakeBooleanPenaltyProblem,
        FakeBooleanBoundsProblem=FakeBooleanBoundsProblem,
        FakeStringBoundsProblem=FakeStringBoundsProblem,
    )

    monkeypatch.setattr(
        enoppy_adapter,
        "_load_enoppy",
        lambda: FakeEngineer,
    )

    monkeypatch.setattr(
        enoppy_adapter,
        "_get_installed_enoppy_version",
        lambda: "0.1.1",
    )

    monkeypatch.setattr(
        enoppy_adapter,
        "import_module",
        lambda name: module if name == "fake_enoppy" else None,
    )

    return module


# ---------------------------------------------------------------------
# Factory integration
# ---------------------------------------------------------------------

def test_enoppy_factory_builds_optimization_problem(fake_enoppy):

    tracker = EvaluationTracker(
        objective_function=None,
        minmax="min",
    )

    problem = enoppy_problem_factory(
        make_context(),
        tracker,
    )

    assert problem.name == "TensionCompressionSpring"
    assert problem.dimension == 3
    assert problem.minmax == "min"

    assert problem.tracker is tracker
    assert callable(tracker.objective_function)

    assert (
        problem.objective_function
        is tracker.objective_function
    )

    assert problem.metadata["provider"] == "enoppy"
    assert problem.metadata["provider_version"] == "0.1.1"

    assert problem.metadata["benchmark_name"] == "Fake Spring Problem"

    assert problem.metadata["n_objectives"] == 1
    assert problem.metadata["n_constraints"] == 2

    assert (
        problem.metadata["constraint_handling"]["method"]
        == "enoppy_default_penalty"
    )

    np.testing.assert_array_equal(
        problem.lb,
        np.array([0.05, 0.25, 2.0]),
    )

    np.testing.assert_array_equal(
        problem.ub,
        np.array([2.0, 1.3, 15.0]),
    )

    # Factory initialization must not evaluate the objective.
    assert tracker.fe_count == 0
    assert len(tracker.convergence) == 0

    assert FakeSpringProblem.instances[0].n_fe == 0


def test_enoppy_factory_uses_tracker_and_preserves_penalty(fake_enoppy):

    tracker = EvaluationTracker(
        objective_function=None,
        minmax="min",
    )

    problem = enoppy_problem_factory(
        make_context(),
        tracker,
    )

    solution = np.array([1.0, 2.0, 3.0])

    fitness = problem.obj_func(solution)

    # Raw objective = 1^2 + 2^2 + 3^2 = 14
    # Constraint violation = max(0, 0.5) + max(0, -1) = 0.5
    # Penalty = 1e8 * 0.5
    # Final objective = 50,000,014

    assert fitness == pytest.approx(50_000_014.0)

    assert isinstance(fitness, float)

    assert tracker.fe_count == 1
    assert tracker.best_fitness == pytest.approx(50_000_014.0)

    np.testing.assert_array_equal(
        tracker.best_solution,
        solution,
    )

    assert tracker.convergence == [
        {
            "fe": 1,
            "best_fitness": pytest.approx(50_000_014.0),
        }
    ]

    # ENOPPY internal FE is diagnostic only.
    assert FakeSpringProblem.instances[0].n_fe == 1


def test_enoppy_factory_creates_independent_instances(fake_enoppy):

    first_tracker = EvaluationTracker(None, "min")
    second_tracker = EvaluationTracker(None, "min")

    first_problem = enoppy_problem_factory(
        make_context(),
        first_tracker,
    )

    second_problem = enoppy_problem_factory(
        make_context(),
        second_tracker,
    )

    assert len(FakeSpringProblem.instances) == 2

    first_benchmark = FakeSpringProblem.instances[0]
    second_benchmark = FakeSpringProblem.instances[1]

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
# Provider and metadata validation
# ---------------------------------------------------------------------

def test_enoppy_factory_rejects_invalid_provider(fake_enoppy):

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        provider="another_provider",
    )

    with pytest.raises(
        ValueError,
        match="provider must be 'enoppy'",
    ):
        enoppy_problem_factory(context, tracker)


def test_enoppy_factory_rejects_missing_metadata_field(fake_enoppy):

    tracker = EvaluationTracker(None, "min")

    context = make_context()

    del context["problem_data"]["metadata"]["module"]

    with pytest.raises(
        ValueError,
        match="missing required fields",
    ):
        enoppy_problem_factory(context, tracker)


def test_enoppy_factory_rejects_version_mismatch(
    fake_enoppy,
    monkeypatch,
):

    tracker = EvaluationTracker(None, "min")

    monkeypatch.setattr(
        enoppy_adapter,
        "_get_installed_enoppy_version",
        lambda: "0.1.2",
    )

    with pytest.raises(
        ValueError,
        match="version mismatch",
    ):
        enoppy_problem_factory(
            make_context(),
            tracker,
        )


def test_enoppy_factory_rejects_unknown_problem_class(fake_enoppy):

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        problem_class="UnknownProblem",
    )

    with pytest.raises(
        TypeError,
        match="must resolve to a class",
    ):
        enoppy_problem_factory(context, tracker)


def test_enoppy_factory_rejects_non_engineer_class(
    fake_enoppy,
    monkeypatch,
):

    class UnrelatedProblem:
        pass

    fake_enoppy.UnrelatedProblem = UnrelatedProblem

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        problem_class="UnrelatedProblem",
    )

    with pytest.raises(
        TypeError,
        match="must inherit",
    ):
        enoppy_problem_factory(context, tracker)


def test_enoppy_factory_rejects_invalid_penalty_policy(fake_enoppy):

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        penalty_policy="custom",
    )

    with pytest.raises(
        ValueError,
        match="Only ENOPPY's default penalty policy",
    ):
        enoppy_problem_factory(context, tracker)




# ---------------------------------------------------------------------
# Dimension, objective, bounds and optimization direction
# ---------------------------------------------------------------------

def test_enoppy_factory_rejects_dimension_mismatch(fake_enoppy):

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        dimension=4,
    )

    with pytest.raises(
        ValueError,
        match="dimension does not match",
    ):
        enoppy_problem_factory(context, tracker)


def test_enoppy_factory_rejects_multiobjective_problem(fake_enoppy):

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        problem_class="FakeMultiObjectiveProblem",
    )

    with pytest.raises(
        ValueError,
        match="Only single-objective",
    ):
        enoppy_problem_factory(context, tracker)


def test_enoppy_factory_rejects_constrained_maximization(fake_enoppy):

    tracker = EvaluationTracker(None, "max")

    context = make_context(
        minmax="max",
    )

    with pytest.raises(
        ValueError,
        match="require minmax='min'",
    ):
        enoppy_problem_factory(context, tracker)


def test_enoppy_factory_supports_unconstrained_maximization(fake_enoppy):

    tracker = EvaluationTracker(None, "max")

    context = make_context(
        minmax="max",
        problem_class="FakeUnconstrainedProblem",
    )

    problem = enoppy_problem_factory(
        context,
        tracker,
    )

    assert problem.minmax == "max"
    assert problem.metadata["n_constraints"] == 0


def test_enoppy_factory_rejects_bounds_mismatch(fake_enoppy):

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        lower=(0.1, 0.25, 2.0),
    )

    with pytest.raises(
        ValueError,
        match="bounds do not match",
    ):
        enoppy_problem_factory(context, tracker)


def test_enoppy_factory_rejects_tracker_minmax_mismatch(fake_enoppy):

    tracker = EvaluationTracker(None, "max")

    context = make_context(
        minmax="min",
    )

    with pytest.raises(
        ValueError,
        match="tracker.minmax",
    ):
        enoppy_problem_factory(context, tracker)


# ---------------------------------------------------------------------
# Objective output validation
# ---------------------------------------------------------------------

def test_enoppy_factory_rejects_multi_value_evaluation_output(fake_enoppy):

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        problem_class="FakeInvalidOutputProblem",
    )

    problem = enoppy_problem_factory(
        context,
        tracker,
    )

    with pytest.raises(
        ValueError,
        match="exactly one value",
    ):
        problem.obj_func(
            np.array([1.0, 2.0, 3.0])
        )

    # Failed objective calls still count as FE.
    assert tracker.fe_count == 1

    # Failed evaluations must not enter convergence.
    assert tracker.convergence == []


def test_enoppy_factory_rejects_non_finite_evaluation_output(fake_enoppy):

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        problem_class="FakeNonFiniteProblem",
    )

    problem = enoppy_problem_factory(
        context,
        tracker,
    )

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        problem.obj_func(
            np.array([1.0, 2.0, 3.0])
        )

    assert tracker.fe_count == 1
    assert tracker.convergence == []


def test_enoppy_factory_rejects_boolean_evaluation_output(fake_enoppy):

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        problem_class="FakeBooleanOutputProblem",
    )

    problem = enoppy_problem_factory(
        context,
        tracker,
    )

    with pytest.raises(
        TypeError,
        match="not a boolean",
    ):
        problem.obj_func(
            np.array([1.0, 2.0, 3.0])
        )

    assert tracker.fe_count == 1
    assert tracker.convergence == []



def test_enoppy_factory_rejects_string_evaluation_output(fake_enoppy):

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        problem_class="FakeStringOutputProblem",
    )

    problem = enoppy_problem_factory(
        context,
        tracker,
    )

    with pytest.raises(
        TypeError,
        match="one numeric value",
    ):
        problem.obj_func(
            np.array([1.0, 2.0, 3.0])
        )

    assert tracker.fe_count == 1
    assert tracker.convergence == []


def test_enoppy_factory_accepts_numpy_float_penalty_weight(fake_enoppy):

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        problem_class="FakeNumpyFloatPenaltyProblem",
    )

    problem = enoppy_problem_factory(
        context,
        tracker,
    )

    assert problem.metadata["constraint_handling"]["penalty_weight"] == 1e8


def test_enoppy_factory_rejects_boolean_penalty_weight(fake_enoppy):

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        problem_class="FakeBooleanPenaltyProblem",
    )

    with pytest.raises(
        ValueError,
        match="penalty weight",
    ):
        enoppy_problem_factory(context, tracker)


@pytest.mark.parametrize(
    "problem_class",
    [
        "FakeBooleanBoundsProblem",
        "FakeStringBoundsProblem",
    ],
)
def test_enoppy_factory_rejects_invalid_provider_bounds(
    fake_enoppy,
    problem_class,
):

    tracker = EvaluationTracker(None, "min")

    context = make_context(
        problem_class=problem_class,
    )

    with pytest.raises(
        (TypeError, ValueError),
    ):
        enoppy_problem_factory(context, tracker)

# ---------------------------------------------------------------------
# Multiprocessing compatibility
# ---------------------------------------------------------------------

def test_enoppy_factory_is_picklable():

    serialized = pickle.dumps(
        enoppy_problem_factory
    )

    restored = pickle.loads(serialized)

    assert restored is enoppy_problem_factory


def test_enoppy_objective_is_picklable(fake_enoppy):

    tracker = EvaluationTracker(None, "min")

    problem = enoppy_problem_factory(
        make_context(),
        tracker,
    )

    original_objective = tracker.objective_function

    serialized = pickle.dumps(original_objective)
    restored = pickle.loads(serialized)

    solution = np.array([1.0, 2.0, 3.0])

    original_result = original_objective(solution)
    restored_result = restored(solution)

    assert restored_result == pytest.approx(original_result)

    assert restored.benchmark is not original_objective.benchmark