import copy

import pytest

from mha.validation import ResultValidator


@pytest.fixture
def validator():
    return ResultValidator()


@pytest.fixture
def valid_trial():
    return {
        "identity": {
            "experiment_id": "exp_001",
            "trial_id": "trial_001",
            "algorithm": "DE",
            "problem": "Sphere",
            "seed": 42,
        },
        "configuration": {
            "dimension": 3,
            "minmax": "min",
            "epoch": 100,
            "pop_size": 30,
        },
        "execution": {
            "status": "success",
            "runtime_seconds": 2.5,
        },
        "optimization": {
            "best_fitness": 2.0,
            "best_solution": [1.0, 1.0, 0.0],
        },
        "budget": {
            "requested_fe": 3,
            "actual_fe": 3,
            "internal_fe": 3,
        },
        "convergence": [
            {"fe": 1, "best_fitness": 9.0},
            {"fe": 2, "best_fitness": 5.0},
            {"fe": 3, "best_fitness": 2.0},
        ],
        "environment": {
            "python_version": "3.11.0",
            "mealpy_version": "3.0.3",
        },
        "error": None,
        "diagnostics": {},
        "schema_version": "1.0",
    }


@pytest.fixture
def valid_experiment():
    return {
        "identity": {
            "experiment_id": "exp_001",
            "algorithm": "DE",
        },
        "status": "completed",
        "counts": {
            "total": 3,
            "success": 2,
            "failed": 1,
        },
        "timing": {
            "runtime_seconds": 12.5,
        },
        "trial_files": [
            "trial_1.json",
            "trial_2.json",
            "trial_3.json",
        ],
        "schema_version": "1.0",
    }


# ======================================================
# TrialResult tests
# ======================================================

def test_valid_trial(validator, valid_trial):
    assert validator.validate_trial(valid_trial) is True


def test_valid_trial_with_fe_overshoot(validator, valid_trial):
    valid_trial["budget"]["actual_fe"] = 4
    valid_trial["budget"]["internal_fe"] = 4

    valid_trial["convergence"].append(
        {"fe": 4, "best_fitness": 1.5}
    )

    valid_trial["optimization"]["best_fitness"] = 1.5

    assert validator.validate_trial(valid_trial) is True


def test_invalid_trial_schema_version(validator, valid_trial):
    valid_trial["schema_version"] = "2.0"

    with pytest.raises(ValueError, match="schema_version"):
        validator.validate_trial(valid_trial)


def test_invalid_trial_status(validator, valid_trial):
    valid_trial["execution"]["status"] = "unknown"

    with pytest.raises(ValueError, match="status"):
        validator.validate_trial(valid_trial)


def test_invalid_trial_seed(validator, valid_trial):
    valid_trial["identity"]["seed"] = -1

    with pytest.raises(ValueError, match="seed"):
        validator.validate_trial(valid_trial)


def test_invalid_trial_dimension(validator, valid_trial):
    valid_trial["configuration"]["dimension"] = 0

    with pytest.raises(ValueError, match="dimension"):
        validator.validate_trial(valid_trial)


def test_invalid_trial_minmax(validator, valid_trial):
    valid_trial["configuration"]["minmax"] = "maximize"

    with pytest.raises(ValueError, match="minmax"):
        validator.validate_trial(valid_trial)


def test_invalid_best_fitness(validator, valid_trial):
    valid_trial["optimization"]["best_fitness"] = float("nan")

    with pytest.raises(ValueError, match="best_fitness"):
        validator.validate_trial(valid_trial)


def test_invalid_best_solution_dimension(validator, valid_trial):
    valid_trial["optimization"]["best_solution"] = [1.0, 2.0]

    with pytest.raises(ValueError, match="length"):
        validator.validate_trial(valid_trial)


def test_invalid_best_solution_value(validator, valid_trial):
    valid_trial["optimization"]["best_solution"] = [
        1.0,
        float("inf"),
        0.0,
    ]

    with pytest.raises(ValueError, match="finite"):
        validator.validate_trial(valid_trial)


def test_invalid_requested_fe(validator, valid_trial):
    valid_trial["budget"]["requested_fe"] = 0

    with pytest.raises(ValueError, match="requested_fe"):
        validator.validate_trial(valid_trial)


def test_successful_trial_below_requested_fe(validator, valid_trial):
    valid_trial["budget"]["requested_fe"] = 10

    with pytest.raises(ValueError, match="requested FE"):
        validator.validate_trial(valid_trial)


def test_invalid_convergence_length(validator, valid_trial):
    valid_trial["convergence"].pop()

    with pytest.raises(ValueError, match="convergence length"):
        validator.validate_trial(valid_trial)


def test_invalid_convergence_order(validator, valid_trial):
    valid_trial["convergence"][1]["fe"] = 1

    with pytest.raises(ValueError, match="strictly increasing"):
        validator.validate_trial(valid_trial)


def test_invalid_convergence_sequence(validator, valid_trial):
    valid_trial["convergence"][1]["fe"] = 3

    with pytest.raises(ValueError, match="increase by exactly 1"):
        validator.validate_trial(valid_trial)


def test_invalid_minimization_monotonicity(validator, valid_trial):
    valid_trial["convergence"][1]["best_fitness"] = 10.0

    with pytest.raises(ValueError, match="not monotonic"):
        validator.validate_trial(valid_trial)


def test_invalid_final_convergence_fitness(validator, valid_trial):
    valid_trial["convergence"][-1]["best_fitness"] = 1.0

    with pytest.raises(ValueError, match="does not match"):
        validator.validate_trial(valid_trial)


def test_successful_trial_with_error(validator, valid_trial):
    valid_trial["error"] = {"message": "Unexpected error"}

    with pytest.raises(ValueError, match="error=None"):
        validator.validate_trial(valid_trial)


def test_failed_trial_without_error(validator, valid_trial):
    valid_trial["execution"]["status"] = "failed"

    with pytest.raises(ValueError, match="error information"):
        validator.validate_trial(valid_trial)


def test_failed_trial_with_partial_result(validator, valid_trial):
    valid_trial["execution"]["status"] = "failed"
    valid_trial["execution"]["runtime_seconds"] = 1.2

    valid_trial["budget"]["requested_fe"] = 10
    valid_trial["budget"]["actual_fe"] = 2
    valid_trial["budget"]["internal_fe"] = 2

    valid_trial["optimization"]["best_fitness"] = 5.0
    valid_trial["optimization"]["best_solution"] = [1.0, 2.0, 0.0]

    valid_trial["convergence"] = [
        {"fe": 1, "best_fitness": 9.0},
        {"fe": 2, "best_fitness": 5.0},
    ]

    valid_trial["error"] = {
        "type": "RuntimeError",
        "message": "Example failure",
    }

    assert validator.validate_trial(valid_trial) is True


def test_trial_input_is_not_modified(validator, valid_trial):
    original = copy.deepcopy(valid_trial)

    validator.validate_trial(valid_trial)

    assert valid_trial == original


# ======================================================
# ExperimentResult tests
# ======================================================

def test_valid_experiment(validator, valid_experiment):
    assert validator.validate_experiment(valid_experiment) is True


def test_invalid_experiment_status(validator, valid_experiment):
    valid_experiment["status"] = "unknown"

    with pytest.raises(ValueError, match="status"):
        validator.validate_experiment(valid_experiment)


def test_invalid_experiment_identity(validator, valid_experiment):
    valid_experiment["identity"]["experiment_id"] = ""

    with pytest.raises(ValueError, match="experiment_id"):
        validator.validate_experiment(valid_experiment)


def test_invalid_experiment_counts(validator, valid_experiment):
    valid_experiment["counts"]["success"] = 5

    with pytest.raises(ValueError, match="cannot exceed total"):
        validator.validate_experiment(valid_experiment)


def test_completed_experiment_with_unaccounted_trials(
    validator,
    valid_experiment,
):
    valid_experiment["counts"]["success"] = 1
    valid_experiment["counts"]["failed"] = 1

    with pytest.raises(ValueError, match="account for all trials"):
        validator.validate_experiment(valid_experiment)


def test_invalid_experiment_runtime(validator, valid_experiment):
    valid_experiment["timing"]["runtime_seconds"] = -1

    with pytest.raises(ValueError, match="runtime_seconds"):
        validator.validate_experiment(valid_experiment)


def test_duplicate_trial_files(validator, valid_experiment):
    valid_experiment["trial_files"].append("trial_1.json")

    with pytest.raises(ValueError, match="duplicates"):
        validator.validate_experiment(valid_experiment)


def test_invalid_trial_file_name(validator, valid_experiment):
    valid_experiment["trial_files"][0] = ""

    with pytest.raises(ValueError, match="non-empty string"):
        validator.validate_experiment(valid_experiment)


def test_running_experiment_can_be_incomplete(
    validator,
    valid_experiment,
):
    valid_experiment["status"] = "running"
    valid_experiment["counts"]["total"] = 10

    assert validator.validate_experiment(valid_experiment) is True