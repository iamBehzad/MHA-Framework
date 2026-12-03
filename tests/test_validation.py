
import copy

import pytest

from mha.validation import ResultValidator


@pytest.fixture
def validator():
    return ResultValidator()


@pytest.fixture
def valid_trial():
    return {
        "schema_version": "1.1",
        "identity": {
            "experiment_id": "exp_001",
            "trial_id": "trial_42",
            "seed": 42,
        },
        "configuration": {
            "algorithm_name": "TestAlgorithm",
            "problem_name": "TestProblem",
            "minmax": "min",
        },
        "execution": {
            "status": "success",
            "start_timestamp": "2026-11-28T10:00:00+00:00",
            "end_timestamp": "2026-11-28T10:00:02+00:00",
            "runtime": 2.0,
        },
        "optimization": {
            "best_fitness": 2.0,
            "best_solution": [1.0, 1.0, 0.0],
        },
        "budget": {
            "requested_fe": 100,
            "actual_fe": 100,
            "internal_fe": 100,
        },
        "convergence": [
            {
                "fe": fe,
                "best_fitness": (
                    9.0 if fe < 25
                    else 5.0 if fe < 100
                    else 2.0
                ),
            }
            for fe in range(1, 101)
        ],
        "environment": {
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
        "error": None,
        "diagnostics": {
            "fitness_match": True,
        },
    }


@pytest.fixture
def valid_experiment():
    return {
        "schema_version": "1.0",
        "experiment_id": "exp_001",
        "status": "completed",
        "execution_summary": {
            "total_trials": 2,
            "finished_trials": 2,
            "successful_trials": 1,
            "failed_trials": 1,
            "cancelled_trials": 0,
            "interrupted_trials": 0,
        },
        "timing": {
            "start_timestamp": "2026-11-28T10:00:00+00:00",
            "end_timestamp": "2026-11-28T10:00:10+00:00",
            "runtime": 10.0,
        },
        "trial_results": [
            {
                "trial_id": "trial_42",
                "seed": 42,
                "status": "success",
                "result_file": "trials/trial_42.json",
            },
            {
                "trial_id": "trial_123",
                "seed": 123,
                "status": "failed",
                "result_file": "trials/trial_123.json",
            },
        ],
        "artifacts": {
            "trial_directory": "trials",
        },
    }


@pytest.fixture
def failed_trial(valid_trial):
    trial = copy.deepcopy(valid_trial)

    trial["identity"]["trial_id"] = "trial_123"
    trial["identity"]["seed"] = 123

    trial["execution"]["status"] = "failed"
    trial["execution"]["runtime"] = 1.2

    trial["budget"]["requested_fe"] = 100
    trial["budget"]["actual_fe"] = 2
    trial["budget"]["internal_fe"] = 2

    trial["optimization"]["best_fitness"] = 5.0
    trial["optimization"]["best_solution"] = [1.0, 2.0, 0.0]

    trial["convergence"] = [
        {"fe": 1, "best_fitness": 9.0},
        {"fe": 2, "best_fitness": 5.0},
    ]

    trial["error"] = {
        "type": "RuntimeError",
        "message": "Example failure",
        "stage": "optimization",
    }

    return trial


# ============================================================
# TrialResult: valid schema
# ============================================================

def test_valid_trial(validator, valid_trial):
    assert validator.validate_trial(valid_trial) is True


def test_valid_trial_without_optional_diagnostics(
    validator,
    valid_trial,
):
    valid_trial.pop("diagnostics")

    assert validator.validate_trial(valid_trial) is True


def test_valid_trial_with_null_partial_optimization(
    validator,
    valid_trial,
):
    valid_trial["execution"]["status"] = "interrupted"
    valid_trial["optimization"] = {
        "best_fitness": None,
        "best_solution": None,
    }
    valid_trial["budget"]["actual_fe"] = 0
    valid_trial["budget"]["internal_fe"] = 0
    valid_trial["convergence"] = []
    valid_trial["error"] = None

    assert validator.validate_trial(valid_trial) is True


def test_valid_failed_trial_with_partial_result(
    validator,
    failed_trial,
):
    assert validator.validate_trial(failed_trial) is True


def test_valid_trial_with_fe_overshoot(
    validator,
    valid_trial,
):
    valid_trial["budget"]["actual_fe"] = 101
    valid_trial["budget"]["internal_fe"] = 101
    valid_trial["convergence"].append(
        {"fe": 101, "best_fitness": 1.5}
    )
    valid_trial["optimization"]["best_fitness"] = 1.5

    assert validator.validate_trial(valid_trial) is True


def test_successful_trial_below_requested_fe_is_not_rejected(
    validator,
    valid_trial,
):
    # Strict FE Enforcement is explicitly deferred to a future version.
    valid_trial["budget"]["requested_fe"] = 200

    assert validator.validate_trial(valid_trial) is True


# ============================================================
# TrialResult: top-level and section schema
# ============================================================

def test_invalid_trial_schema_version(validator, valid_trial):
    valid_trial["schema_version"] = "2.0"

    with pytest.raises(ValueError, match="schema_version"):
        validator.validate_trial(valid_trial)


def test_unknown_trial_top_level_key(validator, valid_trial):
    valid_trial["unexpected"] = True

    with pytest.raises(ValueError, match="Unknown field"):
        validator.validate_trial(valid_trial)


def test_unknown_identity_key(validator, valid_trial):
    valid_trial["identity"]["algorithm"] = "DE"

    with pytest.raises(ValueError, match="Unknown field"):
        validator.validate_trial(valid_trial)


def test_missing_trial_identity_field(validator, valid_trial):
    del valid_trial["identity"]["trial_id"]

    with pytest.raises(ValueError, match="identity.trial_id"):
        validator.validate_trial(valid_trial)


def test_invalid_trial_seed(validator, valid_trial):
    valid_trial["identity"]["seed"] = -1

    with pytest.raises(ValueError, match="identity.seed"):
        validator.validate_trial(valid_trial)


def test_boolean_seed_is_rejected(validator, valid_trial):
    valid_trial["identity"]["seed"] = True

    with pytest.raises(ValueError, match="identity.seed"):
        validator.validate_trial(valid_trial)


def test_invalid_configuration_name(validator, valid_trial):
    valid_trial["configuration"]["algorithm_name"] = ""

    with pytest.raises(ValueError, match="algorithm_name"):
        validator.validate_trial(valid_trial)


def test_unknown_configuration_key(validator, valid_trial):
    valid_trial["configuration"]["dimension"] = 3

    with pytest.raises(ValueError, match="Unknown field"):
        validator.validate_trial(valid_trial)


# ============================================================
# TrialResult: execution
# ============================================================

def test_invalid_trial_status(validator, valid_trial):
    valid_trial["execution"]["status"] = "unknown"

    with pytest.raises(ValueError, match="execution.status"):
        validator.validate_trial(valid_trial)


def test_non_string_trial_status_is_rejected(
    validator,
    valid_trial,
):
    valid_trial["execution"]["status"] = []

    with pytest.raises(ValueError, match="execution.status"):
        validator.validate_trial(valid_trial)


def test_invalid_trial_runtime(validator, valid_trial):
    valid_trial["execution"]["runtime"] = -1

    with pytest.raises(ValueError, match="execution.runtime"):
        validator.validate_trial(valid_trial)


def test_nan_trial_runtime(validator, valid_trial):
    valid_trial["execution"]["runtime"] = float("nan")

    with pytest.raises(ValueError, match="execution.runtime"):
        validator.validate_trial(valid_trial)


def test_invalid_start_timestamp(validator, valid_trial):
    valid_trial["execution"]["start_timestamp"] = "not-a-date"

    with pytest.raises(ValueError, match="start_timestamp"):
        validator.validate_trial(valid_trial)


def test_timestamp_without_timezone_is_rejected(
    validator,
    valid_trial,
):
    valid_trial["execution"]["start_timestamp"] = (
        "2026-11-28T10:00:00"
    )

    with pytest.raises(ValueError, match="start_timestamp"):
        validator.validate_trial(valid_trial)


def test_end_timestamp_before_start_is_rejected(
    validator,
    valid_trial,
):
    valid_trial["execution"]["end_timestamp"] = (
        "2026-11-28T09:00:00+00:00"
    )

    with pytest.raises(ValueError, match="cannot precede"):
        validator.validate_trial(valid_trial)


# ============================================================
# TrialResult: optimization
# ============================================================

def test_invalid_best_fitness(validator, valid_trial):
    valid_trial["optimization"]["best_fitness"] = float("nan")

    with pytest.raises(ValueError, match="best_fitness"):
        validator.validate_trial(valid_trial)


def test_invalid_best_solution_type(validator, valid_trial):
    valid_trial["optimization"]["best_solution"] = "not-a-vector"

    with pytest.raises(ValueError, match="list or tuple"):
        validator.validate_trial(valid_trial)


def test_empty_best_solution(validator, valid_trial):
    valid_trial["optimization"]["best_solution"] = []

    with pytest.raises(ValueError, match="cannot be empty"):
        validator.validate_trial(valid_trial)


def test_invalid_best_solution_value(validator, valid_trial):
    valid_trial["optimization"]["best_solution"] = [
        1.0,
        float("inf"),
        0.0,
    ]

    with pytest.raises(ValueError, match="finite number"):
        validator.validate_trial(valid_trial)


def test_successful_trial_requires_best_result(
    validator,
    valid_trial,
):
    valid_trial["optimization"]["best_fitness"] = None
    valid_trial["optimization"]["best_solution"] = None

    with pytest.raises(ValueError, match="successful trial"):
        validator.validate_trial(valid_trial)


def test_best_fitness_and_solution_must_be_consistent(
    validator,
    valid_trial,
):
    valid_trial["optimization"]["best_solution"] = None

    with pytest.raises(ValueError, match="both be provided"):
        validator.validate_trial(valid_trial)


# ============================================================
# TrialResult: budget and convergence
# ============================================================

@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("requested_fe", 0),
        ("requested_fe", -1),
        ("actual_fe", -1),
        ("internal_fe", -1),
        ("actual_fe", True),
    ],
)
def test_invalid_budget_values(
    validator,
    valid_trial,
    field,
    value,
):
    valid_trial["budget"][field] = value

    with pytest.raises(ValueError, match=field):
        validator.validate_trial(valid_trial)


def test_unknown_budget_key(validator, valid_trial):
    valid_trial["budget"]["extra_fe"] = 10

    with pytest.raises(ValueError, match="Unknown field"):
        validator.validate_trial(valid_trial)


def test_invalid_convergence_record_type(validator, valid_trial):
    valid_trial["convergence"][0] = 1.0

    with pytest.raises(ValueError, match="must be a dictionary"):
        validator.validate_trial(valid_trial)


def test_unknown_convergence_key(validator, valid_trial):
    valid_trial["convergence"][0]["timestamp"] = "now"

    with pytest.raises(ValueError, match="Unknown field"):
        validator.validate_trial(valid_trial)


def test_invalid_convergence_fe(validator, valid_trial):
    valid_trial["convergence"][0]["fe"] = 0

    with pytest.raises(ValueError, match="positive integer"):
        validator.validate_trial(valid_trial)


def test_invalid_convergence_fitness(validator, valid_trial):
    valid_trial["convergence"][0]["best_fitness"] = float("inf")

    with pytest.raises(ValueError, match="finite number"):
        validator.validate_trial(valid_trial)


def test_invalid_convergence_order(validator, valid_trial):
    valid_trial["convergence"][1]["fe"] = 1

    with pytest.raises(ValueError, match="strictly increasing"):
        validator.validate_trial(valid_trial)


def test_convergence_fe_cannot_exceed_actual_fe(
    validator,
    valid_trial,
):
    valid_trial["convergence"][-1]["fe"] = 101

    with pytest.raises(ValueError, match="cannot exceed actual_fe"):
        validator.validate_trial(valid_trial)

def test_successful_trial_requires_exact_convergence_length(
    validator,
    valid_trial,
):
    valid_trial["convergence"] = [
        {"fe": 1, "best_fitness": 9.0},
        {"fe": 25, "best_fitness": 5.0},
        {"fe": 100, "best_fitness": 2.0},
    ]

    with pytest.raises(
        ValueError,
        match="exactly one convergence record per actual FE",
    ):
        validator.validate_trial(valid_trial)


def test_failed_trial_allows_shorter_convergence(
    validator,
    valid_trial,
):
    valid_trial["execution"]["status"] = "failed"

    valid_trial["budget"]["actual_fe"] = 101
    valid_trial["budget"]["internal_fe"] = 101

    valid_trial["error"] = {
        "type": "RuntimeError",
        "message": "Objective evaluation failed.",
        "stage": "optimization",
    }

    assert validator.validate_trial(valid_trial) is True

def test_final_convergence_fitness_must_match_best(
    validator,
    valid_trial,
):
    valid_trial["convergence"][-1]["best_fitness"] = 1.0

    with pytest.raises(ValueError, match="does not match"):
        validator.validate_trial(valid_trial)


# ============================================================
# TrialResult: environment and error
# ============================================================

def test_valid_environment_with_additional_packages(
    validator,
    valid_trial,
):
    valid_trial["environment"]["packages"]["pandas"] = "2.2.0"

    assert validator.validate_trial(valid_trial) is True


def test_missing_environment_package_version(
    validator,
    valid_trial,
):
    valid_trial["environment"]["packages"]["numpy"] = ""

    with pytest.raises(ValueError, match="packages"):
        validator.validate_trial(valid_trial)


def test_unknown_environment_section(validator, valid_trial):
    valid_trial["environment"]["gpu"] = {}

    with pytest.raises(ValueError, match="Unknown field"):
        validator.validate_trial(valid_trial)


def test_invalid_error_stage(validator, failed_trial):
    failed_trial["error"]["stage"] = "unknown"

    with pytest.raises(ValueError, match="error.stage"):
        validator.validate_trial(failed_trial)


def test_non_string_error_stage_is_rejected(
    validator,
    failed_trial,
):
    failed_trial["error"]["stage"] = []

    with pytest.raises(ValueError, match="error.stage"):
        validator.validate_trial(failed_trial)


def test_successful_trial_must_have_null_error(
    validator,
    valid_trial,
):
    valid_trial["error"] = {"message": "Unexpected error"}

    with pytest.raises(ValueError, match="error=None"):
        validator.validate_trial(valid_trial)


def test_failed_trial_requires_error(
    validator,
    valid_trial,
):
    valid_trial["execution"]["status"] = "failed"

    with pytest.raises(ValueError, match="error information"):
        validator.validate_trial(valid_trial)


def test_invalid_error_type(validator, valid_trial):
    valid_trial["error"] = "failure"

    with pytest.raises(ValueError, match="dictionary or None"):
        validator.validate_trial(valid_trial)


def test_trial_input_is_not_modified(validator, valid_trial):
    original = copy.deepcopy(valid_trial)

    validator.validate_trial(valid_trial)

    assert valid_trial == original


# ============================================================
# ExperimentResult: valid schema
# ============================================================

def test_valid_experiment(validator, valid_experiment):
    assert validator.validate_experiment(valid_experiment) is True


def test_valid_experiment_without_optional_artifacts(
    validator,
    valid_experiment,
):
    valid_experiment.pop("artifacts")

    assert validator.validate_experiment(valid_experiment) is True


@pytest.mark.parametrize(
    "status",
    [
        "created",
        "running",
        "completed",
        "failed",
        "cancelled",
        "interrupted",
    ],
)
def test_all_experiment_statuses_are_supported(
    validator,
    valid_experiment,
    status,
):
    valid_experiment["status"] = status

    assert validator.validate_experiment(valid_experiment) is True


def test_running_experiment_can_be_incomplete(
    validator,
    valid_experiment,
):
    valid_experiment["status"] = "running"
    valid_experiment["execution_summary"]["total_trials"] = 10

    assert validator.validate_experiment(valid_experiment) is True


# ============================================================
# ExperimentResult: strict schema and summary
# ============================================================

def test_invalid_experiment_schema_version(
    validator,
    valid_experiment,
):
    valid_experiment["schema_version"] = "2.0"

    with pytest.raises(ValueError, match="schema_version"):
        validator.validate_experiment(valid_experiment)


def test_unknown_experiment_top_level_key(
    validator,
    valid_experiment,
):
    valid_experiment["identity"] = {}

    with pytest.raises(ValueError, match="Unknown field"):
        validator.validate_experiment(valid_experiment)


def test_invalid_experiment_status(
    validator,
    valid_experiment,
):
    valid_experiment["status"] = "unknown"

    with pytest.raises(ValueError, match="status"):
        validator.validate_experiment(valid_experiment)


def test_non_string_experiment_status_is_rejected(
    validator,
    valid_experiment,
):
    valid_experiment["status"] = []

    with pytest.raises(ValueError, match="status"):
        validator.validate_experiment(valid_experiment)


def test_invalid_experiment_id(
    validator,
    valid_experiment,
):
    valid_experiment["experiment_id"] = ""

    with pytest.raises(ValueError, match="experiment_id"):
        validator.validate_experiment(valid_experiment)


def test_unknown_execution_summary_key(
    validator,
    valid_experiment,
):
    valid_experiment["execution_summary"]["success"] = 1

    with pytest.raises(ValueError, match="Unknown field"):
        validator.validate_experiment(valid_experiment)


def test_invalid_execution_summary_count(
    validator,
    valid_experiment,
):
    valid_experiment["execution_summary"]["successful_trials"] = -1

    with pytest.raises(ValueError, match="successful_trials"):
        validator.validate_experiment(valid_experiment)


def test_finished_trials_must_match_status_sum(
    validator,
    valid_experiment,
):
    valid_experiment["execution_summary"]["finished_trials"] = 1

    with pytest.raises(ValueError, match="finished_trials must equal"):
        validator.validate_experiment(valid_experiment)


def test_finished_trials_cannot_exceed_total(
    validator,
    valid_experiment,
):
    valid_experiment["execution_summary"]["finished_trials"] = 3
    valid_experiment["execution_summary"]["successful_trials"] = 2
    valid_experiment["execution_summary"]["failed_trials"] = 1

    with pytest.raises(ValueError, match="cannot exceed total_trials"):
        validator.validate_experiment(valid_experiment)


def test_completed_experiment_must_account_for_all_trials(
    validator,
    valid_experiment,
):
    valid_experiment["execution_summary"]["total_trials"] = 3

    with pytest.raises(ValueError, match="account for all trials"):
        validator.validate_experiment(valid_experiment)


# ============================================================
# ExperimentResult: timing
# ============================================================

def test_invalid_experiment_runtime(
    validator,
    valid_experiment,
):
    valid_experiment["timing"]["runtime"] = -1

    with pytest.raises(ValueError, match="timing.runtime"):
        validator.validate_experiment(valid_experiment)


def test_invalid_experiment_timestamp(
    validator,
    valid_experiment,
):
    valid_experiment["timing"]["start_timestamp"] = "invalid"

    with pytest.raises(ValueError, match="start_timestamp"):
        validator.validate_experiment(valid_experiment)


# ============================================================
# ExperimentResult: trial references
# ============================================================

def test_duplicate_trial_ids(
    validator,
    valid_experiment,
):
    valid_experiment["trial_results"][1]["trial_id"] = "trial_42"

    with pytest.raises(ValueError, match="Duplicate trial_id"):
        validator.validate_experiment(valid_experiment)


def test_duplicate_trial_seeds(
    validator,
    valid_experiment,
):
    valid_experiment["trial_results"][1]["seed"] = 42

    with pytest.raises(ValueError, match="Duplicate seed"):
        validator.validate_experiment(valid_experiment)


def test_duplicate_result_files(
    validator,
    valid_experiment,
):
    valid_experiment["trial_results"][1]["result_file"] = (
        "trials/trial_42.json"
    )

    with pytest.raises(ValueError, match="Duplicate result_file"):
        validator.validate_experiment(valid_experiment)


def test_invalid_trial_result_file_path(
    validator,
    valid_experiment,
):
    valid_experiment["trial_results"][0]["result_file"] = (
        "../outside/trial.json"
    )

    with pytest.raises(ValueError, match="relative path"):
        validator.validate_experiment(valid_experiment)


def test_absolute_trial_result_file_path(
    validator,
    valid_experiment,
):
    valid_experiment["trial_results"][0]["result_file"] = (
        "C:/results/trial.json"
    )

    with pytest.raises(ValueError, match="relative path"):
        validator.validate_experiment(valid_experiment)


def test_backslash_trial_result_file_path(
    validator,
    valid_experiment,
):
    valid_experiment["trial_results"][0]["result_file"] = (
        "trials\\trial_42.json"
    )

    with pytest.raises(ValueError, match="relative path"):
        validator.validate_experiment(valid_experiment)


def test_unknown_trial_reference_key(
    validator,
    valid_experiment,
):
    valid_experiment["trial_results"][0]["algorithm"] = "DE"

    with pytest.raises(ValueError, match="Unknown field"):
        validator.validate_experiment(valid_experiment)


# ============================================================
# Experiment Audit
# ============================================================

def test_valid_complete_audit(
    validator,
    valid_trial,
    failed_trial,
    valid_experiment,
):
    report = validator.audit_experiment(
        experiment=valid_experiment,
        trial_results=[valid_trial, failed_trial],
        expected_seeds=[42, 123],
        available_files=[
            "trials/trial_42.json",
            "trials/trial_123.json",
        ],
    )

    assert report["is_complete"] is True
    assert report["loaded_trials"] == 2
    assert report["missing_trial_ids"] == []
    assert report["issues"] == []


def test_audit_detects_missing_trial(
    validator,
    valid_trial,
    valid_experiment,
):
    report = validator.audit_experiment(
        experiment=valid_experiment,
        trial_results=[valid_trial],
    )

    assert report["is_complete"] is False
    assert report["missing_trial_ids"] == ["trial_123"]


def test_audit_detects_trial_from_another_experiment(
    validator,
    valid_trial,
    failed_trial,
    valid_experiment,
):
    failed_trial["identity"]["experiment_id"] = "another_experiment"

    report = validator.audit_experiment(
        experiment=valid_experiment,
        trial_results=[valid_trial, failed_trial],
    )

    assert report["is_complete"] is False
    assert any(
        "different experiment" in issue
        for issue in report["issues"]
    )


def test_audit_detects_seed_mismatch(
    validator,
    valid_trial,
    failed_trial,
    valid_experiment,
):
    failed_trial["identity"]["seed"] = 999

    report = validator.audit_experiment(
        experiment=valid_experiment,
        trial_results=[valid_trial, failed_trial],
    )

    assert report["is_complete"] is False
    assert any("Seed mismatch" in issue for issue in report["issues"])


def test_audit_detects_status_mismatch(
    validator,
    valid_trial,
    failed_trial,
    valid_experiment,
):
    failed_trial["execution"]["status"] = "cancelled"
    failed_trial["error"] = None

    report = validator.audit_experiment(
        experiment=valid_experiment,
        trial_results=[valid_trial, failed_trial],
    )

    assert report["is_complete"] is False
    assert any("Status mismatch" in issue for issue in report["issues"])


def test_audit_detects_summary_mismatch(
    validator,
    valid_trial,
    failed_trial,
    valid_experiment,
):
    valid_experiment["execution_summary"]["failed_trials"] = 0
    valid_experiment["execution_summary"]["successful_trials"] = 2

    report = validator.audit_experiment(
        experiment=valid_experiment,
        trial_results=[valid_trial, failed_trial],
    )

    assert report["is_complete"] is False
    assert any(
        "does not match the loaded TrialResults" in issue
        for issue in report["issues"]
    )


def test_audit_detects_missing_expected_seed(
    validator,
    valid_trial,
    failed_trial,
    valid_experiment,
):
    report = validator.audit_experiment(
        experiment=valid_experiment,
        trial_results=[valid_trial, failed_trial],
        expected_seeds=[42, 123, 456],
    )

    assert report["is_complete"] is False
    assert report["missing_expected_seeds"] == [456]


def test_audit_detects_unexpected_registered_seed(
    validator,
    valid_trial,
    failed_trial,
    valid_experiment,
):
    report = validator.audit_experiment(
        experiment=valid_experiment,
        trial_results=[valid_trial, failed_trial],
        expected_seeds=[42],
    )

    assert report["is_complete"] is False
    assert report["unexpected_seeds"] == [123]


def test_audit_detects_missing_file(
    validator,
    valid_trial,
    failed_trial,
    valid_experiment,
):
    report = validator.audit_experiment(
        experiment=valid_experiment,
        trial_results=[valid_trial, failed_trial],
        available_files=["trials/trial_42.json"],
    )

    assert report["is_complete"] is False
    assert report["missing_files"] == ["trials/trial_123.json"]


def test_audit_detects_extra_file(
    validator,
    valid_trial,
    failed_trial,
    valid_experiment,
):
    report = validator.audit_experiment(
        experiment=valid_experiment,
        trial_results=[valid_trial, failed_trial],
        available_files=[
            "trials/trial_42.json",
            "trials/trial_123.json",
            "trials/unregistered.json",
        ],
    )

    assert report["is_complete"] is False
    assert report["extra_files"] == ["trials/unregistered.json"]


def test_audit_rejects_duplicate_expected_seeds(
    validator,
    valid_trial,
    failed_trial,
    valid_experiment,
):
    with pytest.raises(
        ValueError,
        match="expected_seeds contains duplicates",
    ):
        validator.audit_experiment(
            experiment=valid_experiment,
            trial_results=[valid_trial, failed_trial],
            expected_seeds=[42, 42],
        )


def test_audit_rejects_invalid_available_file_path(
    validator,
    valid_trial,
    failed_trial,
    valid_experiment,
):
    with pytest.raises(ValueError, match="invalid relative paths"):
        validator.audit_experiment(
            experiment=valid_experiment,
            trial_results=[valid_trial, failed_trial],
            available_files=["../outside.json"],
        )
def test_failed_trial_allows_shorter_convergence(
    validator,
    failed_trial,
):
    failed_trial["budget"]["actual_fe"] = 3
    failed_trial["budget"]["internal_fe"] = 3

    assert validator.validate_trial(failed_trial) is True
    
def test_minimize_convergence_must_be_non_increasing(
    validator,
    valid_trial,
):
    valid_trial["configuration"]["minmax"] = "min"

    valid_trial["convergence"][1]["best_fitness"] = 10.0

    with pytest.raises(
        ValueError,
        match="non-increasing for minimization",
    ):
        validator.validate_trial(valid_trial)
        
def test_maximize_convergence_must_be_non_decreasing(
    validator,
    valid_trial,
):
    valid_trial["configuration"]["minmax"] = "max"

    valid_trial["convergence"] = [
        {
            "fe": fe,
            "best_fitness": (
                2.0 if fe < 25
                else 5.0 if fe < 100
                else 9.0
            ),
        }
        for fe in range(1, 101)
    ]

    valid_trial["optimization"]["best_fitness"] = 9.0

    valid_trial["convergence"][1]["best_fitness"] = 1.0

    with pytest.raises(
        ValueError,
        match="non-decreasing for maximization",
    ):
        validator.validate_trial(valid_trial)
        
def test_successful_trial_requires_consecutive_fe_values(
    validator,
    valid_trial,
):
    valid_trial["convergence"][1]["fe"] = 3

    with pytest.raises(
        ValueError,
        match="consecutive convergence FE values",
    ):
        validator.validate_trial(valid_trial)
        
        
def test_legacy_v1_trial_without_minmax_is_supported(
    validator,
    valid_trial,
):
    valid_trial["schema_version"] = "1.0"
    valid_trial["configuration"].pop("minmax")

    assert validator.validate_trial(valid_trial) is True
    
def test_v11_trial_requires_minmax(
    validator,
    valid_trial,
):
    valid_trial["configuration"].pop("minmax")

    with pytest.raises(
        ValueError,
        match="configuration.minmax",
    ):
        validator.validate_trial(valid_trial)


def test_validate_trial_compatibility_accepts_matching_trial(
    validator,
    valid_trial,
):
    metadata = {
        "experiment": {
            "id": "exp_001",
        },
        "algorithm": {
            "name": "TestAlgorithm",
        },
        "problem": {
            "name": "TestProblem",
        },
        "budget": {
            "max_fe": 100,
        },
    }

    assert validator.validate_trial_compatibility(
        trial=valid_trial,
        metadata=metadata,
        expected_seed=42,
    ) is True

def test_validate_trial_compatibility_rejects_mismatched_seed(
    validator,
    valid_trial,
):
    metadata = {
        "experiment": {
            "id": "exp_001",
        },
        "algorithm": {
            "name": "TestAlgorithm",
        },
        "problem": {
            "name": "TestProblem",
        },
        "budget": {
            "max_fe": 100,
        },
    }

    mismatched_trial = copy.deepcopy(valid_trial)
    mismatched_trial["identity"]["trial_id"] = "trial_123"

    with pytest.raises(
        ValueError,
        match="incompatible identity field 'seed'",
    ):
        validator.validate_trial_compatibility(
            trial=mismatched_trial,
            metadata=metadata,
            expected_seed=123,
        )