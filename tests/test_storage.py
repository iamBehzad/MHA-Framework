
import json

import pytest

from mha.storage import ResultStore

import json


CAMPAIGN_ID = "campaign_001"
EXPERIMENT_ID = "exp_001"


# ======================================================
# Fixtures
# ======================================================

@pytest.fixture
def store(tmp_path):
    return ResultStore(
        root_dir=tmp_path / "results"
    )


@pytest.fixture
def valid_metadata():
    return {
        "schema_version": "1.0",
        "experiment": {
            "id": EXPERIMENT_ID,
            "name": "DE on Sphere",
            "description": "Storage test",
            "campaign_id": CAMPAIGN_ID,
            "created_at": "2026-11-28T10:00:00+00:00",
        },
        "algorithm": {
            "name": "OriginalDE",
            "module": "mealpy.evolutionary_based.DE",
            "class": "OriginalDE",
            "package": {
                "name": "mealpy",
                "version": "3.0.3",
            },
            "parameters": {
                "epoch": 10,
                "pop_size": 5,
            },
            "source": None,
        },
        "problem": {
            "name": "Sphere_2D",
            "category": "benchmark",
            "objective": "Sphere",
            "minmax": "min",
            "dimension": 2,
            "bounds": {
                "lower": -10.0,
                "upper": 10.0,
            },
            "metadata": {},
        },
        "budget": {
            "type": "function_evaluations",
            "max_fe": 20,
            "termination_policy": "mealpy_native",
        },
        "trials": {
            "seeds": [42, 43],
        },
        "execution": {
            "mode": "sequential",
            "n_jobs": 1,
            "optimizer_mode": "single",
        },
        "reproducibility": {
            "seed_policy": "per_trial",
            "seed_control": "mealpy_optimizer",
            "rng_policy": "algorithm_dependent",
            "verification": "not_verified",
        },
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
                "platform": "Windows-10",
                "architecture": "AMD64",
            },
        },
    }


@pytest.fixture
def valid_trial():
    return {
        "schema_version": "1.0",
        "identity": {
            "experiment_id": EXPERIMENT_ID,
            "trial_id": "trial_42",
            "seed": 42,
        },
        "configuration": {
            "algorithm_name": "OriginalDE",
            "problem_name": "Sphere_2D",
        },
        "execution": {
            "status": "success",
            "start_timestamp": "2026-11-28T10:00:00+00:00",
            "end_timestamp": "2026-11-28T10:00:02+00:00",
            "runtime": 2.0,
        },
        "optimization": {
            "best_fitness": 0.5,
            "best_solution": [0.5, 0.5],
        },
        "budget": {
            "requested_fe": 20,
            "actual_fe": 2,
            "internal_fe": 2,
        },
        "convergence": [
            {
                "fe": 1,
                "best_fitness": 1.0,
            },
            {
                "fe": 2,
                "best_fitness": 0.5,
            },
        ],
        "environment": {
            "python": {
                "version": "3.11.0",
                "implementation": "CPython",
            },
            "packages": {
                "mealpy": "3.0.3",
                "numpy": "1.26.0",
            },
            "system": {
                "os": "Windows",
                "platform": "Windows-10",
                "architecture": "AMD64",
            },
        },
        "error": None,
        "diagnostics": {},
    }


@pytest.fixture
def valid_experiment_result():
    return {
        "schema_version": "1.0",
        "experiment_id": EXPERIMENT_ID,
        "status": "completed",
        "execution_summary": {
            "total_trials": 2,
            "finished_trials": 2,
            "successful_trials": 2,
            "failed_trials": 0,
            "cancelled_trials": 0,
            "interrupted_trials": 0,
        },
        "timing": {
            "start_timestamp": "2026-11-28T10:00:00+00:00",
            "end_timestamp": "2026-11-28T10:00:05+00:00",
            "runtime": 5.0,
        },
        "trial_results": [
            {
                "trial_id": "trial_42",
                "seed": 42,
                "status": "success",
                "result_file": "trials/trial_42.json",
            },
            {
                "trial_id": "trial_43",
                "seed": 43,
                "status": "success",
                "result_file": "trials/trial_43.json",
            },
        ],
        "artifacts": {
            "trial_directory": "trials",
        },
    }


def setup_metadata(store, valid_metadata):
    return store.save_metadata(valid_metadata)


def make_trial(template, seed):
    trial = json.loads(json.dumps(template))

    trial["identity"]["seed"] = seed
    trial["identity"]["trial_id"] = f"trial_{seed}"

    return trial


# ======================================================
# Initialization
# ======================================================

def test_store_creates_root_directory(tmp_path):
    root = tmp_path / "new_results"

    ResultStore(root_dir=root)

    assert root.exists()
    assert root.is_dir()


# ======================================================
# Metadata operations
# ======================================================

def test_save_metadata_creates_campaign_structure(
    store,
    valid_metadata,
):
    path = store.save_metadata(valid_metadata)

    assert path.name == "experiment.json"
    assert path.parent.name == EXPERIMENT_ID
    assert path.parent.parent.name == CAMPAIGN_ID


def test_save_metadata_returns_expected_path(
    store,
    valid_metadata,
):
    path = store.save_metadata(valid_metadata)

    expected = (
        store.root_dir
        / CAMPAIGN_ID
        / EXPERIMENT_ID
        / "experiment.json"
    )

    assert path == expected


def test_load_metadata_returns_saved_data(
    store,
    valid_metadata,
):
    store.save_metadata(valid_metadata)

    loaded = store.load_metadata(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert loaded == valid_metadata


def test_save_metadata_prevents_overwrite_by_default(
    store,
    valid_metadata,
):
    store.save_metadata(valid_metadata)

    with pytest.raises(FileExistsError):
        store.save_metadata(valid_metadata)


def test_save_metadata_allows_explicit_overwrite(
    store,
    valid_metadata,
):
    store.save_metadata(valid_metadata)

    updated = json.loads(json.dumps(valid_metadata))
    updated["experiment"]["name"] = "Updated Experiment"

    store.save_metadata(
        updated,
        overwrite=True,
    )

    loaded = store.load_metadata(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert loaded["experiment"]["name"] == "Updated Experiment"


def test_save_metadata_rejects_missing_identity(store):
    invalid_metadata = {
        "schema_version": "1.0",
        "experiment": {
            "id": EXPERIMENT_ID,
        },
    }

    with pytest.raises(ValueError):
        store.save_metadata(invalid_metadata)

def test_load_metadata_rejects_campaign_mismatch(
    store,
    valid_metadata,
):
    store.save_metadata(valid_metadata)

    with pytest.raises(FileNotFoundError):
        store.load_metadata(
            "another_campaign",
            EXPERIMENT_ID,
        )


def test_load_metadata_rejects_experiment_mismatch(
    store,
    valid_metadata,
):
    store.save_metadata(valid_metadata)

    with pytest.raises(FileNotFoundError):
        store.load_metadata(
            CAMPAIGN_ID,
            "another_experiment",
        )


# ======================================================
# Trial saving
# ======================================================

def test_save_trial_requires_metadata(
    store,
    valid_trial,
):
    with pytest.raises(FileNotFoundError):
        store.save_trial(
            valid_trial,
            CAMPAIGN_ID,
        )


def test_save_trial_creates_expected_file(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    path = store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    assert path.exists()
    assert path.name == "trial_42.json"
    assert path.parent.name == "trials"


def test_save_trial_creates_expected_directory_structure(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    experiment_dir = (
        store.root_dir
        / CAMPAIGN_ID
        / EXPERIMENT_ID
    )

    assert experiment_dir.exists()
    assert (experiment_dir / "trials").is_dir()


def test_saved_trial_contains_valid_json(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    path = store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        loaded = json.load(file)

    assert loaded == valid_trial


def test_save_trial_rejects_invalid_result(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    invalid_trial = json.loads(json.dumps(valid_trial))
    invalid_trial["optimization"]["best_fitness"] = float("nan")

    with pytest.raises(ValueError):
        store.save_trial(
            invalid_trial,
            CAMPAIGN_ID,
        )


def test_save_trial_prevents_overwrite_by_default(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    with pytest.raises(FileExistsError):
        store.save_trial(
            valid_trial,
            CAMPAIGN_ID,
        )


def test_save_trial_allows_explicit_overwrite(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    updated = json.loads(json.dumps(valid_trial))
    updated["execution"]["runtime"] = 3.5

    store.save_trial(
        updated,
        CAMPAIGN_ID,
        overwrite=True,
    )

    loaded = store.load_trial(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
        42,
    )

    assert loaded["execution"]["runtime"] == 3.5


# ======================================================
# Trial loading
# ======================================================

def test_load_trial_returns_saved_result(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    loaded = store.load_trial(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
        42,
    )

    assert loaded == valid_trial


def test_load_trial_rejects_missing_file(store):
    with pytest.raises(FileNotFoundError):
        store.load_trial(
            CAMPAIGN_ID,
            EXPERIMENT_ID,
            42,
        )


def test_load_trial_rejects_invalid_json(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    path = store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    path.write_text(
        "{ invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid JSON"):
        store.load_trial(
            CAMPAIGN_ID,
            EXPERIMENT_ID,
            42,
        )


def test_load_trial_rejects_invalid_saved_data(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    path = store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    invalid_data = json.loads(
        json.dumps(valid_trial)
    )

    invalid_data["optimization"]["best_fitness"] = float("nan")

    path.write_text(
        json.dumps(invalid_data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        store.load_trial(
            CAMPAIGN_ID,
            EXPERIMENT_ID,
            42,
        )


def test_load_trial_rejects_seed_mismatch(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    path = store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    invalid_data = json.loads(
        path.read_text(encoding="utf-8")
    )

    invalid_data["identity"]["seed"] = 99

    path.write_text(
        json.dumps(invalid_data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="seed"):
        store.load_trial(
            CAMPAIGN_ID,
            EXPERIMENT_ID,
            42,
        )


def test_load_trial_rejects_experiment_id_mismatch(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    path = store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    invalid_data = json.loads(
        path.read_text(encoding="utf-8")
    )

    invalid_data["identity"]["experiment_id"] = "another_exp"

    path.write_text(
        json.dumps(invalid_data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        store.load_trial(
            CAMPAIGN_ID,
            EXPERIMENT_ID,
            42,
        )


# ======================================================
# Listing and loading multiple trials
# ======================================================

def test_list_trial_files_returns_sorted_files(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    for seed in (100, 9, 42):
        store.save_trial(
            make_trial(valid_trial, seed),
            CAMPAIGN_ID,
        )

    files = store.list_trial_files(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert [path.name for path in files] == [
        "trial_9.json",
        "trial_42.json",
        "trial_100.json",
    ]


def test_list_trial_files_returns_empty_list(store):
    assert store.list_trial_files(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    ) == []


def test_list_trial_files_ignores_invalid_filenames(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    trial_dir = (
        store.root_dir
        / CAMPAIGN_ID
        / EXPERIMENT_ID
        / "trials"
    )

    (trial_dir / "trial_test.json").write_text(
        "{}",
        encoding="utf-8",
    )

    files = store.list_trial_files(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert [path.name for path in files] == [
        "trial_42.json"
    ]


def test_load_trials_loads_all_results(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    for seed in (42, 43):
        store.save_trial(
            make_trial(valid_trial, seed),
            CAMPAIGN_ID,
        )

    results = store.load_trials(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert len(results) == 2

    assert [
        result["identity"]["seed"]
        for result in results
    ] == [42, 43]


# ======================================================
# ExperimentResult saving and loading
# ======================================================

def test_save_experiment_result_creates_separate_file(
    store,
    valid_metadata,
    valid_experiment_result,
):
    setup_metadata(store, valid_metadata)

    path = store.save_experiment_result(
        valid_experiment_result,
        CAMPAIGN_ID,
    )

    assert path.exists()
    assert path.name == "experiment_result.json"

    assert (
        path.parent / "experiment.json"
    ).is_file()


def test_load_experiment_result_returns_saved_data(
    store,
    valid_metadata,
    valid_experiment_result,
):
    setup_metadata(store, valid_metadata)

    store.save_experiment_result(
        valid_experiment_result,
        CAMPAIGN_ID,
    )

    loaded = store.load_experiment_result(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert loaded == valid_experiment_result


def test_save_experiment_result_allows_overwrite(
    store,
    valid_metadata,
    valid_experiment_result,
):
    setup_metadata(store, valid_metadata)

    store.save_experiment_result(
        valid_experiment_result,
        CAMPAIGN_ID,
    )

    updated = json.loads(
        json.dumps(valid_experiment_result)
    )

    updated["timing"]["runtime"] = 7.0

    store.save_experiment_result(
        updated,
        CAMPAIGN_ID,
    )

    loaded = store.load_experiment_result(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert loaded["timing"]["runtime"] == 7.0


def test_save_experiment_result_can_disable_overwrite(
    store,
    valid_metadata,
    valid_experiment_result,
):
    setup_metadata(store, valid_metadata)

    store.save_experiment_result(
        valid_experiment_result,
        CAMPAIGN_ID,
    )

    with pytest.raises(FileExistsError):
        store.save_experiment_result(
            valid_experiment_result,
            CAMPAIGN_ID,
            overwrite=False,
        )


def test_save_experiment_result_requires_metadata(
    store,
    valid_experiment_result,
):
    with pytest.raises(FileNotFoundError):
        store.save_experiment_result(
            valid_experiment_result,
            CAMPAIGN_ID,
        )


def test_load_experiment_result_rejects_missing_file(
    store,
    valid_metadata,
):
    setup_metadata(store, valid_metadata)

    with pytest.raises(FileNotFoundError):
        store.load_experiment_result(
            CAMPAIGN_ID,
            EXPERIMENT_ID,
        )


# ======================================================
# Inspection
# ======================================================

def test_inspect_experiment_reports_missing_files(
    store,
    valid_metadata,
):
    store.save_metadata(valid_metadata)

    report = store.inspect_experiment(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert report["experiment_directory_exists"] is True
    assert report["metadata_exists"] is True
    assert report["experiment_result_exists"] is False
    assert report["trial_directory_exists"] is False
    assert report["trial_files"] == []


def test_inspect_experiment_reports_extra_files(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    trial_dir = (
        store.root_dir
        / CAMPAIGN_ID
        / EXPERIMENT_ID
        / "trials"
    )

    (trial_dir / "notes.txt").write_text(
        "extra",
        encoding="utf-8",
    )

    report = store.inspect_experiment(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert report["trial_files"] == [
        "trial_42.json"
    ]

    assert report["extra_trial_files"] == [
        "notes.txt"
    ]


def test_inspect_experiment_reports_temporary_files(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    trial_dir = (
        store.root_dir
        / CAMPAIGN_ID
        / EXPERIMENT_ID
        / "trials"
    )

    temp_file = trial_dir / ".trial_99.json.tmp"

    temp_file.write_text(
        "partial",
        encoding="utf-8",
    )

    report = store.inspect_experiment(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert report["temporary_files"] == [
        ".trial_99.json.tmp"
    ]


# ======================================================
# Completeness audit
# ======================================================

def test_audit_experiment_accepts_complete_experiment(
    store,
    valid_metadata,
    valid_trial,
    valid_experiment_result,
):
    setup_metadata(store, valid_metadata)

    for seed in (42, 43):
        store.save_trial(
            make_trial(valid_trial, seed),
            CAMPAIGN_ID,
        )

    store.save_experiment_result(
        valid_experiment_result,
        CAMPAIGN_ID,
    )

    report = store.audit_experiment(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert report["is_complete"] is True
    assert report["expected_trials"] == 2
    assert report["valid_trials"] == 2
    assert report["errors"] == []


def test_audit_experiment_detects_missing_trial(
    store,
    valid_metadata,
    valid_trial,
    valid_experiment_result,
):
    setup_metadata(store, valid_metadata)

    store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    # Save a summary that references both expected trials.
    store.save_experiment_result(
        valid_experiment_result,
        CAMPAIGN_ID,
    )

    report = store.audit_experiment(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert report["is_complete"] is False
    assert report["missing_file_seeds"] == [43]


def test_audit_experiment_detects_missing_result_file(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    for seed in (42, 43):
        store.save_trial(
            make_trial(valid_trial, seed),
            CAMPAIGN_ID,
        )

    report = store.audit_experiment(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert report["is_complete"] is True
    assert any(
        "experiment_result.json is missing" in warning
        for warning in report["warnings"]
    )


def test_audit_experiment_detects_unexpected_trial_seed(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    store.save_trial(
        make_trial(valid_trial, 42),
        CAMPAIGN_ID,
    )

    store.save_trial(
        make_trial(valid_trial, 99),
        CAMPAIGN_ID,
    )

    report = store.audit_experiment(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert report["is_complete"] is False
    assert report["unexpected_file_seeds"] == [99]

@pytest.mark.parametrize(
    ("section", "key", "invalid_value", "expected_error"),
    [
        (
            "identity",
            "trial_id",
            "trial_999",
            "incompatible identity field 'trial_id'",
        ),
        (
            "configuration",
            "algorithm_name",
            "AnotherAlgorithm",
            "incompatible algorithm",
        ),
        (
            "configuration",
            "problem_name",
            "AnotherProblem",
            "incompatible problem",
        ),
        (
            "budget",
            "requested_fe",
            999,
            "incompatible FE budget",
        ),
    ],
)
def test_audit_experiment_detects_metadata_incompatible_trial(
    store,
    valid_metadata,
    valid_trial,
    section,
    key,
    invalid_value,
    expected_error,
):
    setup_metadata(store, valid_metadata)

    # One incompatible Trial and one valid Trial.
    incompatible_trial = make_trial(valid_trial, 42)
    valid_second_trial = make_trial(valid_trial, 43)

    incompatible_trial[section][key] = invalid_value

    store.save_trial(
        incompatible_trial,
        CAMPAIGN_ID,
    )
    store.save_trial(
        valid_second_trial,
        CAMPAIGN_ID,
    )

    report = store.audit_experiment(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert report["is_complete"] is False
    assert report["valid_trials"] == 1
    assert len(report["invalid_trials"]) == 1
    assert report["invalid_trials"][0]["seed"] == 42
    assert expected_error in report["invalid_trials"][0]["error"]

    assert any(
        expected_error in error
        for error in report["errors"]
    )
    assert report["missing_valid_trial_seeds"] == [42]
# ======================================================
# Recovery
# ======================================================

def test_recovery_rebuilds_completed_experiment_result(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    for seed in (42, 43):
        store.save_trial(
            make_trial(valid_trial, seed),
            CAMPAIGN_ID,
        )

    recovered = store.recover_experiment_result(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert recovered["status"] == "completed"

    assert (
        recovered["execution_summary"]["total_trials"] == 2
    )

    assert (
        recovered["execution_summary"]["finished_trials"] == 2
    )

    assert (
        recovered["execution_summary"]["successful_trials"] == 2
    )

    assert len(recovered["trial_results"]) == 2

    loaded = store.load_experiment_result(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert loaded == recovered


def test_recovery_marks_incomplete_experiment_interrupted(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    recovered = store.recover_experiment_result(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert recovered["status"] == "interrupted"

    assert (
        recovered["execution_summary"]["total_trials"] == 2
    )

    assert (
        recovered["execution_summary"]["finished_trials"] == 1
    )


def test_recovery_rejects_unexpected_seed(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    store.save_trial(
        make_trial(valid_trial, 99),
        CAMPAIGN_ID,
    )

    with pytest.raises(ValueError, match="unexpected"):
        store.recover_experiment_result(
            CAMPAIGN_ID,
            EXPERIMENT_ID,
        )


def test_recovery_does_not_overwrite_when_disabled(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    for seed in (42, 43):
        store.save_trial(
            make_trial(valid_trial, seed),
            CAMPAIGN_ID,
        )

    store.recover_experiment_result(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    with pytest.raises(FileExistsError):
        store.recover_experiment_result(
            CAMPAIGN_ID,
            EXPERIMENT_ID,
            overwrite=False,
        )


# ======================================================
# Path and identifier safety
# ======================================================

@pytest.mark.parametrize(
    "unsafe",
    [
        "",
        "../escape",
        "folder/name",
        r"folder\name",
        "experiment 001",
        "CON",
        "NUL",
        None,
    ],
)
def test_unsafe_campaign_id_is_rejected(
    store,
    unsafe,
):
    with pytest.raises(ValueError):
        store._campaign_dir(unsafe)


@pytest.mark.parametrize(
    "unsafe",
    [
        "",
        "../escape",
        "folder/name",
        r"folder\name",
        "experiment 001",
        "CON",
        None,
    ],
)
def test_unsafe_experiment_id_is_rejected(
    store,
    unsafe,
):
    with pytest.raises(ValueError):
        store._experiment_dir(
            CAMPAIGN_ID,
            unsafe,
        )


@pytest.mark.parametrize(
    "seed",
    [
        -1,
        1.5,
        True,
        None,
    ],
)
def test_invalid_seed_is_rejected(
    store,
    seed,
):
    with pytest.raises(ValueError):
        store._trial_path(
            CAMPAIGN_ID,
            EXPERIMENT_ID,
            seed,
        )


# ======================================================
# Atomic write behavior
# ======================================================

def test_atomic_write_does_not_leave_temp_files(
    store,
    valid_metadata,
    valid_trial,
):
    setup_metadata(store, valid_metadata)

    store.save_trial(
        valid_trial,
        CAMPAIGN_ID,
    )

    trial_dir = (
        store.root_dir
        / CAMPAIGN_ID
        / EXPERIMENT_ID
        / "trials"
    )

    temp_files = [
        path
        for path in trial_dir.iterdir()
        if path.name.endswith(".tmp")
    ]

    assert temp_files == []

