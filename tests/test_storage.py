
import json

import pytest

from mha.storage import ResultStore


@pytest.fixture
def store(tmp_path):
    """Create an isolated ResultStore for each test."""
    return ResultStore(root_dir=tmp_path / "results")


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
            "trial_42.json",
            "trial_43.json",
            "trial_44.json",
        ],
        "schema_version": "1.0",
    }


# ======================================================
# Initialization
# ======================================================

def test_store_creates_root_directory(tmp_path):
    root = tmp_path / "new_results"

    ResultStore(root_dir=root)

    assert root.exists()
    assert root.is_dir()


# ======================================================
# Trial saving
# ======================================================

def test_save_trial_creates_json_file(store, valid_trial):
    path = store.save_trial(valid_trial)

    assert path.exists()
    assert path.name == "trial_42.json"
    assert path.parent.name == "trials"


def test_save_trial_creates_expected_directory_structure(
    store,
    valid_trial,
):
    store.save_trial(valid_trial)

    experiment_dir = store.root_dir / "exp_001"

    assert experiment_dir.exists()
    assert (experiment_dir / "trials").is_dir()


def test_saved_trial_contains_valid_json(store, valid_trial):
    path = store.save_trial(valid_trial)

    with path.open("r", encoding="utf-8") as file:
        loaded = json.load(file)

    assert loaded == valid_trial


def test_save_trial_rejects_invalid_result(store, valid_trial):
    valid_trial["optimization"]["best_fitness"] = float("nan")

    with pytest.raises(ValueError):
        store.save_trial(valid_trial)


def test_save_trial_prevents_overwrite_by_default(
    store,
    valid_trial,
):
    store.save_trial(valid_trial)

    with pytest.raises(FileExistsError):
        store.save_trial(valid_trial)


def test_save_trial_allows_explicit_overwrite(
    store,
    valid_trial,
):
    store.save_trial(valid_trial)

    updated_trial = {
        **valid_trial,
        "execution": {
            "status": "success",
            "runtime_seconds": 3.5,
        },
    }

    path = store.save_trial(
        updated_trial,
        overwrite=True,
    )

    loaded = store.load_trial("exp_001", 42)

    assert path.exists()
    assert loaded["execution"]["runtime_seconds"] == 3.5


# ======================================================
# Trial loading
# ======================================================

def test_load_trial_returns_saved_result(store, valid_trial):
    store.save_trial(valid_trial)

    loaded = store.load_trial("exp_001", 42)

    assert loaded == valid_trial


def test_load_trial_rejects_missing_file(store):
    with pytest.raises(FileNotFoundError):
        store.load_trial("exp_001", 42)


def test_load_trial_rejects_invalid_json(store, valid_trial):
    path = store.save_trial(valid_trial)

    path.write_text(
        "{ invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid JSON"):
        store.load_trial("exp_001", 42)


def test_load_trial_rejects_invalid_saved_data(
    store,
    valid_trial,
):
    path = store.save_trial(valid_trial)

    invalid_data = dict(valid_trial)
    invalid_data["optimization"] = {
        "best_fitness": float("nan"),
        "best_solution": [1.0, 1.0, 0.0],
    }

    path.write_text(
        json.dumps(invalid_data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        store.load_trial("exp_001", 42)


# ======================================================
# Listing and loading multiple trials
# ======================================================

def test_list_trial_files_returns_sorted_files(
    store,
    valid_trial,
):
    for seed in (44, 42, 43):
        trial = {
            **valid_trial,
            "identity": {
                **valid_trial["identity"],
                "seed": seed,
                "trial_id": f"trial_{seed}",
            },
        }

        store.save_trial(trial)

    files = store.list_trial_files("exp_001")

    assert [path.name for path in files] == [
        "trial_42.json",
        "trial_43.json",
        "trial_44.json",
    ]


def test_list_trial_files_returns_empty_list(store):
    assert store.list_trial_files("exp_001") == []


def test_load_trials_loads_all_results(store, valid_trial):
    for seed in (42, 43, 44):
        trial = {
            **valid_trial,
            "identity": {
                **valid_trial["identity"],
                "seed": seed,
                "trial_id": f"trial_{seed}",
            },
        }

        store.save_trial(trial)

    results = store.load_trials("exp_001")

    assert len(results) == 3

    assert [
        result["identity"]["seed"]
        for result in results
    ] == [42, 43, 44]


# ======================================================
# Experiment saving and loading
# ======================================================

def test_save_experiment_creates_json_file(
    store,
    valid_experiment,
):
    path = store.save_experiment(valid_experiment)

    assert path.exists()
    assert path.name == "experiment.json"


def test_load_experiment_returns_saved_result(
    store,
    valid_experiment,
):
    store.save_experiment(valid_experiment)

    loaded = store.load_experiment("exp_001")

    assert loaded == valid_experiment


def test_save_experiment_allows_overwrite(
    store,
    valid_experiment,
):
    store.save_experiment(valid_experiment)

    updated = {
        **valid_experiment,
        "timing": {
            "runtime_seconds": 15.0,
        },
    }

    store.save_experiment(updated)

    loaded = store.load_experiment("exp_001")

    assert loaded["timing"]["runtime_seconds"] == 15.0


def test_save_experiment_rejects_invalid_result(
    store,
    valid_experiment,
):
    valid_experiment["counts"]["success"] = 100

    with pytest.raises(ValueError):
        store.save_experiment(valid_experiment)


def test_save_experiment_can_disable_overwrite(
    store,
    valid_experiment,
):
    store.save_experiment(valid_experiment)

    with pytest.raises(FileExistsError):
        store.save_experiment(
            valid_experiment,
            overwrite=False,
        )


def test_load_experiment_rejects_missing_file(store):
    with pytest.raises(FileNotFoundError):
        store.load_experiment("exp_001")


# ======================================================
# Path and identifier safety
# ======================================================

@pytest.mark.parametrize(
    "experiment_id",
    [
        "",
        "../outside",
        "folder/name",
        "folder\\name",
        "exp 001",
        None,
    ],
)
def test_invalid_experiment_id_is_rejected(
    store,
    experiment_id,
):
    with pytest.raises(ValueError):
        store.list_trial_files(experiment_id)


@pytest.mark.parametrize(
    "seed",
    [
        -1,
        1.5,
        True,
        None,
    ],
)
def test_invalid_seed_is_rejected(store, seed):
    with pytest.raises(ValueError):
        store.load_trial("exp_001", seed)


# ======================================================
# Atomic write behavior
# ======================================================

def test_atomic_write_does_not_leave_temp_files(
    store,
    valid_trial,
):
    store.save_trial(valid_trial)

    trial_dir = store.root_dir / "exp_001" / "trials"

    temp_files = list(trial_dir.glob("*.tmp"))

    assert temp_files == []
