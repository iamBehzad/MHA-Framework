
import json

import pytest

from mha.analysis import AnalysisEngine
from mha.storage import ResultStore


CAMPAIGN_ID = "campaign_001"
EXPERIMENT_ID = "exp_001"


@pytest.fixture
def store(tmp_path):
    return ResultStore(
        root_dir=tmp_path / "results"
    )


@pytest.fixture
def metadata():
    return {
        "schema_version": "1.0",
        "experiment": {
            "id": EXPERIMENT_ID,
            "name": "DE on Sphere",
            "description": "Analysis test",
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
def trial():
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


def setup_experiment(
    store,
    metadata,
    trial,
):
    store.save_metadata(metadata)

    for seed in (42, 43):
        current_trial = json.loads(
            json.dumps(trial)
        )

        current_trial["identity"]["seed"] = seed
        current_trial["identity"]["trial_id"] = (
            f"trial_{seed}"
        )

        store.save_trial(
            current_trial,
            CAMPAIGN_ID,
        )


def test_load_experiment_loads_valid_trials(
    store,
    metadata,
    trial,
):
    setup_experiment(
        store,
        metadata,
        trial,
    )

    engine = AnalysisEngine(store=store)

    result = engine.load_experiment(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert result["metadata"] == metadata
    assert result["audit"]["is_complete"] is True

    assert [
        item["identity"]["seed"]
        for item in result["trials"]
    ] == [42, 43]

    assert result["load_errors"] == []


def test_load_experiment_preserves_missing_summary_warning(
    store,
    metadata,
    trial,
):
    setup_experiment(
        store,
        metadata,
        trial,
    )

    engine = AnalysisEngine(store=store)

    result = engine.load_experiment(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert result["audit"]["is_complete"] is True
    assert result["experiment_result"] is None

    assert any(
        "experiment_result.json is missing" in warning
        for warning in result["audit"]["warnings"]
    )


def test_load_experiment_excludes_invalid_trial(
    store,
    metadata,
    trial,
):
    setup_experiment(
        store,
        metadata,
        trial,
    )

    trial_path = (
        store.root_dir
        / CAMPAIGN_ID
        / EXPERIMENT_ID
        / "trials"
        / "trial_42.json"
    )

    invalid_trial = json.loads(
        trial_path.read_text(encoding="utf-8")
    )

    invalid_trial["optimization"]["best_fitness"] = float("nan")

    trial_path.write_text(
        json.dumps(invalid_trial),
        encoding="utf-8",
    )

    engine = AnalysisEngine(store=store)

    result = engine.load_experiment(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert result["audit"]["is_complete"] is False

    assert [
        item["identity"]["seed"]
        for item in result["trials"]
    ] == [43]

    assert result["audit"]["invalid_trials"][0]["seed"] == 42


def test_load_campaign_keeps_other_experiments_when_one_is_invalid(
    store,
    metadata,
    trial,
):
    setup_experiment(
        store,
        metadata,
        trial,
    )

    # Create a second Experiment directory with invalid metadata.
    invalid_dir = (
        store.root_dir
        / CAMPAIGN_ID
        / "exp_invalid"
    )

    invalid_dir.mkdir()

    (invalid_dir / "experiment.json").write_text(
        "{ invalid json",
        encoding="utf-8",
    )

    engine = AnalysisEngine(store=store)

    result = engine.load_campaign(
        CAMPAIGN_ID
    )

    assert result["summary"]["experiment_count"] == 2

    valid_record = next(
        item
        for item in result["experiments"]
        if item["experiment_id"] == EXPERIMENT_ID
    )

    invalid_record = next(
        item
        for item in result["experiments"]
        if item["experiment_id"] == "exp_invalid"
    )

    assert valid_record["audit"]["is_complete"] is True
    assert invalid_record["metadata"] is None
    assert invalid_record["load_errors"]


def test_audit_campaign_returns_experiment_audits(
    store,
    metadata,
    trial,
):
    setup_experiment(
        store,
        metadata,
        trial,
    )

    engine = AnalysisEngine(store=store)

    result = engine.audit_campaign(
        CAMPAIGN_ID
    )

    assert result["summary"]["experiment_count"] == 1
    assert result["summary"]["audited_experiments"] == 1
    assert result["summary"]["complete_experiments"] == 1
    assert result["audits"][0]["is_complete"] is True


def test_load_campaign_rejects_missing_campaign(
    store,
):
    engine = AnalysisEngine(store=store)

    with pytest.raises(FileNotFoundError):
        engine.load_campaign("missing_campaign")
