
import pytest

from mha.aggregation import ResultAggregator


def make_metadata(
    algorithm_name="OriginalDE",
    parameters=None,
    minmax="min",
):
    return {
        "algorithm": {
            "name": algorithm_name,
            "module": "mealpy.evolutionary_based.DE",
            "class": "OriginalDE",
            "package": {
                "name": "mealpy",
                "version": "3.0.3",
            },
            "parameters": parameters or {
                "epoch": 10,
                "pop_size": 5,
            },
        },
        "problem": {
            "name": "Sphere_2D",
            "category": "benchmark",
            "objective": "Sphere",
            "minmax": minmax,
            "dimension": 2,
            "bounds": {
                "lower": -10.0,
                "upper": 10.0,
            },
        },
    }


def make_trial(
    seed,
    status="success",
    fitness=1.0,
):
    trial = {
        "identity": {
            "seed": seed,
            "trial_id": f"trial_{seed}",
        },
        "execution": {
            "status": status,
        },
        "optimization": {},
    }

    if fitness is not None:
        trial["optimization"]["best_fitness"] = fitness

    return trial


def make_experiment(
    experiment_id,
    trials,
    metadata=None,
):
    return {
        "experiment_id": experiment_id,
        "metadata": metadata or make_metadata(),
        "trials": trials,
        "audit": {
            "is_complete": True,
        },
        "load_errors": [],
    }


def make_campaign(experiments):
    return {
        "campaign_id": "campaign_001",
        "experiments": experiments,
    }


def test_aggregation_calculates_fitness_statistics():
    campaign = make_campaign([
        make_experiment(
            "exp_001",
            [
                make_trial(1, fitness=1.0),
                make_trial(2, fitness=3.0),
                make_trial(3, fitness=5.0),
            ],
        )
    ])

    result = ResultAggregator.aggregate_campaign(
        campaign
    )

    record = result["records"][0]

    assert record["successful_trial_count"] == 3
    assert record["mean_fitness"] == pytest.approx(3.0)
    assert record["median_fitness"] == pytest.approx(3.0)
    assert record["best_fitness"] == pytest.approx(1.0)
    assert record["worst_fitness"] == pytest.approx(5.0)


def test_non_successful_trials_do_not_affect_fitness():
    campaign = make_campaign([
        make_experiment(
            "exp_001",
            [
                make_trial(1, "success", 2.0),
                make_trial(2, "failed", 999.0),
                make_trial(3, "cancelled", 999.0),
                make_trial(4, "interrupted", 999.0),
            ],
        )
    ])

    result = ResultAggregator.aggregate_campaign(
        campaign
    )

    record = result["records"][0]

    assert record["observed_trial_count"] == 4
    assert record["successful_trial_count"] == 1

    assert record["trial_counts"] == {
        "success": 1,
        "failed": 1,
        "cancelled": 1,
        "interrupted": 1,
    }

    assert record["mean_fitness"] == pytest.approx(2.0)


def test_identical_configurations_are_aggregated_together():
    campaign = make_campaign([
        make_experiment(
            "exp_001",
            [make_trial(1, fitness=2.0)],
        ),
        make_experiment(
            "exp_002",
            [make_trial(2, fitness=4.0)],
        ),
    ])

    result = ResultAggregator.aggregate_campaign(
        campaign
    )

    assert result["summary"]["group_count"] == 1

    record = result["records"][0]

    assert record["experiment_ids"] == [
        "exp_001",
        "exp_002",
    ]

    assert record["successful_trial_count"] == 2
    assert record["mean_fitness"] == pytest.approx(3.0)


def test_different_algorithm_parameters_create_separate_groups():
    campaign = make_campaign([
        make_experiment(
            "exp_001",
            [make_trial(1, fitness=2.0)],
            make_metadata(
                parameters={
                    "epoch": 10,
                    "pop_size": 5,
                }
            ),
        ),
        make_experiment(
            "exp_002",
            [make_trial(2, fitness=4.0)],
            make_metadata(
                parameters={
                    "epoch": 20,
                    "pop_size": 5,
                }
            ),
        ),
    ])

    result = ResultAggregator.aggregate_campaign(
        campaign
    )

    assert result["summary"]["group_count"] == 2


def test_maximization_uses_direction_aware_best_and_worst():
    campaign = make_campaign([
        make_experiment(
            "exp_001",
            [
                make_trial(1, fitness=0.2),
                make_trial(2, fitness=0.8),
                make_trial(3, fitness=0.5),
            ],
            make_metadata(minmax="max"),
        )
    ])

    result = ResultAggregator.aggregate_campaign(
        campaign
    )

    record = result["records"][0]

    assert record["best_fitness"] == pytest.approx(0.8)
    assert record["worst_fitness"] == pytest.approx(0.2)


def test_group_without_successful_trials_has_no_fitness_statistics():
    campaign = make_campaign([
        make_experiment(
            "exp_001",
            [
                make_trial(1, "failed", 10.0),
                make_trial(2, "cancelled", 20.0),
            ],
        )
    ])

    result = ResultAggregator.aggregate_campaign(
        campaign
    )

    record = result["records"][0]

    assert record["successful_trial_count"] == 0
    assert record["mean_fitness"] is None
    assert record["median_fitness"] is None
    assert record["best_fitness"] is None
    assert record["worst_fitness"] is None


def test_invalid_experiment_is_rejected_without_affecting_others():
    valid_experiment = make_experiment(
        "exp_valid",
        [make_trial(1, fitness=2.0)],
    )

    invalid_experiment = make_experiment(
        "exp_invalid",
        [make_trial(2, fitness=float("nan"))],
    )

    campaign = make_campaign([
        valid_experiment,
        invalid_experiment,
    ])

    result = ResultAggregator.aggregate_campaign(
        campaign
    )

    assert result["summary"]["accepted_experiments"] == 1
    assert result["summary"]["rejected_experiments"] == 1
    assert result["summary"]["group_count"] == 1

    assert (
        result["aggregation_errors"][0]["experiment_id"]
        == "exp_invalid"
    )
