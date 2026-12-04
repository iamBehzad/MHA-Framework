
import pytest

from mha.aggregation import ResultAggregator


def make_metadata(
    algorithm_name="OriginalDE",
    parameters=None,
    minmax="min",
    seeds=None,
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
        "trials": {
            "seeds": seeds or [1, 2, 3],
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
    audit=None,
    load_errors=None,
):
    if metadata is None:
        metadata = make_metadata(
            seeds=[
                trial["identity"]["seed"]
                for trial in trials
            ]
        )

    if audit is None:
        expected_count = len(
            metadata["trials"]["seeds"]
        )

        audit = {
            "is_complete": True,
            "expected_trials": expected_count,
            "valid_trials": len(trials),
            "missing_valid_trial_seeds": [],
            "errors": [],
            "warnings": [],
        }

    return {
        "experiment_id": experiment_id,
        "metadata": metadata,
        "trials": trials,
        "audit": audit,
        "load_errors": load_errors or [],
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
                },
                seeds=[1],
            ),
        ),
        make_experiment(
            "exp_002",
            [make_trial(2, fitness=4.0)],
            make_metadata(
                parameters={
                    "epoch": 20,
                    "pop_size": 5,
                },
                seeds=[2],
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
            make_metadata(
                minmax="max",
                seeds=[1, 2, 3],
            ),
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


def test_incomplete_experiment_contributes_available_trials_and_keeps_audit():
    experiment = make_experiment(
        "exp_incomplete",
        [
            make_trial(1, fitness=2.0),
            make_trial(2, fitness=4.0),
        ],
        metadata=make_metadata(
            seeds=[1, 2, 3],
        ),
        audit={
            "is_complete": False,
            "expected_trials": 3,
            "valid_trials": 2,
            "missing_valid_trial_seeds": [3],
            "errors": ["Missing Trial file for seed 3."],
            "warnings": [],
        },
        load_errors=[
            "Trial loading failed for seed 3: file not found."
        ],
    )

    result = ResultAggregator.aggregate_campaign(
        make_campaign([experiment])
    )

    record = result["records"][0]
    quality = record["experiment_quality"][0]

    assert record["expected_trial_count"] == 3
    assert record["loaded_trial_count"] == 2
    assert record["observed_trial_count"] == 2
    assert record["successful_trial_count"] == 2
    assert record["mean_fitness"] == pytest.approx(3.0)

    assert record["incomplete_experiment_count"] == 1
    assert record["complete_experiment_count"] == 0

    assert quality["audit_status"] == "incomplete"
    assert quality["missing_valid_trial_seeds"] == [3]
    assert len(quality["audit_errors"]) == 1
    assert len(quality["load_errors"]) == 1

    assert result["summary"]["expected_trials"] == 3
    assert result["summary"]["loaded_trials"] == 2
    assert result["summary"]["incomplete_experiments"] == 1


def test_missing_audit_is_reported_as_unknown():
    experiment = make_experiment(
        "exp_unknown",
        [make_trial(1, fitness=2.0)],
        metadata=make_metadata(seeds=[1, 2]),
        audit=None,
    )

    experiment["audit"] = None

    result = ResultAggregator.aggregate_campaign(
        make_campaign([experiment])
    )

    record = result["records"][0]
    quality = record["experiment_quality"][0]

    assert record["expected_trial_count"] == 2
    assert record["loaded_trial_count"] == 1
    assert record["unknown_audit_experiment_count"] == 1

    assert quality["audit_status"] == "unknown"
    assert quality["audit_is_complete"] is None

    assert result["summary"]["unknown_audit_experiments"] == 1


def test_load_errors_are_preserved_without_rejecting_experiment():
    experiment = make_experiment(
        "exp_with_load_error",
        [make_trial(1, fitness=2.0)],
        load_errors=[
            "ExperimentResult loading failed: invalid file."
        ],
    )

    result = ResultAggregator.aggregate_campaign(
        make_campaign([experiment])
    )

    record = result["records"][0]

    assert result["summary"]["accepted_experiments"] == 1

    assert record["experiment_quality"][0]["load_errors"] == [
        "ExperimentResult loading failed: invalid file."
    ]


def test_metadata_audit_expected_count_mismatch_is_reported():
    experiment = make_experiment(
        "exp_mismatch",
        [make_trial(1, fitness=2.0)],
        metadata=make_metadata(
            seeds=[1, 2, 3],
        ),
        audit={
            "is_complete": False,
            "expected_trials": 4,
            "valid_trials": 1,
            "missing_valid_trial_seeds": [2, 3],
            "errors": [],
            "warnings": [],
        },
    )

    result = ResultAggregator.aggregate_campaign(
        make_campaign([experiment])
    )

    quality = result["records"][0]["experiment_quality"][0]

    assert quality["expected_trial_count"] == 4
    assert quality["metadata_audit_count_mismatch"] is True



def test_algorithm_source_is_part_of_algorithm_identity():
    metadata_a = make_metadata(seeds=[1])
    metadata_b = make_metadata(seeds=[2])

    metadata_a["algorithm"]["source"] = {
        "type": "git",
        "repository": "repo-a",
        "commit": "abc123",
        "version": None,
    }
    metadata_b["algorithm"]["source"] = {
        "type": "git",
        "repository": "repo-a",
        "commit": "def456",
        "version": None,
    }

    result = ResultAggregator.aggregate_campaign(
        make_campaign([
            make_experiment(
                "exp_a",
                [make_trial(1, fitness=1.0)],
                metadata=metadata_a,
            ),
            make_experiment(
                "exp_b",
                [make_trial(2, fitness=2.0)],
                metadata=metadata_b,
            ),
        ])
    )

    assert result["summary"]["group_count"] == 2


def test_problem_metadata_is_part_of_problem_identity():
    metadata_a = make_metadata(seeds=[1])
    metadata_b = make_metadata(seeds=[2])

    metadata_a["problem"]["metadata"] = {
        "provider": "provider_a",
        "version": "1.0",
    }
    metadata_b["problem"]["metadata"] = {
        "provider": "provider_a",
        "version": "2.0",
    }

    result = ResultAggregator.aggregate_campaign(
        make_campaign([
            make_experiment(
                "exp_a",
                [make_trial(1, fitness=1.0)],
                metadata=metadata_a,
            ),
            make_experiment(
                "exp_b",
                [make_trial(2, fitness=2.0)],
                metadata=metadata_b,
            ),
        ])
    )

    assert result["summary"]["group_count"] == 2


def test_source_none_is_preserved_in_algorithm_identity():
    metadata = make_metadata(seeds=[1])
    metadata["algorithm"]["source"] = None

    result = ResultAggregator.aggregate_campaign(
        make_campaign([
            make_experiment(
                "exp_a",
                [make_trial(1, fitness=1.0)],
                metadata=metadata,
            )
        ])
    )

    assert result["records"][0]["algorithm"]["source"] is None


def test_problem_metadata_empty_dictionary_is_preserved():
    metadata = make_metadata(seeds=[1])
    metadata["problem"]["metadata"] = {}

    result = ResultAggregator.aggregate_campaign(
        make_campaign([
            make_experiment(
                "exp_a",
                [make_trial(1, fitness=1.0)],
                metadata=metadata,
            )
        ])
    )

    assert result["records"][0]["problem"]["metadata"] == {}


def test_protocol_is_preserved_in_aggregation_record():
    metadata = make_metadata(seeds=[1, 2])
    metadata["budget"] = {
        "type": "function_evaluations",
        "max_fe": 100,
        "termination_policy": "mealpy_native",
    }
    metadata["reproducibility"] = {
        "seed_policy": "per_trial",
        "seed_control": "mealpy_optimizer",
        "rng_policy": "algorithm_dependent",
        "verification": "verified",
    }

    result = ResultAggregator.aggregate_campaign(
        make_campaign([
            make_experiment(
                "exp_a",
                [
                    make_trial(1, fitness=1.0),
                    make_trial(2, fitness=2.0),
                ],
                metadata=metadata,
            )
        ])
    )

    record = result["records"][0]

    assert record["protocol"]["budget"]["max_fe"] == 100
    assert record["protocol"]["epoch_limit"] == 10
    assert record["protocol"]["reproducibility"]["verification"] == "verified"
    assert record["seeds"] == [1, 2]
    assert isinstance(record["protocol_id"], str)


def test_different_seeds_can_be_aggregated_within_same_protocol():
    metadata_a = make_metadata(seeds=[1])
    metadata_b = make_metadata(seeds=[2])

    for metadata in (metadata_a, metadata_b):
        metadata["budget"] = {
            "type": "function_evaluations",
            "max_fe": 100,
            "termination_policy": "mealpy_native",
        }
        metadata["reproducibility"] = {
            "seed_policy": "per_trial",
            "seed_control": "mealpy_optimizer",
            "rng_policy": "algorithm_dependent",
            "verification": "verified",
        }

    result = ResultAggregator.aggregate_campaign(
        make_campaign([
            make_experiment(
                "exp_a",
                [make_trial(1, fitness=1.0)],
                metadata=metadata_a,
            ),
            make_experiment(
                "exp_b",
                [make_trial(2, fitness=3.0)],
                metadata=metadata_b,
            ),
        ])
    )

    assert result["summary"]["group_count"] == 1

    record = result["records"][0]
    assert record["seeds"] == [1, 2]
    assert record["successful_trial_count"] == 2
    assert record["mean_fitness"] == pytest.approx(2.0)


def test_protocol_mismatch_rejects_later_experiment():
    metadata_a = make_metadata(seeds=[1])
    metadata_b = make_metadata(seeds=[2])

    metadata_a["budget"] = {
        "type": "function_evaluations",
        "max_fe": 100,
        "termination_policy": "mealpy_native",
    }
    metadata_b["budget"] = {
        "type": "function_evaluations",
        "max_fe": 200,
        "termination_policy": "mealpy_native",
    }

    result = ResultAggregator.aggregate_campaign(
        make_campaign([
            make_experiment(
                "exp_a",
                [make_trial(1, fitness=1.0)],
                metadata=metadata_a,
            ),
            make_experiment(
                "exp_b",
                [make_trial(2, fitness=2.0)],
                metadata=metadata_b,
            ),
        ])
    )

    assert result["summary"]["accepted_experiments"] == 1
    assert result["summary"]["rejected_experiments"] == 1
    assert result["summary"]["group_count"] == 1

    assert result["aggregation_errors"][0]["experiment_id"] == "exp_b"
    assert "protocol mismatch" in result["aggregation_errors"][0]["error"].lower()


def test_reproducibility_mismatch_rejects_later_experiment():
    metadata_a = make_metadata(seeds=[1])
    metadata_b = make_metadata(seeds=[2])

    metadata_a["reproducibility"] = {
        "seed_policy": "per_trial",
        "seed_control": "mealpy_optimizer",
        "rng_policy": "algorithm_dependent",
        "verification": "verified",
    }
    metadata_b["reproducibility"] = {
        "seed_policy": "per_trial",
        "seed_control": "mealpy_optimizer",
        "rng_policy": "algorithm_dependent",
        "verification": "not_verified",
    }

    result = ResultAggregator.aggregate_campaign(
        make_campaign([
            make_experiment(
                "exp_a",
                [make_trial(1, fitness=1.0)],
                metadata=metadata_a,
            ),
            make_experiment(
                "exp_b",
                [make_trial(2, fitness=2.0)],
                metadata=metadata_b,
            ),
        ])
    )

    assert result["summary"]["accepted_experiments"] == 1
    assert result["summary"]["rejected_experiments"] == 1


def test_epoch_mismatch_rejects_later_experiment():
    metadata_a = make_metadata(
        parameters={"epoch": 10, "pop_size": 5},
        seeds=[1],
    )
    metadata_b = make_metadata(
        parameters={"epoch": 20, "pop_size": 5},
        seeds=[2],
    )

    result = ResultAggregator.aggregate_campaign(
        make_campaign([
            make_experiment(
                "exp_a",
                [make_trial(1, fitness=1.0)],
                metadata=metadata_a,
            ),
            make_experiment(
                "exp_b",
                [make_trial(2, fitness=2.0)],
                metadata=metadata_b,
            ),
        ])
    )

    # Different epoch values already imply different algorithm identities.
    # Therefore both are retained as separate groups.
    assert result["summary"]["accepted_experiments"] == 2
    assert result["summary"]["group_count"] == 2


def test_aggregation_calculates_sample_standard_deviation_and_linear_iqr():
    campaign = make_campaign([
        make_experiment(
            "exp_statistics",
            [
                make_trial(1, fitness=1.0),
                make_trial(2, fitness=2.0),
                make_trial(3, fitness=4.0),
                make_trial(4, fitness=8.0),
            ],
        )
    ])

    record = ResultAggregator.aggregate_campaign(campaign)["records"][0]

    assert record["standard_deviation_fitness"] == pytest.approx(
        3.095695936834452
    )
    assert record["iqr_fitness"] == pytest.approx(3.25)
    assert record["minimum_fitness"] == pytest.approx(1.0)
    assert record["maximum_fitness"] == pytest.approx(8.0)
    assert record["best_fitness"] == pytest.approx(1.0)
    assert record["worst_fitness"] == pytest.approx(8.0)


def test_maximization_keeps_raw_minimum_and_maximum_separate_from_best_worst():
    campaign = make_campaign([
        make_experiment(
            "exp_maximum",
            [
                make_trial(1, fitness=0.2),
                make_trial(2, fitness=0.8),
                make_trial(3, fitness=0.5),
            ],
            make_metadata(minmax="max", seeds=[1, 2, 3]),
        )
    ])

    record = ResultAggregator.aggregate_campaign(campaign)["records"][0]

    assert record["minimum_fitness"] == pytest.approx(0.2)
    assert record["maximum_fitness"] == pytest.approx(0.8)
    assert record["best_fitness"] == pytest.approx(0.8)
    assert record["worst_fitness"] == pytest.approx(0.2)


def test_single_successful_trial_has_undefined_sample_std_and_zero_iqr():
    campaign = make_campaign([
        make_experiment(
            "exp_single",
            [make_trial(1, fitness=7.5)],
        )
    ])

    record = ResultAggregator.aggregate_campaign(campaign)["records"][0]

    assert record["standard_deviation_fitness"] is None
    assert record["iqr_fitness"] == pytest.approx(0.0)
    assert record["minimum_fitness"] == pytest.approx(7.5)
    assert record["maximum_fitness"] == pytest.approx(7.5)


def test_no_successful_trials_have_no_fitness_statistics():
    campaign = make_campaign([
        make_experiment(
            "exp_no_success",
            [
                make_trial(1, "failed", 10.0),
                make_trial(2, "cancelled", 20.0),
            ],
        )
    ])

    record = ResultAggregator.aggregate_campaign(campaign)["records"][0]

    assert record["mean_fitness"] is None
    assert record["standard_deviation_fitness"] is None
    assert record["median_fitness"] is None
    assert record["minimum_fitness"] is None
    assert record["maximum_fitness"] is None
    assert record["iqr_fitness"] is None
    assert record["best_fitness"] is None
    assert record["worst_fitness"] is None
