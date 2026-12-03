
import copy

import pytest

from mha.comparison import ComparisonBuilder


def make_algorithm(
    name="OriginalDE",
    parameters=None,
):
    return {
        "name": name,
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
    }


def make_problem(
    name="Sphere_2D",
    minmax="min",
):
    return {
        "name": name,
        "category": "benchmark",
        "objective": "Sphere",
        "minmax": minmax,
        "dimension": 2,
        "bounds": {
            "lower": -10.0,
            "upper": 10.0,
        },
    }


def make_quality(
    experiment_id="exp_001",
    audit_status="complete",
    load_errors=None,
):
    is_complete = (
        True if audit_status == "complete"
        else False if audit_status == "incomplete"
        else None
    )

    return {
        "experiment_id": experiment_id,
        "audit_status": audit_status,
        "audit_is_complete": is_complete,
        "load_errors": load_errors or [],
    }



def make_record(
    algorithm_id="algorithm_A",
    problem_id="problem_1",
    algorithm=None,
    problem=None,
    mean_fitness=1.0,
    median_fitness=1.0,
    successful_trial_count=3,
    experiment_ids=None,
    experiment_quality=None,
    audit_status="complete",
):
    if experiment_ids is None:
        experiment_ids = ["exp_001"]

    if experiment_quality is None:
        experiment_quality = [
            make_quality(
                experiment_id,
                audit_status=audit_status,
            )
            for experiment_id in experiment_ids
        ]

    if algorithm is None:
        algorithm = make_algorithm()

    if problem is None:
        problem = make_problem()

    return {
        "algorithm_id": algorithm_id,
        "algorithm": algorithm,
        "problem_id": problem_id,
        "problem": problem,
        "mean_fitness": mean_fitness,
        "median_fitness": median_fitness,
        "successful_trial_count": successful_trial_count,
        "experiment_ids": experiment_ids,
        "experiment_quality": experiment_quality,
    }



def make_aggregation(records):
    return {
        "campaign_id": "campaign_001",
        "records": records,
    }


def test_builds_fitness_and_complete_matrices():
    aggregation = make_aggregation([
        make_record(
            algorithm_id="algorithm_A",
            problem_id="problem_1",
            mean_fitness=1.0,
        ),
        make_record(
            algorithm_id="algorithm_B",
            problem_id="problem_1",
            algorithm=make_algorithm("ImprovedDE"),
            mean_fitness=2.0,
        ),
        make_record(
            algorithm_id="algorithm_A",
            problem_id="problem_2",
            problem=make_problem("Rastrigin_2D"),
            mean_fitness=3.0,
        ),
        make_record(
            algorithm_id="algorithm_B",
            problem_id="problem_2",
            algorithm=make_algorithm("ImprovedDE"),
            problem=make_problem("Rastrigin_2D"),
            mean_fitness=4.0,
        ),
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["summary"]["algorithm_count"] == 2
    assert result["summary"]["problem_count"] == 2
    assert result["summary"]["complete_problem_count"] == 2
    assert result["summary"]["statistical_block_count"] == 2

    assert result["fitness_matrix"]["problem_1"] == {
        "algorithm_A": 1.0,
        "algorithm_B": 2.0,
    }

    assert result["complete_matrix"] == result["fitness_matrix"]


def test_median_fitness_can_be_selected():
    aggregation = make_aggregation([
        make_record(
            mean_fitness=10.0,
            median_fitness=8.0,
        )
    ])

    result = ComparisonBuilder.build(
        aggregation,
        statistic="median_fitness",
    )

    assert result["statistic"] == "median_fitness"
    assert result["fitness_matrix"]["problem_1"]["algorithm_A"] == 8.0


def test_missing_algorithm_result_is_preserved_as_none():
    aggregation = make_aggregation([
        make_record(
            algorithm_id="algorithm_A",
            problem_id="problem_1",
            mean_fitness=1.0,
        ),
        make_record(
            algorithm_id="algorithm_B",
            problem_id="problem_2",
            algorithm=make_algorithm("ImprovedDE"),
            problem=make_problem("Rastrigin_2D"),
            mean_fitness=2.0,
        ),
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["fitness_matrix"]["problem_1"] == {
        "algorithm_A": 1.0,
        "algorithm_B": None,
    }

    assert result["fitness_matrix"]["problem_2"] == {
        "algorithm_A": None,
        "algorithm_B": 2.0,
    }

    assert result["summary"]["complete_problem_count"] == 0
    assert result["summary"]["incomplete_problem_count"] == 2


def test_incomplete_audit_excludes_problem_from_complete_matrix():
    aggregation = make_aggregation([
        make_record(
            algorithm_id="algorithm_A",
            problem_id="problem_1",
            mean_fitness=1.0,
            audit_status="incomplete",
        ),
        make_record(
            algorithm_id="algorithm_B",
            problem_id="problem_1",
            algorithm=make_algorithm("ImprovedDE"),
            mean_fitness=2.0,
        ),
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["fitness_matrix"]["problem_1"] == {
        "algorithm_A": 1.0,
        "algorithm_B": 2.0,
    }

    assert result["complete_matrix"] == {}

    eligibility = result["problem_eligibility"][0]

    assert eligibility["is_complete"] is False
    assert eligibility["audit_incomplete_algorithms"] == [
        "algorithm_A"
    ]


def test_unknown_audit_excludes_problem_from_complete_matrix():
    aggregation = make_aggregation([
        make_record(
            audit_status="unknown",
        )
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["fitness_matrix"]["problem_1"]["algorithm_A"] == 1.0
    assert result["complete_matrix"] == {}

    assert result["problem_eligibility"][0]["is_complete"] is False


def test_load_errors_exclude_problem_from_complete_matrix():
    aggregation = make_aggregation([
        make_record(
            experiment_quality=[
                make_quality(
                    load_errors=["Trial loading failed."]
                )
            ],
        )
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["complete_matrix"] == {}

    quality = result["problem_eligibility"][0][
        "algorithm_quality"
    ]["algorithm_A"]

    assert quality["is_audit_complete"] is False
    assert any(
        "loading errors" in reason
        for reason in quality["reasons"]
    )


def test_group_with_multiple_experiments_requires_all_audits_complete():
    aggregation = make_aggregation([
        make_record(
            experiment_ids=[
                "exp_001",
                "exp_002",
            ],
            experiment_quality=[
                make_quality("exp_001", "complete"),
                make_quality("exp_002", "incomplete"),
            ],
        )
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["fitness_matrix"]["problem_1"]["algorithm_A"] == 1.0
    assert result["complete_matrix"] == {}

    quality = result["problem_eligibility"][0][
        "algorithm_quality"
    ]["algorithm_A"]

    assert quality["contributing_experiment_count"] == 2
    assert quality["quality_record_count"] == 2
    assert quality["is_audit_complete"] is False


def test_group_without_successful_trials_is_not_eligible():
    aggregation = make_aggregation([
        make_record(
            mean_fitness=None,
            median_fitness=None,
            successful_trial_count=0,
        )
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["fitness_matrix"]["problem_1"]["algorithm_A"] is None
    assert result["complete_matrix"] == {}

    assert result["problem_eligibility"][0][
        "algorithms_without_success"
    ] == ["algorithm_A"]


def test_algorithm_subset_can_be_selected():
    aggregation = make_aggregation([
        make_record(
            algorithm_id="algorithm_A",
            mean_fitness=1.0,
        ),
        make_record(
            algorithm_id="algorithm_B",
            algorithm=make_algorithm("ImprovedDE"),
            mean_fitness=2.0,
        ),
        make_record(
            algorithm_id="algorithm_C",
            algorithm=make_algorithm("AnotherDE"),
            mean_fitness=3.0,
        ),
    ])

    result = ComparisonBuilder.build(
        aggregation,
        algorithm_ids=[
            "algorithm_C",
            "algorithm_A",
        ],
    )

    assert list(result["algorithms"]) == [
        "algorithm_A",
        "algorithm_C",
    ]

    assert result["fitness_matrix"]["problem_1"] == {
        "algorithm_A": 1.0,
        "algorithm_C": 3.0,
    }

    assert result["summary"]["algorithm_count"] == 2


def test_minimization_and_maximization_problems_are_preserved():
    aggregation = make_aggregation([
        make_record(
            problem_id="min_problem",
            problem=make_problem("Sphere", "min"),
            mean_fitness=1.0,
        ),
        make_record(
            problem_id="max_problem",
            problem=make_problem("Accuracy", "max"),
            mean_fitness=0.9,
        ),
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["problems"]["min_problem"]["minmax"] == "min"
    assert result["problems"]["max_problem"]["minmax"] == "max"

    assert result["fitness_matrix"]["min_problem"]["algorithm_A"] == 1.0
    assert result["fitness_matrix"]["max_problem"]["algorithm_A"] == 0.9

    assert result["summary"]["complete_problem_count"] == 2


def test_invalid_statistic_is_rejected():
    with pytest.raises(ValueError, match="statistic"):
        ComparisonBuilder.build(
            make_aggregation([
                make_record(),
            ]),
            statistic="best_fitness",
        )


def test_unknown_algorithm_id_is_rejected():
    with pytest.raises(ValueError, match="Unknown algorithm_ids"):
        ComparisonBuilder.build(
            make_aggregation([
                make_record(),
            ]),
            algorithm_ids=["unknown_algorithm"],
        )


def test_duplicate_aggregation_group_is_rejected():
    record = make_record()

    aggregation = make_aggregation([
        record,
        copy.deepcopy(record),
    ])

    with pytest.raises(ValueError, match="Duplicate aggregation group"):
        ComparisonBuilder.build(aggregation)


def test_inconsistent_algorithm_identity_is_rejected():
    aggregation = make_aggregation([
        make_record(
            algorithm_id="algorithm_A",
            problem_id="problem_1",
        ),
        make_record(
            algorithm_id="algorithm_A",
            problem_id="problem_2",
            problem=make_problem("Rastrigin_2D"),
            algorithm=make_algorithm(
                parameters={
                    "epoch": 20,
                    "pop_size": 5,
                }
            ),
        ),
    ])

    with pytest.raises(
        ValueError,
        match="Inconsistent algorithm configuration",
    ):
        ComparisonBuilder.build(aggregation)


def test_inconsistent_problem_identity_is_rejected():
    aggregation = make_aggregation([
        make_record(
            algorithm_id="algorithm_A",
            problem_id="problem_1",
        ),
        make_record(
            algorithm_id="algorithm_B",
            problem_id="problem_1",
            algorithm=make_algorithm("ImprovedDE"),
            problem=make_problem("Rastrigin_2D"),
        ),
    ])

    with pytest.raises(
        ValueError,
        match="Inconsistent problem configuration",
    ):
        ComparisonBuilder.build(aggregation)


def test_non_finite_fitness_is_rejected():
    aggregation = make_aggregation([
        make_record(
            mean_fitness=float("nan"),
        )
    ])

    with pytest.raises(ValueError, match="finite"):
        ComparisonBuilder.build(aggregation)


def test_input_aggregation_is_not_modified():
    aggregation = make_aggregation([
        make_record(),
    ])

    original = copy.deepcopy(aggregation)

    ComparisonBuilder.build(aggregation)

    assert aggregation == original


def test_none_experiment_id_is_supported():
    aggregation = make_aggregation([
        make_record(
            experiment_ids=[None],
            experiment_quality=[
                make_quality(
                    experiment_id=None,
                    audit_status="complete",
                )
            ],
        )
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["fitness_matrix"]["problem_1"]["algorithm_A"] == 1.0
    assert result["summary"]["complete_problem_count"] == 1
    assert result["complete_matrix"]["problem_1"]["algorithm_A"] == 1.0



def test_algorithm_subset_excludes_unrelated_problems():
    aggregation = make_aggregation([
        make_record(
            algorithm_id="algorithm_A",
            problem_id="problem_1",
            mean_fitness=1.0,
        ),
        make_record(
            algorithm_id="algorithm_B",
            problem_id="problem_2",
            algorithm=make_algorithm("ImprovedDE"),
            problem=make_problem("Rastrigin_2D"),
            mean_fitness=2.0,
        ),
    ])

    result = ComparisonBuilder.build(
        aggregation,
        algorithm_ids=["algorithm_A"],
    )

    assert list(result["problems"]) == ["problem_1"]

    assert result["fitness_matrix"] == {
        "problem_1": {
            "algorithm_A": 1.0,
        }
    }

    assert result["summary"]["problem_count"] == 1
    assert result["summary"]["complete_problem_count"] == 1


def make_protocol(
    max_fe=100,
    termination_policy="mealpy_native",
    seed_policy="per_trial",
    seed_control="mealpy_optimizer",
    rng_policy="algorithm_dependent",
    verification="verified",
    epoch_limit=10,
):
    return {
        "budget": {
            "type": "function_evaluations",
            "max_fe": max_fe,
            "termination_policy": termination_policy,
        },
        "reproducibility": {
            "seed_policy": seed_policy,
            "seed_control": seed_control,
            "rng_policy": rng_policy,
            "verification": verification,
        },
        "epoch_limit": epoch_limit,
    }


def make_protocol_record(
    algorithm_id,
    problem_id="problem_1",
    protocol=None,
    seeds=None,
    algorithm=None,
):
    record = make_record(
        algorithm_id=algorithm_id,
        problem_id=problem_id,
        algorithm=algorithm or make_algorithm(
            name=algorithm_id
        ),
    )

    record["protocol"] = (
        copy.deepcopy(protocol)
        if protocol is not None
        else None
    )

    record["seeds"] = (
        list(seeds)
        if seeds is not None
        else None
    )

    return record


def test_matching_protocols_and_seeds_are_eligible():
    protocol = make_protocol()

    aggregation = make_aggregation([
        make_protocol_record(
            "algorithm_A",
            protocol=protocol,
            seeds=[1, 2, 3],
        ),
        make_protocol_record(
            "algorithm_B",
            protocol=protocol,
            seeds=[1, 2, 3],
        ),
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["summary"]["complete_problem_count"] == 1
    assert result["problem_eligibility"][0]["protocol_mismatch"] is False
    assert result["problem_eligibility"][0]["seed_mismatch"] is False


def test_different_budgets_exclude_problem_from_complete_matrix():
    aggregation = make_aggregation([
        make_protocol_record(
            "algorithm_A",
            protocol=make_protocol(max_fe=100),
            seeds=[1, 2, 3],
        ),
        make_protocol_record(
            "algorithm_B",
            protocol=make_protocol(max_fe=200),
            seeds=[1, 2, 3],
        ),
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["fitness_matrix"]["problem_1"]["algorithm_A"] == 1.0
    assert result["complete_matrix"] == {}

    eligibility = result["problem_eligibility"][0]

    assert eligibility["protocol_mismatch"] is True
    assert any(
        "incompatible" in reason
        for reason in eligibility["reasons"]
    )


def test_different_reproducibility_policies_are_incompatible():
    aggregation = make_aggregation([
        make_protocol_record(
            "algorithm_A",
            protocol=make_protocol(
                rng_policy="algorithm_dependent"
            ),
            seeds=[1, 2, 3],
        ),
        make_protocol_record(
            "algorithm_B",
            protocol=make_protocol(
                rng_policy="shared"
            ),
            seeds=[1, 2, 3],
        ),
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["complete_matrix"] == {}
    assert result["problem_eligibility"][0]["protocol_mismatch"] is True


def test_different_epoch_limits_are_incompatible():
    aggregation = make_aggregation([
        make_protocol_record(
            "algorithm_A",
            protocol=make_protocol(epoch_limit=10),
            seeds=[1, 2, 3],
        ),
        make_protocol_record(
            "algorithm_B",
            protocol=make_protocol(epoch_limit=20),
            seeds=[1, 2, 3],
        ),
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["complete_matrix"] == {}
    assert result["problem_eligibility"][0]["protocol_mismatch"] is True


def test_different_seed_sets_exclude_problem_from_complete_matrix():
    protocol = make_protocol()

    aggregation = make_aggregation([
        make_protocol_record(
            "algorithm_A",
            protocol=protocol,
            seeds=[1, 2, 3],
        ),
        make_protocol_record(
            "algorithm_B",
            protocol=protocol,
            seeds=[1, 2, 4],
        ),
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["complete_matrix"] == {}
    assert result["problem_eligibility"][0]["seed_mismatch"] is True


def test_missing_protocol_in_one_algorithm_is_incompatible():
    protocol = make_protocol()

    aggregation = make_aggregation([
        make_protocol_record(
            "algorithm_A",
            protocol=protocol,
            seeds=[1, 2, 3],
        ),
        make_protocol_record(
            "algorithm_B",
            protocol=None,
            seeds=[1, 2, 3],
        ),
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["complete_matrix"] == {}
    assert result["problem_eligibility"][0]["protocol_mismatch"] is True


def test_legacy_records_without_protocol_remain_compatible():
    aggregation = make_aggregation([
        make_record(
            algorithm_id="algorithm_A",
        ),
        make_record(
            algorithm_id="algorithm_B",
            algorithm=make_algorithm("ImprovedDE"),
        ),
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["summary"]["complete_problem_count"] == 1
    assert result["complete_matrix"]["problem_1"] == {
        "algorithm_A": 1.0,
        "algorithm_B": 1.0,
    }


def test_execution_mode_does_not_affect_fitness_protocol():
    protocol_a = make_protocol()
    protocol_b = make_protocol()

    # Execution mode and n_jobs are intentionally not part
    # of the fitness-comparison protocol.
    aggregation = make_aggregation([
        make_protocol_record(
            "algorithm_A",
            protocol=protocol_a,
            seeds=[1, 2, 3],
        ),
        make_protocol_record(
            "algorithm_B",
            protocol=protocol_b,
            seeds=[1, 2, 3],
        ),
    ])

    result = ComparisonBuilder.build(aggregation)

    assert result["summary"]["complete_problem_count"] == 1


@pytest.mark.parametrize(
    "seeds",
    [
        [1, 2, -1],
        [1, 2, 2],
        [1, True, 3],
        "1,2,3",
    ],
)
def test_invalid_seed_sets_are_rejected(seeds):
    aggregation = make_aggregation([
        make_protocol_record(
            "algorithm_A",
            protocol=make_protocol(),
            seeds=seeds,
        ),
    ])

    with pytest.raises(ValueError, match="record.seeds"):
        ComparisonBuilder.build(aggregation)
