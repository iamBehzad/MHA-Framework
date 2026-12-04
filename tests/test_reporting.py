import pytest

from mha.reporting import ConvergenceAnalyzer


CAMPAIGN_ID = "campaign_convergence"


def make_metadata(
    *,
    algorithm_name="AlgorithmA",
    problem_name="Sphere",
    minmax="min",
):
    return {
        "algorithm": {
            "name": algorithm_name,
            "module": "tests.synthetic",
            "class": algorithm_name,
            "package": {"name": "mealpy", "version": "3.0.3"},
            "parameters": {"epoch": 10, "pop_size": 5},
            "source": None,
        },
        "problem": {
            "name": problem_name,
            "category": "benchmark",
            "objective": "sphere",
            "minmax": minmax,
            "dimension": 2,
            "bounds": {"lower": -5.0, "upper": 5.0},
            "metadata": {},
        },
    }


def make_trial(
    seed,
    curve,
    *,
    status="success",
    algorithm_name="AlgorithmA",
    problem_name="Sphere",
    minmax="min",
):
    return {
        "identity": {
            "experiment_id": f"exp_{algorithm_name}_{problem_name}",
            "trial_id": f"trial_{seed}",
            "seed": seed,
        },
        "configuration": {"minmax": minmax},
        "execution": {"status": status},
        "convergence": [
            {"fe": fe, "best_fitness": fitness}
            for fe, fitness in curve
        ],
    }


def make_experiment(
    experiment_id,
    trials,
    *,
    audit_complete=True,
    load_errors=None,
    algorithm_name="AlgorithmA",
    problem_name="Sphere",
    minmax="min",
):
    return {
        "experiment_id": experiment_id,
        "metadata": make_metadata(
            algorithm_name=algorithm_name,
            problem_name=problem_name,
            minmax=minmax,
        ),
        "audit": {"is_complete": audit_complete},
        "load_errors": load_errors or [],
        "trials": trials,
    }


def make_campaign(experiments):
    return {
        "campaign_id": CAMPAIGN_ID,
        "experiments": experiments,
    }


def test_aggregates_successful_trials_on_common_fe_support():
    campaign = make_campaign([
        make_experiment(
            "exp_1",
            [
                make_trial(1, [(1, 10.0), (2, 8.0), (3, 7.0), (4, 6.0)]),
                make_trial(2, [(1, 12.0), (2, 9.0), (3, 8.0)]),
            ],
        )
    ])

    result = ConvergenceAnalyzer.analyze_campaign(campaign)

    assert result["summary"]["group_count"] == 1
    assert result["summary"]["included_trial_count"] == 2

    record = result["records"][0]
    assert record["common_max_fe"] == 3
    assert [point["fe"] for point in record["summary"]] == [1, 2, 3]

    final = record["summary"][-1]
    assert final["trial_count"] == 2
    assert final["mean"] == pytest.approx(7.5)
    assert final["median"] == pytest.approx(7.5)
    assert final["standard_deviation"] == pytest.approx(0.70710678118)
    assert final["minimum"] == 7.0
    assert final["maximum"] == 8.0
    assert final["q1"] == pytest.approx(7.25)
    assert final["q3"] == pytest.approx(7.75)
    assert final["iqr"] == pytest.approx(0.5)


def test_does_not_extrapolate_beyond_earliest_trial_termination():
    campaign = make_campaign([
        make_experiment(
            "exp_1",
            [
                make_trial(1, [(1, 5.0), (2, 4.0), (3, 3.0), (4, 2.0)]),
                make_trial(2, [(1, 6.0), (2, 5.0)]),
            ],
        )
    ])

    record = ConvergenceAnalyzer.analyze_campaign(campaign)["records"][0]

    assert record["common_max_fe"] == 2
    assert len(record["summary"]) == 2
    assert len(record["trials"][0]["curve"]) == 4
    assert len(record["trials"][1]["curve"]) == 2


def test_includes_valid_trials_from_incomplete_experiments():
    campaign = make_campaign([
        make_experiment(
            "complete",
            [
                make_trial(1, [(1, 4.0), (2, 3.0)]),
                make_trial(2, [(1, 9.0)], status="failed"),
            ],
        ),
        make_experiment(
            "incomplete",
            [make_trial(3, [(1, 100.0), (2, 90.0)])],
            audit_complete=False,
            load_errors=["One other expected Trial could not be loaded."],
        ),
    ])

    result = ConvergenceAnalyzer.analyze_campaign(campaign)

    assert result["summary"]["included_trial_count"] == 2
    assert result["summary"]["excluded_record_count"] == 1
    assert len(result["records"]) == 1
    assert result["records"][0]["trial_count"] == 2
    assert result["records"][0]["summary"][0]["standard_deviation"] is not None


def test_keeps_maximization_fitness_in_original_orientation():
    campaign = make_campaign([
        make_experiment(
            "maximize",
            [
                make_trial(1, [(1, 1.0), (2, 3.0)], minmax="max"),
                make_trial(2, [(1, 2.0), (2, 4.0)], minmax="max"),
            ],
            minmax="max",
        )
    ])

    record = ConvergenceAnalyzer.analyze_campaign(campaign)["records"][0]

    assert record["minmax"] == "max"
    assert record["summary"][1]["mean"] == pytest.approx(3.5)
    assert record["summary"][1]["minimum"] == 3.0
    assert record["summary"][1]["maximum"] == 4.0


def test_separates_algorithm_problem_groups():
    campaign = make_campaign([
        make_experiment(
            "algorithm_a",
            [make_trial(1, [(1, 5.0), (2, 4.0)])],
        ),
        make_experiment(
            "algorithm_b",
            [make_trial(
                2,
                [(1, 6.0), (2, 3.0)],
                algorithm_name="AlgorithmB",
            )],
            algorithm_name="AlgorithmB",
        ),
        make_experiment(
            "problem_other",
            [make_trial(
                3,
                [(1, 8.0), (2, 7.0)],
                problem_name="Rastrigin",
            )],
            problem_name="Rastrigin",
        ),
    ])

    result = ConvergenceAnalyzer.analyze_campaign(campaign)

    assert result["summary"]["group_count"] == 3
    assert result["summary"]["included_trial_count"] == 3


def test_rejects_malformed_convergence_curve_without_aborting_campaign():
    campaign = make_campaign([
        make_experiment(
            "mixed",
            [
                make_trial(1, [(1, 5.0), (2, 4.0)]),
                make_trial(2, [(1, 6.0), (1, 5.0)]),
            ],
        )
    ])

    result = ConvergenceAnalyzer.analyze_campaign(campaign)

    assert result["summary"]["included_trial_count"] == 1
    assert result["summary"]["excluded_record_count"] == 1
    assert result["records"][0]["trial_count"] == 1


def test_rejects_convergence_curve_with_missing_fe_values():
    campaign = make_campaign([
        make_experiment(
            "missing_fe",
            [make_trial(1, [(1, 5.0), (3, 4.0)])],
        )
    ])

    result = ConvergenceAnalyzer.analyze_campaign(campaign)

    assert result["summary"]["included_trial_count"] == 0
    assert result["summary"]["excluded_record_count"] == 1
    assert result["records"] == []


def test_rejects_convergence_curve_that_does_not_start_at_one():
    campaign = make_campaign([
        make_experiment(
            "invalid_start",
            [make_trial(1, [(2, 5.0), (3, 4.0)])],
        )
    ])

    result = ConvergenceAnalyzer.analyze_campaign(campaign)

    assert result["summary"]["included_trial_count"] == 0
    assert result["summary"]["excluded_record_count"] == 1
    assert result["records"] == []


def test_rejects_protocol_mismatch_within_algorithm_problem_group():
    first = make_experiment(
        "protocol_a",
        [make_trial(1, [(1, 5.0), (2, 4.0)])],
    )
    second = make_experiment(
        "protocol_b",
        [make_trial(2, [(1, 6.0), (2, 3.0)])],
    )
    first["metadata"]["budget"] = {
        "type": "function_evaluations",
        "max_fe": 100,
        "termination_policy": "mealpy_native",
    }
    second["metadata"]["budget"] = {
        "type": "function_evaluations",
        "max_fe": 200,
        "termination_policy": "mealpy_native",
    }

    result = ConvergenceAnalyzer.analyze_campaign(
        make_campaign([first, second])
    )

    assert result["summary"]["group_count"] == 1
    assert result["summary"]["included_trial_count"] == 1
    assert result["summary"]["excluded_record_count"] == 1
    assert "protocol mismatch" in result["exclusions"][0]["reason"]


@pytest.mark.parametrize("campaign", [None, [], {}])
def test_validates_campaign_input(campaign):
    with pytest.raises((TypeError, ValueError)):
        ConvergenceAnalyzer.analyze_campaign(campaign)



def make_fitness_trial(seed, fitness, *, status="success", algorithm_name="AlgorithmA"):
    return {
        "identity": {
            "experiment_id": f"exp_{algorithm_name}",
            "trial_id": f"trial_{seed}",
            "seed": seed,
        },
        "execution": {"status": status},
        "optimization": {"best_fitness": fitness} if status == "success" else None,
    }


def test_extracts_raw_successful_trial_fitness_values():
    from mha.reporting import TrialFitnessAnalyzer

    campaign = make_campaign([
        make_experiment(
            "algorithm_a",
            [
                make_fitness_trial(1, 1.0),
                make_fitness_trial(2, 2.0),
                make_fitness_trial(3, None, status="failed"),
            ],
        ),
        make_experiment(
            "algorithm_b",
            [
                make_fitness_trial(4, 3.0, algorithm_name="AlgorithmB"),
                make_fitness_trial(5, 5.0, algorithm_name="AlgorithmB"),
            ],
            algorithm_name="AlgorithmB",
            audit_complete=False,
            load_errors=["An unrelated expected Trial could not be loaded."],
        ),
    ])

    result = TrialFitnessAnalyzer.analyze_campaign(campaign)

    assert result["summary"]["algorithm_count"] == 2
    assert result["summary"]["problem_count"] == 1
    assert result["summary"]["included_trial_count"] == 4
    assert result["summary"]["excluded_record_count"] == 1

    by_name = {
        record["algorithm"]["name"]: record
        for record in result["records"]
    }
    assert by_name["AlgorithmA"]["values"] == [1.0, 2.0]
    assert by_name["AlgorithmB"]["values"] == [3.0, 5.0]
    assert by_name["AlgorithmB"]["trial_count"] == 2


def test_excludes_protocol_mismatch_from_trial_fitness_groups():
    from mha.reporting import TrialFitnessAnalyzer

    first = make_experiment(
        "protocol_a",
        [make_fitness_trial(1, 5.0)],
    )
    second = make_experiment(
        "protocol_b",
        [make_fitness_trial(2, 6.0)],
    )
    first["metadata"]["budget"] = {
        "type": "function_evaluations",
        "max_fe": 100,
        "termination_policy": "mealpy_native",
    }
    second["metadata"]["budget"] = {
        "type": "function_evaluations",
        "max_fe": 200,
        "termination_policy": "mealpy_native",
    }

    result = TrialFitnessAnalyzer.analyze_campaign(
        make_campaign([first, second])
    )

    assert result["summary"]["included_trial_count"] == 1
    assert result["summary"]["excluded_record_count"] == 1
    assert "protocol mismatch" in result["exclusions"][0]["reason"]


@pytest.mark.parametrize("campaign", [None, [], {}])
def test_trial_fitness_analyzer_validates_campaign(campaign):
    from mha.reporting import TrialFitnessAnalyzer

    with pytest.raises((TypeError, ValueError)):
        TrialFitnessAnalyzer.analyze_campaign(campaign)
