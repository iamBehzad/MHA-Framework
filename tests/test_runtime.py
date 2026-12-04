import math

import pytest

from mha.runtime import RuntimeAnalyzer


CAMPAIGN_ID = "campaign_runtime"


def make_metadata(
    *,
    algorithm_name="AlgorithmA",
    problem_name="Sphere",
    execution_mode="sequential",
    max_fe=100,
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
            "minmax": "min",
            "dimension": 2,
            "bounds": {"lower": -5.0, "upper": 5.0},
            "metadata": {},
        },
        "budget": {
            "type": "function_evaluations",
            "max_fe": max_fe,
            "termination_policy": "mealpy_native",
        },
        "execution": {"mode": execution_mode},
    }


def make_trial(seed, runtime, *, status="success", algorithm_name="AlgorithmA"):
    return {
        "identity": {
            "experiment_id": f"exp_{algorithm_name}",
            "trial_id": f"trial_{seed}",
            "seed": seed,
        },
        "execution": {
            "status": status,
            "runtime": runtime,
        },
    }


def make_experiment(
    experiment_id,
    trials,
    *,
    algorithm_name="AlgorithmA",
    problem_name="Sphere",
    execution_mode="sequential",
    max_fe=100,
    audit_complete=True,
):
    return {
        "experiment_id": experiment_id,
        "metadata": make_metadata(
            algorithm_name=algorithm_name,
            problem_name=problem_name,
            execution_mode=execution_mode,
            max_fe=max_fe,
        ),
        "audit": {"is_complete": audit_complete},
        "load_errors": [],
        "trials": trials,
    }


def make_campaign(experiments):
    return {
        "campaign_id": CAMPAIGN_ID,
        "experiments": experiments,
    }


def test_summarizes_successful_trial_runtime_distribution():
    campaign = make_campaign([
        make_experiment(
            "exp_a",
            [
                make_trial(1, 1.0),
                make_trial(2, 2.0),
                make_trial(3, 3.0),
                make_trial(4, 4.0),
            ],
        )
    ])

    result = RuntimeAnalyzer.analyze_campaign(campaign)

    assert result["summary"]["group_count"] == 1
    assert result["summary"]["included_trial_count"] == 4
    record = result["records"][0]
    assert record["values"] == [1.0, 2.0, 3.0, 4.0]
    assert record["statistics"]["minimum"] == pytest.approx(1.0)
    assert record["statistics"]["q1"] == pytest.approx(1.75)
    assert record["statistics"]["median"] == pytest.approx(2.5)
    assert record["statistics"]["q3"] == pytest.approx(3.25)
    assert record["statistics"]["maximum"] == pytest.approx(4.0)
    assert record["statistics"]["mean"] == pytest.approx(2.5)
    assert record["statistics"]["iqr"] == pytest.approx(1.5)


def test_excludes_failed_trials_and_invalid_runtime_values():
    campaign = make_campaign([
        make_experiment(
            "mixed",
            [
                make_trial(1, 1.5),
                make_trial(2, 100.0, status="failed"),
                make_trial(3, float("nan")),
                make_trial(4, -1.0),
                make_trial(5, True),
                make_trial(6, None),
            ],
        )
    ])

    result = RuntimeAnalyzer.analyze_campaign(campaign)

    assert result["summary"]["included_trial_count"] == 1
    assert result["summary"]["excluded_record_count"] == 5
    assert result["records"][0]["values"] == [1.5]
    assert result["records"][0]["statistics"]["standard_deviation"] is None
    assert all("reason" in item for item in result["exclusions"])


def test_includes_valid_trials_from_incomplete_experiments():
    campaign = make_campaign([
        make_experiment(
            "incomplete",
            [make_trial(1, 2.5), make_trial(2, 3.5)],
            audit_complete=False,
        )
    ])

    result = RuntimeAnalyzer.analyze_campaign(campaign)

    assert result["summary"]["included_trial_count"] == 2
    assert result["summary"]["excluded_record_count"] == 0
    assert result["records"][0]["values"] == [2.5, 3.5]


def test_keeps_execution_modes_separate():
    campaign = make_campaign([
        make_experiment(
            "sequential",
            [make_trial(1, 1.0)],
            execution_mode="sequential",
        ),
        make_experiment(
            "parallel",
            [make_trial(2, 0.5)],
            execution_mode="parallel",
        ),
    ])

    result = RuntimeAnalyzer.analyze_campaign(campaign)

    assert result["summary"]["group_count"] == 2
    assert result["summary"]["execution_mode_count"] == 2
    assert {
        item["execution_mode"] for item in result["records"]
    } == {"sequential", "parallel"}


def test_keeps_different_experiment_protocols_separate():
    campaign = make_campaign([
        make_experiment(
            "budget_100",
            [make_trial(1, 1.0)],
            max_fe=100,
        ),
        make_experiment(
            "budget_200",
            [make_trial(2, 2.0)],
            max_fe=200,
        ),
    ])

    result = RuntimeAnalyzer.analyze_campaign(campaign)

    assert result["summary"]["group_count"] == 2
    assert len({
        item["protocol_id"] for item in result["records"]
    }) == 2


def test_separates_algorithm_and_problem_groups():
    campaign = make_campaign([
        make_experiment(
            "algorithm_a",
            [make_trial(1, 1.0)],
        ),
        make_experiment(
            "algorithm_b",
            [make_trial(2, 2.0, algorithm_name="AlgorithmB")],
            algorithm_name="AlgorithmB",
        ),
        make_experiment(
            "problem_other",
            [make_trial(3, 3.0)],
            problem_name="Rastrigin",
        ),
    ])

    result = RuntimeAnalyzer.analyze_campaign(campaign)

    assert result["summary"]["algorithm_count"] == 2
    assert result["summary"]["problem_count"] == 2
    assert result["summary"]["included_trial_count"] == 3


@pytest.mark.parametrize("campaign", [None, [], {}])
def test_validates_campaign_input(campaign):
    with pytest.raises((TypeError, ValueError)):
        RuntimeAnalyzer.analyze_campaign(campaign)


def test_rejects_invalid_execution_mode_metadata_without_aborting_campaign():
    experiment = make_experiment(
        "invalid_mode",
        [make_trial(1, 1.0)],
    )
    experiment["metadata"]["execution"]["mode"] = ""

    result = RuntimeAnalyzer.analyze_campaign(make_campaign([experiment]))

    assert result["records"] == []
    assert result["summary"]["excluded_record_count"] == 1
    assert "execution.mode" in result["exclusions"][0]["reason"]
