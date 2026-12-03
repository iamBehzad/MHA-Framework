
import copy

import pytest

from mha.statistics import StatisticalAnalyzer


def make_comparison(
    complete_matrix=None,
    problems=None,
    algorithms=None,
    eligibility=None,
):
    if algorithms is None:
        algorithms = {
            "algorithm_A": {
                "name": "Algorithm A",
            },
            "algorithm_B": {
                "name": "Algorithm B",
            },
            "algorithm_C": {
                "name": "Algorithm C",
            },
        }

    if problems is None:
        problems = {
            "problem_1": {
                "name": "Sphere",
                "minmax": "min",
            },
        }

    if complete_matrix is None:
        complete_matrix = {
            "problem_1": {
                "algorithm_A": 10.0,
                "algorithm_B": 20.0,
                "algorithm_C": 30.0,
            },
        }

    if eligibility is None:
        eligibility = [
            {
                "problem_id": problem_id,
                "is_complete": True,
            }
            for problem_id in complete_matrix
        ]

    return {
        "campaign_id": "campaign_001",
        "statistic": "mean_fitness",
        "algorithms": algorithms,
        "problems": problems,
        "fitness_matrix": {},
        "complete_matrix": complete_matrix,
        "problem_eligibility": eligibility,
        "summary": {},
    }


def test_prepare_builds_direction_aware_ranks():
    comparison = make_comparison(
        complete_matrix={
            "problem_min": {
                "algorithm_A": 10.0,
                "algorithm_B": 20.0,
                "algorithm_C": 30.0,
            },
            "problem_max": {
                "algorithm_A": 0.9,
                "algorithm_B": 0.7,
                "algorithm_C": 0.8,
            },
        },
        problems={
            "problem_min": {
                "name": "Sphere",
                "minmax": "min",
            },
            "problem_max": {
                "name": "Accuracy",
                "minmax": "max",
            },
        },
    )

    result = StatisticalAnalyzer.prepare(comparison)

    assert result["rank_matrix"] == [
        [1.0, 3.0, 2.0],
        [1.0, 2.0, 3.0],
    ]

    assert result["oriented_fitness_matrix"] == [
        [-0.9, -0.7, -0.8],
        [10.0, 20.0, 30.0],
    ]


def test_prepare_preserves_original_fitness_values():
    comparison = make_comparison(
        complete_matrix={
            "problem_1": {
                "algorithm_A": 0.9,
                "algorithm_B": 0.7,
                "algorithm_C": 0.8,
            },
        },
        problems={
            "problem_1": {
                "name": "Accuracy",
                "minmax": "max",
            },
        },
    )

    result = StatisticalAnalyzer.prepare(comparison)

    assert result["fitness_matrix"] == [
        [0.9, 0.7, 0.8]
    ]

    assert result["oriented_fitness_matrix"] == [
        [-0.9, -0.7, -0.8]
    ]


def test_equal_fitness_values_receive_average_ranks():
    comparison = make_comparison(
        complete_matrix={
            "problem_1": {
                "algorithm_A": 10.0,
                "algorithm_B": 10.0,
                "algorithm_C": 30.0,
            },
        },
    )

    result = StatisticalAnalyzer.prepare(comparison)

    assert result["rank_matrix"] == [
        [1.5, 1.5, 3.0]
    ]


def test_only_complete_matrix_is_used():
    comparison = make_comparison(
        complete_matrix={
            "problem_1": {
                "algorithm_A": 1.0,
                "algorithm_B": 2.0,
                "algorithm_C": 3.0,
            },
        },
    )

    comparison["fitness_matrix"] = {
        "problem_1": {
            "algorithm_A": 1.0,
            "algorithm_B": 2.0,
            "algorithm_C": 3.0,
        },
        "incomplete_problem": {
            "algorithm_A": 100.0,
            "algorithm_B": None,
            "algorithm_C": 300.0,
        },
    }

    result = StatisticalAnalyzer.prepare(comparison)

    assert result["problem_ids"] == ["problem_1"]
    assert result["summary"]["complete_problem_count"] == 1


def test_empty_complete_matrix_returns_empty_prepared_matrices():
    comparison = make_comparison(
        complete_matrix={},
        eligibility=[],
    )

    result = StatisticalAnalyzer.prepare(comparison)

    assert result["problem_ids"] == []
    assert result["fitness_matrix"] == []
    assert result["oriented_fitness_matrix"] == []
    assert result["rank_matrix"] == []

    assert result["summary"]["algorithm_count"] == 3
    assert result["summary"]["complete_problem_count"] == 0


def test_missing_algorithm_value_is_rejected():
    comparison = make_comparison(
        complete_matrix={
            "problem_1": {
                "algorithm_A": 1.0,
                "algorithm_B": 2.0,
            },
        },
    )

    with pytest.raises(
        ValueError,
        match="exactly the selected algorithm IDs",
    ):
        StatisticalAnalyzer.prepare(comparison)


def test_problem_not_marked_complete_is_rejected():
    comparison = make_comparison(
        eligibility=[
            {
                "problem_id": "problem_1",
                "is_complete": False,
            }
        ],
    )

    with pytest.raises(
        ValueError,
        match="not marked complete",
    ):
        StatisticalAnalyzer.prepare(comparison)


@pytest.mark.parametrize(
    "invalid_value",
    [
        None,
        True,
        float("nan"),
        float("inf"),
        float("-inf"),
        "1.5",
    ],
)
def test_invalid_fitness_values_are_rejected(invalid_value):
    comparison = make_comparison(
        complete_matrix={
            "problem_1": {
                "algorithm_A": invalid_value,
                "algorithm_B": 2.0,
                "algorithm_C": 3.0,
            },
        },
    )

    with pytest.raises(ValueError, match="finite"):
        StatisticalAnalyzer.prepare(comparison)


def test_invalid_problem_direction_is_rejected():
    comparison = make_comparison(
        problems={
            "problem_1": {
                "name": "Sphere",
                "minmax": "maximize",
            },
        },
    )

    with pytest.raises(ValueError, match="minmax"):
        StatisticalAnalyzer.prepare(comparison)


def test_input_comparison_is_not_modified():
    comparison = make_comparison()
    original = copy.deepcopy(comparison)

    StatisticalAnalyzer.prepare(comparison)

    assert comparison == original


def test_algorithm_and_problem_order_is_deterministic():
    comparison = make_comparison(
        algorithms={
            "algorithm_C": {"name": "C"},
            "algorithm_A": {"name": "A"},
            "algorithm_B": {"name": "B"},
        },
        problems={
            "problem_2": {
                "name": "Rastrigin",
                "minmax": "min",
            },
            "problem_1": {
                "name": "Sphere",
                "minmax": "min",
            },
        },
        complete_matrix={
            "problem_2": {
                "algorithm_C": 30.0,
                "algorithm_A": 10.0,
                "algorithm_B": 20.0,
            },
            "problem_1": {
                "algorithm_C": 3.0,
                "algorithm_A": 1.0,
                "algorithm_B": 2.0,
            },
        },
    )

    result = StatisticalAnalyzer.prepare(comparison)

    assert result["algorithm_ids"] == [
        "algorithm_A",
        "algorithm_B",
        "algorithm_C",
    ]

    assert result["problem_ids"] == [
        "problem_1",
        "problem_2",
    ]

    assert result["fitness_matrix"] == [
        [1.0, 2.0, 3.0],
        [10.0, 20.0, 30.0],
    ]
