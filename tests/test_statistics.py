
import copy
from unittest import result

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


def make_prepared_for_friedman(
    rank_matrix=None,
    algorithm_ids=None,
    problem_ids=None,
):
    if algorithm_ids is None:
        algorithm_ids = [
            "algorithm_A",
            "algorithm_B",
            "algorithm_C",
        ]

    if problem_ids is None:
        problem_ids = [
            "problem_1",
            "problem_2",
            "problem_3",
        ]

    if rank_matrix is None:
        rank_matrix = [
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
        ]

    return {
        "algorithm_ids": algorithm_ids,
        "problem_ids": problem_ids,
        "rank_matrix": rank_matrix,
    }


def test_friedman_returns_expected_results():
    prepared = make_prepared_for_friedman()

    result = StatisticalAnalyzer.friedman(prepared)

    assert result["test"] == "friedman"
    assert result["status"] == "available"

    assert result["statistic"] == pytest.approx(6.0)
    assert result["p_value"] == pytest.approx(  0.049787, abs=1e-7)
    assert result["degrees_of_freedom"] == 2

    assert result["kendall_w"] == pytest.approx(1.0)
    assert result["significant"] is True


def test_friedman_respects_custom_alpha():
    prepared = make_prepared_for_friedman()

    result = StatisticalAnalyzer.friedman(
        prepared,
        alpha=0.01,
    )

    assert result["alpha"] == 0.01
    assert result["significant"] is False


def test_friedman_requires_at_least_three_algorithms():
    prepared = make_prepared_for_friedman(
        algorithm_ids=[
            "algorithm_A",
            "algorithm_B",
        ],
        rank_matrix=[
            [1.0, 2.0],
            [1.0, 2.0],
            [1.0, 2.0],
        ],
    )

    result = StatisticalAnalyzer.friedman(prepared)

    assert result["status"] == "not_available"
    assert "three algorithms" in result["reason"]
    assert result["statistic"] is None
    assert result["p_value"] is None


def test_friedman_requires_at_least_three_problems():
    prepared = make_prepared_for_friedman(
        problem_ids=[
            "problem_1",
            "problem_2",
        ],
        rank_matrix=[
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
        ],
    )

    result = StatisticalAnalyzer.friedman(prepared)

    assert result["status"] == "not_available"
    assert "three complete problems" in result["reason"]


def test_friedman_handles_identical_ranks():
    prepared = make_prepared_for_friedman(
        rank_matrix=[
            [2.0, 2.0, 2.0],
            [2.0, 2.0, 2.0],
            [2.0, 2.0, 2.0],
        ],
    )

    result = StatisticalAnalyzer.friedman(prepared)

    assert result["status"] == "not_available"
    assert "No rank variation" in result["reason"]
    assert result["statistic"] is None
    assert result["p_value"] is None


def test_friedman_rejects_invalid_alpha():
    prepared = make_prepared_for_friedman()

    for alpha in (0, 1, -0.1, 1.1, float("nan"), True):
        with pytest.raises(ValueError, match="alpha"):
            StatisticalAnalyzer.friedman(
                prepared,
                alpha=alpha,
            )


def test_friedman_rejects_invalid_rank_matrix_shape():
    prepared = make_prepared_for_friedman(
        rank_matrix=[
            [1.0, 2.0],
            [1.0, 2.0],
            [1.0, 2.0],
        ],
    )

    with pytest.raises(
        ValueError,
        match="exactly one rank per algorithm",
    ):
        StatisticalAnalyzer.friedman(prepared)


def test_friedman_rejects_non_finite_ranks():
    prepared = make_prepared_for_friedman(
        rank_matrix=[
            [1.0, 2.0, 3.0],
            [1.0, float("nan"), 3.0],
            [1.0, 2.0, 3.0],
        ],
    )

    with pytest.raises(
        ValueError,
        match="finite values",
    ):
        StatisticalAnalyzer.friedman(prepared)


def test_friedman_result_is_json_serializable():
    import json

    prepared = make_prepared_for_friedman()

    result = StatisticalAnalyzer.friedman(prepared)

    serialized = json.dumps(result)

    assert isinstance(serialized, str)
    
    

# ----------------------------------------------------------------------
# Holm correction
# ----------------------------------------------------------------------

def test_holm_returns_correct_adjusted_p_values():
    result = StatisticalAnalyzer.holm(
        {
            "A_vs_B": 0.01,
            "A_vs_C": 0.04,
            "B_vs_C": 0.03,
        },
        alpha=0.05,
    )

    comparisons = result["comparisons"]

    assert comparisons["A_vs_B"]["adjusted_p_value"] == pytest.approx(0.03)
    assert comparisons["B_vs_C"]["adjusted_p_value"] == pytest.approx(0.06)
    assert comparisons["A_vs_C"]["adjusted_p_value"] == pytest.approx(0.06)

    assert comparisons["A_vs_B"]["reject_null"] is True
    assert comparisons["A_vs_C"]["reject_null"] is False
    assert comparisons["B_vs_C"]["reject_null"] is False


def test_holm_handles_empty_input():
    result = StatisticalAnalyzer.holm({})

    assert result["comparison_count"] == 0
    assert result["comparisons"] == {}


@pytest.mark.parametrize(
    "p_values",
    [
        {"A": -0.1},
        {"A": 1.1},
        {"A": float("nan")},
        {"A": float("inf")},
        {"A": True},
    ],
)
def test_holm_rejects_invalid_p_values(p_values):
    with pytest.raises(ValueError):
        StatisticalAnalyzer.holm(p_values)


def test_holm_rejects_invalid_alpha():
    for alpha in (0, 1, -0.1, 1.1, float("nan"), True):
        with pytest.raises(ValueError, match="alpha"):
            StatisticalAnalyzer.holm({"A": 0.01}, alpha=alpha)


# ----------------------------------------------------------------------
# Wilcoxon signed-rank
# ----------------------------------------------------------------------

def make_prepared_for_pairwise_tests(
    rank_matrix=None,
    algorithm_ids=None,
    problem_ids=None,
):
    if algorithm_ids is None:
        algorithm_ids = [
            "algorithm_A",
            "algorithm_B",
            "algorithm_C",
        ]

    if problem_ids is None:
        problem_ids = [
            "problem_1",
            "problem_2",
            "problem_3",
            "problem_4",
            "problem_5",
        ]

    if rank_matrix is None:
        rank_matrix = [
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
        ]

    return {
        "campaign_id": "campaign_001",
        "algorithm_ids": algorithm_ids,
        "problem_ids": problem_ids,
        "rank_matrix": rank_matrix,
    }


def test_wilcoxon_returns_pairwise_comparisons_and_holm():
    prepared = make_prepared_for_pairwise_tests()

    result = StatisticalAnalyzer.wilcoxon(prepared)

    assert result["status"] == "available"
    assert result["comparison_count"] == 3
    assert result["holm"]["method"] == "holm"

    comparison = result["comparisons"]["algorithm_A__vs__algorithm_B"]

    assert comparison["algorithm_a"] == "algorithm_A"
    assert comparison["algorithm_b"] == "algorithm_B"
    assert comparison["p_value"] == pytest.approx(0.0625)
    assert comparison["holm_adjusted_p_value"] is not None


def test_wilcoxon_identical_algorithms_return_p_value_one():
    prepared = make_prepared_for_pairwise_tests(
        rank_matrix=[
            [1.5, 1.5, 3.0],
            [2.0, 2.0, 1.0],
            [1.5, 1.5, 3.0],
            [3.0, 3.0, 1.0],
            [2.0, 2.0, 1.0],
        ],
    )

    result = StatisticalAnalyzer.wilcoxon(prepared)

    comparison = result["comparisons"]["algorithm_A__vs__algorithm_B"]

    assert comparison["status"] == "identical"
    assert comparison["statistic"] == 0.0
    assert comparison["p_value"] == 1.0


def test_wilcoxon_requires_two_problems():
    prepared = make_prepared_for_pairwise_tests(
        rank_matrix=[[1.0, 2.0, 3.0]],
        problem_ids=["problem_1"],
    )

    result = StatisticalAnalyzer.wilcoxon(prepared)

    assert result["status"] == "not_available"
    assert result["comparison_count"] == 0


def test_wilcoxon_rejects_invalid_zero_method():
    prepared = make_prepared_for_pairwise_tests()

    with pytest.raises(ValueError, match="zero_method"):
        StatisticalAnalyzer.wilcoxon(
            prepared,
            zero_method="invalid",
        )


# ----------------------------------------------------------------------
# Nemenyi post-hoc
# ----------------------------------------------------------------------

def test_nemenyi_returns_average_ranks_and_critical_difference():
    prepared = make_prepared_for_pairwise_tests()

    result = StatisticalAnalyzer.nemenyi(prepared)

    assert result["status"] == "available"
    assert result["average_ranks"] == {
        "algorithm_A": 1.0,
        "algorithm_B": 2.0,
        "algorithm_C": 3.0,
    }

    assert result["critical_difference"] > 0
    assert result["standard_error"] > 0
    assert result["q_critical"] > 0
    assert result["comparisons"]["algorithm_A__vs__algorithm_C"][
        "significant"
    ] is True


def test_nemenyi_can_require_significant_friedman():
    prepared = make_prepared_for_pairwise_tests()

    friedman_result = {
        "status": "available",
        "significant": False,
    }

    result = StatisticalAnalyzer.nemenyi(
        prepared,
        friedman_result=friedman_result,
        require_significant_friedman=True,
    )

    assert result["status"] == "not_available"
    assert result["critical_difference"] is None


def test_nemenyi_runs_after_significant_friedman():
    prepared = make_prepared_for_pairwise_tests()

    friedman_result = {
        "status": "available",
        "significant": True,
    }

    result = StatisticalAnalyzer.nemenyi(
        prepared,
        friedman_result=friedman_result,
        require_significant_friedman=True,
    )

    assert result["status"] == "available"


def test_nemenyi_rejects_missing_friedman_result_when_required():
    prepared = make_prepared_for_pairwise_tests()

    with pytest.raises(ValueError, match="friedman_result"):
        StatisticalAnalyzer.nemenyi(
            prepared,
            require_significant_friedman=True,
        )


# ----------------------------------------------------------------------
# Critical Difference Diagram
# ----------------------------------------------------------------------

def test_critical_difference_diagram_returns_plotting_data():
    prepared = make_prepared_for_pairwise_tests()

    result = StatisticalAnalyzer.critical_difference_diagram(
        prepared
    )

    assert result["status"] == "available"
    assert result["critical_difference"] > 0
    assert len(result["average_ranks"]) == 3
    assert result["axis"]["direction"] == "lower_is_better"

    assert result["average_ranks"][0]["algorithm_id"] == "algorithm_A"


def test_critical_difference_diagram_uses_supplied_nemenyi_result():
    prepared = make_prepared_for_pairwise_tests()

    nemenyi_result = StatisticalAnalyzer.nemenyi(prepared)

    result = StatisticalAnalyzer.critical_difference_diagram(
        prepared,
        nemenyi_result=nemenyi_result,
    )

    assert result["status"] == "available"
    assert result["critical_difference"] == (
        nemenyi_result["critical_difference"]
    )


# ----------------------------------------------------------------------
# Pairwise Win / Tie / Loss
# ----------------------------------------------------------------------

def test_pairwise_win_tie_loss_counts_are_correct():
    prepared = make_prepared_for_pairwise_tests(
        rank_matrix=[
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [2.0, 1.0, 3.0],
            [1.0, 1.0, 3.0],
            [3.0, 2.0, 1.0],
        ],
    )

    result = StatisticalAnalyzer.pairwise_win_tie_loss(prepared)

    pair = result["comparisons"]["algorithm_A__vs__algorithm_B"]

    assert pair["algorithm_a_wins"] == 2
    assert pair["ties"] == 1
    assert pair["algorithm_b_wins"] == 2

    assert result["algorithm_summary"]["algorithm_A"]["wins"] == 5
    assert result["algorithm_summary"]["algorithm_A"]["ties"] == 2
    assert result["algorithm_summary"]["algorithm_A"]["losses"] == 3


def test_pairwise_win_tie_loss_rejects_negative_tolerance():
    prepared = make_prepared_for_pairwise_tests()

    with pytest.raises(ValueError, match="tolerance"):
        StatisticalAnalyzer.pairwise_win_tie_loss(
            prepared,
            tolerance=-1,
        )


# ----------------------------------------------------------------------
# Unified analysis
# ----------------------------------------------------------------------

def test_analyze_returns_complete_statistical_suite():
    prepared = make_prepared_for_pairwise_tests()

    result = StatisticalAnalyzer.analyze(
        prepared,
        require_significant_friedman=False,
    )

    assert result["friedman"] is not None
    assert result["wilcoxon"] is not None
    assert result["nemenyi"] is not None
    assert result["critical_difference_diagram"] is not None
    assert result["pairwise_win_tie_loss"] is not None


def test_analyze_can_disable_optional_tests():
    prepared = make_prepared_for_pairwise_tests()

    result = StatisticalAnalyzer.analyze(
        prepared,
        run_wilcoxon=False,
        run_nemenyi=False,
    )

    assert result["wilcoxon"] is None
    assert result["nemenyi"] is None
    assert result["critical_difference_diagram"] is None
    assert result["pairwise_win_tie_loss"] is not None


def test_statistical_results_are_json_serializable():
    import json

    prepared = make_prepared_for_pairwise_tests()

    result = StatisticalAnalyzer.analyze(
        prepared,
        require_significant_friedman=False,
    )

    serialized = json.dumps(result)

    assert isinstance(serialized, str)


# ----------------------------------------------------------------------
# Holm correction
# ----------------------------------------------------------------------

def test_holm_returns_correct_adjusted_p_values():
    result = StatisticalAnalyzer.holm(
        {
            "A_vs_B": 0.01,
            "A_vs_C": 0.04,
            "B_vs_C": 0.03,
        },
        alpha=0.05,
    )

    comparisons = result["comparisons"]

    assert comparisons["A_vs_B"]["adjusted_p_value"] == pytest.approx(0.03)
    assert comparisons["B_vs_C"]["adjusted_p_value"] == pytest.approx(0.06)
    assert comparisons["A_vs_C"]["adjusted_p_value"] == pytest.approx(0.06)

    assert comparisons["A_vs_B"]["reject_null"] is True
    assert comparisons["A_vs_C"]["reject_null"] is False
    assert comparisons["B_vs_C"]["reject_null"] is False


def test_holm_handles_empty_input():
    result = StatisticalAnalyzer.holm({})

    assert result["comparison_count"] == 0
    assert result["comparisons"] == {}


@pytest.mark.parametrize(
    "p_values",
    [
        {"A": -0.1},
        {"A": 1.1},
        {"A": float("nan")},
        {"A": float("inf")},
        {"A": True},
    ],
)
def test_holm_rejects_invalid_p_values(p_values):
    with pytest.raises(ValueError):
        StatisticalAnalyzer.holm(p_values)


def test_holm_rejects_invalid_alpha():
    for alpha in (0, 1, -0.1, 1.1, float("nan"), True):
        with pytest.raises(ValueError, match="alpha"):
            StatisticalAnalyzer.holm({"A": 0.01}, alpha=alpha)


# ----------------------------------------------------------------------
# Wilcoxon signed-rank
# ----------------------------------------------------------------------

def make_prepared_for_pairwise_tests(
    rank_matrix=None,
    algorithm_ids=None,
    problem_ids=None,
):
    if algorithm_ids is None:
        algorithm_ids = [
            "algorithm_A",
            "algorithm_B",
            "algorithm_C",
        ]

    if problem_ids is None:
        problem_ids = [
            "problem_1",
            "problem_2",
            "problem_3",
            "problem_4",
            "problem_5",
        ]

    if rank_matrix is None:
        rank_matrix = [
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
        ]

    return {
        "campaign_id": "campaign_001",
        "algorithm_ids": algorithm_ids,
        "problem_ids": problem_ids,
        "rank_matrix": rank_matrix,
    }


def test_wilcoxon_returns_pairwise_comparisons_and_holm():
    prepared = make_prepared_for_pairwise_tests()

    result = StatisticalAnalyzer.wilcoxon(prepared)

    assert result["status"] == "available"
    assert result["comparison_count"] == 3
    assert result["holm"]["method"] == "holm"

    comparison = result["comparisons"]["algorithm_A__vs__algorithm_B"]

    assert comparison["algorithm_a"] == "algorithm_A"
    assert comparison["algorithm_b"] == "algorithm_B"
    assert comparison["p_value"] == pytest.approx(0.0625)
    assert comparison["holm_adjusted_p_value"] is not None


def test_wilcoxon_identical_algorithms_return_p_value_one():
    prepared = make_prepared_for_pairwise_tests(
        rank_matrix=[
            [1.5, 1.5, 3.0],
            [2.5, 2.5, 1.0],
            [1.5, 1.5, 3.0],
            [2.5, 2.5, 1.0],
            [2.5, 2.5, 1.0],
        ]
    )

    result = StatisticalAnalyzer.wilcoxon(prepared)

    comparison = result["comparisons"]["algorithm_A__vs__algorithm_B"]

    assert comparison["status"] == "identical"
    assert comparison["statistic"] == 0.0
    assert comparison["p_value"] == 1.0


def test_wilcoxon_requires_two_problems():
    prepared = make_prepared_for_pairwise_tests(
        rank_matrix=[[1.0, 2.0, 3.0]],
        problem_ids=["problem_1"],
    )

    result = StatisticalAnalyzer.wilcoxon(prepared)

    assert result["status"] == "not_available"
    assert result["comparison_count"] == 0


def test_wilcoxon_rejects_invalid_zero_method():
    prepared = make_prepared_for_pairwise_tests()

    with pytest.raises(ValueError, match="zero_method"):
        StatisticalAnalyzer.wilcoxon(
            prepared,
            zero_method="invalid",
        )


# ----------------------------------------------------------------------
# Nemenyi post-hoc
# ----------------------------------------------------------------------

def test_nemenyi_returns_average_ranks_and_critical_difference():
    prepared = make_prepared_for_pairwise_tests()

    result = StatisticalAnalyzer.nemenyi(prepared)

    assert result["status"] == "available"
    assert result["average_ranks"] == {
        "algorithm_A": 1.0,
        "algorithm_B": 2.0,
        "algorithm_C": 3.0,
    }

    assert result["critical_difference"] > 0
    assert result["standard_error"] > 0
    assert result["q_critical"] > 0
    assert result["comparisons"]["algorithm_A__vs__algorithm_C"][
        "significant"
    ] is True


def test_nemenyi_can_require_significant_friedman():
    prepared = make_prepared_for_pairwise_tests()

    friedman_result = {
        "status": "available",
        "significant": False,
    }

    result = StatisticalAnalyzer.nemenyi(
        prepared,
        friedman_result=friedman_result,
        require_significant_friedman=True,
    )

    assert result["status"] == "not_available"
    assert result["critical_difference"] is None


def test_nemenyi_runs_after_significant_friedman():
    prepared = make_prepared_for_pairwise_tests()

    friedman_result = {
        "status": "available",
        "significant": True,
    }

    result = StatisticalAnalyzer.nemenyi(
        prepared,
        friedman_result=friedman_result,
        require_significant_friedman=True,
    )

    assert result["status"] == "available"


def test_nemenyi_rejects_missing_friedman_result_when_required():
    prepared = make_prepared_for_pairwise_tests()

    with pytest.raises(ValueError, match="friedman_result"):
        StatisticalAnalyzer.nemenyi(
            prepared,
            require_significant_friedman=True,
        )


# ----------------------------------------------------------------------
# Critical Difference Diagram
# ----------------------------------------------------------------------

def test_critical_difference_diagram_returns_plotting_data():
    prepared = make_prepared_for_pairwise_tests()

    result = StatisticalAnalyzer.critical_difference_diagram(
        prepared
    )

    assert result["status"] == "available"
    assert result["critical_difference"] > 0
    assert len(result["average_ranks"]) == 3
    assert result["axis"]["direction"] == "lower_is_better"

    assert result["average_ranks"][0]["algorithm_id"] == "algorithm_A"


def test_critical_difference_diagram_uses_supplied_nemenyi_result():
    prepared = make_prepared_for_pairwise_tests()

    nemenyi_result = StatisticalAnalyzer.nemenyi(prepared)

    result = StatisticalAnalyzer.critical_difference_diagram(
        prepared,
        nemenyi_result=nemenyi_result,
    )

    assert result["status"] == "available"
    assert result["critical_difference"] == (
        nemenyi_result["critical_difference"]
    )


# ----------------------------------------------------------------------
# Pairwise Win / Tie / Loss
# ----------------------------------------------------------------------

def test_pairwise_win_tie_loss_counts_are_correct():
    prepared = make_prepared_for_pairwise_tests(
        rank_matrix=[
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [2.0, 1.0, 3.0],
            [1.5, 1.5, 3.0],
            [3.0, 2.0, 1.0],
        ]
    )

    result = StatisticalAnalyzer.pairwise_win_tie_loss(prepared)

    pair = result["comparisons"]["algorithm_A__vs__algorithm_B"]

    assert pair["algorithm_a_wins"] == 2
    assert pair["ties"] == 1
    assert pair["algorithm_b_wins"] == 2

    assert result["algorithm_summary"]["algorithm_A"]["wins"] == 6
    assert result["algorithm_summary"]["algorithm_A"]["ties"] == 1
    assert result["algorithm_summary"]["algorithm_A"]["losses"] == 3


def test_pairwise_win_tie_loss_rejects_negative_tolerance():
    prepared = make_prepared_for_pairwise_tests()

    with pytest.raises(ValueError, match="tolerance"):
        StatisticalAnalyzer.pairwise_win_tie_loss(
            prepared,
            tolerance=-1,
        )


# ----------------------------------------------------------------------
# Unified analysis
# ----------------------------------------------------------------------

def test_analyze_returns_complete_statistical_suite():
    prepared = make_prepared_for_pairwise_tests()

    result = StatisticalAnalyzer.analyze(
        prepared,
        require_significant_friedman=False,
    )

    assert result["friedman"] is not None
    assert result["wilcoxon"] is not None
    assert result["nemenyi"] is not None
    assert result["critical_difference_diagram"] is not None
    assert result["pairwise_win_tie_loss"] is not None


def test_analyze_can_disable_optional_tests():
    prepared = make_prepared_for_pairwise_tests()

    result = StatisticalAnalyzer.analyze(
        prepared,
        run_wilcoxon=False,
        run_nemenyi=False,
    )

    assert result["wilcoxon"] is None
    assert result["nemenyi"] is None
    assert result["critical_difference_diagram"] is None
    assert result["pairwise_win_tie_loss"] is not None


def test_statistical_results_are_json_serializable():
    import json

    prepared = make_prepared_for_pairwise_tests()

    result = StatisticalAnalyzer.analyze(
        prepared,
        require_significant_friedman=False,
    )

    serialized = json.dumps(result)

    assert isinstance(serialized, str)
