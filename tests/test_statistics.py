
import copy
import json

import pytest

from mha.statistics import StatisticalAnalyzer


# ======================================================================
# Test helpers
# ======================================================================

def make_comparison(
    complete_matrix=None,
    problems=None,
    algorithms=None,
    eligibility=None,
):
    if algorithms is None:
        algorithms = {
            "algorithm_A": {"name": "Algorithm A"},
            "algorithm_B": {"name": "Algorithm B"},
            "algorithm_C": {"name": "Algorithm C"},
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
        "campaign_id": "campaign_001",
        "algorithm_ids": algorithm_ids,
        "problem_ids": problem_ids,
        "rank_matrix": rank_matrix,
    }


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


# ======================================================================
# 1. Preparation
# ======================================================================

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
    result = StatisticalAnalyzer.prepare(
        make_comparison(
            complete_matrix={
                "problem_1": {
                    "algorithm_A": 10.0,
                    "algorithm_B": 10.0,
                    "algorithm_C": 30.0,
                },
            }
        )
    )

    assert result["rank_matrix"] == [
        [1.5, 1.5, 3.0]
    ]


def test_only_complete_matrix_is_used():
    comparison = make_comparison()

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
    result = StatisticalAnalyzer.prepare(
        make_comparison(
            complete_matrix={},
            eligibility=[],
        )
    )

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
        }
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
        ]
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
        }
    )

    with pytest.raises(ValueError):
        StatisticalAnalyzer.prepare(comparison)


def test_invalid_problem_direction_is_rejected():
    comparison = make_comparison(
        problems={
            "problem_1": {
                "name": "Sphere",
                "minmax": "maximize",
            }
        }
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


# ======================================================================
# 2. Prepared-data validation
# ======================================================================

def test_empty_rank_matrix_is_validated_without_axis_error():
    prepared = make_prepared_for_friedman(
        rank_matrix=[],
        problem_ids=[],
    )

    result = StatisticalAnalyzer.friedman(prepared)

    assert result["status"] == "not_available"
    assert "three complete problems" in result["reason"]


def test_rank_matrix_rejects_invalid_row_count():
    prepared = make_prepared_for_friedman(
        rank_matrix=[
            [1.0, 2.0, 3.0],
        ],
        problem_ids=[
            "problem_1",
            "problem_2",
            "problem_3",
        ],
    )

    with pytest.raises(
        ValueError,
        match="row count",
    ):
        StatisticalAnalyzer.friedman(prepared)


def test_rank_matrix_rejects_duplicate_algorithm_ids():
    prepared = make_prepared_for_friedman(
        algorithm_ids=[
            "algorithm_A",
            "algorithm_A",
            "algorithm_C",
        ],
    )

    with pytest.raises(
        ValueError,
        match="unique IDs",
    ):
        StatisticalAnalyzer.friedman(prepared)


def test_rank_matrix_rejects_invalid_rank_sum():
    prepared = make_prepared_for_friedman(
        rank_matrix=[
            [1.0, 1.0, 1.0],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
        ]
    )

    with pytest.raises(
        ValueError,
        match="rank sum",
    ):
        StatisticalAnalyzer.friedman(prepared)


# ======================================================================
# 3. Friedman test
# ======================================================================

def test_friedman_returns_expected_results():
    result = StatisticalAnalyzer.friedman(
        make_prepared_for_friedman()
    )

    assert result["test"] == "friedman"
    assert result["status"] == "available"

    assert result["statistic"] == pytest.approx(6.0)
    assert result["p_value"] == pytest.approx(
        0.049787,
        abs=1e-7,
    )

    assert result["degrees_of_freedom"] == 2
    assert result["kendall_w"] == pytest.approx(1.0)
    assert result["significant"] is True


def test_friedman_respects_custom_alpha():
    result = StatisticalAnalyzer.friedman(
        make_prepared_for_friedman(),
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
        ]
    )

    result = StatisticalAnalyzer.friedman(prepared)

    assert result["status"] == "not_available"
    assert "No rank variation" in result["reason"]
    assert result["statistic"] is None
    assert result["p_value"] is None


@pytest.mark.parametrize(
    "alpha",
    [
        0,
        1,
        -0.1,
        1.1,
        float("nan"),
        True,
    ],
)
def test_friedman_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="alpha"):
        StatisticalAnalyzer.friedman(
            make_prepared_for_friedman(),
            alpha=alpha,
        )


def test_friedman_rejects_invalid_rank_matrix_shape():
    prepared = make_prepared_for_friedman(
        rank_matrix=[
            [1.0, 2.0],
            [1.0, 2.0],
            [1.0, 2.0],
        ]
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
        ]
    )

    with pytest.raises(
        ValueError,
        match="finite values",
    ):
        StatisticalAnalyzer.friedman(prepared)


def test_friedman_result_is_json_serializable():
    result = StatisticalAnalyzer.friedman(
        make_prepared_for_friedman()
    )

    assert isinstance(json.dumps(result), str)


# ======================================================================
# 4. Holm correction
# ======================================================================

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

    assert comparisons["A_vs_B"]["adjusted_p_value"] == pytest.approx(
        0.03
    )

    assert comparisons["B_vs_C"]["adjusted_p_value"] == pytest.approx(
        0.06
    )

    assert comparisons["A_vs_C"]["adjusted_p_value"] == pytest.approx(
        0.06
    )

    assert comparisons["A_vs_B"]["reject_null"] is True
    assert comparisons["A_vs_C"]["reject_null"] is False
    assert comparisons["B_vs_C"]["reject_null"] is False


def test_holm_rejects_at_exact_alpha_boundary():
    result = StatisticalAnalyzer.holm(
        {"comparison": 0.05},
        alpha=0.05,
    )

    assert (
        result["comparisons"]["comparison"]["adjusted_p_value"]
        == 0.05
    )

    assert (
        result["comparisons"]["comparison"]["reject_null"]
        is True
    )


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


@pytest.mark.parametrize(
    "alpha",
    [
        0,
        1,
        -0.1,
        1.1,
        float("nan"),
        True,
    ],
)
def test_holm_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="alpha"):
        StatisticalAnalyzer.holm(
            {"A": 0.01},
            alpha=alpha,
        )


# ======================================================================
# 5. Wilcoxon signed-rank test
# ======================================================================

def test_wilcoxon_returns_pairwise_comparisons_and_holm():
    result = StatisticalAnalyzer.wilcoxon(
        make_prepared_for_pairwise_tests()
    )

    assert result["status"] == "available"
    assert result["comparison_count"] == 3
    assert result["holm"]["method"] == "holm"
    assert result["method"] == "approx"
    assert result["inference_screening"]["status"] == "below_screening_floor"
    assert result["inference_screening"]["problem_count"] == 5
    assert result["inference_screening"]["minimum_problem_count"] == 7
    assert result["inference_screening"]["is_formal_power_guarantee"] is False

    comparison = result["comparisons"][
        "algorithm_A__vs__algorithm_B"
    ]

    assert comparison["algorithm_a"] == "algorithm_A"
    assert comparison["algorithm_b"] == "algorithm_B"

    # Do not assume the exact-method p-value here:
    # this implementation deliberately uses the asymptotic method.
    assert 0.0 <= comparison["p_value"] <= 1.0

    assert comparison["holm_adjusted_p_value"] is not None



@pytest.mark.parametrize(
    ("rank_matrix", "expected_p_value"),
    [
        (
            [
                [2.0, 1.0],
                [2.0, 1.0],
                [2.0, 1.0],
                [2.0, 1.0],
                [2.0, 1.0],
            ],
            0.025347318677468252,
        ),
        (
            [
                [2.0, 1.0],
                [2.0, 1.0],
                [2.0, 1.0],
                [2.0, 1.0],
                [1.5, 1.5],
            ],
            0.04550026389635839,
        ),
    ],
)
def test_wilcoxon_matches_numeric_reference_values(
    rank_matrix,
    expected_p_value,
):
    prepared = make_prepared_for_pairwise_tests(
        algorithm_ids=[
            "algorithm_A",
            "algorithm_B",
        ],
        rank_matrix=rank_matrix,
    )

    result = StatisticalAnalyzer.wilcoxon(prepared)

    comparison = result["comparisons"][
        "algorithm_A__vs__algorithm_B"
    ]

    assert result["method"] == "approx"

    assert comparison["statistic"] == pytest.approx(
        0.0,
        abs=1e-12,
    )

    assert comparison["p_value"] == pytest.approx(
        expected_p_value,
        abs=1e-8,
    )

    assert comparison["holm_adjusted_p_value"] == pytest.approx(
        expected_p_value,
        abs=1e-8,
    )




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

    comparison = result["comparisons"][
        "algorithm_A__vs__algorithm_B"
    ]

    assert comparison["status"] == "identical"
    assert comparison["statistic"] == 0.0
    assert comparison["p_value"] == 1.0


def test_wilcoxon_requires_two_problems():
    prepared = make_prepared_for_pairwise_tests(
        rank_matrix=[
            [1.0, 2.0, 3.0],
        ],
        problem_ids=["problem_1"],
    )

    result = StatisticalAnalyzer.wilcoxon(prepared)

    assert result["status"] == "not_available"
    assert result["comparison_count"] == 0


def test_wilcoxon_rejects_invalid_zero_method():
    with pytest.raises(
        ValueError,
        match="zero_method",
    ):
        StatisticalAnalyzer.wilcoxon(
            make_prepared_for_pairwise_tests(),
            zero_method="invalid",
        )


def test_wilcoxon_rejects_invalid_alternative():
    with pytest.raises(
        ValueError,
        match="alternative",
    ):
        StatisticalAnalyzer.wilcoxon(
            make_prepared_for_pairwise_tests(),
            alternative="invalid",
        )


def test_wilcoxon_rejects_non_boolean_correction():
    with pytest.raises(
        ValueError,
        match="correction",
    ):
        StatisticalAnalyzer.wilcoxon(
            make_prepared_for_pairwise_tests(),
            correction=1,
        )


def test_rank_matrix_rejects_invalid_tie_ranks():
    prepared = make_prepared_for_friedman(
        rank_matrix=[
            [1.2, 2.4, 2.4],
            [1.0, 2.0, 3.0],
            [3.0, 2.0, 1.0],
        ]
    )

    with pytest.raises(
        ValueError,
        match="valid average ranks",
    ):
        StatisticalAnalyzer._validate_prepared(prepared)


def test_rank_matrix_accepts_valid_average_tie_ranks():
    prepared = make_prepared_for_friedman(
        rank_matrix=[
            [1.5, 1.5, 3.0],
            [1.0, 2.0, 3.0],
            [3.0, 2.0, 1.0],
        ]
    )

    algorithm_ids, problem_ids, ranks = (
        StatisticalAnalyzer._validate_prepared(prepared)
    )

    assert len(algorithm_ids) == 3
    assert len(problem_ids) == 3

    assert ranks[0].tolist() == [1.5, 1.5, 3.0]

# ======================================================================
# 6. Nemenyi post-hoc test
# ======================================================================

def test_nemenyi_returns_average_ranks_and_critical_difference():
    result = StatisticalAnalyzer.nemenyi(
        make_prepared_for_pairwise_tests()
    )

    assert result["status"] == "available"

    assert result["average_ranks"] == {
        "algorithm_A": 1.0,
        "algorithm_B": 2.0,
        "algorithm_C": 3.0,
    }

    assert result["critical_difference"] > 0
    assert result["standard_error"] > 0
    assert result["q_critical"] > 0

    assert (
        result["comparisons"]["algorithm_A__vs__algorithm_C"][
            "significant"
        ]
        is True
    )

    assert result["algorithm_ids"] == [
        "algorithm_A",
        "algorithm_B",
        "algorithm_C",
    ]




def test_nemenyi_matches_numeric_reference_values():
    prepared = make_prepared_for_pairwise_tests()

    result = StatisticalAnalyzer.nemenyi(
        prepared,
        alpha=0.05,
    )

    assert result["standard_error"] == pytest.approx(
        0.6324555320336759,
        abs=1e-7,
    )

    assert result["q_critical"] == pytest.approx(
        2.343700586378409,
        abs=1e-7,
    )

    assert result["critical_difference"] == pytest.approx(
        1.4822864012855947,
        abs=1e-7,
    )

    comparison_ab = result["comparisons"][
        "algorithm_A__vs__algorithm_B"
    ]

    assert comparison_ab["q_statistic"] == pytest.approx(
        1.5811388300841895,
        abs=1e-7,
    )

    assert comparison_ab["p_value"] == pytest.approx(
        0.2537844874823234,
        abs=1e-7,
    )

    assert comparison_ab["significant"] is False

    comparison_ac = result["comparisons"][
        "algorithm_A__vs__algorithm_C"
    ]

    assert comparison_ac["q_statistic"] == pytest.approx(
        3.162277660168379,
        abs=1e-7,
    )

    assert comparison_ac["p_value"] == pytest.approx(
        0.004463515591762057,
        abs=1e-7,
    )

    assert comparison_ac["significant"] is True



def test_nemenyi_can_require_significant_friedman():
    result = StatisticalAnalyzer.nemenyi(
        make_prepared_for_pairwise_tests(),
        friedman_result={
            "status": "available",
            "significant": False,
        },
        require_significant_friedman=True,
    )

    assert result["status"] == "not_available"
    assert result["critical_difference"] is None


def test_nemenyi_runs_after_significant_friedman():
    result = StatisticalAnalyzer.nemenyi(
        make_prepared_for_pairwise_tests(),
        friedman_result={
            "status": "available",
            "significant": True,
        },
        require_significant_friedman=True,
    )

    assert result["status"] == "available"


def test_nemenyi_rejects_missing_friedman_result_when_required():
    with pytest.raises(
        ValueError,
        match="friedman_result",
    ):
        StatisticalAnalyzer.nemenyi(
            make_prepared_for_pairwise_tests(),
            require_significant_friedman=True,
        )


def test_nemenyi_rejects_invalid_friedman_requirement_type():
    with pytest.raises(
        ValueError,
        match="boolean",
    ):
        StatisticalAnalyzer.nemenyi(
            make_prepared_for_pairwise_tests(),
            require_significant_friedman=1,
        )


def test_nemenyi_handles_empty_problem_set():
    prepared = make_prepared_for_pairwise_tests(
        rank_matrix=[],
        problem_ids=[],
    )

    result = StatisticalAnalyzer.nemenyi(prepared)

    assert result["status"] == "not_available"
    assert result["critical_difference"] is None
    assert result["comparisons"] == {}


# ======================================================================
# 7. Critical Difference Diagram
# ======================================================================

def test_critical_difference_diagram_returns_plotting_data():
    result = StatisticalAnalyzer.critical_difference_diagram(
        make_prepared_for_pairwise_tests()
    )

    assert result["status"] == "available"
    assert result["critical_difference"] > 0
    assert len(result["average_ranks"]) == 3

    assert result["axis"]["direction"] == "lower_is_better"

    assert (
        result["average_ranks"][0]["algorithm_id"]
        == "algorithm_A"
    )


def test_critical_difference_diagram_uses_supplied_nemenyi_result():
    prepared = make_prepared_for_pairwise_tests()

    nemenyi_result = StatisticalAnalyzer.nemenyi(prepared)

    result = StatisticalAnalyzer.critical_difference_diagram(
        prepared,
        nemenyi_result=nemenyi_result,
    )

    assert result["status"] == "available"

    assert (
        result["critical_difference"]
        == nemenyi_result["critical_difference"]
    )


def test_critical_difference_diagram_rejects_result_from_other_algorithms():
    prepared = make_prepared_for_pairwise_tests()

    other = make_prepared_for_pairwise_tests(
        algorithm_ids=[
            "algorithm_X",
            "algorithm_Y",
            "algorithm_Z",
        ]
    )

    nemenyi_result = StatisticalAnalyzer.nemenyi(other)

    with pytest.raises(
        ValueError,
        match="algorithm_ids",
    ):
        StatisticalAnalyzer.critical_difference_diagram(
            prepared,
            nemenyi_result=nemenyi_result,
        )


def test_critical_difference_diagram_rejects_result_from_other_problems():
    prepared = make_prepared_for_pairwise_tests()

    other = make_prepared_for_pairwise_tests(
        problem_ids=[
            "p1",
            "p2",
            "p3",
            "p4",
            "p5",
        ]
    )

    nemenyi_result = StatisticalAnalyzer.nemenyi(other)

    with pytest.raises(
        ValueError,
        match="problem_ids",
    ):
        StatisticalAnalyzer.critical_difference_diagram(
            prepared,
            nemenyi_result=nemenyi_result,
        )


def test_critical_difference_diagram_rejects_alpha_mismatch():
    prepared = make_prepared_for_pairwise_tests()

    nemenyi_result = StatisticalAnalyzer.nemenyi(
        prepared,
        alpha=0.01,
    )

    with pytest.raises(
        ValueError,
        match="alpha",
    ):
        StatisticalAnalyzer.critical_difference_diagram(
            prepared,
            nemenyi_result=nemenyi_result,
            alpha=0.05,
        )


def test_critical_difference_diagram_rejects_modified_average_ranks():
    prepared = make_prepared_for_pairwise_tests()

    nemenyi_result = StatisticalAnalyzer.nemenyi(prepared)

    nemenyi_result["average_ranks"]["algorithm_A"] = 2.0

    with pytest.raises(
        ValueError,
        match="average_ranks",
    ):
        StatisticalAnalyzer.critical_difference_diagram(
            prepared,
            nemenyi_result=nemenyi_result,
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "standard_error",
        "q_critical",
        "critical_difference",
    ],
)
def test_critical_difference_diagram_rejects_modified_nemenyi_values(
    field_name,
):
    prepared = make_prepared_for_pairwise_tests()

    nemenyi_result = StatisticalAnalyzer.nemenyi(prepared)

    nemenyi_result[field_name] += 0.1

    with pytest.raises(
        ValueError,
        match=field_name,
    ):
        StatisticalAnalyzer.critical_difference_diagram(
            prepared,
            nemenyi_result=nemenyi_result,
        )



def test_critical_difference_diagram_handles_empty_problem_set():
    prepared = make_prepared_for_pairwise_tests(
        rank_matrix=[],
        problem_ids=[],
    )

    result = StatisticalAnalyzer.critical_difference_diagram(
        prepared
    )

    assert result["status"] == "not_available"
    assert result["critical_difference"] is None


# ======================================================================
# 8. Pairwise Win / Tie / Loss
# ======================================================================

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

    pair = result["comparisons"][
        "algorithm_A__vs__algorithm_B"
    ]

    assert pair["algorithm_a_wins"] == 2
    assert pair["ties"] == 1
    assert pair["algorithm_b_wins"] == 2

    assert (
        result["algorithm_summary"]["algorithm_A"]["wins"]
        == 6
    )

    assert (
        result["algorithm_summary"]["algorithm_A"]["ties"]
        == 1
    )

    assert (
        result["algorithm_summary"]["algorithm_A"]["losses"]
        == 3
    )


def test_pairwise_win_tie_loss_rejects_negative_tolerance():
    with pytest.raises(
        ValueError,
        match="tolerance",
    ):
        StatisticalAnalyzer.pairwise_win_tie_loss(
            make_prepared_for_pairwise_tests(),
            tolerance=-1,
        )


def test_pairwise_win_tie_loss_rejects_non_finite_tolerance():
    with pytest.raises(
        ValueError,
        match="finite",
    ):
        StatisticalAnalyzer.pairwise_win_tie_loss(
            make_prepared_for_pairwise_tests(),
            tolerance=float("nan"),
        )


def test_pairwise_win_tie_loss_handles_empty_problem_set():
    prepared = make_prepared_for_pairwise_tests(
        rank_matrix=[],
        problem_ids=[],
    )

    result = StatisticalAnalyzer.pairwise_win_tie_loss(
        prepared
    )

    assert result["status"] == "not_available"

    assert "At least one complete problem" in result["reason"]

    assert result["comparison_count"] == 3
    assert len(result["comparisons"]) == 3

    for comparison in result["comparisons"].values():
        assert comparison["algorithm_a_wins"] == 0
        assert comparison["algorithm_b_wins"] == 0
        assert comparison["ties"] == 0

    for algorithm_summary in result["algorithm_summary"].values():
        assert algorithm_summary["wins"] == 0
        assert algorithm_summary["ties"] == 0
        assert algorithm_summary["losses"] == 0
        assert algorithm_summary["comparisons"] == 0

# ======================================================================
# 9. Unified analysis
# ======================================================================

def test_analyze_returns_complete_statistical_suite():
    result = StatisticalAnalyzer.analyze(
        make_prepared_for_pairwise_tests(),
        require_significant_friedman=False,
    )

    assert result["friedman"] is not None
    assert result["wilcoxon"] is not None
    assert result["nemenyi"] is not None
    assert result["critical_difference_diagram"] is not None
    assert result["pairwise_win_tie_loss"] is not None


def test_analyze_can_disable_optional_tests():
    result = StatisticalAnalyzer.analyze(
        make_prepared_for_pairwise_tests(),
        run_wilcoxon=False,
        run_nemenyi=False,
    )

    assert result["wilcoxon"] is None
    assert result["nemenyi"] is None
    assert result["critical_difference_diagram"] is None

    assert result["pairwise_win_tie_loss"] is not None


def test_analyze_handles_empty_problem_set():
    prepared = make_prepared_for_pairwise_tests(
        rank_matrix=[],
        problem_ids=[],
    )

    result = StatisticalAnalyzer.analyze(prepared)

    assert result["friedman"]["status"] == "not_available"
    assert result["wilcoxon"]["status"] == "not_available"
    assert result["nemenyi"]["status"] == "not_available"

    assert (
        result["critical_difference_diagram"]["status"]
        == "not_available"
    )

    assert (
        result["pairwise_win_tie_loss"]["status"]
        == "not_available"
    )


def test_statistical_results_are_json_serializable():
    result = StatisticalAnalyzer.analyze(
        make_prepared_for_pairwise_tests(),
        require_significant_friedman=False,
    )

    assert isinstance(json.dumps(result), str)
def test_analyze_requires_at_least_two_algorithms():
    prepared = make_prepared_for_pairwise_tests(
        algorithm_ids=["algorithm_A"],
        rank_matrix=[
            [1.0],
            [1.0],
            [1.0],
        ],
    )

    with pytest.raises(
        ValueError,
        match="At least two algorithms are required",
    ):
        StatisticalAnalyzer.analyze(prepared)