from pathlib import Path

import pytest

from mha.statistical_plotting import PairwiseStatisticalComparisonPlotter


def make_prepared():
    return {
        "campaign_id": "pairwise_plot_test",
        "statistic": "mean_fitness",
        "algorithm_ids": ["algo_a", "algo_b", "algo_c"],
        "problem_ids": ["p1", "p2", "p3"],
        "algorithms": {
            "algo_a": {"name": "Algorithm A"},
            "algo_b": {"name": "Algorithm B"},
            "algo_c": {"name": "Algorithm C"},
        },
        "rank_matrix": [
            [1.0, 2.0, 3.0],
            [2.0, 1.0, 3.0],
            [1.0, 2.0, 3.0],
        ],
    }


def make_statistical_analysis():
    return {
        "wilcoxon": {
            "test": "wilcoxon_signed_rank",
            "status": "available",
            "holm": {"method": "holm"},
            "alpha": 0.05,
            "comparison_count": 3,
            "comparisons": {
                "algo_a__vs__algo_b": {
                    "algorithm_a": "algo_a",
                    "algorithm_b": "algo_b",
                    "p_value": 0.01,
                    "holm_adjusted_p_value": 0.03,
                    "significant_holm": True,
                },
                "algo_a__vs__algo_c": {
                    "algorithm_a": "algo_a",
                    "algorithm_b": "algo_c",
                    "p_value": 0.20,
                    "holm_adjusted_p_value": 0.40,
                    "significant_holm": False,
                },
                "algo_b__vs__algo_c": {
                    "algorithm_a": "algo_b",
                    "algorithm_b": "algo_c",
                    "p_value": 0.04,
                    "holm_adjusted_p_value": 0.08,
                    "significant_holm": False,
                },
            },
        },
        "pairwise_win_tie_loss": {
            "method": "pairwise_win_tie_loss",
            "status": "available",
            "unit": "problem",
            "comparison_count": 3,
            "comparisons": {
                "algo_a__vs__algo_b": {
                    "algorithm_a": "algo_a",
                    "algorithm_b": "algo_b",
                    "algorithm_a_wins": 2,
                    "ties": 0,
                    "algorithm_b_wins": 1,
                    "problem_count": 3,
                },
                "algo_a__vs__algo_c": {
                    "algorithm_a": "algo_a",
                    "algorithm_b": "algo_c",
                    "algorithm_a_wins": 3,
                    "ties": 0,
                    "algorithm_b_wins": 0,
                    "problem_count": 3,
                },
                "algo_b__vs__algo_c": {
                    "algorithm_a": "algo_b",
                    "algorithm_b": "algo_c",
                    "algorithm_a_wins": 2,
                    "ties": 1,
                    "algorithm_b_wins": 0,
                    "problem_count": 3,
                },
            },
        },
    }


def test_pairwise_plot_exports_svg_and_png(tmp_path):
    result = PairwiseStatisticalComparisonPlotter.plot(
        make_prepared(), make_statistical_analysis(), tmp_path
    )

    assert result["summary"] == {
        "algorithm_count": 3,
        "complete_problem_count": 3,
        "pairwise_comparison_count": 3,
        "file_count": 2,
        "status": "available",
        "mode": "descriptive",
        "inferential_status": "suppressed_low_problem_count",
        "minimum_inferential_problem_count": 7,
    }
    assert [item["algorithm_id"] for item in result["algorithm_order"]] == [
        "algo_a", "algo_b", "algo_c"
    ]
    assert {item["format"] for item in result["files"]} == {"svg", "png"}
    assert all(Path(item["path"]).is_file() for item in result["files"])
    assert result["mode"] == "descriptive"
    assert result["matrix"][0][1]["kind"] == "median_rank_difference"
    assert "adjusted_p_value" not in result["matrix"][0][1]
    assert result["matrix"][1][0]["wins"] == 1
    assert result["matrix"][1][0]["ties"] == 0
    assert result["matrix"][1][0]["losses"] == 2
    assert result["matrix"][2][1]["wins"] == 0
    assert result["matrix"][2][1]["ties"] == 1
    assert result["matrix"][2][1]["losses"] == 2
    assert result["statistical_unit"] == "problem"
    assert "do not establish statistical significance" in result["interpretation"]


def test_pairwise_plot_does_not_require_wilcoxon_in_descriptive_mode(tmp_path):
    analysis = make_statistical_analysis()
    analysis["wilcoxon"] = {
        "status": "not_available",
        "reason": "Too few complete problems for inferential analysis.",
    }

    result = PairwiseStatisticalComparisonPlotter.plot(
        make_prepared(), analysis, tmp_path
    )

    assert result["mode"] == "descriptive"
    assert result["summary"]["inferential_status"] == "suppressed_low_problem_count"
    assert all(
        "adjusted_p_value" not in cell
        for row in result["matrix"] for cell in row
    )





def make_inferential_inputs():
    prepared = make_prepared()
    prepared["problem_ids"] = [f"p{i}" for i in range(1, 8)]
    base_ranks = prepared["rank_matrix"]
    prepared["rank_matrix"] = [
        base_ranks[index % len(base_ranks)] for index in range(7)
    ]
    analysis = make_statistical_analysis()
    counts = {
        "algo_a__vs__algo_b": (5, 0, 2),
        "algo_a__vs__algo_c": (7, 0, 0),
        "algo_b__vs__algo_c": (5, 2, 0),
    }
    for pair_id, values in counts.items():
        item = analysis["pairwise_win_tie_loss"]["comparisons"][pair_id]
        item["algorithm_a_wins"], item["ties"], item["algorithm_b_wins"] = values
        item["problem_count"] = 7
    return prepared, analysis



def test_pairwise_plot_rejects_mismatched_pair_ids(tmp_path):
    prepared, analysis = make_inferential_inputs()
    del analysis["wilcoxon"]["comparisons"]["algo_a__vs__algo_c"]

    with pytest.raises(ValueError, match="do not match"):
        PairwiseStatisticalComparisonPlotter.plot(
            prepared, analysis, tmp_path
        )


def test_pairwise_plot_rejects_inconsistent_holm_decision(tmp_path):
    prepared, analysis = make_inferential_inputs()
    analysis["wilcoxon"]["comparisons"]["algo_a__vs__algo_b"][
        "significant_holm"
    ] = False

    with pytest.raises(ValueError, match="inconsistent"):
        PairwiseStatisticalComparisonPlotter.plot(
            prepared, analysis, tmp_path
        )


def test_pairwise_plot_rejects_invalid_win_tie_loss_counts(tmp_path):
    analysis = make_statistical_analysis()
    analysis["pairwise_win_tie_loss"]["comparisons"]["algo_a__vs__algo_b"][
        "algorithm_a_wins"
    ] = 4

    with pytest.raises(ValueError, match="do not match complete problems"):
        PairwiseStatisticalComparisonPlotter.plot(
            make_prepared(), analysis, tmp_path
        )


@pytest.mark.parametrize("formats", ["svg", (), ("pdf",), ("svg", "SVG")])
def test_pairwise_plot_validates_formats(tmp_path, formats):
    with pytest.raises((TypeError, ValueError)):
        PairwiseStatisticalComparisonPlotter.plot(
            make_prepared(), make_statistical_analysis(), tmp_path,
            formats=formats,
        )


def test_pairwise_plot_rejects_one_algorithm(tmp_path):
    prepared = make_prepared()
    prepared["algorithm_ids"] = ["algo_a"]
    prepared["rank_matrix"] = [[1.0], [1.0], [1.0]]

    with pytest.raises(ValueError, match="At least two algorithms"):
        PairwiseStatisticalComparisonPlotter.plot(
            prepared, make_statistical_analysis(), tmp_path
        )
