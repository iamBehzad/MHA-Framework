from pathlib import Path

import pytest

from mha.statistical_plotting import AverageRankPlotter, BoxPlotter, RankComparisonPlotter


def make_prepared():
    return {
        "campaign_id": "campaign_plot_test",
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


def test_average_rank_plot_exports_svg_and_png(tmp_path):
    result = AverageRankPlotter.plot(make_prepared(), tmp_path)

    assert result["summary"] == {
        "algorithm_count": 3,
        "complete_problem_count": 3,
        "file_count": 2,
    }
    assert [item["algorithm_id"] for item in result["average_ranks"]] == [
        "algo_a", "algo_b", "algo_c"
    ]
    assert [item["average_rank"] for item in result["average_ranks"]] == [
        1.3333333333333333, 1.6666666666666667, 3.0
    ]
    assert {item["format"] for item in result["files"]} == {"svg", "png"}
    assert all(Path(item["path"]).is_file() for item in result["files"])
    assert "does not establish statistical significance" in result["interpretation"]


def test_average_rank_plot_uses_only_rows_in_prepared_rank_matrix(tmp_path):
    prepared = make_prepared()
    prepared["problem_ids"] = ["complete_1", "complete_2"]
    prepared["rank_matrix"] = [[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]

    result = AverageRankPlotter.plot(prepared, tmp_path, formats=("svg",))

    assert result["summary"]["complete_problem_count"] == 2
    assert [item["average_rank"] for item in result["average_ranks"]] == [
        2.0, 2.0, 2.0
    ]


def test_average_rank_plot_rejects_one_algorithm(tmp_path):
    prepared = make_prepared()
    prepared["algorithm_ids"] = ["algo_a"]
    prepared["rank_matrix"] = [[1.0], [1.0], [1.0]]

    with pytest.raises(ValueError, match="At least two algorithms"):
        AverageRankPlotter.plot(prepared, tmp_path)


@pytest.mark.parametrize("formats", ["svg", (), ("pdf",), ("svg", "SVG")])
def test_average_rank_plot_validates_formats(tmp_path, formats):
    with pytest.raises((TypeError, ValueError)):
        AverageRankPlotter.plot(make_prepared(), tmp_path, formats=formats)


def test_average_rank_plot_rejects_empty_complete_problem_set(tmp_path):
    prepared = make_prepared()
    prepared["problem_ids"] = []
    prepared["rank_matrix"] = []

    with pytest.raises(ValueError, match="At least one complete problem"):
        AverageRankPlotter.plot(prepared, tmp_path)


from mha.statistical_plotting import CriticalDifferencePlotter


def make_cd_data():
    return {
        "status": "available",
        "alpha": 0.05,
        "problem_count": 3,
        "critical_difference": 2.0,
        "average_ranks": [
            {"algorithm_id": "algo_a", "average_rank": 1.3333333333333333},
            {"algorithm_id": "algo_b", "average_rank": 1.6666666666666667},
            {"algorithm_id": "algo_c", "average_rank": 3.0},
        ],
        "groups": [
            {
                "algorithms": ["algo_a", "algo_b", "algo_c"],
                "start_rank": 1.3333333333333333,
                "end_rank": 3.0,
            }
        ],
        "note": "Groups connect algorithms whose average-rank difference does not exceed the Nemenyi CD.",
    }


def test_critical_difference_plot_exports_svg_and_png(tmp_path):
    result = CriticalDifferencePlotter.plot(
        make_prepared(), make_cd_data(), tmp_path
    )

    assert result["summary"] == {
        "algorithm_count": 3,
        "complete_problem_count": 3,
        "group_count": 1,
        "file_count": 2,
    }
    assert [item["algorithm_name"] for item in result["average_ranks"]] == [
        "Algorithm A", "Algorithm B", "Algorithm C"
    ]
    assert result["critical_difference"] == 2.0
    assert {item["format"] for item in result["files"]} == {"svg", "png"}
    assert all(Path(item["path"]).is_file() for item in result["files"])


def test_critical_difference_plot_requires_available_result(tmp_path):
    with pytest.raises(ValueError, match="valid available"):
        CriticalDifferencePlotter.plot(
            make_prepared(),
            {"status": "not_available"},
            tmp_path,
        )


def test_critical_difference_plot_rejects_mismatched_algorithm_ranks(tmp_path):
    cd_data = make_cd_data()
    cd_data["average_ranks"] = cd_data["average_ranks"][:-1]

    with pytest.raises(ValueError, match="do not match"):
        CriticalDifferencePlotter.plot(make_prepared(), cd_data, tmp_path)



def test_rank_comparison_plot_exports_svg_and_png(tmp_path):
    prepared = make_prepared()
    prepared["problems"] = {
        "p1": {"name": "Problem One", "objective": "Sphere", "dimension": 10},
        "p2": {"name": "Problem Two", "objective": "Rastrigin", "dimension": 10},
        "p3": {"name": "Problem Three", "objective": "Rosenbrock", "dimension": 10},
    }

    result = RankComparisonPlotter.plot(prepared, tmp_path)

    assert result["summary"] == {
        "algorithm_count": 3,
        "complete_problem_count": 3,
        "file_count": 2,
    }
    assert [item["algorithm_id"] for item in result["algorithm_order"]] == [
        "algo_a", "algo_b", "algo_c"
    ]
    assert [item["label"] for item in result["problem_labels"]] == [
        "Sphere (10D)", "Rastrigin (10D)", "Rosenbrock (10D)"
    ]
    assert result["rank_matrix"][0]["ranks"] == [1.0, 2.0, 1.0]
    assert {item["format"] for item in result["files"]} == {"svg", "png"}
    assert all(Path(item["path"]).is_file() for item in result["files"])
    assert "does not establish statistical significance" in result["interpretation"]


def test_rank_comparison_plot_preserves_average_ties(tmp_path):
    prepared = make_prepared()
    prepared["rank_matrix"] = [
        [1.5, 1.5, 3.0],
        [2.0, 1.0, 3.0],
        [1.0, 2.0, 3.0],
    ]

    result = RankComparisonPlotter.plot(
        prepared, tmp_path, formats=("svg",)
    )

    assert sorted(
        value
        for row in result["rank_matrix"]
        for value in row["ranks"]
    ) == sorted([1.5, 1.5, 3.0, 2.0, 1.0, 3.0, 1.0, 2.0, 3.0])


@pytest.mark.parametrize("formats", ["svg", (), ("pdf",), ("svg", "SVG")])
def test_rank_comparison_plot_validates_formats(tmp_path, formats):
    with pytest.raises((TypeError, ValueError)):
        RankComparisonPlotter.plot(make_prepared(), tmp_path, formats=formats)


def test_rank_comparison_plot_rejects_one_algorithm(tmp_path):
    prepared = make_prepared()
    prepared["algorithm_ids"] = ["algo_a"]
    prepared["rank_matrix"] = [[1.0], [1.0], [1.0]]

    with pytest.raises(ValueError, match="At least two algorithms"):
        RankComparisonPlotter.plot(prepared, tmp_path)



def make_trial_fitness_data():
    algorithms = {
        "algo_a": {"name": "Algorithm A", "module": "tests.a"},
        "algo_b": {"name": "Algorithm B", "module": "tests.b"},
    }
    problems = {
        "p1": {
            "name": "Problem One", "objective": "Sphere",
            "dimension": 10, "minmax": "min",
        },
        "p2": {
            "name": "Problem Two", "objective": "Rastrigin",
            "dimension": 10, "minmax": "min",
        },
    }
    return {
        "campaign_id": "campaign_box_test",
        "records": [
            {
                "algorithm_id": "algo_a",
                "algorithm": algorithms["algo_a"],
                "problem_id": "p1",
                "problem": problems["p1"],
                "trial_count": 3,
                "values": [1.0, 2.0, 3.0],
            },
            {
                "algorithm_id": "algo_b",
                "algorithm": algorithms["algo_b"],
                "problem_id": "p1",
                "problem": problems["p1"],
                "trial_count": 3,
                "values": [2.0, 3.0, 4.0],
            },
            {
                "algorithm_id": "algo_a",
                "algorithm": algorithms["algo_a"],
                "problem_id": "p2",
                "problem": problems["p2"],
                "trial_count": 3,
                "values": [10.0, 20.0, 30.0],
            },
            {
                "algorithm_id": "algo_b",
                "algorithm": algorithms["algo_b"],
                "problem_id": "p2",
                "problem": problems["p2"],
                "trial_count": 3,
                "values": [15.0, 25.0, 35.0],
            },
        ],
    }


def test_box_plot_exports_svg_and_png_from_trial_values(tmp_path):
    result = BoxPlotter.plot(make_trial_fitness_data(), tmp_path)

    assert result["summary"] == {
        "algorithm_count": 2,
        "problem_count": 2,
        "group_count": 4,
        "successful_trial_count": 12,
        "page_count": 1,
        "page_file_count": 2,
        "individual_plot_count": 4,
        "pdf_page_count": 1,
        "file_count": 7,
    }
    assert [item["algorithm_name"] for item in result["algorithm_order"]] == [
        "Algorithm A", "Algorithm B"
    ]
    assert [item["trial_count"] for item in result["group_summaries"]] == [
        3, 3, 3, 3
    ]
    assert result["group_summaries"][0]["median"] == 2.0
    assert {item["format"] for item in result["files"]} == {"svg", "png"}
    assert len(result["individual_files"]) == 4
    assert result["pdf_file"]["page_count"] == 1
    assert Path(result["pdf_file"]["path"]).is_file()
    assert all(Path(item["path"]).is_file() for item in result["files"] + result["individual_files"])
    assert all(Path(item["path"]).parent.name == "overview" for item in result["files"])
    assert all(Path(item["path"]).parent.name == "individual" for item in result["individual_files"])
    assert Path(result["pdf_file"]["path"]).parent.name == "report"
    assert "do not establish statistical significance" in result["interpretation"]


def test_box_plot_rejects_one_algorithm(tmp_path):
    data = make_trial_fitness_data()
    data["records"] = [
        record for record in data["records"]
        if record["algorithm_id"] == "algo_a"
    ]

    with pytest.raises(ValueError, match="At least two algorithms"):
        BoxPlotter.plot(data, tmp_path)


def test_box_plot_rejects_non_finite_trial_fitness(tmp_path):
    data = make_trial_fitness_data()
    data["records"][0]["values"] = [1.0, float("nan")]

    with pytest.raises(ValueError, match="finite fitness"):
        BoxPlotter.plot(data, tmp_path)


@pytest.mark.parametrize("formats", ["svg", (), ("pdf",), ("svg", "SVG")])
def test_box_plot_validates_formats(tmp_path, formats):
    with pytest.raises((TypeError, ValueError)):
        BoxPlotter.plot(make_trial_fitness_data(), tmp_path, formats=formats)



def test_box_plot_paginates_many_benchmarks_and_exports_multipage_pdf(tmp_path):
    data = make_trial_fitness_data()
    base_records = data["records"]
    expanded = []
    for index in range(14):
        problem_id = f"problem_{index + 1:02d}"
        problem = {
            "name": f"Problem {index + 1}",
            "objective": f"Objective{index + 1}",
            "dimension": 10,
            "minmax": "min",
        }
        for record in base_records[:2]:
            expanded.append({
                **record,
                "problem_id": problem_id,
                "problem": problem,
                "values": [value + index for value in record["values"]],
            })
    data["records"] = expanded

    result = BoxPlotter.plot(
        data,
        tmp_path,
        problems_per_page=6,
        include_individual=False,
    )

    assert result["pagination"]["page_count"] == 3
    assert [len(page) for page in result["pagination"]["page_problem_ids"]] == [6, 6, 2]
    assert result["summary"]["page_file_count"] == 6
    assert result["summary"]["pdf_page_count"] == 3
    assert result["summary"]["individual_plot_count"] == 0
    assert result["pdf_file"]["page_count"] == 3
    assert Path(result["pdf_file"]["path"]).is_file()
    assert len(result["files"]) == 6
    assert all(Path(item["path"]).is_file() for item in result["files"])


@pytest.mark.parametrize("problems_per_page", [0, -1, 1.5, True])
def test_box_plot_validates_problems_per_page(tmp_path, problems_per_page):
    with pytest.raises(ValueError, match="problems_per_page"):
        BoxPlotter.plot(
            make_trial_fitness_data(),
            tmp_path,
            problems_per_page=problems_per_page,
        )



def test_box_plot_shortens_long_problem_ids_in_individual_filenames(tmp_path):
    data = make_trial_fitness_data()
    long_problem_id = "benchmark_" + "serialized_metadata_" * 30
    data["records"] = data["records"][:2]
    for record in data["records"]:
        record["problem_id"] = long_problem_id
        record["problem"] = {
            "name": "Long-ID benchmark",
            "objective": "Synthetic",
            "dimension": 10,
            "minmax": "min",
        }

    result = BoxPlotter.plot(data, tmp_path, formats=("svg",), include_pdf=False)

    assert len(result["individual_files"]) == 1
    individual_path = Path(result["individual_files"][0]["path"])
    assert individual_path.is_file()
    assert len(individual_path.name) <= 120
    assert result["individual_files"][0]["problem_id"] == long_problem_id



from mha.statistical_plotting import PairwiseStatisticalComparisonPlotter


def make_pairwise_analysis():
    return {
        "wilcoxon": {
            "status": "available",
            "test": "wilcoxon_signed_rank",
            "alpha": 0.05,
            "holm": {"method": "holm"},
            "comparison_count": 3,
            "comparisons": {},
        },
        "pairwise_win_tie_loss": {
            "status": "available",
            "unit": "problem",
            "comparison_count": 3,
            "comparisons": {
                "algo_a__vs__algo_b": {
                    "algorithm_a": "algo_a", "algorithm_b": "algo_b",
                    "algorithm_a_wins": 2, "ties": 0, "algorithm_b_wins": 1,
                    "problem_count": 3,
                },
                "algo_a__vs__algo_c": {
                    "algorithm_a": "algo_a", "algorithm_b": "algo_c",
                    "algorithm_a_wins": 3, "ties": 0, "algorithm_b_wins": 0,
                    "problem_count": 3,
                },
                "algo_b__vs__algo_c": {
                    "algorithm_a": "algo_b", "algorithm_b": "algo_c",
                    "algorithm_a_wins": 3, "ties": 0, "algorithm_b_wins": 0,
                    "problem_count": 3,
                },
            },
        },
    }


def test_pairwise_inferential_screening_floor_scales_with_pair_count():
    assert PairwiseStatisticalComparisonPlotter._minimum_inferential_blocks(
        algorithm_count=4, alpha=0.05
    ) == 8


def test_pairwise_plot_uses_descriptive_mode_for_three_problems(tmp_path):
    result = PairwiseStatisticalComparisonPlotter.plot(
        make_prepared(), make_pairwise_analysis(), tmp_path, formats=("svg",)
    )

    assert result["mode"] == "descriptive"
    assert result["summary"]["complete_problem_count"] == 3
    assert result["summary"]["pairwise_comparison_count"] == 3
    assert result["summary"]["inferential_status"] == "suppressed_low_problem_count"
    assert result["summary"]["minimum_inferential_problem_count"] == 7
    assert all(
        cell["kind"] not in {"wilcoxon_holm", "p_value"}
        for row in result["matrix"] for cell in row
    )
    assert result["matrix"][0][1]["kind"] == "median_rank_difference"
    assert result["matrix"][1][0]["kind"] == "win_tie_loss"
    assert result["files"][0]["format"] == "svg"
    assert Path(result["files"][0]["path"]).is_file()
    assert "No p-values" in result["interpretation"]


def test_pairwise_plot_descriptive_mode_does_not_require_wilcoxon(tmp_path):
    analysis = make_pairwise_analysis()
    analysis["wilcoxon"] = {
        "status": "not_available",
        "reason": "Too few benchmark problems for inference.",
    }

    result = PairwiseStatisticalComparisonPlotter.plot(
        make_prepared(), analysis, tmp_path, formats=("png",)
    )

    assert result["mode"] == "descriptive"
    assert result["summary"]["status"] == "available"
    assert Path(result["files"][0]["path"]).is_file()


def test_pairwise_plot_rejects_inconsistent_descriptive_counts(tmp_path):
    analysis = make_pairwise_analysis()
    analysis["pairwise_win_tie_loss"]["comparisons"][
        "algo_a__vs__algo_b"
    ]["algorithm_a_wins"] = 99

    with pytest.raises(ValueError, match="Win/tie/loss counts do not match complete problems"):
        PairwiseStatisticalComparisonPlotter.plot(
            make_prepared(), analysis, tmp_path, formats=("svg",)
        )



def test_pairwise_plot_inferential_mode_reports_effect_size(tmp_path):
    prepared = make_prepared()
    prepared["problem_ids"] = [f"p{i}" for i in range(1, 9)]
    prepared["rank_matrix"] = [[1.0, 2.0, 3.0] for _ in range(8)]
    pairs = {
        "algo_a__vs__algo_b": ("algo_a", "algo_b"),
        "algo_a__vs__algo_c": ("algo_a", "algo_c"),
        "algo_b__vs__algo_c": ("algo_b", "algo_c"),
    }
    wilcoxon_comparisons = {}
    wtl_comparisons = {}
    for pair_id, (algorithm_a, algorithm_b) in pairs.items():
        wilcoxon_comparisons[pair_id] = {
            "algorithm_a": algorithm_a,
            "algorithm_b": algorithm_b,
            "p_value": 0.001,
            "holm_adjusted_p_value": 0.003,
            "significant_holm": True,
        }
        wtl_comparisons[pair_id] = {
            "algorithm_a": algorithm_a,
            "algorithm_b": algorithm_b,
            "algorithm_a_wins": 8,
            "ties": 0,
            "algorithm_b_wins": 0,
            "problem_count": 8,
        }
    analysis = {
        "alpha": 0.05,
        "wilcoxon": {
            "status": "available",
            "test": "wilcoxon_signed_rank",
            "alpha": 0.05,
            "holm": {"method": "holm"},
            "comparison_count": 3,
            "comparisons": wilcoxon_comparisons,
        },
        "pairwise_win_tie_loss": {
            "status": "available",
            "unit": "problem",
            "comparison_count": 3,
            "comparisons": wtl_comparisons,
        },
    }

    result = PairwiseStatisticalComparisonPlotter.plot(
        prepared, analysis, tmp_path, formats=("svg",)
    )

    assert result["mode"] == "inferential"
    assert result["summary"]["mode"] == "inferential"
    assert result["summary"]["effect_size"] == "paired_rank_biserial"
    assert result["matrix"][0][1]["rank_biserial_effect"] == 1.0
    assert result["matrix"][1][0]["rank_biserial_effect"] == -1.0
    assert "r_rb" in result["matrix"][0][1]["text"]
    assert Path(result["files"][0]["path"]).is_file()
