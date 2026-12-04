from pathlib import Path

import pytest

from mha.statistical_plotting import AverageRankPlotter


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
