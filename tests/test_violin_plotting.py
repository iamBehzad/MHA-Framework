from pathlib import Path

import pytest

from mha.statistical_plotting import ViolinPlotter


def make_trial_fitness_data():
    algorithms = {
        "algo_a": {"name": "Algorithm A"},
        "algo_b": {"name": "Algorithm B"},
    }
    problems = {
        "p1": {
            "name": "Problem One",
            "objective": "Sphere",
            "dimension": 10,
            "minmax": "min",
        },
        "p2": {
            "name": "Problem Two",
            "objective": "Rastrigin",
            "dimension": 10,
            "minmax": "min",
        },
    }
    records = [
        {
            "algorithm_id": "algo_a",
            "algorithm": algorithms["algo_a"],
            "problem_id": "p1",
            "problem": problems["p1"],
            "trial_count": 4,
            "values": [1.0, 2.0, 3.0, 4.0],
        },
        {
            "algorithm_id": "algo_b",
            "algorithm": algorithms["algo_b"],
            "problem_id": "p1",
            "problem": problems["p1"],
            "trial_count": 4,
            "values": [2.0, 3.0, 4.0, 5.0],
        },
        {
            "algorithm_id": "algo_a",
            "algorithm": algorithms["algo_a"],
            "problem_id": "p2",
            "problem": problems["p2"],
            "trial_count": 3,
            "values": [7.0, 7.0, 7.0],
        },
        {
            "algorithm_id": "algo_b",
            "algorithm": algorithms["algo_b"],
            "problem_id": "p2",
            "problem": problems["p2"],
            "trial_count": 3,
            "values": [9.0, 9.0, 9.0],
        },
    ]
    return {"campaign_id": "campaign_violin_test", "records": records}


def test_violin_plot_exports_paginated_individual_and_pdf_files(tmp_path):
    result = ViolinPlotter.plot(make_trial_fitness_data(), tmp_path)

    assert result["summary"] == {
        "algorithm_count": 2,
        "problem_count": 2,
        "group_count": 4,
        "successful_trial_count": 14,
        "page_count": 1,
        "page_file_count": 2,
        "individual_plot_count": 4,
        "pdf_page_count": 1,
        "file_count": 7,
        "degenerate_group_count": 2,
    }
    assert [item["density_status"] for item in result["group_summaries"]] == [
        "available", "degenerate", "available", "degenerate"
    ]
    assert {item["format"] for item in result["files"]} == {"svg", "png"}
    assert len(result["individual_files"]) == 4
    assert result["pdf_file"]["page_count"] == 1
    assert Path(result["pdf_file"]["path"]).is_file()
    assert all(
        Path(item["path"]).is_file()
        for item in result["files"] + result["individual_files"]
    )
    assert all(Path(item["path"]).parent.name == "overview" for item in result["files"])
    assert all(
        Path(item["path"]).parent.name == "individual"
        for item in result["individual_files"]
    )
    assert Path(result["pdf_file"]["path"]).parent.name == "report"
    assert "kernel density" in result["interpretation"]


def test_violin_plot_handles_single_observation_groups(tmp_path):
    data = make_trial_fitness_data()
    for record in data["records"]:
        record["values"] = [record["values"][0]]

    result = ViolinPlotter.plot(
        data,
        tmp_path,
        formats=("svg",),
        include_individual=False,
        include_pdf=False,
    )

    assert result["summary"]["degenerate_group_count"] == 4
    assert result["summary"]["successful_trial_count"] == 4
    assert result["summary"]["individual_plot_count"] == 0
    assert result["pdf_file"] is None
    assert len(result["files"]) == 1
    assert Path(result["files"][0]["path"]).is_file()


def test_violin_plot_rejects_one_algorithm(tmp_path):
    data = make_trial_fitness_data()
    data["records"] = [
        record for record in data["records"]
        if record["algorithm_id"] == "algo_a"
    ]

    with pytest.raises(ValueError, match="At least two algorithms"):
        ViolinPlotter.plot(data, tmp_path)


def test_violin_plot_rejects_non_finite_trial_fitness(tmp_path):
    data = make_trial_fitness_data()
    data["records"][0]["values"] = [1.0, float("inf")]

    with pytest.raises(ValueError, match="finite fitness"):
        ViolinPlotter.plot(data, tmp_path)


@pytest.mark.parametrize("formats", ["svg", (), ("pdf",), ("svg", "SVG")])
def test_violin_plot_validates_formats(tmp_path, formats):
    with pytest.raises((TypeError, ValueError)):
        ViolinPlotter.plot(make_trial_fitness_data(), tmp_path, formats=formats)


@pytest.mark.parametrize("problems_per_page", [0, -1, 1.5, True])
def test_violin_plot_validates_problems_per_page(tmp_path, problems_per_page):
    with pytest.raises(ValueError, match="problems_per_page"):
        ViolinPlotter.plot(
            make_trial_fitness_data(),
            tmp_path,
            problems_per_page=problems_per_page,
        )
