from pathlib import Path

import pytest

from mha.runtime_plotting import RuntimeComparisonPlotter


def make_record(
    algorithm_id,
    algorithm_name,
    problem_id="problem_1",
    problem_name="Sphere",
    values=(1.0, 2.0, 3.0),
    *,
    protocol_id="protocol_1",
    execution_mode="sequential",
):
    return {
        "algorithm_id": algorithm_id,
        "algorithm": {"name": algorithm_name},
        "problem_id": problem_id,
        "problem": {
            "name": problem_name,
            "objective": problem_name,
            "dimension": 10,
            "minmax": "min",
        },
        "protocol_id": protocol_id,
        "execution_mode": execution_mode,
        "values": list(values),
        "trial_count": len(values),
    }


def make_runtime_data(records):
    return {
        "campaign_id": "campaign_runtime",
        "records": records,
    }


def test_renders_runtime_comparison_for_multiple_algorithms_and_problems(
    tmp_path,
):
    data = make_runtime_data([
        make_record("a", "Algorithm A", values=(1.0, 2.0, 3.0)),
        make_record("b", "Algorithm B", values=(2.0, 3.0, 4.0)),
        make_record(
            "a", "Algorithm A",
            problem_id="problem_2",
            problem_name="Rastrigin",
            values=(4.0, 5.0, 6.0),
        ),
        make_record(
            "b", "Algorithm B",
            problem_id="problem_2",
            problem_name="Rastrigin",
            values=(3.0, 4.0, 5.0),
        ),
    ])

    result = RuntimeComparisonPlotter.plot(
        data,
        tmp_path / "plots" / "runtime_comparison",
        formats=("svg", "png"),
        dpi=120,
    )

    assert result["summary"]["algorithm_count"] == 2
    assert result["summary"]["problem_count"] == 2
    assert result["summary"]["panel_count"] == 2
    assert result["summary"]["included_trial_count"] == 12
    assert result["summary"]["file_count"] == 2
    assert result["skipped_panels"] == []
    assert len(result["panel_summaries"]) == 4
    assert all(Path(item["path"]).is_file() for item in result["files"])
    assert {item["format"] for item in result["files"]} == {"svg", "png"}

    first = next(
        item for item in result["panel_summaries"]
        if item["algorithm_id"] == "a"
        and item["problem_id"] == "problem_1"
    )
    assert first["median"] == pytest.approx(2.0)
    assert first["q1"] == pytest.approx(1.5)
    assert first["q3"] == pytest.approx(2.5)
    assert first["iqr"] == pytest.approx(1.0)


def test_separates_execution_modes_and_skips_unmatched_panels(tmp_path):
    data = make_runtime_data([
        make_record(
            "a", "Algorithm A",
            execution_mode="sequential",
        ),
        make_record(
            "b", "Algorithm B",
            execution_mode="parallel",
        ),
    ])

    result = RuntimeComparisonPlotter.plot(
        data,
        tmp_path / "plots",
        formats=("svg",),
    )

    assert result["summary"]["panel_count"] == 0
    assert result["summary"]["skipped_panel_count"] == 2
    assert result["summary"]["file_count"] == 0
    assert result["files"] == []


def test_separates_experiment_protocols(tmp_path):
    data = make_runtime_data([
        make_record("a", "Algorithm A", protocol_id="protocol_1"),
        make_record("b", "Algorithm B", protocol_id="protocol_2"),
    ])

    result = RuntimeComparisonPlotter.plot(
        data,
        tmp_path / "plots",
        formats=("svg",),
    )

    assert result["summary"]["panel_count"] == 0
    assert result["summary"]["skipped_panel_count"] == 2


def test_paginates_when_problem_count_exceeds_page_capacity(tmp_path):
    records = []
    for index in range(7):
        problem_id = f"problem_{index}"
        problem_name = f"Problem {index}"
        records.extend([
            make_record(
                "a", "Algorithm A",
                problem_id=problem_id,
                problem_name=problem_name,
            ),
            make_record(
                "b", "Algorithm B",
                problem_id=problem_id,
                problem_name=problem_name,
            ),
        ])

    result = RuntimeComparisonPlotter.plot(
        make_runtime_data(records),
        tmp_path / "plots",
        formats=("svg",),
        problems_per_page=3,
    )

    assert result["summary"]["panel_count"] == 7
    assert result["summary"]["page_count"] == 3
    assert result["summary"]["file_count"] == 3
    assert all(Path(item["path"]).is_file() for item in result["files"])


@pytest.mark.parametrize("formats", ["svg", (), ("pdf",), ("svg", "svg")])
def test_validates_output_formats(tmp_path, formats):
    data = make_runtime_data([
        make_record("a", "Algorithm A"),
        make_record("b", "Algorithm B"),
    ])

    with pytest.raises((TypeError, ValueError)):
        RuntimeComparisonPlotter.plot(
            data,
            tmp_path / "plots",
            formats=formats,
        )


@pytest.mark.parametrize("dpi", [0, -1, True, 1.5])
def test_validates_dpi(tmp_path, dpi):
    data = make_runtime_data([
        make_record("a", "Algorithm A"),
        make_record("b", "Algorithm B"),
    ])

    with pytest.raises(ValueError):
        RuntimeComparisonPlotter.plot(
            data,
            tmp_path / "plots",
            dpi=dpi,
        )


def test_rejects_non_finite_runtime_values(tmp_path):
    data = make_runtime_data([
        make_record("a", "Algorithm A", values=(1.0, float("inf"))),
        make_record("b", "Algorithm B"),
    ])

    with pytest.raises(ValueError, match="finite and non-negative"):
        RuntimeComparisonPlotter.plot(data, tmp_path / "plots")


def test_rejects_duplicate_algorithm_groups_in_one_panel(tmp_path):
    data = make_runtime_data([
        make_record("a", "Algorithm A"),
        make_record("a", "Algorithm A", values=(2.0, 3.0)),
        make_record("b", "Algorithm B"),
    ])

    with pytest.raises(ValueError, match="Duplicate algorithm"):
        RuntimeComparisonPlotter.plot(data, tmp_path / "plots")


def test_requires_two_algorithms_in_campaign_panel_not_globally(tmp_path):
    data = make_runtime_data([
        make_record("a", "Algorithm A", problem_id="p1"),
        make_record("b", "Algorithm B", problem_id="p1"),
        make_record("c", "Algorithm C", problem_id="p2"),
    ])

    result = RuntimeComparisonPlotter.plot(
        data,
        tmp_path / "plots",
        formats=("svg",),
    )

    assert result["summary"]["panel_count"] == 1
    assert result["summary"]["skipped_panel_count"] == 1
    assert result["summary"]["included_trial_count"] == 6
