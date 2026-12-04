import json
from pathlib import Path

import pytest

from mha.plotting import ConvergencePlotter


def make_record(
    algorithm,
    values,
    *,
    problem_id='{"name":"Sphere"}',
    problem_name="Sphere",
    protocol=None,
    minmax="min",
):
    protocol = protocol or {
        "budget": {
            "type": "function_evaluations",
            "max_fe": 100,
            "termination_policy": "mealpy_native",
        },
        "reproducibility": {"seed_policy": "fixed"},
        "epoch_limit": 20,
    }
    return {
        "group_id": f"{algorithm}-{problem_name}",
        "algorithm_id": json.dumps({"name": algorithm}),
        "algorithm": {"name": algorithm},
        "problem_id": problem_id,
        "problem": {
            "name": problem_name,
            "minmax": minmax,
        },
        "protocol": protocol,
        "minmax": minmax,
        "common_max_fe": len(values),
        "trial_count": 2,
        "trials": [],
        "summary": [
            {
                "fe": index,
                "mean": value,
                "standard_deviation": 0.5,
            }
            for index, value in enumerate(values, start=1)
        ],
    }


def make_convergence(records):
    return {
        "campaign_id": "campaign_plot_test",
        "records": records,
        "exclusions": [],
        "summary": {},
    }


def test_creates_svg_and_png_comparison_for_compatible_algorithms(tmp_path):
    convergence = make_convergence([
        make_record("ARDE", [10.0, 8.0, 6.0, 5.0]),
        make_record("DE", [12.0, 9.0, 7.0]),
    ])

    result = ConvergencePlotter.plot_campaign(
        convergence,
        tmp_path,
    )

    assert result["summary"]["file_count"] == 2
    assert result["summary"]["skipped_group_count"] == 0
    assert {item["format"] for item in result["files"]} == {"svg", "png"}
    # Both algorithms are restricted to the common FE range.
    assert {item["common_max_fe"] for item in result["files"]} == {3}
    assert all(Path(item["path"]).is_file() for item in result["files"])
    assert all(Path(item["path"]).stat().st_size > 0 for item in result["files"])


def test_does_not_compare_algorithms_with_different_protocols(tmp_path):
    first = make_record("ARDE", [5.0, 4.0])
    second_protocol = {
        "budget": {
            "type": "function_evaluations",
            "max_fe": 200,
            "termination_policy": "mealpy_native",
        },
        "reproducibility": {"seed_policy": "fixed"},
        "epoch_limit": 20,
    }
    second = make_record("DE", [6.0, 3.0], protocol=second_protocol)

    result = ConvergencePlotter.plot_campaign(
        make_convergence([first, second]),
        tmp_path,
    )

    assert result["summary"]["file_count"] == 0
    assert result["summary"]["skipped_group_count"] == 2
    assert all("Fewer than two algorithms" in item["reason"]
               for item in result["skipped_groups"])


def test_skips_single_algorithm_group(tmp_path):
    result = ConvergencePlotter.plot_campaign(
        make_convergence([make_record("ARDE", [5.0, 4.0])]),
        tmp_path,
    )

    assert result["files"] == []
    assert result["skipped_groups"][0]["reason"].startswith("Fewer than two")


def test_rejects_duplicate_algorithm_records_in_same_group(tmp_path):
    result = ConvergencePlotter.plot_campaign(
        make_convergence([
            make_record("ARDE", [5.0, 4.0]),
            make_record("ARDE", [4.0, 3.0]),
        ]),
        tmp_path,
    )

    assert result["files"] == []
    assert "Duplicate algorithm" in result["skipped_groups"][0]["reason"]


@pytest.mark.parametrize("formats", [(), ("pdf",), ("png", "PNG"), "svg"])
def test_validates_output_formats(tmp_path, formats):
    with pytest.raises((TypeError, ValueError)):
        ConvergencePlotter.plot_campaign(
            make_convergence([]),
            tmp_path,
            formats=formats,
        )


def test_log_scale_renders_positive_fitness_values(tmp_path):
    result = ConvergencePlotter.plot_campaign(
        make_convergence([
            make_record("ARDE", [100.0, 10.0, 1.0]),
            make_record("DE", [80.0, 20.0, 2.0]),
        ]),
        tmp_path,
        formats=("svg",),
        y_scale="log",
    )

    assert result["summary"]["file_count"] == 1
    assert result["y_scale"] == "log"
    assert result["files"][0]["y_scale"] == "log"
    assert "_log.svg" in result["files"][0]["path"]
    assert Path(result["files"][0]["path"]).is_file()


def test_log_scale_skips_group_with_non_positive_mean_fitness(tmp_path):
    result = ConvergencePlotter.plot_campaign(
        make_convergence([
            make_record("ARDE", [10.0, 0.0, 1.0]),
            make_record("DE", [12.0, 3.0, 2.0]),
        ]),
        tmp_path,
        formats=("svg",),
        y_scale="log",
    )

    assert result["files"] == []
    assert result["summary"]["plot_group_count"] == 0
    assert "strictly positive" in result["skipped_groups"][0]["reason"]


def test_log_scale_omits_only_invalid_standard_deviation_band(tmp_path):
    first = make_record("ARDE", [2.0, 3.0])
    first["summary"][0]["standard_deviation"] = 2.5
    result = ConvergencePlotter.plot_campaign(
        make_convergence([
            first,
            make_record("DE", [3.0, 4.0]),
        ]),
        tmp_path,
        formats=("svg",),
        y_scale="log",
    )

    assert result["summary"]["file_count"] == 1
    assert result["warnings"][0]["type"] == "standard_deviation_band_omitted"
    assert Path(result["files"][0]["path"]).is_file()


def test_log_scale_annotates_omitted_standard_deviation_band(tmp_path, monkeypatch):
    from matplotlib import rcParams

    monkeypatch.setitem(rcParams, "svg.fonttype", "none")
    first = make_record("ARDE", [2.0, 3.0])
    first["summary"][0]["standard_deviation"] = 2.5
    result = ConvergencePlotter.plot_campaign(
        make_convergence([
            first,
            make_record("DE", [3.0, 4.0]),
        ]),
        tmp_path,
        formats=("svg",),
        y_scale="log",
        show_std=True,
    )

    assert result["summary"]["file_count"] == 1
    svg = Path(result["files"][0]["path"]).read_text(encoding="utf-8")
    assert "Standard-deviation band omitted for ARDE" in svg
    assert "mean" in svg
    assert "std" in svg


def test_log_scale_can_disable_standard_deviation_bands(tmp_path, monkeypatch):
    from matplotlib import rcParams

    monkeypatch.setitem(rcParams, "svg.fonttype", "none")
    first = make_record("ARDE", [2.0, 3.0])
    first["summary"][0]["standard_deviation"] = 2.5
    result = ConvergencePlotter.plot_campaign(
        make_convergence([
            first,
            make_record("DE", [3.0, 4.0]),
        ]),
        tmp_path,
        formats=("svg",),
        y_scale="log",
        show_std=False,
    )

    assert result["summary"]["file_count"] == 1
    assert result["warnings"] == []
    svg = Path(result["files"][0]["path"]).read_text(encoding="utf-8")
    assert "Standard-deviation band omitted" not in svg


def test_rejects_unknown_y_scale(tmp_path):
    with pytest.raises(ValueError, match="y_scale"):
        ConvergencePlotter.plot_campaign(
            make_convergence([]),
            tmp_path,
            y_scale="symlog",
        )


def test_rejects_invalid_plotting_options(tmp_path):
    with pytest.raises(TypeError):
        ConvergencePlotter.plot_campaign(
            make_convergence([]),
            tmp_path,
            show_std=1,
        )

    with pytest.raises(ValueError):
        ConvergencePlotter.plot_campaign(
            make_convergence([]),
            tmp_path,
            dpi=0,
        )


def test_rejects_incomplete_summary_on_common_fe_support(tmp_path):
    first = make_record("ARDE", [5.0, 4.0])
    second = make_record("DE", [6.0, 3.0])
    second["summary"] = [second["summary"][1]]

    with pytest.raises(ValueError, match="common FE range"):
        ConvergencePlotter.plot_campaign(
            make_convergence([first, second]),
            tmp_path,
        )


def test_creates_separate_plots_for_different_problems(tmp_path):
    result = ConvergencePlotter.plot_campaign(
        make_convergence([
            make_record("ARDE", [5.0, 4.0], problem_id="sphere", problem_name="Sphere"),
            make_record("DE", [6.0, 3.0], problem_id="sphere", problem_name="Sphere"),
            make_record("ARDE", [8.0, 7.0], problem_id="rastrigin", problem_name="Rastrigin"),
            make_record("DE", [9.0, 6.0], problem_id="rastrigin", problem_name="Rastrigin"),
        ]),
        tmp_path,
        formats=("svg",),
    )

    assert result["summary"]["file_count"] == 2
    assert {item["problem"] for item in result["files"]} == {"Sphere", "Rastrigin"}
