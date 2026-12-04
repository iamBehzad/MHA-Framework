import json

import numpy as np
import pytest

from mha.diagnostic_plotting import DiagnosticPlotter


def make_trial():
    return {
        "identity": {"trial_id": "trial_7", "seed": 7},
        "configuration": {
            "algorithm_name": "ARDE",
            "problem_name": "Sphere",
        },
        "diagnostics": {
            "optimization_diagnostics": {
                "available": {
                    "search_history": True,
                    "population_fitness": True,
                },
                "search_history": [
                    {"fe": 1, "position": [-1.0, 0.5], "fitness": 1.25, "status": "success"},
                    {"fe": 2, "position": [-0.5, 0.25], "fitness": 0.3125, "status": "success"},
                    {"fe": 3, "position": [0.0, 0.0], "fitness": 0.0, "status": "success"},
                ],
                "population_fitness": [
                    {"iteration": 0, "count": 3, "mean": 4.0, "std": 1.0},
                    {"iteration": 1, "count": 3, "mean": 2.0, "std": 0.5},
                    {"iteration": 2, "count": 3, "mean": 0.5, "std": 0.2},
                ],
            }
        },
        "convergence": [
            {"fe": 1, "best_fitness": 1.25},
            {"fe": 2, "best_fitness": 0.3125},
            {"fe": 3, "best_fitness": 0.0},
        ],
    }


def test_objective_surface_creates_svg_and_png_without_touching_fe(tmp_path):
    calls = []

    def sphere(position):
        calls.append(position.copy())
        return float(np.sum(position**2))

    result = DiagnosticPlotter.plot_objective_surface(
        sphere,
        bounds=((-2, 2), (-3, 3)),
        output_dir=tmp_path,
        name="sphere_2d",
        resolution=12,
    )

    assert result["plot_type"] == "3d_objective_surface"
    assert result["grid_evaluations"] == 144
    assert result["fe_budget_impact"] == 0
    assert len(calls) == 144
    assert (tmp_path / "sphere_2d.svg").is_file()
    assert (tmp_path / "sphere_2d.png").is_file()


@pytest.mark.parametrize(
    "bounds",
    [
        ((-1, 1),),
        ((-1, 1), (-1, 1), (-1, 1)),
        ((1, -1), (-1, 1)),
        ((-1, 1), (0, 0)),
    ],
)
def test_objective_surface_rejects_invalid_two_dimensional_bounds(tmp_path, bounds):
    with pytest.raises(ValueError):
        DiagnosticPlotter.plot_objective_surface(
            lambda x: float(np.sum(x**2)),
            bounds,
            tmp_path,
            resolution=10,
        )


def test_objective_surface_rejects_non_finite_objective_values(tmp_path):
    with pytest.raises(ValueError, match="finite"):
        DiagnosticPlotter.plot_objective_surface(
            lambda x: float("nan"),
            ((-1, 1), (-1, 1)),
            tmp_path,
            resolution=10,
        )


def test_search_history_creates_projection_plot_for_high_dimension_trial(tmp_path):
    trial = make_trial()
    records = trial["diagnostics"]["optimization_diagnostics"]["search_history"]
    for index, record in enumerate(records):
        record["position"] = [float(index), 1.0, float(index + 2)]

    result = DiagnosticPlotter.plot_search_history(
        trial,
        tmp_path,
        dimensions=(0, 2),
        name="history_3d_projection",
    )

    assert result["record_count"] == 3
    assert result["decision_dimension"] == 3
    assert result["projected_dimensions"] == [0, 2]
    assert (tmp_path / "history_3d_projection.svg").is_file()
    assert (tmp_path / "history_3d_projection.png").is_file()


def test_search_history_rejects_invalid_projection_and_non_increasing_fe(tmp_path):
    trial = make_trial()
    with pytest.raises(ValueError, match="different variables"):
        DiagnosticPlotter.plot_search_history(
            trial, tmp_path, dimensions=(1, 1)
        )

    trial["diagnostics"]["optimization_diagnostics"]["search_history"][1]["fe"] = 1
    with pytest.raises(ValueError, match="strictly increasing"):
        DiagnosticPlotter.plot_search_history(trial, tmp_path)


def test_search_history_fitness_coloring_rejects_failed_evaluations(tmp_path):
    trial = make_trial()
    trial["diagnostics"]["optimization_diagnostics"]["search_history"][1].update(
        {"fitness": None, "status": "failed"}
    )
    with pytest.raises(ValueError, match="failed evaluations"):
        DiagnosticPlotter.plot_search_history(
            trial, tmp_path, color_by="fitness"
        )


def test_average_population_fitness_plot_uses_population_std_band(tmp_path):
    result = DiagnosticPlotter.plot_average_population_fitness(
        make_trial(),
        tmp_path,
    )

    assert result["snapshot_count"] == 3
    assert result["show_population_std"] is True
    assert (tmp_path / "average_population_fitness.svg").is_file()
    assert (tmp_path / "average_population_fitness.png").is_file()


def test_single_algorithm_convergence_plots_mean_curve_across_trials(tmp_path):
    record = {
        "algorithm": {"name": "ARDE"},
        "problem": {"name": "Sphere"},
        "minmax": "min",
        "trial_count": 3,
        "summary": [
            {"fe": 1, "mean": 5.0, "median": 5.0, "standard_deviation": 1.0},
            {"fe": 2, "mean": 2.0, "median": 2.0, "standard_deviation": 0.5},
            {"fe": 3, "mean": 0.5, "median": 0.4, "standard_deviation": 0.2},
        ],
    }

    result = DiagnosticPlotter.plot_single_algorithm_convergence(
        record,
        tmp_path,
    )

    assert result["algorithm"] == "ARDE"
    assert result["problem"] == "Sphere"
    assert result["trial_count"] == 3
    assert result["common_max_fe"] == 3
    assert result["show_std"] is True
    assert (tmp_path / "single_convergence_ARDE_Sphere.svg").is_file()
    assert (tmp_path / "single_convergence_ARDE_Sphere.png").is_file()


def test_plot_trial_creates_available_trial_diagnostics(tmp_path):
    result = DiagnosticPlotter.plot_trial(make_trial(), tmp_path)

    assert result["summary"]["plot_count"] == 2
    assert result["summary"]["file_count"] == 4
    assert result["skipped"] == []
    assert len(list(tmp_path.glob("*.svg"))) == 2
    assert len(list(tmp_path.glob("*.png"))) == 2


def test_plot_trial_preserves_seed_in_long_problem_filenames(tmp_path):
    first_trial = make_trial()
    second_trial = make_trial()
    first_trial["identity"]["seed"] = 11
    second_trial["identity"]["seed"] = 22
    long_problem_name = "F202017_Composition_Function_1_10D"
    first_trial["configuration"]["problem_name"] = long_problem_name
    second_trial["configuration"]["problem_name"] = long_problem_name

    first_result = DiagnosticPlotter.plot_trial(first_trial, tmp_path)
    second_result = DiagnosticPlotter.plot_trial(second_trial, tmp_path)

    assert first_result["summary"]["file_count"] == 4
    assert second_result["summary"]["file_count"] == 4

    population_svg_files = sorted(
        tmp_path.glob("average_population_fitness_*.svg")
    )
    population_png_files = sorted(
        tmp_path.glob("average_population_fitness_*.png")
    )

    assert len(population_svg_files) == 2
    assert len(population_png_files) == 2
    assert any("seed_11" in path.stem for path in population_svg_files)
    assert any("seed_22" in path.stem for path in population_svg_files)
    assert len({path.stem for path in population_svg_files}) == 2
    assert all(len(path.stem) <= 72 for path in population_svg_files)


def test_plot_trial_reports_unavailable_diagnostic_streams(tmp_path):
    trial = make_trial()
    trial["diagnostics"]["optimization_diagnostics"]["available"] = {
        "search_history": False,
        "population_fitness": False,
    }

    result = DiagnosticPlotter.plot_trial(trial, tmp_path)

    assert result["summary"]["plot_count"] == 0
    assert result["summary"]["file_count"] == 0
    assert result["skipped"] == ["search_history", "population_fitness"]


def test_plotting_does_not_mutate_trial_payload(tmp_path):
    trial = make_trial()
    original = json.dumps(trial, sort_keys=True)

    DiagnosticPlotter.plot_trial(trial, tmp_path)

    assert json.dumps(trial, sort_keys=True) == original


def test_plotter_rejects_unsupported_format(tmp_path):
    with pytest.raises(ValueError, match="Unsupported"):
        DiagnosticPlotter.plot_search_history(
            make_trial(),
            tmp_path,
            formats=("pdf",),
        )


def test_plot_campaign_creates_trial_diagnostics_and_single_algorithm_curve(tmp_path):
    trial = make_trial()
    campaign = {
        "campaign_id": "campaign_demo",
        "experiments": [
            {
                "experiment_id": "experiment_1",
                "trials": [trial],
            }
        ],
    }
    convergence_data = {
        "records": [
            {
                "algorithm": {"name": "ARDE"},
                "problem": {"name": "Sphere"},
                "minmax": "min",
                "trial_count": 1,
                "summary": [
                    {"fe": 1, "mean": 1.25, "median": 1.25, "standard_deviation": None},
                    {"fe": 2, "mean": 0.3125, "median": 0.3125, "standard_deviation": None},
                    {"fe": 3, "mean": 0.0, "median": 0.0, "standard_deviation": None},
                ],
            }
        ]
    }

    result = DiagnosticPlotter.plot_campaign(
        campaign,
        convergence_data,
        tmp_path,
    )

    assert result["summary"]["trial_count_with_diagnostics"] == 1
    assert result["summary"]["single_convergence_plot_count"] == 1
    assert result["summary"]["total_plot_file_count"] == 6
    assert result["skipped_trials"] == []
    assert result["skipped_convergence"] == []


def test_campaign_diagnostics_require_and_respect_proposed_algorithm_selection(tmp_path):
    proposed = make_trial()
    baseline = make_trial()
    baseline["identity"]["trial_id"] = "trial_8"
    baseline["identity"]["seed"] = 8
    baseline["configuration"]["algorithm_name"] = "DE"

    campaign = {
        "campaign_id": "multi_algorithm_campaign",
        "experiments": [
            {
                "experiment_id": "experiment_1",
                "trials": [proposed, baseline],
            }
        ],
    }
    convergence_data = {
        "records": [
            {
                "algorithm": {"name": name},
                "problem": {"name": "Sphere"},
                "minmax": "min",
                "trial_count": 1,
                "summary": [
                    {"fe": 1, "mean": 1.0, "median": 1.0, "standard_deviation": None},
                    {"fe": 2, "mean": 0.5, "median": 0.5, "standard_deviation": None},
                ],
            }
            for name in ("ARDE", "DE")
        ]
    }

    with pytest.raises(ValueError, match="diagnostic_algorithm"):
        DiagnosticPlotter.plot_campaign(
            campaign,
            convergence_data,
            tmp_path / "ambiguous",
        )

    result = DiagnosticPlotter.plot_campaign(
        campaign,
        convergence_data,
        tmp_path / "selected",
        diagnostic_algorithm="ARDE",
    )

    assert result["diagnostic_algorithm"] == "ARDE"
    assert result["summary"]["trial_count_with_diagnostics"] == 1
    assert result["summary"]["single_convergence_plot_count"] == 1
    assert result["trial_diagnostics"][0]["seed"] == 7
    assert result["single_algorithm_convergence"][0]["algorithm"] == "ARDE"

