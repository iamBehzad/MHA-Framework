from copy import deepcopy

from openpyxl import load_workbook
import pytest

from mha.excel_exporter import ExcelExporter


def make_inputs():
    campaign = {
        "campaign_id": "campaign_test",
        "summary": {
            "experiment_count": 1,
            "complete_experiments": 1,
            "incomplete_experiments": 0,
            "loaded_trials": 2,
            "load_errors": 0,
            "discovery_errors": 0,
        },
        "experiments": [{
            "campaign_id": "campaign_test",
            "experiment_id": "exp_a_sphere",
            "metadata": {
                "algorithm": {
                    "name": "A",
                    "class": "AlgorithmA",
                    "module": "tests.fake",
                    "package": {"name": "mealpy", "version": "3.0.3"},
                    "parameters": {"epoch": 10, "pop_size": 5},
                },
                "problem": {
                    "name": "Sphere",
                    "category": "benchmark",
                    "objective": "sphere",
                    "minmax": "min",
                    "dimension": 2,
                    "bounds": {"lower": -5.0, "upper": 5.0},
                },
                "budget": {
                    "type": "function_evaluations",
                    "max_fe": 100,
                    "termination_policy": "mealpy_native",
                },
                "trials": {"seeds": [11, 22]},
            },
            "experiment_result": {
                "status": "completed",
                "execution_summary": {"successful_trials": 2},
            },
            "audit": {"is_complete": True, "warnings": []},
            "load_errors": [],
            "trials": [{
                "identity": {"trial_id": "trial_11", "seed": 11},
                "execution": {"status": "success", "runtime_seconds": 1.25},
                "optimization": {"best_fitness": 0.1, "best_solution": [0.1, 0.2]},
                "budget": {"requested_fe": 100, "actual_fe": 100, "internal_fe": 100},
                "diagnostics": {"tracker_best_fitness": 0.1, "tracker_fe_count": 100},
                "error": None,
            }],
        }],
    }

    # Keep campaign trials genuinely paired for publication Wilcoxon tests.
    campaign["experiments"][0]["trials"].append({
        "identity": {"trial_id": "trial_22", "seed": 22},
        "execution": {"status": "success", "runtime_seconds": 1.30},
        "optimization": {"best_fitness": 0.2, "best_solution": [0.2, 0.3]},
        "budget": {"requested_fe": 100, "actual_fe": 100, "internal_fe": 100},
        "diagnostics": {"tracker_best_fitness": 0.2, "tracker_fe_count": 100},
        "error": None,
    })
    experiment_b = deepcopy(campaign["experiments"][0])
    experiment_b["experiment_id"] = "exp_b_sphere"
    experiment_b["metadata"]["algorithm"]["name"] = "B"
    experiment_b["trials"][0]["optimization"]["best_fitness"] = 0.3
    experiment_b["trials"][1]["optimization"]["best_fitness"] = 0.4
    experiment_b["trials"][0]["identity"]["trial_id"] = "b_trial_11"
    experiment_b["trials"][1]["identity"]["trial_id"] = "b_trial_22"
    campaign["experiments"].append(experiment_b)

    aggregation = {
        "campaign_id": "campaign_test",
        "summary": {
            "group_count": 2,
            "expected_trials": 4,
            "loaded_trials": 4,
            "successful_trials": 4,
            "rejected_experiments": 0,
        },
        "aggregation_errors": [],
        "records": [
            {
                "algorithm": {"name": "A"},
                "problem": {"name": "Sphere", "objective": "sphere", "minmax": "min", "dimension": 2},
                "expected_trial_count": 2,
                "loaded_trial_count": 2,
                "successful_trial_count": 2,
                "trial_counts": {"success": 2, "failed": 0, "cancelled": 0, "interrupted": 0},
                "mean_fitness": 0.15,
                "standard_deviation_fitness": 0.07,
                "median_fitness": 0.15,
                "minimum_fitness": 0.1,
                "maximum_fitness": 0.2,
                "iqr_fitness": 0.05,
                "best_fitness": 0.1,
                "worst_fitness": 0.2,
                "seeds": [11, 22],
                "complete_experiment_count": 1,
                "incomplete_experiment_count": 0,
                "unknown_audit_experiment_count": 0,
            },
            {
                "algorithm": {"name": "B"},
                "problem": {"name": "Sphere", "objective": "sphere", "minmax": "min", "dimension": 2},
                "expected_trial_count": 2,
                "loaded_trial_count": 2,
                "successful_trial_count": 2,
                "trial_counts": {"success": 2, "failed": 0, "cancelled": 0, "interrupted": 0},
                "mean_fitness": 0.25,
                "standard_deviation_fitness": 0.09,
                "median_fitness": 0.25,
                "minimum_fitness": 0.2,
                "maximum_fitness": 0.3,
                "iqr_fitness": 0.05,
                "best_fitness": 0.2,
                "worst_fitness": 0.3,
                "seeds": [11, 22],
                "complete_experiment_count": 1,
                "incomplete_experiment_count": 0,
                "unknown_audit_experiment_count": 0,
            },
        ],
    }

    comparison = {
        "campaign_id": "campaign_test",
        "statistic": "mean_fitness",
        "algorithms": {"alg_a": {"name": "A"}, "alg_b": {"name": "B"}},
        "problems": {"problem_sphere": {"name": "Sphere", "objective": "sphere", "minmax": "min"}},
        "fitness_matrix": {"problem_sphere": {"alg_a": 0.1, "alg_b": 0.2}},
        "complete_matrix": {"problem_sphere": {"alg_a": 0.1, "alg_b": 0.2}},
        "problem_eligibility": [{
            "problem_id": "problem_sphere",
            "is_complete": True,
            "missing_algorithms": [],
            "algorithms_without_success": [],
            "audit_incomplete_algorithms": [],
            "protocol_mismatch": False,
            "seed_mismatch": False,
            "reasons": [],
        }],
    }

    statistics = {
        "friedman": {
            "test": "friedman", "status": "available", "problem_count": 3,
            "algorithm_count": 4, "statistic": 8.0, "p_value": 0.04,
            "degrees_of_freedom": 3, "kendall_w": 0.8, "significant": True,
            "reason": None,
        },
        "wilcoxon": {
            "status": "available",
            "comparisons": {
                "alg_a__vs__alg_b": {
                    "algorithm_a": "alg_a", "algorithm_b": "alg_b",
                    "status": "available", "statistic": 0.0, "p_value": 0.05,
                    "holm_adjusted_p_value": 0.1, "significant_uncorrected": True,
                    "significant_holm": False, "median_rank_difference_a_minus_b": -1.0,
                },
            },
            "holm": {"comparisons": {"alg_a__vs__alg_b": {"holm_order": 1}}},
        },
        "nemenyi": {
            "comparisons": {
                "alg_a__vs__alg_b": {
                    "algorithm_a": "alg_a", "algorithm_b": "alg_b",
                    "average_rank_difference": 1.0, "q_statistic": 2.0,
                    "p_value": 0.04, "significant": True, "status": "available",
                },
            },
        },
        "critical_difference_diagram": {
            "status": "available",
            "critical_difference": 1.2,
            "average_ranks": [
                {"algorithm_id": "alg_a", "average_rank": 1.0},
                {"algorithm_id": "alg_b", "average_rank": 2.0},
            ],
            "groups": [{"algorithms": ["alg_a", "alg_b"], "start_rank": 1.0, "end_rank": 2.0}],
        },
        "pairwise_win_tie_loss": {
            "comparisons": {
                "alg_a__vs__alg_b": {
                    "algorithm_a": "alg_a", "algorithm_b": "alg_b", "algorithm_a_wins": 2, "ties": 0,
                    "algorithm_b_wins": 1, "problem_count": 3,
                },
            },
        },
    }

    convergence = {
        "records": [{
            "algorithm": {"name": "A"},
            "problem": {"name": "Sphere"},
            "trial_count": 1,
            "summary": [{
                "fe": 1, "mean": 1.0, "median": 1.0, "standard_deviation": None,
                "minimum": 1.0, "maximum": 1.0, "q1": 1.0, "q3": 1.0, "iqr": 0.0,
            }],
            "trials": [{
                "trial_id": "trial_11", "seed": 11,
                "curve": [{"fe": 1, "best_fitness": 1.0}],
            }],
        }],
    }
    return campaign, aggregation, comparison, statistics, convergence


def test_export_writes_concise_sheets_and_highlights_best_results(tmp_path):
    campaign, aggregation, comparison, statistics, convergence = make_inputs()
    output = ExcelExporter.export(
        tmp_path / "report.xlsx",
        campaign,
        aggregation,
        mean_comparison=comparison,
        mean_statistics=statistics,
        convergence=convergence,
    )

    assert output.exists()
    workbook = load_workbook(output, data_only=True)

    expected = {
        "Campaign Summary",
        "Experiment Metadata",
        "Trial Results",
        "Descriptive Stats",
        "Mean Comparison",
        "Mean Eligibility",
        "Mean Friedman",
        "Mean Wilcoxon Holm",
        "Mean Nemenyi",
        "Mean CD Summary",
        "Mean Win Tie Loss",
        "Convergence Summary",
        "Convergence Trials",
        "Publication Descriptive",
        "Pairwise Wilcoxon",
        "Friedman Ranks",
        "Performance Summary",
    }
    assert expected.issubset(set(workbook.sheetnames))

    assert workbook["Trial Results"].max_column == 8
    assert workbook["Trial Results"]["G2"].value == 0.1
    assert workbook["Experiment Metadata"].max_column == 11
    assert workbook["Descriptive Stats"].max_column == 9
    assert workbook["Descriptive Stats"]["D2"].value == 0.15
    assert workbook["Mean Comparison"].max_column == 4
    assert workbook["Mean Comparison"]["C2"].value == 0.1
    assert workbook["Mean Friedman"].max_column == 7
    assert workbook["Mean Friedman"]["F2"].value == 0.04
    assert workbook["Mean Wilcoxon Holm"].max_column == 5
    assert workbook["Mean Wilcoxon Holm"]["A2"].value == "A vs B"
    assert workbook["Mean Nemenyi"].max_column == 7
    assert workbook["Mean Nemenyi"]["A2"].value == "A vs B"
    assert workbook["Mean Nemenyi"]["F2"].value == "available"
    assert workbook["Mean CD Summary"]["A4"].value == "Average Rank: A"
    assert workbook["Mean CD Summary"]["B3"].value == 1.2
    assert workbook["Mean Win Tie Loss"].max_column == 5
    assert workbook["Mean Win Tie Loss"]["A2"].value == "A vs B"
    assert workbook["Convergence Summary"].max_column == 8
    assert workbook["Convergence Trials"].max_column == 5
    assert workbook["Publication Descriptive"].max_column == 4
    assert workbook["Publication Descriptive"]["B2"].value == "Best"
    assert workbook["Publication Descriptive"]["C2"].value == 0.1
    assert workbook["Pairwise Wilcoxon"]["H2"].value == "available"
    assert workbook["Friedman Ranks"]["A1"].value == "Algorithm"
    assert workbook["Friedman Ranks"]["B1"].value == "Friedman Average Rank"
    assert workbook["Friedman Ranks"]["C1"].value == "Friedman Rank"
    assert workbook["Friedman Ranks"]["A2"].value == "A"
    assert workbook["Performance Summary"]["G2"].value == 200

    styled = load_workbook(output, data_only=False)
    assert styled["Mean Comparison"]["C2"].font.bold is True
    assert styled["Descriptive Stats"]["D2"].font.bold is True
    assert styled["Descriptive Stats"]["F2"].font.bold is True
    assert styled["Performance Summary"]["C2"].font.bold is True
    assert styled["Performance Summary"]["D2"].font.bold is True
    assert styled["Performance Summary"]["E2"].font.bold is True
    assert styled["Performance Summary"]["C3"].font.bold is False
    assert styled["Performance Summary"]["D3"].font.bold is False
    assert styled["Performance Summary"]["E3"].font.bold is False


def test_export_explains_unavailable_nemenyi(tmp_path):
    campaign, aggregation, comparison, statistics, _ = make_inputs()
    statistics["friedman"]["significant"] = False
    statistics["nemenyi"] = {
        "status": "not_available",
        "reason": "Friedman omnibus test was not significant.",
        "comparisons": {},
    }
    statistics["critical_difference_diagram"] = {
        "status": "not_available",
        "reason": "Nemenyi result is not available; CD diagram was not generated.",
        "critical_difference": None,
        "average_ranks": [],
        "groups": [],
    }

    output = ExcelExporter.export(
        tmp_path / "unavailable.xlsx",
        campaign,
        aggregation,
        mean_comparison=comparison,
        mean_statistics=statistics,
    )
    workbook = load_workbook(output, data_only=True)
    sheet = workbook["Mean Nemenyi"]
    assert sheet.max_row == 2
    assert sheet["F2"].value == "not_available"
    assert sheet["G2"].value == "Friedman omnibus test was not significant."
    assert workbook["Mean CD Summary"]["B2"].value == "not_available"


def test_export_supports_missing_optional_analysis_outputs(tmp_path):
    campaign, aggregation, *_ = make_inputs()
    output = ExcelExporter.export(
        tmp_path / "minimal",
        campaign,
        aggregation,
    )

    assert output.suffix == ".xlsx"
    workbook = load_workbook(output, read_only=True)
    assert workbook.sheetnames == [
        "Publication Descriptive",
        "Pairwise Wilcoxon",
        "Friedman Ranks",
        "Performance Summary",
        "Campaign Summary",
        "Experiment Metadata",
        "Trial Results",
        "Descriptive Stats",
    ]


def test_export_validates_required_inputs(tmp_path):
    with pytest.raises(TypeError, match="campaign"):
        ExcelExporter.export(tmp_path / "bad.xlsx", [], {})

    campaign, *_ = make_inputs()
    with pytest.raises(TypeError, match="aggregation"):
        ExcelExporter.export(tmp_path / "bad.xlsx", campaign, [])
