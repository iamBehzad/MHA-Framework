
import json

from mha.analysis import AnalysisEngine
from mha.aggregation import ResultAggregator
from mha.comparison import ComparisonBuilder
from mha.core import ExperimentResult, TrialResult
from mha.execution import ExperimentRunner
from mha.statistics import StatisticalAnalyzer
from mha.storage import ResultStore
from mha.reporting import ConvergenceAnalyzer


CAMPAIGN_ID = "campaign_analysis_integration"
SEEDS = [11, 22, 33]

ALGORITHMS = [
    {
        "name": "AlgorithmA",
        "module": "synthetic.integration",
        "class": "AlgorithmA",
    },
    {
        "name": "AlgorithmB",
        "module": "synthetic.integration",
        "class": "AlgorithmB",
    },
    {
        "name": "AlgorithmC",
        "module": "synthetic.integration",
        "class": "AlgorithmC",
    },
]

PROBLEMS = [
    {
        "name": "Problem_1",
        "objective": "Objective_1",
        "minmax": "min",
    },
    {
        "name": "Problem_2",
        "objective": "Objective_2",
        "minmax": "min",
    },
    {
        "name": "Problem_3",
        "objective": "Objective_3",
        "minmax": "min",
    },
    {
        "name": "Problem_4",
        "objective": "Objective_4",
        "minmax": "max",
    },
    {
        "name": "Problem_5",
        "objective": "Objective_5",
        "minmax": "max",
    },
]

ENVIRONMENT = {
    "python": {
        "version": "3.11.0",
        "implementation": "CPython",
    },
    "packages": {
        "mealpy": "3.0.3",
        "numpy": "1.26.0",
        "scipy": "1.16.3",
    },
    "system": {
        "os": "Windows",
        "platform": "Windows-10",
        "architecture": "AMD64",
    },
}


def make_metadata(algorithm, problem, experiment_id):
    return {
        "schema_version": "1.0",
        "experiment": {
            "id": experiment_id,
            "name": f"{algorithm['name']} on {problem['name']}",
            "description": "Synthetic analysis integration test",
            "campaign_id": CAMPAIGN_ID,
            "created_at": "2026-12-04T10:00:00+00:00",
        },
        "algorithm": {
            "name": algorithm["name"],
            "module": algorithm["module"],
            "class": algorithm["class"],
            "package": {
                "name": "mealpy",
                "version": "3.0.3",
            },
            "parameters": {
                "epoch": 10,
                "pop_size": 5,
            },
            "source": None,
        },
        "problem": {
            "name": problem["name"],
            "category": "benchmark",
            "objective": problem["objective"],
            "minmax": problem["minmax"],
            "dimension": 2,
            "bounds": {
                "lower": -5.0,
                "upper": 5.0,
            },
            "metadata": {},
        },
        "budget": {
            "type": "function_evaluations",
            "max_fe": 10,
            "termination_policy": "mealpy_native",
        },
        "trials": {
            "seeds": SEEDS.copy(),
        },
        "execution": {
            "mode": "sequential",
            "n_jobs": 1,
            "optimizer_mode": "single",
        },
        "reproducibility": {
            "seed_policy": "per_trial",
            "seed_control": "mealpy_optimizer",
            "rng_policy": "algorithm_dependent",
            "verification": "not_verified",
        },
        "environment": ENVIRONMENT,
    }


def make_fitness(algorithm_index, problem_index, minmax, seed):
    """
    Produce deterministic synthetic fitness values.

    Algorithm A is best, B is second, and C is worst
    on every problem, after accounting for min/max direction.
    """

    seed_offsets = {
        11: 0.0,
        22: 0.01,
        33: -0.01,
    }

    offset = seed_offsets[seed]
    problem_offset = problem_index * 100.0

    if minmax == "min":
        base_values = [
            1.0,
            2.0,
            3.0,
        ]
    else:
        base_values = [
            30.0,
            20.0,
            10.0,
        ]

    return (
        problem_offset
        + base_values[algorithm_index]
        + offset
    )


def make_trial(
    experiment_id,
    algorithm,
    problem,
    algorithm_index,
    problem_index,
    seed,
):
    minmax = problem["minmax"]

    fitness = make_fitness(
        algorithm_index=algorithm_index,
        problem_index=problem_index,
        minmax=minmax,
        seed=seed,
    )

    if minmax == "min":
        convergence = [
            {"fe": 1, "best_fitness": fitness + 0.2},
            {"fe": 2, "best_fitness": fitness + 0.1},
            {"fe": 3, "best_fitness": fitness},
        ]
    else:
        convergence = [
            {"fe": 1, "best_fitness": fitness - 0.2},
            {"fe": 2, "best_fitness": fitness - 0.1},
            {"fe": 3, "best_fitness": fitness},
        ]

    result = TrialResult(
        identity={
            "experiment_id": experiment_id,
            "trial_id": f"trial_{seed}",
            "seed": seed,
        },
        configuration={
            "algorithm_name": algorithm["name"],
            "problem_name": problem["name"],
            "minmax": minmax,
        },
        execution={
            "status": "success",
            "start_timestamp": "2026-12-04T10:00:00+00:00",
            "end_timestamp": "2026-12-04T10:00:01+00:00",
            "runtime": 1.0,
        },
        optimization={
            "best_fitness": fitness,
            "best_solution": [0.1, 0.2],
        },
        budget={
            "requested_fe": 10,
            "actual_fe": 3,
            "internal_fe": 3,
        },
        convergence=convergence,
        environment=ENVIRONMENT,
    )

    return result.to_dict()


def make_experiment_result(experiment_id):
    references = [
        {
            "trial_id": f"trial_{seed}",
            "seed": seed,
            "status": "success",
            "result_file": f"trials/trial_{seed}.json",
        }
        for seed in SEEDS
    ]

    result = ExperimentResult(
        experiment_id=experiment_id,
        status="completed",
        execution_summary={
            "total_trials": len(SEEDS),
            "finished_trials": len(SEEDS),
            "successful_trials": len(SEEDS),
            "failed_trials": 0,
            "cancelled_trials": 0,
            "interrupted_trials": 0,
        },
        timing={
            "start_timestamp": "2026-12-04T10:00:00+00:00",
            "end_timestamp": "2026-12-04T10:00:05+00:00",
            "runtime": 5.0,
        },
        trial_results=references,
        artifacts={
            "trial_directory": "trials",
        },
    )

    return result.to_dict()


def snapshot_files(root_dir):
    return {
        path.relative_to(root_dir).as_posix(): path.read_bytes()
        for path in root_dir.rglob("*")
        if path.is_file()
    }


def test_full_analysis_pipeline_without_optimizer_execution(tmp_path):
    # ---------------------------------------------------------
    # 1. Prepare isolated storage
    # ---------------------------------------------------------

    root_dir = tmp_path / "integration_results"

    store = ResultStore(root_dir=root_dir)

    experiment_count = 0

    # ---------------------------------------------------------
    # 2. Create and persist synthetic experiments
    # ---------------------------------------------------------

    for algorithm_index, algorithm in enumerate(ALGORITHMS):

        for problem_index, problem in enumerate(PROBLEMS):

            experiment_id = (
                f"exp_{algorithm['name'].lower()}_"
                f"{problem['name'].lower()}"
            )

            metadata = make_metadata(
                algorithm=algorithm,
                problem=problem,
                experiment_id=experiment_id,
            )

            # Validate against the actual execution metadata contract.
            metadata = ExperimentRunner._validate_metadata(metadata)

            store.save_metadata(metadata)

            for seed in SEEDS:
                trial = make_trial(
                    experiment_id=experiment_id,
                    algorithm=algorithm,
                    problem=problem,
                    algorithm_index=algorithm_index,
                    problem_index=problem_index,
                    seed=seed,
                )

                store.save_trial(
                    trial,
                    CAMPAIGN_ID,
                )

            experiment_result = make_experiment_result(
                experiment_id
            )

            store.save_experiment_result(
                experiment_result,
                CAMPAIGN_ID,
            )

            experiment_count += 1

    assert experiment_count == 15

    # 15 experiments * (1 metadata + 1 experiment result + 3 trials)
    assert len(snapshot_files(root_dir)) == 75

    # ---------------------------------------------------------
    # 3. Capture persisted files before analysis
    # ---------------------------------------------------------

    original_snapshot = snapshot_files(root_dir)

    # ---------------------------------------------------------
    # 4. Load campaign through AnalysisEngine
    # ---------------------------------------------------------

    analysis_engine = AnalysisEngine(store=store)

    campaign = analysis_engine.load_campaign(CAMPAIGN_ID)

    assert campaign["summary"]["experiment_count"] == 15
    assert campaign["summary"]["loaded_trials"] == 45

    assert len(campaign["experiments"]) == 15

    for experiment in campaign["experiments"]:
        assert experiment["audit"]["is_complete"] is True
        assert experiment["load_errors"] == []
        assert len(experiment["trials"]) == 3

    # ---------------------------------------------------------
    # 5. Analyze convergence from the loaded campaign
    # ---------------------------------------------------------

    convergence = ConvergenceAnalyzer.analyze_campaign(campaign)

    assert convergence["campaign_id"] == CAMPAIGN_ID
    assert convergence["summary"]["group_count"] == 15
    assert convergence["summary"]["included_trial_count"] == 45
    assert convergence["summary"]["excluded_record_count"] == 0

    assert len(convergence["records"]) == 15

    for record in convergence["records"]:
        assert record["trial_count"] == 3
        assert record["common_max_fe"] == 3
        assert [point["fe"] for point in record["summary"]] == [1, 2, 3]
        assert all(point["trial_count"] == 3 for point in record["summary"])

    # ---------------------------------------------------------
    # 6. Aggregate campaign results
    # ---------------------------------------------------------

    aggregation = ResultAggregator.aggregate_campaign(
        campaign
    )

    assert len(aggregation["records"]) == 15

    # Every algorithm/problem combination must have one record.
    assert aggregation["summary"]["group_count"] == 15

    # ---------------------------------------------------------
    # 7. Build algorithm comparison
    # ---------------------------------------------------------

    comparison = ComparisonBuilder.build(
        aggregation,
        statistic="mean_fitness",
    )

    assert comparison["summary"]["algorithm_count"] == 3
    assert comparison["summary"]["problem_count"] == 5
    assert comparison["summary"]["complete_problem_count"] == 5
    assert comparison["summary"]["statistical_block_count"] == 5

    assert len(comparison["complete_matrix"]) == 5

    # ---------------------------------------------------------
    # 8. Prepare statistical input
    # ---------------------------------------------------------

    prepared = StatisticalAnalyzer.prepare(
        comparison
    )

    assert len(prepared["algorithm_ids"]) == 3
    assert len(prepared["problem_ids"]) == 5
    assert len(prepared["rank_matrix"]) == 5

    for row in prepared["rank_matrix"]:
        assert sorted(row) == [1.0, 2.0, 3.0]

    # ---------------------------------------------------------
    # 9. Run the complete statistical suite
    # ---------------------------------------------------------

    statistical_results = StatisticalAnalyzer.analyze(
        prepared
    )

    assert statistical_results["friedman"]["status"] == "available"
    assert statistical_results["friedman"]["significant"] is True

    assert statistical_results["wilcoxon"]["status"] == "available"
    assert statistical_results["nemenyi"]["status"] == "available"

    assert (
        statistical_results["critical_difference_diagram"]["status"]
        == "available"
    )

    assert (
        statistical_results["pairwise_win_tie_loss"]["status"]
        == "available"
    )

    # ---------------------------------------------------------
    # 10. Verify JSON serialization
    # ---------------------------------------------------------

    outputs = {
        "campaign": campaign,
        "convergence": convergence,
        "aggregation": aggregation,
        "comparison": comparison,
        "prepared": prepared,
        "statistical_results": statistical_results,
    }

    for name, output in outputs.items():
        serialized = json.dumps(
            output,
            ensure_ascii=False,
            allow_nan=False,
        )

        assert isinstance(serialized, str), name

    # ---------------------------------------------------------
    # 11. Verify analysis did not modify persisted results
    # ---------------------------------------------------------

    final_snapshot = snapshot_files(root_dir)

    assert final_snapshot == original_snapshot
