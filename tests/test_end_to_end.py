
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
from mealpy import DE
from mha.optimizers import ARDE

from mha.algorithms import AlgorithmRegistry
from mha.analysis import AnalysisEngine
from mha.aggregation import ResultAggregator
from mha.comparison import ComparisonBuilder
from mha.core import OptimizationProblem
from mha.execution import ExperimentRunner, TrialRunner
from mha.reporting import ConvergenceAnalyzer
from mha.statistics import StatisticalAnalyzer
from mha.storage import ResultStore
from mha.validation import ResultValidator


# ---------------------------------------------------------
# Test configuration
# ---------------------------------------------------------

CAMPAIGN_ID = "e2e_sphere_campaign"
EXPERIMENT_ID = "e2e_de_sphere_5d"

SEEDS = [11, 22, 33]

DIMENSION = 5
LOWER_BOUND = -10
UPPER_BOUND = 10

POP_SIZE = 10
EPOCH = 5
MAX_FE = 60


# ---------------------------------------------------------
# Module-level functions
# ---------------------------------------------------------

def sphere_objective(solution):
    return float(np.sum(np.asarray(solution) ** 2))


def sphere_problem_factory(trial_context, tracker):
    return OptimizationProblem(
        name=trial_context["identity"]["problem"],
        bounds=trial_context["problem_data"]["bounds"],
        dimension=trial_context["configuration"]["dimension"],
        minmax=trial_context["configuration"]["minmax"],
        tracker=tracker,
        metadata=trial_context["problem_data"].get("metadata", {}),
    )


# ---------------------------------------------------------
# Metadata builder
# ---------------------------------------------------------

def make_environment():
    return {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "packages": {
            "mealpy": version("mealpy"),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
        },
        "system": {
            "os": platform.system(),
            "platform": platform.platform(),
            "architecture": platform.machine() or "unknown",
        },
    }


def make_metadata():
    algorithm_class = DE.OriginalDE

    return {
        "schema_version": "1.0",

        "experiment": {
            "id": EXPERIMENT_ID,
            "name": "DE on Sphere 5D",
            "description": "Real optimizer end-to-end integration test",
            "campaign_id": CAMPAIGN_ID,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },

        "algorithm": {
            "name": "DE",
            "module": algorithm_class.__module__,
            "class": algorithm_class.__name__,
            "package": {
                "name": "mealpy",
                "version": version("mealpy"),
            },
            "parameters": {
                "epoch": EPOCH,
                "pop_size": POP_SIZE,
            },
            "source": None,
        },

        "problem": {
            "name": "Sphere_5D",
            "category": "benchmark",
            "objective": "Sphere",
            "minmax": "min",
            "dimension": DIMENSION,
            "bounds": {
                "lower": LOWER_BOUND,
                "upper": UPPER_BOUND,
            },
            "metadata": {},
        },

        "budget": {
            "type": "function_evaluations",
            "max_fe": MAX_FE,
            "termination_policy": "mealpy_native",
        },

        "trials": {
            "seeds": SEEDS,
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

        "environment": make_environment(),
    }


# ---------------------------------------------------------
# Snapshot helper
# ---------------------------------------------------------

def snapshot_files(root_dir):
    return {
        str(path.relative_to(root_dir)): path.read_bytes()
        for path in sorted(root_dir.rglob("*"))
        if path.is_file()
    }


# ---------------------------------------------------------
# End-to-End Test
# ---------------------------------------------------------

def test_real_optimizer_to_full_analysis_pipeline(tmp_path):

    # 1. Create Storage
    root_dir = tmp_path / "results"
    store = ResultStore(root_dir=root_dir)

    # 2. Register real Mealpy optimizer
    registry = AlgorithmRegistry()
    registry.register("DE", DE.OriginalDE)

    # 3. Build execution pipeline
    trial_runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=sphere_problem_factory,
    )

    experiment_runner = ExperimentRunner(
        trial_runner=trial_runner,
        result_store=store,
    )

    metadata = make_metadata()

    # 4. Execute the real Experiment
    experiment_result = experiment_runner.run(
        metadata,
        sphere_objective,
    )

    assert experiment_result.status == "completed"

    assert experiment_result.execution_summary == {
        "total_trials": 3,
        "finished_trials": 3,
        "successful_trials": 3,
        "failed_trials": 0,
        "cancelled_trials": 0,
        "interrupted_trials": 0,
    }

    # 5. Verify persisted artifacts
    saved_metadata = store.load_metadata(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    saved_result = store.load_experiment_result(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    saved_trials = store.load_trials(
        CAMPAIGN_ID,
        EXPERIMENT_ID,
    )

    assert saved_metadata["trials"]["seeds"] == SEEDS
    assert saved_result["status"] == "completed"
    assert len(saved_trials) == 3

    assert {
        trial["identity"]["seed"]
        for trial in saved_trials
    } == set(SEEDS)

    # 6. Validate every real Trial
    validator = ResultValidator()

    for trial in saved_trials:
        assert trial["execution"]["status"] == "success"
        assert validator.validate_trial(trial)

        assert trial["optimization"]["best_fitness"] is not None
        assert trial["optimization"]["best_solution"] is not None

        assert len(trial["optimization"]["best_solution"]) == DIMENSION

        actual_fe = trial["budget"]["actual_fe"]

        assert actual_fe >= MAX_FE
        assert actual_fe == len(trial["convergence"])

        assert [
            point["fe"] for point in trial["convergence"]
        ] == list(range(1, actual_fe + 1))

    # 7. Load Campaign through AnalysisEngine
    # Verify analysis is read-only
    original_snapshot = snapshot_files(root_dir)
    analysis_engine = AnalysisEngine(store=store)

    campaign = analysis_engine.load_campaign(CAMPAIGN_ID)

    assert campaign["summary"]["experiment_count"] == 1
    assert campaign["summary"]["loaded_trials"] == 3

    assert len(campaign["experiments"]) == 1

    experiment = campaign["experiments"][0]

    assert experiment["audit"]["is_complete"] is True
    assert experiment["load_errors"] == []
    assert len(experiment["trials"]) == 3

    # 8. Analyze real convergence curves
    convergence = ConvergenceAnalyzer.analyze_campaign(campaign)

    assert convergence["campaign_id"] == CAMPAIGN_ID
    assert convergence["summary"]["group_count"] == 1
    assert convergence["summary"]["included_trial_count"] == 3
    assert convergence["summary"]["excluded_record_count"] == 0

    assert len(convergence["records"]) == 1

    convergence_record = convergence["records"][0]

    assert convergence_record["trial_count"] == 3
    assert convergence_record["common_max_fe"] >= MAX_FE

    # 9. Aggregate real Trial results
    aggregation = ResultAggregator.aggregate_campaign(campaign)

    assert aggregation["summary"]["group_count"] == 1
    assert aggregation["summary"]["successful_trials"] == 3

    assert len(aggregation["records"]) == 1

    aggregate_record = aggregation["records"][0]

    assert aggregate_record["successful_trial_count"] == 3
    assert aggregate_record["observed_trial_count"] == 3
    assert aggregate_record["mean_fitness"] is not None

    # 10. Build comparison matrix
    comparison = ComparisonBuilder.build(
        aggregation,
        statistic="mean_fitness",
    )

    assert comparison["summary"]["algorithm_count"] == 1
    assert comparison["summary"]["problem_count"] == 1
    assert comparison["summary"]["complete_problem_count"] == 1

    assert len(comparison["complete_matrix"]) == 1

    # 11. Prepare statistical input
    prepared = StatisticalAnalyzer.prepare(comparison)

    assert len(prepared["algorithm_ids"]) == 1
    assert len(prepared["problem_ids"]) == 1
    assert len(prepared["rank_matrix"]) == 1

    # Friedman must correctly report insufficient algorithms.
    friedman = StatisticalAnalyzer.friedman(prepared)

    assert friedman["status"] == "not_available"
    assert "three algorithms" in friedman["reason"]

    # 12. Verify JSON serialization
    outputs = {
        "campaign": campaign,
        "convergence": convergence,
        "aggregation": aggregation,
        "comparison": comparison,
        "prepared": prepared,
        "friedman": friedman,
    }

    for name, output in outputs.items():
        serialized = json.dumps(
            output,
            ensure_ascii=False,
            allow_nan=False,
        )

        assert isinstance(serialized, str), name

    # Re-run the analysis pipeline to detect unintended modifications.
    analysis_engine.load_campaign(CAMPAIGN_ID)

    final_snapshot = snapshot_files(root_dir)

    assert final_snapshot == original_snapshot

def test_arde_optimizer_to_full_analysis_pipeline(tmp_path):

    root_dir = tmp_path / "results"
    store = ResultStore(root_dir=root_dir)

    registry = AlgorithmRegistry()
    registry.register("ARDE", ARDE)

    trial_runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=sphere_problem_factory,
    )

    experiment_runner = ExperimentRunner(
        trial_runner=trial_runner,
        result_store=store,
    )

    metadata = make_metadata()

    metadata["experiment"]["id"] = "e2e_arde_sphere_5d"
    metadata["experiment"]["name"] = "ARDE on Sphere 5D"

    metadata["algorithm"] = {
        "name": "ARDE",
        "module": ARDE.__module__,
        "class": ARDE.__name__,
        "package": {
            "name": "mealpy",
            "version": version("mealpy"),
        },
        "parameters": {
            "epoch": EPOCH,
            "pop_size": POP_SIZE,
            "memory_size": 5,
            "archive_rate": 0.1,
            "epsilon": 0.1,
        },
        "source": None,
    }

    result = experiment_runner.run(
        metadata,
        sphere_objective,
    )

    assert result.status == "completed"
    assert result.execution_summary["successful_trials"] == 3

    saved_trials = store.load_trials(
        CAMPAIGN_ID,
        "e2e_arde_sphere_5d",
    )

    assert len(saved_trials) == 3

    validator = ResultValidator()

    for trial in saved_trials:
        assert trial["execution"]["status"] == "success"
        assert validator.validate_trial(trial)

        assert trial["optimization"]["best_fitness"] is not None
        assert trial["optimization"]["best_solution"] is not None

        assert len(trial["optimization"]["best_solution"]) == DIMENSION

        actual_fe = trial["budget"]["actual_fe"]

        assert actual_fe >= MAX_FE
        assert actual_fe == len(trial["convergence"])

    campaign = AnalysisEngine(store=store).load_campaign(CAMPAIGN_ID)

    assert campaign["summary"]["loaded_trials"] == 3
    assert campaign["experiments"][0]["audit"]["is_complete"] is True
    assert campaign["experiments"][0]["load_errors"] == []

    aggregation = ResultAggregator.aggregate_campaign(campaign)

    assert aggregation["summary"]["successful_trials"] == 3

    convergence = ConvergenceAnalyzer.analyze_campaign(campaign)

    assert convergence["summary"]["included_trial_count"] == 3
    assert convergence["summary"]["excluded_record_count"] == 0
    