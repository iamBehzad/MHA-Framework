"""Expanded CEC2017 campaign with bounded optimization diagnostics.

This campaign is intentionally separate from the original 120-trial campaign.
It preserves the original four algorithms, dimension, bounds, population,
FE budget, and the original ten seeds, while expanding the benchmark suite
and adding five paired seeds.
"""

import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from mealpy import DE, GWO, PSO

from mha.algorithms import AlgorithmRegistry
from mha.benchmarks import opfunu_problem_factory
from mha.diagnostics import DiagnosticConfig
from mha.execution import ExperimentRunner, TrialRunner
from mha.optimizers import ARDE
from mha.storage import ResultStore


# =========================================================
# Campaign configuration
# =========================================================

CAMPAIGN_ID = "cec2017_four_algorithms_diagnostic_20261204"
CREATED_AT = "2026-12-04T00:00:00+00:00"

# The first ten seeds match the original campaign for paired comparison.
SEEDS = [
    11, 22, 33, 44, 55,
    66, 77, 88, 99, 110,
    121, 132, 143, 154, 165,
]

DIMENSION = 10
LOWER_BOUND = -100.0
UPPER_BOUND = 100.0

# Preserved from the original campaign to avoid changing two experimental
# factors (benchmark coverage and repetitions) at the same time.
POP_SIZE = 30
EPOCH = 1000
MAX_FE = 600

RESUME = False
RETRY_FAILED = False

ALGORITHMS = {
    "DE": DE.OriginalDE,
    "PSO": PSO.OriginalPSO,
    "GWO": GWO.OriginalGWO,
    "ARDE": ARDE,
}

# Nine functions selected to cover basic, multimodal, hybrid, and composition
# landscapes while retaining the three functions from the original campaign.
BENCHMARKS = {
    "F12017": "Bent Cigar",
    "F22017": "Zakharov",
    "F32017": "Rosenbrock",
    "F42017": "Rastrigin",
    "F52017": "Schaffer F7",
    "F62017": "Lunacek Bi-Rastrigin",
    "F102017": "Hybrid Function 1",
    "F152017": "Hybrid Function 6",
    "F202017": "Composition Function 1",
}

# Search history is sampled every 5 objective evaluations to keep the
# serialized 10-D positions bounded. Population summaries are recorded at
# every observed optimizer iteration. Agent trajectories are intentionally
# disabled because the current generic Mealpy adapter cannot guarantee
# persistent identities for agents across iterations.
DIAGNOSTIC_CONFIG = DiagnosticConfig(
    search_history=True,
    population_fitness=True,
    agent_trajectory=False,
    search_history_every=5,
    population_snapshot_every=1,
    max_search_history_records=2_000,
    max_population_snapshots=2_000,
)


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
            "opfunu": version("opfunu"),
        },
        "system": {
            "os": platform.system(),
            "platform": platform.platform(),
            "architecture": platform.machine() or "unknown",
        },
    }


def make_metadata(
    algorithm_name,
    algorithm_class,
    function_class,
    benchmark_name,
):
    experiment_id = (
        f"{algorithm_name.lower()}_{function_class.lower()}_10d"
    )

    algorithm_parameters = {
        "epoch": EPOCH,
        "pop_size": POP_SIZE,
    }

    if algorithm_name == "ARDE":
        algorithm_parameters.update({
            "memory_size": 5,
            "archive_rate": 0.1,
            "epsilon": 0.1,
        })

    return {
        "schema_version": "1.0",
        "experiment": {
            "id": experiment_id,
            "name": f"{algorithm_name} on {benchmark_name} 10D",
            "description": (
                "Expanded CEC2017 comparative campaign. "
                "Diagnostics: search history sampled every 5 FEs; "
                "population fitness recorded every optimizer iteration; "
                "agent trajectory disabled because stable cross-iteration "
                "identity is not guaranteed by the generic Mealpy adapter. "
                "Diagnostic limits: 2000 search records and 2000 population "
                "snapshots per Trial."
            ),
            "campaign_id": CAMPAIGN_ID,
            "created_at": CREATED_AT,
        },
        "algorithm": {
            "name": algorithm_name,
            "module": algorithm_class.__module__,
            "class": algorithm_class.__name__,
            "package": {
                "name": "mealpy",
                "version": version("mealpy"),
            },
            "parameters": algorithm_parameters,
            "source": None,
        },
        "problem": {
            "name": f"{function_class}_{benchmark_name.replace(' ', '_')}_10D",
            "category": "benchmark",
            "objective": benchmark_name,
            "minmax": "min",
            "dimension": DIMENSION,
            "bounds": {
                "lower": LOWER_BOUND,
                "upper": UPPER_BOUND,
            },
            "metadata": {
                "provider": "opfunu",
                "provider_version": version("opfunu"),
                "suite": "2017",
                "function_class": function_class,
            },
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


def main():
    project_root = Path(__file__).resolve().parents[1]
    store = ResultStore(root_dir=project_root / "results")

    registry = AlgorithmRegistry()
    for name, algorithm_class in ALGORITHMS.items():
        registry.register(name, algorithm_class)

    trial_runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=opfunu_problem_factory,
        diagnostic_config=DIAGNOSTIC_CONFIG,
    )
    experiment_runner = ExperimentRunner(
        trial_runner=trial_runner,
        result_store=store,
    )

    total_experiments = len(ALGORITHMS) * len(BENCHMARKS)
    total_trials = total_experiments * len(SEEDS)

    print("=" * 76)
    print("CEC2017 EXPANDED COMPARATIVE + DIAGNOSTIC CAMPAIGN")
    print(f"Campaign: {CAMPAIGN_ID}")
    print(f"Algorithms: {len(ALGORITHMS)}")
    print(f"Benchmarks: {len(BENCHMARKS)}")
    print(f"Experiments: {total_experiments}")
    print(f"Trials: {total_trials}")
    print(f"Seeds: {SEEDS}")
    print(f"Dimension: {DIMENSION}")
    print(f"Population: {POP_SIZE}")
    print(f"Requested FE: {MAX_FE}")
    print(f"Diagnostics: {DIAGNOSTIC_CONFIG.to_dict()}")
    print("=" * 76)

    experiment_number = 0
    for algorithm_name, algorithm_class in ALGORITHMS.items():
        for function_class, benchmark_name in BENCHMARKS.items():
            experiment_number += 1
            metadata = make_metadata(
                algorithm_name=algorithm_name,
                algorithm_class=algorithm_class,
                function_class=function_class,
                benchmark_name=benchmark_name,
            )

            print(
                f"\n[{experiment_number}/{total_experiments}] "
                f"{algorithm_name} | {function_class} | {benchmark_name}"
            )

            result = experiment_runner.run(
                metadata,
                objective_function=None,
                resume=RESUME,
                retry_failed=RETRY_FAILED,
            )

            summary = result.execution_summary
            print(
                f"Status: {result.status} | "
                f"Successful: {summary['successful_trials']} | "
                f"Failed: {summary['failed_trials']} | "
                f"Total: {summary['total_trials']}"
            )

            if result.status != "completed":
                raise RuntimeError(
                    f"Experiment {metadata['experiment']['id']} "
                    f"finished with status {result.status}."
                )

    print("\n" + "=" * 76)
    print("EXPANDED DIAGNOSTIC CAMPAIGN FINISHED")
    print(f"Campaign: {CAMPAIGN_ID}")
    print(f"Results: {project_root / 'results' / CAMPAIGN_ID}")
    print("=" * 76)


if __name__ == "__main__":
    main()
