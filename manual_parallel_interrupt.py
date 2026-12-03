import sys
import time
from pathlib import Path

import numpy as np
from mealpy import DE

# Add the project's src directory to Python path.
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from mha.algorithms import AlgorithmRegistry
from mha.execution import ExperimentRunner, TrialRunner
from mha.storage import ResultStore

from test_execution import make_metadata, make_problem

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

RESUME = False

RESULTS_DIR = Path("manual_interrupt_results")

CAMPAIGN_ID = "manual_interrupt_experiment_sigint_fix"
EXPERIMENT_ID = "manual_interrupt_experiment_sigint_fix"

# ---------------------------------------------------------
# Slow objective function
# Must be defined at module level for Windows spawn.
# ---------------------------------------------------------

def slow_sphere_function(solution):
    time.sleep(0.5)

    return float(
        np.sum(np.asarray(solution) ** 2)
    )


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    registry = AlgorithmRegistry()
    registry.register("DE", DE.OriginalDE)

    trial_runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=make_problem,
    )

    result_store = ResultStore(
        root_dir=RESULTS_DIR,
    )

    experiment_runner = ExperimentRunner(
        trial_runner=trial_runner,
        result_store=result_store,
    )

    metadata = make_metadata(
        seeds=(42, 43, 44, 45, 46, 47, 48, 49),
        max_fe=40,
        mode="parallel",
        n_jobs=2,
    )

    metadata["experiment"]["id"] = EXPERIMENT_ID
    metadata["experiment"]["campaign_id"] = CAMPAIGN_ID

    print("=" * 60)
    print("REAL PARALLEL INTERRUPTION TEST")
    print("=" * 60)

    print(f"Workers: 2")
    print(f"Trials: 8")
    print(f"Max FE per Trial: 40")
    print(f"Resume: {RESUME}")
    print(f"Results directory: {RESULTS_DIR.resolve()}")

    print("\nStarting Experiment...")
    print("Press CTRL+C after approximately 22 seconds.")
    print("Running Workers will be allowed to finish.")
    print("=" * 60)

    result = experiment_runner.run(
        metadata,
        slow_sphere_function,
        resume=RESUME,
    )

    print("\n" + "=" * 60)
    print("EXPERIMENT FINISHED")
    print("=" * 60)

    print(f"Status: {result.status}")
    print(f"Total Trials: {result.execution_summary['total_trials']}")
    print(f"Finished Trials: {result.execution_summary['finished_trials']}")
    print(f"Successful Trials: {result.execution_summary['successful_trials']}")
    print(f"Failed Trials: {result.execution_summary['failed_trials']}")
    print(f"Cancelled Trials: {result.execution_summary['cancelled_trials']}")
    print(f"Interrupted Trials: {result.execution_summary['interrupted_trials']}")

    print("\nSaved Trial References:")

    for trial in result.trial_results:
        print(
            f"Seed={trial['seed']} | "
            f"Status={trial['status']} | "
            f"File={trial['result_file']}"
        )

    print("\nExperiment result saved successfully.")


if __name__ == "__main__":
    main()
