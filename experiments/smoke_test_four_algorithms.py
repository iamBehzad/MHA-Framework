
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform

import numpy as np
from mealpy import DE, PSO, GWO

from mha.optimizers import ARDE
from mha.algorithms import AlgorithmRegistry
from mha.core import OptimizationProblem
from mha.execution import ExperimentRunner, TrialRunner
from mha.storage import ResultStore


# ---------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------

DIMENSION = 10
LOWER_BOUND = -10
UPPER_BOUND = 10

POP_SIZE = 10
MAX_FE = 200
EPOCH = 1000
SEED = 42

CAMPAIGN_ID = "smoke_test_four_algorithms"


# ---------------------------------------------------------
# Objective function
# ---------------------------------------------------------

def sphere_objective(solution):
    return float(np.sum(np.asarray(solution) ** 2))


# ---------------------------------------------------------
# Problem factory
# ---------------------------------------------------------

def sphere_problem_factory(trial_context, tracker):

    return OptimizationProblem(
        name=trial_context["identity"]["problem"],
        bounds=trial_context["problem_data"]["bounds"],
        dimension=trial_context["configuration"]["dimension"],
        minmax=trial_context["configuration"]["minmax"],
        tracker=tracker,
        metadata={},
    )


# ---------------------------------------------------------
# Environment metadata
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


# ---------------------------------------------------------
# Algorithm configurations
# ---------------------------------------------------------

ALGORITHMS = {
    "DE": {
        "class": DE.OriginalDE,
        "parameters": {
            "epoch": EPOCH,
            "pop_size": POP_SIZE,
        },
        "package": "mealpy",
    },

    "PSO": {
        "class": PSO.OriginalPSO,
        "parameters": {
            "epoch": EPOCH,
            "pop_size": POP_SIZE,
        },
        "package": "mealpy",
    },

    "GWO": {
        "class": GWO.OriginalGWO,
        "parameters": {
            "epoch": EPOCH,
            "pop_size": POP_SIZE,
        },
        "package": "mealpy",
    },

    "ARDE": {
        "class": ARDE,
        "parameters": {
            "epoch": EPOCH,
            "pop_size": POP_SIZE,
            "memory_size": 5,
            "archive_rate": 0.1,
            "epsilon": 0.1,
        },
        "package": "mha-framework",
    },
}


# ---------------------------------------------------------
# Main experiment
# ---------------------------------------------------------

def main():

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    campaign_id = f"{CAMPAIGN_ID}_{timestamp}"

    project_root = Path(__file__).resolve().parents[1]

    result_dir = (
        project_root
        / "results"
        / campaign_id
    )

    store = ResultStore(root_dir=project_root / "results")
    
    registry = AlgorithmRegistry()

    for name, config in ALGORITHMS.items():
        registry.register(name, config["class"])

    trial_runner = TrialRunner(
        algorithm_registry=registry,
        problem_factory=sphere_problem_factory,
    )

    experiment_runner = ExperimentRunner(
        trial_runner=trial_runner,
        result_store=store,
    )

    print("=" * 65)
    print("MHA Framework - Four Algorithm Smoke Test")
    print("=" * 65)

    print(f"Dimension : {DIMENSION}")
    print(f"Population: {POP_SIZE}")
    print(f"Requested FE: {MAX_FE}")
    print(f"Seed: {SEED}")
    print(f"Campaign: {campaign_id}")

    results = []

    for algorithm_name, config in ALGORITHMS.items():

        algorithm_class = config["class"]

        experiment_id = f"smoke_{algorithm_name.lower()}_sphere"

        metadata = {
            "schema_version": "1.0",

            "experiment": {
                "id": experiment_id,
                "name": f"{algorithm_name} on Sphere",
                "description": "Four-algorithm integration smoke test",
                "campaign_id": campaign_id,
                "created_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            },

            "algorithm": {
                "name": algorithm_name,
                "module": algorithm_class.__module__,
                "class": algorithm_class.__name__,
                "package": {
                    "name": config["package"],
                    "version": (
                        version("mealpy")
                        if config["package"] == "mealpy"
                        else "0.1.0"
                    ),
                },
                "parameters": config["parameters"],
                "source": None,
            },

            "problem": {
                "name": "Sphere_10D",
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
                "seeds": [SEED],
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

        print(f"\nRunning {algorithm_name} ...")

        result = experiment_runner.run(
            metadata,
            sphere_objective,
        )

        results.append((algorithm_name, result))

        print(f"Status: {result.status}")
        print(f"Summary: {result.execution_summary}")

    # -----------------------------------------------------
    # Final summary
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("SMOKE TEST SUMMARY")
    print("=" * 65)

    all_successful = True

    for algorithm_name, result in results:

        successful = (
            result.status == "completed"
            and result.execution_summary["successful_trials"] == 1
        )

        all_successful = all_successful and successful

        print(
            f"{algorithm_name:8s} | "
            f"{'PASS' if successful else 'FAIL'}"
        )

    print("-" * 65)
    print(f"Overall: {'PASS' if all_successful else 'FAIL'}")
    print(f"Results: {result_dir}")

    if not all_successful:
        raise RuntimeError(
            "At least one algorithm failed the smoke test."
        )


if __name__ == "__main__":
    main()
