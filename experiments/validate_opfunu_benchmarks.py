
from mha.core import EvaluationTracker
from mha.benchmarks import opfunu_problem_factory
import numpy as np


FUNCTIONS = {
    "F12017": "Bent Cigar",
    "F32017": "Rosenbrock",
    "F42017": "Rastrigin",
}

for function_class, label in FUNCTIONS.items():
    tracker = EvaluationTracker(minmax="min")

    trial_context = {
        "identity": {
            "problem": f"{label}_10D",
        },
        "configuration": {
            "dimension": 10,
            "minmax": "min",
        },
        "problem_data": {
            "bounds": (
                [-100.0] * 10,
                [100.0] * 10,
            ),
            "metadata": {
                "provider": "opfunu",
                "provider_version": "1.0.4",
                "suite": "2017",
                "function_class": function_class,
            },
        },
    }

    problem = opfunu_problem_factory(
        trial_context=trial_context,
        tracker=tracker,
    )

    fitness = problem.obj_func(np.zeros(10))

    assert np.isfinite(fitness)
    assert tracker.fe_count == 1
    assert tracker.best_fitness == fitness
    assert len(tracker.convergence) == 1

    print(
        f"PASS | {function_class} | "
        f"{problem.name} | "
        f"Fitness={fitness:.6f} | "
        f"FE={tracker.fe_count}"
    )

print("\nAll OPFUNU benchmark adapter checks passed.")
