"""Preflight all CEC2017 functions selected for the expanded campaign."""

from importlib.metadata import version

import numpy as np

from mha.benchmarks import opfunu_problem_factory
from mha.core import EvaluationTracker


DIMENSION = 10
LOWER_BOUND = -100.0
UPPER_BOUND = 100.0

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


def main():
    opfunu_version = version("opfunu")

    for function_class, label in BENCHMARKS.items():
        tracker = EvaluationTracker(minmax="min")
        context = {
            "identity": {
                "problem": f"{function_class}_{label.replace(' ', '_')}_10D",
            },
            "configuration": {
                "dimension": DIMENSION,
                "minmax": "min",
            },
            "problem_data": {
                "bounds": (
                    [LOWER_BOUND] * DIMENSION,
                    [UPPER_BOUND] * DIMENSION,
                ),
                "metadata": {
                    "provider": "opfunu",
                    "provider_version": opfunu_version,
                    "suite": "2017",
                    "function_class": function_class,
                },
            },
        }

        problem = opfunu_problem_factory(context, tracker)
        fitness = problem.obj_func(np.zeros(DIMENSION))

        assert np.isfinite(fitness), (
            f"{function_class} returned a non-finite objective value."
        )
        assert tracker.fe_count == 1
        assert tracker.best_fitness == fitness
        assert len(tracker.convergence) == 1

        print(
            f"PASS | {function_class:8s} | {label:24s} | "
            f"f(0)={fitness:.8g} | FE={tracker.fe_count}"
        )

    print("\nAll nine selected CEC2017 benchmarks passed preflight.")


if __name__ == "__main__":
    main()
