# MHA Framework

A modular and algorithm-independent framework for designing, executing, and analyzing metaheuristic optimization experiments.

## Overview

MHA Framework is a Python-based research framework designed to support the development, evaluation, and comparison of metaheuristic optimization algorithms across different problem domains.

The framework aims to provide a unified infrastructure for:

- Benchmark optimization problems
- Engineering optimization problems
- Hyperparameter optimization (HPO)

## Key Design Principles

- Algorithm-independent architecture
- Separation of algorithms, optimization problems, and experimental environments
- Function Evaluation (FE)-based computational budget
- Sequential and parallel trial execution
- Centralized evaluation tracking
- Independent trial and experiment result management
- JSON-based result persistence
- Reproducible and extensible experimentation

## Technology Stack

- Python 3.11
- Mealpy 3.0.3
- NumPy
- SciPy
- Pandas
- Matplotlib
- OpenPyXL
- pytest

## Project Structure

```text
MHA-Framework/
├── configs/
├── experiments/
├── results/
├── src/
│   └── mha/
├── tests/
├── examples/
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

Clone the repository and install the project with development dependencies:

```bash
pip install -r requirements.txt
```

## Project Status

**Current Stage:** Project Foundation

The framework is under active development. Core architecture, optimization interfaces, execution management, and result handling will be implemented incrementally.

## License

To be determined.

## Diagnostic plotting

The framework provides four single-algorithm diagnostic plot types through
`mha.diagnostic_plotting.DiagnosticPlotter`:

- **3D objective surface** — only for a genuine two-variable objective function.
- **Search history** — evaluated positions in a selected two-variable projection.
- **Average fitness of all agents** — mean population fitness by optimizer iteration,
  optionally with within-population standard deviation.
- **Single-algorithm convergence** — mean or median best-so-far fitness across
  independent trials for one algorithm/problem group.

### Generate diagnostic plots for a campaign

Diagnostic streams must have been enabled when the Trials were executed.
Afterward, opt in when creating an Analysis Run:

```python
from mha.analysis_runs import AnalysisRunRunner

result = AnalysisRunRunner(root_dir="results").run_campaign(
    "your_campaign_id",
    include_diagnostic_plots=True,
    diagnostic_algorithm="ARDE",  # proposed algorithm; baseline diagnostics are excluded
)
```

Search-history and population-fitness plots are generated per Trial. The
single-algorithm convergence plot aggregates the successful Trials for each
algorithm/problem group over their common FE range. The default 2D search-history
view uses decision variables 1 and 2; pass another pair through
`DiagnosticPlotter.plot_campaign(..., dimensions=(i, j))` when needed.

### Generate a 3D objective surface

A 3D surface is mathematically meaningful only when the objective has exactly
two decision variables. Its grid evaluations are visualization work and are
not added to the experiment's FE counter.

```python
import numpy as np
from mha.diagnostic_plotting import DiagnosticPlotter

def sphere_2d(solution):
    return float(np.sum(np.asarray(solution, dtype=float) ** 2))

DiagnosticPlotter.plot_objective_surface(
    sphere_2d,
    bounds=((-5.0, 5.0), (-5.0, 5.0)),
    output_dir="plots/objective_surface",
    name="sphere_2d",
    resolution=80,
)
```

Do not use a two-coordinate projection of a higher-dimensional benchmark as if
it were the full objective surface. For example, a 10D CEC2017 function does
not have a true 3D surface representation.

