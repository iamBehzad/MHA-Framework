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