# Frozen — Version 1.2

## MHA-Framework Architecture & Technical Design Specification

**Project:** MHA-Framework  
**Repository:** https://github.com/iamBehzad/MHA-Framework  
**Previous Architecture Version:** Frozen — Version 1.1  
**Document Version:** 1.2  
**Document Status:** Consolidated Architecture Specification  
**Date:** 2026-12-04  
**Scope:** Continuous Single-Objective Metaheuristic Optimization Framework  
**Python Version:** 3.11  
**Primary Optimization Library:** Mealpy 3.0.3

---

# Document Purpose and Version Policy

This document defines the architecture, technical contracts, development boundaries, and implementation roadmap of MHA-Framework Version 1.2.

It extends the architectural decisions established in Frozen Version 1.1 without modifying or replacing that document.

**Version 1.1 must remain unchanged.** Version 1.2 is maintained as a separate architecture document.

The purpose of Version 1.2 is to consolidate the architecture, clarify responsibilities, resolve identified ambiguities, distinguish implemented capabilities from planned capabilities, and establish a reliable basis for subsequent development.

## Status terminology

Three independent statuses are used throughout this document:

| Status | Meaning |
|---|---|
| Frozen | An architectural decision has been established. |
| Implemented | The corresponding behavior exists in the source code. |
| Verified | The behavior has been tested and its expected behavior confirmed. |

These statuses are not interchangeable. A frozen design is not necessarily implemented, and an implementation is not necessarily verified.

## Normative terminology

The following terms express the strength of architectural requirements:

- **MUST:** Mandatory requirement.
- **MUST NOT:** Prohibited behavior.
- **SHOULD:** Recommended requirement; deviations require justification.
- **MAY:** Optional capability.

## Scope of this document

This document covers Chapters 26–42.

It describes the intended architecture and the implementation status observed during the December 4, 2026 project review.

It does not claim that every planned capability is already implemented.

---

# Chapter 26 — Repository Structure & Module Responsibilities

## 26.1. Objective

This chapter defines the repository organization and the responsibilities of the main software modules.

The architecture must support modularity, algorithm independence, problem independence, testability, and controlled extensibility.

## 26.2. Architectural Principles

The following principles govern the repository structure:

1. Separation of Concerns
2. Algorithm Independence
3. Problem Independence
4. Provider Independence
5. Extensibility
6. Testability
7. Backward Compatibility
8. Minimal Coupling

Each module must have a clearly identifiable responsibility.

A module must not become responsible for unrelated concerns merely because they are used by the same workflow.

## 26.3. Current Source Structure

The tracked source structure is:

```text
MHA-Framework/
│
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── Frozen — Version 1.1.md
│
├── src/
│   └── mha/
│       ├── __init__.py
│       ├── core.py
│       ├── algorithms.py
│       ├── execution.py
│       ├── storage.py
│       ├── validation.py
│       ├── analysis.py
│       ├── aggregation.py
│       ├── comparison.py
│       ├── statistics.py
│       ├── reporting.py
│       │
│       ├── benchmarks/
│       │   ├── __init__.py
│       │   ├── enoppy.py
│       │   └── opfunu.py
│       │
│       └── environments/
│           └── __init__.py
│
└── tests/
    ├── test_foundation.py
    ├── test_core.py
    ├── test_algorithms.py
    ├── test_execution.py
    ├── test_storage.py
    ├── test_validation.py
    ├── test_analysis.py
    ├── test_analysis_integration.py
    ├── test_aggregation.py
    ├── test_comparison.py
    ├── test_statistics.py
    ├── test_reporting.py
    ├── test_benchmarks_enoppy.py
    ├── test_benchmarks_opfunu.py
    └── test_end_to_end.py
```

This represents the tracked source structure, not every local working-directory folder.

## 26.4. Module Responsibilities

| Module | Responsibility |
|---|---|
| `core.py` | OptimizationProblem, EvaluationTracker, result models, core data structures |
| `algorithms.py` | Explicit AlgorithmRegistry and algorithm registration |
| `execution.py` | TrialRunner, ExperimentRunner, metadata validation, orchestration, sequential and parallel execution |
| `storage.py` | JSON persistence, loading, atomic writing, audit and recovery |
| `validation.py` | Schema and semantic validation of stored results |
| `analysis.py` | Campaign discovery, loading, audit-aware analysis input preparation |
| `aggregation.py` | Aggregation of valid Trial results |
| `comparison.py` | Algorithm comparison matrices and eligibility |
| `statistics.py` | Statistical tests and ranking analysis |
| `reporting.py` | Reporting-oriented analysis, currently including convergence analysis |
| `benchmarks/` | External benchmark provider adapters |
| `environments/` | Reserved for future environment-related functionality |

## 26.5. Execution Module Policy

`execution.py` is currently a large module.

It contains several logically distinct responsibilities, including Trial execution, Experiment orchestration, metadata validation, preflight, parallel execution, resume, and retry.

For Version 1.2, it MAY remain a single module.

However:

- Its internal responsibilities MUST remain clearly separated.
- New responsibilities SHOULD NOT be added without reviewing module cohesion.
- Splitting it into multiple modules is permitted when justified by actual complexity.
- Refactoring MUST preserve public behavior and data compatibility.

A module split is not an objective in itself.

## 26.6. Configuration Policy

Metadata validation currently resides in `execution.py`.

A separate `config.py` module is not mandatory in Version 1.2.

If configuration handling becomes sufficiently independent, it MAY be introduced as a separate module.

The introduction of such a module MUST NOT create duplicate validation logic.

## 26.7. Benchmark Provider Policy

Benchmark providers remain isolated in the `benchmarks/` package.

Provider-specific dependencies and API details MUST NOT leak into the Core.

`environments/` currently contains only its package initializer and has no substantial operational responsibility. It is not a mandatory component of the Version 1.2 architecture.

## 26.8. Proposed Supporting Directories

The following directories may be maintained in the repository when their contents become available:

```text
configs/
    benchmarks/
    engineering/
    hpo/

examples/

experiments/

results/

docs/
```

Empty directories MUST use `.gitkeep` if their existence must be preserved by Git.

Generated result files MUST remain excluded from ordinary source commits unless explicitly intended for version control.

## 26.9. Testing Organization

Testing MUST cover three levels:

- Unit Tests
- Integration Tests
- End-to-End Tests

The real Mealpy execution path MUST be represented by an End-to-End test.

Synthetic data remains appropriate for testing analytical combinations and edge cases that do not require actual optimization.

## 26.10. Decisions

1. Module responsibilities remain explicit.
2. Algorithm and Problem implementations remain independent.
3. Benchmark provider details remain isolated.
4. `execution.py` is not split merely for aesthetic reasons.
5. `config.py` is not mandatory.
6. Empty repository directories require `.gitkeep` when necessary.
7. Unit, Integration, and End-to-End testing are required.

---

# Chapter 27 — Data Contracts & Experiment Outputs

## 27.1. Objective

This chapter defines the hierarchy, structure, persistence, and validation of experiment data.

The architecture distinguishes Campaign, Experiment, Trial, and Analysis Artifacts.

## 27.2. Data Hierarchy

The logical hierarchy is:

```text
Campaign
   |
   ├── Experiment 001
   │      ├── Metadata
   │      ├── ExperimentResult
   │      └── Trials
   │             ├── Trial 001
   │             ├── Trial 002
   │             └── Trial 003
   │
   ├── Experiment 002
   │      ├── Metadata
   │      ├── ExperimentResult
   │      └── Trials
   │
   └── Analysis Artifacts
```

### Campaign

A Campaign is the logical grouping of related Experiments.

A Campaign MAY contain several algorithms, problems, configurations, and Experiment runs.

A dedicated `campaign.json` model is not mandatory in Version 1.2.

The absence of a Campaign-level metadata file MUST NOT prevent Campaign discovery and analysis.

### Experiment

An Experiment is a configured execution of one algorithm on one optimization problem under a defined protocol.

An Experiment contains:

- Experiment Metadata
- Experiment Result
- Individual Trial records

### Trial

A Trial is an independent execution of an algorithm on a problem using a particular seed and execution configuration.

Each Trial MUST have an identifiable result record.

## 27.3. Experiment Directory Structure

The standard structure is:

```text
campaign_id/
│
├── experiment_001/
│   ├── experiment.json
│   ├── experiment_result.json
│   └── trials/
│       ├── trial_001.json
│       ├── trial_002.json
│       └── trial_003.json
│
└── experiment_002/
    ├── experiment.json
    ├── experiment_result.json
    └── trials/
```

Analysis Artifacts MUST remain separate from raw Experiment records.

## 27.4. Experiment Metadata

Metadata describes the intended and recorded configuration of an Experiment.

The established logical categories are:

- `schema_version`
- `experiment`
- `algorithm`
- `problem`
- `budget`
- `trials`
- `execution`
- `reproducibility`
- `environment`

The exact schema remains governed by the implemented validation contract.

Metadata MUST preserve enough information to identify the algorithm, problem, execution protocol, and environment.

## 27.5. Experiment Result

ExperimentResult summarizes the actual execution.

It includes:

- Overall status
- Trial counters
- Execution timing
- Trial references
- Summary information

Metadata and ExperimentResult MUST remain separate.

Metadata describes the experiment definition; ExperimentResult describes its observed execution.

## 27.6. Trial Result

TrialResult contains the outcome of an individual execution.

Its logical information includes:

- Trial identity
- Experiment identity
- Algorithm identity
- Problem identity
- Seed
- Optimization result
- Requested and actual FE
- Convergence information
- Timing
- Execution status
- Schema version

A failed Trial MUST be preserved as a failed record whenever its state can be reliably recorded.

## 27.7. Schema Versioning

Data types have independent schema versions.

The current implementation supports:

- Trial schemas 1.0 and 1.1
- Experiment schema 1.0

A change to one data type MUST NOT automatically imply a change to every other data type.

Schema migrations MUST be explicit and tested.

## 27.8. FE and Convergence Contract

The requested FE budget and actual FE count are distinct.

The default policy is `mealpy_native`.

Mealpy may perform additional evaluations at the end of an epoch, resulting in an accepted FE overshoot.

Strict FE enforcement is outside the Version 1 scope.

For successful Trials:

- FE values in convergence records are positive integers.
- Convergence points are contiguous from FE 1 through actual FE.
- The final convergence fitness matches the best recorded fitness.
- Best-so-far behavior respects the optimization direction.

Failed evaluations count toward FE but MUST NOT update best fitness or convergence.

## 27.9. Validation and Audit

Validation checks structural and semantic correctness.

Audit additionally examines the consistency of persisted Experiment records.

Audit SHOULD inspect:

- Expected and actual Trial files
- Missing and unexpected records
- Schema validity
- Trial identities
- Seed consistency
- Status counts
- Result references
- Temporary files
- Compatibility with Experiment metadata

Validation and audit are related but distinct responsibilities.

## 27.10. Recovery

Recovery reconstructs an ExperimentResult from Metadata and valid persisted Trials when possible.

Rules:

1. Valid Trial records MUST be preserved.
2. Missing Trials MUST NOT be fabricated.
3. Inferred timestamps MUST be identified as inferred.
4. Invalid records MUST NOT silently become successful records.
5. Recovery MUST NOT modify unrelated Experiments.

Recovery is a Storage responsibility, not an Analysis responsibility.

## 27.11. Analysis Artifacts

Analysis artifacts are derived data and MUST be stored separately.

The proposed layout is:

```text
campaign_id/
    analysis/
        runs/
            analysis_001/
                analysis_config.json
                audit.json
                summary.json
                manifest.json
                results.xlsx
                plots/
```

Each Analysis Run MUST be independently identifiable.

A repeated analysis MUST NOT silently overwrite a previous result.

## 27.12. Analysis Run Identity

Each Analysis Run should record:

- Analysis ID
- Creation time
- Analysis configuration
- Input Experiment identities
- Input data versions or fingerprints where available
- Framework version
- Analysis schema version
- Output artifacts
- Completion status

The detailed implementation of manifests and multiple Analysis Runs remains future work.

## 27.13. Pipeline

The intended pipeline is:

```text
Execution
    |
    v
Storage
    |
    v
Validation / Audit
    |
    v
AnalysisEngine
    |
    v
Campaign
    |
    ├── Convergence Analysis
    |
    └── Aggregation
           |
           v
       Comparison
           |
           v
      Statistical Analysis
           |
           v
        Reporting
```

Convergence Analysis and Aggregation are independent analysis branches.

## 27.14. Decisions

1. Campaign, Experiment, and Trial are distinct concepts.
2. Metadata and ExperimentResult are distinct.
3. Trial results are stored independently.
4. Failed Trials are preserved.
5. Raw data and Analysis Artifacts are separate.
6. Analysis is read-only.
7. Recovery and Analysis are separate responsibilities.
8. Schema versions are independent by data type.
9. Analysis Runs must be independently identifiable.
10. No missing Trial may be fabricated.

---

# Chapter 28 — Scope and Boundaries

## 28.1. Objective

This chapter establishes the technical scope of Version 1 and prevents uncontrolled expansion.

## 28.2. Supported Optimization Scope

Version 1 supports:

- Continuous Optimization
- Single Objective
- Scalar Objective Function
- Minimization and Maximization
- Real-valued bounded decision variables
- Mealpy-based Optimizers
- Sequential and parallel Trial execution
- FE-based evaluation budgets

## 28.3. Core Optimization Model

The Core uses a continuous real-valued search space.

Each decision variable has a finite lower and upper bound.

The optimization objective returns one finite scalar value.

## 28.4. Benchmarking, Engineering, and HPO

These are application domains, not independent execution engines.

They MUST reuse the shared Core, Execution, Storage, Validation, and Analysis infrastructure.

## 28.5. HPO Scope

Version 1 supports HPO only when its search space can be represented as a continuous optimization problem.

Integer, categorical, and mixed search spaces are future capabilities.

## 28.6. Constraint Handling

Native constraint handling is outside the Version 1 scope.

A penalty term MAY be included inside the Objective Function.

However, such a penalty does not constitute a native constraint-handling framework.

## 28.7. FE Policy

The default FE policy is `mealpy_native`.

FE overshoot caused by Mealpy epoch behavior is accepted.

Strict FE enforcement is deferred.

## 28.8. Parallel Execution

Parallel execution is performed at Trial level using ProcessPoolExecutor.

Each Optimizer runs with `mode="single"`.

Nested parallelism and parallel Objective evaluation are outside the Version 1 contract.

## 28.9. Reproducibility

Randomness is managed at Trial level.

The selected policy is algorithm-dependent and compatible with the Mealpy implementation.

Identical seed values do not guarantee identical initialization across different algorithms.

## 28.10. Out-of-Scope Capabilities

The following are explicitly excluded from Version 1:

- Binary Optimization
- Integer Optimization
- Categorical Optimization
- Mixed Search Spaces
- Multiobjective Optimization
- Native Constraint Handling
- GPU Execution
- Distributed Execution
- Database Storage
- Web Dashboard
- Automatic Plugin Discovery
- Strict FE Enforcement
- Exact Mid-Trial Checkpointing
- Advanced Resource Scheduling

## 28.11. Decisions

The Version 1 scope remains deliberately narrow.

Future capabilities MUST be added through explicit architectural extensions rather than scattered conditional logic throughout the existing Core.

---

# Chapter 29 — Dependency, Runtime Environment and Reproducibility

## 29.1. Objective

This chapter defines the supported runtime environment and the requirements for reproducible execution.

## 29.2. Python Version

The required Python range is:

```toml
requires-python = ">=3.11,<3.12"
```

The reference development environment uses Python 3.11.0.

## 29.3. Core Dependencies

The current dependency configuration includes:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "mha-framework"
version = "0.1.0"
description = "A modular and algorithm-independent framework for metaheuristic optimization experiments."
readme = "README.md"
requires-python = ">=3.11,<3.12"

dependencies = [
    "mealpy==3.0.3",
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "openpyxl",
]

[project.optional-dependencies]
dev = ["pytest"]
benchmarks = ["opfunu==1.0.4", "enoppy==0.1.1"]
```

Mealpy 3.0.3 is pinned.

The other direct dependencies are not currently pinned.

## 29.4. Reference Development Environment

The audited environment reported:

| Package | Version |
|---|---|
| Python | 3.11.0 |
| Mealpy | 3.0.3 |
| NumPy | 1.26.0 |
| SciPy | 1.16.3 |
| Pandas | 3.0.6 |
| Matplotlib | 3.11.2 |
| OpenPyXL | 3.1.5 |
| pytest | 9.2.0 |

These are reference environment observations, not a claim that every version is independently locked by the repository.

## 29.5. Dependency Management

The current `requirements.txt` contains:

```text
-e .[dev]
```

This is an installation convenience, not a complete dependency lock file.

For reliable environment reproduction:

- Direct dependencies SHOULD be explicitly pinned.
- A lock file MUST be introduced for exact dependency resolution.
- The lock mechanism must capture transitive dependencies.
- The lock file must be maintained consistently with `pyproject.toml`.

The choice between `uv.lock`, pip-tools, or another suitable mechanism may be made during implementation.

`pyproject.toml` remains the source of package metadata and dependency declarations.

## 29.6. Virtual Environment

Development MUST use an isolated virtual environment.

The virtual environment MUST NOT be committed to Git.

Generated package artifacts and caches MUST be excluded through `.gitignore`.

## 29.7. Environment Metadata

Experiment metadata SHOULD capture:

- Python version
- Framework version
- Installed dependency versions
- Operating system
- Platform
- Architecture

Environment capture must be sufficiently detailed to explain differences between execution environments.

## 29.8. Reproducibility Layers

Reproducibility has three principal layers:

1. Configuration Reproducibility
2. Environment Reproducibility
3. Randomness Reproducibility

The framework MUST NOT claim universal bitwise reproducibility.

Different algorithms may consume random values differently even when they use identical seeds.

## 29.9. RNG Policy

The established policies are:

- Per-Trial seed assignment
- Mealpy-compatible optimizer randomness
- Algorithm-dependent random behavior

Uncontrolled random sources SHOULD be avoided.

Algorithms MUST use the supported random-state mechanism rather than introducing unrelated random generators without documentation.

## 29.10. Parallel Reproducibility

Windows Process Spawn behavior must be tested.

Parallel execution must not rely on inherited process state or unsafe global random generators.

Each Trial must have an independently identifiable seed and result.

## 29.11. Dependency Updates

Dependency updates must be controlled.

A dependency update SHOULD include:

- Compatibility review
- Lock file update
- Targeted tests
- Full Test Suite
- Documentation update when behavior changes

## 29.12. Decisions

1. Python 3.11 is the supported runtime.
2. Mealpy 3.0.3 remains pinned.
3. Direct dependency versions must be stabilized.
4. A proper lock file is required.
5. Virtual environments are mandatory for development.
6. Environment information must be recorded.
7. Bitwise reproducibility is not universally guaranteed.
8. Windows parallel execution requires explicit verification.

---

# Chapter 30 — Quality, Testing & Verification

## 30.1. Objective

This chapter defines quality standards and verification requirements.

## 30.2. Status Distinction

Frozen, Implemented, and Verified are independent statuses.

Every important feature must be evaluated against all three.

## 30.3. Testing Levels

### Unit Tests

Unit tests verify individual classes, functions, and contracts.

They SHOULD:

- Be deterministic
- Use controlled inputs
- Test success and failure conditions
- Avoid unnecessary external dependencies
- Use temporary directories for file operations

### Integration Tests

Integration tests verify interactions between multiple components.

Examples:

- TrialRunner with OptimizationProblem
- ExperimentRunner with Storage
- Storage with Validation
- AnalysisEngine with Aggregator
- ComparisonBuilder with StatisticalAnalyzer

### End-to-End Tests

End-to-End tests verify the complete execution path using actual components.

At least one real Mealpy optimizer MUST be used.

## 30.4. Test Independence

Tests must not depend on execution order.

Tests SHOULD use:

- Fixed seeds
- Temporary directories
- Independent test data
- Explicit dependency requirements

Optional Benchmark Providers may be skipped when their optional dependencies are unavailable, provided that the skip is explicit and correctly reported.

## 30.5. Regression Testing

Every meaningful change must be checked against existing behavior.

A new feature MUST NOT silently break:

- Existing data schemas
- Existing algorithm registration
- Execution behavior
- Storage behavior
- Analysis correctness
- Statistical calculations

## 30.6. End-to-End Acceptance

The real End-to-End test must exercise:

1. Algorithm execution
2. Trial creation
3. Experiment execution
4. Storage
5. Result validation
6. Analysis
7. Aggregation
8. Comparison
9. Statistical preparation
10. JSON serialization
11. Read-only analysis behavior

The End-to-End test must verify that analysis does not modify raw persisted records.

## 30.7. Acceptance Criteria

A feature is accepted when:

- Its architectural responsibility is clear.
- Its implementation matches the contract.
- Relevant tests pass.
- Existing tests do not regress.
- Data compatibility is preserved.
- Documentation is updated where needed.
- Known limitations are recorded.

## 30.8. Development Workflow

The standard workflow is:

```text
Feature Branch
      |
      v
Implementation
      |
      v
Targeted Tests
      |
      v
Review Changes
      |
      v
Merge into main
      |
      v
Full Test Suite
      |
      v
Final Verification
      |
      v
Push to Remote
```

## 30.9. Code Quality

Code SHOULD follow these principles:

- Readability
- Separation of Concerns
- Explicit error handling
- Appropriate type hints
- Useful docstrings
- Predictable public APIs
- Minimal unnecessary abstraction
- Controlled dependencies

## 30.10. Decisions

1. Unit, Integration, and End-to-End tests are required.
2. Regression testing is mandatory for meaningful changes.
3. End-to-End tests must include a real optimizer.
4. Raw data immutability during analysis must be verified.
5. Full Test Suite is required before major merges.
6. Documentation must reflect actual implementation.

---

# Chapter 31 — Algorithm Development & Integration Contract

## 31.1. Objective

This chapter defines how new metaheuristic algorithms are implemented and integrated.

## 31.2. Mealpy Integration

All supported algorithms MUST derive from:

```python
mealpy.Optimizer
```

Mealpy 3.0.3 is the reference integration version.

Algorithms must respect Mealpy's expected initialization and evolution lifecycle.

## 31.3. Algorithm Responsibilities

An algorithm is responsible for:

- Population initialization
- Search operators
- Candidate generation
- Solution updates
- Internal optimization logic

An algorithm is NOT responsible for:

- Experiment orchestration
- Trial scheduling
- Persistence
- Campaign analysis
- Reporting

These concerns belong to the shared framework components.

## 31.4. Algorithm Interface

The implementation must respect the Mealpy contract, including the relevant methods:

- `__init__`
- `initialize_variables`
- `evolve`

The precise method signatures and behavior must remain compatible with the pinned Mealpy version.

## 31.5. AlgorithmRegistry

The AlgorithmRegistry is explicit.

Rules:

1. Only valid Mealpy Optimizer subclasses may be registered.
2. Algorithm names must be unique.
3. Names are case-sensitive.
4. Registration is explicit.
5. Automatic discovery is not supported in Version 1.
6. Constructor parameters must be validated.
7. Semantic parameter validation remains the responsibility of the algorithm constructor.

A constructor accepting `**kwargs` may require additional semantic validation because signature inspection alone cannot establish whether every supplied argument is valid.

## 31.6. Algorithm Independence

Algorithms must not depend directly on benchmark provider implementations.

An algorithm receives a compatible Mealpy Problem interface.

It must not contain persistence or reporting code.

## 31.7. FE Accounting

FE accounting is centralized through EvaluationTracker.

Rules:

- FE increments before Objective execution.
- Failed evaluations count toward FE.
- Failed evaluations do not update best fitness.
- Failed evaluations do not update convergence records.
- Best solution and fitness are updated only after valid objective evaluation.

An algorithm MUST NOT independently maintain a conflicting FE counter for framework-level accounting.

## 31.8. Randomness

Randomness must follow the supported Mealpy and Trial seed mechanism.

Algorithms must avoid uncontrolled use of unrelated global random sources.

## 31.9. Algorithm Identity

Algorithm identity must include sufficient information to distinguish implementations and configurations:

- Name
- Module
- Class
- Package
- Parameters
- Source information where available

Two differently configured implementations MUST NOT be treated as identical merely because their names match.

## 31.10. Fair Comparison

Algorithm comparisons require consistent experimental conditions.

At minimum:

- Same optimization problem
- Same objective
- Same dimension
- Same bounds
- Same optimization direction
- Same requested FE budget
- Compatible FE policy
- Comparable seed protocol
- Comparable number of Trials
- Comparable execution environment

Algorithm-specific hyperparameters may differ.

## 31.11. Integration Acceptance

A new algorithm must pass:

1. Inheritance validation
2. Registry tests
3. Parameter validation
4. Initialization tests
5. Optimization tests
6. FE tests
7. Seed behavior tests
8. Result validation
9. Storage integration
10. Parallel execution tests
11. End-to-End integration

## 31.12. Decisions

1. Mealpy Optimizer inheritance is mandatory.
2. AlgorithmRegistry remains explicit.
3. Auto-discovery is excluded.
4. Algorithm logic remains independent of execution and persistence.
5. FE accounting remains centralized.
6. Seed handling must follow the framework contract.
7. Fair comparison conditions must be documented.
8. Algorithm identity must include implementation and parameter information.

---

# Chapter 32 — Problem Definition & Benchmark Integration Contract

## 32.1. Objective

This chapter defines the problem abstraction and the integration of external Benchmark Providers.

## 32.2. Problem Independence

Problems and algorithms must remain independent.

A Problem describes the optimization task.

An Algorithm describes how to search for a solution.

Neither must depend unnecessarily on the implementation details of the other.

## 32.3. OptimizationProblem

OptimizationProblem extends Mealpy Problem.

Its logical attributes include:

- Name
- Dimension
- Bounds
- Objective Function
- Minimize or Maximize
- Metadata

## 32.4. Supported Problem Type

Version 1 supports continuous, single-objective optimization.

The objective returns one finite scalar numeric value.

Vector-valued objectives are outside the Version 1 scope.

## 32.5. Bounds Validation

Bounds may be scalar or vector-valued.

The following conditions are mandatory:

- Dimension must be positive.
- Bounds must be finite.
- Lower and upper bounds must be real-valued.
- Vector dimensions must match the Problem dimension.
- Every lower bound must be strictly smaller than its corresponding upper bound.

## 32.6. Objective Validation

The objective must return a finite numeric scalar.

The following are invalid:

- NaN
- Positive Infinity
- Negative Infinity
- Non-numeric output
- Non-scalar output

Failed evaluations must be counted but must not update best-so-far information.

## 32.7. EvaluationTracker

EvaluationTracker centralizes:

- FE counting
- Best solution
- Best fitness
- Convergence history

The tracker increments FE before objective evaluation.

It updates best and convergence information only after a valid objective result.

## 32.8. Benchmark Provider Adapters

Current providers:

- Opfunu
- Enoppy

Each provider adapter is responsible for:

1. Obtaining the benchmark function.
2. Extracting dimension and bounds.
3. Identifying optimization direction.
4. Adapting the external objective.
5. Creating an OptimizationProblem.
6. Preserving provider provenance.
7. Reporting provider-related errors clearly.

The Core must not depend on provider-specific APIs.

## 32.9. Optional Dependencies

Benchmark provider dependencies remain optional.

Missing provider dependencies must result in clear and actionable errors.

Importing the Core must not require every optional provider to be installed.

## 32.10. Problem Identity

Problem identity must include:

- Name
- Category
- Objective identity
- Optimization direction
- Dimension
- Bounds
- Metadata
- Provider provenance where relevant

Two Problems with different objective definitions or materially different evaluation protocols must not be treated as equivalent.

## 32.11. Preflight

Preflight validates Problem construction without executing its Objective.

This prevents unexpected FE consumption before Trial execution.

## 32.12. Out-of-Scope Problem Types

Version 1 excludes:

- Binary
- Integer
- Categorical
- Mixed
- Multiobjective
- Native constrained
- Dynamic bounds
- Vector objective
- Multifidelity
- Parallel Objective evaluation

Penalty-based objective formulations are permitted but do not constitute native constraint handling.

## 32.13. Decisions

1. Problem and Algorithm remain independent.
2. OptimizationProblem is the standard Problem abstraction.
3. Continuous scalar optimization is the supported scope.
4. EvaluationTracker owns FE and convergence tracking.
5. Benchmark providers are integrated through adapters.
6. Optional providers must not become mandatory Core dependencies.
7. Problem identity must be sufficiently detailed for fair comparison.
8. Preflight must not consume Objective evaluations.

---

# Chapter 33 — Experiment Execution, Resource Management & Parallel Execution

## 33.1. Objective

This chapter defines the lifecycle of Experiments and Trials, execution modes, resource boundaries, and interruption behavior.

## 33.2. Component Responsibilities

| Component | Responsibility |
|---|---|
| ExperimentRunner | Experiment orchestration |
| TrialRunner | Execution of one Trial |
| OptimizationProblem | Problem definition |
| AlgorithmRegistry | Algorithm lookup |
| EvaluationTracker | FE and convergence |
| Storage | Persistence |
| Validation | Result correctness |

These responsibilities must remain distinct.

## 33.3. Execution Lifecycle

The standard lifecycle is:

```text
Metadata Validation
        |
        v
Preflight
        |
        v
Trial Scheduling
        |
        v
Trial Execution
        |
        v
Result Validation
        |
        v
Persistence
        |
        v
ExperimentResult
        |
        v
Final Audit
```

## 33.4. Trial Independence

Each Trial must have:

- Unique Trial identity within its Experiment
- Explicit seed
- Algorithm identity
- Problem identity
- Requested FE budget
- Actual FE count
- Best solution
- Best fitness
- Convergence information
- Timing
- Status

## 33.5. FE Budget

FE budget is applied per Trial.

The default policy is `mealpy_native`.

An accepted FE overshoot may occur at epoch boundaries.

Strict FE enforcement is deferred.

## 33.6. Execution Modes

Supported modes:

- Sequential
- Parallel

Parallel execution uses ProcessPoolExecutor at Trial level.

Each optimizer runs with:

```python
mode="single"
```

Parallel Objective evaluation is not supported.

## 33.7. Main Process Persistence

The main process is responsible for storing Trial results.

Workers must not directly write shared Experiment result files.

This reduces concurrent file access and simplifies result consistency.

## 33.8. Resource Management

The execution system must respect configured worker counts.

Important resources include:

- CPU
- RAM
- Worker processes
- Disk space
- Runtime

Version 1 does not implement an advanced adaptive resource scheduler.

## 33.9. Resume

Resume may reuse previously persisted successful Trials when:

- Their records are valid.
- Their identities match.
- Their Experiment metadata fingerprint matches.
- Their configuration remains compatible.

A changed configuration must not silently reuse incompatible results.

## 33.10. Retry

Retry may rerun eligible failed, interrupted, or cancelled Trials according to the configured retry policy.

Retry must not silently overwrite valid historical results.

## 33.11. Preflight Requirements

Preflight must validate:

- Metadata
- Algorithm registration
- Algorithm parameters
- Mealpy compatibility
- Problem construction
- Seed configuration
- Budget
- Parallel picklability where applicable

Preflight must not execute the Objective.

## 33.12. Interruption and Cancellation

Interrupted and Cancelled states must be distinguishable from ordinary failure and successful completion.

The framework must not mark a partially executed Trial as successful merely because a worker terminated.

Exact optimizer-state checkpointing and arbitrary mid-epoch recovery are outside Version 1.

## 33.13. Execution Scope Boundaries

Version 1 excludes:

- Distributed execution
- GPU scheduling
- Nested parallelism
- Parallel Objective evaluation
- Adaptive resource scheduling
- Exact mid-epoch optimizer-state recovery
- General-purpose Trial Timeout guarantees

## 33.14. Decisions

1. ExperimentRunner orchestrates Experiments.
2. TrialRunner executes one Trial.
3. FE budget is per Trial.
4. Parallel execution occurs at Trial level.
5. Optimizer mode remains `single`.
6. The main process persists results.
7. Resume reuses only valid compatible records.
8. Retry does not silently erase history.
9. Preflight must not evaluate the Objective.
10. Interrupted and Cancelled states remain distinguishable.

---

# Chapter 34 — Storage, Recovery & Data Lifecycle Contract

## 34.1. Objective

This chapter defines data persistence, atomic writing, validation, auditing, recovery, and lifecycle management.

## 34.2. Storage Format

JSON is the primary storage format in Version 1.

Files use UTF-8 encoding.

Serialization must reject non-standard numeric values.

The following rule applies:

```python
json.dumps(data, allow_nan=False)
```

## 34.3. Independent Trial Files

Each Trial must be persisted independently.

This protects valid Trial results from unrelated failures during the same Experiment.

## 34.4. Atomic Write

The current atomic writing process is:

1. Create a temporary file in the target directory.
2. Write the serialized content.
3. Flush the file.
4. Call `fsync` on the file.
5. Replace the target using `os.replace`.
6. Clean up temporary files when necessary.

This reduces the risk of incomplete writes.

However, directory synchronization is not currently performed.

Therefore, the framework must not claim complete durability under every power-loss or filesystem failure scenario.

## 34.5. Metadata and Result Separation

Metadata and ExperimentResult remain separate files.

This separation prevents the original configuration from being confused with the final execution state.

## 34.6. Validation Before Use

Persisted data must be validated before it is trusted by Analysis.

Validation covers:

- Schema
- Required fields
- Types
- Status semantics
- FE consistency
- Convergence consistency
- Identity consistency
- Numeric validity

## 34.7. Audit

Audit examines the integrity of the Experiment as a whole.

It must identify:

- Missing Trial files
- Unexpected Trial files
- Temporary files
- Invalid records
- Inconsistent references
- Seed mismatches
- Status counter mismatches
- Schema incompatibilities

## 34.8. Recovery

Recovery reconstructs ExperimentResult where possible from Metadata and valid Trial records.

It may infer timestamps when required, but inferred information must be explicitly identified.

Recovery must never fabricate a missing Trial or invent a fitness value.

## 34.9. Raw Data and Analysis Separation

Raw Experiment data is authoritative for the execution record.

Analysis outputs are derived artifacts.

Analysis must not modify raw Experiment data.

## 34.10. Schema Evolution

Schema changes require explicit versioning.

Migration must be:

- Documented
- Testable
- Traceable
- Explicit

Old valid records must not be silently rewritten merely because a newer Framework version is installed.

## 34.11. Trial Immutability

A valid persisted Trial must not be silently overwritten.

Retry and recovery operations must preserve historical information or create a clearly distinguishable new record.

## 34.12. Storage Scope Boundaries

Version 1 excludes:

- Database storage
- Distributed storage
- Cloud object storage
- Multi-file transactions
- Automatic backup management
- Content-addressed storage
- Cryptographic audit chains
- Complete crash-consistency guarantees

## 34.13. Decisions

1. JSON is the primary storage format.
2. Each Trial is stored independently.
3. Atomic writing is required.
4. Metadata and ExperimentResult remain separate.
5. Validation precedes trusted analysis.
6. Audit and Recovery remain distinct.
7. Analysis does not modify raw records.
8. Schema migration must be explicit.
9. Trial history must not be silently overwritten.

---

# Chapter 35 — Analysis, Aggregation, Comparison & Statistical Evaluation

## 35.1. Objective

This chapter defines the scientific analysis pipeline and the rules required for statistically valid comparison of metaheuristic algorithms.

## 35.2. Component Responsibilities

| Component | Responsibility |
|---|---|
| AnalysisEngine | Discovery, loading, and audit-aware analysis input preparation |
| ResultAggregator | Descriptive aggregation |
| ComparisonBuilder | Algorithm comparison matrices |
| StatisticalAnalyzer | Ranking and statistical tests |
| ConvergenceAnalyzer | FE-based convergence analysis |
| Reporting | Presentation and export |

## 35.3. Read-only Analysis

Analysis must be read-only.

It must not:

- Modify Trial files
- Rewrite Experiment Metadata
- Change ExperimentResult
- Perform automatic recovery
- Silently repair invalid records

Recovery belongs to Storage.

## 35.4. Incomplete Experiments

Valid Trials from incomplete Experiments may contribute to descriptive analysis.

However, incomplete or incompatible Experiments must not automatically qualify for inferential statistical comparison.

The eligibility rules must be explicit.

## 35.5. Aggregation

ResultAggregator groups valid successful Trial results by complete algorithm and problem identities and compatible execution protocols.

It also preserves status information for failed and other valid Trial states.

Descriptive metrics include:

- Success count
- Failure count
- Mean
- Median
- Sample standard deviation
- Minimum
- Maximum
- Interquartile range
- Best result
- Worst result

Sample standard deviation uses:

```python
ddof=1
```

Quartiles use the linear method.

Best and worst are interpreted according to the optimization direction.

## 35.6. Identity and Protocol Compatibility

Algorithm identity includes:

- Name
- Module
- Class
- Package
- Parameters
- Source information where available

Problem identity includes:

- Name
- Category
- Objective
- Optimization direction
- Dimension
- Bounds
- Metadata
- Provider provenance

Protocol compatibility includes:

- Requested FE budget
- FE policy
- Reproducibility policy
- Epoch limit where applicable
- Relevant algorithm and problem identities

Execution mode and `n_jobs` alone do not make two Experiments scientifically incompatible.

## 35.7. Trial Compatibility Gap

The current `validate_trial_compatibility` implementation compares important fields such as:

- Experiment ID
- Trial ID
- Seed
- Algorithm name
- Problem name
- Requested FE

It does not currently establish complete compatibility across all algorithm parameters, problem bounds, dimensions, and full metadata.

This is a known limitation.

**Required hardening:** before relying on compatibility checks as a complete scientific guarantee, the validation contract must be extended to compare the relevant algorithm and problem identities against Experiment Metadata.

Until this is implemented and verified, the limitation must remain visible in audit and acceptance decisions.

## 35.8. Duplicate Seeds and Statistical Identity

Seed uniqueness is required within a single Experiment.

Across different Experiments, repeated seed values may occur intentionally when the same seed protocol is used for comparable algorithm runs.

However, repeated seed observations must not be silently deduplicated or treated as independent additional evidence without an explicit policy.

The following rules apply:

1. Trial identity must be unique.
2. Seed lists must be preserved as actual observations, not only as sets.
3. Duplicate seed observations across Experiments must be detected.
4. Aggregation must not silently discard repeated Trial records.
5. Complete comparison eligibility must verify compatible seed protocols and observation multiplicities.
6. Until the implementation supports this policy fully, ambiguous duplicate-seed groups must be flagged and excluded from inferential comparison.

The current use of set-based seed summaries is not sufficient by itself to guarantee duplicate-seed correctness.

## 35.9. Comparison Matrices

ComparisonBuilder produces two conceptual matrices.

### Descriptive Matrix

Preserves available descriptive results, including incomplete and unavailable entries.

### Complete Matrix

Includes only eligible Problems for which all selected algorithms satisfy the comparison requirements.

Eligibility requires:

- Every selected algorithm has an aggregate record.
- Contributing Experiments pass the required audits.
- No disqualifying load errors exist.
- Each algorithm has at least one successful Trial.
- Protocols are compatible.
- Trial seed protocols are compatible.
- Observation multiplicities are consistent.

The Complete Matrix is the input for statistical analysis.

## 35.10. Statistical Unit

The statistical unit is the Problem or Dataset, not the individual Trial.

For example, three algorithms tested on ten datasets with thirty Trials per dataset produce ten statistical units, not three hundred independent units.

Treating Trials as independent datasets would create pseudoreplication and invalid inference.

## 35.11. Ranking

Algorithms are ranked independently on each Problem.

Rules:

- Minimize and Maximize are handled correctly.
- Best performance receives rank 1.
- Ties receive average ranks.

## 35.12. Friedman Test

Friedman testing requires:

- At least three algorithms.
- At least three Problems.
- A valid complete comparison matrix.

Reported values include:

- Friedman statistic
- p-value
- Degrees of freedom
- Kendall's W
- Significance interpretation

Insufficient data must produce an explicit `not_available` status rather than a fabricated result.

## 35.13. Wilcoxon Signed-Rank Test

Wilcoxon comparisons use paired per-Problem ranks, not raw fitness values.

The asymptotic `method="approx"` is used when required by zero differences or tied absolute differences.

This method evaluates rank differences and therefore does not preserve the magnitude of raw performance differences.

Reports must explain this limitation.

## 35.14. Nemenyi Test

Nemenyi analysis uses the Studentized Range distribution.

Outputs include:

- Average ranks
- Critical Difference
- Pairwise p-values
- Comparison information

An optional policy may require a significant Friedman result before interpreting post-hoc results.

## 35.15. Multiple Comparison Correction

Holm-Bonferroni correction is used where applicable for multiple pairwise tests.

Raw and adjusted p-values must both be retained.

Holm correction and Nemenyi testing must not be presented as interchangeable procedures.

## 35.16. Missing Data

Missing data must not be converted to zero.

Missing values must not be silently imputed.

Every exclusion or unavailable result must be visible.

`not_available` is a valid analytical status.

## 35.17. Convergence Analysis

ConvergenceAnalyzer processes successful audit-approved Trials.

It uses contiguous FE records and groups by compatible algorithm, problem, and protocol identities.

It calculates, at each FE:

- Number of available Trials
- Mean
- Median
- Sample standard deviation
- Minimum
- Maximum
- First quartile
- Third quartile
- Interquartile range

Aggregation is performed only over the common FE range.

Forward filling and extrapolation are prohibited.

Each original Trial curve must remain available in the analysis output.

## 35.18. Interpretation of Results

Reports must distinguish:

- Raw results
- Descriptive statistics
- Ranking results
- Inferential statistical tests
- Convergence behavior
- Audit findings
- Methodological limitations

A p-value alone does not establish practical importance.

## 35.19. Methodological Prohibitions

The Framework MUST NOT:

1. Treat individual Trials as independent datasets for Friedman analysis.
2. Compare incompatible algorithm or problem identities.
3. Use incomplete matrices for tests requiring complete observations.
4. Convert missing results to zero.
5. Silently exclude invalid records.
6. Modify raw data during analysis.
7. Interpret statistical significance as proof of practical superiority.
8. Silently collapse duplicate seed observations.

## 35.20. Current Implementation Status

The following capabilities have been implemented and tested:

- AnalysisEngine
- ResultAggregator
- ComparisonBuilder
- StatisticalAnalyzer
- Friedman
- Holm-Bonferroni
- Wilcoxon
- Nemenyi
- ConvergenceAnalyzer

The following are not yet implemented as complete reporting capabilities:

- Excel export
- Statistical plotting
- Convergence plot generation
- Analysis artifact persistence
- Full Analysis Run management

## 35.21. Future Scope

The following are future capabilities:

- Bayesian statistical analysis
- Advanced effect sizes
- Bootstrap confidence intervals
- Additional post-hoc tests
- Meta-analysis
- Automated interpretation
- Interactive dashboards

## 35.22. Decisions

1. Analysis is read-only.
2. Aggregation, Comparison, Statistics, and Convergence are separate responsibilities.
3. Statistical unit is the Problem or Dataset.
4. Complete comparison requires compatible identities and protocols.
5. Missing data must remain explicit.
6. Holm and Nemenyi have distinct responsibilities.
7. Convergence aggregation uses the common FE range.
8. Duplicate seed observations must not be silently collapsed.
9. Known validation gaps must remain documented until resolved.

---

# Chapter 36 — Reporting, Visualization & Research Artifacts Contract

## 36.1. Objective

This chapter defines how analysis results are presented, exported, and organized as research artifacts.

## 36.2. Analysis and Reporting Separation

Analysis performs calculations.

Reporting presents calculated results.

Reporting MUST NOT independently reimplement:

- Aggregation
- Ranking
- Statistical tests
- Convergence statistics
- Comparison eligibility

Reporting consumes the output of the analysis components.

## 36.3. Output Categories

Four output categories are defined:

| Category | Examples |
|---|---|
| Tabular | Statistical and comparison tables |
| Visualization | Convergence and statistical plots |
| Machine-readable | JSON analysis outputs |
| Audit | Validation and audit reports |

## 36.4. Source of Truth

The architecture distinguishes three levels:

1. Raw Experiment records are authoritative for actual execution.
2. Analysis JSON is the canonical machine-readable representation of derived analysis.
3. Excel and plots are presentation derivatives.

Excel and image files MUST NOT become the authoritative source of scientific results.

## 36.5. Excel Reporting

OpenPyXL is the reference Excel library.

The proposed workbook may contain:

| Worksheet | Content |
|---|---|
| Summary | Campaign and Experiment summary |
| Audit | Audit findings |
| Trial Results | Individual Trial results |
| Descriptive Stats | Mean, Median, SD, IQR |
| Comparison | Algorithm comparison matrix |
| Average Ranks | Average algorithm ranks |
| Statistical Tests | Friedman and pairwise tests |
| Convergence | Convergence statistics |

Excel output must:

- Preserve numeric values as numeric cells.
- Use clear column names.
- Preserve missing values appropriately.
- Include sufficient identity information.
- Avoid modifying source data.
- Remain traceable to its Analysis Run.

## 36.6. Convergence Visualization

The main convergence plot uses:

- X-axis: Function Evaluations
- Y-axis: Best-so-far Fitness
- One or more algorithm curves
- Appropriate statistical summaries
- Optional variability bands

Rules:

1. Use ConvergenceAnalyzer output.
2. Do not extrapolate.
3. Do not forward-fill missing values.
4. Respect the common FE range.
5. Respect optimization direction.
6. Label axes and units.
7. Provide a clear legend.

## 36.7. Statistical Visualization

Supported future plot types include:

- Average Rank Bar Chart
- Critical Difference Diagram
- Box Plot
- Violin Plot
- Rank Comparison
- Pairwise Statistical Comparison

The visualization must reflect the actual analytical method.

Plots must not replace statistical tests.

## 36.8. Critical Difference Diagram

Critical Difference Diagrams must be generated from valid Nemenyi outputs.

They must represent:

- Algorithm names
- Average ranks
- Critical Difference
- Significance level
- Comparison groups
- Test method

Groups must not be manually inferred from visual proximity.

## 36.9. Machine-readable Outputs

JSON is the canonical machine-readable format for derived analysis.

It must preserve:

- Analysis identity
- Input identities
- Results
- Statistical information
- Audit findings
- Schema version

Serialization must reject NaN and Infinity.

## 36.10. Analysis Run Structure

The proposed layout is:

```text
campaign_id/
    analysis/
        runs/
            analysis_001/
                analysis_config.json
                audit.json
                summary.json
                results.xlsx
                manifest.json
                plots/
                    convergence/
                    statistics/
                    runtime/
```

The exact output set may vary according to the selected analysis operations.

Not every Analysis Run must generate every possible artifact.

## 36.11. Analysis Manifest

A manifest should record:

- Analysis ID
- Creation timestamp
- Framework version
- Analysis schema version
- Input Experiment identities
- Analysis configuration
- Generated outputs
- Completion status

## 36.12. Reproducibility

An Analysis Run must retain enough configuration information to reproduce its outputs from the corresponding raw data.

Changing the analysis configuration must produce a new Analysis Run.

Existing results must not be silently overwritten.

## 36.13. Visualization Libraries

The reference tools are:

- Matplotlib for plots
- OpenPyXL for Excel
- JSON for structured output

Future visualization tools may be added without changing statistical calculations.

## 36.14. Plot Quality

Research plots SHOULD provide:

- Readable labels
- Correct units
- Appropriate legends
- Publication-quality resolution
- Consistent notation
- Minimal decorative effects
- PNG, PDF, and SVG export where appropriate

## 36.15. Out-of-Scope Reporting

Version 1 does not require:

- Interactive dashboards
- Web reporting
- Real-time visualization
- Automated scientific conclusions
- LaTeX report generation
- PowerPoint report generation
- Cloud report hosting

## 36.16. Decisions

1. Reporting is independent of Analysis.
2. Raw Experiment data remains authoritative for execution.
3. Analysis JSON is the canonical derived data representation.
4. Excel and plots are presentation derivatives.
5. OpenPyXL is the Excel reference tool.
6. Matplotlib is the visualization reference tool.
7. Critical Difference plots must reflect actual Nemenyi outputs.
8. Each Analysis Run must be independently identifiable.
9. Reporting must not modify raw data.
10. Automated scientific conclusions are outside Version 1.

---

# Chapter 37 — Benchmarking, Engineering & Hyperparameter Optimization Contract

## 37.1. Objective

This chapter defines how the shared Core supports three application domains.

## 37.2. Shared Architecture

Benchmarking, Engineering, and HPO are consumers of the shared MHA Core.

They must not create independent implementations of:

- ExperimentRunner
- TrialRunner
- Storage
- Validation
- Analysis

## 37.3. Benchmarking

Benchmarking evaluates and compares algorithms on standard optimization problems.

A Benchmark Experiment must specify:

- Benchmark function
- Dimension
- Bounds
- Optimization direction
- FE budget
- Trial seeds
- Algorithm configuration

Example:

```text
Algorithm: OriginalDE
Problem: Sphere
Dimension: 30
Bounds: [-100, 100]
Budget: 10000 FE
Trials: 30
```

## 37.4. Engineering Optimization

Engineering Optimization applies the shared framework to application-specific objective functions.

Engineering Problems must use the OptimizationProblem contract.

Problem-specific calculations remain inside the objective or associated problem implementation.

Penalty-based constraints are allowed.

Native constraint handling is not supported in Version 1.

## 37.5. Hyperparameter Optimization

HPO uses a metaheuristic algorithm to search for model configurations.

The conceptual mapping is:

| HPO Concept | Framework Concept |
|---|---|
| Hyperparameters | Decision Variables |
| Model Evaluation | Objective Evaluation |
| Validation Metric | Fitness |
| Metaheuristic | Optimizer |
| Configuration Evaluation | FE |

## 37.6. HPO as a Consumer

HPO is not an independent execution engine.

It reuses:

- OptimizationProblem
- AlgorithmRegistry
- TrialRunner
- ExperimentRunner
- Storage
- AnalysisEngine
- Reporting

## 37.7. Search Space

Version 1 supports continuous HPO search spaces only.

Example:

```python
search_space = {
    "learning_rate": {
        "lb": 0.0001,
        "ub": 0.1,
    },
    "regularization": {
        "lb": 0.001,
        "ub": 10.0,
    },
}
```

Integer, categorical, and mixed search spaces require future extensions.

Rounding continuous values into integer parameters is not considered a general solution for mixed search spaces.

## 37.8. Parameter Decoder

A Parameter Decoder converts a continuous solution vector into model hyperparameters.

Example:

```python
def decode_solution(solution):
    return {
        "learning_rate": float(solution[0]),
        "regularization": float(solution[1]),
    }
```

The Decoder must not be responsible for Experiment orchestration or persistence.

Transformations such as logarithmic scaling must be explicit and documented.

## 37.9. HPO Objective

The Objective evaluates the decoded model configuration.

Example:

```python
def objective(solution):
    params = decode_solution(solution)

    model = create_model(params)
    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    return validation_error(
        y_validation,
        predictions,
    )
```

The objective must return one finite scalar.

The evaluation strategy must avoid data leakage.

The test dataset must not be used for hyperparameter selection.

## 37.10. HPO FE Accounting

One Objective invocation represents one FE.

A model evaluation may involve multiple internal operations, epochs, or folds.

These internal operations do not automatically become separate Framework FE records.

Model training cost must be recorded separately where possible.

## 37.11. Randomness

HPO has multiple random sources:

1. Optimizer randomness
2. Model randomness
3. Data splitting randomness
4. Cross-validation randomness

These sources must be explicitly controlled and recorded.

The Trial seed alone is insufficient to guarantee full HPO reproducibility.

## 37.12. Resource Management

Model evaluation may be significantly more expensive than benchmark evaluation.

The Framework should record:

- FE
- Runtime
- Status
- Fitness
- Error information

Version 1 does not implement specialized HPO resource scheduling.

## 37.13. Parallelism

HPO uses the shared Trial-level ProcessPoolExecutor model.

Objective evaluation remains sequential within each Optimizer.

Nested parallelism is not part of the Version 1 contract.

## 37.14. Application Metadata

Application-specific metadata should identify the HPO task.

Example:

```python
problem_metadata = {
    "application": "hpo",
    "model": "random_forest",
    "evaluation_metric": "validation_error",
    "validation_strategy": "holdout",
}
```

Metadata must be sufficiently detailed to distinguish materially different evaluation protocols.

## 37.15. Comparison

Comparisons must follow Chapter 35.

For HPO, the best configuration must remain recoverable alongside its fitness.

## 37.16. Out-of-Scope Capabilities

Version 1 excludes:

- Native Integer Search
- Native Categorical Search
- Mixed Search Spaces
- Multiobjective HPO
- Multi-fidelity HPO
- Bayesian Optimization Engine
- Hyperband
- Successive Halving
- Neural Architecture Search
- Distributed Model Training
- GPU Resource Scheduling
- Automatic Data Pipeline Management

## 37.17. Decisions

1. Benchmarking, Engineering, and HPO are Core consumers.
2. They reuse shared execution and analysis components.
3. HPO supports continuous search spaces only.
4. Parameter decoding is a separate responsibility.
5. Model evaluation is the Objective.
6. One Objective invocation is one FE.
7. Randomness sources must be distinguished.
8. Parallelism remains at Trial level.
9. Best HPO configurations must be recoverable.
10. Mixed and multifidelity HPO remain future capabilities.

---

# Chapter 38 — Extensibility, Extension Architecture & Version Compatibility

## 38.1. Objective

This chapter defines how the Framework can evolve without unnecessary changes to the Core.

## 38.2. Extensibility Principles

The following principles apply:

1. Core Stability
2. Loose Coupling
3. High Cohesion
4. Explicit Contracts
5. Backward Compatibility
6. Testability
7. Minimal Core Changes
8. Controlled Extensibility

Extensibility does not justify introducing abstractions for hypothetical requirements.

## 38.3. Extension Categories

| Extension | Responsibility |
|---|---|
| Algorithm Extension | New optimization algorithm |
| Benchmark Extension | New benchmark provider |
| Problem Extension | New problem representation |
| Analysis Extension | Additional analysis methods |
| Reporting Extension | Additional output formats |
| HPO Extension | Advanced HPO capabilities |
| Storage Extension | Alternative persistence backend |

These are architectural categories, not a requirement for a universal Plugin System in Version 1.

## 38.4. Algorithm Extension

New algorithms must follow Chapter 31.

They must implement the Mealpy Optimizer contract and be explicitly registered.

## 38.5. Benchmark Extension

New providers must be integrated through adapters.

Core must not depend directly on external provider APIs.

## 38.6. Problem Extension

New problem types require explicit contracts for:

- Representation
- Search Space
- Validation
- Encoding
- Decoding
- Objective Evaluation
- FE Accounting
- Result Serialization

Binary, Integer, Categorical, Mixed, and Multiobjective extensions must not be introduced through scattered conditional logic.

## 38.7. Analysis Extension

New analysis methods must consume standard analysis data.

They must not modify raw records or duplicate unrelated analysis responsibilities.

## 38.8. Reporting Extension

New output formats may include:

- LaTeX
- PDF
- HTML
- Interactive Charts
- PowerPoint

They must consume calculated analysis results rather than reimplementing analysis logic.

## 38.9. Storage Extension

Future backends may include:

- SQLite
- PostgreSQL
- Cloud Storage
- Object Storage

They must provide compatible storage operations.

The ExperimentRunner must not become directly dependent on a particular database implementation.

## 38.10. Abstraction Policy

A new abstraction should be introduced only when it solves a real problem.

Useful justification includes:

- Multiple real implementations
- A stable shared contract
- Removal of undesirable coupling
- Improved testability
- Improved maintainability

A general-purpose Extension Manager is not required in Version 1.

## 38.11. API Versioning

Three version concepts are distinguished:

| Version | Responsibility |
|---|---|
| Framework Version | Overall software release |
| Public API Version | Programming interface compatibility |
| Data Schema Version | Persisted data structure |

They do not need to change simultaneously.

## 38.12. Semantic Versioning

Framework releases follow:

`MAJOR.MINOR.PATCH`

- MAJOR: incompatible public API or contract changes
- MINOR: backward-compatible functionality
- PATCH: compatible bug fixes

## 38.13. Schema Compatibility

Schema versions remain independent by data type.

A new Framework release may continue reading an older valid Trial schema.

Backward compatibility is governed by explicit supported-version policies.

It is not an unlimited guarantee for every future version.

## 38.14. Migration

Schema migrations must be:

- Explicit
- Documented
- Tested
- Traceable

Raw data must not be rewritten without a defined reason.

## 38.15. Deprecation

The deprecation process is:

```text
Existing API
    |
    v
Deprecation Warning
    |
    v
Migration Guidance
    |
    v
Compatibility Period
    |
    v
Removal in Major Version
```

Public API removals must be documented.

Where applicable, incompatible removals require a MAJOR version change.

## 38.16. Extension Organization

A future extension directory may be introduced when required.

It is not mandatory to create an empty `extensions/` package in Version 1.

## 38.17. Regression Requirements

Every extension must include appropriate:

- Unit Tests
- Integration Tests
- Regression Tests
- Schema Compatibility Tests where relevant
- End-to-End Tests where necessary

## 38.18. Decisions

1. Core stability is a priority.
2. Extensions should use explicit contracts.
3. Provider integration uses adapters.
4. New problem types require independent contracts.
5. No unnecessary universal Plugin System.
6. API and Schema versions are independent.
7. Semantic Versioning is adopted.
8. Migration must be explicit and tested.
9. Deprecation must follow a documented process.
10. Backward compatibility of persisted results is a design priority.

---

# Chapter 39 — Security, Reliability & Error Handling

## 39.1. Objective

This chapter defines predictable behavior under invalid input, computational failures, storage errors, interruptions, and resource limitations.

## 39.2. Error Categories

Errors are classified into five groups:

| Category | Examples |
|---|---|
| Input Errors | Invalid bounds, seeds, or configurations |
| Algorithm Errors | Initialization or evolution failure |
| Objective Errors | Exceptions, NaN, Infinity |
| Execution Errors | Worker crash, process failure |
| Storage Errors | Permission, disk full, corrupted JSON |

Each category must have an identifiable handling strategy.

## 39.3. Objective Errors

The Objective must return a finite scalar numeric value.

Rules:

- Failed evaluations count toward FE.
- Failed evaluations do not update best fitness.
- Failed evaluations do not update convergence.
- Error details should be recorded.
- Invalid results must not be silently accepted.

Automatically converting every exception into an arbitrary large fitness value is prohibited because it can conceal programming errors.

A deliberate penalty formulation inside an Objective is permitted when it is part of the defined optimization problem.

## 39.4. Algorithm Errors

If an algorithm fails during initialization or evolution:

- The Trial must not be marked successful.
- Error details must be retained where possible.
- Other Trials should continue when the execution architecture permits.
- The Experiment status must reflect the actual outcome.

The Framework must not silently substitute another algorithm or modify its parameters to conceal failure.

## 39.5. Trial Failure Isolation

A failed Trial must not destroy valid results from other Trials.

Example:

```text
Experiment
    |
    ├── Trial 1: Success
    ├── Trial 2: Success
    ├── Trial 3: Failed
    ├── Trial 4: Success
    └── Trial 5: Success
```

The four successful Trials remain available.

The failed Trial retains its failure status.

Analysis may use valid successful Trials under the relevant rules.

Inferential comparison remains subject to stricter completeness requirements.

## 39.6. Worker and Process Failures

Parallel execution may encounter:

- Worker crash
- Broken Process Pool
- Serialization failure
- Unexpected worker termination
- KeyboardInterrupt

Rules:

1. Previously persisted results must remain intact.
2. Worker failure must be identifiable.
3. Uncertain Trial states must not become Success.
4. Retry must follow the configured policy.
5. Workers must not write shared Experiment result files directly.

The main process remains responsible for persistence.

## 39.7. Timeout

The Framework distinguishes Trial Timeout and Experiment Timeout conceptually.

However, Version 1 does not guarantee safe interruption of a Mealpy Optimizer at arbitrary execution points.

FE budget remains the primary stopping mechanism.

Forced worker termination must not be treated as ordinary successful completion.

Advanced timeout management is future work.

## 39.8. Storage Reliability

Storage must use the atomic writing contract defined in Chapter 34.

It must also:

- Validate data before use.
- Reject invalid JSON records.
- Reject NaN and Infinity.
- Preserve independent Trial records.
- Avoid silent overwrites.
- Report disk and permission errors.

## 39.9. Path Security

Input and output paths must be validated.

The implementation must guard against:

- Path Traversal
- Unexpected paths outside the intended Campaign
- Invalid identifiers
- Unauthorized writes
- Unexpected symbolic links where relevant
- Unintended overwriting

Identifiers must not permit escape from their intended storage directory.

## 39.10. Resource Management

Important resources include:

- CPU
- RAM
- Worker processes
- Disk capacity
- Runtime

Version 1 controls worker count through `n_jobs`.

Advanced adaptive scheduling is not included.

A failed persistence operation must not be reported as successful execution.

## 39.11. Logging

Recommended levels:

| Level | Purpose |
|---|---|
| DEBUG | Technical details |
| INFO | Operation start and completion |
| WARNING | Abnormal but recoverable conditions |
| ERROR | Operation failure |
| CRITICAL | Serious framework disruption |

Useful log context includes:

- Campaign ID
- Experiment ID
- Trial ID
- Algorithm
- Problem
- Seed
- Error type
- Error message
- Timestamp

Logging does not replace structured Storage.

## 39.12. Information Security

Sensitive information must not be unnecessarily included in logs.

External input must be validated.

Unknown executable code must not be automatically loaded or executed.

Version 1 is a local research framework, not a multi-tenant secure execution service.

## 39.13. Recovery

After interruption:

1. Preserve existing records.
2. Audit the Experiment.
3. Identify valid Trials.
4. Identify missing or invalid Trials.
5. Recover only information that can be justified.
6. Retry only under the configured policy.

Lost Trial results must never be fabricated.

## 39.14. Out-of-Scope Reliability Features

Version 1 excludes:

- Fault-tolerant distributed execution
- Automatic Worker Recovery
- Exact Optimizer State Checkpointing
- Secure Multi-tenant Execution
- Sandboxed arbitrary code execution
- Advanced resource scheduling
- Complete crash-proof storage guarantees

## 39.15. Decisions

1. Errors must be explicit and traceable.
2. Failed Objective calls count toward FE.
3. Failed Trials must not destroy successful Trials.
4. Main process persistence is mandatory.
5. Interrupted and Cancelled states remain distinct.
6. Timeout guarantees are limited.
7. Path validation is required.
8. Logging does not replace Storage.
9. Recovery must not fabricate data.
10. Unknown executable code must not be automatically loaded.

---

# Chapter 40 — Configuration, CLI & User Experience

## 40.1. Objective

This chapter defines how users configure, execute, inspect, and analyze Experiments.

## 40.2. User Interface Principles

The user experience must provide:

1. Simplicity
2. Explicit Configuration
3. Reproducibility
4. Consistency
5. Clear Error Messages
6. Programmatic Accessibility
7. Minimal Unnecessary Configuration

## 40.3. Interaction Methods

Two primary interfaces are planned:

- Python API
- Command Line Interface

Python API is the foundational interface.

CLI is a lightweight interface over the same underlying APIs.

GUI and Web Dashboard are outside Version 1.

## 40.4. Configuration Format

JSON is the reference configuration format.

Proposed organization:

```text
configs/
    benchmarks/
    engineering/
    hpo/
```

## 40.5. Configuration Example

The following is an illustrative configuration, not a claim that every field is already supported by the current Metadata schema:

```json
{
    "schema_version": "1.0",
    "experiment": {
        "experiment_id": "sphere_de_001"
    },
    "algorithm": {
        "name": "OriginalDE",
        "parameters": {
            "epoch": 100,
            "pop_size": 50
        }
    },
    "problem": {
        "name": "Sphere",
        "dimension": 30,
        "bounds": {
            "lb": -100,
            "ub": 100
        },
        "minmax": "min"
    },
    "budget": {
        "max_fe": 5000,
        "policy": "mealpy_native"
    },
    "trials": {
        "seeds": [11, 22, 33, 44, 55]
    },
    "execution": {
        "mode": "parallel",
        "n_jobs": 4
    }
}
```

The actual configuration schema must remain consistent with the implemented Metadata validation contract.

## 40.6. Configuration Requirements

Configuration must:

- Have an explicit structure.
- Be versioned.
- Be validated before execution.
- Define required parameters.
- Avoid hidden changes to critical settings.
- Support reproducibility.

Defaults may be used only when their behavior is explicit and documented.

## 40.7. Configuration and Metadata

Configuration and Metadata are different.

| Configuration | Metadata |
|---|---|
| Input definition | Recorded Experiment information |
| Defined before execution | Persisted with the Experiment |
| Reusable | Part of the raw execution record |
| Expresses intended settings | Describes the actual recorded configuration |

After validation, the relevant configuration must be captured in Experiment Metadata.

## 40.8. Python API

Python API is the primary programmatic interface.

An illustrative future usage pattern is:

```python
from mha import ExperimentRunner

runner = ExperimentRunner(
    config="configs/benchmarks/sphere.json"
)

result = runner.run()
```

This is a design example, not a statement that the current implementation already exposes this exact constructor.

The public API must remain consistent with actual implementation.

## 40.9. CLI

Proposed commands:

```powershell
mha run configs/benchmarks/sphere.json

mha validate configs/benchmarks/sphere.json

mha audit campaign_001

mha analyze campaign_001

mha inspect campaign_001
```

Responsibilities:

| Command | Responsibility |
|---|---|
| run | Execute an Experiment |
| validate | Validate Configuration |
| audit | Inspect persisted records |
| analyze | Analyze a Campaign |
| inspect | Display stored information |

CLI must delegate to existing framework APIs.

It must not contain a separate execution engine.

## 40.10. Preflight

Before execution, Preflight must validate:

- Configuration
- Algorithm registration
- Algorithm parameters
- Problem construction
- Bounds
- FE budget
- Seeds
- Required dependencies
- Parallel picklability when applicable

Preflight must not execute the Objective.

## 40.11. Execution Status

The user should be able to inspect:

- Experiment ID
- Algorithm
- Problem
- Trial counts
- Completed Trials
- Failed Trials
- Running Trials where observable
- FE budget
- Runtime
- Overall status

## 40.12. Error Messages

Errors should identify:

- The invalid field or operation
- The cause
- The expected condition
- A correction where possible

Full Tracebacks should remain available for debugging.

## 40.13. Multiple Configurations

Configuration files may be organized by application domain.

The three application domains must continue using the shared execution infrastructure.

## 40.14. Future User Experience

Future capabilities may include:

- Experiment Templates
- Campaign Management
- Batch Execution
- Configuration Generation
- Progress Monitoring
- Interactive Terminal Output

These are not mandatory Version 1 features.

## 40.15. Decisions

1. Python API is the primary interface.
2. CLI is a lightweight wrapper.
3. JSON is the reference configuration format.
4. Configuration and Metadata remain separate.
5. Preflight occurs before execution.
6. Preflight does not evaluate Objective.
7. CLI does not implement a separate execution engine.
8. GUI and Web Dashboard are outside Version 1.

---

# Chapter 41 — Documentation, Examples & Developer Workflow

## 41.1. Objective

This chapter defines documentation standards and development practices.

The Framework must be understandable, usable, extendable, and reproducible by developers other than its original author.

## 41.2. Documentation Principles

Documentation must be:

- Accurate
- Clear
- Complete
- Consistent
- Maintainable
- Reproducible

Documentation must never describe an unimplemented capability as available.

## 41.3. Documentation Structure

Proposed organization:

```text
docs/
    architecture/
        overview.md
        execution.md
        storage.md
        analysis.md

    user_guide/
        installation.md
        configuration.md
        benchmarking.md
        analysis.md

    developer_guide/
        algorithm_development.md
        benchmark_adapter.md
        testing.md

    api/
```

Only necessary documentation files need to be created initially.

## 41.4. README

README must include:

- Project introduction
- Main objectives
- Implemented capabilities
- Known limitations
- Architecture overview
- Requirements
- Installation
- Basic usage example
- Test instructions
- Documentation references
- Development status

README should remain concise.

Detailed technical material belongs in separate documents.

## 41.5. User Guide

The User Guide should explain:

1. Installation
2. Problem creation
3. Algorithm registration
4. Experiment configuration
5. Experiment execution
6. Sequential and parallel execution
7. Result inspection
8. Audit
9. Campaign analysis
10. Reporting

All examples must use real implemented APIs.

## 41.6. Developer Guide

Developer documentation should explain:

- Module responsibilities
- Architecture
- Algorithm integration
- Problem integration
- Benchmark adapters
- Execution lifecycle
- Storage
- Validation
- Analysis
- Testing
- Git workflow

It should explain design decisions, not merely restate source code.

## 41.7. API Documentation

Public APIs should have suitable:

- Type hints
- Docstrings
- Parameter descriptions
- Return value descriptions
- Exception information
- Limitations
- Usage examples where useful

## 41.8. Examples

Proposed organization:

```text
examples/
    basic/
        simple_optimization.py

    benchmarks/
        compare_algorithms.py

    execution/
        parallel_trials.py

    analysis/
        campaign_analysis.py

    custom_algorithms/
        register_algorithm.py
```

Each example must:

- Have a clear purpose.
- State its dependencies.
- Be runnable.
- Explain expected output.
- Use actual Framework APIs.

## 41.9. Research Examples

Research examples must demonstrate valid experimental practice.

They should use:

- Common Problems
- Consistent FE budgets
- Explicit seed protocols
- Adequate Trial counts
- Appropriate statistical analysis

Examples must not imply that a small demonstration constitutes a reliable scientific conclusion.

## 41.10. Algorithm Development Guide

The algorithm development workflow is:

```text
Create Optimizer Class
        |
        v
Implement Mealpy Contract
        |
        v
Register Algorithm
        |
        v
Validate Parameters
        |
        v
Run Unit Tests
        |
        v
Run Integration Tests
        |
        v
Run End-to-End Test
        |
        v
Compare with Baselines
```

A new algorithm must comply with Chapter 31.

## 41.11. Testing Documentation

The testing guide must explain:

- Development dependency installation
- Full Test Suite
- Individual module tests
- Integration tests
- End-to-End tests
- Optional provider handling

Reference commands:

```powershell
python -m pytest -q

python -m pytest tests/test_core.py -q

python -m pytest tests/test_execution.py -q

python -m pytest tests/test_end_to_end.py -q
```

## 41.12. Git Workflow

The preferred workflow is:

```text
main
  |
  v
Feature Branch
  |
  v
Implementation
  |
  v
Tests
  |
  v
Review
  |
  v
Commit
  |
  v
Merge
  |
  v
Full Test Suite
  |
  v
Push
```

Direct development on `main` is not the default workflow.

## 41.13. Commit Messages

Commit messages must be concise and descriptive.

Examples:

```text
Add convergence analysis support
Fix trial metadata validation
Improve statistical comparison tests
```

## 41.14. Release Management

A release should include:

- Version identifier
- Updated CHANGELOG
- Full test verification
- Appropriate Git tag
- Known limitations
- Documentation updates

## 41.15. CHANGELOG

Recommended categories:

- Added
- Changed
- Fixed
- Deprecated
- Removed
- Security

Schema and architectural changes must be explicitly documented.

## 41.16. Capability Status Documentation

Documentation must distinguish:

- Frozen
- Implemented
- Verified

For example, Excel Reporting may be architecturally specified while remaining unimplemented.

## 41.17. Out-of-Scope Documentation

Version 1 does not require:

- Advanced Documentation Website
- Interactive Tutorials
- Video Tutorials
- Online Playground
- Automated Documentation Deployment

## 41.18. Decisions

1. README remains concise.
2. Architecture, User, and Developer documentation are separated.
3. Public APIs require suitable documentation.
4. Examples must be executable.
5. Examples must not rely on hypothetical APIs.
6. Research examples must follow fair comparison principles.
7. Feature Branch is the preferred development method.
8. Full Test Suite is required before major merges.
9. CHANGELOG records important changes.
10. Implementation status must be represented honestly.

---

# Chapter 42 — Final Architecture Decisions & Implementation Roadmap

## 42.1. Objective

This chapter consolidates the Version 1.2 architecture and defines its implementation boundaries and acceptance criteria.

No new independent architectural subsystem is introduced in this chapter.

## 42.2. Framework Identity

MHA-Framework is a modular, algorithm-independent framework for conducting metaheuristic optimization experiments.

Its main objectives are:

- Metaheuristic algorithm development
- Standard Benchmarking
- Engineering Optimization
- Continuous Hyperparameter Optimization
- Repeated experimental execution
- Reliable data persistence
- Descriptive and statistical analysis
- Fair algorithm comparison
- Reproducible research outputs

The Framework must not become dependent on one algorithm or one application domain.

## 42.3. Consolidated Architecture

The final logical architecture is:

```text
Application Layer
    |
    ├── Benchmarking
    ├── Engineering
    └── HPO
          |
          v
      Shared MHA Core
          |
          ├── Problem
          ├── Algorithm
          ├── Execution
          ├── Storage
          ├── Validation
          |
          v
       Analysis
          |
          ├── AnalysisEngine
          ├── Aggregation
          ├── Comparison
          ├── Statistics
          └── Convergence Analysis
                  |
                  v
               Reporting
                  |
                  ├── JSON
                  ├── Excel
                  └── Visualization
```

This is a logical architecture. It does not require every conceptual component to be a separate Python package.

## 42.4. Fundamental Version 1 Decisions

| Area | Final Decision |
|---|---|
| Python | 3.11 |
| Mealpy | 3.0.3 |
| Optimization Type | Continuous |
| Objective | Single Objective |
| Decision Variables | Bounded real values |
| Optimization Direction | Minimize / Maximize |
| Algorithm Interface | Mealpy Optimizer |
| Registry | Explicit |
| FE Policy | mealpy_native |
| RNG | Per-Trial, algorithm-dependent |
| Parallelism | ProcessPoolExecutor |
| Optimizer Mode | single |
| Storage | JSON |
| Configuration | JSON |
| Validation | Strict schema and semantic validation |
| Analysis | Read-only |
| Statistical Unit | Problem / Dataset |
| Benchmark Providers | Opfunu and Enoppy |
| Testing | pytest |

## 42.5. Version 1 Scope

Version 1 includes:

- Continuous Single-Objective Optimization
- Scalar objective evaluation
- Minimize and Maximize
- Bounded real-valued variables
- Mealpy-based Optimizers
- Sequential and parallel Trial execution
- FE-based budgets
- JSON persistence
- Experiment validation and audit
- Campaign analysis
- Aggregation
- Comparison matrices
- Statistical evaluation
- Convergence analysis

## 42.6. Explicitly Excluded Features

The following remain outside Version 1:

- Binary Optimization
- Integer and Categorical Optimization
- Mixed Search Spaces
- Multiobjective Optimization
- Native Constraint Handling
- Strict FE Enforcement
- GPU Execution
- Distributed Execution
- Database Storage
- Interactive Dashboard
- Automatic Plugin Discovery
- Exact Mid-Trial Checkpointing
- Advanced Resource Scheduling
- Multi-fidelity HPO

## 42.7. Architecture and Implementation Status

The following status reflects the implementation review performed on December 4, 2026.

| Capability | Frozen | Implemented | Verified |
|---|---|---|---|
| Foundation | Yes | Yes | Yes |
| OptimizationProblem | Yes | Yes | Yes |
| EvaluationTracker | Yes | Yes | Yes |
| AlgorithmRegistry | Yes | Yes | Yes |
| Trial Execution | Yes | Yes | Yes |
| Experiment Execution | Yes | Yes | Yes |
| Sequential Execution | Yes | Yes | Yes |
| Parallel Execution | Yes | Yes | Yes |
| JSON Storage | Yes | Yes | Yes |
| Atomic Writing | Yes | Yes | Yes |
| Validation | Yes | Yes | Yes |
| Audit | Yes | Yes | Yes |
| Recovery | Yes | Yes | Yes |
| AnalysisEngine | Yes | Yes | Yes |
| Aggregation | Yes | Yes | Yes |
| Comparison | Yes | Yes | Yes |
| Statistical Analysis | Yes | Yes | Yes |
| Convergence Analysis | Yes | Yes | Yes |
| Excel Reporting | Yes | No | No |
| Plot Generation | Yes | No | No |
| Analysis Run Manifest | Yes | No | No |
| General Configuration API | Yes | Partial | Partial |
| CLI | Yes | No | No |
| Advanced Documentation | Yes | Partial | Partial |

A status of Verified means the implemented behavior has relevant tests. It does not imply that every possible failure mode has been proven impossible.

## 42.8. Known Technical Gaps

The following issues must remain visible in the implementation roadmap.

### Dependency Reproducibility

The current direct dependencies are not all pinned, and a complete lock file is not present.

Required action: stabilize dependency resolution and verify installation in a clean environment.

### Trial Compatibility

Current Trial compatibility validation does not compare all relevant algorithm parameters and Problem metadata.

Required action: strengthen compatibility checks before treating them as a complete scientific guarantee.

### Duplicate Seed Semantics

Seed summaries and aggregation require stronger rules for duplicate observations across Experiments.

Required action: preserve observation multiplicities and prevent invalid inferential comparisons.

### Analysis Artifacts

The analysis pipeline is implemented, but complete persistence of Analysis Runs and their artifacts is not.

Required action: implement a separate Analysis Run lifecycle.

### Reporting

Excel and plotting are architecturally defined but not yet implemented.

Required action: implement them as consumers of analysis outputs.

### Configuration and CLI

The proposed configuration and CLI contracts are not fully implemented.

Required action: align the public interface with actual Metadata and execution behavior before publishing usage examples.

### Module Documentation

Some existing documentation and docstrings may refer to a configuration layer that does not currently exist.

Required action: reconcile documentation with the implemented location of Metadata validation.

## 42.9. Implementation Roadmap

The following roadmap defines the recommended development order.

### Phase 1 — Foundation and Reproducibility

- Pin direct dependencies.
- Introduce a dependency lock file.
- Verify installation in a clean environment.
- Review environment metadata capture.
- Validate reproducibility assumptions.

### Phase 2 — Core and Execution Hardening

- Review Core contracts.
- Test Objective failure behavior.
- Strengthen Trial compatibility validation.
- Review Resume and Retry behavior.
- Verify Windows parallel execution.
- Review interruption and worker failure handling.

### Phase 3 — Analysis and Statistical Reliability

- Strengthen identity and protocol compatibility.
- Resolve duplicate-seed semantics.
- Add edge-case statistical tests.
- Review missing-data handling.
- Verify statistical output consistency.

### Phase 4 — Reporting

- Implement Analysis Run management.
- Persist analysis configurations.
- Implement JSON analysis artifacts.
- Implement Excel Reporting.
- Implement Convergence Plots.
- Implement Statistical Plots.
- Implement Critical Difference Diagram rendering.

### Phase 5 — User Interface

- Stabilize Configuration Schema.
- Establish public Python API.
- Implement lightweight CLI.
- Add practical examples.

### Phase 6 — Documentation and Release

- Complete documentation.
- Run Full Test Suite.
- Run End-to-End tests.
- Review API compatibility.
- Review Schema compatibility.
- Prepare release notes.
- Publish the stable release.

The roadmap is a technical dependency order, not a fixed calendar schedule.

## 42.10. Version 1.2 Acceptance Criteria

The architecture is ready for final acceptance when:

1. Architectural decisions are internally consistent.
2. Module responsibilities are explicit.
3. Version 1 scope is unambiguous.
4. Future capabilities are clearly separated.
5. Data contracts are documented.
6. Algorithm and Problem contracts are documented.
7. Execution, Storage, and Validation responsibilities are clear.
8. Analysis and Reporting are independent.
9. Reproducibility policies are explicit.
10. Compatibility rules are defined.
11. Known implementation gaps are recorded.
12. No unimplemented capability is represented as available.
13. Existing Version 1.1 remains unchanged.
14. The final document is stored independently as Version 1.2.

## 42.11. Change Management After Freeze

After the final acceptance of Version 1.2:

- Implementation changes that preserve architectural contracts are permitted.
- Bug fixes that do not change architecture are permitted.
- Compatible extensions may be introduced through normal development.
- Fundamental contract changes require architectural review.
- Incompatible architectural changes must be documented in a subsequent architecture version.

Freeze does not stop software development.

It establishes a stable architectural reference.

## 42.12. Final Decisions

1. Chapter 42 is the final chapter of Version 1.2.
2. Version 1 remains Continuous Single Objective.
3. Benchmarking, Engineering, and HPO reuse the shared Core.
4. Raw data, Analysis Artifacts, and Reports remain separate.
5. Analysis remains read-only.
6. Future extensions must preserve Core stability.
7. Historical Experiment data must remain traceable.
8. Development follows the technical roadmap.
9. Frozen, Implemented, and Verified remain separate statuses.
10. Architectural changes must be documented and traceable.
11. Version 1.1 remains unchanged.
12. Version 1.2 becomes the new architecture reference only after final review and formal acceptance.

---

# Final Document Status

**Document:** Frozen — Version 1.2  
**Chapters:** 26–42  
**Total Chapters:** 17  
**Previous Version:** Frozen — Version 1.1  
**Scope:** Continuous Single-Objective Metaheuristic Optimization Framework

**Architecture Status:** Consolidated specification, pending formal final acceptance.

**Implementation Status:** Mixed; implemented capabilities and known gaps are explicitly documented.

**Verification Status:** Existing tests and the implementation snapshot are recorded separately from architectural decisions.

**Version 1.1 Preservation:** The previous document must remain unchanged.

**Version 1.2 Policy:** This document is the proposed replacement architecture reference for future development once the final review and formal acceptance are completed.

---

# End of Frozen — Version 1.2

MHA-Framework Architecture & Technical Design Specification

**End of Document**