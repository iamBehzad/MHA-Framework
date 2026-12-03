
"""
Benchmark adapters for MHA Framework.

Optional benchmark providers are imported lazily by their
corresponding adapter factories.
"""

from mha.benchmarks.opfunu import opfunu_problem_factory
from mha.benchmarks.enoppy import enoppy_problem_factory

__all__ = [
    "opfunu_problem_factory",
    "enoppy_problem_factory",
]
