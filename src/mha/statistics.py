
import math
from numbers import Real
from typing import Any

import numpy as np
from scipy.stats import rankdata


class StatisticalAnalyzer:
    """
    Prepare validated comparison data for statistical analysis.

    This module operates only on ComparisonBuilder output.
    It does not read experiment files or modify input data.

    All oriented fitness values are converted to minimization
    semantics: lower values represent better performance.
    """

    @staticmethod
    def _require_mapping(
        value: Any,
        field_name: str,
    ) -> dict:
        if not isinstance(value, dict):
            raise ValueError(
                f"{field_name} must be a dictionary."
            )

        return value

    @staticmethod
    def _validate_non_empty_string(
        value: Any,
        field_name: str,
    ) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{field_name} must be a non-empty string."
            )

        return value

    @staticmethod
    def _validate_finite_number(
        value: Any,
        field_name: str,
    ) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
        ):
            raise ValueError(
                f"{field_name} must be a finite numeric value."
            )

        normalized = float(value)

        if not math.isfinite(normalized):
            raise ValueError(
                f"{field_name} must be finite."
            )

        return normalized

    @classmethod
    def prepare(
        cls,
        comparison: dict,
    ) -> dict:
        """
        Validate and prepare the complete comparison matrix.

        Parameters
        ----------
        comparison:
            Output returned by ComparisonBuilder.build().

        Returns
        -------
        dict
            Validated algorithm/problem metadata, original fitness
            values, direction-normalized values, and average ranks.

        Notes
        -----
        Only comparison['complete_matrix'] is used for statistical
        preparation. Incomplete descriptive results are excluded.
        """

        comparison = cls._require_mapping(
            comparison,
            "comparison",
        )

        campaign_id = cls._validate_non_empty_string(
            comparison.get("campaign_id"),
            "comparison.campaign_id",
        )

        statistic = comparison.get("statistic")

        if statistic not in (
            "mean_fitness",
            "median_fitness",
        ):
            raise ValueError(
                "comparison.statistic must be "
                "'mean_fitness' or 'median_fitness'."
            )

        algorithms = cls._require_mapping(
            comparison.get("algorithms"),
            "comparison.algorithms",
        )

        problems = cls._require_mapping(
            comparison.get("problems"),
            "comparison.problems",
        )

        complete_matrix = cls._require_mapping(
            comparison.get("complete_matrix"),
            "comparison.complete_matrix",
        )

        eligibility = comparison.get("problem_eligibility")

        if not isinstance(eligibility, list):
            raise ValueError(
                "comparison.problem_eligibility must be a list."
            )

        if not algorithms:
            raise ValueError(
                "At least one algorithm is required."
            )

        algorithm_ids = sorted(algorithms)

        for algorithm_id in algorithm_ids:
            cls._validate_non_empty_string(
                algorithm_id,
                "comparison.algorithms key",
            )

            cls._require_mapping(
                algorithms[algorithm_id],
                f"comparison.algorithms[{algorithm_id!r}]",
            )

        eligibility_by_problem = {}

        for item in eligibility:
            if not isinstance(item, dict):
                raise ValueError(
                    "Each problem_eligibility item must be a dictionary."
                )

            problem_id = cls._validate_non_empty_string(
                item.get("problem_id"),
                "problem_eligibility.problem_id",
            )

            if problem_id in eligibility_by_problem:
                raise ValueError(
                    f"Duplicate eligibility record for {problem_id!r}."
                )

            eligibility_by_problem[problem_id] = item

        problem_ids = sorted(complete_matrix)

        fitness_rows = []
        oriented_rows = []
        rank_rows = []
        directions = {}

        for problem_id in problem_ids:
            cls._validate_non_empty_string(
                problem_id,
                "comparison.complete_matrix problem ID",
            )

            if problem_id not in problems:
                raise ValueError(
                    f"Problem metadata is missing for {problem_id!r}."
                )

            problem = cls._require_mapping(
                problems[problem_id],
                f"comparison.problems[{problem_id!r}]",
            )

            minmax = problem.get("minmax")

            if minmax not in ("min", "max"):
                raise ValueError(
                    f"Problem {problem_id!r} minmax must be "
                    "'min' or 'max'."
                )

            eligibility_record = eligibility_by_problem.get(
                problem_id
            )

            if (
                eligibility_record is None
                or eligibility_record.get("is_complete") is not True
            ):
                raise ValueError(
                    f"Problem {problem_id!r} is present in "
                    "complete_matrix but is not marked complete."
                )

            row = cls._require_mapping(
                complete_matrix[problem_id],
                f"comparison.complete_matrix[{problem_id!r}]",
            )

            if set(row) != set(algorithm_ids):
                raise ValueError(
                    f"Problem {problem_id!r} must contain exactly "
                    "the selected algorithm IDs."
                )

            fitness_values = [
                cls._validate_finite_number(
                    row[algorithm_id],
                    (
                        f"complete_matrix[{problem_id!r}]"
                        f"[{algorithm_id!r}]"
                    ),
                )
                for algorithm_id in algorithm_ids
            ]

            if minmax == "max":
                oriented_values = [
                    -value for value in fitness_values
                ]
            else:
                oriented_values = list(fitness_values)

            ranks = rankdata(
                oriented_values,
                method="average",
            ).tolist()

            fitness_rows.append(fitness_values)
            oriented_rows.append(oriented_values)
            rank_rows.append(
                [float(rank) for rank in ranks]
            )

            directions[problem_id] = minmax

        return {
            "campaign_id": campaign_id,
            "statistic": statistic,
            "algorithm_ids": algorithm_ids,
            "problem_ids": problem_ids,
            "algorithms": {
                algorithm_id: algorithms[algorithm_id]
                for algorithm_id in algorithm_ids
            },
            "problems": {
                problem_id: problems[problem_id]
                for problem_id in problem_ids
            },
            "directions": directions,
            "fitness_matrix": fitness_rows,
            "oriented_fitness_matrix": oriented_rows,
            "rank_matrix": rank_rows,
            "summary": {
                "algorithm_count": len(algorithm_ids),
                "complete_problem_count": len(problem_ids),
            },
        }
