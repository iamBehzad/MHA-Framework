
import math
from numbers import Real
from typing import Any

import numpy as np
from scipy.stats import friedmanchisquare, rankdata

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

    @staticmethod
    def friedman(
        prepared: dict,
        alpha: float = 0.05,
    ) -> dict:
        """
        Perform the Friedman test on prepared algorithm rankings.

        Rows represent problems and columns represent algorithms.
        Lower ranks indicate better performance.

        Parameters
        ----------
        prepared:
            Output returned by StatisticalAnalyzer.prepare().

        alpha:
            Significance level. Must be between 0 and 1.

        Returns
        -------
        dict
            JSON-serializable Friedman test results.

        Notes
        -----
        At least three algorithms and three complete problems
        are required.

        If all algorithms receive identical ranks in every
        problem, the test is reported as not available.
        """

        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, Real)
            or not math.isfinite(float(alpha))
            or not 0.0 < float(alpha) < 1.0
        ):
            raise ValueError(
                "alpha must be a finite number between 0 and 1."
            )

        alpha = float(alpha)

        if not isinstance(prepared, dict):
            raise ValueError(
                "prepared must be a dictionary."
            )

        algorithm_ids = prepared.get("algorithm_ids")
        problem_ids = prepared.get("problem_ids")
        rank_matrix = prepared.get("rank_matrix")

        if not isinstance(algorithm_ids, list):
            raise ValueError(
                "prepared.algorithm_ids must be a list."
            )

        if not isinstance(problem_ids, list):
            raise ValueError(
                "prepared.problem_ids must be a list."
            )

        if not isinstance(rank_matrix, list):
            raise ValueError(
                "prepared.rank_matrix must be a list."
            )

        algorithm_count = len(algorithm_ids)
        problem_count = len(problem_ids)

        if len(set(algorithm_ids)) != algorithm_count:
            raise ValueError(
                "prepared.algorithm_ids must contain unique IDs."
            )

        if len(set(problem_ids)) != problem_count:
            raise ValueError(
                "prepared.problem_ids must contain unique IDs."
            )

        if len(rank_matrix) != problem_count:
            raise ValueError(
                "rank_matrix row count must match problem_ids."
            )

        if any(
            not isinstance(row, (list, tuple))
            or len(row) != algorithm_count
            for row in rank_matrix
        ):
            raise ValueError(
                "Each rank_matrix row must contain exactly "
                "one rank per algorithm."
            )

        try:
            ranks = np.asarray(
                rank_matrix,
                dtype=float,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "rank_matrix must contain numeric values."
            ) from exc

        if not np.all(np.isfinite(ranks)):
            raise ValueError(
                "rank_matrix must contain only finite values."
            )

        if (
            np.any(ranks < 1.0)
            or np.any(ranks > algorithm_count)
        ):
            raise ValueError(
                "rank_matrix contains ranks outside the "
                "valid range."
            )

        # A rank row must preserve the sum of ranks,
        # including average ranks for tied algorithms.
        expected_rank_sum = (
            algorithm_count * (algorithm_count + 1) / 2
        )

        if not np.allclose(
            np.sum(ranks, axis=1),
            expected_rank_sum,
        ):
            raise ValueError(
                "Each rank_matrix row must preserve the "
                "expected rank sum."
            )

        result_base = {
            "test": "friedman",
            "alpha": alpha,
            "algorithm_count": algorithm_count,
            "problem_count": problem_count,
        }

        if algorithm_count < 3:
            return {
                **result_base,
                "status": "not_available",
                "reason": (
                    "At least three algorithms are required "
                    "for the Friedman test."
                ),
                "statistic": None,
                "p_value": None,
                "degrees_of_freedom": None,
                "kendall_w": None,
                "significant": None,
            }

        if problem_count < 3:
            return {
                **result_base,
                "status": "not_available",
                "reason": (
                    "At least three complete problems are "
                    "required for the Friedman test."
                ),
                "statistic": None,
                "p_value": None,
                "degrees_of_freedom": None,
                "kendall_w": None,
                "significant": None,
            }

        # If every algorithm has the same rank within
        # every problem, the tie correction is undefined.
        no_rank_variation = np.all(
            np.ptp(ranks, axis=1) == 0
        )

        if no_rank_variation:
            return {
                **result_base,
                "status": "not_available",
                "reason": (
                    "No rank variation exists between algorithms "
                    "across the complete problems."
                ),
                "statistic": None,
                "p_value": None,
                "degrees_of_freedom": algorithm_count - 1,
                "kendall_w": None,
                "significant": None,
            }

        # scipy expects one array per algorithm.
        algorithm_ranks = [
            ranks[:, index]
            for index in range(algorithm_count)
        ]

        test_result = friedmanchisquare(
            *algorithm_ranks
        )

        statistic = float(test_result.statistic)
        p_value = float(test_result.pvalue)

        if (
            not math.isfinite(statistic)
            or not math.isfinite(p_value)
        ):
            return {
                **result_base,
                "status": "not_available",
                "reason": (
                    "The Friedman test returned a non-finite "
                    "statistic or p-value."
                ),
                "statistic": None,
                "p_value": None,
                "degrees_of_freedom": algorithm_count - 1,
                "kendall_w": None,
                "significant": None,
            }

        kendall_w = (
            statistic
            / (
                problem_count
                * (algorithm_count - 1)
            )
        )

        return {
            **result_base,
            "status": "available",
            "reason": None,
            "statistic": statistic,
            "p_value": p_value,
            "degrees_of_freedom": algorithm_count - 1,
            "kendall_w": float(kendall_w),
            "significant": bool(p_value < alpha),
        }
        