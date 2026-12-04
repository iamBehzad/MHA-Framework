
import itertools
import math
from numbers import Real
from typing import Any

import numpy as np
from scipy.stats import (
    friedmanchisquare,
    rankdata,
    studentized_range,
    wilcoxon as scipy_wilcoxon,
)


class StatisticalAnalyzer:
    """
    Statistical analysis for algorithm comparison.

    Statistical unit:
        One problem/dataset is one independent block.

    All fitness values are oriented so lower is better.
    Pairwise tests operate on per-problem algorithm ranks, not raw
    objective values. This avoids direct comparison of objectives
    with different scales, but discards the magnitude of differences.
    """

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _require_mapping(value: Any, field_name: str) -> dict:
        if not isinstance(value, dict):
            raise ValueError(f"{field_name} must be a dictionary.")
        return value

    @staticmethod
    def _validate_non_empty_string(value: Any, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string.")
        return value

    @staticmethod
    def _validate_finite_number(value: Any, field_name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(
                f"{field_name} must be a finite numeric value."
            )

        normalized = float(value)

        if not math.isfinite(normalized):
            raise ValueError(f"{field_name} must be finite.")

        return normalized

    @staticmethod
    def _validate_alpha(alpha: Any) -> float:
        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, Real)
            or not math.isfinite(float(alpha))
            or not 0.0 < float(alpha) < 1.0
        ):
            raise ValueError(
                "alpha must be a finite number between 0 and 1."
            )

        return float(alpha)

    @classmethod
    def _validate_prepared(
        cls,
        prepared: dict,
        require_two_algorithms: bool = True,
        require_one_problem: bool = False,
    ) -> tuple[list[str], list[str], np.ndarray]:

        prepared = cls._require_mapping(prepared, "prepared")

        algorithm_ids = prepared.get("algorithm_ids")
        problem_ids = prepared.get("problem_ids")
        rank_matrix = prepared.get("rank_matrix")

        if not isinstance(algorithm_ids, list):
            raise ValueError("prepared.algorithm_ids must be a list.")

        if not isinstance(problem_ids, list):
            raise ValueError("prepared.problem_ids must be a list.")

        if not isinstance(rank_matrix, list):
            raise ValueError("prepared.rank_matrix must be a list.")

        if any(
            not isinstance(item, str) or not item.strip()
            for item in algorithm_ids
        ):
            raise ValueError(
                "prepared.algorithm_ids must contain non-empty strings."
            )

        if any(
            not isinstance(item, str) or not item.strip()
            for item in problem_ids
        ):
            raise ValueError(
                "prepared.problem_ids must contain non-empty strings."
            )

        if len(set(algorithm_ids)) != len(algorithm_ids):
            raise ValueError(
                "prepared.algorithm_ids must contain unique IDs."
            )

        if len(set(problem_ids)) != len(problem_ids):
            raise ValueError(
                "prepared.problem_ids must contain unique IDs."
            )

        algorithm_count = len(algorithm_ids)
        problem_count = len(problem_ids)

        if algorithm_count < 1:
            raise ValueError("At least one algorithm is required.")

        if require_two_algorithms and algorithm_count < 2:
            raise ValueError("At least two algorithms are required.")

        if require_one_problem and problem_count < 1:
            raise ValueError(
                "At least one complete problem is required."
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

        # np.asarray([]) has shape (0,), not (0, algorithm_count).
        # Preserve the expected shape explicitly for empty datasets.
        if problem_count == 0:
            ranks = np.empty(
                (0, algorithm_count),
                dtype=float,
            )
        else:
            try:
                ranks = np.asarray(rank_matrix, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "rank_matrix must contain numeric values."
                ) from exc

        if ranks.shape != (problem_count, algorithm_count):
            raise ValueError(
                "rank_matrix must have shape "
                "(problem_count, algorithm_count)."
            )

        if not np.all(np.isfinite(ranks)):
            raise ValueError(
                "rank_matrix must contain only finite values."
            )

        if (
            np.any(ranks < 1.0)
            or np.any(ranks > algorithm_count)
        ):
            raise ValueError(
                "rank_matrix contains ranks outside the valid range."
            )

        expected_rank_sum = (
            algorithm_count * (algorithm_count + 1) / 2.0
        )

        if problem_count and not np.allclose(
            np.sum(ranks, axis=1),
            expected_rank_sum,
        ):
            raise ValueError(
                "Each rank_matrix row must preserve the expected rank sum."
            )
        # Validate that each row is a legitimate average-rank vector.
        # This rejects invalid tie representations such as [1, 1, 3]
        # while accepting valid average ranks such as [1.5, 1.5, 3].
        if problem_count:
            expected_rows = np.vstack([
                rankdata(row, method="average")
                for row in ranks
            ])

            if not np.allclose(
                ranks,
                expected_rows,
                rtol=0.0,
                atol=1e-12,
            ):
                raise ValueError(
                    "Each rank_matrix row must contain valid "
                    "average ranks with consistent tie handling."
                )
        return algorithm_ids, problem_ids, ranks

    # ------------------------------------------------------------------
    # Preparation
    # ------------------------------------------------------------------

    @classmethod
    def prepare(cls, comparison: dict) -> dict:
        """
        Validate and prepare ComparisonBuilder output.

        Only complete_matrix is used. Each problem is one statistical
        block, regardless of the number of Trials used to aggregate it.
        """

        comparison = cls._require_mapping(comparison, "comparison")

        campaign_id = cls._validate_non_empty_string(
            comparison.get("campaign_id"),
            "comparison.campaign_id",
        )

        statistic = comparison.get("statistic")

        if statistic not in ("mean_fitness", "median_fitness"):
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
            raise ValueError("At least one algorithm is required.")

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
                    f"Problem {problem_id!r} minmax must be 'min' or 'max'."
                )

            eligibility_record = eligibility_by_problem.get(problem_id)

            if (
                eligibility_record is None
                or eligibility_record.get("is_complete") is not True
            ):
                raise ValueError(
                    f"Problem {problem_id!r} is present in complete_matrix "
                    "but is not marked complete."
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

            oriented_values = (
                [-value for value in fitness_values]
                if minmax == "max"
                else list(fitness_values)
            )

            row_ranks = rankdata(
                oriented_values,
                method="average",
            ).tolist()

            fitness_rows.append(fitness_values)
            oriented_rows.append(oriented_values)
            rank_rows.append(
                [float(rank) for rank in row_ranks]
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

    # ------------------------------------------------------------------
    # Friedman
    # ------------------------------------------------------------------

    @classmethod
    def friedman(
        cls,
        prepared: dict,
        alpha: float = 0.05,
    ) -> dict:

        alpha = cls._validate_alpha(alpha)

        algorithm_ids, problem_ids, ranks = cls._validate_prepared(
            prepared,
            require_two_algorithms=False,
        )

        algorithm_count = len(algorithm_ids)
        problem_count = len(problem_ids)

        base = {
            "test": "friedman",
            "alpha": alpha,
            "algorithm_count": algorithm_count,
            "problem_count": problem_count,
        }

        def unavailable(
            reason: str,
            degrees_of_freedom=None,
        ) -> dict:
            return {
                **base,
                "status": "not_available",
                "reason": reason,
                "statistic": None,
                "p_value": None,
                "degrees_of_freedom": degrees_of_freedom,
                "kendall_w": None,
                "significant": None,
            }

        if algorithm_count < 3:
            return unavailable(
                "At least three algorithms are required "
                "for the Friedman test."
            )

        if problem_count < 3:
            return unavailable(
                "At least three complete problems are required "
                "for the Friedman test."
            )

        if np.all(np.ptp(ranks, axis=1) == 0):
            return unavailable(
                "No rank variation exists between algorithms "
                "across the complete problems.",
                algorithm_count - 1,
            )

        test_result = friedmanchisquare(
            *(ranks[:, index] for index in range(algorithm_count))
        )

        statistic = float(test_result.statistic)
        p_value = float(test_result.pvalue)

        if (
            not math.isfinite(statistic)
            or not math.isfinite(p_value)
        ):
            return unavailable(
                "The Friedman test returned a non-finite "
                "statistic or p-value.",
                algorithm_count - 1,
            )

        kendall_w = statistic / (
            problem_count * (algorithm_count - 1)
        )

        return {
            **base,
            "status": "available",
            "reason": None,
            "statistic": statistic,
            "p_value": p_value,
            "degrees_of_freedom": algorithm_count - 1,
            "kendall_w": float(kendall_w),
            "significant": bool(p_value <= alpha),
        }

    # ------------------------------------------------------------------
    # Holm correction
    # ------------------------------------------------------------------

    @classmethod
    def holm(
        cls,
        p_values: dict[str, float],
        alpha: float = 0.05,
    ) -> dict:
        """Holm-Bonferroni step-down correction."""

        alpha = cls._validate_alpha(alpha)

        if not isinstance(p_values, dict):
            raise ValueError("p_values must be a dictionary.")

        if not p_values:
            return {
                "method": "holm",
                "alpha": alpha,
                "comparison_count": 0,
                "comparisons": {},
            }

        validated = {}

        for comparison_id, p_value in p_values.items():

            cls._validate_non_empty_string(
                comparison_id,
                "p_values key",
            )

            p_value = cls._validate_finite_number(
                p_value,
                f"p_values[{comparison_id!r}]",
            )

            if not 0.0 <= p_value <= 1.0:
                raise ValueError(
                    "p-values must be between 0 and 1."
                )

            validated[comparison_id] = p_value

        ordered = sorted(
            validated.items(),
            key=lambda item: (item[1], item[0]),
        )

        count = len(ordered)
        adjusted = {}
        running_max = 0.0

        for index, (comparison_id, raw_p) in enumerate(ordered):

            candidate = min(
                1.0,
                (count - index) * raw_p,
            )

            running_max = max(running_max, candidate)
            adjusted[comparison_id] = running_max

        comparisons = {}

        for order, (comparison_id, raw_p) in enumerate(
            ordered,
            start=1,
        ):

            adjusted_p = float(adjusted[comparison_id])

            comparisons[comparison_id] = {
                "raw_p_value": float(raw_p),
                "adjusted_p_value": adjusted_p,
                "reject_null": bool(adjusted_p <= alpha),
                "holm_order": order,
            }

        return {
            "method": "holm",
            "alpha": alpha,
            "comparison_count": count,
            "comparisons": comparisons,
        }

    # ------------------------------------------------------------------
    # Wilcoxon signed-rank pairwise tests
    # ------------------------------------------------------------------

    @classmethod
    def wilcoxon(
        cls,
        prepared: dict,
        alpha: float = 0.05,
        zero_method: str = "wilcox",
        correction: bool = False,
        alternative: str = "two-sided",
    ) -> dict:
        """
        Pairwise Wilcoxon signed-rank tests on per-problem ranks.

        The asymptotic method is selected deliberately. Exact Wilcoxon
        p-values are not generally valid when zero differences or tied
        absolute differences are present, both of which can occur with
        average ranks. Holm correction is applied to all pairwise tests.
        """

        alpha = cls._validate_alpha(alpha)

        if zero_method not in ("wilcox", "pratt", "zsplit"):
            raise ValueError(
                "zero_method must be 'wilcox', 'pratt', or 'zsplit'."
            )

        if alternative not in ("two-sided", "less", "greater"):
            raise ValueError(
                "alternative must be 'two-sided', 'less', or 'greater'."
            )

        if not isinstance(correction, bool):
            raise ValueError("correction must be a boolean.")

        algorithm_ids, problem_ids, ranks = cls._validate_prepared(
            prepared,
            require_two_algorithms=True,
        )

        if len(problem_ids) < 2:
            return {
                "test": "wilcoxon_signed_rank",
                "status": "not_available",
                "reason": (
                    "At least two complete problems are required "
                    "for paired Wilcoxon tests."
                ),
                "alpha": alpha,
                "comparison_count": 0,
                "comparisons": {},
                "holm": None,
            }

        raw_p_values = {}
        comparisons = {}

        for index_a, index_b in itertools.combinations(
            range(len(algorithm_ids)),
            2,
        ):

            id_a = algorithm_ids[index_a]
            id_b = algorithm_ids[index_b]

            differences = ranks[:, index_a] - ranks[:, index_b]

            comparison_id = f"{id_a}__vs__{id_b}"

            if np.allclose(
                differences,
                0.0,
                rtol=0.0,
                atol=1e-12,
            ):
                statistic = 0.0
                p_value = 1.0
                status = "identical"

            else:
                test_result = scipy_wilcoxon(
                    differences,
                    zero_method=zero_method,
                    correction=correction,
                    alternative=alternative,
                    method="approx",
                )

                statistic = float(test_result.statistic)
                p_value = float(test_result.pvalue)
                status = "available"

            raw_p_values[comparison_id] = p_value

            comparisons[comparison_id] = {
                "algorithm_a": id_a,
                "algorithm_b": id_b,
                "statistic": statistic,
                "p_value": p_value,
                "median_rank_difference_a_minus_b": float(
                    np.median(differences)
                ),
                "status": status,
            }

        holm_result = cls.holm(
            raw_p_values,
            alpha=alpha,
        )

        for comparison_id, result in comparisons.items():

            corrected = holm_result["comparisons"][comparison_id]

            result["holm_adjusted_p_value"] = (
                corrected["adjusted_p_value"]
            )

            result["significant_uncorrected"] = bool(
                result["p_value"] <= alpha
            )

            result["significant_holm"] = (
                corrected["reject_null"]
            )

        minimum_problem_count = math.ceil(
            math.log2((2.0 * len(comparisons)) / alpha)
        )
        below_screening_floor = len(problem_ids) < minimum_problem_count

        return {
            "test": "wilcoxon_signed_rank",
            "status": "available",
            "alpha": alpha,
            "zero_method": zero_method,
            "correction": correction,
            "alternative": alternative,
            "method": "approx",
            "comparison_count": len(comparisons),
            "comparisons": comparisons,
            "holm": holm_result,
            "inference_screening": {
                "status": (
                    "below_screening_floor"
                    if below_screening_floor
                    else "meets_screening_floor"
                ),
                "problem_count": len(problem_ids),
                "minimum_problem_count": minimum_problem_count,
                "is_formal_power_guarantee": False,
                "note": (
                    "This is a best-case p-value-resolution screening floor "
                    "for two-sided signed-rank testing across all pairs, not "
                    "a guarantee of adequate statistical power."
                ),
            },
            "note": (
                "Paired observations are per-problem ranks, not raw "
                "fitness values. The asymptotic Wilcoxon method is used "
                "to accommodate tied absolute differences and zeros. "
                "Holm correction controls family-wise error across "
                "all pairwise comparisons. Interpret p-values cautiously "
                "when inference_screening.status is below_screening_floor."
            ),
        }

    # ------------------------------------------------------------------
    # Nemenyi post-hoc
    # ------------------------------------------------------------------

    @classmethod
    def nemenyi(
        cls,
        prepared: dict,
        alpha: float = 0.05,
        friedman_result: dict | None = None,
        require_significant_friedman: bool = False,
    ) -> dict:
        """
        Nemenyi all-pairs post-hoc test using average ranks.

        CD = q_alpha * sqrt(k * (k + 1) / (6 * N))
        where q_alpha is the studentized-range quantile divided by sqrt(2).
        """

        alpha = cls._validate_alpha(alpha)

        if not isinstance(require_significant_friedman, bool):
            raise ValueError(
                "require_significant_friedman must be a boolean."
            )

        algorithm_ids, problem_ids, ranks = cls._validate_prepared(
            prepared,
            require_two_algorithms=True,
        )

        algorithm_count = len(algorithm_ids)
        problem_count = len(problem_ids)

        base = {
            "test": "nemenyi",
            "alpha": alpha,
            "algorithm_count": algorithm_count,
            "problem_count": problem_count,
            "algorithm_ids": list(algorithm_ids),
            "problem_ids": list(problem_ids),
        }

        if problem_count == 0:
            return {
                **base,
                "status": "not_available",
                "reason": (
                    "At least one complete problem is required "
                    "for the Nemenyi test."
                ),
                "critical_difference": None,
                "average_ranks": {},
                "comparisons": {},
            }

        if require_significant_friedman:

            if not isinstance(friedman_result, dict):
                raise ValueError(
                    "friedman_result is required when "
                    "require_significant_friedman=True."
                )

            if (
                friedman_result.get("status") != "available"
                or friedman_result.get("significant") is not True
            ):
                return {
                    **base,
                    "status": "not_available",
                    "reason": (
                        "Nemenyi post-hoc was not run because "
                        "the Friedman omnibus test was not significant."
                    ),
                    "critical_difference": None,
                    "average_ranks": {},
                    "comparisons": {},
                }

        average_ranks_array = np.mean(ranks, axis=0)

        standard_error = math.sqrt(
            algorithm_count * (algorithm_count + 1)
            / (6.0 * problem_count)
        )

        q_critical = float(
            studentized_range.ppf(
                1.0 - alpha,
                algorithm_count,
                np.inf,
            ) / math.sqrt(2.0)
        )

        critical_difference = q_critical * standard_error

        if (
            not math.isfinite(critical_difference)
            or critical_difference <= 0.0
        ):
            raise ValueError(
                "Nemenyi critical difference must be finite and positive."
            )

        comparisons = {}

        for index_a, index_b in itertools.combinations(
            range(algorithm_count),
            2,
        ):

            id_a = algorithm_ids[index_a]
            id_b = algorithm_ids[index_b]

            difference = abs(
                float(average_ranks_array[index_a])
                - float(average_ranks_array[index_b])
            )

            q_statistic = difference / standard_error

            p_value = float(
                studentized_range.sf(
                    q_statistic * math.sqrt(2.0),
                    algorithm_count,
                    np.inf,
                )
            )

            comparison_id = f"{id_a}__vs__{id_b}"

            comparisons[comparison_id] = {
                "algorithm_a": id_a,
                "algorithm_b": id_b,
                "average_rank_difference": float(difference),
                "q_statistic": float(q_statistic),
                "p_value": p_value,
                "significant": bool(
                    difference > critical_difference
                ),
            }

        return {
            **base,
            "status": "available",
            "reason": None,
            "average_ranks": {
                algorithm_id: float(average_ranks_array[index])
                for index, algorithm_id in enumerate(algorithm_ids)
            },
            "standard_error": float(standard_error),
            "q_critical": q_critical,
            "critical_difference": float(critical_difference),
            "comparisons": comparisons,
            "note": (
                "Lower average rank is better. A pair is significantly "
                "different when its absolute average-rank difference "
                "exceeds the Nemenyi critical difference."
            ),
        }

    # ------------------------------------------------------------------
    # Critical Difference Diagram data
    # ------------------------------------------------------------------

    @classmethod
    def critical_difference_diagram(
        cls,
        prepared: dict,
        nemenyi_result: dict | None = None,
        alpha: float = 0.05,
    ) -> dict:
        """
        Return plotting data for a Critical Difference Diagram.

        This method does not render an image. It returns average ranks,
        the CD interval, and maximal contiguous non-significant groups.
        """

        alpha = cls._validate_alpha(alpha)

        algorithm_ids, problem_ids, ranks = cls._validate_prepared(
            prepared,
            require_two_algorithms=True,
        )

        if not problem_ids:
            return {
                "status": "not_available",
                "reason": (
                    "At least one complete problem is required "
                    "for a Critical Difference Diagram."
                ),
                "average_ranks": [],
                "critical_difference": None,
                "groups": [],
            }

        if nemenyi_result is None:
            nemenyi_result = cls.nemenyi(
                prepared,
                alpha=alpha,
            )

        if (
            not isinstance(nemenyi_result, dict)
            or nemenyi_result.get("status") != "available"
        ):
            return {
                "status": "not_available",
                "reason": "A valid Nemenyi result is required.",
                "average_ranks": [],
                "critical_difference": None,
                "groups": [],
            }

        # Validate provenance and numerical consistency.
        if nemenyi_result.get("algorithm_ids") != algorithm_ids:
            raise ValueError(
                "Nemenyi result algorithm_ids do not match prepared data."
            )

        if nemenyi_result.get("problem_ids") != problem_ids:
            raise ValueError(
                "Nemenyi result problem_ids do not match prepared data."
            )

        if nemenyi_result.get("algorithm_count") != len(algorithm_ids):
            raise ValueError(
                "Nemenyi result algorithm_count does not match prepared data."
            )

        if nemenyi_result.get("problem_count") != len(problem_ids):
            raise ValueError(
                "Nemenyi result problem_count does not match prepared data."
            )

        supplied_alpha = cls._validate_finite_number(
            nemenyi_result.get("alpha"),
            "nemenyi_result.alpha",
        )

        if not math.isclose(
            supplied_alpha,
            alpha,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "Nemenyi result alpha does not match diagram alpha."
            )


        # Validate numerical provenance of the Nemenyi result.
        standard_error = cls._validate_finite_number(
            nemenyi_result.get("standard_error"),
            "nemenyi_result.standard_error",
        )

        q_critical = cls._validate_finite_number(
            nemenyi_result.get("q_critical"),
            "nemenyi_result.q_critical",
        )

        critical_difference = cls._validate_finite_number(
            nemenyi_result.get("critical_difference"),
            "nemenyi_result.critical_difference",
        )

        if (
            standard_error <= 0.0
            or q_critical <= 0.0
            or critical_difference <= 0.0
        ):
            raise ValueError(
                "Nemenyi numerical values must be positive."
            )

        expected_standard_error = math.sqrt(
            len(algorithm_ids) * (len(algorithm_ids) + 1)
            / (6.0 * len(problem_ids))
        )

        expected_q_critical = float(
            studentized_range.ppf(
                1.0 - alpha,
                len(algorithm_ids),
                np.inf,
            ) / math.sqrt(2.0)
        )

        expected_critical_difference = (
            expected_q_critical * expected_standard_error
        )

        numerical_checks = {
            "standard_error": (
                standard_error,
                expected_standard_error,
            ),
            "q_critical": (
                q_critical,
                expected_q_critical,
            ),
            "critical_difference": (
                critical_difference,
                expected_critical_difference,
            ),
        }

        for field_name, (supplied, expected) in numerical_checks.items():

            if not math.isclose(
                supplied,
                expected,
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"Nemenyi result {field_name} is inconsistent "
                    "with the algorithm count, problem count, "
                    "and alpha."
                )


        calculated_average_ranks = {
            algorithm_id: float(np.mean(ranks[:, index]))
            for index, algorithm_id in enumerate(algorithm_ids)
        }

        supplied_average_ranks = nemenyi_result.get("average_ranks")

        if not isinstance(supplied_average_ranks, dict):
            raise ValueError(
                "Nemenyi result average_ranks must be a dictionary."
            )

        if set(supplied_average_ranks) != set(algorithm_ids):
            raise ValueError(
                "Nemenyi result average_ranks do not match algorithm IDs."
            )

        for algorithm_id, expected in calculated_average_ranks.items():

            supplied = cls._validate_finite_number(
                supplied_average_ranks[algorithm_id],
                f"nemenyi_result.average_ranks[{algorithm_id!r}]",
            )

            if not math.isclose(
                supplied,
                expected,
                rel_tol=0.0,
                abs_tol=1e-10,
            ):
                raise ValueError(
                    "Nemenyi result average_ranks do not match prepared data."
                )

        ordered = sorted(
            calculated_average_ranks.items(),
            key=lambda item: (item[1], item[0]),
        )

        # Generate maximal contiguous intervals whose endpoints
        # differ by no more than CD. Overlapping groups are allowed.
        candidate_groups = []

        for start in range(len(ordered)):

            for end in range(start + 1, len(ordered)):

                difference = (
                    ordered[end][1] - ordered[start][1]
                )

                if difference <= critical_difference:
                    candidate_groups.append({
                        "algorithms": [
                            item[0]
                            for item in ordered[start:end + 1]
                        ],
                        "start_rank": float(ordered[start][1]),
                        "end_rank": float(ordered[end][1]),
                    })

        maximal_groups = []

        for group in candidate_groups:

            members = set(group["algorithms"])

            if not any(
                members < set(other["algorithms"])
                for other in candidate_groups
            ):
                maximal_groups.append(group)

        return {
            "status": "available",
            "alpha": alpha,
            "problem_count": len(problem_ids),
            "critical_difference": critical_difference,
            "average_ranks": [
                {
                    "algorithm_id": algorithm_id,
                    "average_rank": average_rank,
                }
                for algorithm_id, average_rank in ordered
            ],
            "groups": maximal_groups,
            "axis": {
                "minimum": 1.0,
                "maximum": float(len(algorithm_ids)),
                "direction": "lower_is_better",
            },
            "note": (
                "Groups connect algorithms whose average-rank difference "
                "does not exceed the Nemenyi CD. Groups may overlap."
            ),
        }

    # ------------------------------------------------------------------
    # Pairwise Win / Tie / Loss
    # ------------------------------------------------------------------

    @classmethod
    def pairwise_win_tie_loss(
        cls,
        prepared: dict,
        tolerance: float = 1e-12,
    ) -> dict:
        """
        Count per-problem wins, ties, and losses using ranks.

        For each pair, a lower rank is a win. These are descriptive
        counts, not a hypothesis test or an inferential conclusion.
        """

        tolerance = cls._validate_finite_number(
            tolerance,
            "tolerance",
        )

        if tolerance < 0:
            raise ValueError(
                "tolerance must be non-negative."
            )

        algorithm_ids, problem_ids, ranks = cls._validate_prepared(
            prepared,
            require_two_algorithms=True,
        )

        comparisons = {}

        for index_a, index_b in itertools.combinations(
            range(len(algorithm_ids)),
            2,
        ):

            id_a = algorithm_ids[index_a]
            id_b = algorithm_ids[index_b]

            wins_a = 0
            ties = 0
            wins_b = 0

            for row in ranks:

                difference = row[index_a] - row[index_b]

                if difference < -tolerance:
                    wins_a += 1
                elif difference > tolerance:
                    wins_b += 1
                else:
                    ties += 1

            comparisons[f"{id_a}__vs__{id_b}"] = {
                "algorithm_a": id_a,
                "algorithm_b": id_b,
                "algorithm_a_wins": wins_a,
                "ties": ties,
                "algorithm_b_wins": wins_b,
                "problem_count": len(problem_ids),
            }

        summary = {}

        for algorithm_index, algorithm_id in enumerate(algorithm_ids):

            wins = 0
            ties = 0
            losses = 0

            for row in ranks:

                for other_index in range(len(algorithm_ids)):

                    if algorithm_index == other_index:
                        continue

                    difference = (
                        row[algorithm_index] - row[other_index]
                    )

                    if difference < -tolerance:
                        wins += 1
                    elif difference > tolerance:
                        losses += 1
                    else:
                        ties += 1

            summary[algorithm_id] = {
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "comparisons": (
                    len(problem_ids) * (len(algorithm_ids) - 1)
                ),
            }

        is_available = len(problem_ids) > 0

        return {
            "method": "pairwise_win_tie_loss",
            "status": (
                "available"
                if is_available
                else "not_available"
            ),
            "reason": (
                None
                if is_available
                else (
                    "At least one complete problem is required "
                    "for pairwise win/tie/loss analysis."
                )
            ),
            "unit": "problem",
            "comparison_count": len(comparisons),
            "comparisons": comparisons,
            "algorithm_summary": summary,
            "note": (
                "Descriptive per-problem rank counts; these counts "
                "do not replace paired significance tests."
            ),
        }


    # ------------------------------------------------------------------
    # Unified analysis entry point
    # ------------------------------------------------------------------

    @classmethod
    def analyze(
        cls,
        prepared: dict,
        alpha: float = 0.05,
        run_wilcoxon: bool = True,
        run_nemenyi: bool = True,
        require_significant_friedman: bool = True,
    ) -> dict:
        """Run the complete statistical analysis suite."""

        alpha = cls._validate_alpha(alpha)

        if not isinstance(run_wilcoxon, bool):
            raise ValueError("run_wilcoxon must be a boolean.")

        if not isinstance(run_nemenyi, bool):
            raise ValueError("run_nemenyi must be a boolean.")

        if not isinstance(require_significant_friedman, bool):
            raise ValueError(
                "require_significant_friedman must be a boolean."
            )

        # Validate once up front, including empty-problem shape handling.
        cls._validate_prepared(
            prepared,
            require_two_algorithms=True,
        )

        friedman_result = cls.friedman(
            prepared,
            alpha=alpha,
        )

        wilcoxon_result = (
            cls.wilcoxon(prepared, alpha=alpha)
            if run_wilcoxon
            else None
        )

        nemenyi_result = (
            cls.nemenyi(
                prepared,
                alpha=alpha,
                friedman_result=friedman_result,
                require_significant_friedman=(
                    require_significant_friedman
                ),
            )
            if run_nemenyi
            else None
        )

        if (
            run_nemenyi
            and nemenyi_result is not None
            and nemenyi_result.get("status") == "available"
        ):
            cd_result = cls.critical_difference_diagram(
                prepared,
                nemenyi_result=nemenyi_result,
                alpha=alpha,
            )

        elif run_nemenyi:
            cd_result = {
                "status": "not_available",
                "reason": (
                    "Nemenyi result is not available; "
                    "Critical Difference Diagram was not generated."
                ),
                "average_ranks": [],
                "critical_difference": None,
                "groups": [],
            }

        else:
            cd_result = None

        wtl_result = cls.pairwise_win_tie_loss(prepared)

        return {
            "campaign_id": prepared.get("campaign_id"),
            "alpha": alpha,
            "friedman": friedman_result,
            "wilcoxon": wilcoxon_result,
            "nemenyi": nemenyi_result,
            "critical_difference_diagram": cd_result,
            "pairwise_win_tie_loss": wtl_result,
        }
