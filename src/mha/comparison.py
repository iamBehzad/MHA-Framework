
import math
from numbers import Real
from typing import Any


class ComparisonBuilder:
    """
    Build algorithm-versus-problem comparison matrices
    from ResultAggregator output.

    Responsibilities:
    - Preserve algorithm and problem configuration identities.
    - Build a descriptive fitness matrix.
    - Identify complete problem blocks eligible for statistical tests.
    - Preserve incomplete and unavailable results with explicit reasons.
    - Never load or modify stored experiment files.

    A problem is eligible for the complete matrix only when:
    - Every selected algorithm has an aggregated record for that problem.
    - Every contributing Experiment for every selected algorithm
      has a complete audit.
    - Every selected algorithm has at least one successful Trial.
    - No contributing Experiment has loading errors.
    """

    SUPPORTED_STATISTICS = (
        "mean_fitness",
        "median_fitness",
    )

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
    def _validate_fitness(
        value: Any,
        field_name: str,
    ) -> float | None:
        if value is None:
            return None

        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
        ):
            raise ValueError(
                f"{field_name} must be a finite numeric value or None."
            )

        normalized = float(value)

        if not math.isfinite(normalized):
            raise ValueError(
                f"{field_name} must be finite."
            )

        return normalized

    @staticmethod
    def _validate_non_negative_integer(
        value: Any,
        field_name: str,
    ) -> int:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise ValueError(
                f"{field_name} must be a non-negative integer."
            )

        return value

    @staticmethod
    def _canonical_identity(
        value: dict,
        field_name: str,
    ) -> str:
        """
        Return a deterministic identity representation.

        Aggregation already creates canonical IDs. This method
        is used only to detect inconsistent records sharing an ID.
        """

        import json

        try:
            return json.dumps(
                value,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{field_name} must contain JSON-compatible values."
            ) from exc

    @classmethod
    def _validate_algorithm(
        cls,
        record: dict,
    ) -> tuple[str, dict]:
        algorithm_id = cls._validate_non_empty_string(
            record.get("algorithm_id"),
            "record.algorithm_id",
        )

        algorithm = cls._require_mapping(
            record.get("algorithm"),
            "record.algorithm",
        )

        return algorithm_id, algorithm

    @classmethod
    def _validate_problem(
        cls,
        record: dict,
    ) -> tuple[str, dict]:
        problem_id = cls._validate_non_empty_string(
            record.get("problem_id"),
            "record.problem_id",
        )

        problem = cls._require_mapping(
            record.get("problem"),
            "record.problem",
        )

        minmax = problem.get("minmax")

        if minmax not in ("min", "max"):
            raise ValueError(
                "record.problem.minmax must be 'min' or 'max'."
            )

        return problem_id, problem

    @classmethod
    def _group_audit_quality(
        cls,
        record: dict,
    ) -> dict:
        """
        Check audit and loading quality for every contributing Experiment.

        Experiment IDs may be None according to the Aggregation contract.
        Quality records are matched by position because None is not a
        unique identifier and may occur more than once.
        """

        experiment_ids = record.get("experiment_ids")

        if not isinstance(experiment_ids, list):
            raise ValueError(
                "record.experiment_ids must be a list."
            )

        seen_ids = set()

        for experiment_id in experiment_ids:
            if experiment_id is not None:
                cls._validate_non_empty_string(
                    experiment_id,
                    "record.experiment_ids item",
                )

                if experiment_id in seen_ids:
                    raise ValueError(
                        "record.experiment_ids must not contain "
                        "duplicate non-None values."
                    )

                seen_ids.add(experiment_id)

        quality_items = record.get("experiment_quality")

        if not isinstance(quality_items, list):
            raise ValueError(
                "record.experiment_quality must be a list."
            )

        reasons = []

        if not experiment_ids:
            reasons.append(
                "No contributing Experiments are recorded."
            )

        if len(quality_items) != len(experiment_ids):
            reasons.append(
                "Experiment quality records do not match "
                "the contributing Experiment count."
            )

        for index, (experiment_id, item) in enumerate(
            zip(experiment_ids, quality_items)
        ):
            if not isinstance(item, dict):
                raise ValueError(
                    "Each experiment_quality item must be a dictionary."
                )

            quality_experiment_id = item.get("experiment_id")

            if quality_experiment_id is not None:
                cls._validate_non_empty_string(
                    quality_experiment_id,
                    "experiment_quality.experiment_id",
                )

            if quality_experiment_id != experiment_id:
                reasons.append(
                    f"Experiment quality record at position {index} "
                    "does not match its Experiment ID."
                )

            if (
                item.get("audit_status") != "complete"
                or item.get("audit_is_complete") is not True
            ):
                status = item.get(
                    "audit_status",
                    "unknown",
                )

                reasons.append(
                    f"Experiment {experiment_id!r} audit status "
                    f"is {status!r}, not complete."
                )

            load_errors = item.get("load_errors", [])

            if not isinstance(load_errors, list):
                raise ValueError(
                    f"Experiment {experiment_id!r} load_errors "
                    "must be a list."
                )

            if load_errors:
                reasons.append(
                    f"Experiment {experiment_id!r} has loading errors."
                )

        return {
            "is_audit_complete": not reasons,
            "contributing_experiment_count": len(experiment_ids),
            "quality_record_count": len(quality_items),
            "reasons": reasons,
        }

    
    
    
    @classmethod
    def _validate_record(
        cls,
        record: dict,
        statistic: str,
    ) -> dict:
        if not isinstance(record, dict):
            raise ValueError(
                "Each aggregation record must be a dictionary."
            )

        algorithm_id, algorithm = cls._validate_algorithm(
            record
        )

        problem_id, problem = cls._validate_problem(
            record
        )

        fitness = cls._validate_fitness(
            record.get(statistic),
            f"record.{statistic}",
        )

        successful_count = cls._validate_non_negative_integer(
            record.get("successful_trial_count"),
            "record.successful_trial_count",
        )

        if successful_count == 0 and fitness is not None:
            raise ValueError(
                "A group without successful Trials cannot "
                "have a fitness statistic."
            )

        if successful_count > 0 and fitness is None:
            raise ValueError(
                "A group with successful Trials must have "
                "a valid fitness statistic."
            )

        audit_quality = cls._group_audit_quality(
            record
        )

        return {
            "algorithm_id": algorithm_id,
            "algorithm": algorithm,
            "problem_id": problem_id,
            "problem": problem,
            "fitness": fitness,
            "successful_trial_count": successful_count,
            "audit_quality": audit_quality,
        }

    @classmethod
    def build(
        cls,
        aggregation: dict,
        statistic: str = "mean_fitness",
        algorithm_ids: list[str] | None = None,
    ) -> dict:
        """
        Build descriptive and complete comparison matrices.

        Parameters
        ----------
        aggregation:
            Output returned by ResultAggregator.aggregate_campaign().
        statistic:
            Aggregated fitness statistic:
            'mean_fitness' or 'median_fitness'.
        algorithm_ids:
            Optional list of exact algorithm IDs to compare.
            When omitted, all algorithms in the aggregation are used.

        Returns
        -------
        dict
            Algorithm metadata, problem metadata, descriptive matrix,
            complete matrix, eligibility details, and summary.
        """

        if not isinstance(aggregation, dict):
            raise TypeError(
                "aggregation must be a dictionary."
            )

        campaign_id = cls._validate_non_empty_string(
            aggregation.get("campaign_id"),
            "aggregation.campaign_id",
        )

        if statistic not in cls.SUPPORTED_STATISTICS:
            raise ValueError(
                "statistic must be one of "
                f"{cls.SUPPORTED_STATISTICS}."
            )

        records = aggregation.get("records")

        if not isinstance(records, list):
            raise ValueError(
                "aggregation.records must be a list."
            )

        normalized_records = []

        algorithms = {}
        problems = {}

        algorithm_identity = {}
        problem_identity = {}

        record_lookup = {}

        for raw_record in records:
            record = cls._validate_record(
                raw_record,
                statistic,
            )

            algorithm_id = record["algorithm_id"]
            problem_id = record["problem_id"]

            algorithm_key = cls._canonical_identity(
                record["algorithm"],
                "record.algorithm",
            )

            problem_key = cls._canonical_identity(
                record["problem"],
                "record.problem",
            )

            if (
                algorithm_id in algorithm_identity
                and algorithm_identity[algorithm_id] != algorithm_key
            ):
                raise ValueError(
                    f"Inconsistent algorithm configuration for "
                    f"algorithm_id {algorithm_id!r}."
                )

            if (
                problem_id in problem_identity
                and problem_identity[problem_id] != problem_key
            ):
                raise ValueError(
                    f"Inconsistent problem configuration for "
                    f"problem_id {problem_id!r}."
                )

            algorithm_identity[algorithm_id] = algorithm_key
            problem_identity[problem_id] = problem_key

            algorithms[algorithm_id] = record["algorithm"]
            problems[problem_id] = record["problem"]

            group_key = (
                algorithm_id,
                problem_id,
            )

            if group_key in record_lookup:
                raise ValueError(
                    "Duplicate aggregation group for "
                    f"algorithm_id={algorithm_id!r}, "
                    f"problem_id={problem_id!r}."
                )

            record_lookup[group_key] = record
            normalized_records.append(record)

        available_algorithm_ids = sorted(algorithms)

        if algorithm_ids is None:
            selected_algorithm_ids = available_algorithm_ids

        else:
            if not isinstance(algorithm_ids, list):
                raise TypeError(
                    "algorithm_ids must be a list of strings or None."
                )

            selected_algorithm_ids = []

            for algorithm_id in algorithm_ids:
                selected_algorithm_ids.append(
                    cls._validate_non_empty_string(
                        algorithm_id,
                        "algorithm_ids item",
                    )
                )

            if not selected_algorithm_ids:
                raise ValueError(
                    "algorithm_ids cannot be an empty list."
                )

            if len(set(selected_algorithm_ids)) != len(
                selected_algorithm_ids
            ):
                raise ValueError(
                    "algorithm_ids must contain unique values."
                )

            unknown_ids = sorted(
                set(selected_algorithm_ids)
                - set(available_algorithm_ids)
            )

            if unknown_ids:
                raise ValueError(
                    "Unknown algorithm_ids: "
                    f"{unknown_ids}."
                )

            selected_algorithm_ids.sort()

        selected_algorithms = {
            algorithm_id: algorithms[algorithm_id]
            for algorithm_id in selected_algorithm_ids
        }


        selected_problem_ids = sorted({
            problem_id
            for algorithm_id, problem_id in record_lookup
            if algorithm_id in selected_algorithm_ids
        })

        selected_problems = {
            problem_id: problems[problem_id]
            for problem_id in selected_problem_ids
        }


        fitness_matrix = {}
        complete_matrix = {}
        problem_eligibility = []

        complete_problem_ids = []
        incomplete_problem_ids = []

        for problem_id in selected_problem_ids:
            row = {}
            missing_algorithms = []
            algorithms_without_success = []
            audit_incomplete_algorithms = []
            algorithm_quality = {}

            for algorithm_id in selected_algorithm_ids:
                record = record_lookup.get(
                    (algorithm_id, problem_id)
                )

                if record is None:
                    row[algorithm_id] = None
                    missing_algorithms.append(algorithm_id)
                    continue

                row[algorithm_id] = record["fitness"]

                if record["successful_trial_count"] == 0:
                    algorithms_without_success.append(
                        algorithm_id
                    )

                quality = record["audit_quality"]

                algorithm_quality[algorithm_id] = quality

                if not quality["is_audit_complete"]:
                    audit_incomplete_algorithms.append(
                        algorithm_id
                    )

            fitness_matrix[problem_id] = row

            reasons = []

            if missing_algorithms:
                reasons.append(
                    "Missing aggregated results for one or more "
                    "selected algorithms."
                )

            if algorithms_without_success:
                reasons.append(
                    "One or more selected algorithms have no "
                    "successful Trials."
                )

            if audit_incomplete_algorithms:
                reasons.append(
                    "One or more selected algorithms contain "
                    "incomplete, unknown, or unclean Experiment audits."
                )

            is_complete = not reasons

            if is_complete:
                complete_problem_ids.append(problem_id)
                complete_matrix[problem_id] = dict(row)
            else:
                incomplete_problem_ids.append(problem_id)

            problem_eligibility.append(
                {
                    "problem_id": problem_id,
                    "is_complete": is_complete,
                    "missing_algorithms": missing_algorithms,
                    "algorithms_without_success": (
                        algorithms_without_success
                    ),
                    "audit_incomplete_algorithms": (
                        audit_incomplete_algorithms
                    ),
                    "algorithm_quality": algorithm_quality,
                    "reasons": reasons,
                }
            )

        return {
            "campaign_id": campaign_id,
            "statistic": statistic,
            "algorithms": selected_algorithms,
            "problems": selected_problems,
            "fitness_matrix": fitness_matrix,
            "complete_matrix": complete_matrix,
            "problem_eligibility": problem_eligibility,
            "summary": {
                "algorithm_count": len(selected_algorithm_ids),
                "problem_count": len(selected_problem_ids),
                "complete_problem_count": len(complete_problem_ids),
                "incomplete_problem_count": len(incomplete_problem_ids),
                "complete_problem_ids": complete_problem_ids,
                "incomplete_problem_ids": incomplete_problem_ids,
                "statistical_block_count": len(complete_matrix),
            },
        }
