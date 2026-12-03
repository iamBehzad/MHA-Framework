
import json
import math

from numbers import Real
from statistics import fmean, median
from typing import Any


class ResultAggregator:
    """
    Aggregate successful Trial results by algorithm and problem
    configuration while preserving Experiment audit information.

    Aggregation rules:
    - Algorithm configurations must match exactly.
    - Problem configurations must match exactly.
    - Only successful Trials contribute to fitness statistics.
    - All valid Trial execution statuses are counted.
    - Incomplete Experiments may contribute their loaded valid Trials.
    - Audit and loading information is preserved for traceability.
    - Invalid Experiments are excluded and reported.
    """

    TRIAL_STATUSES = (
        "success",
        "failed",
        "cancelled",
        "interrupted",
    )

    @staticmethod
    def _canonical_key(data: dict) -> str:
        """Create a deterministic key from JSON-compatible data."""

        try:
            return json.dumps(
                data,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Configuration must contain valid JSON-compatible values."
            ) from exc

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

    @classmethod
    def _algorithm_configuration(
        cls,
        metadata: dict,
    ) -> dict:
        algorithm = cls._require_mapping(
            metadata.get("algorithm"),
            "metadata.algorithm",
        )

        package = cls._require_mapping(
            algorithm.get("package"),
            "metadata.algorithm.package",
        )

        parameters = cls._require_mapping(
            algorithm.get("parameters"),
            "metadata.algorithm.parameters",
        )

        required_fields = (
            "name",
            "module",
            "class",
        )

        for field in required_fields:
            value = algorithm.get(field)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"metadata.algorithm.{field} "
                    "must be a non-empty string."
                )

        return {
            "name": algorithm["name"],
            "module": algorithm["module"],
            "class": algorithm["class"],
            "package": package,
            "parameters": parameters,
        }

    @classmethod
    def _problem_configuration(
        cls,
        metadata: dict,
    ) -> dict:
        problem = cls._require_mapping(
            metadata.get("problem"),
            "metadata.problem",
        )

        required_fields = (
            "name",
            "objective",
            "minmax",
            "dimension",
            "bounds",
        )

        for field in required_fields:
            if field not in problem:
                raise ValueError(
                    f"metadata.problem.{field} is missing."
                )

        for field in ("name", "objective"):
            value = problem[field]

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"metadata.problem.{field} "
                    "must be a non-empty string."
                )

        minmax = problem["minmax"]

        if minmax not in ("min", "max"):
            raise ValueError(
                "metadata.problem.minmax must be 'min' or 'max'."
            )

        dimension = problem["dimension"]

        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension < 1
        ):
            raise ValueError(
                "metadata.problem.dimension must be a positive integer."
            )

        bounds = cls._require_mapping(
            problem["bounds"],
            "metadata.problem.bounds",
        )

        return {
            "name": problem["name"],
            "category": problem.get("category"),
            "objective": problem["objective"],
            "minmax": minmax,
            "dimension": dimension,
            "bounds": bounds,
        }

    @classmethod
    def _experiment_quality(
        cls,
        experiment: dict,
        metadata: dict,
        loaded_trial_count: int,
    ) -> dict:
        """
        Extract expected Trial count and audit information.

        A missing audit report does not invalidate the Experiment.
        Its audit status is marked as unknown.
        """

        audit = experiment.get("audit")

        if audit is not None:
            audit = cls._require_mapping(
                audit,
                "experiment.audit",
            )

        metadata_trials = metadata.get("trials")
        metadata_seeds = None

        if metadata_trials is not None:
            metadata_trials = cls._require_mapping(
                metadata_trials,
                "metadata.trials",
            )

            seeds = metadata_trials.get("seeds")

            if not isinstance(seeds, list):
                raise ValueError(
                    "metadata.trials.seeds must be a list."
                )

            normalized_seeds = []

            for seed in seeds:
                normalized_seeds.append(
                    cls._validate_non_negative_integer(
                        seed,
                        "metadata.trials.seeds item",
                    )
                )

            if len(set(normalized_seeds)) != len(normalized_seeds):
                raise ValueError(
                    "metadata.trials.seeds must contain unique values."
                )

            metadata_seeds = normalized_seeds

        expected_count = None

        if audit is not None and "expected_trials" in audit:
            expected_count = cls._validate_non_negative_integer(
                audit["expected_trials"],
                "audit.expected_trials",
            )

        elif metadata_seeds is not None:
            expected_count = len(metadata_seeds)

        audit_status = None

        if audit is not None:
            is_complete = audit.get("is_complete")

            if isinstance(is_complete, bool):
                audit_status = is_complete

        audit_errors = []
        audit_warnings = []

        if audit is not None:
            audit_errors = audit.get("errors", [])
            audit_warnings = audit.get("warnings", [])

            if not isinstance(audit_errors, list):
                raise ValueError(
                    "audit.errors must be a list."
                )

            if not isinstance(audit_warnings, list):
                raise ValueError(
                    "audit.warnings must be a list."
                )

        load_errors = experiment.get("load_errors", [])

        if not isinstance(load_errors, list):
            raise ValueError(
                "experiment.load_errors must be a list."
            )

        missing_seeds = (
            audit.get("missing_valid_trial_seeds", [])
            if audit is not None
            else []
        )

        if not isinstance(missing_seeds, list):
            raise ValueError(
                "audit.missing_valid_trial_seeds must be a list."
            )

        if audit_status is True:
            completeness_status = "complete"
        elif audit_status is False:
            completeness_status = "incomplete"
        else:
            completeness_status = "unknown"

        metadata_count_mismatch = (
            expected_count is not None
            and metadata_seeds is not None
            and expected_count != len(metadata_seeds)
        )

        return {
            "expected_trial_count": expected_count,
            "loaded_trial_count": loaded_trial_count,
            "audit_status": completeness_status,
            "audit_is_complete": audit_status,
            "audit_errors": list(audit_errors),
            "audit_warnings": list(audit_warnings),
            "load_errors": list(load_errors),
            "missing_valid_trial_seeds": list(missing_seeds),
            "metadata_audit_count_mismatch": metadata_count_mismatch,
        }

    @classmethod
    def _prepare_experiment(
        cls,
        experiment: dict,
    ) -> tuple[dict, dict, list[tuple[str, float]], dict]:
        """
        Validate one loaded Experiment before aggregation.

        Returns algorithm configuration, problem configuration,
        validated (status, fitness) pairs, and quality information.
        """

        metadata = cls._require_mapping(
            experiment.get("metadata"),
            "experiment.metadata",
        )

        algorithm = cls._algorithm_configuration(
            metadata
        )

        problem = cls._problem_configuration(
            metadata
        )

        trials = experiment.get("trials")

        if not isinstance(trials, list):
            raise ValueError(
                "experiment.trials must be a list."
            )

        prepared_trials = []

        for index, trial in enumerate(trials):

            if not isinstance(trial, dict):
                raise ValueError(
                    f"Trial at index {index} must be a dictionary."
                )

            execution = cls._require_mapping(
                trial.get("execution"),
                f"trial[{index}].execution",
            )

            status = execution.get("status")

            if status not in cls.TRIAL_STATUSES:
                raise ValueError(
                    f"Trial at index {index} has an "
                    f"unsupported status: {status!r}."
                )

            fitness = None

            if status == "success":
                optimization = cls._require_mapping(
                    trial.get("optimization"),
                    f"trial[{index}].optimization",
                )

                fitness = optimization.get("best_fitness")

                if (
                    isinstance(fitness, bool)
                    or not isinstance(fitness, Real)
                    or not math.isfinite(float(fitness))
                ):
                    raise ValueError(
                        f"Successful Trial at index {index} "
                        "must have a finite numeric best_fitness."
                    )

                fitness = float(fitness)

            prepared_trials.append(
                (status, fitness)
            )

        quality = cls._experiment_quality(
            experiment=experiment,
            metadata=metadata,
            loaded_trial_count=len(prepared_trials),
        )

        return algorithm, problem, prepared_trials, quality

    @classmethod
    def aggregate_campaign(
        cls,
        campaign: dict,
    ) -> dict:
        """
        Aggregate all valid Experiments in a loaded Campaign.

        Incomplete Experiments can contribute their available
        valid Trials. Their audit status remains visible in output.
        """

        if not isinstance(campaign, dict):
            raise TypeError(
                "campaign must be a dictionary."
            )

        campaign_id = campaign.get("campaign_id")

        if not isinstance(campaign_id, str) or not campaign_id.strip():
            raise ValueError(
                "campaign.campaign_id must be a non-empty string."
            )

        experiments = campaign.get("experiments")

        if not isinstance(experiments, list):
            raise ValueError(
                "campaign.experiments must be a list."
            )

        groups = {}
        aggregation_errors = []

        accepted_experiment_count = 0

        for experiment in experiments:

            if not isinstance(experiment, dict):
                aggregation_errors.append(
                    {
                        "experiment_id": None,
                        "error": "Experiment record must be a dictionary.",
                    }
                )
                continue

            experiment_id = experiment.get("experiment_id")

            try:
                (
                    algorithm,
                    problem,
                    prepared_trials,
                    quality,
                ) = cls._prepare_experiment(experiment)

                algorithm_id = cls._canonical_key(
                    algorithm
                )

                problem_id = cls._canonical_key(
                    problem
                )

                group_key = (
                    algorithm_id,
                    problem_id,
                )

                if group_key not in groups:
                    groups[group_key] = {
                        "algorithm_id": algorithm_id,
                        "algorithm": algorithm,
                        "problem_id": problem_id,
                        "problem": problem,
                        "experiment_ids": [],
                        "experiment_quality": [],
                        "trial_counts": {
                            status: 0
                            for status in cls.TRIAL_STATUSES
                        },
                        "successful_fitness": [],
                        "expected_trial_count": 0,
                        "expected_trial_count_known_experiments": 0,
                        "loaded_trial_count": 0,
                        "complete_experiment_count": 0,
                        "incomplete_experiment_count": 0,
                        "unknown_audit_experiment_count": 0,
                    }

                group = groups[group_key]

                group["experiment_ids"].append(
                    experiment_id
                )

                group["experiment_quality"].append(
                    {
                        "experiment_id": experiment_id,
                        **quality,
                    }
                )

                if quality["expected_trial_count"] is not None:
                    group["expected_trial_count"] += (
                        quality["expected_trial_count"]
                    )

                    group["expected_trial_count_known_experiments"] += 1

                group["loaded_trial_count"] += (
                    quality["loaded_trial_count"]
                )

                if quality["audit_status"] == "complete":
                    group["complete_experiment_count"] += 1

                elif quality["audit_status"] == "incomplete":
                    group["incomplete_experiment_count"] += 1

                else:
                    group["unknown_audit_experiment_count"] += 1

                for status, fitness in prepared_trials:
                    group["trial_counts"][status] += 1

                    if status == "success":
                        group["successful_fitness"].append(
                            fitness
                        )

                accepted_experiment_count += 1

            except (TypeError, ValueError) as exc:
                aggregation_errors.append(
                    {
                        "experiment_id": experiment_id,
                        "error": str(exc),
                    }
                )

        records = []

        for group in groups.values():

            fitness_values = group.pop(
                "successful_fitness"
            )

            successful_count = len(fitness_values)

            if successful_count:
                mean_fitness = fmean(fitness_values)
                median_fitness = median(fitness_values)

                best_fitness = (
                    min(fitness_values)
                    if group["problem"]["minmax"] == "min"
                    else max(fitness_values)
                )

                worst_fitness = (
                    max(fitness_values)
                    if group["problem"]["minmax"] == "min"
                    else min(fitness_values)
                )

            else:
                mean_fitness = None
                median_fitness = None
                best_fitness = None
                worst_fitness = None

            group["experiment_ids"].sort()

            group["experiment_quality"].sort(
                key=lambda item: (
                    item["experiment_id"] is None,
                    item["experiment_id"] or "",
                )
            )

            group["successful_trial_count"] = (
                successful_count
            )

            group["observed_trial_count"] = sum(
                group["trial_counts"].values()
            )

            group["mean_fitness"] = mean_fitness
            group["median_fitness"] = median_fitness
            group["best_fitness"] = best_fitness
            group["worst_fitness"] = worst_fitness

            records.append(group)

        records.sort(
            key=lambda record: (
                record["problem_id"],
                record["algorithm_id"],
            )
        )

        total_successful_trials = sum(
            record["successful_trial_count"]
            for record in records
        )

        total_observed_trials = sum(
            record["observed_trial_count"]
            for record in records
        )

        total_expected_trials = sum(
            record["expected_trial_count"]
            for record in records
        )

        return {
            "campaign_id": campaign_id,
            "records": records,
            "aggregation_errors": aggregation_errors,
            "summary": {
                "input_experiments": len(experiments),
                "accepted_experiments": accepted_experiment_count,
                "rejected_experiments": len(aggregation_errors),
                "group_count": len(records),
                "expected_trials": total_expected_trials,
                "loaded_trials": total_observed_trials,
                "successful_trials": total_successful_trials,
                "complete_experiments": sum(
                    record["complete_experiment_count"]
                    for record in records
                ),
                "incomplete_experiments": sum(
                    record["incomplete_experiment_count"]
                    for record in records
                ),
                "unknown_audit_experiments": sum(
                    record["unknown_audit_experiment_count"]
                    for record in records
                ),
            },
        }
