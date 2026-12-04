
import json
import math

from numbers import Real
from statistics import fmean, median

import numpy as np
from typing import Any


class ResultAggregator:
    """
    Aggregate successful Trial results by complete algorithm and
    problem identities while preserving Experiment audit information
    and experiment-protocol compatibility.

    Aggregation rules:
    - Complete algorithm and problem configurations define identities.
    - Algorithm source and problem metadata are part of those identities.
    - Only successful Trials contribute to fitness statistics.
    - All valid Trial execution statuses are counted.
    - Incomplete Experiments may contribute their loaded valid Trials.
    - Experiments with incompatible protocols are not silently merged.
    - Seeds are collected across compatible Experiments.
    - Audit and loading information is preserved.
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
    def _require_mapping(value: Any, field_name: str) -> dict:
        if not isinstance(value, dict):
            raise ValueError(f"{field_name} must be a dictionary.")
        return value

    @staticmethod
    def _validate_non_negative_integer(value: Any, field_name: str) -> int:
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
    def _algorithm_configuration(cls, metadata: dict) -> dict:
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

        for field in ("name", "module", "class"):
            value = algorithm.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"metadata.algorithm.{field} "
                    "must be a non-empty string."
                )

        source = algorithm.get("source")

        if source is not None:
            source = cls._require_mapping(
                source,
                "metadata.algorithm.source",
            )

        return {
            "name": algorithm["name"],
            "module": algorithm["module"],
            "class": algorithm["class"],
            "package": package,
            "parameters": parameters,
            "source": source,
        }

    @classmethod
    def _problem_configuration(cls, metadata: dict) -> dict:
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

        problem_metadata = problem.get("metadata", {})
        problem_metadata = cls._require_mapping(
            problem_metadata,
            "metadata.problem.metadata",
        )

        return {
            "name": problem["name"],
            "category": problem.get("category"),
            "objective": problem["objective"],
            "minmax": minmax,
            "dimension": dimension,
            "bounds": bounds,
            "metadata": problem_metadata,
        }

    @classmethod
    def _experiment_protocol(cls, metadata: dict) -> dict:
        """
        Extract the protocol fields relevant to fitness comparison.

        Execution mode and n_jobs are intentionally excluded:
        sequential and parallel execution do not by themselves
        change the fitness comparison protocol.

        Seeds are kept separately because multiple Experiments
        may contribute different portions of the same seed set.
        """

        budget = metadata.get("budget")
        if budget is not None:
            budget = cls._require_mapping(
                budget,
                "metadata.budget",
            )
            budget = {
                "type": budget.get("type"),
                "max_fe": budget.get("max_fe"),
                "termination_policy": budget.get(
                    "termination_policy"
                ),
            }

        reproducibility = metadata.get("reproducibility")
        if reproducibility is not None:
            reproducibility = cls._require_mapping(
                reproducibility,
                "metadata.reproducibility",
            )
            reproducibility = dict(reproducibility)

        algorithm = cls._require_mapping(
            metadata.get("algorithm"),
            "metadata.algorithm",
        )
        parameters = cls._require_mapping(
            algorithm.get("parameters"),
            "metadata.algorithm.parameters",
        )

        epoch_limit = parameters.get("epoch")

        if epoch_limit is not None:
            if (
                isinstance(epoch_limit, bool)
                or not isinstance(epoch_limit, int)
                or epoch_limit < 1
            ):
                raise ValueError(
                    "metadata.algorithm.parameters.epoch "
                    "must be a positive integer when provided."
                )

        return {
            "budget": budget,
            "reproducibility": reproducibility,
            "epoch_limit": epoch_limit,
        }

    @classmethod
    def _experiment_seeds(cls, metadata: dict) -> list[int]:
        trials = metadata.get("trials")

        if trials is None:
            return []

        trials = cls._require_mapping(
            trials,
            "metadata.trials",
        )

        seeds = trials.get("seeds")

        if seeds is None:
            return []

        if not isinstance(seeds, list):
            raise ValueError(
                "metadata.trials.seeds must be a list."
            )

        normalized = [
            cls._validate_non_negative_integer(
                seed,
                "metadata.trials.seeds item",
            )
            for seed in seeds
        ]

        if len(normalized) != len(set(normalized)):
            raise ValueError(
                "metadata.trials.seeds must contain unique values."
            )

        return sorted(normalized)

    @classmethod
    def _experiment_quality(
        cls,
        experiment: dict,
        metadata: dict,
        loaded_trial_count: int,
    ) -> dict:
        audit = experiment.get("audit")

        if audit is not None:
            audit = cls._require_mapping(
                audit,
                "experiment.audit",
            )

        metadata_seeds = cls._experiment_seeds(metadata)

        expected_count = None

        if audit is not None and "expected_trials" in audit:
            expected_count = cls._validate_non_negative_integer(
                audit["expected_trials"],
                "audit.expected_trials",
            )
        elif metadata.get("trials") is not None:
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
                raise ValueError("audit.errors must be a list.")

            if not isinstance(audit_warnings, list):
                raise ValueError("audit.warnings must be a list.")

        load_errors = experiment.get("load_errors", [])
        if not isinstance(load_errors, list):
            raise ValueError("experiment.load_errors must be a list.")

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
            and metadata.get("trials") is not None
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
            "seeds": metadata_seeds,
        }

    @classmethod
    def _prepare_experiment(
        cls,
        experiment: dict,
    ) -> tuple[dict, dict, dict, list, dict]:
        metadata = cls._require_mapping(
            experiment.get("metadata"),
            "experiment.metadata",
        )

        algorithm = cls._algorithm_configuration(metadata)
        problem = cls._problem_configuration(metadata)
        protocol = cls._experiment_protocol(metadata)

        trials = experiment.get("trials")
        if not isinstance(trials, list):
            raise ValueError("experiment.trials must be a list.")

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

            prepared_trials.append((status, fitness))

        quality = cls._experiment_quality(
            experiment=experiment,
            metadata=metadata,
            loaded_trial_count=len(prepared_trials),
        )

        return algorithm, problem, protocol, prepared_trials, quality

    @classmethod
    def aggregate_campaign(cls, campaign: dict) -> dict:
        if not isinstance(campaign, dict):
            raise TypeError("campaign must be a dictionary.")

        campaign_id = campaign.get("campaign_id")
        if not isinstance(campaign_id, str) or not campaign_id.strip():
            raise ValueError(
                "campaign.campaign_id must be a non-empty string."
            )

        experiments = campaign.get("experiments")
        if not isinstance(experiments, list):
            raise ValueError("campaign.experiments must be a list.")

        groups = {}
        aggregation_errors = []
        accepted_experiment_count = 0

        for experiment in experiments:
            if not isinstance(experiment, dict):
                aggregation_errors.append({
                    "experiment_id": None,
                    "error": "Experiment record must be a dictionary.",
                })
                continue

            experiment_id = experiment.get("experiment_id")

            try:
                (
                    algorithm,
                    problem,
                    protocol,
                    prepared_trials,
                    quality,
                ) = cls._prepare_experiment(experiment)

                algorithm_id = cls._canonical_key(algorithm)
                problem_id = cls._canonical_key(problem)

                protocol_id = cls._canonical_key(protocol)

                group_key = (algorithm_id, problem_id)

                existing_group = groups.get(group_key)

                if existing_group is not None:
                    if existing_group["protocol_id"] != protocol_id:
                        raise ValueError(
                            "Experiment protocol mismatch within the "
                            "same algorithm/problem group. The Experiment "
                            "was rejected to prevent silent aggregation."
                        )

                if existing_group is None:
                    groups[group_key] = {
                        "algorithm_id": algorithm_id,
                        "algorithm": algorithm,
                        "problem_id": problem_id,
                        "problem": problem,
                        "protocol_id": protocol_id,
                        "protocol": protocol,
                        "experiment_ids": [],
                        "experiment_quality": [],
                        "trial_counts": {
                            status: 0
                            for status in cls.TRIAL_STATUSES
                        },
                        "successful_fitness": [],
                        "seeds": set(),
                        "expected_trial_count": 0,
                        "expected_trial_count_known_experiments": 0,
                        "loaded_trial_count": 0,
                        "complete_experiment_count": 0,
                        "incomplete_experiment_count": 0,
                        "unknown_audit_experiment_count": 0,
                    }

                group = groups[group_key]

                group["experiment_ids"].append(experiment_id)

                group["experiment_quality"].append({
                    "experiment_id": experiment_id,
                    **quality,
                })

                group["seeds"].update(quality["seeds"])

                if quality["expected_trial_count"] is not None:
                    group["expected_trial_count"] += (
                        quality["expected_trial_count"]
                    )
                    group["expected_trial_count_known_experiments"] += 1

                group["loaded_trial_count"] += quality["loaded_trial_count"]

                if quality["audit_status"] == "complete":
                    group["complete_experiment_count"] += 1
                elif quality["audit_status"] == "incomplete":
                    group["incomplete_experiment_count"] += 1
                else:
                    group["unknown_audit_experiment_count"] += 1

                for status, fitness in prepared_trials:
                    group["trial_counts"][status] += 1

                    if status == "success":
                        group["successful_fitness"].append(fitness)

                accepted_experiment_count += 1

            except (TypeError, ValueError) as exc:
                aggregation_errors.append({
                    "experiment_id": experiment_id,
                    "error": str(exc),
                })

        records = []

        for group in groups.values():
            fitness_values = group.pop("successful_fitness")
            group["seeds"] = sorted(group["seeds"])

            successful_count = len(fitness_values)

            if successful_count:
                mean_fitness = fmean(fitness_values)
                median_fitness = median(fitness_values)

                minimum_fitness = min(fitness_values)
                maximum_fitness = max(fitness_values)

                standard_deviation_fitness = (
                    float(np.std(fitness_values, ddof=1))
                    if successful_count >= 2
                    else None
                )

                q1, q3 = np.percentile(
                    fitness_values,
                    [25, 75],
                    method="linear",
                )
                iqr_fitness = float(q3 - q1)

                if group["problem"]["minmax"] == "min":
                    best_fitness = minimum_fitness
                    worst_fitness = maximum_fitness
                else:
                    best_fitness = maximum_fitness
                    worst_fitness = minimum_fitness
            else:
                mean_fitness = None
                median_fitness = None
                minimum_fitness = None
                maximum_fitness = None
                standard_deviation_fitness = None
                iqr_fitness = None
                best_fitness = None
                worst_fitness = None

            group["experiment_ids"].sort()

            group["experiment_quality"].sort(
                key=lambda item: (
                    item["experiment_id"] is None,
                    item["experiment_id"] or "",
                )
            )

            group["successful_trial_count"] = successful_count
            group["observed_trial_count"] = sum(
                group["trial_counts"].values()
            )

            group["mean_fitness"] = mean_fitness
            group["standard_deviation_fitness"] = standard_deviation_fitness
            group["median_fitness"] = median_fitness
            group["minimum_fitness"] = minimum_fitness
            group["maximum_fitness"] = maximum_fitness
            group["iqr_fitness"] = iqr_fitness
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
