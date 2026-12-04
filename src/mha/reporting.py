"""Convergence analysis for audited optimization campaigns."""

from __future__ import annotations

import json
import math
from numbers import Real
from typing import Any

import numpy as np

from mha.aggregation import ResultAggregator


class ConvergenceAnalyzer:
    """Analyze FE-based convergence curves from a loaded campaign.

    Successful, audit-approved Trials are eligible even when their parent
    Experiment is incomplete or has unrelated loading errors. Aggregated
    curves are restricted to the common FE support shared by every eligible
    Trial in a group.
    """

    @staticmethod
    def _canonical_id(value: dict[str, Any]) -> str:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    @staticmethod
    def _extract_curve(trial: dict[str, Any]) -> list[tuple[int, float]]:
        convergence = trial.get("convergence")
        if not isinstance(convergence, list) or not convergence:
            raise ValueError("Trial has no convergence records.")

        curve: list[tuple[int, float]] = []
        previous_fe = 0

        for index, point in enumerate(convergence):
            if not isinstance(point, dict):
                raise ValueError(
                    f"Convergence point {index} must be a dictionary."
                )

            fe = point.get("fe")
            fitness = point.get("best_fitness")

            if (
                isinstance(fe, bool)
                or not isinstance(fe, int)
                or fe != previous_fe + 1
            ):
                raise ValueError(
                    "Convergence FE values must be contiguous "
                    "positive integers starting at FE=1."
                )

            if (
                isinstance(fitness, bool)
                or not isinstance(fitness, Real)
                or not math.isfinite(float(fitness))
            ):
                raise ValueError(
                    "Convergence fitness values must be finite numbers."
                )

            curve.append((fe, float(fitness)))
            previous_fe = fe

        if curve[0][0] != 1:
            raise ValueError(
                "A convergence curve must start at FE=1."
            )

        return curve

    @classmethod
    def analyze_campaign(
        cls,
        campaign: dict[str, Any],
    ) -> dict[str, Any]:
        """Build per-Trial curves and group-level convergence summaries.

        The shared FE range for a group is 1..min(last FE across its
        eligible Trials). No extrapolation or forward-filling is used.
        """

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

        groups: dict[str, dict[str, Any]] = {}
        exclusions: list[dict[str, Any]] = []

        for experiment in experiments:
            if not isinstance(experiment, dict):
                exclusions.append({
                    "experiment_id": None,
                    "reason": "Experiment record must be a dictionary.",
                })
                continue

            experiment_id = experiment.get("experiment_id")

            metadata = experiment.get("metadata")
            if not isinstance(metadata, dict):
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": "Experiment metadata is unavailable.",
                })
                continue

            try:
                required_algorithm = ResultAggregator._algorithm_configuration(
                    metadata
                )
                required_problem = ResultAggregator._problem_configuration(
                    metadata
                )
                protocol = ResultAggregator._experiment_protocol(metadata)

                algorithm_id = cls._canonical_id(required_algorithm)
                problem_id = cls._canonical_id(required_problem)
                protocol_id = cls._canonical_id(protocol)

            except (TypeError, ValueError):
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": (
                        "Algorithm, problem, or experiment protocol "
                        "metadata is invalid."
                    ),
                })
                continue

            group_key = cls._canonical_id({
                "algorithm": algorithm_id,
                "problem": problem_id,
            })
            group = groups.get(group_key)

            if group is not None and group["protocol_id"] != protocol_id:
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": (
                        "Experiment protocol mismatch within the same "
                        "algorithm/problem group."
                    ),
                })
                continue

            if group is None:
                group = {
                    "group_id": cls._canonical_id({
                        "algorithm": required_algorithm,
                        "problem": required_problem,
                        "protocol": protocol,
                    }),
                    "algorithm_id": algorithm_id,
                    "algorithm": required_algorithm,
                    "problem_id": problem_id,
                    "problem": required_problem,
                    "protocol_id": protocol_id,
                    "protocol": protocol,
                    "trials": [],
                }
                groups[group_key] = group

            trials = experiment.get("trials")
            if not isinstance(trials, list):
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": "Experiment trials must be a list.",
                })
                continue

            for trial_index, trial in enumerate(trials):
                if not isinstance(trial, dict):
                    exclusions.append({
                        "experiment_id": experiment_id,
                        "reason": f"Trial at index {trial_index} is invalid.",
                    })
                    continue

                execution = trial.get("execution")
                if not isinstance(execution, dict):
                    exclusions.append({
                        "experiment_id": experiment_id,
                        "reason": f"Trial at index {trial_index} has no execution metadata.",
                    })
                    continue

                identity = trial.get("identity")
                identity = identity if isinstance(identity, dict) else {}

                if execution.get("status") != "success":
                    exclusions.append({
                        "experiment_id": experiment_id,
                        "trial_id": identity.get("trial_id"),
                        "reason": "Only successful Trials are included.",
                    })
                    continue

                try:
                    curve = cls._extract_curve(trial)
                except (TypeError, ValueError) as exc:
                    exclusions.append({
                        "experiment_id": experiment_id,
                        "trial_id": identity.get("trial_id"),
                        "reason": str(exc),
                    })
                    continue

                group["trials"].append({
                    "experiment_id": experiment_id,
                    "trial_id": identity.get("trial_id"),
                    "seed": identity.get("seed"),
                    "curve": curve,
                })

        records = []

        for group_id, group in groups.items():
            trials = sorted(
                group["trials"],
                key=lambda item: (
                    item["experiment_id"] or "",
                    item["trial_id"] or "",
                    item["seed"] if isinstance(item["seed"], int) else -1,
                ),
            )

            if not trials:
                continue

            common_max_fe = min(
                trial["curve"][-1][0]
                for trial in trials
            )
            common_fes = range(1, common_max_fe + 1)
            curve_maps = [
                dict(trial["curve"])
                for trial in trials
            ]

            summary = []
            for fe in common_fes:
                values = [
                    curve_map[fe]
                    for curve_map in curve_maps
                ]
                q1, q3 = np.percentile(
                    values,
                    [25, 75],
                    method="linear",
                )

                summary.append({
                    "fe": fe,
                    "trial_count": len(values),
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "standard_deviation": (
                        float(np.std(values, ddof=1))
                        if len(values) >= 2
                        else None
                    ),
                    "minimum": float(np.min(values)),
                    "maximum": float(np.max(values)),
                    "q1": float(q1),
                    "q3": float(q3),
                    "iqr": float(q3 - q1),
                })

            records.append({
                "group_id": group["group_id"],
                "algorithm_id": group["algorithm_id"],
                "algorithm": group["algorithm"],
                "problem_id": group["problem_id"],
                "problem": group["problem"],
                "protocol": group["protocol"],
                "minmax": group["problem"]["minmax"],
                "trial_count": len(trials),
                "common_max_fe": common_max_fe,
                "trials": [
                    {
                        "experiment_id": trial["experiment_id"],
                        "trial_id": trial["trial_id"],
                        "seed": trial["seed"],
                        "curve": [
                            {"fe": fe, "best_fitness": fitness}
                            for fe, fitness in trial["curve"]
                        ],
                    }
                    for trial in trials
                ],
                "summary": summary,
            })

        records.sort(
            key=lambda item: (item["problem_id"], item["algorithm_id"])
        )

        return {
            "campaign_id": campaign_id,
            "records": records,
            "exclusions": exclusions,
            "summary": {
                "group_count": len(records),
                "included_trial_count": sum(
                    record["trial_count"] for record in records
                ),
                "excluded_record_count": len(exclusions),
            },
        }



class TrialFitnessAnalyzer:
    """Extract raw best-fitness values from successful, audit-approved Trials.

    The campaign must be loaded through AnalysisEngine so that its Trial
    records have already passed the storage audit. Valid Trials from an
    otherwise incomplete Experiment remain eligible.
    """

    @staticmethod
    def _canonical_id(value: dict[str, Any]) -> str:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    @classmethod
    def analyze_campaign(
        cls,
        campaign: dict[str, Any],
    ) -> dict[str, Any]:
        if not isinstance(campaign, dict):
            raise TypeError("campaign must be a dictionary.")

        campaign_id = campaign.get("campaign_id")
        if not isinstance(campaign_id, str) or not campaign_id.strip():
            raise ValueError("campaign.campaign_id must be a non-empty string.")

        experiments = campaign.get("experiments")
        if not isinstance(experiments, list):
            raise ValueError("campaign.experiments must be a list.")

        groups: dict[str, dict[str, Any]] = {}
        exclusions: list[dict[str, Any]] = []

        for experiment in experiments:
            if not isinstance(experiment, dict):
                exclusions.append({
                    "experiment_id": None,
                    "reason": "Experiment record must be a dictionary.",
                })
                continue

            experiment_id = experiment.get("experiment_id")
            metadata = experiment.get("metadata")
            if not isinstance(metadata, dict):
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": "Experiment metadata is unavailable.",
                })
                continue

            try:
                algorithm = ResultAggregator._algorithm_configuration(metadata)
                problem = ResultAggregator._problem_configuration(metadata)
                protocol = ResultAggregator._experiment_protocol(metadata)
                algorithm_id = cls._canonical_id(algorithm)
                problem_id = cls._canonical_id(problem)
                protocol_id = cls._canonical_id(protocol)
            except (TypeError, ValueError) as exc:
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": f"Invalid algorithm, problem, or protocol metadata: {exc}",
                })
                continue

            group_key = cls._canonical_id({
                "algorithm_id": algorithm_id,
                "problem_id": problem_id,
            })
            group = groups.get(group_key)

            if group is not None and group["protocol_id"] != protocol_id:
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": (
                        "Experiment protocol mismatch within the same "
                        "algorithm/problem group."
                    ),
                })
                continue

            if group is None:
                group = {
                    "algorithm_id": algorithm_id,
                    "algorithm": algorithm,
                    "problem_id": problem_id,
                    "problem": problem,
                    "protocol_id": protocol_id,
                    "protocol": protocol,
                    "experiment_ids": [],
                    "trials": [],
                }
                groups[group_key] = group

            group["experiment_ids"].append(experiment_id)
            trials = experiment.get("trials")
            if not isinstance(trials, list):
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": "Experiment trials must be a list.",
                })
                continue

            for trial_index, trial in enumerate(trials):
                if not isinstance(trial, dict):
                    exclusions.append({
                        "experiment_id": experiment_id,
                        "reason": f"Trial at index {trial_index} is invalid.",
                    })
                    continue

                identity = trial.get("identity")
                identity = identity if isinstance(identity, dict) else {}
                trial_id = identity.get("trial_id")
                seed = identity.get("seed")
                execution = trial.get("execution")

                if not isinstance(execution, dict):
                    exclusions.append({
                        "experiment_id": experiment_id,
                        "trial_id": trial_id,
                        "reason": "Trial execution metadata is unavailable.",
                    })
                    continue

                status = execution.get("status")
                if status != "success":
                    exclusions.append({
                        "experiment_id": experiment_id,
                        "trial_id": trial_id,
                        "reason": f"Trial status is {status!r}; only successful Trials are included.",
                    })
                    continue

                optimization = trial.get("optimization")
                if not isinstance(optimization, dict):
                    exclusions.append({
                        "experiment_id": experiment_id,
                        "trial_id": trial_id,
                        "reason": "Successful Trial has no optimization record.",
                    })
                    continue

                fitness = optimization.get("best_fitness")
                if (
                    isinstance(fitness, bool)
                    or not isinstance(fitness, Real)
                    or not math.isfinite(float(fitness))
                ):
                    exclusions.append({
                        "experiment_id": experiment_id,
                        "trial_id": trial_id,
                        "reason": "Successful Trial best_fitness must be a finite number.",
                    })
                    continue

                group["trials"].append({
                    "experiment_id": experiment_id,
                    "trial_id": trial_id,
                    "seed": seed,
                    "fitness": float(fitness),
                })

        records = []
        for group in groups.values():
            trials = sorted(
                group["trials"],
                key=lambda item: (
                    item["experiment_id"] or "",
                    item["trial_id"] or "",
                    item["seed"] if isinstance(item["seed"], int) else -1,
                ),
            )
            if not trials:
                continue

            records.append({
                "algorithm_id": group["algorithm_id"],
                "algorithm": group["algorithm"],
                "problem_id": group["problem_id"],
                "problem": group["problem"],
                "protocol": group["protocol"],
                "minmax": group["problem"]["minmax"],
                "experiment_ids": sorted(
                    item for item in group["experiment_ids"] if item is not None
                ),
                "trial_count": len(trials),
                "values": [item["fitness"] for item in trials],
                "trials": trials,
            })

        records.sort(
            key=lambda item: (item["problem_id"], item["algorithm_id"])
        )

        return {
            "campaign_id": campaign_id,
            "records": records,
            "exclusions": exclusions,
            "summary": {
                "group_count": len(records),
                "algorithm_count": len({
                    item["algorithm_id"] for item in records
                }),
                "problem_count": len({
                    item["problem_id"] for item in records
                }),
                "included_trial_count": sum(
                    item["trial_count"] for item in records
                ),
                "excluded_record_count": len(exclusions),
            },
        }
