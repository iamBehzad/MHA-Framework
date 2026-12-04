"""Convergence analysis for audited optimization campaigns."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from numbers import Real
from typing import Any

import numpy as np


class ConvergenceAnalyzer:
    """Analyze FE-based convergence curves from an audited campaign.

    Only successful Trials from Experiments with a complete audit and no
    loading errors are eligible. Aggregated curves are restricted to the
    common FE support shared by every eligible Trial in a group.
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
                or fe <= previous_fe
            ):
                raise ValueError(
                    "Convergence FE values must be positive, "
                    "strictly increasing integers."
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

        for experiment_index, experiment in enumerate(experiments):
            if not isinstance(experiment, dict):
                exclusions.append({
                    "experiment_id": None,
                    "reason": "Experiment record must be a dictionary.",
                })
                continue

            experiment_id = experiment.get("experiment_id")

            audit = experiment.get("audit")
            if not isinstance(audit, dict) or audit.get("is_complete") is not True:
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": "Experiment audit is not complete.",
                })
                continue

            load_errors = experiment.get("load_errors", [])
            if not isinstance(load_errors, list) or load_errors:
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": "Experiment contains loading errors.",
                })
                continue

            metadata = experiment.get("metadata")
            if not isinstance(metadata, dict):
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": "Experiment metadata is unavailable.",
                })
                continue

            algorithm = metadata.get("algorithm")
            problem = metadata.get("problem")
            if not isinstance(algorithm, dict) or not isinstance(problem, dict):
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": "Algorithm or problem metadata is invalid.",
                })
                continue

            required_algorithm = {
                key: algorithm.get(key)
                for key in ("name", "module", "class", "parameters")
            }
            required_problem = {
                key: problem.get(key)
                for key in (
                    "name", "objective", "minmax", "dimension", "bounds"
                )
            }

            if (
                not isinstance(required_algorithm["name"], str)
                or not required_algorithm["name"].strip()
                or not isinstance(required_problem["name"], str)
                or not required_problem["name"].strip()
                or required_problem["minmax"] not in ("min", "max")
            ):
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": "Algorithm or problem identity is incomplete.",
                })
                continue

            try:
                algorithm_id = cls._canonical_id(required_algorithm)
                problem_id = cls._canonical_id(required_problem)
            except (TypeError, ValueError):
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": "Algorithm or problem metadata is not JSON-compatible.",
                })
                continue

            group_id = cls._canonical_id({
                "algorithm": required_algorithm,
                "problem": required_problem,
            })

            group = groups.setdefault(
                group_id,
                {
                    "algorithm_id": algorithm_id,
                    "algorithm": required_algorithm,
                    "problem_id": problem_id,
                    "problem": required_problem,
                    "trials": [],
                },
            )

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

                if execution.get("status") != "success":
                    exclusions.append({
                        "experiment_id": experiment_id,
                        "trial_id": trial.get("identity", {}).get("trial_id")
                        if isinstance(trial.get("identity"), dict) else None,
                        "reason": "Only successful Trials are included.",
                    })
                    continue

                try:
                    curve = cls._extract_curve(trial)
                except (TypeError, ValueError) as exc:
                    exclusions.append({
                        "experiment_id": experiment_id,
                        "trial_id": trial.get("identity", {}).get("trial_id")
                        if isinstance(trial.get("identity"), dict) else None,
                        "reason": str(exc),
                    })
                    continue

                identity = trial.get("identity")
                identity = identity if isinstance(identity, dict) else {}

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
            common_fes = list(range(1, common_max_fe + 1))

            aligned_values = {
                fe: [
                    dict(trial["curve"])[fe]
                    for trial in trials
                ]
                for fe in common_fes
            }

            summary = []
            for fe in common_fes:
                values = aligned_values[fe]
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
                "group_id": group_id,
                "algorithm_id": group["algorithm_id"],
                "algorithm": group["algorithm"],
                "problem_id": group["problem_id"],
                "problem": group["problem"],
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
