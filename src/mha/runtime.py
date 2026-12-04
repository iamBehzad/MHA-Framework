"""Trial-level runtime analysis for audited optimization campaigns."""

from __future__ import annotations

import json
import math
from numbers import Real
from statistics import fmean, median
from typing import Any

import numpy as np

from mha.aggregation import ResultAggregator


class RuntimeAnalyzer:
    """Extract and summarize successful Trial runtimes.

    Runtime is read from trial.execution.runtime. The recorded interval
    includes problem construction, optimizer construction, optimization, and
    internal FE extraction. It excludes process-pool queue wait and result
    persistence.

    Execution mode is part of the grouping identity: sequential and parallel
    runs must never be silently combined in one runtime comparison.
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
    def _execution_mode(metadata: dict[str, Any]) -> str:
        execution = metadata.get("execution", {})
        if not isinstance(execution, dict):
            raise ValueError("metadata.execution must be a dictionary.")
        mode = execution.get("mode", "unknown")
        if not isinstance(mode, str) or not mode.strip():
            raise ValueError(
                "metadata.execution.mode must be a non-empty string."
            )
        return mode.strip().lower()

    @classmethod
    def analyze_campaign(
        cls,
        campaign: dict[str, Any],
    ) -> dict[str, Any]:
        """Build per-algorithm/problem runtime distributions.

        Only successful Trials with finite, non-negative runtime values are
        included. Valid Trials from incomplete Experiments remain eligible.
        Different execution modes and experiment protocols are kept separate.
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
                algorithm = ResultAggregator._algorithm_configuration(
                    metadata
                )
                problem = ResultAggregator._problem_configuration(
                    metadata
                )
                protocol = ResultAggregator._experiment_protocol(metadata)
                execution_mode = cls._execution_mode(metadata)

                algorithm_id = cls._canonical_id(algorithm)
                problem_id = cls._canonical_id(problem)
                protocol_id = cls._canonical_id(protocol)
            except (TypeError, ValueError) as exc:
                exclusions.append({
                    "experiment_id": experiment_id,
                    "reason": (
                        "Invalid algorithm, problem, protocol, or "
                        f"execution metadata: {exc}"
                    ),
                })
                continue

            group_key = cls._canonical_id({
                "algorithm_id": algorithm_id,
                "problem_id": problem_id,
                "protocol_id": protocol_id,
                "execution_mode": execution_mode,
            })

            group = groups.get(group_key)
            if group is None:
                group = {
                    "algorithm_id": algorithm_id,
                    "algorithm": algorithm,
                    "problem_id": problem_id,
                    "problem": problem,
                    "protocol_id": protocol_id,
                    "protocol": protocol,
                    "execution_mode": execution_mode,
                    "experiment_ids": [],
                    "trials": [],
                }
                groups[group_key] = group

            if experiment_id is not None:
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
                        "reason": (
                            f"Trial status is {status!r}; only successful "
                            "Trials are included in runtime comparison."
                        ),
                    })
                    continue

                runtime = execution.get("runtime")
                if (
                    isinstance(runtime, bool)
                    or not isinstance(runtime, Real)
                    or not math.isfinite(float(runtime))
                    or float(runtime) < 0.0
                ):
                    exclusions.append({
                        "experiment_id": experiment_id,
                        "trial_id": trial_id,
                        "reason": (
                            "Successful Trial runtime must be a finite, "
                            "non-negative number."
                        ),
                    })
                    continue

                group["trials"].append({
                    "experiment_id": experiment_id,
                    "trial_id": trial_id,
                    "seed": seed,
                    "runtime_seconds": float(runtime),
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

            values = [item["runtime_seconds"] for item in trials]
            q1, q3 = np.percentile(values, [25, 75], method="linear")

            records.append({
                "algorithm_id": group["algorithm_id"],
                "algorithm": group["algorithm"],
                "problem_id": group["problem_id"],
                "problem": group["problem"],
                "protocol_id": group["protocol_id"],
                "protocol": group["protocol"],
                "execution_mode": group["execution_mode"],
                "experiment_ids": sorted(
                    item for item in group["experiment_ids"]
                    if item is not None
                ),
                "trial_count": len(trials),
                "values": values,
                "trials": trials,
                "statistics": {
                    "minimum": float(min(values)),
                    "q1": float(q1),
                    "median": float(median(values)),
                    "q3": float(q3),
                    "maximum": float(max(values)),
                    "mean": float(fmean(values)),
                    "standard_deviation": (
                        float(np.std(values, ddof=1))
                        if len(values) >= 2 else None
                    ),
                    "iqr": float(q3 - q1),
                },
            })

        records.sort(
            key=lambda item: (
                item["problem_id"],
                item["execution_mode"],
                item["protocol_id"],
                item["algorithm_id"],
            )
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
                "execution_mode_count": len({
                    item["execution_mode"] for item in records
                }),
                "included_trial_count": sum(
                    item["trial_count"] for item in records
                ),
                "excluded_record_count": len(exclusions),
            },
        }
