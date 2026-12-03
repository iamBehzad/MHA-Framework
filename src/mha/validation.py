
import math
from numbers import Real
from typing import Any


class ResultValidator:
    """
    Validate TrialResult and ExperimentResult data.

    The validator does not repair or modify invalid data.
    It raises ValueError with all detected validation errors.
    """

    TRIAL_STATUSES = {
        "success",
        "failed",
        "cancelled",
        "interrupted",
    }

    EXPERIMENT_STATUSES = {
        "running",
        "completed",
        "failed",
        "cancelled",
        "interrupted",
    }

    SCHEMA_VERSION = "1.0"

    @staticmethod
    def _to_dict(result: Any, name: str) -> dict:
        """Convert a result dataclass or accept a dictionary."""
        if isinstance(result, dict):
            return result

        if hasattr(result, "to_dict") and callable(result.to_dict):
            data = result.to_dict()
            if isinstance(data, dict):
                return data

        raise TypeError(
            f"{name} must be a dictionary or provide a to_dict() method."
        )

    @staticmethod
    def _is_non_empty_string(value: Any) -> bool:
        return isinstance(value, str) and bool(value.strip())

    @staticmethod
    def _is_integer(value: Any, minimum: int = 0) -> bool:
        return (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= minimum
        )

    @staticmethod
    def _is_finite_number(value: Any) -> bool:
        return (
            isinstance(value, Real)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )

    @staticmethod
    def _validate_mapping(data: dict, key: str, errors: list) -> bool:
        if key not in data:
            errors.append(f"Missing required field: '{key}'.")
            return False

        if not isinstance(data[key], dict):
            errors.append(f"Field '{key}' must be a dictionary.")
            return False

        return True

    def validate_trial(self, result: Any) -> bool:
        """Validate one trial result."""

        data = self._to_dict(result, "TrialResult")
        errors = []

        required_sections = [
            "identity",
            "configuration",
            "execution",
            "optimization",
            "budget",
            "convergence",
            "environment",
            "error",
            "diagnostics",
            "schema_version",
        ]

        for key in required_sections:
            if key not in data:
                errors.append(f"Missing required field: '{key}'.")

        if errors:
            raise ValueError("\n".join(errors))

        if data["schema_version"] != self.SCHEMA_VERSION:
            errors.append(
                f"Unsupported schema_version: {data['schema_version']!r}."
            )

        section_names = [
            "identity",
            "configuration",
            "execution",
            "optimization",
            "budget",
            "environment",
            "diagnostics",
        ]

        valid_sections = {}

        for section in section_names:
            if self._validate_mapping(data, section, errors):
                valid_sections[section] = data[section]

        identity = valid_sections.get("identity", {})
        configuration = valid_sections.get("configuration", {})
        execution = valid_sections.get("execution", {})
        optimization = valid_sections.get("optimization", {})
        budget = valid_sections.get("budget", {})

        # --------------------------------------------------
        # Identity
        # --------------------------------------------------
        for key in ("experiment_id", "trial_id", "algorithm", "problem"):
            if not self._is_non_empty_string(identity.get(key)):
                errors.append(
                    f"identity['{key}'] must be a non-empty string."
                )

        seed = identity.get("seed")

        if not self._is_integer(seed, minimum=0):
            errors.append(
                "identity['seed'] must be a non-negative integer."
            )

        # --------------------------------------------------
        # Configuration
        # --------------------------------------------------
        dimension = configuration.get("dimension")

        if not self._is_integer(dimension, minimum=1):
            errors.append(
                "configuration['dimension'] must be a positive integer."
            )

        minmax = configuration.get("minmax")

        if not isinstance(minmax, str) or minmax not in ("min", "max"):
            errors.append(
                "configuration['minmax'] must be either 'min' or 'max'."
            )

        # --------------------------------------------------
        # Execution
        # --------------------------------------------------
        status = execution.get("status")

        if not isinstance(status, str) or status not in self.TRIAL_STATUSES:
            errors.append(
                f"execution['status'] must be one of "
                f"{sorted(self.TRIAL_STATUSES)}."
            )

        runtime = execution.get("runtime_seconds")

        if not self._is_finite_number(runtime) or runtime < 0:
            errors.append(
                "execution['runtime_seconds'] must be a finite "
                "non-negative number."
            )

        # --------------------------------------------------
        # Budget
        # --------------------------------------------------
        requested_fe = budget.get("requested_fe")
        actual_fe = budget.get("actual_fe")
        internal_fe = budget.get("internal_fe")

        if not self._is_integer(requested_fe, minimum=1):
            errors.append(
                "budget['requested_fe'] must be a positive integer."
            )

        if not self._is_integer(actual_fe, minimum=0):
            errors.append(
                "budget['actual_fe'] must be a non-negative integer."
            )

        if not self._is_integer(internal_fe, minimum=0):
            errors.append(
                "budget['internal_fe'] must be a non-negative integer."
            )

        # A successful trial must reach the requested FE budget.
        if (
            status == "success"
            and self._is_integer(requested_fe, minimum=1)
            and self._is_integer(actual_fe, minimum=0)
            and actual_fe < requested_fe
        ):
            errors.append(
                "A successful trial must reach at least "
                "the requested FE budget."
            )

        # --------------------------------------------------
        # Optimization
        # --------------------------------------------------
        best_fitness = optimization.get("best_fitness")
        best_solution = optimization.get("best_solution")

        has_fitness = best_fitness is not None
        has_solution = best_solution is not None

        if has_fitness != has_solution:
            errors.append(
                "best_fitness and best_solution must either both "
                "be provided or both be None."
            )

        if status == "success" and not has_fitness:
            errors.append(
                "A successful trial must contain best_fitness "
                "and best_solution."
            )

        if has_fitness and not self._is_finite_number(best_fitness):
            errors.append(
                "optimization['best_fitness'] must be a finite number."
            )

        if has_solution:
            if not isinstance(best_solution, (list, tuple)):
                errors.append(
                    "optimization['best_solution'] must be a list or tuple."
                )
            else:
                if not best_solution:
                    errors.append("best_solution cannot be empty.")

                for index, value in enumerate(best_solution):
                    if not self._is_finite_number(value):
                        errors.append(
                            f"best_solution[{index}] must be a finite number."
                        )

                if (
                    self._is_integer(dimension, minimum=1)
                    and len(best_solution) != dimension
                ):
                    errors.append(
                        "best_solution length does not match "
                        "configuration['dimension']."
                    )

        # --------------------------------------------------
        # Convergence
        # --------------------------------------------------
        convergence = data["convergence"]

        if not isinstance(convergence, list):
            errors.append("convergence must be a list.")
            convergence = []

        valid_convergence = []

        for index, record in enumerate(convergence):
            if not isinstance(record, dict):
                errors.append(
                    f"convergence[{index}] must be a dictionary."
                )
                continue

            fe = record.get("fe")
            fitness = record.get("best_fitness")

            if not self._is_integer(fe, minimum=1):
                errors.append(
                    f"convergence[{index}]['fe'] must be a positive integer."
                )
                continue

            if not self._is_finite_number(fitness):
                errors.append(
                    f"convergence[{index}]['best_fitness'] "
                    "must be a finite number."
                )
                continue

            valid_convergence.append((fe, float(fitness)))

        # FE values must be strictly increasing.
        for index in range(1, len(valid_convergence)):
            previous_fe = valid_convergence[index - 1][0]
            current_fe = valid_convergence[index][0]

            if current_fe <= previous_fe:
                errors.append(
                    "Convergence FE values must be strictly increasing."
                )
                break

        # Number of convergence records cannot exceed actual FE.
        if self._is_integer(actual_fe, minimum=0):
            if len(convergence) > actual_fe:
                errors.append(
                    "Number of convergence records cannot exceed actual_fe."
                )

            for fe, _ in valid_convergence:
                if fe > actual_fe:
                    errors.append(
                        "A convergence FE value cannot exceed actual_fe."
                    )
                    break

        # Successful trials must have one record per valid evaluation.
        if status == "success" and self._is_integer(actual_fe, minimum=0):
            if len(convergence) != actual_fe:
                errors.append(
                    "For a successful trial, convergence length "
                    "must equal actual_fe."
                )

        # Successful trial FE values must start at 1 and increase by 1.
        if status == "success":
            for index, record in enumerate(convergence):
                if (
                    isinstance(record, dict)
                    and record.get("fe") != index + 1
                ):
                    errors.append(
                        "Successful trial convergence FE values must "
                        "start at 1 and increase by exactly 1."
                    )
                    break

        # Best fitness must be monotonic according to minmax.
        if minmax in ("min", "max") and valid_convergence:
            fitness_values = [
                fitness for _, fitness in valid_convergence
            ]

            for index in range(1, len(fitness_values)):
                previous = fitness_values[index - 1]
                current = fitness_values[index]

                if minmax == "min" and current > previous:
                    errors.append(
                        "Convergence is not monotonic for min optimization."
                    )
                    break

                if minmax == "max" and current < previous:
                    errors.append(
                        "Convergence is not monotonic for max optimization."
                    )
                    break

        # Final convergence fitness must match best_fitness.
        if (
            has_fitness
            and valid_convergence
            and self._is_finite_number(best_fitness)
        ):
            final_fitness = valid_convergence[-1][1]

            if not math.isclose(
                final_fitness,
                float(best_fitness),
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                errors.append(
                    "Final convergence fitness does not match best_fitness."
                )

        # --------------------------------------------------
        # Error information
        # --------------------------------------------------
        error = data["error"]

        if error is not None and not isinstance(error, dict):
            errors.append("error must be either a dictionary or None.")

        if status == "success" and error is not None:
            errors.append("A successful trial must have error=None.")

        if status == "failed" and error is None:
            errors.append(
                "A failed trial must contain error information."
            )

        if errors:
            raise ValueError(
                "TrialResult validation failed:\n- "
                + "\n- ".join(errors)
            )

        return True

    def validate_experiment(self, result: Any) -> bool:
        """Validate one experiment summary."""

        data = self._to_dict(result, "ExperimentResult")
        errors = []

        required_sections = [
            "identity",
            "status",
            "counts",
            "timing",
            "trial_files",
            "schema_version",
        ]

        for key in required_sections:
            if key not in data:
                errors.append(f"Missing required field: '{key}'.")

        if errors:
            raise ValueError("\n".join(errors))

        if data["schema_version"] != self.SCHEMA_VERSION:
            errors.append(
                f"Unsupported schema_version: {data['schema_version']!r}."
            )

        identity = data["identity"]
        counts = data["counts"]
        timing = data["timing"]

        if not isinstance(identity, dict):
            errors.append("identity must be a dictionary.")
            identity = {}

        if not isinstance(counts, dict):
            errors.append("counts must be a dictionary.")
            counts = {}

        if not isinstance(timing, dict):
            errors.append("timing must be a dictionary.")
            timing = {}

        # --------------------------------------------------
        # Identity
        # --------------------------------------------------
        if not self._is_non_empty_string(identity.get("experiment_id")):
            errors.append(
                "identity['experiment_id'] must be a non-empty string."
            )

        # --------------------------------------------------
        # Status
        # --------------------------------------------------
        status = data["status"]

        if (
            not isinstance(status, str)
            or status not in self.EXPERIMENT_STATUSES
        ):
            errors.append(
                f"status must be one of "
                f"{sorted(self.EXPERIMENT_STATUSES)}."
            )

        # --------------------------------------------------
        # Counts
        # --------------------------------------------------
        count_fields = (
            "total",
            "success",
            "failed",
            "cancelled",
            "interrupted",
        )

        normalized_counts = {}

        for field in count_fields:
            value = counts.get(field, 0)

            if not self._is_integer(value, minimum=0):
                errors.append(
                    f"counts['{field}'] must be a non-negative integer."
                )
            else:
                normalized_counts[field] = value

        if all(field in normalized_counts for field in count_fields):
            determined = sum(
                normalized_counts[field]
                for field in (
                    "success",
                    "failed",
                    "cancelled",
                    "interrupted",
                )
            )

            if determined > normalized_counts["total"]:
                errors.append(
                    "Sum of trial status counts cannot exceed total."
                )

            if status == "completed":
                if determined != normalized_counts["total"]:
                    errors.append(
                        "A completed experiment must account for all trials."
                    )

        # --------------------------------------------------
        # Timing
        # --------------------------------------------------
        runtime = timing.get("runtime_seconds")

        if not self._is_finite_number(runtime) or runtime < 0:
            errors.append(
                "timing['runtime_seconds'] must be a finite "
                "non-negative number."
            )

        # --------------------------------------------------
        # Trial files
        # --------------------------------------------------
        trial_files = data["trial_files"]

        if not isinstance(trial_files, list):
            errors.append("trial_files must be a list.")
        else:
            for index, file_name in enumerate(trial_files):
                if not self._is_non_empty_string(file_name):
                    errors.append(
                        f"trial_files[{index}] must be a non-empty string."
                    )

            if all(isinstance(item, str) for item in trial_files):
                if len(set(trial_files)) != len(trial_files):
                    errors.append(
                        "trial_files must not contain duplicates."
                    )

        if errors:
            raise ValueError(
                "ExperimentResult validation failed:\n- "
                + "\n- ".join(errors)
            )

        return True
