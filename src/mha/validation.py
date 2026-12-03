
import math
from datetime import datetime
from numbers import Real
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Iterable


class ResultValidator:
    """
    Strict validation for TrialResult and ExperimentResult schemas.

    Validation never modifies or repairs the supplied data.
    Structural/semantic violations raise ValueError.
    Cross-file completeness checks are provided by audit_experiment().
    """

    SCHEMA_VERSION = "1.0"

    TRIAL_SCHEMA_VERSIONS = {
        "1.0",
        "1.1",
    }

    EXPERIMENT_SCHEMA_VERSION = "1.0"

    TRIAL_STATUSES = {
        "success",
        "failed",
        "cancelled",
        "interrupted",
    }

    EXPERIMENT_STATUSES = {
        "created",
        "running",
        "completed",
        "failed",
        "cancelled",
        "interrupted",
    }

    ERROR_STAGES = {
        "initialization",
        "optimization",
        "finalization",
        "serialization",
    }

    TRIAL_TOP_LEVEL_KEYS = {
        "schema_version",
        "identity",
        "configuration",
        "execution",
        "optimization",
        "budget",
        "convergence",
        "environment",
        "error",
        "diagnostics",
    }

    EXPERIMENT_TOP_LEVEL_KEYS = {
        "schema_version",
        "experiment_id",
        "status",
        "execution_summary",
        "timing",
        "trial_results",
        "artifacts",
    }

    @staticmethod
    def _to_dict(result: Any, name: str) -> dict:
        """Accept a dictionary or an object exposing to_dict()."""

        if isinstance(result, dict):
            return result

        to_dict = getattr(result, "to_dict", None)

        if callable(to_dict):
            data = to_dict()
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
    def _check_mapping(
        data: dict,
        section: str,
        required: set[str],
        errors: list[str],
        optional: set[str] | None = None,
    ) -> dict | None:
        """Validate a mapping's required and allowed keys."""

        if section not in data:
            errors.append(f"Missing required field: '{section}'.")
            return None

        value = data[section]

        if not isinstance(value, dict):
            errors.append(f"Field '{section}' must be a dictionary.")
            return None

        optional = optional or set()
        allowed = required | optional

        for key in sorted(required - value.keys()):
            errors.append(
                f"Missing required field: '{section}.{key}'."
            )

        for key in sorted(value.keys() - allowed):
            errors.append(
                f"Unknown field: '{section}.{key}'."
            )

        return value

    @staticmethod
    def _check_exact_keys(
        data: dict,
        allowed: set[str],
        section: str,
        errors: list[str],
    ) -> None:
        """Reject unknown keys at a schema-controlled level."""

        for key in sorted(data.keys() - allowed):
            errors.append(f"Unknown field: '{section}.{key}'.")

    @staticmethod
    def _is_iso_datetime(value: Any) -> bool:
        """Require an ISO-8601 datetime with an explicit UTC offset."""

        if not isinstance(value, str) or not value.strip():
            return False

        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return False

        return (
            parsed.tzinfo is not None
            and parsed.utcoffset() is not None
        )

    @staticmethod
    def _validate_timestamp_pair(
        start: Any,
        end: Any,
        section: str,
        errors: list[str],
    ) -> None:
        """Validate timestamps and their chronological order."""

        start_valid = ResultValidator._is_iso_datetime(start)
        end_valid = ResultValidator._is_iso_datetime(end)

        if not start_valid:
            errors.append(
                f"{section}.start_timestamp must be an ISO-8601 "
                "datetime with an explicit UTC offset."
            )

        if not end_valid:
            errors.append(
                f"{section}.end_timestamp must be an ISO-8601 "
                "datetime with an explicit UTC offset."
            )

        if start_valid and end_valid:
            start_dt = datetime.fromisoformat(start)
            end_dt = datetime.fromisoformat(end)

            if end_dt < start_dt:
                errors.append(
                    f"{section}.end_timestamp cannot precede "
                    "start_timestamp."
                )

    @staticmethod
    def _validate_relative_file_path(value: Any) -> bool:
        """Require a non-empty, relative, traversal-free file path."""

        if not ResultValidator._is_non_empty_string(value):
            return False

        if "\\" in value:
            # Result paths use portable forward slashes.
            return False

        posix_path = PurePosixPath(value)
        windows_path = PureWindowsPath(value)

        if posix_path.is_absolute() or windows_path.is_absolute():
            return False

        if windows_path.drive:
            return False

        if any(part == ".." for part in posix_path.parts):
            return False

        return True

    @staticmethod
    def _validate_environment(
        environment: dict,
        errors: list[str],
    ) -> None:
        """Validate the environment structure defined by Frozen v1.0."""

        python_info = ResultValidator._check_mapping(
            environment,
            "python",
            {"version", "implementation"},
            errors,
        )

        packages = environment.get("packages")

        if "packages" not in environment:
            errors.append("Missing required field: 'environment.packages'.")
            packages = None
        elif not isinstance(packages, dict):
            errors.append("environment.packages must be a dictionary.")
            packages = None

        system = ResultValidator._check_mapping(
            environment,
            "system",
            {"os", "platform", "architecture"},
            errors,
        )

        if python_info is not None:
            for key in ("version", "implementation"):
                if not ResultValidator._is_non_empty_string(
                    python_info.get(key)
                ):
                    errors.append(
                        f"environment.python.{key} must be "
                        "a non-empty string."
                    )

        if packages is not None:
            if not packages:
                errors.append(
                    "environment.packages must contain at least "
                    "one package version."
                )

            for package, version in packages.items():
                if not ResultValidator._is_non_empty_string(package):
                    errors.append(
                        "environment.packages keys must be "
                        "non-empty strings."
                    )

                if not ResultValidator._is_non_empty_string(version):
                    errors.append(
                        f"environment.packages['{package}'] must be "
                        "a non-empty version string."
                    )

        if system is not None:
            for key in ("os", "platform", "architecture"):
                if not ResultValidator._is_non_empty_string(
                    system.get(key)
                ):
                    errors.append(
                        f"environment.system.{key} must be "
                        "a non-empty string."
                    )

    @staticmethod
    def _validate_error(error: Any, errors: list[str]) -> None:
        """
        Validate optional error information.

        Frozen v1.0 defines the error stages but does not freeze
        a complete error-object schema. Therefore, the object remains
        extensible while known fields are checked when present.
        """

        if error is None:
            return

        if not isinstance(error, dict):
            errors.append("error must be either a dictionary or None.")
            return

        if "stage" in error and (
            not isinstance(error["stage"], str)
            or error["stage"] not in ResultValidator.ERROR_STAGES
        ):
            errors.append(
                f"error.stage must be one of "
                f"{sorted(ResultValidator.ERROR_STAGES)}."
            )

        for key in ("type", "message", "stage"):
            if key in error and not ResultValidator._is_non_empty_string(
                error[key]
            ):
                errors.append(
                    f"error.{key} must be a non-empty string."
                )

    def validate_trial(self, result: Any) -> bool:
        """Validate one TrialResult against Frozen v1.0."""

        data = self._to_dict(result, "TrialResult")
        errors: list[str] = []

        if not isinstance(data, dict):
            raise TypeError("TrialResult must be a dictionary.")

        self._check_exact_keys(
            data,
            self.TRIAL_TOP_LEVEL_KEYS,
            "TrialResult",
            errors,
        )

        required_top_level = (
            self.TRIAL_TOP_LEVEL_KEYS - {"diagnostics"}
        )

        for key in sorted(required_top_level - data.keys()):
            errors.append(f"Missing required field: '{key}'.")

        trial_schema_version = data.get("schema_version")

        if trial_schema_version not in self.TRIAL_SCHEMA_VERSIONS:
            errors.append(
                f"Unsupported TrialResult schema_version: "
                f"{trial_schema_version!r}."
            )

        identity = self._check_mapping(
            data,
            "identity",
            {"experiment_id", "trial_id", "seed"},
            errors,
        )

        configuration = self._check_mapping(
            data,
            "configuration",
            {"algorithm_name", "problem_name"},
            errors,
            optional=(
                {"minmax"}
                if trial_schema_version == "1.1"
                else None
            ),
        )

        execution = self._check_mapping(
            data,
            "execution",
            {
                "status",
                "start_timestamp",
                "end_timestamp",
                "runtime",
            },
            errors,
        )

        optimization = self._check_mapping(
            data,
            "optimization",
            {"best_fitness", "best_solution"},
            errors,
        )

        budget = self._check_mapping(
            data,
            "budget",
            {"requested_fe", "actual_fe", "internal_fe"},
            errors,
        )

        environment = self._check_mapping(
            data,
            "environment",
            {"python", "packages", "system"},
            errors,
        )

        diagnostics = data.get("diagnostics")
        if "diagnostics" in data and not isinstance(diagnostics, dict):
            errors.append("diagnostics must be a dictionary.")

        # Identity
        if identity is not None:
            for key in ("experiment_id", "trial_id"):
                if not self._is_non_empty_string(identity.get(key)):
                    errors.append(
                        f"identity.{key} must be a non-empty string."
                    )

            if not self._is_integer(identity.get("seed"), minimum=0):
                errors.append(
                    "identity.seed must be a non-negative integer."
                )

        # Configuration
        if configuration is not None:
            for key in ("algorithm_name", "problem_name"):
                if not self._is_non_empty_string(
                    configuration.get(key)
                ):
                    errors.append(
                        f"configuration.{key} must be "
                        "a non-empty string."
                    )

        if configuration is not None:
            if trial_schema_version == "1.1":
                minmax = configuration.get("minmax")

                if minmax not in ("min", "max"):
                    errors.append(
                        "configuration.minmax must be 'min' or 'max'."
                    )
        # Execution
        status = None

        if execution is not None:
            status = execution.get("status")

            if (
                not isinstance(status, str)
                or status not in self.TRIAL_STATUSES
            ):                errors.append(
                    f"execution.status must be one of "
                    f"{sorted(self.TRIAL_STATUSES)}."
                )

            runtime = execution.get("runtime")
            if (
                not self._is_finite_number(runtime)
                or runtime < 0
            ):
                errors.append(
                    "execution.runtime must be a finite "
                    "non-negative number."
                )

            self._validate_timestamp_pair(
                execution.get("start_timestamp"),
                execution.get("end_timestamp"),
                "execution",
                errors,
            )

        # Optimization
        has_fitness = False
        has_solution = False

        if optimization is not None:
            best_fitness = optimization.get("best_fitness")
            best_solution = optimization.get("best_solution")

            has_fitness = best_fitness is not None
            has_solution = best_solution is not None

            if has_fitness != has_solution:
                errors.append(
                    "best_fitness and best_solution must either "
                    "both be provided or both be None."
                )

            if status == "success" and not has_fitness:
                errors.append(
                    "A successful trial must contain non-null "
                    "best_fitness and best_solution."
                )

            if has_fitness and not self._is_finite_number(best_fitness):
                errors.append(
                    "optimization.best_fitness must be a finite number."
                )

            if has_solution:
                if not isinstance(best_solution, (list, tuple)):
                    errors.append(
                        "optimization.best_solution must be "
                        "a list or tuple."
                    )
                else:
                    if not best_solution:
                        errors.append(
                            "optimization.best_solution cannot be empty."
                        )

                    for index, value in enumerate(best_solution):
                        if not self._is_finite_number(value):
                            errors.append(
                                f"optimization.best_solution[{index}] "
                                "must be a finite number."
                            )

        # Budget
        actual_fe = None

        if budget is not None:
            requested_fe = budget.get("requested_fe")
            actual_fe = budget.get("actual_fe")
            internal_fe = budget.get("internal_fe")

            if not self._is_integer(requested_fe, minimum=1):
                errors.append(
                    "budget.requested_fe must be a positive integer."
                )

            if not self._is_integer(actual_fe, minimum=0):
                errors.append(
                    "budget.actual_fe must be a non-negative integer."
                )

            if not self._is_integer(internal_fe, minimum=0):
                errors.append(
                    "budget.internal_fe must be a non-negative integer."
                )

        # Convergence
        convergence = data.get("convergence")

        if not isinstance(convergence, list):
            errors.append("convergence must be a list.")
            convergence = []

        valid_convergence: list[tuple[int, float]] = []

        for index, record in enumerate(convergence):
            if not isinstance(record, dict):
                errors.append(
                    f"convergence[{index}] must be a dictionary."
                )
                continue

            self._check_exact_keys(
                record,
                {"fe", "best_fitness"},
                f"convergence[{index}]",
                errors,
            )

            for key in ("fe", "best_fitness"):
                if key not in record:
                    errors.append(
                        f"Missing required field: "
                        f"'convergence[{index}].{key}'."
                    )

            fe = record.get("fe")
            fitness = record.get("best_fitness")

            if not self._is_integer(fe, minimum=1):
                errors.append(
                    f"convergence[{index}].fe must be a positive integer."
                )
                continue

            if not self._is_finite_number(fitness):
                errors.append(
                    f"convergence[{index}].best_fitness must be "
                    "a finite number."
                )
                continue

            valid_convergence.append((fe, float(fitness)))
            
        # Convergence monotonicity
        if (
            trial_schema_version == "1.1"
            and configuration is not None
            and configuration.get("minmax") in ("min", "max")
        ):
            minmax = configuration["minmax"]

            for index in range(1, len(valid_convergence)):
                previous_fitness = valid_convergence[index - 1][1]
                current_fitness = valid_convergence[index][1]

                if minmax == "min" and current_fitness > previous_fitness:
                    errors.append(
                        "Convergence fitness must be non-increasing "
                        "for minimization."
                    )
                    break

                if minmax == "max" and current_fitness < previous_fitness:
                    errors.append(
                        "Convergence fitness must be non-decreasing "
                        "for maximization."
                    )
                    break            
            

        for index in range(1, len(valid_convergence)):
            if valid_convergence[index][0] <= valid_convergence[index - 1][0]:
                errors.append(
                    "Convergence FE values must be strictly increasing."
                )
                break

        if self._is_integer(actual_fe, minimum=0):

            if len(convergence) > actual_fe:
                errors.append(
                    "Number of convergence records cannot exceed actual_fe."
                )

            if any(fe > actual_fe for fe, _ in valid_convergence):
                errors.append(
                    "A convergence FE value cannot exceed actual_fe."
                )

            if (
                status == "success"
                and len(convergence) != actual_fe
            ):
                errors.append(
                    "A successful trial must have exactly one "
                    "convergence record per actual FE."
                )


        if status == "success" and self._is_integer(
            actual_fe,
            minimum=0,
        ):
            expected_fes = list(range(1, actual_fe + 1))
            actual_fes = [
                fe for fe, _ in valid_convergence
            ]

            if actual_fes != expected_fes:
                errors.append(
                    "A successful trial must contain consecutive "
                    "convergence FE values from 1 to actual_fe."
                )

        # A successful trial must have a final convergence value
        # consistent with its reported best fitness when convergence
        # records are available. The schema does not require one record
        # for every objective call.
        if (
            status == "success"
            and has_fitness
            and valid_convergence
            and self._is_finite_number(
                optimization.get("best_fitness")
            )
        ):
            final_fitness = valid_convergence[-1][1]

            if not math.isclose(
                final_fitness,
                float(optimization["best_fitness"]),
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                errors.append(
                    "Final convergence fitness does not match best_fitness."
                )

        # Environment
        if environment is not None:
            self._validate_environment(environment, errors)

        # Error information
        if "error" in data:
            self._validate_error(data["error"], errors)

        if status == "success" and data.get("error") is not None:
            errors.append("A successful trial must have error=None.")

        if status == "failed" and data.get("error") is None:
            errors.append(
                "A failed trial must contain error information."
            )

        if errors:
            raise ValueError(
                "TrialResult validation failed:\n- "
                + "\n- ".join(errors)
            )

        return True
    
    @staticmethod
    def validate_trial_compatibility(
        trial: Any,
        metadata: Any,
        expected_seed: int,
    ) -> bool:
        """
        Validate a TrialResult against its Experiment Metadata.

        The TrialResult must already have passed structural validation.
        This method checks cross-artifact compatibility only.
        """

        trial_data = ResultValidator._to_dict(
            trial,
            "TrialResult",
        )
        metadata_data = ResultValidator._to_dict(
            metadata,
            "Experiment metadata",
        )

        if not ResultValidator._is_integer(
            expected_seed,
            minimum=0,
        ):
            raise ValueError(
                "expected_seed must be a non-negative integer."
            )

        identity = trial_data.get("identity")
        configuration = trial_data.get("configuration")
        budget = trial_data.get("budget")

        if not isinstance(identity, dict):
            raise ValueError(
                "TrialResult identity must be a dictionary."
            )

        if not isinstance(configuration, dict):
            raise ValueError(
                "TrialResult configuration must be a dictionary."
            )

        if not isinstance(budget, dict):
            raise ValueError(
                "TrialResult budget must be a dictionary."
            )

        expected_identity = {
            "experiment_id": metadata_data["experiment"]["id"],
            "trial_id": f"trial_{expected_seed}",
            "seed": expected_seed,
        }

        for key, expected_value in expected_identity.items():
            if identity.get(key) != expected_value:
                raise ValueError(
                    "Existing Trial has incompatible identity "
                    f"field {key!r}."
                )

        if (
            configuration.get("algorithm_name")
            != metadata_data["algorithm"]["name"]
        ):
            raise ValueError(
                "Existing Trial has an incompatible algorithm."
            )

        if (
            configuration.get("problem_name")
            != metadata_data["problem"]["name"]
        ):
            raise ValueError(
                "Existing Trial has an incompatible problem."
            )

        if (
            budget.get("requested_fe")
            != metadata_data["budget"]["max_fe"]
        ):
            raise ValueError(
                "Existing Trial has an incompatible FE budget."
            )

        return True    

    def validate_experiment(self, result: Any) -> bool:
        """Validate one ExperimentResult against Frozen v1.0."""

        data = self._to_dict(result, "ExperimentResult")
        errors: list[str] = []

        if not isinstance(data, dict):
            raise TypeError("ExperimentResult must be a dictionary.")

        self._check_exact_keys(
            data,
            self.EXPERIMENT_TOP_LEVEL_KEYS,
            "ExperimentResult",
            errors,
        )

        required_top_level = (
            self.EXPERIMENT_TOP_LEVEL_KEYS - {"artifacts"}
        )

        for key in sorted(required_top_level - data.keys()):
            errors.append(f"Missing required field: '{key}'.")

        if "schema_version" in data:
            if (
                data["schema_version"]
                != self.EXPERIMENT_SCHEMA_VERSION
            ):
                errors.append(
                    f"Unsupported schema_version: "
                    f"{data['schema_version']!r}."
                )

        experiment_id = data.get("experiment_id")
        if not self._is_non_empty_string(experiment_id):
            errors.append(
                "experiment_id must be a non-empty string."
            )

        status = data.get("status")
        if (
            not isinstance(status, str)
            or status not in self.EXPERIMENT_STATUSES
        ):
            errors.append(
                f"status must be one of "
                f"{sorted(self.EXPERIMENT_STATUSES)}."
            )

        summary = self._check_mapping(
            data,
            "execution_summary",
            {
                "total_trials",
                "finished_trials",
                "successful_trials",
                "failed_trials",
                "cancelled_trials",
                "interrupted_trials",
            },
            errors,
        )

        timing = self._check_mapping(
            data,
            "timing",
            {
                "start_timestamp",
                "end_timestamp",
                "runtime",
            },
            errors,
        )

        trial_results = data.get("trial_results")
        if "trial_results" in data and not isinstance(trial_results, list):
            errors.append("trial_results must be a list.")
            trial_results = []

        artifacts = data.get("artifacts")
        if "artifacts" in data and not isinstance(artifacts, dict):
            errors.append("artifacts must be a dictionary.")

        # Execution summary
        if summary is not None:
            count_fields = (
                "total_trials",
                "finished_trials",
                "successful_trials",
                "failed_trials",
                "cancelled_trials",
                "interrupted_trials",
            )

            counts_valid = True

            for field in count_fields:
                value = summary.get(field)

                if not self._is_integer(value, minimum=0):
                    errors.append(
                        f"execution_summary.{field} must be "
                        "a non-negative integer."
                    )
                    counts_valid = False

            if counts_valid:
                total = summary["total_trials"]
                finished = summary["finished_trials"]

                determined = sum(
                    summary[field]
                    for field in (
                        "successful_trials",
                        "failed_trials",
                        "cancelled_trials",
                        "interrupted_trials",
                    )
                )

                if finished != determined:
                    errors.append(
                        "execution_summary.finished_trials must equal "
                        "the sum of all terminal trial statuses."
                    )

                if finished > total:
                    errors.append(
                        "execution_summary.finished_trials cannot "
                        "exceed total_trials."
                    )

                if determined > total:
                    errors.append(
                        "Sum of trial status counts cannot exceed total_trials."
                    )

                if status == "completed" and finished != total:
                    errors.append(
                        "A completed experiment must account for all trials."
                    )

        # Timing
        if timing is not None:
            runtime = timing.get("runtime")

            if (
                not self._is_finite_number(runtime)
                or runtime < 0
            ):
                errors.append(
                    "timing.runtime must be a finite "
                    "non-negative number."
                )

            self._validate_timestamp_pair(
                timing.get("start_timestamp"),
                timing.get("end_timestamp"),
                "timing",
                errors,
            )

        # Trial references
        if isinstance(trial_results, list):
            seen_ids: set[str] = set()
            seen_seeds: set[int] = set()
            seen_files: set[str] = set()

            for index, reference in enumerate(trial_results):
                section = f"trial_results[{index}]"

                if not isinstance(reference, dict):
                    errors.append(f"{section} must be a dictionary.")
                    continue

                self._check_exact_keys(
                    reference,
                    {"trial_id", "seed", "status", "result_file"},
                    section,
                    errors,
                )

                required = {"trial_id", "seed", "status", "result_file"}

                for key in sorted(required - reference.keys()):
                    errors.append(
                        f"Missing required field: '{section}.{key}'."
                    )

                trial_id = reference.get("trial_id")
                seed = reference.get("seed")
                trial_status = reference.get("status")
                result_file = reference.get("result_file")

                if not self._is_non_empty_string(trial_id):
                    errors.append(
                        f"{section}.trial_id must be a non-empty string."
                    )
                elif trial_id in seen_ids:
                    errors.append(
                        f"Duplicate trial_id in trial_results: {trial_id!r}."
                    )
                else:
                    seen_ids.add(trial_id)

                if not self._is_integer(seed, minimum=0):
                    errors.append(
                        f"{section}.seed must be a non-negative integer."
                    )
                elif seed in seen_seeds:
                    errors.append(
                        f"Duplicate seed in trial_results: {seed}."
                    )
                else:
                    seen_seeds.add(seed)

                if (
                    not isinstance(trial_status, str)
                    or trial_status not in self.TRIAL_STATUSES
                ):
                    errors.append(
                        f"{section}.status must be one of "
                        f"{sorted(self.TRIAL_STATUSES)}."
                    )

                if not self._validate_relative_file_path(result_file):
                    errors.append(
                        f"{section}.result_file must be a non-empty, "
                        "relative path without traversal or backslashes."
                    )
                elif result_file in seen_files:
                    errors.append(
                        f"Duplicate result_file in trial_results: "
                        f"{result_file!r}."
                    )
                else:
                    seen_files.add(result_file)

        if errors:
            raise ValueError(
                "ExperimentResult validation failed:\n- "
                + "\n- ".join(errors)
            )

        return True

    def audit_experiment(
        self,
        experiment: Any,
        trial_results: Iterable[Any],
        expected_seeds: Iterable[int] | None = None,
        available_files: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """
        Audit the consistency and completeness of an experiment.

        Parameters
        ----------
        experiment:
            ExperimentResult dictionary or object.
        trial_results:
            Loaded TrialResult dictionaries or objects.
        expected_seeds:
            Optional original seed list from the experiment configuration.
        available_files:
            Optional file paths discovered in the trial directory.
            Paths must use forward slashes, e.g. trials/trial_42.json.

        Returns
        -------
        dict
            Audit report. Incompleteness is reported in ``issues`` and
            ``is_complete``; malformed individual result objects raise
            ValueError through the corresponding validators.
        """

        experiment_data = self._to_dict(
            experiment,
            "ExperimentResult",
        )

        self.validate_experiment(experiment_data)

        loaded_trials = [
            self._to_dict(item, "TrialResult")
            for item in trial_results
        ]

        for trial in loaded_trials:
            self.validate_trial(trial)

        references = experiment_data["trial_results"]
        summary = experiment_data["execution_summary"]
        experiment_id = experiment_data["experiment_id"]

        issues: list[str] = []

        reference_by_id = {
            item["trial_id"]: item for item in references
        }
        loaded_by_id: dict[str, dict] = {}

        for trial in loaded_trials:
            identity = trial["identity"]
            trial_id = identity["trial_id"]

            if identity["experiment_id"] != experiment_id:
                issues.append(
                    f"Trial {trial_id!r} belongs to a different experiment."
                )

            if trial_id in loaded_by_id:
                issues.append(
                    f"Duplicate loaded trial_id: {trial_id!r}."
                )
            else:
                loaded_by_id[trial_id] = trial

            reference = reference_by_id.get(trial_id)

            if reference is None:
                issues.append(
                    f"Loaded trial {trial_id!r} is not registered "
                    "in trial_results."
                )
                continue

            if identity["seed"] != reference["seed"]:
                issues.append(
                    f"Seed mismatch for trial {trial_id!r}."
                )

            if trial["execution"]["status"] != reference["status"]:
                issues.append(
                    f"Status mismatch for trial {trial_id!r}."
                )

        missing_trial_ids = sorted(
            set(reference_by_id) - set(loaded_by_id)
        )

        for trial_id in missing_trial_ids:
            issues.append(
                f"Registered trial {trial_id!r} has no loaded result."
            )

        # Compare actual loaded statuses with the recorded summary.
        actual_status_counts = {
            "success": 0,
            "failed": 0,
            "cancelled": 0,
            "interrupted": 0,
        }

        for trial in loaded_trials:
            trial_status = trial["execution"]["status"]
            actual_status_counts[trial_status] += 1

        summary_status_fields = {
            "success": "successful_trials",
            "failed": "failed_trials",
            "cancelled": "cancelled_trials",
            "interrupted": "interrupted_trials",
        }

        for trial_status, summary_field in summary_status_fields.items():
            if summary[summary_field] != actual_status_counts[trial_status]:
                issues.append(
                    f"Recorded {summary_field} does not match "
                    "the loaded TrialResults."
                )

        if summary["finished_trials"] != len(loaded_trials):
            issues.append(
                "Recorded finished_trials does not match the number "
                "of loaded TrialResults."
            )

        if summary["total_trials"] < len(references):
            issues.append(
                "Registered trial count exceeds total_trials."
            )

        # Optional comparison against the original seed configuration.
        missing_expected_seeds: list[int] = []
        unexpected_seeds: list[int] = []

        if expected_seeds is not None:
            expected_seed_list = list(expected_seeds)

            if any(
                not self._is_integer(seed, minimum=0)
                for seed in expected_seed_list
            ):
                raise ValueError(
                    "expected_seeds must contain non-negative integers."
                )

            if len(expected_seed_list) != len(set(expected_seed_list)):
                raise ValueError("expected_seeds contains duplicates.")

            expected_set = set(expected_seed_list)
            registered_seeds = {
                item["seed"] for item in references
            }

            missing_expected_seeds = sorted(
                expected_set - registered_seeds
            )
            unexpected_seeds = sorted(
                registered_seeds - expected_set
            )

            if missing_expected_seeds:
                issues.append(
                    f"Missing expected seeds: {missing_expected_seeds}."
                )

            if unexpected_seeds:
                issues.append(
                    f"Unexpected registered seeds: {unexpected_seeds}."
                )

        # Optional comparison against the actual trial-directory contents.
        missing_files: list[str] = []
        extra_files: list[str] = []

        if available_files is not None:
            available_file_list = list(available_files)

            invalid_paths = [
                path
                for path in available_file_list
                if not self._validate_relative_file_path(path)
            ]

            if invalid_paths:
                raise ValueError(
                    "available_files contains invalid relative paths: "
                    f"{invalid_paths}."
                )

            if len(available_file_list) != len(set(available_file_list)):
                raise ValueError("available_files contains duplicates.")

            registered_files = {
                item["result_file"] for item in references
            }
            available_file_set = set(available_file_list)

            missing_files = sorted(
                registered_files - available_file_set
            )
            extra_files = sorted(
                available_file_set - registered_files
            )

            if missing_files:
                issues.append(
                    f"Registered result files are missing: {missing_files}."
                )

            if extra_files:
                issues.append(
                    f"Unregistered files exist in trial storage: {extra_files}."
                )

        return {
            "experiment_id": experiment_id,
            "is_complete": not issues,
            "total_trials": summary["total_trials"],
            "registered_trials": len(references),
            "loaded_trials": len(loaded_trials),
            "missing_trial_ids": missing_trial_ids,
            "actual_status_counts": actual_status_counts,
            "missing_expected_seeds": missing_expected_seeds,
            "unexpected_seeds": unexpected_seeds,
            "missing_files": missing_files,
            "extra_files": extra_files,
            "issues": issues,
        }
