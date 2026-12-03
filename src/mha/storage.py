
import json
import os
import re
import tempfile

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mha.validation import ResultValidator


class ResultStore:
    """
    Store and retrieve experiment metadata, trial results,
    and experiment execution results.

    FROZEN v1.0 layout:

        results/
            campaign_id/
                experiment_id/
                    experiment.json
                    experiment_result.json
                    trials/
                        trial_<seed>.json

    Responsibilities:
    - JSON persistence.
    - Atomic writes.
    - Trial and ExperimentResult validation.
    - Safe path handling.
    - File inspection.
    - Completeness auditing.
    - ExperimentResult recovery.
    """

    _ID_PATTERN = re.compile(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z"
    )

    _TRIAL_FILENAME_PATTERN = re.compile(
        r"trial_(0|[1-9][0-9]*)\.json\Z"
    )

    def __init__(
        self,
        root_dir: str | Path = "results",
        validator: ResultValidator | None = None,
    ):
        self.root_dir = Path(root_dir)
        self.validator = validator or ResultValidator()

        self.root_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # ======================================================
    # Internal helpers
    # ======================================================

    @staticmethod
    def _to_dict(result: Any, name: str) -> dict:
        """Convert a result object to a dictionary."""

        if isinstance(result, dict):
            return result

        converter = getattr(result, "to_dict", None)

        if callable(converter):
            data = converter()

            if isinstance(data, dict):
                return data

        raise TypeError(
            f"{name} must be a dictionary or provide "
            "a to_dict() method."
        )

    @classmethod
    def _validate_path_component(
        cls,
        value: Any,
        name: str,
    ) -> str:
        """Validate a path component against traversal and unsafe names."""

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{name} must be a non-empty string."
            )

        if not cls._ID_PATTERN.fullmatch(value):
            raise ValueError(
                f"{name} may contain only letters, numbers, "
                "underscores, hyphens and dots, and must start "
                "with a letter or number."
            )

        reserved_names = {
            "CON",
            "PRN",
            "AUX",
            "NUL",
            *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10)),
        }

        if value.split(".")[0].upper() in reserved_names:
            raise ValueError(
                f"{name} is a reserved filesystem name."
            )

        return value

    @staticmethod
    def _validate_seed(seed: Any) -> int:
        """Validate a non-negative integer seed."""

        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(
                "seed must be a non-negative integer."
            )

        if seed < 0:
            raise ValueError(
                "seed must be a non-negative integer."
            )

        return seed

    @classmethod
    def _metadata_identity(
        cls,
        metadata: dict,
    ) -> tuple[str, str]:
        """Extract campaign_id and experiment_id from metadata."""

        experiment = metadata.get("experiment")

        if not isinstance(experiment, dict):
            raise ValueError(
                "Metadata must contain an experiment object."
            )

        campaign_id = cls._validate_path_component(
            experiment.get("campaign_id"),
            "campaign_id",
        )

        experiment_id = cls._validate_path_component(
            experiment.get("id"),
            "experiment_id",
        )

        return campaign_id, experiment_id

    @staticmethod
    def _parse_timestamp(
        value: Any,
        field_name: str,
    ) -> datetime:
        """Parse an ISO-8601 timestamp with timezone information."""

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{field_name} must be a non-empty ISO-8601 timestamp."
            )

        try:
            timestamp = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                f"{field_name} must be a valid ISO-8601 timestamp."
            ) from exc

        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError(
                f"{field_name} must include timezone information."
            )

        return timestamp

    @staticmethod
    def _is_non_negative_number(value: Any) -> bool:
        """Check whether a value is a finite non-negative number."""

        import math
        from numbers import Real

        return (
            isinstance(value, Real)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and value >= 0
        )

    # ======================================================
    # Path management
    # ======================================================

    def _campaign_dir(self, campaign_id: str) -> Path:
        campaign_id = self._validate_path_component(
            campaign_id,
            "campaign_id",
        )

        return self.root_dir / campaign_id

    def _experiment_dir(
        self,
        campaign_id: str,
        experiment_id: str,
    ) -> Path:
        campaign_dir = self._campaign_dir(campaign_id)

        experiment_id = self._validate_path_component(
            experiment_id,
            "experiment_id",
        )

        return campaign_dir / experiment_id

    def _metadata_path(
        self,
        campaign_id: str,
        experiment_id: str,
    ) -> Path:
        return (
            self._experiment_dir(
                campaign_id,
                experiment_id,
            )
            / "experiment.json"
        )

    def _experiment_result_path(
        self,
        campaign_id: str,
        experiment_id: str,
    ) -> Path:
        return (
            self._experiment_dir(
                campaign_id,
                experiment_id,
            )
            / "experiment_result.json"
        )

    def _trial_dir(
        self,
        campaign_id: str,
        experiment_id: str,
    ) -> Path:
        return (
            self._experiment_dir(
                campaign_id,
                experiment_id,
            )
            / "trials"
        )

    def _trial_path(
        self,
        campaign_id: str,
        experiment_id: str,
        seed: int,
    ) -> Path:
        seed = self._validate_seed(seed)

        return (
            self._trial_dir(
                campaign_id,
                experiment_id,
            )
            / f"trial_{seed}.json"
        )

    # ======================================================
    # Atomic JSON I/O
    # ======================================================

    @staticmethod
    def _atomic_write_json(
        path: Path,
        data: dict,
        overwrite: bool = True,
    ) -> None:
        """
        Write JSON atomically.

        The temporary file is created in the destination directory
        so os.replace() operates on the same filesystem.
        """

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if path.exists() and not overwrite:
            raise FileExistsError(
                f"File already exists and overwrite is disabled: {path}"
            )

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temp_file:

                temp_path = Path(temp_file.name)

                json.dump(
                    data,
                    temp_file,
                    ensure_ascii=False,
                    indent=4,
                    allow_nan=False,
                )

                temp_file.write("\n")
                temp_file.flush()
                os.fsync(temp_file.fileno())

            # Recheck to protect against ordinary accidental overwrites.
            if path.exists() and not overwrite:
                raise FileExistsError(
                    f"File already exists and overwrite is disabled: {path}"
                )

            os.replace(
                temp_path,
                path,
            )

            temp_path = None

        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    @staticmethod
    def _read_json(path: Path) -> dict:
        """Read a JSON object from disk."""

        if not path.is_file():
            raise FileNotFoundError(
                f"Result file not found: {path}"
            )

        try:
            with path.open(
                "r",
                encoding="utf-8",
            ) as file:
                data = json.load(file)

        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON file: {path}. Details: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ValueError(
                f"JSON file must contain an object: {path}"
            )

        return data

    def _require_metadata(
        self,
        campaign_id: str,
        experiment_id: str,
    ) -> dict:
        """Ensure that experiment metadata exists and is readable."""

        return self.load_metadata(
            campaign_id,
            experiment_id,
        )

    # ======================================================
    # Metadata operations
    # ======================================================

    def save_metadata(
        self,
        metadata: Any,
        overwrite: bool = False,
    ) -> Path:
        """
        Save immutable experiment configuration.

        Full strict Metadata Schema validation belongs to the
        configuration-validation layer, not ResultStore.

        Storage validates the identity fields required to establish
        a safe and unambiguous directory.
        """

        data = self._to_dict(
            metadata,
            "ExperimentMetadata",
        )

        campaign_id, experiment_id = self._metadata_identity(
            data
        )

        path = self._metadata_path(
            campaign_id,
            experiment_id,
        )

        self._atomic_write_json(
            path=path,
            data=data,
            overwrite=overwrite,
        )

        return path

    def load_metadata(
        self,
        campaign_id: str,
        experiment_id: str,
    ) -> dict:
        """Load experiment metadata."""

        campaign_id = self._validate_path_component(
            campaign_id,
            "campaign_id",
        )

        experiment_id = self._validate_path_component(
            experiment_id,
            "experiment_id",
        )

        path = self._metadata_path(
            campaign_id,
            experiment_id,
        )

        data = self._read_json(path)

        stored_campaign, stored_experiment = (
            self._metadata_identity(data)
        )

        if stored_campaign != campaign_id:
            raise ValueError(
                "Metadata campaign_id does not match "
                "the requested campaign_id."
            )

        if stored_experiment != experiment_id:
            raise ValueError(
                "Metadata experiment_id does not match "
                "the requested experiment_id."
            )

        return data

    # ======================================================
    # Trial operations
    # ======================================================

    def save_trial(
        self,
        result: Any,
        campaign_id: str,
        overwrite: bool = False,
    ) -> Path:
        """
        Validate and save one TrialResult.

        Metadata must exist before a Trial can be persisted.
        The filename is derived exclusively from identity.seed.
        """

        data = self._to_dict(
            result,
            "TrialResult",
        )

        self.validator.validate_trial(data)

        identity = data["identity"]

        experiment_id = self._validate_path_component(
            identity["experiment_id"],
            "experiment_id",
        )

        seed = self._validate_seed(
            identity["seed"]
        )

        campaign_id = self._validate_path_component(
            campaign_id,
            "campaign_id",
        )

        self._require_metadata(
            campaign_id,
            experiment_id,
        )

        path = self._trial_path(
            campaign_id,
            experiment_id,
            seed,
        )

        self._atomic_write_json(
            path=path,
            data=data,
            overwrite=overwrite,
        )

        return path

    def load_trial(
        self,
        campaign_id: str,
        experiment_id: str,
        seed: int,
    ) -> dict:
        """Load and validate one TrialResult."""

        campaign_id = self._validate_path_component(
            campaign_id,
            "campaign_id",
        )

        experiment_id = self._validate_path_component(
            experiment_id,
            "experiment_id",
        )

        seed = self._validate_seed(seed)

        path = self._trial_path(
            campaign_id,
            experiment_id,
            seed,
        )

        data = self._read_json(path)

        self.validator.validate_trial(data)

        identity = data["identity"]

        if identity["experiment_id"] != experiment_id:
            raise ValueError(
                "Loaded TrialResult experiment_id does not match "
                "the requested experiment_id."
            )

        if identity["seed"] != seed:
            raise ValueError(
                "Loaded TrialResult seed does not match "
                "the requested seed."
            )

        return data

    def list_trial_files(
        self,
        campaign_id: str,
        experiment_id: str,
    ) -> list[Path]:
        """
        Return canonical TrialResult files sorted by numeric seed.

        Files with invalid names are not included here.
        They are reported by inspect_experiment().
        """

        trial_dir = self._trial_dir(
            campaign_id,
            experiment_id,
        )

        if not trial_dir.is_dir():
            return []

        files = []

        for path in trial_dir.iterdir():
            if not path.is_file():
                continue

            match = self._TRIAL_FILENAME_PATTERN.fullmatch(
                path.name
            )

            if match:
                seed = int(match.group(1))
                files.append((seed, path))

        files.sort(
            key=lambda item: item[0]
        )

        return [
            path
            for _, path in files
        ]

    def load_trials(
        self,
        campaign_id: str,
        experiment_id: str,
    ) -> list[dict]:
        """Load and validate all canonical TrialResult files."""

        results = []

        for path in self.list_trial_files(
            campaign_id,
            experiment_id,
        ):
            match = self._TRIAL_FILENAME_PATTERN.fullmatch(
                path.name
            )

            if match is None:
                continue

            seed = int(match.group(1))

            results.append(
                self.load_trial(
                    campaign_id,
                    experiment_id,
                    seed,
                )
            )

        return results

    # ======================================================
    # ExperimentResult operations
    # ======================================================

    def save_experiment_result(
        self,
        result: Any,
        campaign_id: str,
        overwrite: bool = True,
    ) -> Path:
        """
        Validate and save ExperimentResult.

        This file is separate from experiment.json.
        """

        data = self._to_dict(
            result,
            "ExperimentResult",
        )

        self.validator.validate_experiment(data)

        experiment_id = self._validate_path_component(
            data["experiment_id"],
            "experiment_id",
        )

        campaign_id = self._validate_path_component(
            campaign_id,
            "campaign_id",
        )

        self._require_metadata(
            campaign_id,
            experiment_id,
        )

        path = self._experiment_result_path(
            campaign_id,
            experiment_id,
        )

        self._atomic_write_json(
            path=path,
            data=data,
            overwrite=overwrite,
        )

        return path

    def load_experiment_result(
        self,
        campaign_id: str,
        experiment_id: str,
    ) -> dict:
        """Load and validate ExperimentResult."""

        campaign_id = self._validate_path_component(
            campaign_id,
            "campaign_id",
        )

        experiment_id = self._validate_path_component(
            experiment_id,
            "experiment_id",
        )

        path = self._experiment_result_path(
            campaign_id,
            experiment_id,
        )

        data = self._read_json(path)

        self.validator.validate_experiment(data)

        if data["experiment_id"] != experiment_id:
            raise ValueError(
                "Loaded ExperimentResult ID does not match "
                "the requested experiment_id."
            )

        return data

    # ======================================================
    # File inspection
    # ======================================================

    def inspect_experiment(
        self,
        campaign_id: str,
        experiment_id: str,
    ) -> dict:
        """
        Inspect the experiment directory.

        This method does not validate TrialResult contents.
        It reports missing, extra and temporary files.
        """

        experiment_dir = self._experiment_dir(
            campaign_id,
            experiment_id,
        )

        metadata_path = (
            experiment_dir / "experiment.json"
        )

        result_path = (
            experiment_dir / "experiment_result.json"
        )

        trial_dir = (
            experiment_dir / "trials"
        )

        canonical_trial_files = []
        extra_trial_files = []
        temporary_files = []

        if trial_dir.is_dir():

            for path in trial_dir.iterdir():

                if not path.is_file():
                    extra_trial_files.append(path.name)
                    continue

                if (
                    path.name.endswith(".tmp")
                    or path.name.startswith(".")
                ):
                    temporary_files.append(path.name)
                    continue

                if self._TRIAL_FILENAME_PATTERN.fullmatch(
                    path.name
                ):
                    canonical_trial_files.append(path.name)
                else:
                    extra_trial_files.append(path.name)

        canonical_trial_files.sort(
            key=lambda name: int(
                self._TRIAL_FILENAME_PATTERN.fullmatch(
                    name
                ).group(1)
            )
        )

        return {
            "experiment_directory_exists": experiment_dir.is_dir(),
            "metadata_exists": metadata_path.is_file(),
            "experiment_result_exists": result_path.is_file(),
            "trial_directory_exists": trial_dir.is_dir(),
            "trial_files": canonical_trial_files,
            "extra_trial_files": sorted(extra_trial_files),
            "temporary_files": sorted(temporary_files),
        }

    # ======================================================
    # Completeness audit
    # ======================================================

    def audit_experiment(
        self,
        campaign_id: str,
        experiment_id: str,
    ) -> dict:
        """
        Audit experiment completeness across Metadata,
        ExperimentResult and TrialResult files.

        The audit checks:
        - Expected versus actual seeds.
        - Missing and unexpected Trial files.
        - Trial file validity.
        - Trial identity and filename consistency.
        - ExperimentResult references.
        - Execution summary counts.
        - Extra and temporary files.
        """

        errors = []
        warnings = []

        metadata = self.load_metadata(
            campaign_id,
            experiment_id,
        )

        trial_config = metadata.get("trials")

        if not isinstance(trial_config, dict):
            raise ValueError(
                "Metadata.trials must be a dictionary."
            )

        expected_seeds = trial_config.get("seeds")

        if not isinstance(expected_seeds, list):
            raise ValueError(
                "Metadata.trials.seeds must be a list."
            )

        normalized_expected = []

        for seed in expected_seeds:
            normalized_expected.append(
                self._validate_seed(seed)
            )

        if len(set(normalized_expected)) != len(
            normalized_expected
        ):
            raise ValueError(
                "Metadata.trials.seeds must be unique."
            )

        expected_set = set(normalized_expected)

        inspection = self.inspect_experiment(
            campaign_id,
            experiment_id,
        )

        if not inspection["metadata_exists"]:
            errors.append("experiment.json is missing.")

        if not inspection["trial_directory_exists"]:
            warnings.append("trials directory is missing.")

        if inspection["extra_trial_files"]:
            warnings.append(
                "Extra files found in trials directory: "
                + ", ".join(inspection["extra_trial_files"])
            )

        if inspection["temporary_files"]:
            warnings.append(
                "Temporary files found in trials directory: "
                + ", ".join(inspection["temporary_files"])
            )

        actual_file_seeds = set()

        for filename in inspection["trial_files"]:
            match = self._TRIAL_FILENAME_PATTERN.fullmatch(
                filename
            )

            if match:
                actual_file_seeds.add(
                    int(match.group(1))
                )

        missing_file_seeds = sorted(
            expected_set - actual_file_seeds
        )

        unexpected_file_seeds = sorted(
            actual_file_seeds - expected_set
        )

        if missing_file_seeds:
            errors.append(
                f"Missing Trial files for seeds: {missing_file_seeds}"
            )

        if unexpected_file_seeds:
            errors.append(
                f"Unexpected Trial files for seeds: "
                f"{unexpected_file_seeds}"
            )

        valid_trials = []
        invalid_trials = []

        for seed in sorted(actual_file_seeds):

            try:
                trial = self.load_trial(
                    campaign_id,
                    experiment_id,
                    seed,
                )

                self.validator.validate_trial_compatibility(
                    trial=trial,
                    metadata=metadata,
                    expected_seed=seed,
                )

                valid_trials.append(trial)

            except (ValueError, TypeError, FileNotFoundError) as exc:
                invalid_trials.append(
                    {
                        "seed": seed,
                        "error": str(exc),
                    }
                )

                errors.append(
                    f"Invalid Trial file for seed {seed}: {exc}"
                )

        valid_trial_seeds = {
            trial["identity"]["seed"]
            for trial in valid_trials
        }

        missing_valid_trials = sorted(
            expected_set - valid_trial_seeds
        )

        if (
            inspection["experiment_result_exists"]
        ):
            try:
                experiment_result = self.load_experiment_result(
                    campaign_id,
                    experiment_id,
                )

            except (ValueError, TypeError, FileNotFoundError) as exc:
                experiment_result = None

                errors.append(
                    f"Invalid experiment_result.json: {exc}"
                )

        else:
            experiment_result = None

            warnings.append(
                "experiment_result.json is missing."
            )

        reference_errors = []

        if experiment_result is not None:

            references = experiment_result["trial_results"]

            reference_seeds = [
                reference["seed"]
                for reference in references
            ]

            if len(reference_seeds) != len(
                set(reference_seeds)
            ):
                reference_errors.append(
                    "ExperimentResult contains duplicate Trial references."
                )

            reference_seed_set = set(reference_seeds)

            missing_references = sorted(
                valid_trial_seeds - reference_seed_set
            )

            dangling_references = sorted(
                reference_seed_set - valid_trial_seeds
            )

            if missing_references:
                reference_errors.append(
                    "ExperimentResult is missing references for "
                    f"seeds: {missing_references}"
                )

            if dangling_references:
                reference_errors.append(
                    "ExperimentResult references missing or invalid "
                    f"Trials: {dangling_references}"
                )

            reference_by_seed = {
                reference["seed"]: reference
                for reference in references
            }

            for trial in valid_trials:

                identity = trial["identity"]
                status = trial["execution"]["status"]
                seed = identity["seed"]

                reference = reference_by_seed.get(seed)

                if reference is None:
                    continue

                if reference["trial_id"] != identity["trial_id"]:
                    reference_errors.append(
                        f"Trial ID mismatch for seed {seed}."
                    )

                if reference["status"] != status:
                    reference_errors.append(
                        f"Trial status mismatch for seed {seed}."
                    )

                expected_path = f"trials/trial_{seed}.json"

                if reference["result_file"] != expected_path:
                    reference_errors.append(
                        f"Trial result_file mismatch for seed {seed}."
                    )

            summary = experiment_result["execution_summary"]

            actual_status_counts = {
                "success": 0,
                "failed": 0,
                "cancelled": 0,
                "interrupted": 0,
            }

            for trial in valid_trials:
                status = trial["execution"]["status"]
                actual_status_counts[status] += 1

            expected_summary = {
                "total_trials": len(normalized_expected),
                "finished_trials": len(valid_trials),
                "successful_trials": actual_status_counts["success"],
                "failed_trials": actual_status_counts["failed"],
                "cancelled_trials": actual_status_counts["cancelled"],
                "interrupted_trials": actual_status_counts["interrupted"],
            }

            for key, expected_value in expected_summary.items():

                if summary[key] != expected_value:
                    reference_errors.append(
                        f"ExperimentResult execution_summary "
                        f"'{key}' mismatch: expected {expected_value}, "
                        f"found {summary[key]}."
                    )

        errors.extend(reference_errors)

        return {
            "campaign_id": campaign_id,
            "experiment_id": experiment_id,
            "is_complete": not errors,
            "expected_trials": len(normalized_expected),
            "actual_trial_files": len(actual_file_seeds),
            "valid_trials": len(valid_trials),
            "invalid_trials": invalid_trials,
            "missing_file_seeds": missing_file_seeds,
            "unexpected_file_seeds": unexpected_file_seeds,
            "missing_valid_trial_seeds": missing_valid_trials,
            "extra_trial_files": inspection["extra_trial_files"],
            "temporary_files": inspection["temporary_files"],
            "errors": errors,
            "warnings": warnings,
        }

    # ======================================================
    # Recovery
    # ======================================================

    def recover_experiment_result(
        self,
        campaign_id: str,
        experiment_id: str,
        overwrite: bool = True,
    ) -> dict:
        """
        Rebuild ExperimentResult from Metadata and valid Trial files.

        Recovery does not fabricate missing Trial records.

        Timing is reconstructed from the earliest Trial start and
        latest Trial end timestamps. This is an inferred wall-clock
        interval, not a guaranteed reconstruction of the original
        ExperimentRunner runtime.
        """

        metadata = self.load_metadata(
            campaign_id,
            experiment_id,
        )

        trial_config = metadata.get("trials")

        if not isinstance(trial_config, dict):
            raise ValueError(
                "Metadata.trials must be a dictionary."
            )

        expected_seeds = trial_config.get("seeds")

        if not isinstance(expected_seeds, list):
            raise ValueError(
                "Metadata.trials.seeds must be a list."
            )

        normalized_seeds = [
            self._validate_seed(seed)
            for seed in expected_seeds
        ]

        if len(set(normalized_seeds)) != len(
            normalized_seeds
        ):
            raise ValueError(
                "Metadata.trials.seeds must be unique."
            )

        expected_set = set(normalized_seeds)

        trials = self.load_trials(
            campaign_id,
            experiment_id,
        )

        actual_seeds = {
            trial["identity"]["seed"]
            for trial in trials
        }

        unexpected_seeds = actual_seeds - expected_set

        if unexpected_seeds:
            raise ValueError(
                "Cannot recover ExperimentResult because unexpected "
                f"Trial seeds exist: {sorted(unexpected_seeds)}"
            )

        # Count actual persisted Trial statuses.
        status_counts = {
            "success": 0,
            "failed": 0,
            "cancelled": 0,
            "interrupted": 0,
        }

        trial_references = []

        start_timestamps = []
        end_timestamps = []

        for trial in sorted(
            trials,
            key=lambda item: item["identity"]["seed"],
        ):

            identity = trial["identity"]
            execution = trial["execution"]

            seed = identity["seed"]
            status = execution["status"]

            status_counts[status] += 1

            trial_references.append(
                {
                    "trial_id": identity["trial_id"],
                    "seed": seed,
                    "status": status,
                    "result_file": f"trials/trial_{seed}.json",
                }
            )

            start_timestamps.append(
                self._parse_timestamp(
                    execution["start_timestamp"],
                    "execution.start_timestamp",
                )
            )

            end_timestamps.append(
                self._parse_timestamp(
                    execution["end_timestamp"],
                    "execution.end_timestamp",
                )
            )

        total_trials = len(normalized_seeds)
        finished_trials = len(trials)

        all_trials_determined = (
            finished_trials == total_trials
            and actual_seeds == expected_set
        )

        # According to FROZEN v1.0, a Trial failure alone does not
        # make the whole Experiment failed.
        recovered_status = (
            "completed"
            if all_trials_determined
            else "interrupted"
        )

        if start_timestamps and end_timestamps:

            start_dt = min(start_timestamps)
            end_dt = max(end_timestamps)

            start_utc = start_dt.astimezone(timezone.utc)
            end_utc = end_dt.astimezone(timezone.utc)

            runtime = max(
                0.0,
                (end_utc - start_utc).total_seconds(),
            )

        else:
            raise ValueError(
                "Cannot reconstruct ExperimentResult timing because "
                "there are no valid Trial timestamps."
            )

        recovered = {
            "schema_version": "1.0",
            "experiment_id": experiment_id,
            "status": recovered_status,
            "execution_summary": {
                "total_trials": total_trials,
                "finished_trials": finished_trials,
                "successful_trials": status_counts["success"],
                "failed_trials": status_counts["failed"],
                "cancelled_trials": status_counts["cancelled"],
                "interrupted_trials": status_counts["interrupted"],
            },
            "timing": {
                "start_timestamp": start_utc.isoformat(),
                "end_timestamp": end_utc.isoformat(),
                "runtime": runtime,
            },
            "trial_results": trial_references,
            "artifacts": {
                "trial_directory": "trials",
            },
        }

        self.validator.validate_experiment(recovered)

        self.save_experiment_result(
            recovered,
            campaign_id=campaign_id,
            overwrite=overwrite,
        )

        return recovered
