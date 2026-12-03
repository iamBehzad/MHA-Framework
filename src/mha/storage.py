
import json
import os
import re
import tempfile

from pathlib import Path
from typing import Any

from mha.validation import ResultValidator


class ResultStore:
    """
    Store and retrieve experiment and trial results as JSON files.

    Features:
    - One JSON file per trial.
    - One JSON file per experiment.
    - Atomic JSON writes.
    - Validation before saving and after loading.
    - Protection against accidental trial overwrites.
    """

    def __init__(
        self,
        root_dir: str | Path = "results",
        validator: ResultValidator | None = None,
    ):
        self.root_dir = Path(root_dir)
        self.validator = validator or ResultValidator()

        self.root_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------

    @staticmethod
    def _to_dict(result: Any, name: str) -> dict:
        """Convert a result object to a dictionary."""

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
    def _validate_experiment_id(experiment_id: str) -> str:
        """
        Validate experiment ID to prevent unsafe directory names.
        """

        if not isinstance(experiment_id, str) or not experiment_id:
            raise ValueError("experiment_id must be a non-empty string.")

        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", experiment_id):
            raise ValueError(
                "experiment_id may contain only letters, numbers, "
                "underscores, hyphens and dots, and must start "
                "with a letter or number."
            )

        return experiment_id

    @staticmethod
    def _validate_seed(seed: Any) -> int:
        """Validate a trial seed."""

        if (
            not isinstance(seed, int)
            or isinstance(seed, bool)
            or seed < 0
        ):
            raise ValueError("seed must be a non-negative integer.")

        return seed

    def _experiment_dir(self, experiment_id: str) -> Path:
        experiment_id = self._validate_experiment_id(experiment_id)

        return self.root_dir / experiment_id

    def _trial_dir(self, experiment_id: str) -> Path:
        return self._experiment_dir(experiment_id) / "trials"

    def _trial_path(self, experiment_id: str, seed: int) -> Path:
        seed = self._validate_seed(seed)

        return self._trial_dir(experiment_id) / f"trial_{seed}.json"

    def _experiment_path(self, experiment_id: str) -> Path:
        return self._experiment_dir(experiment_id) / "experiment.json"

    @staticmethod
    def _atomic_write_json(
        path: Path,
        data: dict,
        overwrite: bool = True,
    ) -> None:
        """
        Write JSON atomically.

        Data is first written to a temporary file in the same directory.
        After a successful write and flush, os.replace() moves it to the
        final destination.
        """

        path.parent.mkdir(parents=True, exist_ok=True)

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

            os.replace(temp_path, path)

        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    @staticmethod
    def _read_json(path: Path) -> dict:
        """Read a JSON file and return its dictionary content."""

        if not path.is_file():
            raise FileNotFoundError(f"Result file not found: {path}")

        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)

        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON file: {path}. "
                f"Details: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ValueError(
                f"Result file must contain a JSON object: {path}"
            )

        return data

    # ------------------------------------------------------
    # Trial operations
    # ------------------------------------------------------

    def save_trial(
        self,
        result: Any,
        overwrite: bool = False,
    ) -> Path:
        """
        Validate and save one trial result.

        By default, an existing trial file cannot be overwritten.
        """

        data = self._to_dict(result, "TrialResult")

        # Validate before saving.
        self.validator.validate_trial(data)

        identity = data["identity"]

        experiment_id = self._validate_experiment_id(
            identity["experiment_id"]
        )

        seed = self._validate_seed(identity["seed"])

        path = self._trial_path(experiment_id, seed)

        self._atomic_write_json(
            path=path,
            data=data,
            overwrite=overwrite,
        )

        return path

    def load_trial(
        self,
        experiment_id: str,
        seed: int,
    ) -> dict:
        """
        Load and validate one trial result.
        """

        path = self._trial_path(experiment_id, seed)

        data = self._read_json(path)

        # Validate after loading.
        self.validator.validate_trial(data)

        if data["identity"]["experiment_id"] != experiment_id:
            raise ValueError(
                "Loaded trial experiment_id does not match "
                "the requested experiment_id."
            )

        if data["identity"]["seed"] != seed:
            raise ValueError(
                "Loaded trial seed does not match the requested seed."
            )

        return data

    def list_trial_files(self, experiment_id: str) -> list[Path]:
        """
        Return all trial JSON file paths for an experiment.
        """

        trial_dir = self._trial_dir(experiment_id)

        if not trial_dir.exists():
            return []

        return sorted(
            trial_dir.glob("trial_*.json"),
            key=lambda path: int(
                path.stem.removeprefix("trial_")
            ),
        )

    def load_trials(self, experiment_id: str) -> list[dict]:
        """
        Load and validate all trial results for an experiment.
        """

        trial_files = self.list_trial_files(experiment_id)
        results = []

        for path in trial_files:
            seed_text = path.stem.removeprefix("trial_")

            try:
                seed = int(seed_text)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid trial filename: {path.name}"
                ) from exc

            results.append(
                self.load_trial(experiment_id, seed)
            )

        return results

    # ------------------------------------------------------
    # Experiment operations
    # ------------------------------------------------------

    def save_experiment(
        self,
        result: Any,
        overwrite: bool = True,
    ) -> Path:
        """
        Validate and save an experiment summary.

        Overwriting is enabled by default because the experiment
        summary is updated as trials finish.
        """

        data = self._to_dict(result, "ExperimentResult")

        # Validate before saving.
        self.validator.validate_experiment(data)

        experiment_id = self._validate_experiment_id(
            data["identity"]["experiment_id"]
        )

        path = self._experiment_path(experiment_id)

        self._atomic_write_json(
            path=path,
            data=data,
            overwrite=overwrite,
        )

        return path

    def load_experiment(self, experiment_id: str) -> dict:
        """
        Load and validate one experiment summary.
        """

        path = self._experiment_path(experiment_id)

        data = self._read_json(path)

        # Validate after loading.
        self.validator.validate_experiment(data)

        if data["identity"]["experiment_id"] != experiment_id:
            raise ValueError(
                "Loaded experiment_id does not match "
                "the requested experiment_id."
            )

        return data
