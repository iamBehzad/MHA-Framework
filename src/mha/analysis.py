
from pathlib import Path
from typing import Any

from mha.storage import ResultStore


class AnalysisEngine:
    """
    Load and audit stored optimization experiments.

    This module is read-only:
    - It never modifies stored result files.
    - It never recovers or rebuilds ExperimentResult files.
    - It loads only Trial records accepted by ResultStore audit.

    Statistical analysis will be implemented in later stages.
    """

    def __init__(
        self,
        root_dir: str | Path = "results",
        store: ResultStore | None = None,
    ) -> None:
        self.store = store or ResultStore(root_dir=root_dir)
        self.root_dir = self.store.root_dir

    # ======================================================
    # Directory discovery
    # ======================================================

    @staticmethod
    def _find_child_directory(
        parent: Path,
        directory_name: str,
    ) -> Path | None:
        """
        Find a direct child directory by exact name.

        Symlink directories are ignored to prevent directory
        traversal outside the expected results hierarchy.
        """

        if (
            not isinstance(directory_name, str)
            or not directory_name.strip()
        ):
            raise ValueError(
                "Directory name must be a non-empty string."
            )

        if not parent.is_dir():
            return None

        for child in parent.iterdir():
            if (
                child.name == directory_name
                and child.is_dir()
                and not child.is_symlink()
            ):
                return child

        return None

    def _get_campaign_directory(
        self,
        campaign_id: str,
    ) -> Path:
        """Resolve an existing Campaign directory safely."""

        campaign_dir = self._find_child_directory(
            self.root_dir,
            campaign_id,
        )

        if campaign_dir is None:
            raise FileNotFoundError(
                f"Campaign directory not found: {campaign_id}"
            )

        return campaign_dir

    # ======================================================
    # Experiment loading
    # ======================================================

    def load_experiment(
        self,
        campaign_id: str,
        experiment_id: str,
    ) -> dict[str, Any]:
        """
        Load one Experiment and its audit-approved Trial records.

        An incomplete Experiment is still returned. Its audit
        report and loading errors remain available to the caller.
        """

        campaign_dir = self._get_campaign_directory(
            campaign_id
        )

        experiment_dir = self._find_child_directory(
            campaign_dir,
            experiment_id,
        )

        if experiment_dir is None:
            raise FileNotFoundError(
                f"Experiment directory not found: "
                f"{campaign_id}/{experiment_id}"
            )

        record: dict[str, Any] = {
            "campaign_id": campaign_id,
            "experiment_id": experiment_id,
            "metadata": None,
            "experiment_result": None,
            "audit": None,
            "trials": [],
            "load_errors": [],
        }

        # --------------------------------------------------
        # Load metadata
        # --------------------------------------------------

        try:
            metadata = self.store.load_metadata(
                campaign_id,
                experiment_id,
            )

            record["metadata"] = metadata

        except (OSError, ValueError, TypeError) as exc:
            record["load_errors"].append(
                f"Metadata loading failed: {exc}"
            )

            return record

        # --------------------------------------------------
        # Audit experiment
        # --------------------------------------------------

        try:
            audit = self.store.audit_experiment(
                campaign_id,
                experiment_id,
            )

            record["audit"] = audit

        except (OSError, ValueError, TypeError) as exc:
            record["load_errors"].append(
                f"Experiment audit failed: {exc}"
            )

            return record

        # --------------------------------------------------
        # Load ExperimentResult if available
        # --------------------------------------------------

        try:
            experiment_result = (
                self.store.load_experiment_result(
                    campaign_id,
                    experiment_id,
                )
            )

            record["experiment_result"] = (
                experiment_result
            )

        except FileNotFoundError:
            # A missing ExperimentResult is already represented
            # as a warning by audit_experiment().
            pass

        except (OSError, ValueError, TypeError) as exc:
            record["load_errors"].append(
                f"ExperimentResult loading failed: {exc}"
            )

        # --------------------------------------------------
        # Load only audit-approved expected Trials
        # --------------------------------------------------

        expected_seeds = metadata.get(
            "trials",
            {},
        ).get("seeds", [])

        invalid_seed_items = audit.get(
            "invalid_trials",
            [],
        )

        invalid_seeds = {
            item["seed"]
            for item in invalid_seed_items
            if isinstance(item, dict)
            and isinstance(item.get("seed"), int)
            and not isinstance(item.get("seed"), bool)
        }

        missing_valid_seeds = set(
            audit.get(
                "missing_valid_trial_seeds",
                [],
            )
        )

        rejected_seeds = (
            invalid_seeds | missing_valid_seeds
        )

        for seed in expected_seeds:

            if seed in rejected_seeds:
                continue

            try:
                trial = self.store.load_trial(
                    campaign_id,
                    experiment_id,
                    seed,
                )

                record["trials"].append(trial)

            except (OSError, ValueError, TypeError) as exc:
                record["load_errors"].append(
                    f"Trial loading failed for seed {seed}: {exc}"
                )

        return record

    # ======================================================
    # Campaign loading
    # ======================================================

    def load_campaign(
        self,
        campaign_id: str,
    ) -> dict[str, Any]:
        """
        Load all Experiment directories in a Campaign.

        Individual Experiment failures do not abort the Campaign
        loading process.
        """

        campaign_dir = self._get_campaign_directory(
            campaign_id
        )

        experiment_directories = sorted(
            (
                path
                for path in campaign_dir.iterdir()
                if path.is_dir() and not path.is_symlink()
            ),
            key=lambda path: path.name,
        )

        experiments = []
        discovery_errors = []

        for experiment_dir in experiment_directories:

            experiment_id = experiment_dir.name

            try:
                experiment = self.load_experiment(
                    campaign_id,
                    experiment_id,
                )

                experiments.append(experiment)

            except (OSError, ValueError, TypeError) as exc:
                discovery_errors.append(
                    {
                        "experiment_id": experiment_id,
                        "error": str(exc),
                    }
                )

        complete_count = sum(
            1
            for experiment in experiments
            if (
                isinstance(experiment.get("audit"), dict)
                and experiment["audit"].get("is_complete") is True
            )
        )

        incomplete_count = (
            len(experiments) - complete_count
        )

        trial_count = sum(
            len(experiment["trials"])
            for experiment in experiments
        )

        load_error_count = sum(
            len(experiment["load_errors"])
            for experiment in experiments
        )

        return {
            "campaign_id": campaign_id,
            "experiments": experiments,
            "discovery_errors": discovery_errors,
            "summary": {
                "experiment_count": len(experiments),
                "complete_experiments": complete_count,
                "incomplete_experiments": incomplete_count,
                "loaded_trials": trial_count,
                "load_errors": load_error_count,
                "discovery_errors": len(discovery_errors),
            },
        }

    # ======================================================
    # Campaign audit
    # ======================================================

    def audit_campaign(
        self,
        campaign_id: str,
    ) -> dict[str, Any]:
        """
        Audit every Experiment directory in a Campaign.

        This method does not load Trial contents separately and
        does not modify any stored files.
        """

        campaign_dir = self._get_campaign_directory(
            campaign_id
        )

        experiment_directories = sorted(
            (
                path
                for path in campaign_dir.iterdir()
                if path.is_dir() and not path.is_symlink()
            ),
            key=lambda path: path.name,
        )

        audits = []
        audit_errors = []

        for experiment_dir in experiment_directories:

            experiment_id = experiment_dir.name

            try:
                audit = self.store.audit_experiment(
                    campaign_id,
                    experiment_id,
                )

                audits.append(audit)

            except (OSError, ValueError, TypeError) as exc:
                audit_errors.append(
                    {
                        "experiment_id": experiment_id,
                        "error": str(exc),
                    }
                )

        complete_count = sum(
            1
            for audit in audits
            if audit.get("is_complete") is True
        )

        return {
            "campaign_id": campaign_id,
            "audits": audits,
            "audit_errors": audit_errors,
            "summary": {
                "experiment_count": len(experiment_directories),
                "audited_experiments": len(audits),
                "complete_experiments": complete_count,
                "incomplete_experiments": (
                    len(audits) - complete_count
                ),
                "audit_errors": len(audit_errors),
            },
        }
