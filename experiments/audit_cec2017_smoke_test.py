
from pathlib import Path

from mha.storage import ResultStore


CAMPAIGN_ID = "smoke_cec2017_four_algorithms_20261204"

ALGORITHMS = ["de", "pso", "gwo", "arde"]
FUNCTIONS = ["f12017", "f32017", "f42017"]


def main():
    project_root = Path(__file__).resolve().parents[1]

    store = ResultStore(
        root_dir=project_root / "results"
    )

    all_passed = True

    print("\nCEC2017 SMOKE TEST AUDIT")
    print("-" * 75)

    for algorithm in ALGORITHMS:
        for function in FUNCTIONS:

            experiment_id = f"{algorithm}_{function}_10d"

            audit = store.audit_experiment(
                CAMPAIGN_ID,
                experiment_id,
            )

            trials = store.load_trials(
                CAMPAIGN_ID,
                experiment_id,
            )

            successful = sum(
                t["execution"]["status"] == "success"
                for t in trials
            )

            failed = sum(
                t["execution"]["status"] != "success"
                for t in trials
            )

            passed = (
                audit["is_complete"]
                and audit["valid_trials"] == 1
                and successful == 1
                and failed == 0
                and not audit["warnings"]
            )

            all_passed &= passed

            status = "PASS" if passed else "FAIL"

            print(
                f"{status:4} | {experiment_id:28} | "
                f"Valid={audit['valid_trials']} | "
                f"Success={successful} | "
                f"Errors={len(audit['errors'])} | "
                f"Warnings={len(audit['warnings'])}"
            )

            if audit["errors"]:
                for error in audit["errors"]:
                    print(f"       ERROR: {error}")

            if audit["warnings"]:
                for warning in audit["warnings"]:
                    print(f"       WARNING: {warning}")

    print("-" * 75)
    print(
        "OVERALL:",
        "PASS" if all_passed else "FAIL"
    )

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
