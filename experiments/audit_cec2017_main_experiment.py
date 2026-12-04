
from pathlib import Path

from mha.storage import ResultStore


CAMPAIGN_ID = "cec2017_four_algorithms_main_20261204"

ALGORITHMS = ["de", "pso", "gwo", "arde"]
FUNCTIONS = ["f12017", "f32017", "f42017"]

EXPECTED_TRIALS = 10


def main():
    project_root = Path(__file__).resolve().parents[1]

    store = ResultStore(
        root_dir=project_root / "results"
    )

    all_passed = True
    total_valid = 0
    total_successful = 0
    total_failed = 0

    print("\nCEC2017 MAIN EXPERIMENT AUDIT")
    print("=" * 90)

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
                trial["execution"]["status"] == "success"
                for trial in trials
            )

            failed = sum(
                trial["execution"]["status"] != "success"
                for trial in trials
            )

            passed = (
                audit["is_complete"]
                and audit["expected_trials"] == EXPECTED_TRIALS
                and audit["valid_trials"] == EXPECTED_TRIALS
                and len(trials) == EXPECTED_TRIALS
                and successful == EXPECTED_TRIALS
                and failed == 0
                and not audit["errors"]
                and not audit["warnings"]
            )

            all_passed &= passed

            total_valid += audit["valid_trials"]
            total_successful += successful
            total_failed += failed

            print(
                f"{'PASS' if passed else 'FAIL':4} | "
                f"{experiment_id:28} | "
                f"Valid={audit['valid_trials']:2} | "
                f"Success={successful:2} | "
                f"Failed={failed:2} | "
                f"Errors={len(audit['errors'])} | "
                f"Warnings={len(audit['warnings'])}"
            )

            for error in audit["errors"]:
                print(f"       ERROR: {error}")

            for warning in audit["warnings"]:
                print(f"       WARNING: {warning}")

    print("=" * 90)
    print(f"Valid trials:      {total_valid}/120")
    print(f"Successful trials: {total_successful}/120")
    print(f"Failed trials:     {total_failed}/120")
    print("OVERALL:", "PASS" if all_passed else "FAIL")

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
