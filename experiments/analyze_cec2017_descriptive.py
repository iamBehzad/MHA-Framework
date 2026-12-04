
from pathlib import Path

from mha.analysis import AnalysisEngine
from mha.aggregation import ResultAggregator


CAMPAIGN_ID = "cec2017_four_algorithms_main_20261204"


def main():
    project_root = Path(__file__).resolve().parents[1]

    engine = AnalysisEngine(
        root_dir=project_root / "results"
    )

    campaign = engine.load_campaign(CAMPAIGN_ID)

    print("\nCAMPAIGN LOADING SUMMARY")
    print("-" * 70)
    print(campaign["summary"])

    if campaign["discovery_errors"]:
        raise RuntimeError(
            f"Discovery errors: {campaign['discovery_errors']}"
        )

    if campaign["summary"]["experiment_count"] != 12:
        raise RuntimeError("Expected exactly 12 experiments.")

    if campaign["summary"]["complete_experiments"] != 12:
        raise RuntimeError("Not all experiments are complete.")

    if campaign["summary"]["loaded_trials"] != 120:
        raise RuntimeError("Expected exactly 120 loaded trials.")

    if campaign["summary"]["load_errors"] != 0:
        raise RuntimeError("Campaign contains loading errors.")

    aggregation = ResultAggregator.aggregate_campaign(campaign)

    print("\nAGGREGATION SUMMARY")
    print("-" * 70)
    print(aggregation["summary"])

    if aggregation["aggregation_errors"]:
        for error in aggregation["aggregation_errors"]:
            print("ERROR:", error)

        raise RuntimeError("Aggregation rejected one or more experiments.")

    if aggregation["summary"]["group_count"] != 12:
        raise RuntimeError("Expected exactly 12 algorithm/problem groups.")

    if aggregation["summary"]["successful_trials"] != 120:
        raise RuntimeError("Expected exactly 120 successful trials.")

    print("\nDESCRIPTIVE RESULTS")
    print("=" * 110)

    header = (
        f"{'Algorithm':<12}"
        f"{'Problem':<30}"
        f"{'Mean':>18}"
        f"{'Std':>16}"
        f"{'Median':>18}"
        f"{'Best':>18}"
    )

    print(header)
    print("-" * 110)

    for record in aggregation["records"]:
        algorithm = record["algorithm"]["name"]
        problem = record["problem"]["name"]

        print(
            f"{algorithm:<12}"
            f"{problem:<30}"
            f"{record['mean_fitness']:>18.6f}"
            f"{record['standard_deviation_fitness']:>16.6f}"
            f"{record['median_fitness']:>18.6f}"
            f"{record['best_fitness']:>18.6f}"
        )

    print("=" * 110)
    print("DESCRIPTIVE ANALYSIS PASSED")


if __name__ == "__main__":
    main()

