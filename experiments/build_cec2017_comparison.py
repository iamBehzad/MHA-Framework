
from pathlib import Path

from mha.analysis import AnalysisEngine
from mha.aggregation import ResultAggregator
from mha.comparison import ComparisonBuilder
from mha.statistics import StatisticalAnalyzer


CAMPAIGN_ID = "cec2017_four_algorithms_main_20261204"


def main():
    project_root = Path(__file__).resolve().parents[1]

    engine = AnalysisEngine(
        root_dir=project_root / "results"
    )

    campaign = engine.load_campaign(CAMPAIGN_ID)

    aggregation = ResultAggregator.aggregate_campaign(campaign)

    if aggregation["aggregation_errors"]:
        raise RuntimeError(
            f"Aggregation errors: {aggregation['aggregation_errors']}"
        )

    comparison = ComparisonBuilder.build(
        aggregation,
        statistic="mean_fitness",
    )

    print("\nCOMPARISON SUMMARY")
    print("-" * 75)
    print(comparison["summary"])

    if comparison["summary"]["complete_problem_count"] != 3:
        raise RuntimeError(
            "Expected exactly 3 complete statistical problems."
        )

    prepared = StatisticalAnalyzer.prepare(comparison)

    print("\nALGORITHM IDS")
    print(prepared["algorithm_ids"])

    print("\nPROBLEM IDS")
    print(prepared["problem_ids"])

    print("\nFITNESS MATRIX")
    print("Rows = Problems | Columns = Algorithms")
    print(prepared["algorithm_ids"])

    for problem_id, row in zip(
        prepared["problem_ids"],
        prepared["fitness_matrix"],
    ):
        print(problem_id, row)

    print("\nRANK MATRIX")
    print("Rows = Problems | Columns = Algorithms")
    print(prepared["algorithm_ids"])

    for problem_id, row in zip(
        prepared["problem_ids"],
        prepared["rank_matrix"],
    ):
        print(problem_id, row)

    print("\nPREPARATION SUMMARY")
    print(prepared["summary"])

    if prepared["summary"]["algorithm_count"] != 4:
        raise RuntimeError("Expected 4 algorithms.")

    if prepared["summary"]["complete_problem_count"] != 3:
        raise RuntimeError("Expected 3 complete problems.")

    # Statistical analysis
    results = StatisticalAnalyzer.analyze(
        prepared,
        alpha=0.05,
        run_wilcoxon=True,
        run_nemenyi=True,
        require_significant_friedman=True,
    )

    print("\nFRIEDMAN TEST")
    print("-" * 75)
    print(results["friedman"])

    print("\nWILCOXON SIGNED-RANK TEST + HOLM")
    print("-" * 75)
    print(results["wilcoxon"])

    print("\nNEMENYI POST-HOC TEST")
    print("-" * 75)
    print(results["nemenyi"])

    print("\nCRITICAL DIFFERENCE DIAGRAM DATA")
    print("-" * 75)
    print(results["critical_difference_diagram"])

    print("\nPAIRWISE WIN / TIE / LOSS")
    print("-" * 75)
    print(results["pairwise_win_tie_loss"])

    print("\nSTATISTICAL ANALYSIS FINISHED")


    print("\nCOMPARISON MATRIX PREPARATION PASSED")


if __name__ == "__main__":
    main()
