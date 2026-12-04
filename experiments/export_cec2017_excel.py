"""Generate the full Excel analysis report for the main CEC2017 campaign."""

from pathlib import Path

from mha.analysis import AnalysisEngine
from mha.aggregation import ResultAggregator
from mha.comparison import ComparisonBuilder
from mha.excel_exporter import ExcelExporter
from mha.reporting import ConvergenceAnalyzer
from mha.statistics import StatisticalAnalyzer


CAMPAIGN_ID = "cec2017_four_algorithms_main_20261204"


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    results_dir = project_root / "results"
    output_path = (
        results_dir
        / "reports"
        / f"{CAMPAIGN_ID}_analysis.xlsx"
    )

    print("\nCEC2017 EXCEL REPORT GENERATION")
    print("=" * 72)
    print(f"Campaign: {CAMPAIGN_ID}")

    # 1. Load and validate the source campaign.
    engine = AnalysisEngine(root_dir=results_dir)
    campaign = engine.load_campaign(CAMPAIGN_ID)
    campaign_summary = campaign["summary"]

    print("\nCAMPAIGN SUMMARY")
    print("-" * 72)
    print(campaign_summary)

    if campaign["discovery_errors"]:
        raise RuntimeError(
            f"Campaign discovery errors: {campaign['discovery_errors']}"
        )

    if campaign_summary["experiment_count"] != 12:
        raise RuntimeError("Expected exactly 12 campaign experiments.")

    if campaign_summary["complete_experiments"] != 12:
        raise RuntimeError("Expected all 12 experiments to pass audit.")

    if campaign_summary["loaded_trials"] != 120:
        raise RuntimeError("Expected exactly 120 loaded trials.")

    if campaign_summary["load_errors"] != 0:
        raise RuntimeError("Campaign contains experiment or trial load errors.")

    # 2. Aggregate descriptive statistics.
    aggregation = ResultAggregator.aggregate_campaign(campaign)

    print("\nAGGREGATION SUMMARY")
    print("-" * 72)
    print(aggregation["summary"])

    if aggregation["aggregation_errors"]:
        raise RuntimeError(
            f"Aggregation errors: {aggregation['aggregation_errors']}"
        )

    if aggregation["summary"]["group_count"] != 12:
        raise RuntimeError("Expected 12 algorithm/problem groups.")

    if aggregation["summary"]["successful_trials"] != 120:
        raise RuntimeError("Expected exactly 120 successful trials.")

    # 3. Build mean and median comparison matrices and statistical analyses.
    comparisons = {}
    statistical_results = {}

    for label, statistic in (
        ("mean", "mean_fitness"),
        ("median", "median_fitness"),
    ):
        comparison = ComparisonBuilder.build(
            aggregation,
            statistic=statistic,
        )

        summary = comparison["summary"]
        print(f"\n{label.upper()} COMPARISON SUMMARY")
        print("-" * 72)
        print(summary)

        if summary["algorithm_count"] != 4:
            raise RuntimeError(
                f"{label} comparison: expected exactly 4 algorithms."
            )

        if summary["complete_problem_count"] != 3:
            raise RuntimeError(
                f"{label} comparison: expected exactly 3 complete problems."
            )

        prepared = StatisticalAnalyzer.prepare(comparison)
        statistics = StatisticalAnalyzer.analyze(
            prepared,
            alpha=0.05,
            run_wilcoxon=True,
            run_nemenyi=True,
            require_significant_friedman=True,
        )

        comparisons[label] = comparison
        statistical_results[label] = statistics

    # 4. Analyze FE-based convergence from the same audited campaign data.
    convergence = ConvergenceAnalyzer.analyze_campaign(campaign)

    print("\nCONVERGENCE SUMMARY")
    print("-" * 72)
    print(convergence["summary"])

    if convergence["summary"]["group_count"] != 12:
        print(
            "WARNING: Convergence analysis did not produce 12 groups. "
            "See the Convergence sheets and exclusions in the report."
        )

    if convergence["summary"]["included_trial_count"] != 120:
        print(
            "WARNING: Not all 120 trials contributed convergence curves. "
            "See the Convergence sheets for included trials."
        )

    # 5. Export the already-computed outputs; no analysis is repeated here.
    report_path = ExcelExporter.export(
        output_path=output_path,
        campaign=campaign,
        aggregation=aggregation,
        mean_comparison=comparisons["mean"],
        median_comparison=comparisons["median"],
        mean_statistics=statistical_results["mean"],
        median_statistics=statistical_results["median"],
        convergence=convergence,
    )

    print("\nEXCEL REPORT CREATED")
    print("-" * 72)
    print(report_path)
    print(f"File size: {report_path.stat().st_size:,} bytes")
    print("\nCEC2017 EXCEL REPORT GENERATION PASSED")


if __name__ == "__main__":
    main()
