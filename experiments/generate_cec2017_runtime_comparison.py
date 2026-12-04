"""Generate Runtime Comparison for the main CEC2017 campaign."""

from mha.analysis_runs import AnalysisRunRunner


CAMPAIGN_ID = "cec2017_four_algorithms_main_20261204"
RUN_ID = "cec2017_runtime_comparison_v2_20261204"


def main() -> None:
    runner = AnalysisRunRunner(root_dir="results")

    result = runner.run_campaign(
        campaign_id=CAMPAIGN_ID,
        run_id=RUN_ID,
        formats=("svg", "png"),
        dpi=300,
        include_average_rank=True,
        statistic="mean_fitness",
    )

    manifest = result["manifest"]
    runtime_summary = manifest["summary"].get(
        "runtime_comparison", {}
    )

    print("\nRUNTIME COMPARISON SUMMARY")
    print("-" * 60)
    print("Status:", runtime_summary.get("status", "not_available"))
    print("Run ID:", result["run_id"])
    print("Summary:", runtime_summary)

    print("\nGenerated runtime comparison files:")
    for item in manifest["artifacts"].get(
        "runtime_comparison_plots", []
    ):
        print(item["path"])

    print("\nAnalysis directory:")
    print(result["run_dir"])


if __name__ == "__main__":
    main()
