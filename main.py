"""Main orchestrator for Project Analytics pipeline.

This module ties together XML parsing, graph construction, network analytics,
path analysis, risk modeling, ML overrun prediction, reference class
forecasting, blockchain hashing, and data export.

Usage:
    python main.py                          # Use default config
    python main.py --xml FEED-Sch_v4.xml    # Specify XML file
    python main.py --start 215 --end 3      # Specify start/end nodes
    python main.py --ml                     # Run ML overrun prediction pipeline
    python main.py --ml --sector oil_and_gas # ML on a specific sector
"""

import argparse
import logging
import sys

from config import ProjectConfig
from xml_parser import ScheduleParser
from graph_builder import build_project_graph, build_project_dataframe
from analytics import (
    compute_network_properties,
    compute_sorted_degree_centrality,
    compute_pagerank,
    populate_centrality_metrics,
)
from path_analysis import (
    find_all_paths_with_weights,
    get_critical_path,
    cluster_paths,
    compute_path_centrality,
    build_paths_dataframe,
)
from risk_analysis import (
    extract_outlier_dataframe,
    compute_path_outliers,
    monte_carlo_path_analysis,
)
from blockchain import ProjectBlockchain
from exporters import (
    export_schedule_csv,
    export_to_excel,
    export_degree_centrality_json,
    export_pagerank,
    export_path_weights,
    export_hashes,
    export_ml_results,
    export_rcf_results,
    export_distribution_fits,
    export_sector_dataset,
    export_model_comparison,
)
from visualization import (
    plot_distribution,
    plot_gantt_chart,
    plot_network_graph,
    plot_degree_rank,
    plot_outlier_boxplot,
    plot_overrun_histograms,
    plot_rcf_uplift_curves,
    plot_prediction_vs_actual,
    plot_cost_schedule_clusters,
    plot_distribution_fits,
    plot_sector_comparison,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project Schedule Analytics")
    parser.add_argument("--xml", default="FEED-Sch_v4.xml", help="XML schedule file")
    parser.add_argument("--start", type=int, default=215, help="Start node UID")
    parser.add_argument("--end", type=int, default=3, help="End node UID")
    parser.add_argument("--output", default="output", help="Output directory")
    parser.add_argument(
        "--no-plots", action="store_true", help="Skip visualization plots"
    )
    parser.add_argument(
        "--monte-carlo",
        type=int,
        default=0,
        help="Number of Monte Carlo simulations (0 to skip)",
    )
    parser.add_argument(
        "--ml", action="store_true",
        help="Run ML overrun prediction pipeline",
    )
    parser.add_argument(
        "--sector",
        default=None,
        help="Sector for ML pipeline (e.g., oil_and_gas, infrastructure, it_software)",
    )
    parser.add_argument(
        "--all-sectors", action="store_true",
        help="Run ML pipeline across all available sectors",
    )
    return parser.parse_args()


def run_pipeline(config: ProjectConfig, show_plots: bool = True, monte_carlo_sims: int = 0) -> None:
    """Execute the full analytics pipeline."""
    config.ensure_output_dir()

    # Step 1: Parse XML schedule
    logger.info("Parsing XML schedule: %s", config.xml_file)
    parser = ScheduleParser(config)
    parser.load()
    tasks = parser.parse_tasks()
    logger.info("Parsed %d tasks", len(tasks))

    schedule_df = parser.extract_schedule_dataframe(tasks)
    export_schedule_csv(schedule_df, config)
    logger.info("Schedule CSV exported")

    # Step 2: Build project graph
    logger.info("Building project graph")
    project = build_project_graph(tasks, config)
    logger.info(
        "Graph: %d nodes, %d edges", project.num_nodes, project.num_edges
    )

    # Step 3: Build project DataFrame
    proj_df = build_project_dataframe(project)

    # Step 4: Compute network properties
    logger.info("Computing network properties")
    properties = compute_network_properties(project.graph)
    for prop_name, prop_value in properties.items():
        logger.info("  %s: %s", prop_name, prop_value)

    # Step 5: Compute centrality metrics
    logger.info("Computing centrality metrics")
    proj_df = populate_centrality_metrics(proj_df, project, config.pagerank_alpha)

    # Export centrality data
    sorted_dcent = compute_sorted_degree_centrality(project.graph)
    export_degree_centrality_json(sorted_dcent, config)

    pagerank = compute_pagerank(project.graph, config.pagerank_alpha)
    export_pagerank(pagerank, project, config)
    logger.info("Centrality metrics exported")

    # Step 6: Path analysis
    logger.info("Running path analysis")
    paths = find_all_paths_with_weights(project, config)
    logger.info("Found %d paths", len(paths))

    if paths:
        critical = get_critical_path(paths)
        logger.info("Critical path weight: %.1f", critical["weight"])

        cluster_labels = cluster_paths(paths, config.kmeans_clusters)
        logger.info("Path clusters computed (k=%d)", config.kmeans_clusters)

        proj_df = compute_path_centrality(proj_df, paths, project)
        paths_df = build_paths_dataframe(paths, project)
        paths_df = compute_path_outliers(paths_df, config.outlier_z_threshold)

        export_path_weights(paths, project, config)
        logger.info("Path analysis exported")

    # Step 7: Outlier detection
    logger.info("Detecting outliers")
    for column in ["Durations", "Degree_Centrality", "Page_Rank"]:
        if column in proj_df.columns:
            outliers = extract_outlier_dataframe(
                proj_df, column, config.iqr_multiplier
            )
            if not outliers.empty:
                logger.info("  %s outliers: %d", column, len(outliers))

    # Step 8: Monte Carlo risk analysis
    if monte_carlo_sims > 0 and paths:
        logger.info(
            "Running Monte Carlo analysis (%d simulations)", monte_carlo_sims
        )
        mc_results = monte_carlo_path_analysis(
            paths, project.node_durations, monte_carlo_sims
        )
        logger.info("Monte Carlo analysis complete")
        mc_output = config.output_dir + "/monte_carlo_results.csv"
        mc_results.to_csv(mc_output, index=False)
        logger.info("Monte Carlo results saved to %s", mc_output)

    # Step 9: Blockchain hashing
    logger.info("Building milestone blockchain")
    blockchain = ProjectBlockchain()
    blockchain.build_from_graph(
        project.graph,
        project.node_names,
        config.start_node,
        output_dir=config.output_dir,
    )
    export_hashes(blockchain.milestone_hashes, project, config)
    logger.info("Blockchain: %d milestones hashed", len(blockchain.milestone_hashes))

    # Step 10: Export final DataFrame
    export_to_excel(proj_df, config)
    logger.info("Project data exported to Excel")

    # Step 11: Visualizations
    if show_plots:
        logger.info("Generating visualizations")

        durations = proj_df["Durations"].tolist()
        plot_distribution(
            durations,
            xlabel="Duration (days)",
            title="Activity Duration Distribution",
            config=config,
        )

        if paths:
            path_weights = [p["weight"] for p in paths]
            plot_distribution(
                path_weights,
                xlabel="Duration (days)",
                title="Path Duration Distribution",
                bins=50,
                config=config,
            )

        plot_network_graph(project.graph, layout="spring")
        plot_degree_rank(project.graph)

        for column in ["Durations", "Degree_Centrality", "Page_Rank"]:
            if column in proj_df.columns:
                plot_outlier_boxplot(proj_df, column)

        if "Start_Date" in proj_df.columns and "Finish_Date" in proj_df.columns:
            plot_gantt_chart(proj_df)

    logger.info("Pipeline complete")


def run_ml_pipeline(
    config: ProjectConfig,
    sector_name: str = "oil_and_gas",
    show_plots: bool = True,
) -> None:
    """Execute the ML overrun prediction pipeline.

    Generates sector dataset, fits distributions, trains ML models,
    computes RCF uplifts, and compares ML vs RCF accuracy.
    """
    from data.datasets import (
        generate_sector_dataset,
        get_feature_columns,
        get_target_columns,
        SECTOR_CONFIGS,
    )
    from models.overrun_predictor import OverrunPredictor, ModelConfig
    from models.rcf import ReferenceClassForecaster
    from models.distribution_fitting import (
        DistributionFitter,
        cluster_cost_schedule_overruns,
    )

    config.ensure_output_dir()

    # Step 1: Generate or load sector dataset
    logger.info("Generating %s dataset", sector_name)
    df = generate_sector_dataset(sector_name)
    export_sector_dataset(df, sector_name, config)
    logger.info("Dataset: %d projects, %d features", len(df), len(get_feature_columns()))

    feature_cols = get_feature_columns()
    targets = get_target_columns()

    # Step 2: Fit distributions to overrun data
    logger.info("Fitting distributions to cost overrun data")
    cost_fitter = DistributionFitter()
    cost_fits = cost_fitter.fit(df[targets["cost"]].dropna().values)
    best_cost_fit = cost_fitter.get_best_fit()
    logger.info("Best cost fit: %s (p=%.4f)", best_cost_fit.distribution_name, best_cost_fit.ks_pvalue)

    logger.info("Fitting distributions to schedule overrun data")
    sched_fitter = DistributionFitter()
    sched_fits = sched_fitter.fit(df[targets["schedule"]].dropna().values)
    best_sched_fit = sched_fitter.get_best_fit()
    logger.info("Best schedule fit: %s (p=%.4f)", best_sched_fit.distribution_name, best_sched_fit.ks_pvalue)

    export_distribution_fits(cost_fitter.get_comparison_table(), config)

    # Step 3: Reference Class Forecasting
    logger.info("Computing Reference Class Forecasting uplifts")
    rcf = ReferenceClassForecaster()
    rcf_results = rcf.fit(df, targets["cost"], targets["schedule"])
    export_rcf_results(rcf.get_results_summary(), config)

    for target_name, result in rcf_results.items():
        logger.info(
            "  %s RCF: mean=%.1f%%, P50=%.1f%%, P25=%.1f%%",
            target_name,
            result.mean_overrun * 100,
            result.uplift_p50 * 100,
            result.uplift_p25 * 100,
        )

    # Step 4: Train ML models
    logger.info("Training ML overrun prediction models")
    ml_config = ModelConfig(
        hidden_layers=config.ml_hidden_layers,
        activation=config.ml_activation,
        alpha=config.ml_alpha,
        max_iter=config.ml_max_iter,
        cv_folds=config.ml_cv_folds,
        test_size=config.ml_test_size,
        random_state=config.ml_random_state,
    )
    predictor = OverrunPredictor(ml_config)
    ml_results = predictor.fit(df, feature_cols, targets["cost"], targets["schedule"])
    predictor.save(config.output_dir)
    export_ml_results(predictor.get_results_summary(), config)

    for target_name, result in ml_results.items():
        logger.info(
            "  %s ML: MSE_train=%.4f, MSE_test=%.4f, R2_test=%.4f",
            target_name, result.mse_train, result.mse_test, result.r2_test,
        )

    # Step 5: Compare ML vs RCF
    logger.info("Comparing ML vs RCF accuracy")
    for target_name in ["cost", "schedule"]:
        if target_name in ml_results and target_name in rcf_results:
            comparison = rcf.compare_with_ml(
                ml_results[target_name].predictions_test,
                ml_results[target_name].actuals_test,
                target_name,
            )
            logger.info("  %s accuracy comparison:\n%s", target_name, comparison.to_string(index=False))

    # Step 6: Cluster analysis
    logger.info("Running cost-schedule overrun clustering")
    cluster_result = cluster_cost_schedule_overruns(df, targets["cost"], targets["schedule"])
    logger.info("Cluster stats:\n%s", cluster_result["cluster_stats"].to_string(index=False))

    # Step 7: Visualizations
    if show_plots:
        logger.info("Generating ML pipeline visualizations")

        cost_data = df[targets["cost"]].dropna().values
        sched_data = df[targets["schedule"]].dropna().values
        plot_overrun_histograms(cost_data, sched_data)

        plot_distribution_fits(cost_data, cost_fits, "Cost Overrun")
        plot_distribution_fits(sched_data, sched_fits, "Schedule Overrun")

        rcf_curves = {}
        for target_name in ["cost", "schedule"]:
            rcf_curves[target_name] = rcf.compute_uplift_curve(target_name)
        plot_rcf_uplift_curves(rcf_curves)

        for target_name, result in ml_results.items():
            plot_prediction_vs_actual(
                result.actuals_test,
                result.predictions_test,
                f"{target_name.title()} Overrun",
            )

        plot_cost_schedule_clusters(
            cost_data, sched_data,
            cluster_result["labels"],
            cluster_result["centroids"],
        )

    logger.info("ML pipeline complete for sector: %s", sector_name)


def run_all_sectors_pipeline(
    config: ProjectConfig,
    show_plots: bool = True,
) -> None:
    """Run ML pipeline across all sectors and produce comparison."""
    import pandas as pd
    from data.datasets import SECTOR_CONFIGS, generate_sector_dataset

    sector_stats = []
    for sector_name, sector_cfg in SECTOR_CONFIGS.items():
        logger.info("=" * 60)
        logger.info("Processing sector: %s", sector_cfg.display_name)
        logger.info("=" * 60)

        run_ml_pipeline(config, sector_name, show_plots=False)

        df = generate_sector_dataset(sector_name)
        sector_stats.append({
            "sector": sector_cfg.display_name,
            "sample_size": len(df),
            "mean_cost_overrun": df["cost_overrun_pct"].mean(),
            "mean_schedule_overrun": df["schedule_overrun_pct"].mean(),
            "pct_cost_overrun": (df["cost_overrun_pct"] > 0).mean(),
            "pct_schedule_overrun": (df["schedule_overrun_pct"] > 0).mean(),
        })

    stats_df = pd.DataFrame(sector_stats)
    stats_path = config.output_dir + "/sector_comparison.csv"
    stats_df.to_csv(stats_path, index=False)
    logger.info("Sector comparison saved to %s", stats_path)

    if show_plots:
        plot_sector_comparison(stats_df)

    logger.info("All-sectors pipeline complete")


def main():
    args = parse_args()

    config = ProjectConfig(
        xml_file=args.xml,
        start_node=args.start,
        end_node=args.end,
        output_dir=args.output,
    )

    if args.ml or args.sector or args.all_sectors:
        if args.all_sectors:
            run_all_sectors_pipeline(config, show_plots=not args.no_plots)
        else:
            sector = args.sector or "oil_and_gas"
            run_ml_pipeline(config, sector, show_plots=not args.no_plots)
    else:
        run_pipeline(
            config,
            show_plots=not args.no_plots,
            monte_carlo_sims=args.monte_carlo,
        )


if __name__ == "__main__":
    main()
