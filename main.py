"""Main orchestrator for Project Analytics pipeline.

This module ties together XML parsing, graph construction, network analytics,
path analysis, risk modeling, blockchain hashing, and data export.

Usage:
    python main.py                          # Use default config
    python main.py --xml FEED-Sch_v4.xml    # Specify XML file
    python main.py --start 215 --end 3      # Specify start/end nodes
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
)
from visualization import (
    plot_distribution,
    plot_gantt_chart,
    plot_network_graph,
    plot_degree_rank,
    plot_outlier_boxplot,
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


def main():
    args = parse_args()

    config = ProjectConfig(
        xml_file=args.xml,
        start_node=args.start,
        end_node=args.end,
        output_dir=args.output,
    )

    run_pipeline(
        config,
        show_plots=not args.no_plots,
        monte_carlo_sims=args.monte_carlo,
    )


if __name__ == "__main__":
    main()
