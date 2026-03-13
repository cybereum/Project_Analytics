"""Data export utilities for project analytics results."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from config import ProjectConfig
from graph_builder import ProjectGraph


def export_schedule_csv(df: pd.DataFrame, config: ProjectConfig) -> str:
    """Export schedule DataFrame to CSV.

    Returns the output file path.
    """
    config.ensure_output_dir()
    output_path = config.schedule_csv_path
    df.to_csv(output_path, index=False)
    return output_path


def export_to_excel(df: pd.DataFrame, config: ProjectConfig) -> str:
    """Export project DataFrame to Excel.

    Returns the output file path.
    """
    config.ensure_output_dir()
    output_path = config.excel_path
    df.to_excel(output_path, index=False)
    return output_path


def export_degree_centrality_json(
    centrality: dict[int, float], config: ProjectConfig
) -> str:
    """Export degree centrality to JSON file.

    Returns the output file path.
    """
    config.ensure_output_dir()
    output_path = config.degree_centrality_path
    data = {"Degree_Centrality": centrality}
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    return output_path


def export_pagerank(
    pagerank: dict[int, float],
    project: ProjectGraph,
    config: ProjectConfig,
) -> str:
    """Export PageRank results to text file.

    Returns the output file path.
    """
    config.ensure_output_dir()
    output_path = config.pagerank_path
    sorted_pr = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)

    with open(output_path, "w") as f:
        for node_id, rank in sorted_pr:
            name = project.node_names.get(node_id, "")
            f.write(f"id-{node_id}, {name}, PageRank: {rank}\n")

    return output_path


def export_path_weights(
    paths_with_weights: list[dict[str, Any]],
    project: ProjectGraph,
    config: ProjectConfig,
) -> str:
    """Export path weights and details to text file.

    Returns the output file path.
    """
    config.ensure_output_dir()
    output_path = config.path_weights_path

    # Sort paths by weight descending
    sorted_paths = sorted(
        paths_with_weights, key=lambda p: p["weight"], reverse=True
    )

    with open(output_path, "w") as f:
        for pw in sorted_paths:
            weight = pw["weight"]
            path = pw["path"]

            f.write(f"Path length - {weight} days\n")
            f.write(f"Path-chain ids: {path}\n")

            for node_id in path:
                name = project.node_names.get(node_id, "")
                duration = project.node_durations.get(node_id, 0)
                f.write(f"  id-{node_id}, Name-{name}, Duration-{duration}\n")

            f.write("\n")

    return output_path


def export_hashes(
    milestone_hashes: dict[int, str],
    project: ProjectGraph,
    config: ProjectConfig,
) -> str:
    """Export milestone hashes to text file.

    Returns the output file path.
    """
    config.ensure_output_dir()
    output_path = config.hashes_path

    with open(output_path, "w") as f:
        for uid in sorted(milestone_hashes.keys()):
            name = project.node_names.get(uid, "")
            hash_val = milestone_hashes[uid]
            f.write(f"hash-{uid} {name} {hash_val}\n")

    return output_path


# --- ML / RCF / Dataset export functions ---


def export_ml_results(
    results_summary: dict[str, Any],
    config: ProjectConfig,
) -> str:
    """Export ML model results summary to JSON.

    Returns the output file path.
    """
    import os

    config.ensure_output_dir()
    output_path = os.path.join(config.output_dir, "ml_results.json")

    with open(output_path, "w") as f:
        json.dump(results_summary, f, indent=2)

    return output_path


def export_rcf_results(
    rcf_summary: dict[str, Any],
    config: ProjectConfig,
) -> str:
    """Export RCF results summary to JSON.

    Returns the output file path.
    """
    import os

    config.ensure_output_dir()
    output_path = os.path.join(config.output_dir, "rcf_results.json")

    with open(output_path, "w") as f:
        json.dump(rcf_summary, f, indent=2)

    return output_path


def export_distribution_fits(
    comparison_table: pd.DataFrame,
    config: ProjectConfig,
) -> str:
    """Export distribution fitting comparison table to CSV.

    Returns the output file path.
    """
    import os

    config.ensure_output_dir()
    output_path = os.path.join(config.output_dir, "distribution_fits.csv")
    comparison_table.to_csv(output_path, index=False)
    return output_path


def export_sector_dataset(
    df: pd.DataFrame,
    sector_name: str,
    config: ProjectConfig,
) -> str:
    """Export a sector dataset to CSV.

    Returns the output file path.
    """
    import os

    datasets_dir = config.datasets_dir
    os.makedirs(datasets_dir, exist_ok=True)
    output_path = os.path.join(datasets_dir, f"{sector_name}.csv")
    df.to_csv(output_path, index=False)
    return output_path


def export_model_comparison(
    comparison_df: pd.DataFrame,
    config: ProjectConfig,
) -> str:
    """Export ML architecture comparison table to CSV.

    Returns the output file path.
    """
    import os

    config.ensure_output_dir()
    output_path = os.path.join(config.output_dir, "model_comparison.csv")
    comparison_df.to_csv(output_path, index=False)
    return output_path
