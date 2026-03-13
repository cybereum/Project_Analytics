"""Critical path and path analysis for project schedule graphs."""

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from config import ProjectConfig
from graph_builder import ProjectGraph


def find_all_paths_with_weights(
    project: ProjectGraph, config: ProjectConfig
) -> list[dict[str, Any]]:
    """Find all simple paths from start to end node with total weights.

    Returns a list of dicts with 'path' (node list) and 'weight' (total duration).
    """
    graph = project.graph
    paths_with_weights = []

    for path in nx.all_simple_paths(
        graph, source=config.start_node, target=config.end_node
    ):
        total_weight = _compute_path_weight(graph, path)
        paths_with_weights.append({"path": path, "weight": total_weight})

    return paths_with_weights


def _compute_path_weight(graph: nx.DiGraph, path: list[int]) -> float:
    """Compute the total weight of a path by summing edge weights."""
    total = 0.0
    for i in range(len(path) - 1):
        edge_data = graph.get_edge_data(path[i], path[i + 1])
        if edge_data and edge_data.get("weight") is not None:
            total += edge_data["weight"]
    return total


def get_critical_path(
    paths_with_weights: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return the path with the maximum total weight (critical path)."""
    if not paths_with_weights:
        return {"path": [], "weight": 0.0}
    return max(paths_with_weights, key=lambda p: p["weight"])


def cluster_paths(
    paths_with_weights: list[dict[str, Any]], n_clusters: int = 3
) -> np.ndarray:
    """Cluster paths by weight using K-Means.

    Returns cluster labels for each path.
    """
    if len(paths_with_weights) < n_clusters:
        return np.zeros(len(paths_with_weights), dtype=int)

    weights = np.array(
        [[p["weight"]] for p in paths_with_weights]
    )
    kmeans = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        max_iter=300,
        n_init=10,
        random_state=0,
    )
    return kmeans.fit_predict(weights)


def compute_path_centrality(
    df: pd.DataFrame,
    paths_with_weights: list[dict[str, Any]],
    project: ProjectGraph,
) -> pd.DataFrame:
    """Compute path centrality for each milestone.

    Path centrality = sum of weights of all paths passing through the node.
    """
    centrality_values = []

    for _, row in df.iterrows():
        node_id = row["Number"]
        total_weight = sum(
            p["weight"]
            for p in paths_with_weights
            if node_id in p["path"]
        )
        centrality_values.append(total_weight)

    df["Path_Centrality"] = centrality_values
    return df


def build_paths_dataframe(
    paths_with_weights: list[dict[str, Any]],
    project: ProjectGraph,
) -> pd.DataFrame:
    """Build a DataFrame summarizing all paths with their weights and details."""
    records = []
    for i, pw in enumerate(paths_with_weights, 1):
        path_names = [
            project.node_names.get(n, str(n)) for n in pw["path"]
        ]
        records.append(
            {
                "path_no": i,
                "real_length": pw["weight"],
                "linear_length": len(pw["path"]),
                "path_nodes": pw["path"],
                "path_names": path_names,
            }
        )
    return pd.DataFrame(records)
