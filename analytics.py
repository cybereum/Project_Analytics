"""Network analytics and centrality metrics for project graphs."""

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from graph_builder import ProjectGraph


def compute_clustering_coefficients(graph: nx.DiGraph) -> dict[int, float]:
    """Compute local clustering coefficients for all nodes."""
    return nx.clustering(graph)


def compute_degree_centrality(graph: nx.DiGraph) -> dict[int, float]:
    """Compute degree centrality for all nodes."""
    return nx.algorithms.degree_centrality(graph)


def compute_closeness_centrality(graph: nx.DiGraph) -> dict[int, float]:
    """Compute closeness centrality for all nodes."""
    return nx.closeness_centrality(graph)


def compute_eigenvector_centrality(graph: nx.DiGraph) -> dict[int, float]:
    """Compute eigenvector centrality for all nodes."""
    return nx.eigenvector_centrality(graph)


def compute_betweenness_centrality(graph: nx.DiGraph) -> dict[int, float]:
    """Compute edge betweenness centrality for all nodes."""
    return nx.edge_betweenness_centrality(graph)


def compute_pagerank(graph: nx.DiGraph, alpha: float = 0.9) -> dict[int, float]:
    """Compute PageRank for all nodes."""
    return nx.pagerank(graph, alpha=alpha)


def compute_network_properties(graph: nx.DiGraph) -> dict[str, Any]:
    """Compute various network-level properties."""
    properties = {
        "transitivity": nx.transitivity(graph),
        "is_strongly_connected": nx.is_strongly_connected(graph),
        "is_weakly_connected": nx.is_weakly_connected(graph),
        "is_dag": nx.is_directed_acyclic_graph(graph),
        "density": nx.density(graph),
        "node_connectivity": nx.node_connectivity(graph),
        "edge_connectivity": nx.edge_connectivity(graph),
    }

    if properties["is_weakly_connected"]:
        try:
            properties["avg_shortest_path"] = nx.average_shortest_path_length(
                graph
            )
        except nx.NetworkXError:
            properties["avg_shortest_path"] = None

    properties["avg_degree_connectivity"] = nx.average_degree_connectivity(
        graph
    )

    return properties


def populate_centrality_metrics(
    df: pd.DataFrame, project: ProjectGraph, alpha: float = 0.9
) -> pd.DataFrame:
    """Add all centrality metrics as columns to the project DataFrame.

    Args:
        df: DataFrame with a 'Number' column matching node IDs.
        project: The ProjectGraph containing the NetworkX graph.
        alpha: PageRank damping factor.

    Returns:
        DataFrame with added centrality columns.
    """
    graph = project.graph
    node_numbers = df["Number"].values

    # Compute all metrics
    metrics = {
        "Clustering_Coefficient": compute_clustering_coefficients(graph),
        "Degree_Centrality": compute_degree_centrality(graph),
        "Closeness_Centrality": compute_closeness_centrality(graph),
        "Eigenvector_Centrality": compute_eigenvector_centrality(graph),
        "Page_Rank": compute_pagerank(graph, alpha),
    }

    # Map metrics to DataFrame rows
    for col_name, metric_dict in metrics.items():
        df[col_name] = [metric_dict.get(n, 0.0) for n in node_numbers]

    return df


def compute_sorted_degree_centrality(
    graph: nx.DiGraph,
) -> dict[int, float]:
    """Return degree centrality sorted by value (descending)."""
    dcent = compute_degree_centrality(graph)
    return dict(sorted(dcent.items(), key=lambda x: x[1], reverse=True))
