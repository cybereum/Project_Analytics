"""Visualization functions for project analytics."""

from typing import Any, Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

from config import ProjectConfig


def plot_distribution(
    data: list[float],
    xlabel: str,
    title: str,
    bins: int = 30,
    config: Optional[ProjectConfig] = None,
    save_path: Optional[str] = None,
) -> None:
    """Plot a distribution with histogram, KDE, and rug plot."""
    cfg = config or ProjectConfig()
    fig, ax = plt.subplots(figsize=(cfg.figure_width, cfg.figure_height))

    sns.histplot(data, bins=bins, kde=True, color="gray", ax=ax)
    sns.rugplot(data, color="gray", ax=ax)

    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel("Count", fontsize=16)
    ax.set_title(title, fontsize=18)
    ax.tick_params(labelsize=14)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_gantt_chart(
    df: pd.DataFrame,
    start_col: str = "Start_Date",
    end_col: str = "Finish_Date",
    y_col: str = "Name",
    color_col: str = "Durations",
    title: str = "Project Schedule",
) -> None:
    """Plot a Gantt chart using plotly."""
    import plotly.express as px

    df_sorted = df.sort_values(by=start_col, ascending=True)
    fig = px.timeline(
        df_sorted,
        x_start=start_col,
        x_end=end_col,
        y=y_col,
        color=color_col,
        title=title,
    )
    fig.update_yaxes(autorange="reversed")
    fig.show()


def plot_network_graph(
    graph: nx.DiGraph,
    layout: str = "spring",
    with_labels: bool = True,
    save_path: Optional[str] = None,
) -> None:
    """Draw the project network graph.

    Args:
        graph: NetworkX directed graph.
        layout: Layout algorithm ('spring', 'circular', 'shell', 'spectral').
        with_labels: Whether to show node labels.
        save_path: If provided, save figure to this path.
    """
    layout_funcs = {
        "spring": nx.spring_layout,
        "circular": nx.circular_layout,
        "shell": nx.shell_layout,
        "spectral": nx.spectral_layout,
    }

    layout_func = layout_funcs.get(layout, nx.spring_layout)
    pos = layout_func(graph)

    plt.figure(figsize=(12, 8))
    nx.draw(
        graph,
        pos,
        node_color="#A0CBE2",
        edge_color="#CEEEE7",
        width=2,
        with_labels=with_labels,
        node_size=300,
        font_size=8,
    )
    plt.title(f"Project Network Graph ({layout} layout)", fontsize=16)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_degree_rank(
    graph: nx.DiGraph, save_path: Optional[str] = None
) -> None:
    """Plot degree rank distribution on log-log scale."""
    degree_sequence = sorted([d for _, d in graph.degree()], reverse=True)

    plt.figure(figsize=(10, 7))
    plt.loglog(degree_sequence, "b-", marker="o", markersize=4)
    plt.title("Degree Rank Plot", fontsize=16)
    plt.ylabel("Degree", fontsize=14)
    plt.xlabel("Rank", fontsize=14)
    plt.tick_params(labelsize=12)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_outlier_boxplot(
    df: pd.DataFrame,
    column: str,
    title: Optional[str] = None,
) -> None:
    """Plot a boxplot for outlier detection."""
    plt.figure(figsize=(10, 4))
    sns.boxplot(x=df[column])
    plt.title(title or f"Boxplot: {column}", fontsize=16)
    plt.xlabel(column, fontsize=14)
    plt.tight_layout()
    plt.show()
