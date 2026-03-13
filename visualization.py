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


# --- ML / RCF / Distribution Visualization ---


def plot_overrun_histograms(
    cost_overruns: np.ndarray,
    schedule_overruns: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """Plot cost and schedule overrun histograms side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    sns.histplot(cost_overruns * 100, bins=25, kde=True, color="steelblue", ax=ax1)
    ax1.set_xlabel("Cost Overrun (%)", fontsize=14)
    ax1.set_ylabel("Count", fontsize=14)
    ax1.set_title("Cost Overrun Distribution", fontsize=16)
    ax1.axvline(x=0, color="red", linestyle="--", alpha=0.5)

    sns.histplot(schedule_overruns * 100, bins=25, kde=True, color="darkorange", ax=ax2)
    ax2.set_xlabel("Schedule Overrun (%)", fontsize=14)
    ax2.set_ylabel("Count", fontsize=14)
    ax2.set_title("Schedule Overrun Distribution", fontsize=16)
    ax2.axvline(x=0, color="red", linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_rcf_uplift_curves(
    rcf_results: dict,
    save_path: Optional[str] = None,
) -> None:
    """Plot RCF uplift-vs-risk curves for cost and schedule."""
    fig, ax = plt.subplots(figsize=(10, 7))

    for target, label, color in [
        ("cost", "Cost Uplift", "steelblue"),
        ("schedule", "Schedule Uplift", "darkorange"),
    ]:
        if target in rcf_results:
            curve_df = rcf_results[target]
            ax.plot(
                curve_df["required_uplift"] * 100,
                curve_df["acceptable_risk"] * 100,
                color=color,
                linewidth=2,
                label=label,
            )

    ax.set_xlabel("Required Uplift (%)", fontsize=14)
    ax.set_ylabel("Acceptable Risk Percentile (%)", fontsize=14)
    ax.set_title("Required Uplifts as Functions of Acceptable Risk", fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_prediction_vs_actual(
    actuals: np.ndarray,
    predictions: np.ndarray,
    target_name: str = "Overrun",
    save_path: Optional[str] = None,
) -> None:
    """Plot predicted vs actual overruns with correlation."""
    pearson = float(np.corrcoef(actuals, predictions)[0, 1])

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(actuals * 100, predictions * 100, alpha=0.6, s=40, color="steelblue")

    lims = [
        min(actuals.min(), predictions.min()) * 100 - 5,
        max(actuals.max(), predictions.max()) * 100 + 5,
    ]
    ax.plot(lims, lims, "r--", alpha=0.5, label="Perfect prediction")

    ax.set_xlabel(f"Actual {target_name} (%)", fontsize=14)
    ax.set_ylabel(f"Predicted {target_name} (%)", fontsize=14)
    ax.set_title(
        f"Predicted vs Actual {target_name}\n(Pearson r = {pearson:.3f})",
        fontsize=16,
    )
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_cost_schedule_clusters(
    cost_overruns: np.ndarray,
    schedule_overruns: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """Plot cost-schedule overrun clusters."""
    fig, ax = plt.subplots(figsize=(10, 8))

    scatter = ax.scatter(
        cost_overruns * 100,
        schedule_overruns * 100,
        c=labels,
        cmap="viridis",
        alpha=0.6,
        s=50,
    )
    ax.scatter(
        centroids[:, 0] * 100,
        centroids[:, 1] * 100,
        marker="x",
        s=200,
        linewidths=3,
        color="red",
        label="Centroids",
    )

    ax.set_xlabel("Cost Overrun (%)", fontsize=14)
    ax.set_ylabel("Schedule Overrun (%)", fontsize=14)
    ax.set_title("Joint Cost-Schedule Overrun Clustering", fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_distribution_fits(
    data: np.ndarray,
    fit_results: list,
    target_name: str = "Cost Overrun",
    save_path: Optional[str] = None,
) -> None:
    """Plot empirical data with fitted distribution overlays."""
    from scipy import stats as sp_stats

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.histplot(
        data * 100, bins=30, stat="density", alpha=0.4, color="gray",
        ax=ax, label="Empirical",
    )

    x_range = np.linspace(data.min() * 100, data.max() * 100, 200)
    colors = ["steelblue", "darkorange", "green", "purple"]

    for i, result in enumerate(fit_results[:4]):
        params = result.parameters
        color = colors[i % len(colors)]

        if result.distribution_name == "Normal":
            pdf = sp_stats.norm.pdf(x_range / 100, params["mu"], params["sigma"]) / 100
        elif result.distribution_name == "Birnbaum-Saunders":
            pdf = sp_stats.fatiguelife.pdf(
                x_range / 100, params["c"], params["loc"], params["scale"]
            ) / 100
        elif result.distribution_name == "Lognormal":
            pdf = sp_stats.lognorm.pdf(
                x_range / 100, params["s"], params["loc"], params["scale"]
            ) / 100
        elif result.distribution_name == "Exponential":
            pdf = sp_stats.expon.pdf(
                x_range / 100, params["loc"], params["scale"]
            ) / 100
        else:
            continue

        label = f"{result.distribution_name} (p={result.ks_pvalue:.3f})"
        ax.plot(x_range, pdf, color=color, linewidth=2, label=label)

    ax.set_xlabel(f"{target_name} (%)", fontsize=14)
    ax.set_ylabel("Density", fontsize=14)
    ax.set_title(f"Distribution Fitting: {target_name}", fontsize=16)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_sector_comparison(
    sector_stats: pd.DataFrame,
    save_path: Optional[str] = None,
) -> None:
    """Plot cross-sector comparison of overrun statistics."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    sectors = sector_stats["sector"]
    x = np.arange(len(sectors))
    width = 0.35

    ax1.bar(
        x - width / 2, sector_stats["mean_cost_overrun"] * 100, width,
        label="Cost", color="steelblue", alpha=0.8,
    )
    ax1.bar(
        x + width / 2, sector_stats["mean_schedule_overrun"] * 100, width,
        label="Schedule", color="darkorange", alpha=0.8,
    )
    ax1.set_xlabel("Sector", fontsize=12)
    ax1.set_ylabel("Mean Overrun (%)", fontsize=12)
    ax1.set_title("Mean Overruns by Sector", fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sectors, rotation=45, ha="right", fontsize=10)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis="y")

    ax2.bar(
        x - width / 2, sector_stats["pct_cost_overrun"] * 100, width,
        label="Cost", color="steelblue", alpha=0.8,
    )
    ax2.bar(
        x + width / 2, sector_stats["pct_schedule_overrun"] * 100, width,
        label="Schedule", color="darkorange", alpha=0.8,
    )
    ax2.set_xlabel("Sector", fontsize=12)
    ax2.set_ylabel("Projects with Overrun (%)", fontsize=12)
    ax2.set_title("Proportion of Projects with Overruns", fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sectors, rotation=45, ha="right", fontsize=10)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
