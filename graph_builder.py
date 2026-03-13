"""Build and manage NetworkX directed graphs from parsed project tasks."""

from dataclasses import dataclass, field
from typing import Optional

import networkx as nx
import numpy as np
import pandas as pd

from config import ProjectConfig
from xml_parser import TaskData


@dataclass
class ProjectGraph:
    """Encapsulates the project schedule graph and its metadata matrices."""

    graph: nx.DiGraph = field(default_factory=nx.DiGraph)
    node_names: dict[int, str] = field(default_factory=dict)
    node_durations: dict[int, int] = field(default_factory=dict)
    node_start_dates: dict[int, str] = field(default_factory=dict)
    node_end_dates: dict[int, str] = field(default_factory=dict)
    node_hashes: dict[int, str] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def num_edges(self) -> int:
        return self.graph.number_of_edges()


def build_project_graph(
    tasks: list[TaskData], config: ProjectConfig
) -> ProjectGraph:
    """Build a directed graph from parsed task data.

    Creates nodes for each task and directed edges from predecessors
    to successors, weighted by predecessor duration.
    """
    project = ProjectGraph()

    # Add all task nodes and metadata
    for task in tasks:
        project.graph.add_node(task.uid)
        project.node_names[task.uid] = task.name
        project.node_durations[task.uid] = task.duration
        project.node_start_dates[task.uid] = task.start_date
        project.node_end_dates[task.uid] = task.end_date

    # Add edges from predecessors
    for task in tasks:
        for pred in task.predecessors:
            pred_uid = pred["uid"]
            weight = pred["duration"]
            project.graph.add_edge(pred_uid, task.uid, weight=weight)

    # Connect orphan nodes (no predecessors) to start node
    _connect_orphan_start_nodes(project, config)

    # Connect orphan nodes (no successors) to end node
    _connect_orphan_end_nodes(project, config)

    return project


def _connect_orphan_start_nodes(
    project: ProjectGraph, config: ProjectConfig
) -> None:
    """Connect nodes with no predecessors to the start node."""
    start_duration = project.node_durations.get(config.start_node, 0)
    nodes_with_predecessors = {v for _, v in project.graph.edges()}

    for node in list(project.graph.nodes()):
        if node not in nodes_with_predecessors and node != config.start_node:
            # This node has no incoming edges — connect from start
            has_outgoing = any(
                u == node for u, _ in project.graph.edges()
            )
            if has_outgoing or node == config.end_node:
                project.graph.add_edge(
                    config.start_node, node, weight=start_duration
                )


def _connect_orphan_end_nodes(
    project: ProjectGraph, config: ProjectConfig
) -> None:
    """Connect nodes with no successors to the end node."""
    nodes_with_successors = {u for u, _ in project.graph.edges()}

    for node in list(project.graph.nodes()):
        if node not in nodes_with_successors and node != config.end_node:
            # This node has no outgoing edges — connect to end
            has_incoming = any(
                v == node for _, v in project.graph.edges()
            )
            if has_incoming or node == config.start_node:
                duration = project.node_durations.get(node, 0)
                project.graph.add_edge(
                    node, config.end_node, weight=duration
                )


def get_adjacency_matrix(project: ProjectGraph) -> np.ndarray:
    """Return the dense adjacency matrix of the project graph."""
    return nx.to_numpy_array(project.graph)


def build_project_dataframe(project: ProjectGraph) -> pd.DataFrame:
    """Build a pandas DataFrame with task metadata for analytics."""
    sorted_nodes = sorted(project.graph.nodes())
    predecessors_list = []

    for node in sorted_nodes:
        preds = [u for u, v in project.graph.edges() if v == node]
        predecessors_list.append(preds)

    return pd.DataFrame(
        {
            "Number": sorted_nodes,
            "Name": [project.node_names.get(n, "") for n in sorted_nodes],
            "Durations": [
                project.node_durations.get(n, 0) for n in sorted_nodes
            ],
            "Start_Date": [
                project.node_start_dates.get(n, "") for n in sorted_nodes
            ],
            "Finish_Date": [
                project.node_end_dates.get(n, "") for n in sorted_nodes
            ],
            "Predecessors": predecessors_list,
        }
    )
