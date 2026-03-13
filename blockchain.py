"""Blockchain implementation for project milestone hashing."""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


@dataclass
class Block:
    """A block in the project milestone blockchain."""

    index: int
    timestamp: datetime
    data: str
    previous_hash: str
    hash: str = ""

    def __post_init__(self):
        if not self.hash:
            self.hash = self._compute_hash()

    def _compute_hash(self) -> str:
        """Compute SHA-256 hash of block contents."""
        sha = hashlib.sha256()
        content = (
            f"{self.index}"
            f"{self.timestamp}"
            f"{self.data}"
            f"{self.previous_hash}"
        )
        sha.update(content.encode("utf-8"))
        return sha.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Serialize block to dictionary."""
        return {
            "index": self.index,
            "timestamp": str(self.timestamp),
            "data": self.data,
            "previous_hash": self.previous_hash,
            "hash": self.hash,
        }


@dataclass
class MilestoneBlock:
    """A block representing a project milestone with predecessor hashes."""

    uid: int
    timestamp: datetime
    name: str
    predecessors: list[dict[str, Any]]
    predecessor_hashes: list[str]
    hash: str = ""

    def __post_init__(self):
        if not self.hash:
            self.hash = self._compute_hash()

    def _compute_hash(self) -> str:
        """Compute SHA-256 hash of milestone block contents."""
        sha = hashlib.sha256()
        content = (
            f"{self.uid}"
            f"{self.timestamp}"
            f"{self.name}"
            f"{self.predecessor_hashes}"
        )
        sha.update(content.encode("utf-8"))
        return sha.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Serialize milestone block to dictionary."""
        return {
            "Header": {
                "uid": self.uid,
                "timestamp": str(self.timestamp),
                "name": self.name,
                "num_predecessors": len(self.predecessors),
                "predecessor_hashes": self.predecessor_hashes,
            },
            "Body": {
                "hash": self.hash,
                "predecessors": self.predecessors,
            },
        }

    def save_to_file(self, output_dir: str) -> None:
        """Save block as a JSON file."""
        filepath = Path(output_dir) / f"[{self.uid}].json"
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)


class ProjectBlockchain:
    """Manages a blockchain of project milestones."""

    def __init__(self):
        self.chain: list[Block] = []
        self.milestone_hashes: dict[int, str] = {}

    def create_genesis_block(self) -> Block:
        """Create the first block in the chain."""
        genesis = Block(
            index=0,
            timestamp=datetime.now(),
            data="Genesis Block",
            previous_hash="0",
        )
        self.chain.append(genesis)
        return genesis

    def add_block(self, data: str) -> Block:
        """Add a new block to the chain."""
        if not self.chain:
            self.create_genesis_block()

        previous_block = self.chain[-1]
        new_block = Block(
            index=len(self.chain),
            timestamp=datetime.now(),
            data=data,
            previous_hash=previous_block.hash,
        )
        self.chain.append(new_block)
        return new_block

    def hash_milestone(
        self,
        uid: int,
        name: str,
        predecessors: list[dict[str, str]],
        output_dir: Optional[str] = None,
    ) -> MilestoneBlock:
        """Create and store a hash for a project milestone.

        Args:
            uid: Milestone unique ID.
            name: Milestone name.
            predecessors: List of dicts with 'uid' and 'name' keys.
            output_dir: If provided, save block JSON to this directory.
        """
        pred_hashes = [
            self.milestone_hashes.get(int(p["uid"]), "")
            for p in predecessors
        ]

        block = MilestoneBlock(
            uid=uid,
            timestamp=datetime.now(),
            name=name,
            predecessors=predecessors,
            predecessor_hashes=pred_hashes,
        )

        self.milestone_hashes[uid] = block.hash

        if output_dir:
            block.save_to_file(output_dir)

        return block

    def is_valid(self) -> bool:
        """Verify the integrity of the blockchain."""
        for i in range(1, len(self.chain)):
            current = self.chain[i]
            previous = self.chain[i - 1]

            if current.previous_hash != previous.hash:
                return False

            if current.hash != current._compute_hash():
                return False

        return True

    def build_from_graph(
        self,
        graph,
        node_names: dict[int, str],
        start_node: int,
        output_dir: Optional[str] = None,
    ) -> None:
        """Build milestone hashes by traversing the graph in topological order.

        Hashes milestones starting from the start node, ensuring all
        predecessors are hashed before their successors.

        Args:
            graph: NetworkX DiGraph of the project.
            node_names: Mapping of node UIDs to names.
            start_node: The starting milestone UID.
            output_dir: If provided, save each block as JSON.
        """
        import networkx as nx

        # Hash the genesis/start node first
        self.hash_milestone(
            uid=start_node,
            name=node_names.get(start_node, "Start"),
            predecessors=[
                {"uid": "0", "name": "Project Public Key"},
                {"uid": "0", "name": "Project Title"},
            ],
            output_dir=output_dir,
        )

        # Try topological order; fall back to BFS if graph has cycles
        try:
            order = list(nx.topological_sort(graph))
        except nx.NetworkXUnfeasible:
            order = list(nx.bfs_tree(graph, start_node).nodes())

        for node in order:
            if node == start_node:
                continue
            if node in self.milestone_hashes:
                continue

            predecessors = [
                {"uid": str(pred), "name": node_names.get(pred, "")}
                for pred in graph.predecessors(node)
            ]

            # Only hash if all predecessors have been hashed
            all_preds_hashed = all(
                int(p["uid"]) in self.milestone_hashes
                for p in predecessors
            )

            if all_preds_hashed:
                self.hash_milestone(
                    uid=node,
                    name=node_names.get(node, ""),
                    predecessors=predecessors,
                    output_dir=output_dir,
                )
