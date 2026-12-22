"""Universal Computation Graph Intermediate Representation (IR) and CircuitCard schema."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Node:
    """A computational unit inside an ML tree, DL network, or RL agent rollout."""

    id: str
    name: str
    node_type: str = "generic"
    layer: int = 0
    shape: tuple[int, ...] | None = None
    importance: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.shape is not None:
            data["shape"] = list(self.shape)
        return data


@dataclass
class Edge:
    """A directed causal connection between two computational nodes."""

    source: str
    target: str
    weight: float
    edge_type: str = "causal_attribution"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def abs_weight(self) -> float:
        return abs(float(self.weight))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["abs_weight"] = self.abs_weight
        return data


@dataclass
class ComputationGraph:
    """Directed Acyclic Graph representing traced internal computation across any paradigm."""

    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    paradigm: str = "generic"
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_node(self, node: Node) -> None:
        self.nodes[node.id] = node

    def add_edge(self, edge: Edge) -> None:
        self.edges.append(edge)

    def sorted_edges(self) -> list[Edge]:
        return sorted(self.edges, key=lambda e: e.abs_weight, reverse=True)

    def prune_top_k(self, k: int) -> ComputationGraph:
        """Return a minimal subgraph retaining the top-k highest-magnitude causal edges."""
        kept_edges = self.sorted_edges()[: max(0, k)]
        kept_node_ids = {e.source for e in kept_edges} | {e.target for e in kept_edges}
        for nid in ("input", "obs", "output"):
            if nid in self.nodes:
                kept_node_ids.add(nid)
        kept_nodes = {nid: self.nodes[nid] for nid in kept_node_ids if nid in self.nodes}
        return ComputationGraph(
            nodes=kept_nodes,
            edges=kept_edges,
            paradigm=self.paradigm,
            metadata=dict(self.metadata),
        )

    def prune_threshold(self, threshold: float) -> ComputationGraph:
        """Return a subgraph retaining edges with |weight| >= threshold."""
        kept_edges = [e for e in self.sorted_edges() if e.abs_weight >= threshold]
        kept_node_ids = {e.source for e in kept_edges} | {e.target for e in kept_edges}
        for nid in ("input", "obs", "output"):
            if nid in self.nodes:
                kept_node_ids.add(nid)
        kept_nodes = {nid: self.nodes[nid] for nid in kept_node_ids if nid in self.nodes}
        return ComputationGraph(
            nodes=kept_nodes,
            edges=kept_edges,
            paradigm=self.paradigm,
            metadata=dict(self.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "paradigm": self.paradigm,
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.sorted_edges()],
            "metadata": self.metadata,
        }


@dataclass
class Circuit:
    """A causally verified computational subgraph with built-in faithfulness metrics and baselines."""

    graph: ComputationGraph
    full_graph: ComputationGraph
    paradigm: str
    model_name: str
    method: str
    metrics: dict[str, float] = field(default_factory=dict)
    baselines: dict[str, Any] = field(default_factory=dict)
    rules: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def edge_sparsity(self) -> float:
        total = max(1, len(self.full_graph.edges))
        return 1.0 - (len(self.graph.edges) / total)

    def summary(self) -> str:
        lines = [
            f"Circuit[{self.model_name} | paradigm={self.paradigm} | method={self.method}]",
            f"  Active Nodes: {len(self.graph.nodes)}/{len(self.full_graph.nodes)} | "
            f"Active Edges: {len(self.graph.edges)}/{len(self.full_graph.edges)} "
            f"(sparsity={self.edge_sparsity:.1%})",
        ]
        if self.metrics:
            metric_str = ", ".join(f"{k}={v:.4f}" for k, v in self.metrics.items())
            lines.append(f"  Faithfulness Metrics: {metric_str}")
        if self.baselines:
            base_items = [
                f"{k}={v:.4f}" if isinstance(v, (int, float)) else f"{k}={v}"
                for k, v in self.baselines.items()
            ]
            lines.append(f"  Mandatory Baselines: {', '.join(base_items)}")
        if self.rules:
            lines.append(f"  Extracted Symbolic/Boolean Rules ({len(self.rules)}): {self.rules[0]}")
        return "\n".join(lines)

    def to_circuit_card(self) -> dict[str, Any]:
        """Export standardized CircuitCard JSON schema (Neuronpedia & HuggingFace Hub compatible)."""
        return {
            "schema_version": "openmech.circuit_card.v1",
            "model_name": self.model_name,
            "paradigm": self.paradigm,
            "discovery_method": self.method,
            "edge_sparsity": self.edge_sparsity,
            "metrics": self.metrics,
            "baselines": self.baselines,
            "symbolic_rules": self.rules,
            "circuit_graph": self.graph.to_dict(),
            "full_graph_summary": {
                "num_nodes": len(self.full_graph.nodes),
                "num_edges": len(self.full_graph.edges),
            },
            "metadata": self.metadata,
        }

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_circuit_card(), indent=2), encoding="utf-8")
        return out_path

    def save_html(self, path: str | Path, title: str | None = None) -> Path:
        from openmech.viz.studio import render_circuit_studio

        return render_circuit_studio(self, output_path=path, title=title)
