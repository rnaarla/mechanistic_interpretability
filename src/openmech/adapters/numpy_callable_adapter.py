"""Framework-agnostic NumPy / Scientific Callable Adapter (works on JAX, ONNX, or custom functions)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np

from openmech.adapters.base import BaseAdapter
from openmech.core.cache import ActivationCache
from openmech.core.hooks import InterventionSpec, apply_intervention_numpy
from openmech.core.ir import Circuit, ComputationGraph, Edge, Node
from openmech.core.metrics import default_scalar_metric


class NumpyCallableAdapter(BaseAdapter):
    """Dissects arbitrary Python/NumPy functions or staged functional pipelines."""

    paradigm = "callable"

    def __init__(
        self,
        fn: Callable[[np.ndarray], np.ndarray],
        stages: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] | None = None,
        name: str | None = None,
    ) -> None:
        self.fn = fn
        self.stages = stages
        self.model_name = name or getattr(fn, "__name__", "CallableModel")

    def list_nodes(self) -> list[Node]:
        nodes = [Node(id="input", name="Input", node_type="input", layer=0)]
        if self.stages:
            for idx, (sname, _) in enumerate(self.stages, start=1):
                nodes.append(Node(id=sname, name=sname, node_type="stage", layer=idx))
        nodes.append(Node(id="output", name="Output", node_type="output", layer=(len(self.stages or []) + 1)))
        return nodes

    def trace(
        self,
        inputs: Any,
        interventions: list[InterventionSpec] | None = None,
        quantize_bits: int | None = None,
    ) -> tuple[np.ndarray, ActivationCache]:
        x = np.asarray(inputs, dtype=np.float32).copy()
        if x.ndim == 1:
            x = x[None, :]

        spec_map: dict[str, list[InterventionSpec]] = defaultdict(list)
        for spec in interventions or []:
            spec_map[spec.node_id].append(spec)

        cache = ActivationCache(quantize_bits=quantize_bits)
        for spec in spec_map.get("input", []):
            x = apply_intervention_numpy(x, spec)
        cache.store("input", x)

        curr = x
        if self.stages:
            for sname, stage_fn in self.stages:
                curr = np.asarray(stage_fn(curr), dtype=np.float32)
                for spec in spec_map.get(sname, []):
                    curr = apply_intervention_numpy(curr, spec)
                cache.store(sname, curr)
            out = curr
        else:
            out = np.asarray(self.fn(curr), dtype=np.float32)

        for spec in spec_map.get("output", []):
            out = apply_intervention_numpy(out, spec)
        cache.store("output", out)
        return out, cache

    def discover_circuit(
        self,
        clean: Any,
        corrupted: Any,
        metric: Callable[[Any], Any] | None = None,
        method: str = "auto",
        top_k_edges: int = 6,
        auto_baselines: bool = True,
        **kwargs: Any,
    ) -> Circuit:
        metric_fn = metric or default_scalar_metric
        x_clean = np.asarray(clean, dtype=np.float32)
        x_corr = np.asarray(corrupted, dtype=np.float32)
        n = min(len(x_clean), len(x_corr))
        x_clean, x_corr = x_clean[:n], x_corr[:n]

        clean_out, clean_cache = self.trace(x_clean)
        corr_out, _ = self.trace(x_corr)
        clean_score = float(metric_fn(clean_out))
        corr_score = float(metric_fn(corr_out))
        denom = clean_score - corr_score if abs(clean_score - corr_score) > 1e-8 else 1.0

        full_graph = ComputationGraph(paradigm=self.paradigm)
        full_graph.add_node(Node(id="output", name="Output", node_type="output", layer=1))

        d_in = x_clean.shape[-1]
        effects: dict[int, float] = {}
        for d in range(d_in):
            nid = f"input.dim_{d}"
            full_graph.add_node(Node(id=nid, name=f"x[{d}]", node_type="input", layer=0, metadata={"dim": d}))
            p_out, _ = self.trace(
                x_corr,
                interventions=[InterventionSpec(node_id="input", mode="patch", value=clean_cache["input"], feature_indices=[d])],
            )
            eff = float(metric_fn(p_out)) - corr_score
            effects[d] = eff
            full_graph.nodes[nid].importance = abs(eff)
            full_graph.add_edge(Edge(source=nid, target="output", weight=eff, edge_type="coordinate_patch"))

        pruned = full_graph.prune_top_k(top_k_edges)
        active_dims = [
            full_graph.nodes[nid].metadata["dim"]
            for nid in pruned.nodes
            if nid.startswith("input.dim_") and any(e.source == nid for e in pruned.edges)
        ]
        if not active_dims:
            active_dims = [0]

        suff_out, _ = self.trace(
            x_corr,
            interventions=[InterventionSpec(node_id="input", mode="patch", value=x_clean, feature_indices=active_dims)],
        )
        sufficiency = float(np.clip((float(metric_fn(suff_out)) - corr_score) / denom, 0.0, 1.5))

        nec_out, _ = self.trace(
            x_clean,
            interventions=[InterventionSpec(node_id="input", mode="patch", value=x_corr, feature_indices=active_dims)],
        )
        necessity = float(np.clip((clean_score - float(metric_fn(nec_out))) / denom, 0.0, 1.5))

        return Circuit(
            graph=pruned,
            full_graph=full_graph,
            paradigm=self.paradigm,
            model_name=self.model_name,
            method="coordinate_patching" if method == "auto" else method,
            metrics={
                "sufficiency": sufficiency,
                "necessity": necessity,
                "clean_metric": clean_score,
                "corrupted_metric": corr_score,
            },
            baselines={},
        )
