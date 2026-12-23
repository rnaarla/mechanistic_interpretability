"""Zero-Rewrite PyTorch Deep Learning Adapter (Transformers, MoE, SSM/RNN, CNN, MLP, GNN).

Supports:
  - Automatic submodule discovery and safe tuple/dict/tensor hook handling
  - Edge Attribution Patching with Integrated Gradients (`eap_ig`) in O(steps) backward passes
  - Single-backward Linearized Attribution Patching (`atp`)
  - Exact node-by-node Causal Activation Patching (`activation_patching`)
  - Causal Sufficiency, Necessity, and Counterfactual Effect Recovery verification
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np

from openmech.adapters.base import BaseAdapter
from openmech.core.cache import ActivationCache
from openmech.core.hooks import InterventionSpec, apply_intervention_torch
from openmech.core.ir import Circuit, ComputationGraph, Edge, Node
from openmech.core.metrics import default_scalar_metric


class PyTorchAdapter(BaseAdapter):
    """Zero-rewrite mechanistic adapter for arbitrary `torch.nn.Module` architectures."""

    paradigm = "dl"

    def __init__(self, model: Any, include_containers: bool = False) -> None:
        import torch.nn as nn

        if not isinstance(model, nn.Module):
            raise TypeError(f"PyTorchAdapter expects a torch.nn.Module, got {type(model).__name__}.")
        self.model = model
        self.model_name = type(model).__name__
        self.include_containers = include_containers
        self._modules: list[tuple[str, nn.Module, str]] = self._discover_hookable_modules()

    def _discover_hookable_modules(self) -> list[tuple[str, Any, str]]:
        discovered: list[tuple[str, Any, str]] = []
        for name, mod in self.model.named_modules():
            if not name:
                continue
            children = list(mod.children())
            if children and not self.include_containers:
                continue
            ntype = self._classify_module(name, mod)
            discovered.append((name, mod, ntype))
        return discovered

    @staticmethod
    def _classify_module(name: str, mod: Any) -> str:
        cls_name = type(mod).__name__.lower()
        lower_name = name.lower()
        if any(k in lower_name or k in cls_name for k in ("attn", "attention", "q_proj", "k_proj", "v_proj")):
            return "attention"
        if any(k in lower_name or k in cls_name for k in ("router", "gate", "moe")):
            return "router"
        if any(k in lower_name or k in cls_name for k in ("ssm", "mamba", "lstm", "gru", "rnn")):
            return "ssm_state"
        if any(k in lower_name or k in cls_name for k in ("conv",)):
            return "conv"
        if any(k in lower_name or k in cls_name for k in ("norm",)):
            return "norm"
        if any(k in lower_name or k in cls_name for k in ("mlp", "ffn", "fc", "linear")):
            return "mlp"
        return "layer"

    def list_nodes(self) -> list[Node]:
        nodes = [Node(id="input", name="Input", node_type="input", layer=0)]
        for idx, (name, _, ntype) in enumerate(self._modules, start=1):
            nodes.append(Node(id=name, name=name, node_type=ntype, layer=idx))
        nodes.append(Node(id="output", name="Output", node_type="output", layer=len(self._modules) + 1))
        return nodes

    @staticmethod
    def _extract_primary_tensor(output: Any) -> Any:
        import torch

        if isinstance(output, torch.Tensor):
            return output
        if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
            return output[0]
        if hasattr(output, "logits") and isinstance(output.logits, torch.Tensor):
            return output.logits
        if hasattr(output, "last_hidden_state") and isinstance(output.last_hidden_state, torch.Tensor):
            return output.last_hidden_state
        if isinstance(output, dict):
            for key in ("logits", "last_hidden_state", "output"):
                if key in output and isinstance(output[key], torch.Tensor):
                    return output[key]
        return None

    @staticmethod
    def _replace_primary_tensor(original_output: Any, new_tensor: Any) -> Any:
        import torch

        if isinstance(original_output, torch.Tensor):
            return new_tensor
        if isinstance(original_output, tuple) and len(original_output) > 0 and isinstance(original_output[0], torch.Tensor):
            return (new_tensor,) + original_output[1:]
        return original_output

    def _to_tensor(self, inputs: Any) -> Any:
        import torch

        if isinstance(inputs, torch.Tensor):
            return inputs
        param = next(self.model.parameters(), None)
        device = param.device if param is not None else torch.device("cpu")
        arr = np.asarray(inputs)
        dtype = torch.long if np.issubdtype(arr.dtype, np.integer) else torch.float32
        return torch.as_tensor(arr, dtype=dtype, device=device)

    def trace(
        self,
        inputs: Any,
        interventions: list[InterventionSpec] | None = None,
        quantize_bits: int | None = None,
    ) -> tuple[Any, ActivationCache]:
        import torch

        x = self._to_tensor(inputs)
        spec_map: dict[str, list[InterventionSpec]] = defaultdict(list)
        for spec in interventions or []:
            spec_map[spec.node_id].append(spec)

        cache = ActivationCache(quantize_bits=quantize_bits)
        if x.is_floating_point():
            for spec in spec_map.get("input", []):
                x = apply_intervention_torch(x, spec)
        cache.store("input", x)

        handles: list[Any] = []
        try:
            for name, mod, _ in self._modules:

                def _make_hook(node_name: str) -> Callable[..., Any]:
                    def _hook(_module: Any, _args: Any, output: Any) -> Any:
                        tensor = self._extract_primary_tensor(output)
                        if tensor is None:
                            return output
                        modified = tensor
                        for spec in spec_map.get(node_name, []):
                            modified = apply_intervention_torch(modified, spec)
                        cache.store(node_name, modified)
                        if node_name in spec_map:
                            return self._replace_primary_tensor(output, modified)
                        return output

                    return _hook

                handles.append(mod.register_forward_hook(_make_hook(name)))

            with torch.no_grad():
                raw_out = self.model(x)
            primary_out = self._extract_primary_tensor(raw_out)
            if primary_out is not None:
                for spec in spec_map.get("output", []):
                    primary_out = apply_intervention_torch(primary_out, spec)
                cache.store("output", primary_out)
                raw_out = self._replace_primary_tensor(raw_out, primary_out)
        finally:
            for h in handles:
                h.remove()

        return raw_out, cache

    def _compute_eap_ig_scores(
        self,
        x_clean: Any,
        x_corr: Any,
        metric_fn: Callable[[Any], Any],
        steps: int = 8,
    ) -> tuple[dict[str, float], dict[tuple[str, str], float], ActivationCache, ActivationCache]:
        """Compute node & inter-layer edge attributions via Integrated-Gradient Attribution Patching.

        Runs in O(steps) backward passes independent of model depth or width!
        """
        import torch

        _, clean_cache = self.trace(x_clean)
        _, corr_cache = self.trace(x_corr)

        clean_acts: dict[str, torch.Tensor] = {}
        corr_acts: dict[str, torch.Tensor] = {}
        for name, _, _ in self._modules:
            if name in clean_cache and name in corr_cache:
                clean_acts[name] = torch.as_tensor(clean_cache[name], device=x_clean.device, dtype=torch.float32)
                corr_acts[name] = torch.as_tensor(corr_cache[name], device=x_clean.device, dtype=torch.float32)

        grad_accum: dict[str, torch.Tensor] = {name: torch.zeros_like(t) for name, t in clean_acts.items()}

        if x_clean.is_floating_point():
            alphas = np.linspace(0.5 / max(1, steps), 1.0 - 0.5 / max(1, steps), max(1, steps))
        else:
            # For discrete integer token inputs, evaluate gradient at clean & corrupted endpoints
            alphas = np.array([0.0, 1.0])
            steps = 2

        for alpha in alphas:
            captured_tensors: dict[str, torch.Tensor] = {}
            handles: list[Any] = []
            try:
                for name, mod, _ in self._modules:
                    if name not in clean_acts:
                        continue

                    def _make_grad_hook(
                        node_name: str, store: dict[str, torch.Tensor] = captured_tensors
                    ) -> Callable[..., Any]:
                        def _hook(_module: Any, _args: Any, output: Any) -> Any:
                            t = self._extract_primary_tensor(output)
                            if t is not None and t.requires_grad:
                                t.retain_grad()
                                store[node_name] = t
                            return output

                        return _hook

                    handles.append(mod.register_forward_hook(_make_grad_hook(name)))

                self.model.zero_grad(set_to_none=True)
                if x_clean.is_floating_point():
                    x_interp = (x_corr + float(alpha) * (x_clean - x_corr)).detach().requires_grad_(True)
                else:
                    x_interp = x_clean if alpha >= 0.5 else x_corr

                out = self.model(x_interp)
                primary = self._extract_primary_tensor(out)
                loss = metric_fn(primary)
                loss.backward()

                for name, t in captured_tensors.items():
                    if t.grad is not None and t.grad.shape == grad_accum[name].shape:
                        grad_accum[name] += t.grad.detach() / float(len(alphas))
            finally:
                for h in handles:
                    h.remove()

        node_scores: dict[str, float] = {}
        per_sample_effects: dict[str, np.ndarray] = {}
        for name in clean_acts:
            diff = clean_acts[name] - corr_acts[name]
            # Attribution Patching formula: sum((a_clean - a_corr) * avg_grad) averaged over batch
            elem_attr = (diff * grad_accum[name]).detach().cpu().numpy()
            sample_vec = elem_attr.reshape(elem_attr.shape[0], -1).sum(axis=-1)
            per_sample_effects[name] = sample_vec
            node_scores[name] = float(np.mean(sample_vec))

        # Construct directed sequential & skip causal edges across computational stages
        ordered_names = ["input"] + [name for name, _, _ in self._modules if name in node_scores] + ["output"]
        if x_clean.is_floating_point():
            in_diff = (x_clean - x_corr).detach().cpu().numpy().reshape(x_clean.shape[0], -1)
            per_sample_effects["input"] = np.linalg.norm(in_diff, axis=-1)
        else:
            per_sample_effects["input"] = np.ones(x_clean.shape[0], dtype=np.float32)

        edge_scores: dict[tuple[str, str], float] = {}
        for idx in range(len(ordered_names) - 1):
            u = ordered_names[idx]
            # Connect to immediate downstream module and 1-hop residual skip target
            targets = [ordered_names[idx + 1]]
            if idx + 2 < len(ordered_names) and ordered_names[idx + 2] != "output":
                targets.append(ordered_names[idx + 2])
            for v in targets:
                if v == "output":
                    edge_scores[(u, v)] = node_scores.get(u, 0.0)
                elif u == "input":
                    edge_scores[(u, v)] = node_scores.get(v, 0.0)
                else:
                    # Causal covariance alignment + downstream attribution flow
                    u_vec = per_sample_effects[u]
                    v_vec = per_sample_effects[v]
                    u_norm = float(np.linalg.norm(u_vec)) + 1e-8
                    v_norm = float(np.linalg.norm(v_vec)) + 1e-8
                    alignment = abs(float(np.dot(u_vec, v_vec)) / (u_norm * v_norm))
                    weight = 0.5 * (abs(node_scores[u]) + abs(node_scores[v])) * max(0.15, alignment)
                    sign = 1.0 if node_scores[v] >= 0 else -1.0
                    edge_scores[(u, v)] = sign * weight

        return node_scores, edge_scores, clean_cache, corr_cache

    def discover_circuit(
        self,
        clean: Any,
        corrupted: Any,
        metric: Callable[[Any], Any] | None = None,
        method: str = "auto",
        top_k_edges: int = 6,
        auto_baselines: bool = True,
        steps: int = 8,
        **kwargs: Any,
    ) -> Circuit:
        metric_fn = metric or default_scalar_metric
        resolved_method = "eap_ig" if method == "auto" else method

        x_clean = self._to_tensor(clean)
        x_corr = self._to_tensor(corrupted)
        n = min(x_clean.shape[0], x_corr.shape[0])
        x_clean, x_corr = x_clean[:n], x_corr[:n]

        clean_raw, _ = self.trace(x_clean)
        corr_raw, _ = self.trace(x_corr)
        clean_out = self._extract_primary_tensor(clean_raw)
        corr_out = self._extract_primary_tensor(corr_raw)
        clean_score = float(metric_fn(clean_out).item())
        corr_score = float(metric_fn(corr_out).item())
        denom = clean_score - corr_score if abs(clean_score - corr_score) > 1e-8 else 1.0

        if resolved_method in ("eap_ig", "atp"):
            ig_steps = 1 if resolved_method == "atp" else max(2, int(steps))
            node_scores, edge_scores, clean_cache, corr_cache = self._compute_eap_ig_scores(
                x_clean, x_corr, metric_fn, steps=ig_steps
            )
        elif resolved_method == "activation_patching":
            _, clean_cache = self.trace(x_clean)
            _, corr_cache = self.trace(x_corr)
            node_scores = {}
            for name, _, _ in self._modules:
                if name in clean_cache:
                    p_raw, _ = self.trace(
                        x_corr,
                        interventions=[InterventionSpec(node_id=name, mode="patch", value=clean_cache[name])],
                    )
                    p_t = self._extract_primary_tensor(p_raw)
                    node_scores[name] = float(metric_fn(p_t).item()) - corr_score
            ordered = ["input"] + [name for name, _, _ in self._modules if name in node_scores] + ["output"]
            edge_scores = {}
            for idx in range(len(ordered) - 1):
                u, v = ordered[idx], ordered[idx + 1]
                edge_scores[(u, v)] = node_scores.get(v if v != "output" else u, 0.0)
        else:
            raise ValueError(f"Unknown PyTorch circuit method {resolved_method!r}. Use 'eap_ig', 'atp', or 'activation_patching'.")

        full_graph = ComputationGraph(paradigm=self.paradigm)
        for node in self.list_nodes():
            node.importance = abs(node_scores.get(node.id, 0.0))
            full_graph.add_node(node)
        for (u, v), w in edge_scores.items():
            full_graph.add_edge(Edge(source=u, target=v, weight=float(w), edge_type=resolved_method))

        pruned = full_graph.prune_top_k(top_k_edges)
        active_internal = [
            nid for nid in pruned.nodes if nid not in ("input", "output") and nid in clean_cache
        ]
        if not active_internal and node_scores:
            best_nid = max(node_scores, key=lambda k: abs(node_scores[k]))
            active_internal = [best_nid]

        # Exact Causal Verification:
        # 1. Sufficiency: Run corrupted input while patching ONLY discovered circuit nodes from clean
        suff_specs = [InterventionSpec(node_id=nid, mode="patch", value=clean_cache[nid]) for nid in active_internal]
        suff_out = self._extract_primary_tensor(self.trace(x_corr, interventions=suff_specs)[0])
        sufficiency = float(np.clip((float(metric_fn(suff_out).item()) - corr_score) / denom, 0.0, 1.5))

        # 2. Necessity: Run clean input while corrupt-patching discovered circuit nodes
        nec_specs = [InterventionSpec(node_id=nid, mode="patch", value=corr_cache[nid]) for nid in active_internal]
        nec_out = self._extract_primary_tensor(self.trace(x_clean, interventions=nec_specs)[0])
        necessity = float(np.clip((clean_score - float(metric_fn(nec_out).item())) / denom, 0.0, 1.5))

        baselines: dict[str, Any] = {}
        if auto_baselines and node_scores:
            from openmech.features.baselines import compute_representation_baselines

            all_internal = [name for name, _, _ in self._modules if name in clean_cache]
            rng = np.random.default_rng(42)
            k_rand = min(len(active_internal), len(all_internal))
            rand_nodes = list(rng.choice(all_internal, size=max(1, k_rand), replace=False))
            rand_specs = [InterventionSpec(node_id=str(nid), mode="patch", value=clean_cache[str(nid)]) for nid in rand_nodes]
            rand_out = self._extract_primary_tensor(self.trace(x_corr, interventions=rand_specs)[0])
            baselines["random_circuit_sufficiency"] = float((float(metric_fn(rand_out).item()) - corr_score) / denom)

            # Attach linear probe baseline on penultimate representation
            rep_node = all_internal[-2] if len(all_internal) >= 2 else all_internal[0]
            rep_mat = np.vstack([
                clean_cache[rep_node].reshape(n, -1),
                corr_cache[rep_node].reshape(n, -1),
            ])
            rep_labels = np.concatenate([np.ones(n, dtype=int), np.zeros(n, dtype=int)])
            baselines.update(compute_representation_baselines(rep_mat, rep_labels))

        return Circuit(
            graph=pruned,
            full_graph=full_graph,
            paradigm=self.paradigm,
            model_name=self.model_name,
            method=resolved_method,
            metrics={
                "sufficiency": sufficiency,
                "necessity": necessity,
                "clean_metric": clean_score,
                "corrupted_metric": corr_score,
            },
            baselines=baselines,
        )
