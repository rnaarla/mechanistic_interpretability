"""Unified `om.wrap(model)` entry point and `MechanisticInspector` high-level facade."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from openmech.core.cache import ActivationCache
from openmech.core.hooks import InterventionSpec
from openmech.core.ir import Circuit, Node


class MechanisticInspector:
    """Paradigm-unified inspector for tracing, ablating, steering, and circuit discovery."""

    def __init__(self, adapter: Any) -> None:
        self.adapter = adapter

    @property
    def paradigm(self) -> str:
        return str(self.adapter.paradigm)

    @property
    def model_name(self) -> str:
        return str(self.adapter.model_name)

    def list_nodes(self) -> list[Node]:
        return self.adapter.list_nodes()

    def trace(
        self,
        inputs: Any,
        interventions: list[InterventionSpec] | None = None,
        quantize_bits: int | None = None,
    ) -> tuple[Any, ActivationCache]:
        """Run a forward pass while recording internal node activations and applying interventions."""
        return self.adapter.trace(
            inputs=inputs,
            interventions=interventions,
            quantize_bits=quantize_bits,
        )

    def ablate(
        self,
        inputs: Any,
        node_ids: list[str],
        mode: str = "zero_ablate",
        reference_cache: ActivationCache | None = None,
    ) -> Any:
        """Zero-ablate or mean-ablate specified computational nodes and return model output."""
        specs: list[InterventionSpec] = []
        for nid in node_ids:
            if mode == "mean_ablate" and reference_cache is not None and nid in reference_cache:
                specs.append(InterventionSpec(node_id=nid, mode="patch", value=reference_cache.mean(nid)))
            else:
                specs.append(InterventionSpec(node_id=nid, mode=mode))
        outputs, _ = self.trace(inputs, interventions=specs)
        return outputs

    def patch(
        self,
        clean: Any,
        corrupted: Any,
        node_ids: list[str],
    ) -> Any:
        """Run `corrupted` inputs while patching specified `node_ids` with their `clean` activations."""
        _, clean_cache = self.trace(clean)
        specs = [
            InterventionSpec(node_id=nid, mode="patch", value=clean_cache[nid])
            for nid in node_ids
            if nid in clean_cache
        ]
        patched_out, _ = self.trace(corrupted, interventions=specs)
        return patched_out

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
        """Discover a minimal causally faithful circuit with built-in statistical baselines."""
        return self.adapter.discover_circuit(
            clean=clean,
            corrupted=corrupted,
            metric=metric,
            method=method,
            top_k_edges=top_k_edges,
            auto_baselines=auto_baselines,
            **kwargs,
        )

    def audit(
        self,
        clean: Any,
        corrupted: Any | None = None,
        labels: np.ndarray | None = None,
        sensitive_concepts: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Generate a comprehensive mechanistic faithfulness, concept-leakage, and safety audit."""
        from openmech.eval.audit import run_mechanistic_audit

        return run_mechanistic_audit(
            inspector=self,
            clean=clean,
            corrupted=corrupted,
            labels=labels,
            sensitive_concepts=sensitive_concepts,
        )


def wrap(model: Any, backend: str = "auto", **kwargs: Any) -> MechanisticInspector:
    """Wrap any Classical ML, PyTorch DL, RL Agent/World-Model, or NumPy Callable without rewrites."""
    resolved = backend.lower()

    if resolved == "auto":
        if _is_pytorch_module(model):
            resolved = "pytorch"
        elif _is_rl_agent(model):
            resolved = "rl"
        elif _is_sklearn_or_tree_model(model):
            resolved = "ml"
        elif callable(model):
            resolved = "callable"
        else:
            raise TypeError(
                f"Could not auto-detect adapter backend for {type(model).__name__}. "
                "Specify backend='pytorch' | 'ml' | 'rl' | 'callable'."
            )

    if resolved in ("pytorch", "torch", "dl"):
        from openmech.adapters.pytorch_adapter import PyTorchAdapter

        return MechanisticInspector(PyTorchAdapter(model, **kwargs))
    if resolved in ("ml", "sklearn", "tabular", "gbdt"):
        from openmech.adapters.tabular_ml_adapter import TabularMLAdapter

        return MechanisticInspector(TabularMLAdapter(model, **kwargs))
    if resolved in ("rl", "world_model", "policy"):
        from openmech.adapters.rl_adapter import RLAdapter

        return MechanisticInspector(RLAdapter(model, **kwargs))
    if resolved in ("callable", "numpy"):
        from openmech.adapters.numpy_callable_adapter import NumpyCallableAdapter

        return MechanisticInspector(NumpyCallableAdapter(model, **kwargs))

    raise ValueError(f"Unknown backend {backend!r}. Expected 'auto', 'pytorch', 'ml', 'rl', or 'callable'.")


def _is_pytorch_module(model: Any) -> bool:
    try:
        import torch.nn as nn

        return isinstance(model, nn.Module)
    except ImportError:
        return False


def _is_rl_agent(model: Any) -> bool:
    return (
        hasattr(model, "act")
        or hasattr(model, "policy_logits")
        or (hasattr(model, "predict_value") and hasattr(model, "step_latent"))
    )


def _is_sklearn_or_tree_model(model: Any) -> bool:
    cls_mod = getattr(model.__class__, "__module__", "")
    return (
        any(prefix in cls_mod for prefix in ("sklearn", "xgboost", "lightgbm", "catboost"))
        or hasattr(model, "estimators_")
        or hasattr(model, "tree_")
        or hasattr(model, "coef_")
    )
