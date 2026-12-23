"""Circuit discovery utilities and standalone patching algorithms."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from openmech.core.ir import Circuit
from openmech.core.wrapper import MechanisticInspector, wrap


def discover_circuit(
    model: Any,
    clean: Any,
    corrupted: Any,
    metric: Callable[[Any], Any] | None = None,
    method: str = "auto",
    top_k_edges: int = 6,
    auto_baselines: bool = True,
    **kwargs: Any,
) -> Circuit:
    """Functional shortcut to discover a verified causal circuit on any ML, DL, or RL model."""
    inspector = model if isinstance(model, MechanisticInspector) else wrap(model)
    return inspector.discover_circuit(
        clean=clean,
        corrupted=corrupted,
        metric=metric,
        method=method,
        top_k_edges=top_k_edges,
        auto_baselines=auto_baselines,
        **kwargs,
    )


__all__ = ["discover_circuit"]
