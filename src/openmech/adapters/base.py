"""Abstract base adapter interface for OpenMech backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from openmech.core.cache import ActivationCache
from openmech.core.hooks import InterventionSpec
from openmech.core.ir import Circuit, Node


class BaseAdapter(ABC):
    """Common contract implemented by ML, DL, RL, and Callable adapters."""

    paradigm: str = "generic"
    model_name: str = "unknown"

    @abstractmethod
    def list_nodes(self) -> list[Node]:
        """List inspectable computational nodes inside the wrapped model."""

    @abstractmethod
    def trace(
        self,
        inputs: Any,
        interventions: list[InterventionSpec] | None = None,
        quantize_bits: int | None = None,
    ) -> tuple[Any, ActivationCache]:
        """Execute forward trace, cache internal node outputs, and apply interventions."""

    @abstractmethod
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
        """Discover a minimal causally verified circuit between clean and counterfactual inputs."""
