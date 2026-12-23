"""Serializable causal intervention specifications across NumPy and PyTorch."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class InterventionSpec:
    """Declarative causal intervention on an internal node.

    Supported modes:
      - "zero_ablate": Replace activation (or selected indices) with 0.
      - "mean_ablate": Replace activation with dataset mean (or batch mean).
      - "patch": Replace activation with `value` (from a clean/counterfactual cache).
      - "add_vector": Steering via `x + scale * value` (Contrastive Activation Addition).
      - "scale_subspace": Multiply projection onto `subspace` (shape k x d) by `scale`
        (e.g., Mamba Delta-sensitive activation subspace bottleneck steering).
      - "project_erase": Multiply last axis by projection matrix `projection` (d x d), e.g., LEACE.
    """

    node_id: str
    mode: str = "zero_ablate"
    value: np.ndarray | None = None
    scale: float = 1.0
    subspace: np.ndarray | None = None
    projection: np.ndarray | None = None
    feature_indices: list[int] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_serializable_dict(self) -> dict[str, Any]:
        """Serialize intervention DAG node safely without pickle for remote/NDIF/MCP transport."""
        return {
            "node_id": self.node_id,
            "mode": self.mode,
            "scale": self.scale,
            "feature_indices": self.feature_indices,
            "has_value": self.value is not None,
            "has_subspace": self.subspace is not None,
            "has_projection": self.projection is not None,
            "metadata": self.metadata,
        }


def apply_intervention_numpy(
    activation: np.ndarray,
    spec: InterventionSpec,
    reference_mean: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a declarative InterventionSpec to a NumPy array."""
    out = np.array(activation, dtype=np.float32, copy=True)
    idx = spec.feature_indices

    if spec.mode == "zero_ablate":
        if idx is None:
            out[...] = 0.0
        else:
            out[..., idx] = 0.0
    elif spec.mode == "mean_ablate":
        mean_val = (
            np.asarray(reference_mean, dtype=np.float32)
            if reference_mean is not None
            else np.mean(out, axis=0, keepdims=True)
        )
        if idx is None:
            out[...] = np.broadcast_to(mean_val, out.shape)
        else:
            bmean = np.broadcast_to(mean_val, out.shape)
            out[..., idx] = bmean[..., idx]
    elif spec.mode == "patch":
        if spec.value is None:
            raise ValueError("InterventionSpec(mode='patch') requires `value`.")
        patch_arr = np.asarray(spec.value, dtype=np.float32)
        if idx is None:
            out[...] = np.broadcast_to(patch_arr, out.shape)
        else:
            bpatch = np.broadcast_to(patch_arr, out.shape)
            out[..., idx] = bpatch[..., idx]
    elif spec.mode == "add_vector":
        if spec.value is None:
            raise ValueError("InterventionSpec(mode='add_vector') requires `value`.")
        vec = np.asarray(spec.value, dtype=np.float32)
        out = out + float(spec.scale) * vec
    elif spec.mode == "scale_subspace":
        if spec.subspace is None:
            raise ValueError("InterventionSpec(mode='scale_subspace') requires orthonormal `subspace` (k, d).")
        basis = np.asarray(spec.subspace, dtype=np.float32)  # (k, d)
        proj = (out @ basis.T) @ basis
        out = (out - proj) + float(spec.scale) * proj
    elif spec.mode == "project_erase":
        if spec.projection is None:
            raise ValueError("InterventionSpec(mode='project_erase') requires `projection` (d, d).")
        proj_mat = np.asarray(spec.projection, dtype=np.float32)
        out = out @ proj_mat.T
    else:
        raise ValueError(f"Unsupported intervention mode: {spec.mode!r}")
    return out


def apply_intervention_torch(activation: Any, spec: InterventionSpec, reference_mean: Any = None) -> Any:
    """Apply a declarative InterventionSpec to a PyTorch Tensor while preserving autograd when needed."""
    import torch

    out = activation.clone()
    device = out.device
    dtype = out.dtype
    idx = spec.feature_indices

    if spec.mode == "zero_ablate":
        if idx is None:
            return torch.zeros_like(out)
        out[..., idx] = 0.0
        return out
    if spec.mode == "mean_ablate":
        if reference_mean is not None:
            mean_t = torch.as_tensor(reference_mean, device=device, dtype=dtype)
        else:
            mean_t = out.mean(dim=0, keepdim=True)
        if idx is None:
            return mean_t.expand_as(out).clone()
        expanded = mean_t.expand_as(out)
        out[..., idx] = expanded[..., idx]
        return out
    if spec.mode == "patch":
        if spec.value is None:
            raise ValueError("InterventionSpec(mode='patch') requires `value`.")
        val_t = torch.as_tensor(spec.value, device=device, dtype=dtype)
        if idx is None:
            return val_t.expand_as(out).clone()
        expanded = val_t.expand_as(out)
        out[..., idx] = expanded[..., idx]
        return out
    if spec.mode == "add_vector":
        if spec.value is None:
            raise ValueError("InterventionSpec(mode='add_vector') requires `value`.")
        vec_t = torch.as_tensor(spec.value, device=device, dtype=dtype)
        return out + float(spec.scale) * vec_t
    if spec.mode == "scale_subspace":
        if spec.subspace is None:
            raise ValueError("InterventionSpec(mode='scale_subspace') requires `subspace` (k, d).")
        basis_t = torch.as_tensor(spec.subspace, device=device, dtype=dtype)
        proj = (out @ basis_t.T) @ basis_t
        return (out - proj) + float(spec.scale) * proj
    if spec.mode == "project_erase":
        if spec.projection is None:
            raise ValueError("InterventionSpec(mode='project_erase') requires `projection` (d, d).")
        proj_t = torch.as_tensor(spec.projection, device=device, dtype=dtype)
        return out @ proj_t.T
    raise ValueError(f"Unsupported intervention mode: {spec.mode!r}")
