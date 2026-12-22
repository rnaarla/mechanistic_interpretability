"""Standard scalar causal objective metrics working seamlessly across NumPy and PyTorch."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def _is_torch_tensor(x: Any) -> bool:
    return hasattr(x, "requires_grad") and hasattr(x, "backward")


def logit_diff(target_a: int = 1, target_b: int = 0) -> Callable[[Any], Any]:
    """Calibrated scalar logit difference: E[y[..., target_a] - y[..., target_b]]."""

    def _metric(outputs: Any) -> Any:
        if _is_torch_tensor(outputs):
            if outputs.ndim == 1:
                return outputs.mean()
            if outputs.shape[-1] == 1:
                return outputs[..., 0].mean()
            return (outputs[..., target_a] - outputs[..., target_b]).mean()
        arr = np.asarray(outputs, dtype=np.float32)
        if arr.ndim == 1:
            return float(np.mean(arr))
        if arr.shape[-1] == 1:
            return float(np.mean(arr[..., 0]))
        return float(np.mean(arr[..., target_a] - arr[..., target_b]))

    return _metric


def target_index(index: int = 0) -> Callable[[Any], Any]:
    """Mean output score for a target output coordinate or class index."""

    def _metric(outputs: Any) -> Any:
        if _is_torch_tensor(outputs):
            if outputs.ndim == 1:
                return outputs.mean()
            return outputs[..., index].mean()
        arr = np.asarray(outputs, dtype=np.float32)
        if arr.ndim == 1:
            return float(np.mean(arr))
        return float(np.mean(arr[..., index]))

    return _metric


def default_scalar_metric(outputs: Any) -> Any:
    """Automatic scalar objective for arbitrary 1D, binary, or multi-class outputs."""
    if _is_torch_tensor(outputs):
        if outputs.ndim >= 2 and outputs.shape[-1] >= 2:
            return (outputs[..., -1] - outputs[..., 0]).mean()
        return outputs.mean()
    arr = np.asarray(outputs, dtype=np.float32)
    if arr.ndim >= 2 and arr.shape[-1] >= 2:
        return float(np.mean(arr[..., -1] - arr[..., 0]))
    return float(np.mean(arr))
