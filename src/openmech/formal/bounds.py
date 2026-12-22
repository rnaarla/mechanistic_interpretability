"""Formal Verification via Interval Bound Propagation (IBP) for Piecewise-Linear ReLU Networks & Trees.

Propagates exact closed intervals [x - eps, x + eps] through affine weight layers (with last-layer
class-difference fusion for tighter margins) and decision-tree split hyper-rectangles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class VerificationCertificate:
    """Sound mathematical certificate of output bounds and classification invariance under L_inf ball."""

    certified: bool
    margin: float
    epsilon: float
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    expected_class: int | None = None


@dataclass
class LinearReLUNetwork:
    """Explicit stack of affine layers W_i (out_dim, in_dim), b_i (out_dim,) separated by ReLU."""

    weights: list[np.ndarray]
    biases: list[np.ndarray]

    @classmethod
    def from_pytorch_sequential(cls, module: Any) -> LinearReLUNetwork:
        import torch.nn as nn

        weights: list[np.ndarray] = []
        biases: list[np.ndarray] = []
        for layer in module.modules():
            if layer is module:
                continue
            if isinstance(layer, nn.Linear):
                w = layer.weight.detach().cpu().numpy().astype(np.float32)
                b = (
                    layer.bias.detach().cpu().numpy().astype(np.float32)
                    if layer.bias is not None
                    else np.zeros(w.shape[0], dtype=np.float32)
                )
                weights.append(w)
                biases.append(b)
            elif not isinstance(layer, nn.ReLU):
                raise TypeError(
                    f"LinearReLUNetwork.from_pytorch_sequential supports Linear + ReLU, got {type(layer).__name__}."
                )
        if not weights:
            raise ValueError("No nn.Linear layers found in provided PyTorch module.")
        return cls(weights=weights, biases=biases)

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, dtype=np.float32)
        for idx, (W, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            h = h @ W.T + b
            if idx < len(self.weights) - 1:
                h = np.maximum(0.0, h)
        return h


class IntervalVerifier:
    """Sound Interval Bound Propagation (IBP) formal verifier for ReLU networks and Decision Trees."""

    def __init__(self, network: LinearReLUNetwork | None = None) -> None:
        self.network = network

    def propagate_intervals(self, lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.network is None:
            raise ValueError("IntervalVerifier requires a LinearReLUNetwork for neural interval propagation.")
        lo = np.asarray(lower, dtype=np.float64)
        hi = np.asarray(upper, dtype=np.float64)

        num_layers = len(self.network.weights)
        for idx, (W, b) in enumerate(zip(self.network.weights, self.network.biases, strict=True)):
            W64 = np.asarray(W, dtype=np.float64)
            b64 = np.asarray(b, dtype=np.float64)
            W_pos = np.maximum(W64, 0.0)
            W_neg = np.minimum(W64, 0.0)
            next_lo = lo @ W_pos.T + hi @ W_neg.T + b64
            next_hi = hi @ W_pos.T + lo @ W_neg.T + b64
            if idx < num_layers - 1:
                next_lo = np.maximum(0.0, next_lo)
                next_hi = np.maximum(0.0, next_hi)
            lo, hi = next_lo, next_hi

        return lo.astype(np.float32), hi.astype(np.float32)

    def verify_robustness(
        self,
        x: np.ndarray,
        epsilon: float,
        expected_class: int | None = None,
    ) -> VerificationCertificate:
        """Certify that argmax_c f(x') == expected_class for all ||x' - x||_inf <= epsilon.

        Fuses the final linear layer with pairwise margin vectors (e_{expected} - e_j) to avoid
        dependency-loss looseness at the logit layer.
        """
        if self.network is None:
            raise ValueError("IntervalVerifier requires a LinearReLUNetwork.")
        x_arr = np.asarray(x, dtype=np.float32).ravel()
        clean_logits = self.network.forward(x_arr)
        target_c = int(np.argmax(clean_logits)) if expected_class is None else int(expected_class)

        lo = (x_arr - float(epsilon)).astype(np.float64)
        hi = (x_arr + float(epsilon)).astype(np.float64)

        # Propagate up to penultimate ReLU activation
        for W, b in zip(self.network.weights[:-1], self.network.biases[:-1], strict=True):
            W64 = np.asarray(W, dtype=np.float64)
            b64 = np.asarray(b, dtype=np.float64)
            W_pos = np.maximum(W64, 0.0)
            W_neg = np.minimum(W64, 0.0)
            lo, hi = np.maximum(0.0, lo @ W_pos.T + hi @ W_neg.T + b64), np.maximum(
                0.0, hi @ W_pos.T + lo @ W_neg.T + b64
            )

        W_last = np.asarray(self.network.weights[-1], dtype=np.float64)
        b_last = np.asarray(self.network.biases[-1], dtype=np.float64)
        out_lo, out_hi = self.propagate_intervals(x_arr - float(epsilon), x_arr + float(epsilon))

        worst_margin = float("inf")
        for j in range(W_last.shape[0]):
            if j == target_c:
                continue
            w_diff = W_last[target_c] - W_last[j]
            b_diff = b_last[target_c] - b_last[j]
            diff_lower = float(
                np.sum(np.maximum(w_diff, 0.0) * lo + np.minimum(w_diff, 0.0) * hi) + b_diff
            )
            worst_margin = min(worst_margin, diff_lower)

        return VerificationCertificate(
            certified=bool(worst_margin > 0.0),
            margin=float(worst_margin),
            epsilon=float(epsilon),
            lower_bounds=out_lo,
            upper_bounds=out_hi,
            expected_class=target_c,
        )

    @staticmethod
    def verify_decision_tree_robustness(
        tree_estimator: Any,
        x: np.ndarray,
        epsilon: float,
    ) -> dict[str, Any]:
        """Exact hyper-rectangle reachability verification over a Scikit-Learn DecisionTree.

        Enumerates all leaves reachable by any x' in [x - epsilon, x + epsilon] in exact arithmetic!
        """
        if not hasattr(tree_estimator, "tree_"):
            raise TypeError("verify_decision_tree_robustness expects a fitted DecisionTree with `tree_`.")
        tree = tree_estimator.tree_
        is_classifier = hasattr(tree_estimator, "classes_")
        x_arr = np.asarray(x, dtype=np.float64).ravel()
        lo = x_arr - float(epsilon)
        hi = x_arr + float(epsilon)
        raw_clean_pred = float(np.asarray(tree_estimator.predict(x_arr[None, :])).ravel()[0])

        reachable_classes: set[int] = set()
        reachable_values: list[float] = []
        reachable_leaves: list[int] = []
        stack = [(0, lo.copy(), hi.copy())]

        while stack:
            nid, box_lo, box_hi = stack.pop()
            left = int(tree.children_left[nid])
            right = int(tree.children_right[nid])
            if left == right:  # Leaf
                reachable_leaves.append(nid)
                leaf_arr = tree.value[nid].ravel()
                if is_classifier:
                    cls_idx = int(np.argmax(leaf_arr))
                    cls_label = int(tree_estimator.classes_[cls_idx])
                    reachable_classes.add(cls_label)
                else:
                    reachable_values.append(float(leaf_arr[0]))
                continue

            f_idx = int(tree.feature[nid])
            thresh = float(tree.threshold[nid])
            if box_lo[f_idx] <= thresh:
                new_hi = box_hi.copy()
                new_hi[f_idx] = min(new_hi[f_idx], thresh)
                stack.append((left, box_lo.copy(), new_hi))
            if box_hi[f_idx] > thresh:
                new_lo = box_lo.copy()
                new_lo[f_idx] = max(new_lo[f_idx], np.nextafter(thresh, float("inf")))
                stack.append((right, new_lo, box_hi.copy()))

        if is_classifier:
            clean_cls = int(raw_clean_pred)
            return {
                "certified_invariant": reachable_classes == {clean_cls},
                "clean_prediction": clean_cls,
                "reachable_classes": sorted(reachable_classes),
                "num_reachable_leaves": len(reachable_leaves),
                "epsilon": float(epsilon),
            }

        min_v = min(reachable_values) if reachable_values else raw_clean_pred
        max_v = max(reachable_values) if reachable_values else raw_clean_pred
        same_sign = (min_v > 0 and max_v > 0) or (min_v < 0 and max_v < 0) or (min_v == max_v)
        return {
            "certified_invariant": bool(same_sign),
            "clean_prediction": raw_clean_pred,
            "output_lower_bound": min_v,
            "output_upper_bound": max_v,
            "num_reachable_leaves": len(reachable_leaves),
            "epsilon": float(epsilon),
        }
