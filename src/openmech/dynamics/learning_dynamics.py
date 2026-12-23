"""Developmental Interpretability & Longitudinal Learning Dynamics.

Tracks how internal representations and circuits emerge across training checkpoints:
  - `linear_cka`: Centered Kernel Alignment similarity across layers or training steps
  - `effective_rank`: Spectral-entropy effective matrix rank tracking circuit condensation / grokking
  - `estimate_empirical_llc`: Local Learning Coefficient proxy (Singular Learning Theory basin degeneracy)
  - `CheckpointTrajectoryAnalyzer`: Automated phase-transition / grokking step detector
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Compute Linear Centered Kernel Alignment (CKA) in [0, 1] between two representation matrices."""
    X_arr = np.asarray(X, dtype=np.float64)
    Y_arr = np.asarray(Y, dtype=np.float64)
    X_arr = X_arr.reshape(X_arr.shape[0], -1)
    Y_arr = Y_arr.reshape(Y_arr.shape[0], -1)
    Xc = X_arr - X_arr.mean(axis=0, keepdims=True)
    Yc = Y_arr - Y_arr.mean(axis=0, keepdims=True)

    hsic_xy = float(np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2)
    hsic_xx = float(np.linalg.norm(Xc.T @ Xc, ord="fro"))
    hsic_yy = float(np.linalg.norm(Yc.T @ Yc, ord="fro"))
    denom = hsic_xx * hsic_yy
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(hsic_xy / denom, 0.0, 1.0))


def effective_rank(matrix: np.ndarray) -> float:
    """Roy & Vetterli spectral-entropy effective rank exp(-sum p_i log p_i) of a weight or activation matrix."""
    M = np.asarray(matrix, dtype=np.float64)
    if M.ndim > 2:
        M = M.reshape(M.shape[0], -1)
    s = np.linalg.svd(M, compute_uv=False)
    s_pos = s[s > 1e-12]
    if s_pos.size == 0:
        return 0.0
    p = s_pos / np.sum(s_pos)
    entropy = -float(np.sum(p * np.log(p)))
    return float(np.exp(entropy))


def estimate_empirical_llc(
    loss_fn: Callable[[np.ndarray], float],
    weights: np.ndarray,
    gamma: float = 10.0,
    num_samples: int = 48,
    seed: int = 42,
) -> float:
    """Estimate a localized Singular Learning Theory Local Learning Coefficient (LLC) proxy.

    Samples from a localized Gaussian posterior around `weights` and measures expected excess loss
    scaled by localization strength `gamma`, capturing effective non-degenerate parameter dimensionality.
    """
    w0 = np.asarray(weights, dtype=np.float64)
    base_loss = float(loss_fn(w0))
    rng = np.random.default_rng(seed)
    sigma = 1.0 / np.sqrt(max(1e-6, gamma))

    excess_losses: list[float] = []
    for _ in range(max(4, num_samples)):
        pert = w0 + rng.normal(0.0, sigma, size=w0.shape)
        l_val = max(base_loss, float(loss_fn(pert)))
        excess_losses.append(l_val - base_loss)

    # Under quadratic/singular basin approximation E[L(w) - L(w*)] ~ lambda / beta -> lambda ~ gamma * E[delta L]
    return float(gamma * np.mean(excess_losses))


class CheckpointTrajectoryAnalyzer:
    """Longitudinal tracker detecting phase transitions (grokking, induction head formation) across checkpoints."""

    def __init__(self) -> None:
        self.steps: list[int] = []
        self.representations: list[np.ndarray] = []
        self.weights: list[np.ndarray] = []
        self.val_losses: list[float] = []

    def record(
        self,
        step: int,
        representation: np.ndarray,
        weight_matrix: np.ndarray | None = None,
        val_loss: float | None = None,
    ) -> None:
        self.steps.append(int(step))
        self.representations.append(np.asarray(representation, dtype=np.float32).copy())
        if weight_matrix is not None:
            self.weights.append(np.asarray(weight_matrix, dtype=np.float32).copy())
        if val_loss is not None:
            self.val_losses.append(float(val_loss))

    def analyze(self) -> dict[str, Any]:
        if len(self.steps) < 2:
            raise ValueError("Record at least 2 checkpoints to analyze learning dynamics.")

        step_velocities: list[float] = []
        cka_to_final: list[float] = []
        final_rep = self.representations[-1]

        for i in range(len(self.representations)):
            cka_to_final.append(linear_cka(self.representations[i], final_rep))
            if i > 0:
                drift = 1.0 - linear_cka(self.representations[i - 1], self.representations[i])
                dt = max(1, self.steps[i] - self.steps[i - 1])
                step_velocities.append(drift / float(dt))

        ranks = [effective_rank(w) for w in self.weights]
        max_vel_idx = int(np.argmax(step_velocities))
        phase_transition_step = self.steps[max_vel_idx + 1]

        return {
            "steps": self.steps,
            "cka_similarity_to_final": cka_to_final,
            "representation_drift_velocities": step_velocities,
            "effective_weight_ranks": ranks,
            "detected_phase_transition_step": phase_transition_step,
            "max_drift_velocity": float(step_velocities[max_vel_idx]),
        }
