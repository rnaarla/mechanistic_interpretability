"""Causal Model Control: LEACE Concept Erasure, Contrastive Activation Addition (CAA), and Subspace Steering.

- `LEACEEraser`: Closed-form Least-Squares Concept Erasure (Belrose et al.) that provably removes all
  linear predictability of protected/spurious concept Z from hidden representations X (Cov(P X, Z) = 0)
  with minimal L2 distortion.
- `ContrastiveActivationAddition`: Extracts calibrated steering vectors from positive/negative pairs.
- `SubspaceBottleneckSteerer`: Discovers Delta-sensitive / high-variance activation subspaces (as in
  Mamba/SSM steering) and produces ready-to-run `InterventionSpec` hooks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openmech.core.hooks import InterventionSpec


@dataclass
class LEACEEraser:
    """Closed-form Least-Squares Concept Erasure (LEACE) oblique projection."""

    reg: float = 1e-5
    projection_matrix_: np.ndarray | None = None
    mean_x_: np.ndarray | None = None

    def fit(self, X: np.ndarray, Z: np.ndarray) -> LEACEEraser:
        """Fit oblique whitening projection P such that Cov(P X, Z) == 0 with minimal ||P X - X||_2."""
        X_arr = np.asarray(X, dtype=np.float64)
        Z_arr = np.asarray(Z, dtype=np.float64)
        if Z_arr.ndim == 1:
            # One-hot encode multi-class labels or keep 1D binary/continuous
            uniq = np.unique(Z_arr)
            if len(uniq) > 2 and np.all(np.equal(np.mod(uniq, 1), 0)):
                Z_oh = np.zeros((len(Z_arr), len(uniq)), dtype=np.float64)
                for idx, val in enumerate(uniq):
                    Z_oh[:, idx] = (Z_arr == val).astype(np.float64)
                Z_arr = Z_oh
            else:
                Z_arr = Z_arr[:, None]

        n, d = X_arr.shape
        self.mean_x_ = X_arr.mean(axis=0).astype(np.float32)
        Xc = X_arr - X_arr.mean(axis=0, keepdims=True)
        Zc = Z_arr - Z_arr.mean(axis=0, keepdims=True)

        sigma_xx = (Xc.T @ Xc) / max(1, n - 1) + self.reg * np.eye(d, dtype=np.float64)
        sigma_xz = (Xc.T @ Zc) / max(1, n - 1)  # (d, k)

        # Symmetric inverse square root and square root via eigendecomposition of SPD Sigma_XX
        eigvals, eigvecs = np.linalg.eigh(sigma_xx)
        eigvals = np.maximum(eigvals, 1e-8)
        sigma_half = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T
        sigma_inv_half = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T

        whitened_cross = sigma_inv_half @ sigma_xz  # (d, k)
        u, s, _ = np.linalg.svd(whitened_cross, full_matrices=False)
        rank_mask = s > 1e-7
        if not np.any(rank_mask):
            self.projection_matrix_ = np.eye(d, dtype=np.float32)
            return self

        u_active = u[:, rank_mask]  # Orthonormal basis of concept subspace in whitened space
        orth_proj_whitened = u_active @ u_active.T
        # Oblique projection in original representation space: P = I - Sigma^{1/2} (U U^T) Sigma^{-1/2}
        P = np.eye(d, dtype=np.float64) - sigma_half @ orth_proj_whitened @ sigma_inv_half
        self.projection_matrix_ = P.astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.projection_matrix_ is None or self.mean_x_ is None:
            raise RuntimeError("LEACEEraser must be fit before calling transform.")
        X_arr = np.asarray(X, dtype=np.float32)
        return ((X_arr - self.mean_x_) @ self.projection_matrix_.T + self.mean_x_).astype(np.float32)

    def max_covariance_leakage(self, X: np.ndarray, Z: np.ndarray) -> float:
        """Compute Frobenius norm of cross-covariance ||Cov(X, Z)||_F to verify concept erasure."""
        X_arr = np.asarray(X, dtype=np.float64)
        Z_arr = np.asarray(Z, dtype=np.float64)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr[:, None]
        Xc = X_arr - X_arr.mean(axis=0, keepdims=True)
        Zc = Z_arr - Z_arr.mean(axis=0, keepdims=True)
        cov = (Xc.T @ Zc) / max(1, len(X_arr) - 1)
        return float(np.linalg.norm(cov))

    def to_intervention(self, node_id: str) -> InterventionSpec:
        if self.projection_matrix_ is None:
            raise RuntimeError("LEACEEraser must be fit before creating an InterventionSpec.")
        return InterventionSpec(
            node_id=node_id,
            mode="project_erase",
            projection=self.projection_matrix_,
            metadata={"method": "LEACE"},
        )


@dataclass
class ContrastiveActivationAddition:
    """Contrastive Activation Addition (CAA) steering vector extractor."""

    normalize: bool = True
    steering_vector_: np.ndarray | None = None

    def fit(self, positive_activations: np.ndarray, negative_activations: np.ndarray) -> ContrastiveActivationAddition:
        pos = np.asarray(positive_activations, dtype=np.float32)
        neg = np.asarray(negative_activations, dtype=np.float32)
        pos_mean = pos.reshape(-1, pos.shape[-1]).mean(axis=0)
        neg_mean = neg.reshape(-1, neg.shape[-1]).mean(axis=0)
        vec = pos_mean - neg_mean
        if self.normalize:
            vec = vec / (float(np.linalg.norm(vec)) + 1e-8)
        self.steering_vector_ = vec.astype(np.float32)
        return self

    def to_intervention(self, node_id: str, scale: float = 1.0) -> InterventionSpec:
        if self.steering_vector_ is None:
            raise RuntimeError("ContrastiveActivationAddition must be fit first.")
        return InterventionSpec(
            node_id=node_id,
            mode="add_vector",
            value=self.steering_vector_,
            scale=float(scale),
            metadata={"method": "CAA"},
        )


@dataclass
class SubspaceBottleneckSteerer:
    """Identifies high-variance / Delta-sensitive activation subspaces (e.g. for SSMs / Mamba)."""

    subspace_dim: int = 4
    basis_: np.ndarray | None = None
    singular_values_: np.ndarray | None = None

    def fit(self, activations: np.ndarray, delta_updates: np.ndarray | None = None) -> SubspaceBottleneckSteerer:
        """Extract dominant variance subspace (weighted by state-update sensitivity if provided)."""
        acts = np.asarray(activations, dtype=np.float32)
        acts_2d = acts.reshape(-1, acts.shape[-1])
        centered = acts_2d - acts_2d.mean(axis=0, keepdims=True)
        if delta_updates is not None:
            deltas = np.asarray(delta_updates, dtype=np.float32).reshape(-1, acts.shape[-1])
            weights = np.std(deltas, axis=0, keepdims=True) + 1e-6
            centered = centered * weights
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(max(1, self.subspace_dim), vt.shape[0])
        self.basis_ = vt[:k].astype(np.float32)
        self.singular_values_ = s[:k].astype(np.float32)
        return self

    def to_intervention(self, node_id: str, scale: float = 2.0) -> InterventionSpec:
        if self.basis_ is None:
            raise RuntimeError("SubspaceBottleneckSteerer must be fit first.")
        return InterventionSpec(
            node_id=node_id,
            mode="scale_subspace",
            subspace=self.basis_,
            scale=float(scale),
            metadata={"method": "SubspaceBottleneckSteering"},
        )
