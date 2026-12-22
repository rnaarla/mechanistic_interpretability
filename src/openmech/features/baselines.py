"""Mandatory Statistical & Representational Baselines (Dense Probe, Diff-in-Means, PCA, Random).

Implements the 2026 interpretability standard: 'No SAE or circuit claim without a dense linear probe
and a random subspace control.'
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DenseLinearProbe:
    """Fast L2-regularized closed-form linear classifier probe with holdout evaluation."""

    reg: float = 1e-2
    weights_: np.ndarray | None = None
    bias_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> DenseLinearProbe:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        targets = np.where(y_arr > 0, 1.0, -1.0)
        n, d = X_arr.shape
        X_aug = np.hstack([X_arr, np.ones((n, 1), dtype=np.float64)])
        reg_mat = self.reg * np.eye(d + 1, dtype=np.float64)
        reg_mat[-1, -1] = 0.0
        sol = np.linalg.solve(X_aug.T @ X_aug + reg_mat, X_aug.T @ targets)
        self.weights_ = sol[:-1].astype(np.float32)
        self.bias_ = float(sol[-1])
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("DenseLinearProbe must be fit before calling decision_function.")
        return (np.asarray(X, dtype=np.float32) @ self.weights_ + self.bias_).astype(np.float32)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        preds = (self.decision_function(X) >= 0.0).astype(int)
        y_bin = (np.asarray(y).ravel() > 0).astype(int)
        return float(np.mean(preds == y_bin))


@dataclass
class DifferenceInMeans:
    """Contrastive class-centroid direction vector (mu_pos - mu_neg)."""

    direction_: np.ndarray | None = None
    threshold_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> DifferenceInMeans:
        X_arr = np.asarray(X, dtype=np.float32)
        mask = np.asarray(y).ravel() > 0
        pos_mean = X_arr[mask].mean(axis=0) if np.any(mask) else np.zeros(X_arr.shape[1], dtype=np.float32)
        neg_mean = X_arr[~mask].mean(axis=0) if np.any(~mask) else np.zeros(X_arr.shape[1], dtype=np.float32)
        diff = pos_mean - neg_mean
        norm = float(np.linalg.norm(diff)) + 1e-8
        self.direction_ = (diff / norm).astype(np.float32)
        midpoint = 0.5 * (pos_mean + neg_mean)
        self.threshold_ = float(np.dot(midpoint, self.direction_))
        return self

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        if self.direction_ is None:
            raise RuntimeError("DifferenceInMeans must be fit first.")
        proj = np.asarray(X, dtype=np.float32) @ self.direction_
        preds = (proj >= self.threshold_).astype(int)
        y_bin = (np.asarray(y).ravel() > 0).astype(int)
        return float(np.mean(preds == y_bin))


def pca_subspace_r2(X: np.ndarray, k: int) -> tuple[float, np.ndarray]:
    """Return reconstruction R^2 and top-k orthonormal principal components."""
    X_arr = np.asarray(X, dtype=np.float32)
    mean = X_arr.mean(axis=0, keepdims=True)
    centered = X_arr - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    k_eff = min(max(1, k), vt.shape[0])
    basis = vt[:k_eff]
    recon = (centered @ basis.T) @ basis + mean
    total_var = float(np.sum(np.square(centered))) + 1e-12
    err_var = float(np.sum(np.square(X_arr - recon)))
    return float(1.0 - err_var / total_var), basis.astype(np.float32)


def random_subspace_r2_and_probe(X: np.ndarray, y: np.ndarray | None, k: int, seed: int = 0) -> dict[str, float]:
    """Orthonormal random k-subspace control baseline."""
    X_arr = np.asarray(X, dtype=np.float32)
    d = X_arr.shape[1]
    k_eff = min(max(1, k), d)
    rng = np.random.default_rng(seed)
    rand_mat = rng.normal(size=(d, k_eff)).astype(np.float32)
    q, _ = np.linalg.qr(rand_mat)
    basis = q.T  # (k_eff, d)

    mean = X_arr.mean(axis=0, keepdims=True)
    centered = X_arr - mean
    proj_coords = centered @ basis.T
    recon = proj_coords @ basis + mean
    total_var = float(np.sum(np.square(centered))) + 1e-12
    r2 = float(1.0 - float(np.sum(np.square(X_arr - recon))) / total_var)

    result = {"random_subspace_r2": r2}
    if y is not None and len(np.unique(y)) >= 2:
        result["random_subspace_probe_acc"] = _split_probe_score(proj_coords, y)
    return result


def _split_probe_score(X: np.ndarray, y: np.ndarray) -> float:
    n = len(X)
    if n < 8:
        return DenseLinearProbe().fit(X, y).score(X, y)
    rng = np.random.default_rng(123)
    perm = rng.permutation(n)
    split = max(4, int(0.75 * n))
    train_idx, test_idx = perm[:split], perm[split:]
    if len(np.unique(y[train_idx])) < 2 or len(test_idx) == 0:
        return DenseLinearProbe().fit(X, y).score(X, y)
    probe = DenseLinearProbe().fit(X[train_idx], y[train_idx])
    return probe.score(X[test_idx], y[test_idx])


def compute_representation_baselines(
    X: np.ndarray,
    y: np.ndarray | None = None,
    k: int = 4,
) -> dict[str, float]:
    """Compute Dense Linear Probe, Difference-in-Means, PCA-k, and Random-k baselines."""
    X_arr = np.asarray(X, dtype=np.float32)
    if X_arr.ndim > 2:
        X_arr = X_arr.reshape(X_arr.shape[0], -1)

    pca_r2, pca_basis = pca_subspace_r2(X_arr, k=k)
    results: dict[str, float] = {"pca_k_r2": pca_r2}
    results.update(random_subspace_r2_and_probe(X_arr, y=y, k=k))

    if y is not None and len(np.unique(y)) >= 2:
        results["dense_linear_probe_acc"] = _split_probe_score(X_arr, y)
        results["diff_in_means_acc"] = DifferenceInMeans().fit(X_arr, y).score(X_arr, y)
        pca_coords = (X_arr - X_arr.mean(axis=0, keepdims=True)) @ pca_basis.T
        results["pca_k_probe_acc"] = _split_probe_score(pca_coords, y)

    return results
