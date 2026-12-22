"""Next-Generation Sparse Autoencoders: TopK, BatchTopK, JumpReLU, and Matryoshka SAEs.

Includes unit-norm decoder projection, pre-encoder bias centering, dead-latent tracking,
auxiliary ghost-residual resampling, and automatic dense-probe / random-subspace benchmarking.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from openmech.features.baselines import DenseLinearProbe, compute_representation_baselines


class BaseSAE:
    """Common interface and vectorized/PyTorch training engine for Sparse Autoencoders."""

    def __init__(self, input_dim: int, dict_size: int, seed: int = 42) -> None:
        self.input_dim = int(input_dim)
        self.dict_size = int(dict_size)
        rng = np.random.default_rng(seed)
        w_dec = rng.normal(0.0, 1.0, size=(self.dict_size, self.input_dim)).astype(np.float32)
        w_dec /= np.linalg.norm(w_dec, axis=1, keepdims=True) + 1e-8
        self.W_dec = w_dec
        self.W_enc = w_dec.T.copy()  # Tied-transpose initialization prevents early dead latents
        self.b_enc = np.zeros(self.dict_size, dtype=np.float32)
        self.b_dec = np.zeros(self.input_dim, dtype=np.float32)
        self.dead_feature_mask = np.zeros(self.dict_size, dtype=bool)
        self.loss_history_: list[float] = []

    def _normalize_decoder(self) -> None:
        norms = np.linalg.norm(self.W_dec, axis=1, keepdims=True) + 1e-8
        self.W_dec = (self.W_dec / norms).astype(np.float32)

    def pre_acts(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        centered = X_arr - self.b_dec
        return (centered @ self.W_enc + self.b_enc).astype(np.float32)

    def encode(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def decode(self, z: np.ndarray) -> np.ndarray:
        return (np.asarray(z, dtype=np.float32) @ self.W_dec + self.b_dec).astype(np.float32)

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = self.encode(X)
        x_hat = self.decode(z)
        return x_hat, z


class TopKSAE(BaseSAE):
    """Exact per-sample Top-K Sparse Autoencoder eliminating L1 shrinkage bias."""

    def __init__(self, input_dim: int, dict_size: int, k: int = 8, seed: int = 42) -> None:
        super().__init__(input_dim=input_dim, dict_size=dict_size, seed=seed)
        self.k = min(max(1, int(k)), self.dict_size)

    def encode(self, X: np.ndarray) -> np.ndarray:
        h = np.maximum(0.0, self.pre_acts(X))
        if self.k >= self.dict_size:
            return h
        z = np.zeros_like(h)
        topk_idx = np.argpartition(h, -self.k, axis=-1)[..., -self.k :]
        rows = np.arange(h.shape[0])[:, None]
        z[rows, topk_idx] = h[rows, topk_idx]
        return z

    def fit(self, X: np.ndarray, epochs: int = 40, lr: float = 3e-2, batch_size: int = 64) -> TopKSAE:
        _train_sae_autograd_or_numpy(self, X, epochs=epochs, lr=lr, batch_size=batch_size, mode="topk")
        return self


class BatchTopKSAE(BaseSAE):
    """BatchTopK SAE allocating a dynamic sparsity budget (B * k) across easy and complex samples."""

    def __init__(self, input_dim: int, dict_size: int, k: int = 8, seed: int = 42) -> None:
        super().__init__(input_dim=input_dim, dict_size=dict_size, seed=seed)
        self.k = min(max(1, int(k)), self.dict_size)
        self.eval_threshold_: float = 0.0

    def encode(self, X: np.ndarray, use_batch_topk: bool = False) -> np.ndarray:
        h = np.maximum(0.0, self.pre_acts(X))
        if use_batch_topk or self.eval_threshold_ <= 0.0:
            budget = min(h.size, h.shape[0] * self.k)
            flat = h.reshape(-1)
            if budget >= flat.size:
                return h
            idx = np.argpartition(flat, -budget)[-budget:]
            out = np.zeros_like(flat)
            out[idx] = flat[idx]
            active_vals = flat[idx]
            positive_active = active_vals[active_vals > 0]
            if positive_active.size > 0:
                self.eval_threshold_ = float(np.min(positive_active))
            return out.reshape(h.shape)
        return np.where(h >= self.eval_threshold_, h, 0.0).astype(np.float32)

    def fit(self, X: np.ndarray, epochs: int = 40, lr: float = 3e-2, batch_size: int = 64) -> BatchTopKSAE:
        _train_sae_autograd_or_numpy(self, X, epochs=epochs, lr=lr, batch_size=batch_size, mode="batch_topk")
        return self


class JumpReLUSAE(BaseSAE):
    """JumpReLU SAE with learnable per-feature activation thresholds theta_i > 0."""

    def __init__(
        self,
        input_dim: int,
        dict_size: int,
        init_threshold: float = 0.15,
        l0_coeff: float = 1e-3,
        seed: int = 42,
    ) -> None:
        super().__init__(input_dim=input_dim, dict_size=dict_size, seed=seed)
        self.log_threshold = np.full(self.dict_size, np.log(max(1e-4, init_threshold)), dtype=np.float32)
        self.l0_coeff = float(l0_coeff)

    @property
    def threshold(self) -> np.ndarray:
        return np.exp(self.log_threshold).astype(np.float32)

    def encode(self, X: np.ndarray) -> np.ndarray:
        h = self.pre_acts(X)
        theta = self.threshold[None, :]
        return np.where(h > theta, h, 0.0).astype(np.float32)

    def fit(self, X: np.ndarray, epochs: int = 40, lr: float = 3e-2, batch_size: int = 64) -> JumpReLUSAE:
        _train_sae_autograd_or_numpy(self, X, epochs=epochs, lr=lr, batch_size=batch_size, mode="jumprelu")
        return self


class MatryoshkaSAE(TopKSAE):
    """Matryoshka TopK Sparse Autoencoder learning nested multi-granularity feature prefixes.

    Optimizes reconstruction simultaneously across nested dictionary slices [M_1, M_2, ..., M],
    preventing high-frequency child features from absorbing general parent concept directions.
    """

    def __init__(
        self,
        input_dim: int,
        dict_size: int,
        k: int = 8,
        nested_prefixes: list[int] | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__(input_dim=input_dim, dict_size=dict_size, k=k, seed=seed)
        if nested_prefixes is None:
            p1 = max(2, dict_size // 4)
            p2 = max(p1 + 1, dict_size // 2)
            nested_prefixes = sorted({p1, p2, dict_size})
        self.nested_prefixes = [min(int(p), dict_size) for p in nested_prefixes if int(p) > 0]
        if self.dict_size not in self.nested_prefixes:
            self.nested_prefixes.append(self.dict_size)

    def decode_prefix(self, z: np.ndarray, prefix_len: int) -> np.ndarray:
        m = min(prefix_len, self.dict_size)
        return (z[:, :m] @ self.W_dec[:m] + self.b_dec).astype(np.float32)

    def fit(self, X: np.ndarray, epochs: int = 40, lr: float = 3e-2, batch_size: int = 64) -> MatryoshkaSAE:
        _train_sae_autograd_or_numpy(self, X, epochs=epochs, lr=lr, batch_size=batch_size, mode="matryoshka")
        return self


def _train_sae_autograd_or_numpy(
    sae: BaseSAE,
    X: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    mode: str,
) -> None:
    X_arr = np.asarray(X, dtype=np.float32)
    if X_arr.ndim > 2:
        X_arr = X_arr.reshape(-1, X_arr.shape[-1])
    n = X_arr.shape[0]
    sae.b_dec = X_arr.mean(axis=0).astype(np.float32)

    try:
        import torch

        device = torch.device("cpu")
        data_t = torch.as_tensor(X_arr, dtype=torch.float32, device=device)
        W_enc = torch.nn.Parameter(torch.as_tensor(sae.W_enc, device=device))
        b_enc = torch.nn.Parameter(torch.as_tensor(sae.b_enc, device=device))
        W_dec = torch.nn.Parameter(torch.as_tensor(sae.W_dec, device=device))
        b_dec = torch.nn.Parameter(torch.as_tensor(sae.b_dec, device=device))
        params = [W_enc, b_enc, W_dec, b_dec]

        log_theta = None
        if isinstance(sae, JumpReLUSAE):
            log_theta = torch.nn.Parameter(torch.as_tensor(sae.log_threshold, device=device))
            params.append(log_theta)

        opt = torch.optim.Adam(params, lr=lr)
        fired_counts = torch.zeros(sae.dict_size, device=device)

        for _ in range(max(1, epochs)):
            perm = torch.randperm(n, device=device)
            epoch_loss = 0.0
            steps = 0
            for start in range(0, n, max(1, batch_size)):
                batch = data_t[perm[start : start + batch_size]]
                opt.zero_grad()

                with torch.no_grad():
                    W_dec.data = W_dec.data / (W_dec.data.norm(dim=1, keepdim=True) + 1e-8)

                h = (batch - b_dec) @ W_enc + b_enc

                if mode in ("topk", "matryoshka"):
                    assert isinstance(sae, TopKSAE)
                    h_relu = torch.relu(h)
                    vals, idx = torch.topk(h_relu, k=sae.k, dim=-1)
                    z = torch.zeros_like(h_relu).scatter_(-1, idx, vals)
                elif mode == "batch_topk":
                    assert isinstance(sae, BatchTopKSAE)
                    h_relu = torch.relu(h)
                    budget = min(h_relu.numel(), batch.shape[0] * sae.k)
                    flat = h_relu.reshape(-1)
                    vals, idx = torch.topk(flat, k=budget)
                    z = torch.zeros_like(flat).scatter_(0, idx, vals).reshape_as(h_relu)
                elif mode == "jumprelu":
                    assert isinstance(sae, JumpReLUSAE) and log_theta is not None
                    theta = torch.exp(log_theta).unsqueeze(0)
                    # Straight-through smoothed step gate for threshold learning
                    bandwidth = 0.1
                    soft_gate = torch.sigmoid((h - theta) / bandwidth)
                    hard_gate = (h > theta).float()
                    gate = hard_gate + (soft_gate - soft_gate.detach())
                    z = torch.relu(h) * gate
                else:
                    raise ValueError(f"Unknown training mode: {mode}")

                fired_counts += (z > 0).float().sum(dim=0).detach()

                if mode == "matryoshka":
                    assert isinstance(sae, MatryoshkaSAE)
                    loss = torch.tensor(0.0, device=device)
                    for m in sae.nested_prefixes:
                        recon_m = z[:, :m] @ W_dec[:m] + b_dec
                        loss = loss + torch.mean((batch - recon_m) ** 2) / float(len(sae.nested_prefixes))
                else:
                    recon = z @ W_dec + b_dec
                    loss = torch.mean((batch - recon) ** 2)
                    if mode == "jumprelu" and log_theta is not None:
                        assert isinstance(sae, JumpReLUSAE)
                        theta = torch.exp(log_theta).unsqueeze(0)
                        l0_surrogate = torch.sigmoid((h - theta) / 0.1).sum(dim=-1).mean()
                        loss = loss + sae.l0_coeff * l0_surrogate

                # Auxiliary ghost-residual penalty to revive dead latents
                dead_mask = fired_counts == 0
                if torch.any(dead_mask):
                    with torch.no_grad():
                        residual = (batch - (z @ W_dec + b_dec)).detach()
                    ghost_z = torch.relu(h[:, dead_mask])
                    ghost_recon = ghost_z @ W_dec[dead_mask]
                    loss = loss + 0.1 * torch.mean((residual - ghost_recon) ** 2)

                loss.backward()
                opt.step()
                epoch_loss += float(loss.item())
                steps += 1

            sae.loss_history_.append(epoch_loss / max(1, steps))

        with torch.no_grad():
            W_dec.data = W_dec.data / (W_dec.data.norm(dim=1, keepdim=True) + 1e-8)

        sae.W_enc = W_enc.detach().cpu().numpy().astype(np.float32)
        sae.b_enc = b_enc.detach().cpu().numpy().astype(np.float32)
        sae.W_dec = W_dec.detach().cpu().numpy().astype(np.float32)
        sae.b_dec = b_dec.detach().cpu().numpy().astype(np.float32)
        if log_theta is not None and isinstance(sae, JumpReLUSAE):
            sae.log_threshold = log_theta.detach().cpu().numpy().astype(np.float32)
        if isinstance(sae, BatchTopKSAE):
            _ = sae.encode(X_arr, use_batch_topk=True)
        sae.dead_feature_mask = (fired_counts.detach().cpu().numpy() == 0)
    except ImportError:
        # Pure-NumPy gradient descent fallback when PyTorch is not installed
        rng = np.random.default_rng(0)
        fired_total = np.zeros(sae.dict_size, dtype=np.float32)
        for _ in range(max(1, epochs)):
            perm = rng.permutation(n)
            epoch_loss = 0.0
            steps = 0
            for start in range(0, n, max(1, batch_size)):
                batch = X_arr[perm[start : start + batch_size]]
                x_hat, z = sae.forward(batch)
                err = x_hat - batch  # (B, D)
                bsz = float(batch.shape[0])
                grad_W_dec = (z.T @ err) / bsz
                grad_z = err @ sae.W_dec.T
                active = (z > 0).astype(np.float32)
                fired_total += active.sum(axis=0)
                grad_h = grad_z * active
                grad_W_enc = ((batch - sae.b_dec).T @ grad_h) / bsz
                grad_b_enc = grad_h.mean(axis=0)

                sae.W_dec -= lr * grad_W_dec
                sae._normalize_decoder()
                sae.W_enc -= lr * grad_W_enc
                sae.b_enc -= lr * grad_b_enc
                epoch_loss += float(np.mean(np.square(err)))
                steps += 1
            sae.loss_history_.append(epoch_loss / max(1, steps))
        sae.dead_feature_mask = fired_total == 0


def evaluate_feature_dictionary(
    sae: BaseSAE,
    X: np.ndarray,
    concept_labels: np.ndarray | None = None,
    baseline_k: int | None = None,
) -> dict[str, Any]:
    """Evaluate SAE reconstruction, sparsity, dead-feature rate, and mandatory probe baselines."""
    X_arr = np.asarray(X, dtype=np.float32)
    if X_arr.ndim > 2:
        X_arr = X_arr.reshape(-1, X_arr.shape[-1])

    x_hat, z = sae.forward(X_arr)
    centered = X_arr - X_arr.mean(axis=0, keepdims=True)
    total_var = float(np.sum(np.square(centered))) + 1e-12
    mse = float(np.mean(np.square(X_arr - x_hat)))
    r2 = float(1.0 - float(np.sum(np.square(X_arr - x_hat))) / total_var)
    l0 = float(np.mean(np.sum(z > 0, axis=-1)))
    dead_frac = float(np.mean(np.sum(z > 0, axis=0) == 0))

    k_ref = baseline_k or max(1, int(round(l0)))
    baselines = compute_representation_baselines(X_arr, y=concept_labels, k=k_ref)

    report: dict[str, Any] = {
        "mse_reconstruction": mse,
        "r2_reconstruction": r2,
        "mean_l0_active_features": l0,
        "dead_feature_fraction": dead_frac,
        "dict_size": sae.dict_size,
        "baselines": baselines,
    }

    if concept_labels is not None and len(np.unique(concept_labels)) >= 2:
        # Sparse 1-feature & linear probe accuracy on SAE latents
        report["sae_sparse_probe_acc"] = DenseLinearProbe().fit(z, concept_labels).score(z, concept_labels)
        y_bin = (np.asarray(concept_labels).ravel() > 0).astype(float)
        y_cent = y_bin - y_bin.mean()
        z_cent = z - z.mean(axis=0, keepdims=True)
        corrs = np.abs((z_cent.T @ y_cent) / (np.linalg.norm(z_cent, axis=0) * np.linalg.norm(y_cent) + 1e-8))
        best_feat = int(np.argmax(corrs))
        report["top_monosemantic_feature_idx"] = best_feat
        report["top_monosemantic_feature_corr"] = float(corrs[best_feat])

    return report
