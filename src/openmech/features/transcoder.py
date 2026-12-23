"""Transcoders, Cross-Layer Transcoders (CLTs), and Crosscoders for Model Diffing.

- `Transcoder`: Sparse functional replacement mapping MLP input x -> MLP output y.
- `CrossLayerTranscoder` (CLT): Shared cross-layer sparse features writing linearly into all
  downstream layers, enabling compact feature-to-feature Attribution Graphs (`circuit-tracer` style).
- `Crosscoder`: Joint sparse dictionary across (Base Model, Fine-Tuned/RLHF Model) activations to
  isolate newly added, invariant, and suppressed features during fine-tuning or backdoor injection.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from openmech.core.ir import Circuit, ComputationGraph, Edge, Node


class Transcoder:
    """Sparse MLP replacement mapping input x_in (N, D_in) -> output y_out (N, D_out)."""

    def __init__(self, input_dim: int, output_dim: int, dict_size: int, k: int = 8, seed: int = 42) -> None:
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.dict_size = int(dict_size)
        self.k = min(max(1, int(k)), self.dict_size)
        rng = np.random.default_rng(seed)
        self.W_enc = (rng.normal(0.0, 1.0 / np.sqrt(input_dim), size=(input_dim, dict_size))).astype(np.float32)
        self.b_enc = np.zeros(dict_size, dtype=np.float32)
        w_dec = rng.normal(0.0, 1.0, size=(dict_size, output_dim)).astype(np.float32)
        w_dec /= np.linalg.norm(w_dec, axis=1, keepdims=True) + 1e-8
        self.W_dec = w_dec
        self.b_dec = np.zeros(output_dim, dtype=np.float32)

    def encode(self, x_in: np.ndarray) -> np.ndarray:
        h = np.maximum(0.0, np.asarray(x_in, dtype=np.float32) @ self.W_enc + self.b_enc)
        if self.k >= self.dict_size:
            return h
        z = np.zeros_like(h)
        idx = np.argpartition(h, -self.k, axis=-1)[..., -self.k :]
        rows = np.arange(h.shape[0])[:, None]
        z[rows, idx] = h[rows, idx]
        return z

    def forward(self, x_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = self.encode(x_in)
        y_hat = (z @ self.W_dec + self.b_dec).astype(np.float32)
        return y_hat, z

    def fit(
        self,
        x_in: np.ndarray,
        y_target: np.ndarray,
        epochs: int = 40,
        lr: float = 3e-2,
        batch_size: int = 64,
    ) -> Transcoder:
        import torch

        X_t = torch.as_tensor(np.asarray(x_in, dtype=np.float32))
        Y_t = torch.as_tensor(np.asarray(y_target, dtype=np.float32))
        self.b_dec = Y_t.mean(dim=0).numpy().astype(np.float32)

        W_enc = torch.nn.Parameter(torch.as_tensor(self.W_enc))
        b_enc = torch.nn.Parameter(torch.as_tensor(self.b_enc))
        W_dec = torch.nn.Parameter(torch.as_tensor(self.W_dec))
        b_dec = torch.nn.Parameter(torch.as_tensor(self.b_dec))
        opt = torch.optim.Adam([W_enc, b_enc, W_dec, b_dec], lr=lr)

        n = X_t.shape[0]
        for _ in range(max(1, epochs)):
            perm = torch.randperm(n)
            for start in range(0, n, max(1, batch_size)):
                idx_b = perm[start : start + batch_size]
                xb, yb = X_t[idx_b], Y_t[idx_b]
                opt.zero_grad()
                h = torch.relu(xb @ W_enc + b_enc)
                vals, top_i = torch.topk(h, k=self.k, dim=-1)
                z = torch.zeros_like(h).scatter_(-1, top_i, vals)
                pred = z @ W_dec + b_dec
                loss = torch.mean((yb - pred) ** 2)
                loss.backward()
                opt.step()

        self.W_enc = W_enc.detach().numpy().astype(np.float32)
        self.b_enc = b_enc.detach().numpy().astype(np.float32)
        self.W_dec = W_dec.detach().numpy().astype(np.float32)
        self.b_dec = b_dec.detach().numpy().astype(np.float32)
        return self


class CrossLayerTranscoder:
    """Cross-Layer Transcoder (CLT) enabling direct linear feature-to-feature Attribution Graphs.

    Features encoded at layer `l` write directly into every downstream MLP output layer `l' >= l`,
    eliminating redundant relay features across residual layers.
    """

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        features_per_layer: int = 32,
        k: int = 4,
        seed: int = 42,
    ) -> None:
        self.num_layers = int(num_layers)
        self.d_model = int(d_model)
        self.features_per_layer = int(features_per_layer)
        self.k = min(max(1, int(k)), self.features_per_layer)
        rng = np.random.default_rng(seed)

        self.W_enc: list[np.ndarray] = [
            rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(d_model, features_per_layer)).astype(np.float32)
            for _ in range(num_layers)
        ]
        self.b_enc: list[np.ndarray] = [np.zeros(features_per_layer, dtype=np.float32) for _ in range(num_layers)]
        # Decoder dictionary W_dec[(src_layer, dst_layer)] of shape (features_per_layer, d_model) for src <= dst
        self.W_dec: dict[tuple[int, int], np.ndarray] = {}
        for src in range(num_layers):
            for dst in range(src, num_layers):
                w = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(features_per_layer, d_model)).astype(np.float32)
                self.W_dec[(src, dst)] = w
        self.b_dec: list[np.ndarray] = [np.zeros(d_model, dtype=np.float32) for _ in range(num_layers)]

    def encode_all_layers(self, layer_inputs: list[np.ndarray]) -> list[np.ndarray]:
        latents: list[np.ndarray] = []
        for l_idx in range(self.num_layers):
            x_l = np.asarray(layer_inputs[l_idx], dtype=np.float32)
            h = np.maximum(0.0, x_l @ self.W_enc[l_idx] + self.b_enc[l_idx])
            z = np.zeros_like(h)
            top_i = np.argpartition(h, -self.k, axis=-1)[..., -self.k :]
            rows = np.arange(h.shape[0])[:, None]
            z[rows, top_i] = h[rows, top_i]
            latents.append(z)
        return latents

    def forward(self, layer_inputs: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        latents = self.encode_all_layers(layer_inputs)
        outputs: list[np.ndarray] = []
        for dst in range(self.num_layers):
            acc = np.broadcast_to(self.b_dec[dst], (latents[0].shape[0], self.d_model)).copy()
            for src in range(dst + 1):
                acc = acc + latents[src] @ self.W_dec[(src, dst)]
            outputs.append(acc.astype(np.float32))
        return outputs, latents

    def fit(
        self,
        layer_inputs: list[np.ndarray],
        layer_mlp_outputs: list[np.ndarray],
        epochs: int = 35,
        lr: float = 3e-2,
    ) -> CrossLayerTranscoder:
        import torch

        X_list = [torch.as_tensor(np.asarray(x, dtype=np.float32)) for x in layer_inputs]
        Y_list = [torch.as_tensor(np.asarray(y, dtype=np.float32)) for y in layer_mlp_outputs]

        W_enc = [torch.nn.Parameter(torch.as_tensor(w)) for w in self.W_enc]
        b_enc = [torch.nn.Parameter(torch.as_tensor(b)) for b in self.b_enc]
        b_dec = [torch.nn.Parameter(y.mean(dim=0).clone()) for y in Y_list]
        W_dec = {pair: torch.nn.Parameter(torch.as_tensor(w)) for pair, w in self.W_dec.items()}

        params = W_enc + b_enc + b_dec + list(W_dec.values())
        opt = torch.optim.Adam(params, lr=lr)

        for _ in range(max(1, epochs)):
            opt.zero_grad()
            latents_t = []
            for l_idx in range(self.num_layers):
                h = torch.relu(X_list[l_idx] @ W_enc[l_idx] + b_enc[l_idx])
                vals, idx = torch.topk(h, k=self.k, dim=-1)
                z = torch.zeros_like(h).scatter_(-1, idx, vals)
                latents_t.append(z)

            total_loss = torch.tensor(0.0)
            for dst in range(self.num_layers):
                pred = b_dec[dst].unsqueeze(0).expand_as(Y_list[dst]).clone()
                for src in range(dst + 1):
                    pred = pred + latents_t[src] @ W_dec[(src, dst)]
                total_loss = total_loss + torch.mean((Y_list[dst] - pred) ** 2)

            total_loss.backward()
            opt.step()

        self.W_enc = [w.detach().numpy().astype(np.float32) for w in W_enc]
        self.b_enc = [b.detach().numpy().astype(np.float32) for b in b_enc]
        self.b_dec = [b.detach().numpy().astype(np.float32) for b in b_dec]
        self.W_dec = {pair: w.detach().numpy().astype(np.float32) for pair, w in W_dec.items()}
        return self

    def build_attribution_graph(
        self,
        layer_inputs: list[np.ndarray],
        logit_direction: np.ndarray,
        top_k_edges: int = 10,
    ) -> Circuit:
        """Trace linear feature-to-feature virtual weights into an interpretable Attribution Graph."""
        preds, latents = self.forward(layer_inputs)
        mean_latents = [z.mean(axis=0) for z in latents]  # list of (F,)
        target_dir = np.asarray(logit_direction, dtype=np.float32).ravel()

        full_graph = ComputationGraph(paradigm="dl", metadata={"graph_type": "clt_attribution_graph"})
        full_graph.add_node(Node(id="output.logit_dir", name="TargetLogitDirection", node_type="output", layer=self.num_layers))

        # Register active CLT features
        for l_idx in range(self.num_layers):
            for f_idx in range(self.features_per_layer):
                act = float(mean_latents[l_idx][f_idx])
                if act <= 1e-7:
                    continue
                nid = f"clt.L{l_idx}.F{f_idx}"
                # Direct contribution of feature (l_idx, f_idx) across all layers to output logit direction
                total_write = sum(self.W_dec[(l_idx, dst)][f_idx] for dst in range(l_idx, self.num_layers))
                direct_logit_attr = act * float(np.dot(total_write, target_dir))
                full_graph.add_node(
                    Node(
                        id=nid,
                        name=f"L{l_idx}_F{f_idx}",
                        node_type="sae_feature",
                        layer=l_idx,
                        importance=abs(direct_logit_attr),
                        metadata={"mean_activation": act},
                    )
                )
                full_graph.add_edge(
                    Edge(source=nid, target="output.logit_dir", weight=direct_logit_attr, edge_type="direct_logit_write")
                )

        # Feature-to-feature virtual weights between upstream layer src and downstream layer dst > src
        for src in range(self.num_layers):
            for dst in range(src + 1, self.num_layers):
                # Virtual weight matrix (F_src, F_dst): how src decoder write into residual stream excites dst encoder
                # Specifically, src writes into layers src..dst-1 which accumulate in residual stream before layer dst
                cum_write = sum(self.W_dec[(src, mid)] for mid in range(src, dst))  # (F_src, D)
                virtual_w = cum_write @ self.W_enc[dst]  # (F_src, F_dst)
                for f_src in range(self.features_per_layer):
                    a_src = float(mean_latents[src][f_src])
                    if a_src <= 1e-7:
                        continue
                    src_id = f"clt.L{src}.F{f_src}"
                    for f_dst in range(self.features_per_layer):
                        if float(mean_latents[dst][f_dst]) <= 1e-7:
                            continue
                        dst_id = f"clt.L{dst}.F{f_dst}"
                        edge_attr = a_src * float(virtual_w[f_src, f_dst])
                        if abs(edge_attr) > 1e-6:
                            full_graph.add_edge(
                                Edge(source=src_id, target=dst_id, weight=edge_attr, edge_type="clt_virtual_weight")
                            )

        pruned = full_graph.prune_top_k(top_k_edges)
        total_r2_num = sum(float(np.mean(np.square(p))) for p in preds)
        return Circuit(
            graph=pruned,
            full_graph=full_graph,
            paradigm="dl",
            model_name="CrossLayerTranscoder",
            method="clt_attribution_graph",
            metrics={"active_clt_nodes": float(len(pruned.nodes)), "signal_energy": total_r2_num},
        )


class Crosscoder:
    """Joint Sparse Dictionary for Model Diffing between a Base Model and Fine-Tuned/RLHF Model.

    Decomposes paired activations (X_base, X_ft) into a shared sparse latent space z with separate
    decoders (W_dec_base, W_dec_ft), classifying every feature by relative decoder norm ratio:
      - fine_tuned_specific (ratio > 0.75): newly introduced behaviors, safety refusals, or backdoors
      - base_specific (ratio < 0.25): capabilities suppressed or unlearned during fine-tuning
      - shared (0.25 <= ratio <= 0.75): preserved pretraining circuits
    """

    def __init__(self, d_model: int, dict_size: int = 64, k: int = 8, seed: int = 42) -> None:
        self.d_model = int(d_model)
        self.dict_size = int(dict_size)
        self.k = min(max(1, int(k)), self.dict_size)
        rng = np.random.default_rng(seed)
        self.W_enc_base = rng.normal(0.0, 1.0 / np.sqrt(2 * d_model), size=(d_model, dict_size)).astype(np.float32)
        self.W_enc_ft = rng.normal(0.0, 1.0 / np.sqrt(2 * d_model), size=(d_model, dict_size)).astype(np.float32)
        self.b_enc = np.zeros(dict_size, dtype=np.float32)
        self.W_dec_base = rng.normal(0.0, 0.03, size=(dict_size, d_model)).astype(np.float32)
        self.W_dec_ft = rng.normal(0.0, 0.03, size=(dict_size, d_model)).astype(np.float32)
        self.b_dec_base = np.zeros(d_model, dtype=np.float32)
        self.b_dec_ft = np.zeros(d_model, dtype=np.float32)

    def encode(self, X_base: np.ndarray, X_ft: np.ndarray) -> np.ndarray:
        xb = np.asarray(X_base, dtype=np.float32) - self.b_dec_base
        xf = np.asarray(X_ft, dtype=np.float32) - self.b_dec_ft
        h = np.maximum(0.0, xb @ self.W_enc_base + xf @ self.W_enc_ft + self.b_enc)
        z = np.zeros_like(h)
        idx = np.argpartition(h, -self.k, axis=-1)[..., -self.k :]
        rows = np.arange(h.shape[0])[:, None]
        z[rows, idx] = h[rows, idx]
        return z

    def forward(self, X_base: np.ndarray, X_ft: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = self.encode(X_base, X_ft)
        hat_base = (z @ self.W_dec_base + self.b_dec_base).astype(np.float32)
        hat_ft = (z @ self.W_dec_ft + self.b_dec_ft).astype(np.float32)
        return hat_base, hat_ft, z

    def fit(
        self,
        X_base: np.ndarray,
        X_ft: np.ndarray,
        epochs: int = 75,
        lr: float = 4e-2,
    ) -> Crosscoder:
        import torch

        xb_t = torch.as_tensor(np.asarray(X_base, dtype=np.float32))
        xf_t = torch.as_tensor(np.asarray(X_ft, dtype=np.float32))

        W_eb = torch.nn.Parameter(torch.as_tensor(self.W_enc_base))
        W_ef = torch.nn.Parameter(torch.as_tensor(self.W_enc_ft))
        b_e = torch.nn.Parameter(torch.as_tensor(self.b_enc))
        W_db = torch.nn.Parameter(torch.as_tensor(self.W_dec_base))
        W_df = torch.nn.Parameter(torch.as_tensor(self.W_dec_ft))
        b_db = torch.nn.Parameter(xb_t.mean(dim=0).clone())
        b_df = torch.nn.Parameter(xf_t.mean(dim=0).clone())

        opt = torch.optim.Adam([W_eb, W_ef, b_e, W_db, W_df, b_db, b_df], lr=lr)

        for _ in range(max(1, epochs)):
            opt.zero_grad()
            h = torch.relu((xb_t - b_db) @ W_eb + (xf_t - b_df) @ W_ef + b_e)
            vals, idx = torch.topk(h, k=self.k, dim=-1)
            z = torch.zeros_like(h).scatter_(-1, idx, vals)
            rec_b = z @ W_db + b_db
            rec_f = z @ W_df + b_df
            # L1-of-L2 decoder norm penalty drives unused model's decoder row to zero
            norm_pen = 4.5e-2 * (torch.norm(W_db, dim=1) + torch.norm(W_df, dim=1)).mean()
            loss = torch.mean((xb_t - rec_b) ** 2) + torch.mean((xf_t - rec_f) ** 2) + norm_pen
            loss.backward()
            opt.step()

        self.W_enc_base = W_eb.detach().numpy().astype(np.float32)
        self.W_enc_ft = W_ef.detach().numpy().astype(np.float32)
        self.b_enc = b_e.detach().numpy().astype(np.float32)
        self.W_dec_base = W_db.detach().numpy().astype(np.float32)
        self.W_dec_ft = W_df.detach().numpy().astype(np.float32)
        self.b_dec_base = b_db.detach().numpy().astype(np.float32)
        self.b_dec_ft = b_df.detach().numpy().astype(np.float32)
        return self

    def diff_report(self, X_base: np.ndarray, X_ft: np.ndarray) -> dict[str, Any]:
        """Classify active latent features into shared, fine-tuned-added, and base-suppressed circuits."""
        hat_b, hat_f, z = self.forward(X_base, X_ft)
        active_mask = np.sum(z > 0, axis=0) > 0
        norm_b = np.linalg.norm(self.W_dec_base, axis=1)
        norm_f = np.linalg.norm(self.W_dec_ft, axis=1)
        rel_ft_ratio = norm_f / np.maximum(1e-8, norm_b + norm_f)

        ft_specific = [int(i) for i in range(self.dict_size) if active_mask[i] and rel_ft_ratio[i] > 0.72]
        base_specific = [int(i) for i in range(self.dict_size) if active_mask[i] and rel_ft_ratio[i] < 0.28]
        shared = [int(i) for i in range(self.dict_size) if active_mask[i] and 0.28 <= rel_ft_ratio[i] <= 0.72]

        mse_b = float(np.mean(np.square(np.asarray(X_base) - hat_b)))
        mse_f = float(np.mean(np.square(np.asarray(X_ft) - hat_f)))
        return {
            "num_active_features": int(np.sum(active_mask)),
            "finetuned_added_features": ft_specific,
            "base_suppressed_features": base_specific,
            "shared_invariant_features": shared,
            "relative_ft_norm_ratios": rel_ft_ratio.tolist(),
            "mse_base": mse_b,
            "mse_finetuned": mse_f,
        }
