"""Example 02: PyTorch Transformer EAP-IG Circuit Discovery, Matryoshka SAE, and Cross-Layer Transcoder."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import openmech as om
from openmech.features import CrossLayerTranscoder, MatryoshkaSAE, evaluate_feature_dictionary


class TwoLayerResidualNet(nn.Module):
    def __init__(self, d_model: int = 16) -> None:
        super().__init__()
        self.block0_attn = nn.Linear(d_model, d_model)
        self.block0_mlp = nn.Sequential(nn.Linear(d_model, 32), nn.GELU(), nn.Linear(32, d_model))
        self.block1_attn = nn.Linear(d_model, d_model)
        self.block1_mlp = nn.Sequential(nn.Linear(d_model, 32), nn.GELU(), nn.Linear(32, d_model))
        self.unembed = nn.Linear(d_model, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.block0_attn(x)
        h = h + self.block0_mlp(h)
        h = h + self.block1_attn(h)
        h = h + self.block1_mlp(h)
        return self.unembed(h)


def main() -> None:
    torch.manual_seed(11)
    model = TwoLayerResidualNet(d_model=16).eval()

    clean = torch.randn(32, 16) + 0.75
    corrupted = torch.randn(32, 16) - 0.75

    # 1. O(steps)-backward EAP-IG circuit discovery + INT8 quantized activation trace
    inspector = om.wrap(model)
    _, q_cache = inspector.trace(clean, quantize_bits=8)
    print("Quantized Activation Cache Compression:", q_cache.memory_report())

    circuit = inspector.discover_circuit(
        clean=clean,
        corrupted=corrupted,
        method="eap_ig",
        steps=8,
        top_k_edges=6,
    )
    print(circuit.summary())

    # 2. Matryoshka Sparse Autoencoder with Mandatory Dense-Probe & Random Baselines
    corpus = torch.cat([clean, corrupted], dim=0)
    labels = np.array([1] * len(clean) + [0] * len(corrupted))
    _, full_cache = inspector.trace(corpus)
    acts = full_cache["block0_mlp.2"]

    sae = MatryoshkaSAE(input_dim=16, dict_size=48, k=6, nested_prefixes=[12, 24, 48]).fit(acts, epochs=35)
    sae_eval = evaluate_feature_dictionary(sae, acts, concept_labels=labels)
    print(
        f"\nMatryoshkaSAE R2={sae_eval['r2_reconstruction']:.3f} | "
        f"Sparse Probe={sae_eval['sae_sparse_probe_acc']:.3f} | "
        f"Dense Probe Baseline={sae_eval['baselines']['dense_linear_probe_acc']:.3f}"
    )

    # 3. Cross-Layer Transcoder (CLT) Attribution Graph
    layer_in = [full_cache["block0_attn"], full_cache["block1_attn"]]
    layer_mlp_out = [full_cache["block0_mlp.2"], full_cache["block1_mlp.2"]]
    clt = CrossLayerTranscoder(num_layers=2, d_model=16, features_per_layer=24, k=4).fit(
        layer_in, layer_mlp_out, epochs=30
    )
    logit_dir = (model.unembed.weight[1] - model.unembed.weight[0]).detach().numpy()
    clt_circuit = clt.build_attribution_graph(layer_in, logit_direction=logit_dir, top_k_edges=8)
    print("\nCLT Attribution Graph:")
    print(clt_circuit.summary())


if __name__ == "__main__":
    main()
