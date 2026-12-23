"""Unit tests for PyTorchAdapter (including tuple-output modules), EAP-IG, SAEs, CLTs, and Crosscoders."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import openmech as om
from openmech.features import (
    BatchTopKSAE,
    Crosscoder,
    CrossLayerTranscoder,
    JumpReLUSAE,
    MatryoshkaSAE,
    TopKSAE,
    Transcoder,
    evaluate_feature_dictionary,
)


class TupleReturningAttentionBlock(nn.Module):
    """Mimics HuggingFace GPT2Attention returning (attn_output, present_kv_tuple)."""

    def __init__(self, d: int = 12) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        out = self.proj(x)
        return out, (x, out)


class MiniCircuitTransformer(nn.Module):
    def __init__(self, d: int = 12) -> None:
        super().__init__()
        self.attn = TupleReturningAttentionBlock(d)
        self.mlp_active = nn.Sequential(nn.Linear(d, 24), nn.GELU(), nn.Linear(24, d))
        self.dead_branch = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.dead_branch.weight.zero_()
        self.head = nn.Linear(d, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x)
        h = x + attn_out + self.dead_branch(x)
        h = h + self.mlp_active(h)
        return self.head(h)


def test_pytorch_tuple_hooks_and_eap_ig_circuit_discovery() -> None:
    torch.manual_seed(0)
    model = MiniCircuitTransformer(d=12).eval()
    insp = om.wrap(model)
    assert insp.paradigm == "dl"

    clean = torch.randn(20, 12) + 1.0
    corr = torch.randn(20, 12) - 1.0

    # Verify zero-ablation works cleanly even on tuple-returning attention submodule!
    out_abl = insp.ablate(clean, node_ids=["attn.proj"], mode="zero_ablate")
    assert out_abl.shape == (20, 2)

    for method in ("eap_ig", "atp", "activation_patching"):
        circ = insp.discover_circuit(clean=clean, corrupted=corr, method=method, top_k_edges=5)
        assert circ.metrics["sufficiency"] > 0.75
        assert "random_circuit_sufficiency" in circ.baselines


def test_sae_variants_and_mandatory_baselines() -> None:
    rng = np.random.default_rng(12)
    latents = (rng.uniform(size=(240, 6)) > 0.7).astype(np.float32) * rng.uniform(1.0, 2.5, size=(240, 6)).astype(np.float32)
    true_dict = rng.normal(size=(6, 12)).astype(np.float32)
    X = latents @ true_dict
    labels = (latents[:, 0] > 0).astype(int)

    for sae in [
        TopKSAE(input_dim=12, dict_size=24, k=4),
        BatchTopKSAE(input_dim=12, dict_size=24, k=4),
        JumpReLUSAE(input_dim=12, dict_size=24, init_threshold=0.1),
        MatryoshkaSAE(input_dim=12, dict_size=24, k=4, nested_prefixes=[8, 16, 24]),
    ]:
        sae.fit(X, epochs=35, lr=3e-2)
        report = evaluate_feature_dictionary(sae, X, concept_labels=labels)
        assert report["r2_reconstruction"] > 0.70
        assert "dense_linear_probe_acc" in report["baselines"]
        assert "random_subspace_r2" in report["baselines"]


def test_transcoder_clt_and_crosscoder_diffing() -> None:
    rng = np.random.default_rng(5)
    x0 = rng.normal(size=(160, 10)).astype(np.float32)
    y0 = np.maximum(0.0, x0) * 1.3
    x1 = x0 + 0.5 * y0
    y1 = np.tanh(x1)

    tc = Transcoder(input_dim=10, output_dim=10, dict_size=32, k=5).fit(x0, y0, epochs=35)
    y_hat, z = tc.forward(x0)
    assert np.mean(np.square(y0 - y_hat)) < np.var(y0) * 0.35
    assert np.all(np.sum(z > 0, axis=-1) <= 5)

    clt = CrossLayerTranscoder(num_layers=2, d_model=10, features_per_layer=16, k=4).fit(
        [x0, x1], [y0, y1], epochs=30
    )
    clt_circ = clt.build_attribution_graph([x0, x1], logit_direction=np.ones(10, dtype=np.float32), top_k_edges=6)
    assert len(clt_circ.graph.edges) <= 6
    assert len(clt_circ.graph.nodes) >= 2

    # Crosscoder Model Diffing
    shared_sig = rng.normal(size=(180, 2)).astype(np.float32) @ rng.normal(size=(2, 10)).astype(np.float32)
    ft_only_sig = ((rng.uniform(size=(180, 1)) > 0.65).astype(np.float32) * 3.5) @ rng.normal(1.0, 0.5, size=(1, 10)).astype(np.float32)
    cc = Crosscoder(d_model=10, dict_size=20, k=4).fit(shared_sig, shared_sig + ft_only_sig, epochs=45)
    diff = cc.diff_report(shared_sig, shared_sig + ft_only_sig)
    assert diff["num_active_features"] >= 2
    assert len(diff["finetuned_added_features"]) >= 1
